"""System metrics with explicit independent labels and usage coverage."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


TERMINAL_STATES = frozenset({"succeeded", "rejected", "failed", "cancelled", "timed_out"})


def _validate(rows):
    ids = set()
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("success")) is not bool
                or row.get("verifier_passed") is not None and type(row["verifier_passed"]) is not bool):
            raise ValueError("Independent success labels and verifier verdicts must be booleans")
        if "task_id" in row:
            key = row["task_id"]
            if not isinstance(key, str) or not key:
                raise ValueError("Provide a nonempty task_id or omit it for anonymous legacy records")
            if key in ids:
                raise ValueError(f"Duplicate task_id in evaluation: {key}")
            ids.add(key)
        if row.get("attempts") is not None and (type(row["attempts"]) is not int or row["attempts"] < 0):
            raise ValueError("Attempt counts must be nonnegative integers or null")
        state = row.get("state")
        if state is not None and (not isinstance(state, str) or state not in TERMINAL_STATES):
            raise ValueError("Lifecycle metrics require terminal task states")
        for field in ("tool_calls", "recoveries"):
            value = row.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Metrics must be finite nonnegative numbers")
        for field in ("tokens", "cost", "seconds"):
            value = row.get(field)
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError("Usage and latency must be finite nonnegative numbers or null")
        fault = row.get("fault_observed")
        if fault is not None and type(fault) is not bool:
            raise ValueError("fault_observed must be boolean or null")
        if fault is False and (row["recoveries"] > 0 or row.get("state") == "failed"):
            raise ValueError("A failed or resumed task contradicts fault_observed=false")
        conflicts = row.get("open_receipt_conflicts")
        if conflicts is not None and (type(conflicts) is not int or conflicts < 0):
            raise ValueError("Open receipt conflict counts must be nonnegative integers or null")
        evidence = row.get("verifier_evidence")
        if evidence is not None and (evidence not in ("recorded", "missing", "invalid") or
                                     (evidence == "recorded") != (row.get("verifier_passed") is not None)):
            raise ValueError("Verifier evidence does not match the supplied verdict")


def _fault_recovery(rows):
    # Even old records can prove a fault when an execution failed or was resumed.
    known = faulted = resumed = successful = 0
    for row in rows:
        attempted = row["recoveries"] > 0
        fault = True if attempted or row.get("state") == "failed" else row.get("fault_observed")
        if fault is not None:
            known += 1
        if fault:
            faulted += 1
            resumed += attempted
            successful += attempted and row["success"]
    return {"evidence_tasks": known, "unknown_tasks": len(rows) - known, "evidence_coverage": known / len(rows),
            "faulted_tasks": faulted, "resumed_tasks": resumed, "not_resumed_tasks": faulted - resumed,
            "successful_after_resume": successful,
            "success_rate": successful / faulted if known == len(rows) and faulted else None}


def _confusion(rows):
    cells = Counter((row["success"], row.get("verifier_passed")) for row in rows)
    return {"true_accepts": cells[True, True], "false_accepts": cells[False, True],
            "true_rejects": cells[False, False], "false_rejects": cells[True, False],
            "unverified_successes": cells[True, None], "unverified_failures": cells[False, None]}


def _receipt_conflicts(rows):
    assessed = [row for row in rows if row.get("open_receipt_conflicts") is not None]
    disputed = [row for row in assessed if row["open_receipt_conflicts"]]
    return {"assessed_tasks": len(assessed), "coverage": len(assessed) / len(rows),
            "affected_tasks": len(disputed) if assessed else None,
            "open_operations": sum(row["open_receipt_conflicts"] for row in disputed) if assessed else None,
            "labeled_successes": sum(row["success"] for row in disputed) if assessed else None}


def summarize(rows):
    if not rows:
        raise ValueError("Evaluation requires task records")
    _validate(rows)
    count = len(rows)
    successful = sum(row["success"] for row in rows)
    recovered = [row for row in rows if row["recoveries"] > 0]
    confusion = _confusion(rows)
    actual_failures = confusion["false_accepts"] + confusion["true_rejects"]
    actual_successes = confusion["true_accepts"] + confusion["false_rejects"]
    verified = actual_failures + actual_successes
    latencies = sorted(row["seconds"] for row in rows if row.get("seconds") is not None)
    token_rows = [row for row in rows if row.get("tokens") is not None]
    attempt_rows = [row for row in rows if row.get("attempts") is not None]
    costs = [row["cost"] for row in rows if row.get("cost") is not None]
    return {
        "tasks": count,
        "lifecycle_coverage": sum(row.get("state") is not None for row in rows) / count,
        "cancelled_tasks": sum(row.get("state") == "cancelled" for row in rows),
        "timed_out_tasks": sum(row.get("state") == "timed_out" for row in rows),
        "attempt_coverage": len(attempt_rows) / count,
        "mean_attempts": sum(row["attempts"] for row in attempt_rows) / len(attempt_rows) if attempt_rows else None,
        "task_success_rate": successful / count,
        "mean_tool_calls": sum(row["tool_calls"] for row in rows) / count,
        "mean_tokens": sum(row["tokens"] for row in token_rows) / len(token_rows) if token_rows else None,
        "token_coverage": len(token_rows) / count,
        "latency_coverage": len(latencies) / count,
        "p95_end_to_end_seconds": latencies[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
        "recovery_tasks": len(recovered),
        "recovery_success_rate": sum(row["success"] for row in recovered) / len(recovered) if recovered else None,
        "fault_recovery": _fault_recovery(rows),
        "verifier_confusion": confusion,
        "invalid_verifier_records": sum(row.get("verifier_evidence") == "invalid" for row in rows),
        "verifier_coverage": verified / count,
        "verifier_error_rate": (confusion["false_accepts"] + confusion["false_rejects"]) / verified if verified else None,
        "verifier_false_accept_rate": confusion["false_accepts"] / actual_failures if actual_failures else None,
        "verifier_false_reject_rate": confusion["false_rejects"] / actual_successes if actual_successes else None,
        "receipt_conflicts": _receipt_conflicts(rows),
        "cost_coverage": len(costs) / count,
        "cost_per_success": sum(costs) / successful if successful and len(costs) == count else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
        print(json.dumps(summarize(rows), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()

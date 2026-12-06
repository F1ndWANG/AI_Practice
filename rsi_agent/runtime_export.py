"""Export task telemetry against independently supplied success labels."""

import argparse
import fcntl
import json
import math
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .durable import read_snapshot
from .evaluation_records import EvaluationSnapshot, export_record
from .governance import GovernedMemory
from .runtime_metrics import summarize


def validate_tool_cost(tool_cost):
    if tool_cost is not None and (type(tool_cost) not in (int, float)
                                  or not math.isfinite(tool_cost) or tool_cost < 0):
        raise ValueError("Tool price must be finite and nonnegative")


def collect(db, labels, tool_cost=None):
    validate_tool_cost(tool_cost)
    if not isinstance(labels, dict) or not labels:
        raise ValueError("Provide a task-ID to independent success-label mapping")
    snapshot = EvaluationSnapshot(db)
    rows = [export_record(snapshot, key, success=value) for key, value in labels.items()]
    if tool_cost is not None:
        for row in rows:
            model_cost = row["cost"]
            if model_cost is None and row["tokens"] == 0:
                model_cost = 0
            row["model_cost"] = model_cost
            row["tool_cost"] = row["tool_calls"] * tool_cost
            row["cost"] = model_cost + row["tool_cost"] if model_cost is not None else None
            row["cost_scope"] = "observed_model_usage_plus_declared_per_attempt_tool_price"
    summary = summarize(rows)
    summary["population"] = snapshot.population(len(rows))
    return rows, summary


def write_report(output, rows, summary):
    with (output / "records.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


@contextmanager
def staged_report(output, *, memory_path=None, observations=()):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        yield staged
        # Only the winner may publish or calibrate. Hold this lock for the final
        # write, after the potentially long evaluation and its read snapshot.
        parent_fd = os.open(output.parent, os.O_RDONLY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            if observations:
                with closing(GovernedMemory(memory_path)) as memory:
                    memory.observe_many(observations)
            staged.rename(output)
        finally:
            os.close(parent_fd)


def export(root, labels, output, *, calibrate_memory=False, tool_cost=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    observations = []
    with read_snapshot(root) as db:
        rows, summary = collect(db, labels, tool_cost)
        if calibrate_memory:
            for row in rows:
                if row["verifier_passed"] is None or row["state"] not in {"succeeded", "rejected"}:
                    continue
                key = row["task_id"]
                spec = json.loads(db.execute("SELECT spec FROM tasks WHERE id=?", (key,)).fetchone()[0])
                if "memory_subject" in spec and row["verifier_passed"] == (row["state"] == "succeeded"):
                    observations.append({
                        "subject": spec["memory_subject"],
                        "value": {"recipe": spec["recipe"], "passed": row["verifier_passed"]},
                        "observation_id": key, "success": row["success"],
                        "provenance": {"source": "independent_runtime_labels", "task_id": key}})
    with staged_report(output, memory_path=Path(root) / "memory.sqlite", observations=observations) as staged:
        write_report(staged, rows, summary)
    return summary


def _unique_labels(pairs):
    labels = {}
    for key, value in pairs:
        if key in labels:
            raise ValueError(f"Duplicate independent label for task_id: {key}")
        labels[key] = value
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("labels", type=Path, help="JSON object mapping task IDs to independent boolean labels")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tool-cost", type=float, help="Declared price per tool attempt")
    parser.add_argument("--calibrate-memory", action="store_true")
    args = parser.parse_args()
    try:
        labels = json.loads(args.labels.read_text(), object_pairs_hook=_unique_labels)
        summary = export(args.root, labels, args.output, calibrate_memory=args.calibrate_memory, tool_cost=args.tool_cost)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(2, f"Runtime export failed: {error}\n")


if __name__ == "__main__":
    main()

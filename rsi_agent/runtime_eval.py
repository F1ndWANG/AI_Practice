"""Run local runtime controls, recovery cases and verifier calibration."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from .durable import Runtime, read_snapshot
from .runtime_export import collect, staged_report, validate_tool_cost, write_report


def evaluate(output, tool_cost=None):
    validate_tool_cost(tool_cost)
    with staged_report(output) as staged:
        return _evaluate(staged, tool_cost)


def _evaluate(output, tool_cost):
    root = output / "runtime"
    expected = "apple\npear\n"
    expected_hash = hashlib.sha256(expected.encode()).digest()
    recipe, wrong = ["normalize", "sort_normalized"], ["copy"]
    exact = {"kind": "text", "expected": expected}
    weak = {"kind": "file"}
    cases = [
        (recipe, exact, None), (recipe, exact, None), (wrong, exact, None), (wrong, weak, None),
        (recipe, exact, "resume"), (recipe, exact, "resume"), (wrong, exact, None), (wrong, weak, None),
        (recipe, exact, "capacity_failure"), (recipe, {"kind": "text", "expected": "incorrect reference"}, None),
    ]
    labels = {}
    with closing(Runtime(root)) as runtime:
        for index, (tools, rule, fault) in enumerate(cases):
            key = runtime.submit(f"task-{index}", "Pear\napple\nPear\n", tools, [rule], limits={"concurrency": 1})
            if fault == "resume":
                runtime.run(key, interrupt_after=1)
            if fault == "capacity_failure":
                with runtime.tool_slot(1):
                    result = runtime.run(key)
            else:
                result = runtime.run(key)
            artifact = root / key / f"checkpoint-{result['next_step']}" / "output.txt"
            labels[key] = artifact.is_file() and hashlib.sha256(artifact.read_bytes()).digest() == expected_hash
    with read_snapshot(root) as db:
        rows, report = collect(db, labels, tool_cost)
    report["scope"] = "local_allowlisted_tools_with_intentional_verifier_controls"
    report["latency_scope"] = "submission_to_terminal_event_including_recovery_downtime"
    write_report(output, rows, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tool-cost", type=float, help="Declared price per tool attempt, in your chosen currency")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.output, args.tool_cost), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Runtime evaluation failed: {error}\n")


if __name__ == "__main__":
    main()

"""Independent artifact labels, complete cohorts and a read-only telemetry snapshot."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from rsi_agent.durable import Runtime
from rsi_agent.runtime_export import export, write_report
from rsi_agent.runtime_metrics import summarize
from rsi_agent.runtime_planning import export_record


def command(module, *args):
    return subprocess.run([sys.executable, "-m", "rsi_agent." + module, *map(str, args)],
                          capture_output=True, text=True, timeout=30)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runtime = self.root / "runtime"
        self.rt = Runtime(self.runtime)
        self.addCleanup(self.rt.close)

    def submit(self, name, **kwargs):
        return self.rt.submit(name, "result", ["copy"], [{"kind": "text", "expected": "result"}], **kwargs)

    def test_benchmark_cli_and_offline_recomputation(self):
        output = self.root / "experiment"
        run = command("runtime_eval", output, "--tool-cost", "0.1")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report, json.loads((output / "summary.json").read_text()))
        rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
        with closing(sqlite3.connect(output / "runtime" / "runtime.sqlite")) as db:
            for row in rows:
                step = db.execute("SELECT next_step FROM tasks WHERE id=?", (row["task_id"],)).fetchone()[0]
                path = output / "runtime" / row["task_id"] / f"checkpoint-{step}" / "output.txt"
                self.assertIs(row["success"], path.is_file() and path.read_bytes() == b"apple\npear\n")
        self.assertEqual((report["tasks"], report["task_success_rate"]), (10, 0.5))
        self.assertEqual(report["recovery_success_rate"], 1)
        self.assertEqual(report["fault_recovery"], {
            "evidence_tasks": 10, "unknown_tasks": 0, "evidence_coverage": 1, "faulted_tasks": 3,
            "resumed_tasks": 2, "not_resumed_tasks": 1, "successful_after_resume": 2, "success_rate": 2/3})
        self.assertEqual(report["verifier_confusion"], {"true_accepts": 4, "false_accepts": 2, "true_rejects": 2,
                         "false_rejects": 1, "unverified_successes": 0, "unverified_failures": 1})
        self.assertEqual((report["verifier_error_rate"], report["verifier_false_accept_rate"],
                          report["verifier_false_reject_rate"], report["verifier_coverage"]), (3/9, 2/4, 1/5, 0.9))
        self.assertAlmostEqual(report["cost_per_success"], 1.4 / 5)
        replay = command("runtime_metrics", output / "records.jsonl")
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertEqual(json.loads(replay.stdout), {k: v for k, v in report.items()
                         if k not in {"scope", "latency_scope", "population"}})

    def test_no_resume_cancellation_and_incomplete_population(self):
        cancelled = self.submit("cancel-after-interruption")
        self.rt.run(cancelled, interrupt_after=0)
        self.rt.cancel(cancelled)
        never_started = self.submit("cancel-before-start")
        self.rt.cancel(never_started)
        self.rt.run(self.submit("unlabeled-success"))
        waiting = self.submit("awaiting-recovery")
        self.rt.run(waiting, interrupt_after=0)
        self.submit("queued")
        report = export(self.runtime, {cancelled: False, never_started: False}, self.root / "report")
        self.assertEqual(report["population"], {"terminal_tasks": 3, "labeled_terminal_tasks": 2,
                         "unlabeled_terminal_tasks": 1, "label_coverage": 2/3, "nonterminal_tasks": 2,
                         "interrupted_tasks_awaiting_outcome": 1})
        self.assertIsNone(report["recovery_success_rate"])
        self.assertEqual(report["fault_recovery"]["faulted_tasks"], 1)
        self.assertEqual(report["fault_recovery"]["success_rate"], 0)
        self.assertIsNone(report["verifier_error_rate"])
        self.assertEqual(report["verifier_confusion"]["unverified_failures"], 2)
        with self.assertRaisesRegex(ValueError, "terminal"):
            export(self.runtime, {waiting: False}, self.root / "pending")
        self.assertFalse((self.root / "pending").exists())

    def test_verifier_requires_one_boolean_result_per_declared_rule(self):
        key = self.rt.submit("verified", "result", ["copy"],
                             [{"kind": "file"}, {"kind": "text", "expected": "result"}], memory_subject="fixture")
        original = json.loads(self.rt.run(key)["verification"])
        bad = ("[]", "{", "null", "{}", json.dumps(original[:1]), json.dumps(original[::-1]),
               json.dumps([original[0], {**original[1], "passed": "false"}]),
               json.dumps([original[0], {"passed": True}]))
        for raw in bad:
            with self.subTest(raw=raw), self.rt.db:
                self.rt.db.execute("UPDATE tasks SET verification=? WHERE id=?", (raw, key))
                row = export_record(self.rt, key, success=True)
                self.assertEqual((row["verifier_passed"], row["verifier_evidence"]), (None, "invalid"))
        report = export(self.runtime, {key: True}, self.root / "calibration", calibrate_memory=True)
        self.assertEqual((report["invalid_verifier_records"], report["verifier_coverage"],
                          report["verifier_confusion"]["unverified_successes"]), (1, 0, 1))
        with closing(sqlite3.connect(self.runtime / "memory.sqlite")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_observations").fetchone()[0], 0)
        with self.rt.db:
            self.rt.db.execute("UPDATE tasks SET verification=NULL WHERE id=?", (key,))
        self.assertEqual(export_record(self.rt, key, success=True)["verifier_evidence"], "missing")

    def test_latency_uses_ordered_terminal_transition_and_known_durations(self):
        key = self.submit("clock", usage={"tokens": 0, "cost": 1.75, "evidence": {"started_at": 95}})
        self.rt.run(key)
        seq = self.rt.db.execute("SELECT max(seq) FROM events WHERE task_id=? AND kind='state'", (key,)).fetchone()[0]
        with self.rt.db:
            self.rt.db.execute("UPDATE events SET timestamp=100 WHERE task_id=?", (key,))
            self.rt.db.execute("UPDATE events SET timestamp=106 WHERE seq=?", (seq,))
            self.rt.event(key, "operator_note", {})
        row = export_record(self.rt, key, success=True)
        self.assertEqual(row["seconds"], 11)
        report = export(self.runtime, {key: True}, self.root / "billed", tool_cost=0.25)
        self.assertEqual(report["cost_per_success"], 2)  # Includes the observed fixed charge despite zero tokens.
        with self.rt.db:
            self.rt.db.execute("UPDATE events SET timestamp=99 WHERE seq=?", (seq,))
        unknown = export_record(self.rt, key, success=True)
        self.assertIsNone(unknown["seconds"])
        self.assertIsNone(summarize([unknown])["p95_end_to_end_seconds"])
        mixed = summarize([unknown, {**row, "task_id": "another"}])
        self.assertEqual((mixed["latency_coverage"], mixed["p95_end_to_end_seconds"]), (0.5, 11))

    def test_read_only_legacy_schema_and_incomplete_event_history(self):
        key = self.submit("legacy")
        self.rt.run(key)
        with self.rt.db:
            for table in ("external_receipt_checks", "usage", "task_controls"):
                self.rt.db.execute("DROP TABLE " + table)
            self.rt.db.execute("DELETE FROM events WHERE task_id=? AND kind='state' AND payload LIKE '%pending%'",
                               (key,))
        schema_version = self.rt.db.execute("PRAGMA schema_version").fetchone()[0]
        report = export(self.runtime, {key: True}, self.root / "old")
        self.assertEqual(self.rt.db.execute("PRAGMA schema_version").fetchone()[0], schema_version)
        self.assertEqual((report["receipt_conflicts"]["coverage"], report["attempt_coverage"]), (0, 0))
        self.assertIsNone(report["receipt_conflicts"]["open_operations"])
        self.assertEqual(report["fault_recovery"]["unknown_tasks"], 1)
        self.assertIsNone(report["fault_recovery"]["success_rate"])
        self.assertEqual(report["task_success_rate"], 1)

    def test_legacy_records_and_ambiguous_task_identity(self):
        row = {"success": True, "verifier_passed": True, "tool_calls": 1, "seconds": 2, "recoveries": 1}
        legacy = summarize([row, {**row, "recoveries": 0}])
        self.assertEqual(legacy["recovery_success_rate"], 1)
        self.assertEqual(legacy["fault_recovery"]["evidence_coverage"], 0.5)
        self.assertIsNone(legacy["fault_recovery"]["success_rate"])
        raw = self.root / "records.jsonl"
        raw.write_text((json.dumps({**row, "task_id": "same"}) + "\n") * 2)
        result = command("runtime_metrics", raw)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Duplicate task_id", result.stderr)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            summarize([{**row, "fault_observed": False}])
        labels = self.root / "labels.json"
        labels.write_text('{"same":true,"same":false}')
        output = self.root / "duplicate"
        result = command("runtime_export", self.runtime, labels, output)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Duplicate independent label", result.stderr)
        self.assertFalse(output.exists())

    def test_multiple_resumes_count_once_and_label_alone_cannot_prove_recovery(self):
        retried = self.submit("two-resumes")
        self.rt.run(retried, interrupt_after=0)
        self.rt.run(retried, interrupt_after=0)
        self.assertEqual(self.rt.run(retried)["state"], "succeeded")
        other = self.submit("no-resume")
        self.rt.run(other, interrupt_after=0)
        self.rt.cancel(other)
        rows = [export_record(self.rt, key, success=True) for key in (retried, other)]
        self.assertEqual([r["recoveries"] for r in rows], [2, 0])
        report = summarize(rows)
        self.assertEqual(report["task_success_rate"], 1)
        self.assertEqual((report["fault_recovery"]["faulted_tasks"], report["fault_recovery"]["resumed_tasks"],
                          report["fault_recovery"]["success_rate"]), (2, 1, 0.5))

    def test_partial_or_competing_reports_do_not_publish_mixed_labels(self):
        key = self.submit("publish", memory_subject="publication")
        self.rt.run(key)
        target = self.root / "shared"

        def fail_write(staged, rows, report):
            (staged / "records.jsonl").write_text("partial")
            raise OSError("injected write failure")

        with patch("rsi_agent.runtime_export.write_report", side_effect=fail_write):
            with self.assertRaisesRegex(OSError, "injected"):
                export(self.runtime, {key: True}, target, calibrate_memory=True)
        self.assertFalse(target.exists())
        with closing(sqlite3.connect(self.runtime / "memory.sqlite")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_observations").fetchone()[0], 0)

        barrier = threading.Barrier(2)

        def ready(staged, rows, report):
            write_report(staged, rows, report)
            barrier.wait(timeout=8)

        def publish(label):
            try:
                export(self.runtime, {key: label}, target, calibrate_memory=True)
            except FileExistsError:
                return None
            return label

        with patch("rsi_agent.runtime_export.write_report", side_effect=ready), ThreadPoolExecutor(2) as pool:
            winners = [value for value in pool.map(publish, (True, False)) if value is not None]
        self.assertEqual(len(winners), 1)
        self.assertEqual(json.loads((target / "records.jsonl").read_text())["success"], winners[0])
        self.assertEqual(json.loads((target / "summary.json").read_text())["task_success_rate"], float(winners[0]))
        with closing(sqlite3.connect(self.runtime / "memory.sqlite")) as db:
            self.assertEqual(db.execute("SELECT label FROM memory_observations").fetchall(), [(int(winners[0]),)])


if __name__ == "__main__":
    unittest.main()

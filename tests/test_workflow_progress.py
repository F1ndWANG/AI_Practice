"""Read-only evidence of DAG progress, including a live worker with a waiting verifier."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rsi_agent import durable
from rsi_agent.durable import Runtime
from rsi_agent.health_metrics import render
from rsi_agent.runtime_health import inspect
from rsi_agent.workflow_worker import WorkflowWorker
from rsi_agent.workflows import Workflows


def plan(*names):
    return {"nodes": [{"id": name, "source": "private input", "recipe": ["copy"],
                       "rules": [{"kind": "file"}]} for name in names]}


class WorkflowProgressTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.runtime = Runtime(self.root)
        self.addCleanup(self.runtime.close)
        self.graphs = Workflows(self.runtime)
        self.db = self.runtime.db

    def snapshot_at(self, now, threshold=None):
        with patch("rsi_agent.runtime_health.time.time", return_value=now):
            return inspect(self.root, stall_after_seconds=threshold)

    def test_waiting_verifier_alerts_with_recent_heartbeat_then_clears_on_completion(self):
        key = self.graphs.submit("live", plan("one"))
        entered, release, stop = threading.Event(), threading.Event(), threading.Event()
        original = durable.verify
        failures = []

        def hold_verdict(*args, **kwargs):
            entered.set()
            if not release.wait(15):
                raise TimeoutError("Test verifier was not released")
            return original(*args, **kwargs)

        def run_worker():
            local = Runtime(self.root)
            try:
                worker = WorkflowWorker(Workflows(local))
                worker.serve(stop_event=stop, poll_interval=0.01, heartbeat_interval=0.03, heartbeat_ttl=2,
                             on_cycle=lambda _: stop.set())
            except Exception as exc:
                failures.append(exc)
            finally:
                local.close()

        with patch.object(durable, "verify", hold_verdict):
            thread = threading.Thread(target=run_worker)
            thread.start()
            try:
                self.assertTrue(entered.wait(5), failures)
                first_beat = self.db.execute("SELECT heartbeat_at FROM workflow_workers").fetchone()[0]
                limit = time.monotonic() + 5
                while True:
                    report = inspect(self.root, stall_after_seconds=0.1)
                    heartbeat = self.db.execute("SELECT heartbeat_at FROM workflow_workers").fetchone()[0]
                    if report["workflows"]["progress"]["stalled"] == 1 and heartbeat > first_beat:
                        break
                    if time.monotonic() >= limit:
                        self.fail("No stall observed while the worker was heartbeating")
                    time.sleep(0.02)
                self.assertEqual(report["worker_liveness"], "recent_heartbeat")
                self.assertEqual(report["issues"], [{"kind": "stalled_workflows", "count": 1}])
                item, = report["workflows"]["progress"]["oldest_stalled"]
                self.assertEqual((item["workflow_id"], item["evidence"]), (key, "checkpoint"))
                health = [sys.executable, "-m", "rsi_agent.runtime_health", self.root, "--check",
                          "--stall-after-seconds", "0.1"]
                proc = subprocess.run(health + ["--format", "prometheus"], capture_output=True, text=True, timeout=5)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn('agent_runtime_issues{kind="stalled_workflows"} 1\n', proc.stdout)
                self.assertNotIn(key, proc.stdout)
                self.assertNotIn("private input", proc.stdout)
                self.assertFalse(inspect(self.root)["attention_required"])
            finally:
                release.set()
                thread.join(8)
                stop.set()
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertTrue(self.graphs.status(key)["passed"])
        proc = subprocess.run(health, capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        final = json.loads(proc.stdout)
        self.assertEqual(final["tasks"]["tool_calls"], 1)
        self.assertIsNone(final["workflows"]["progress"]["max_idle_seconds"])
        self.assertEqual(final["workflows"]["progress"]["stalled"], 0)

    def test_first_dispatch_is_atomic_and_survives_redispatch_before_node_admission(self):
        key = self.graphs.submit("unbound", plan("one"))
        self.db.execute("""CREATE TRIGGER reject_start BEFORE UPDATE OF state ON workflows
            WHEN NEW.state='running' BEGIN SELECT RAISE(ABORT,'start rejected'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.graphs.run(key)
        self.assertEqual(self.db.execute("SELECT count(*) FROM workflow_starts").fetchone()[0], 0)
        self.db.execute("DROP TRIGGER reject_start")
        self.db.commit()
        stop = threading.Event()
        seen = []

        def stop_before_submission(node, completed):
            seen.append(inspect(self.root, stall_after_seconds=10)["workflows"]["progress"])
            stop.set()
            return node["source"]

        with patch.object(self.graphs, "source", stop_before_submission):
            for now in (1000, 1010):
                stop.clear()
                with patch("time.time", return_value=now):
                    self.assertEqual(self.graphs.run(key, stop_event=stop)["state"], "incomplete")
        self.assertEqual(seen[0]["stalled"], 0)
        self.assertEqual(seen[1]["max_idle_seconds"], 10)
        self.assertEqual(seen[1]["oldest_stalled"][0]["evidence"], "workflow_started")
        self.assertEqual(self.db.execute("SELECT count(*) FROM tasks").fetchone()[0], 0)

    def test_legacy_graph_uses_first_submission_then_latest_committed_milestone_across_nodes(self):
        key = self.graphs.submit("legacy", plan("first", "second"))
        self.db.execute("DROP TABLE workflow_starts")
        self.db.execute("DROP INDEX events_task_kind")
        self.db.execute("UPDATE workflows SET state='running'")
        self.db.commit()
        tasks = []
        for name, now in (("first", 900), ("second", 980)):
            rules = [{"kind": "text", "expected": "different output"}] if name == "first" else [{"kind": "file"}]
            with patch("time.time", return_value=now):
                task = self.runtime.submit(name, "private input", ["copy", "copy"], rules, workflow=(key, name))
                tasks.append(task)
        with self.db, patch("time.time", return_value=999):
            self.runtime.event(tasks[0], "resume", {"step": 0})
            self.runtime.event(tasks[1], "tool_started", {"step": 0})
        before = self.snapshot_at(1000, 100)["workflows"]["progress"]
        self.assertEqual(before["stalled"], 1)
        self.assertEqual(before["oldest_stalled"][0]["evidence"], "first_submission")
        self.assertEqual(before["max_idle_seconds"], 100)

        # A second reader must never see progress for a rolled-back checkpoint.
        self.db.execute("BEGIN IMMEDIATE")
        self.runtime.event(tasks[0], "checkpoint", {"step": 1})
        self.assertEqual(self.snapshot_at(1000, 100)["workflows"]["progress"], before)
        self.db.rollback()
        with patch("time.time", return_value=1001):
            self.runtime.run(tasks[0], interrupt_after=1)
        checkpoint = self.snapshot_at(1005, 4)["workflows"]["progress"]
        self.assertEqual(checkpoint["oldest_stalled"][0]["evidence"], "checkpoint")
        self.assertEqual(checkpoint["max_idle_seconds"], 4)
        with patch("time.time", return_value=1006):
            self.runtime.run(tasks[1])
        after = self.snapshot_at(1007, 1)["workflows"]["progress"]
        self.assertEqual(after["max_idle_seconds"], 1)
        self.assertEqual(after["oldest_stalled"][0]["evidence"], "verification")
        self.assertFalse(self.snapshot_at(1007, 2)["attention_required"])
        # The next commit may have an earlier wall time after a clock adjustment.
        with patch("time.time", return_value=1003):
            self.assertEqual(self.runtime.run(tasks[0])["state"], "rejected")
        rejected = self.snapshot_at(1007, 4)["workflows"]["progress"]
        self.assertEqual(rejected["oldest_stalled"][0]["evidence"], "verification")
        self.assertEqual(rejected["max_idle_seconds"], 4)
        self.assertFalse(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='workflow_starts'").fetchone())

    def test_coverage_skips_suspended_graphs_and_limits_drilldown_without_losing_counts(self):
        names = ("backoff", "quarantine", "expired", "missing", "future", "pending", "completed")
        keys = {name: self.graphs.submit(name, plan("one")) for name in names}
        measured = [self.graphs.submit(str(i), plan("one")) for i in range(7)]
        worker = WorkflowWorker(self.graphs, max_errors=2, retry_base=20)
        with self.db:
            self.db.execute("UPDATE workflows SET state='running'")
            self.db.execute("UPDATE workflows SET state='pending' WHERE id=?", (keys["pending"],))
            self.db.execute("UPDATE workflows SET state='succeeded' WHERE id=?", (keys["completed"],))
            self.db.execute("INSERT INTO workflow_deadlines VALUES (?,?)", (keys["expired"], 1000))
            self.db.executemany("INSERT INTO workflow_starts VALUES (?,?)",
                                [(key, 900 + i) for i, key in enumerate(measured)] + [(keys["future"], 1001)])
        with patch("time.time", return_value=999):
            worker.record_failure(keys["backoff"], ValueError("private fault"))
            for _ in range(2):
                worker.record_failure(keys["quarantine"], ValueError("private fault"))
        report = self.snapshot_at(1000, 10)
        progress = report["workflows"]["progress"]
        self.assertEqual(progress["eligible_running"], 9)
        self.assertEqual(progress["missing_evidence"], 1)
        self.assertEqual(progress["clock_anomalies"], 1)
        self.assertEqual(progress["measured"], 7)
        self.assertEqual(progress["stalled"], 7)
        self.assertEqual([item["workflow_id"] for item in progress["oldest_stalled"]], measured[:5])
        self.assertEqual(progress["max_idle_seconds"], 100)
        self.assertIn('agent_runtime_issues{kind="stalled_workflows"} 7\n', render(report))
        unconfigured = self.snapshot_at(1000)
        self.assertIsNone(unconfigured["workflows"]["progress"]["stalled"])
        self.assertNotIn('agent_runtime_issues{kind="stalled_workflows"}', render(unconfigured))

    def test_rejects_invalid_windows_before_inspection(self):
        for threshold in (True, 0, -2, "30", float("nan"), float("inf"), 10**400):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "finite positive"):
                inspect(self.root, stall_after_seconds=threshold)
        self.assertIsNone(inspect(self.root)["workflows"]["progress"]["max_idle_seconds"])

    def test_schema_without_an_event_log_has_unknown_progress(self):
        self.db.execute("DROP TABLE events")
        report = inspect(self.root, stall_after_seconds=10)
        self.assertIsNone(report["workflows"]["progress"])
        self.assertNotIn('agent_runtime_issues{kind="stalled_workflows"}', render(report))
        self.assertFalse(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='events'").fetchone())


if __name__ == "__main__":
    unittest.main()

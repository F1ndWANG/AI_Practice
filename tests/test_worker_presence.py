"""Actual heartbeat threads, process exits and consistent health evidence."""

from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rsi_agent.durable import Runtime
from rsi_agent.runtime_health import inspect
from rsi_agent.worker_presence import WorkerPresence
from rsi_agent.workflow_worker import WorkflowWorker
from rsi_agent.workflows import Workflows


def queued(runtime):
    return Workflows(runtime).submit("waiting", {"nodes": [
        {"id": "one", "source": "input", "recipe": ["copy"], "rules": [{"kind": "file"}]}]})


def until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Heartbeat condition did not arrive")
        threading.Event().wait(0.01)


class WorkerPresenceTests(unittest.TestCase):
    def test_live_thread_refreshes_and_normal_exit_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            with WorkerPresence(directory, interval=0.02, ttl=0.2) as presence:
                first = runtime.db.execute("SELECT heartbeat_at FROM workflow_workers").fetchone()[0]
                until(lambda: runtime.db.execute("SELECT heartbeat_at FROM workflow_workers").fetchone()[0] > first)
                report = inspect(directory)
                self.assertEqual(report["worker_liveness"], "recent_heartbeat")
                self.assertEqual(report["workers"]["fresh"], 1)
                self.assertFalse(report["attention_required"])
            self.assertFalse(presence.thread.is_alive())
            with self.assertRaises(ValueError):
                presence.__enter__()
            report = inspect(directory)
            self.assertEqual(report["workers"]["stopped"], 1)
            self.assertEqual(report["worker_liveness"], "no_active_records")
            self.assertTrue(report["attention_required"])
            check = subprocess.run([sys.executable, "-m", "rsi_agent.runtime_health", directory, "--check"],
                                   capture_output=True, text=True, timeout=10)
            self.assertEqual(check.returncode, 1, check.stderr)
            runtime.close()

    def test_fresh_replacement_does_not_alert_for_historical_stale_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            with WorkerPresence(directory) as older:
                with WorkerPresence(directory) as newer:
                    self.assertNotEqual(older.worker_id, newer.worker_id)
                    runtime.db.execute("UPDATE workflow_workers SET heartbeat_at=?,expires_at=? WHERE worker_id=?",
                                       (time.time() - 20, time.time() - 5, older.worker_id))
                    runtime.db.commit()
                    report = inspect(directory)
                    self.assertEqual(report["workers"]["fresh"], 1)
                    self.assertEqual(report["workers"]["stale"], 1)
                    self.assertFalse(report["attention_required"])
                self.assertTrue(inspect(directory)["attention_required"])
            runtime.close()

    def test_hard_process_exit_becomes_stale_without_false_stop_acknowledgement(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            script = ("import os,sys; from rsi_agent.worker_presence import WorkerPresence; "
                      "p=WorkerPresence(sys.argv[1],interval=.02,ttl=.1); p.__enter__(); os._exit(17)")
            process = subprocess.run([sys.executable, "-c", script, directory],
                                     capture_output=True, text=True, timeout=10)
            self.assertEqual(process.returncode, 17, process.stderr)
            until(lambda: inspect(directory)["workers"]["stale"] == 1)
            report = inspect(directory)
            self.assertEqual(report["worker_liveness"], "stale_heartbeat")
            self.assertEqual(report["workers"]["stopped"], 0)
            self.assertTrue(report["attention_required"])
            self.assertEqual(runtime.db.execute("SELECT count(*) FROM tasks").fetchone()[0], 0)
            runtime.close()

    def test_heartbeat_continues_during_long_graph_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            started, release, stop = threading.Event(), threading.Event(), threading.Event()
            errors = []
            original = Workflows.execute_node

            def gate(self, *args):
                started.set()
                if not release.wait(5):
                    raise RuntimeError("Test did not release graph")
                return original(self, *args)

            def runner():
                local = Runtime(directory)
                try:
                    worker = WorkflowWorker(Workflows(local))
                    worker.serve(stop_event=stop, poll_interval=0.01,
                                 heartbeat_interval=0.02, heartbeat_ttl=0.2,
                                 on_cycle=lambda _: stop.set())
                except BaseException as error:
                    errors.append(error)
                finally:
                    local.close()

            with patch.object(Workflows, "execute_node", gate):
                thread = threading.Thread(target=runner)
                thread.start()
                try:
                    self.assertTrue(started.wait(5), errors)
                    first = runtime.db.execute("SELECT heartbeat_at FROM workflow_workers").fetchone()[0]
                    until(lambda: runtime.db.execute(
                        "SELECT heartbeat_at FROM workflow_workers").fetchone()[0] > first + 0.2)
                    self.assertEqual(inspect(directory)["workers"]["fresh"], 1)
                finally:
                    release.set()
                    thread.join(10)
                    stop.set()
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(inspect(directory)["workers"]["stopped"], 1)
            self.assertEqual(runtime.db.execute("SELECT sum(calls) FROM tasks").fetchone()[0], 1)
            runtime.close()

    def test_storage_errors_do_not_manufacture_fresh_heartbeats(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            with WorkerPresence(directory, interval=0.02, ttl=0.2) as presence:
                with patch.object(presence, "beat", side_effect=sqlite3.OperationalError("busy")) as beat:
                    until(lambda: beat.call_count > 0)
                    runtime.db.execute("UPDATE workflow_workers SET heartbeat_at=?,expires_at=?",
                                       (time.time() - 2, time.time() - 1))
                    runtime.db.commit()
                    self.assertEqual(inspect(directory)["workers"]["fresh"], 0)
                    self.assertEqual(inspect(directory)["workers"]["stale"], 1)
            runtime.close()

    def test_clock_rollback_is_not_mistaken_for_fresh_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            queued(runtime)
            with WorkerPresence(directory):
                runtime.db.execute("UPDATE workflow_workers SET heartbeat_at=?,expires_at=?",
                                   (time.time() + 100, time.time() + 120))
                runtime.db.commit()
                report = inspect(directory)
                self.assertEqual(report["worker_liveness"], "clock_anomaly")
                self.assertEqual(report["workers"]["fresh"], 0)
                self.assertEqual(report["workers"]["clock_anomalies"], 1)
            runtime.close()

    def test_error_exit_preserves_original_exception_and_records_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            with self.assertRaisesRegex(ValueError, "controller failed"):
                with WorkerPresence(directory):
                    raise ValueError("controller failed")
            self.assertEqual(runtime.db.execute("SELECT exit_reason FROM workflow_workers").fetchone()[0], "error")
            runtime.close()

    def test_validation_and_missing_database_do_not_initialize_a_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            for options in ({"interval": 0}, {"interval": True}, {"ttl": float("nan")},
                            {"interval": 1, "ttl": 1}, {"interval": float("inf")}):
                with self.assertRaises(ValueError):
                    WorkerPresence(directory, **options)
            with self.assertRaises(sqlite3.OperationalError):
                with WorkerPresence(directory):
                    pass
            self.assertFalse((Path(directory) / "runtime.sqlite").exists())


if __name__ == "__main__":
    unittest.main()

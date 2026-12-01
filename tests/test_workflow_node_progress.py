"""Node-level stall diagnostics under parallel execution, re-use and recovery."""

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from rsi_agent import durable, runtime_health
from rsi_agent.durable import Runtime
from rsi_agent.health_metrics import render
from rsi_agent.runtime_health import inspect
from rsi_agent.workflow_worker import WorkflowWorker
from rsi_agent.workflows import Workflows


class NodeProgressTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.rt = Runtime(self.root)
        self.addCleanup(self.rt.close)
        self.db = self.rt.db
        self.graphs = Workflows(self.rt)

    def graph(self, key, names):
        nodes = [{"id": name, "source": "private fixture", "recipe": ["copy"], "rules": [{"kind": "file"}]}
                 for name in names]
        graph = self.graphs.submit(key, {"nodes": nodes})
        with self.db:
            self.db.execute("UPDATE workflows SET state='running' WHERE id=?", (graph,))
        return graph

    def bind(self, graph, node, now):
        with patch("time.time", return_value=now):
            return self.rt.submit(graph + node, "private fixture", ["copy"], [{"kind": "file"}],
                                  workflow=(graph, node))

    def progress(self, now, threshold=10):
        with patch("time.time", return_value=now):
            return inspect(self.root, node_stall_after_seconds=threshold)["workflows"]["node_progress"]

    def test_parallel_verifier_is_visible_while_its_sibling_refreshes_graph_progress(self):
        slow, peer = "slow-branch", "peer-branch"
        nodes = [{"id": name, "source": name, "recipe": ["copy"], "rules": [{"kind": "text", "expected": name}]}
                 for name in (slow, peer)]
        nodes.append({"id": "join", "depends_on": [slow, peer], "source": "private join input", "recipe": ["copy"],
                      "rules": [{"kind": "file"}]})
        graph = self.graphs.submit("parallel", {"nodes": nodes})
        waiting = {name: threading.Event() for name in (slow, peer)}
        release = {name: threading.Event() for name in (slow, peer)}
        verify = durable.verify

        def gate_verdict(path, rule):
            name = rule.get("expected")
            if name in waiting:
                waiting[name].set()
                if not release[name].wait(30):
                    raise TimeoutError("Verifier gate was not released")
            return verify(path, rule)

        def run_graph():
            writer = Runtime(self.root)
            try:
                return Workflows(writer).run(graph, workers=2)
            finally:
                writer.close()

        clock = [time.time() - 60]
        cli = [sys.executable, "-m", "rsi_agent.runtime_health", self.root, "--check",
               "--stall-after-seconds", "30", "--node-stall-after-seconds", "30"]
        with patch("time.time", side_effect=lambda: clock[0]), patch.object(durable, "verify", gate_verdict):
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(run_graph)
                try:
                    for event in waiting.values():
                        self.assertTrue(event.wait(8))
                    clock[0] += 60
                    release[peer].set()
                    until = time.monotonic() + 5
                    while self.db.execute(
                        "SELECT state FROM workflow_nodes WHERE workflow_id=? AND node_id=?", (graph, peer)
                    ).fetchone()[0] != "succeeded":
                        if time.monotonic() >= until:
                            self.fail("Peer verdict did not commit")
                        time.sleep(0.01)
                    report = inspect(self.root, stall_after_seconds=30, node_stall_after_seconds=30)
                    self.assertEqual(report["workflows"]["progress"]["stalled"], 0)
                    self.assertEqual(report["issues"], [{"kind": "stalled_workflow_nodes", "count": 1}])
                    progress = report["workflows"]["node_progress"]
                    self.assertEqual(progress["eligible_nodes"], 1)
                    detail, = progress["oldest_stalled"]
                    self.assertEqual((detail["workflow_id"], detail["node_id"], detail["task_state"]),
                                     (graph, slow, "verifying"))
                    self.assertEqual((detail["evidence"], detail["idle_seconds"], detail["completed_steps"]),
                                     ("checkpoint", 60, 1))
                    self.assertFalse(inspect(self.root, stall_after_seconds=30)["attention_required"])
                    proc = subprocess.run(cli + ["--format", "prometheus"], capture_output=True, text=True, timeout=8)
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    self.assertIn('agent_runtime_issues{kind="stalled_workflow_nodes"} 1\n', proc.stdout)
                    self.assertIn('agent_runtime_issues{kind="stalled_workflows"} 0\n', proc.stdout)
                    for private in (slow, peer, graph, "private join input"):
                        self.assertNotIn(private, proc.stdout)
                finally:
                    for event in release.values():
                        event.set()
                self.assertTrue(result.result(timeout=10)["passed"])
        proc = subprocess.run(cli, capture_output=True, text=True, timeout=8)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        final = json.loads(proc.stdout)
        self.assertEqual(final["tasks"]["tool_calls"], 3)
        self.assertEqual(final["workflows"]["node_progress"]["stalled"], 0)

    def test_reused_task_keeps_independent_bindings_and_ignores_prebinding_checkpoints(self):
        graph = self.graph("reuse", ["first", "second"])
        args = ("shared", "fixture", ["copy", "copy"], [{"kind": "file"}])
        with patch("time.time", return_value=100):
            task = self.rt.submit(*args)
        # A clock correction puts a pre-admission checkpoint later in wall time.
        with patch("time.time", return_value=250):
            self.assertEqual(self.rt.run(task, interrupt_after=1)["state"], "interrupted")
        for name, now in (("first", 200), ("second", 207), ("first", 208)):
            with patch("time.time", return_value=now):
                self.rt.submit(*args, workflow=(graph, name))
        with self.db, patch("time.time", return_value=209):
            self.rt.transition(task, "running")
            self.rt.event(task, "resume", {"step": 1})
            self.rt.event(task, "tool_started", {"step": 1})
        summary = self.progress(210)
        self.assertEqual(summary["measured"], 2)
        detail, = summary["oldest_stalled"]
        self.assertEqual((detail["node_id"], detail["evidence"], detail["idle_seconds"]),
                         ("first", "binding_observed", 10))
        self.db.execute("BEGIN IMMEDIATE")
        with patch("time.time", return_value=210):
            self.rt.event(task, "checkpoint", {"step": 2})
        self.assertEqual(self.progress(210), summary)
        self.db.rollback()
        with patch("time.time", return_value=211):
            self.assertEqual(self.rt.run(task)["state"], "succeeded")
        self.assertEqual(self.progress(215)["eligible_nodes"], 0)

    def test_legacy_schema_stays_read_only_and_first_writer_observation_is_atomic(self):
        graph = self.graph("legacy", ["bound", "late"])
        self.bind(graph, "bound", 100)
        self.db.execute("DROP TABLE workflow_node_admissions")
        before = list(self.db.iterdump())
        unknown = self.progress(200)
        self.assertEqual((unknown["eligible_nodes"], unknown["missing_evidence"], unknown["stalled"]), (1, 1, 0))
        self.assertEqual(list(self.db.iterdump()), before)
        writer = Runtime(self.root)
        try:
            with patch("time.time", return_value=205):
                writer.submit(graph + "bound", "private fixture", ["copy"], [{"kind": "file"}], workflow=(graph, "bound"))
            self.assertEqual(self.progress(215)["max_idle_seconds"], 10)
            args = ("late", "private fixture", ["copy"], [{"kind": "file"}])
            writer.submit(*args, usage={"tokens": 1, "cost": 0, "evidence": {}})
            with self.assertRaisesRegex(ValueError, "usage is already bound"):
                writer.submit(*args, workflow=(graph, "late"), usage={"tokens": 2, "cost": 0, "evidence": {}})
            self.assertIsNone(self.db.execute("SELECT task_id FROM workflow_nodes WHERE node_id='late'").fetchone()[0])
            self.assertEqual(self.db.execute("SELECT count(*) FROM workflow_node_admissions").fetchone()[0], 1)
        finally:
            writer.close()

    def test_verdict_committed_between_graph_and_node_reads_appears_in_next_snapshot(self):
        graph = self.graph("snapshot", ["only"])
        task = self.bind(graph, "only", 100)
        read_graph = runtime_health.summarize_progress

        def finish_task_after_graph_read(*args):
            summary = read_graph(*args)
            self.assertEqual(self.rt.run(task)["state"], "succeeded")
            return summary

        thresholds = {"stall_after_seconds": 20, "node_stall_after_seconds": 20}
        with patch("time.time", return_value=120):
            with patch.object(runtime_health, "summarize_progress", finish_task_after_graph_read):
                before = inspect(self.root, **thresholds)["workflows"]
            after = inspect(self.root, **thresholds)["workflows"]
        self.assertEqual((before["progress"]["stalled"], before["node_progress"]["stalled"]), (1, 1))
        self.assertEqual(before["node_progress"]["oldest_stalled"][0]["task_state"], "pending")
        self.assertEqual((after["progress"]["stalled"], after["node_progress"]["eligible_nodes"]), (0, 0))

    def test_coverage_exclusions_clock_anomalies_and_bounded_details(self):
        names = ["n" + str(i) for i in range(7)]
        extras = ["future", "regressed", "missing", "terminal", "blocked", "unbound"]
        graph = self.graph("many", names + extras)
        for name in names + extras[:-1]:
            task = self.bind(graph, name, 1100 if name == "future" else 900)
            if name == "regressed":
                with self.db, patch("time.time", return_value=899):
                    self.rt.event(task, "checkpoint", {"step": 1})
        with self.db:
            self.db.execute("DELETE FROM workflow_node_admissions WHERE node_id='missing'")
            self.db.execute("UPDATE tasks SET state='cancelled' WHERE id="
                            "(SELECT task_id FROM workflow_nodes WHERE node_id='terminal')")
            self.db.execute("UPDATE workflow_nodes SET state='blocked' WHERE node_id='blocked'")
        worker = WorkflowWorker(self.graphs, max_errors=2, retry_base=30)
        for kind in ("backoff", "quarantine", "expired", "pending"):
            other = self.graph(kind, ["excluded"])
            self.bind(other, "excluded", 900)
            with self.db, patch("time.time", return_value=999):
                if kind in ("backoff", "quarantine"):
                    worker.record_failure(other, ValueError("fault"))
                    if kind == "quarantine":
                        worker.record_failure(other, ValueError("fault"))
                elif kind == "expired":
                    self.db.execute("INSERT INTO workflow_deadlines VALUES (?,?)", (other, 1000))
                else:
                    self.db.execute("UPDATE workflows SET state='pending' WHERE id=?", (other,))
        progress = self.progress(1000)
        self.assertEqual((progress["eligible_nodes"], progress["measured"], progress["clock_anomalies"],
                          progress["missing_evidence"], progress["stalled"]), (10, 7, 2, 1, 7))
        self.assertEqual([item["node_id"] for item in progress["oldest_stalled"]], names[:5])
        with patch("time.time", return_value=1000):
            metrics = render(inspect(self.root))
        self.assertIn('agent_runtime_workflow_node_progress{kind="missing_evidence"} 1\n', metrics)
        self.assertIn('agent_runtime_workflow_node_max_idle_seconds 100', metrics)
        self.assertNotIn('agent_runtime_issues{kind="stalled_workflow_nodes"}', metrics)
        for invalid in (True, 0, -1, float("nan"), float("inf"), "10", 10**400):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "node_stall_after_seconds"):
                inspect(self.root, node_stall_after_seconds=invalid)


if __name__ == "__main__":
    unittest.main()

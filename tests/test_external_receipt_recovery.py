"""Crash a workflow process at the remote, receipt and checkpoint boundaries."""

import hashlib
import json
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from rsi_agent import effect_service, external_effects, runtime_health
from rsi_agent.durable import Runtime
from rsi_agent.receipt_reconciliation import history, reconcile
from rsi_agent.runtime_traces import build
from rsi_agent.task_worker import drain
from rsi_agent.workflows import Workflows


CRASH_WORKER = """
import os, signal, sys
from rsi_agent import durable, external_effects
from rsi_agent.workflows import Workflows

root, graph, boundary = sys.argv[1:]
if boundary == 'after_confirmation':
    module, method = durable, 'execute_external'
else:
    module, method = external_effects, 'json_process'
original = getattr(module, method)
def die(*args, **kwargs):
    if boundary != 'before_gateway':
        original(*args, **kwargs)
    os.kill(os.getpid(), signal.SIGKILL)
setattr(module, method, die)
Workflows(durable.Runtime(root)).run(graph, workers=1)
"""


class ReceiptRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runtime"
        self.receiver = Path(tmp.name) / "receiver.sqlite"
        effect_service.initialize(self.receiver)
        self.requests = []
        self.get_override = None
        self.put_override = None
        fixture = self

        class Service(effect_service.handler(self.receiver)):
            def do_GET(self):
                fixture.requests.append((self.command, self.headers["traceparent"]))
                if fixture.get_override is not None:
                    self.reply(*fixture.get_override)
                else:
                    super().do_GET()

            def do_PUT(self):
                fixture.requests.append((self.command, self.headers["traceparent"]))
                if fixture.put_override is not None:
                    self.reply(*fixture.put_override)
                else:
                    super().do_PUT()

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
        except PermissionError:
            self.skipTest("Host sandbox forbids local HTTP servers")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.origin = f"http://127.0.0.1:{server.server_port}"
        self.rt = Runtime(self.root, permissions={"tools": ["http_write"], "origins": [self.origin]})
        self.addCleanup(self.rt.close)
        self.graphs = Workflows(self.rt)

    def graph(self, name, task_limit=1, graph_limit=1, peers=()):
        nodes = []
        for counter in (name, *peers):
            source = json.dumps({"url": self.origin + "/operations", "payload": {"name": counter, "amount": 1}})
            nodes.append({"id": counter, "source": source, "recipe": ["http_write"],
                          "limits": {"max_calls": task_limit, "timeout_seconds": 8},
                          "rules": [{"kind": "data", "expected_fields": {"result": {"name": counter, "value": 1}}}]})
        return self.graphs.submit(name, {"limits": {"max_tool_calls": graph_limit}, "nodes": nodes})

    def crash(self, graph, boundary):
        proc = subprocess.run([sys.executable, "-c", CRASH_WORKER, str(self.root), graph, boundary],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, -signal.SIGKILL, proc.stderr)
        task = self.graphs.status(graph)["nodes"][0]["task_id"]
        self.assertEqual(self.rt.status(task)["next_step"], 0)
        return task

    def methods(self):
        return [method for method, _ in self.requests]

    def value(self, name):
        with closing(sqlite3.connect(self.receiver)) as db:
            row = db.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()
            return row[0] if row else 0

    def changed_receipt(self, task, name):
        original = json.loads(self.rt.db.execute(
            "SELECT receipt FROM external_effects WHERE task_id=?", (task,)).fetchone()[0])
        self.get_override = (200, {**original, "result": {"name": name, "value": 2}})
        return reconcile(self.rt, task, 0)

    def test_crashed_task_with_conflicting_cache_waits_for_positive_evidence(self):
        graph = self.graph("cached")
        task = self.crash(graph, "after_confirmation")
        conflict = self.changed_receipt(task, "cached")
        check_id = conflict["check_id"]
        self.assertEqual(conflict["open_conflict_check_id"], check_id)
        baseline = self.rt.status(task)
        self.assertEqual(baseline["external_operations"][0]["open_conflict_check_id"], check_id)
        for reply in ((404, {}), (503, {})):
            self.get_override = reply
            self.assertEqual(reconcile(self.rt, task, 0)["open_conflict_check_id"], check_id)
        status = subprocess.run([sys.executable, "-m", "rsi_agent.runtime_health", str(self.root), "--check"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(status.returncode, 1, status.stderr)
        summary = json.loads(status.stdout)
        self.assertEqual(summary["issues"], [{"kind": "open_receipt_conflicts", "count": 1}])
        self.assertEqual(summary["external_effects"]["conflicts"]["sample"][0]["check_id"], check_id)
        self.requests.clear()
        resume = subprocess.run([sys.executable, "-m", "rsi_agent.durable", str(self.root), "resume", task],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(resume.returncode, 1)
        self.assertIn(f"step 0, check {check_id}", resume.stderr)
        self.assertNotIn("Traceback", resume.stderr)
        held = self.graphs.run(graph)
        self.assertEqual(held["nodes"][0]["state"], "blocked")
        self.assertEqual(self.rt.status(task), baseline)
        self.assertEqual(self.requests, [])
        # Draining the queue still executes an unrelated task.
        self.get_override = None
        other = self.rt.submit("other", json.dumps({"url": self.origin + "/operations",
                               "payload": {"name": "other", "amount": 1}}), ["http_write"], [{"kind": "file"}])
        drained = {item["id"]: item for item in drain(self.rt)["tasks"]}
        self.assertEqual(drained[other]["state"], "succeeded")
        self.assertIn(f"check {check_id}", drained[task]["blocked_reason"])
        self.assertEqual(self.methods(), ["GET", "PUT"])
        self.requests.clear()
        self.assertIsNone(reconcile(self.rt, task, 0)["open_conflict_check_id"])
        self.assertEqual(self.methods(), ["GET"])
        self.requests.clear()
        done = self.graphs.run(graph)
        self.assertTrue(done["passed"])
        self.assertEqual((done["tool_budget"]["used"], self.rt.status(task)["calls"], self.value("cached")), (1, 1, 1))
        self.assertEqual(self.requests, [])
        self.assertEqual(runtime_health.inspect(self.root)["external_effects"]["conflicts"]["open"], 0)

    def test_unresolved_execution_409_blocks_rewrite_and_confirmation_releases_worker(self):
        graph = self.graph("write-conflict", 2, 2)
        task = self.crash(graph, "before_gateway")
        self.put_override = (409, {})
        self.assertFalse(self.graphs.run(graph)["passed"])
        self.assertEqual(self.methods(), ["GET", "PUT"])
        failed = self.rt.status(task)
        self.assertEqual((failed["retryable"], failed["calls"]), (0, 2))
        conflict = history(self.root, task, 0)["open_conflict"]
        self.assertEqual((conflict["source"], conflict["traceparent"]), ("execution", self.requests[1][1]))
        self.assertEqual(conflict["reason"], "service_conflict")
        self.put_override = None
        self.requests.clear()
        self.assertEqual(reconcile(self.rt, task, 0)["outcome"], "not_found")
        self.assertFalse(self.graphs.run(graph)["passed"])
        self.assertEqual(self.rt.status(task)["attempts"], failed["attempts"])
        self.assertEqual(self.methods(), ["GET"])
        self.assertEqual(self.value("write-conflict"), 0)
        operation = external_effects.operation_key(task, 0)
        effect_service.apply(self.receiver, operation, external_effects.encode({"name": "write-conflict", "amount": 1}))
        self.assertIsNone(reconcile(self.rt, task, 0)["open_conflict_check_id"])
        self.assertEqual(self.rt.status(task)["retryable"], 1)
        self.requests.clear()
        self.assertTrue(self.graphs.run(graph, max_attempts=3)["passed"])
        self.assertEqual((self.methods(), self.value("write-conflict"), self.rt.status(task)["calls"]), ([], 1, 2))

    def test_completed_parent_with_conflict_cannot_feed_pending_child(self):
        nodes = [{"id": name, "source": json.dumps({"url": self.origin + "/operations",
                  "payload": {"name": name, "amount": 1}}), "recipe": ["http_write"], "rules": [{"kind": "file"}]}
                 for name in ("parent", "child")]
        nodes[1]["depends_on"] = ["parent"]
        graph = self.graphs.submit("dependent", {"nodes": nodes})
        self.assertEqual(self.graphs.execute_node(graph, nodes[0], nodes[0]["source"], 3)[0], "succeeded")
        task = self.graphs.status(graph)["nodes"][0]["task_id"]
        self.changed_receipt(task, "parent")
        self.requests.clear()
        blocked = self.graphs.run(graph)
        self.assertEqual([n["state"] for n in blocked["nodes"]], ["blocked", "blocked"])
        self.assertIsNone(blocked["nodes"][1]["task_id"])
        self.assertEqual(self.rt.status(task)["state"], "succeeded")
        self.assertEqual(self.requests, [])
        self.get_override = None
        reconcile(self.rt, task, 0)
        self.assertTrue(self.graphs.run(graph)["passed"])
        self.assertEqual((self.value("parent"), self.value("child")), (1, 1))

    def test_cancellation_and_deadline_still_settle_a_task_with_an_open_conflict(self):
        for terminal in ("cancelled", "timed_out"):
            with self.subTest(terminal=terminal):
                self.get_override = None
                graph = self.graph(terminal)
                task = self.crash(graph, "after_confirmation")
                conflict = self.changed_receipt(task, terminal)
                if terminal == "cancelled":
                    self.rt.cancel(task)
                else:
                    with self.rt.db:
                        self.rt.db.execute("UPDATE task_controls SET deadline_at=0 WHERE task_id=?", (task,))
                self.requests.clear()
                self.assertEqual(self.rt.run(task)["state"], terminal)
                self.assertEqual(self.rt.run(task)["state"], terminal)
                self.assertEqual(history(self.root, task, 0)["open_conflict"]["check_id"], conflict["check_id"])
                self.assertEqual(self.requests, [])

    def test_bound_descendant_cannot_resume_through_a_disputed_shared_ancestor(self):
        nodes = []
        for name, parents in (("origin", []), ("left", ["origin"]), ("right", ["origin"]), ("leaf", ["left", "right"])):
            nodes.append({"id": name, "source": json.dumps({"url": self.origin + "/operations",
                          "payload": {"name": name, "amount": 1}}), "depends_on": parents,
                          "recipe": ["http_write"], "rules": [{"kind": "file"}]})
        graph = self.graphs.submit("diamond", {"nodes": nodes})
        for node in nodes[:3]:
            self.assertEqual(self.graphs.execute_node(graph, node, node["source"], 3)[0], "succeeded")
        last = nodes[-1]
        leaf = self.rt.submit(f"workflow:{graph}:node:leaf", last["source"], last["recipe"], last["rules"],
                              workflow=(graph, "leaf"))
        ancestor = self.graphs.status(graph)["nodes"][0]["task_id"]
        self.changed_receipt(ancestor, "origin")
        self.requests.clear()
        with self.assertRaisesRegex(RuntimeError, ancestor):
            self.rt.run(leaf)
        self.assertEqual(self.rt.status(leaf)["attempts"], 0)
        blocked = self.graphs.run(graph)
        self.assertEqual(blocked["nodes"][-1]["state"], "blocked")
        self.assertEqual(self.requests, [])
        self.get_override = None
        reconcile(self.rt, ancestor, 0)
        self.assertTrue(self.graphs.run(graph)["passed"])
        self.assertEqual([self.value(n["id"]) for n in nodes], [1, 1, 1, 1])

    def test_conflict_between_scheduling_and_binding_blocks_only_the_dependent(self):
        nodes = [{"id": name, "source": json.dumps({"url": self.origin + "/operations",
                  "payload": {"name": name, "amount": 1}}), "recipe": ["http_write"], "rules": [{"kind": "file"}]}
                 for name in ("upstream", "dependent", "independent")]
        nodes[1]["depends_on"] = ["upstream"]
        graph = self.graphs.submit("admission-race", {"nodes": nodes})
        self.graphs.execute_node(graph, nodes[0], nodes[0]["source"], 3)
        upstream = self.graphs.status(graph)["nodes"][0]["task_id"]
        with self.rt.db:
            # A pre-upgrade graph has its immutable plan and existing task bindings.
            self.rt.db.execute("DELETE FROM workflow_dependency_edges")
            self.rt.db.execute("DELETE FROM workflow_dependency_index")
        submit = Runtime.submit

        def before_bind(runtime, *args, **kwargs):
            if kwargs["workflow"][1] == "dependent":
                receipt = json.loads(runtime.db.execute(
                    "SELECT receipt FROM external_effects WHERE task_id=?", (upstream,)).fetchone()[0])
                self.get_override = (200, {**receipt, "result": {"value": 77}})
                self.assertEqual(reconcile(runtime, upstream, 0)["outcome"], "conflict")
                self.get_override = None
            return submit(runtime, *args, **kwargs)

        with patch.object(Runtime, "submit", before_bind):
            held = self.graphs.run(graph, workers=1)
        self.assertFalse(held["cancel_requested"])
        self.assertEqual([n["state"] for n in held["nodes"]], ["succeeded", "blocked", "succeeded"])
        self.assertIsNone(held["nodes"][1]["task_id"])
        self.assertFalse(self.rt.db.execute("SELECT 1 FROM workflow_node_admissions WHERE node_id='dependent'").fetchone())
        self.assertEqual((self.value("dependent"), self.value("independent")), (0, 1))
        reconcile(self.rt, upstream, 0)
        self.assertTrue(self.graphs.run(graph)["passed"])

    def test_recover_applied_write_with_single_task_and_workflow_call(self):
        for boundary in ("after_gateway", "after_confirmation"):
            with self.subTest(boundary=boundary):
                self.requests.clear()
                graph = self.graph(boundary)
                task = self.crash(graph, boundary)
                self.assertEqual(self.methods(), ["GET", "PUT"])
                self.assertEqual(self.value(boundary), 1)
                cached = boundary == "after_confirmation"
                self.assertEqual(self.rt.status(task)["external_operations"][0]["state"],
                                 "confirmed" if cached else "intent")
                self.requests.clear()
                proc = subprocess.run([sys.executable, "-m", "rsi_agent.workflows", str(self.root), "run", graph],
                                      capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(json.loads(proc.stdout)["tool_budget"]["used"], 1)
                self.assertEqual(self.methods(), [] if cached else ["GET"])
                self.assertEqual(self.value(boundary), 1)
                state = self.rt.status(task)
                self.assertEqual((state["state"], state["next_step"], state["calls"]), ("succeeded", 1, 1))
                events = self.rt.db.execute("SELECT kind,payload FROM events WHERE task_id=? ORDER BY seq",
                                            (task,)).fetchall()
                kinds = [event["kind"] for event in events]
                self.assertEqual(kinds.count("tool_started"), 1)
                self.assertEqual(kinds.count("checkpoint"), 1)
                self.assertEqual(kinds.count("external_receipt_reused"), int(cached))
                source, = [json.loads(event["payload"])["source"] for event in events
                           if event["kind"] == "external_confirmed"]
                self.assertEqual(source, "put" if cached else "get")
                trace = build(self.rt, state)
                lookups = [s for s in trace["spans"] if s["name"] == "agent.external.receipt_lookup"]
                self.assertEqual(len(lookups), 0 if cached else 1)
                if not cached:
                    self.assertEqual(lookups[0]["traceparent"], self.requests[0][1])
                    self.assertEqual(lookups[0]["attributes"]["agent.lookup.result"], "found")

    def test_absent_receipt_requires_both_budgets_before_another_put(self):
        for name, task_limit, graph_limit in (("task-limit", 1, 2), ("graph-limit", 2, 1), ("retry", 2, 2)):
            with self.subTest(name=name):
                self.requests.clear()
                graph = self.graph(name, task_limit, graph_limit)
                task = self.crash(graph, "before_gateway")
                self.assertEqual(self.methods(), [])
                result = self.graphs.run(graph)
                allowed = name == "retry"
                self.assertEqual(result["passed"], allowed, result)
                self.assertEqual(self.methods(), ["GET", "PUT"] if allowed else ["GET"])
                self.assertEqual(self.value(name), int(allowed))
                self.assertEqual(result["tool_budget"]["used"], 2 if allowed else 1)
                state = self.rt.status(task)
                self.assertEqual(state["calls"], 2 if allowed else 1)
                if not allowed:
                    self.assertIn("budget exhausted", state["error"])
                    self.assertFalse(state["retryable"])
                trace = build(self.rt, state)
                lookup, = [s for s in trace["spans"] if s["name"] == "agent.external.receipt_lookup"]
                self.assertEqual(lookup["attributes"]["agent.lookup.result"], "absent")
                self.assertEqual(lookup["traceparent"], self.requests[0][1])
                self.assertEqual(lookup["status"], "OK")

    def test_invalid_get_is_never_treated_as_absence(self):
        for name, reply in (("null", (200, None)), ("mismatch", (200, {"status": "succeeded"})),
                            ("conflict", (409, {"error": "conflicting key"}))):
            with self.subTest(name=name):
                graph = self.graph(name, 3, 3)
                task = self.crash(graph, "before_gateway")
                self.requests.clear()
                self.get_override = reply
                self.assertFalse(self.graphs.run(graph)["passed"])
                self.assertEqual(self.methods(), ["GET"])
                self.assertEqual(self.value(name), 0)
                status = self.rt.status(task)
                self.assertEqual((status["calls"], status["next_step"], status["retryable"]), (1, 0, 0))
                self.assertEqual(status["external_operations"][0]["state"], "uncertain")

    def test_invalid_cached_receipt_cannot_publish_checkpoint_or_trigger_write(self):
        graph = self.graph("corrupt", 3, 3)
        task = self.crash(graph, "after_confirmation")
        with self.rt.db:
            self.rt.db.execute("UPDATE external_effects SET receipt=? WHERE task_id=?",
                               (json.dumps({"status": "succeeded", "idempotency_key": "other"}), task))
        self.requests.clear()
        self.assertFalse(self.graphs.run(graph)["passed"])
        self.assertEqual(self.methods(), [])
        self.assertEqual(self.value("corrupt"), 1)
        status = self.rt.status(task)
        self.assertEqual((status["calls"], status["next_step"]), (1, 0))
        self.assertIn("matching", status["error"])

    def test_intent_audit_failure_rolls_back_both_charges_before_network_io(self):
        graph = self.graph("atomic")
        self.rt.db.execute("""CREATE TRIGGER fail_intent BEFORE INSERT ON events WHEN NEW.kind='external_intent'
                              BEGIN SELECT RAISE(ABORT,'injected intent failure'); END""")
        self.rt.db.commit()
        result = self.graphs.run(graph)
        self.assertFalse(result["passed"])
        self.assertEqual(result["tool_budget"]["used"], 0)
        task = result["nodes"][0]["task_id"]
        status = self.rt.status(task)
        self.assertEqual((status["calls"], status["external_operations"]), (0, []))
        self.assertEqual(self.rt.db.execute("SELECT count(*) FROM events WHERE kind='tool_started'").fetchone()[0], 0)
        self.assertEqual(self.methods(), [])

    def test_cancellation_after_lookup_prevents_retry_even_with_budget(self):
        graph = self.graph("cancel", 2, 2)
        task = self.crash(graph, "before_gateway")
        run_gateway = external_effects.run_gateway

        def cancel_on_absence(*args):
            result = run_gateway(*args)
            if result is None:
                self.rt.cancel(task)
            return result

        with patch.object(external_effects, "run_gateway", cancel_on_absence):
            self.assertEqual(self.rt.run(task)["state"], "cancelled")
        self.assertEqual(self.methods(), ["GET"])
        self.assertEqual(self.value("cancel"), 0)
        self.assertEqual(self.rt.status(task)["calls"], 1)
        self.assertEqual(self.graphs.status(graph)["tool_budget"]["used"], 1)

    def test_recovery_lookup_and_retry_share_one_timeout(self):
        graph = self.graph("timeout", 2, 2)
        task = self.crash(graph, "before_gateway")
        run_gateway = external_effects.run_gateway
        with patch.object(external_effects, "time") as clock:
            clock.monotonic.return_value = 100

            def consume_window(*args):
                result = run_gateway(*args)
                clock.monotonic.return_value = 108
                return result

            with patch.object(external_effects, "run_gateway", consume_window):
                result = self.rt.run(task)
        self.assertEqual(result["state"], "failed")
        self.assertIn("timed out", result["error"])
        self.assertEqual(self.methods(), ["GET"])
        self.assertEqual(self.value("timeout"), 0)
        self.assertEqual(self.rt.status(task)["calls"], 1)

    def test_parallel_node_spends_last_shared_call_during_receipt_lookup(self):
        graph = self.graph("recovering", 2, 2, peers=("sibling",))
        task = self.crash(graph, "before_gateway")
        lookup_done, sibling_done = threading.Event(), threading.Event()
        execute_node = Workflows.execute_node
        run_gateway = external_effects.run_gateway

        def schedule(graphs, workflow_id, node, source, max_attempts):
            if node["id"] != "sibling":
                return execute_node(graphs, workflow_id, node, source, max_attempts)
            if not lookup_done.wait(5):
                raise RuntimeError("Recovery lookup did not occur")
            try:
                return execute_node(graphs, workflow_id, node, source, max_attempts)
            finally:
                sibling_done.set()

        def let_sibling_finish(*args):
            result = run_gateway(*args)
            if result is None:
                lookup_done.set()
                if not sibling_done.wait(5):
                    raise RuntimeError("Sibling did not finish")
            return result

        with patch.object(Workflows, "execute_node", schedule):
            with patch.object(external_effects, "run_gateway", let_sibling_finish):
                result = self.graphs.run(graph, workers=2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["tool_budget"]["used"], 2)
        self.assertEqual(self.rt.status(task)["calls"], 1)
        self.assertIn("Workflow tool call budget exhausted", self.rt.status(task)["error"])
        self.assertEqual((self.value("recovering"), self.value("sibling")), (0, 1))
        self.assertEqual(self.methods(), ["GET", "GET", "PUT"])

    def test_explicit_resume_of_previous_budget_failure_reuses_legacy_confirmation(self):
        graph = self.graph("legacy")
        task = self.crash(graph, "after_confirmation")
        with self.rt.db:
            self.rt.transition(task, "failed")
            self.rt.db.execute("UPDATE tasks SET error='Tool call budget exhausted' WHERE id=?", (task,))
            old_event = self.rt.db.execute("SELECT seq,payload FROM events WHERE task_id=? AND kind='external_confirmed'",
                                           (task,)).fetchone()
            legacy = json.loads(old_event["payload"])
            del legacy["source"]
            self.rt.db.execute("UPDATE events SET payload=? WHERE seq=?", (json.dumps(legacy), old_event["seq"]))
        self.requests.clear()
        proc = subprocess.run([sys.executable, "-m", "rsi_agent.durable", str(self.root), "resume", task],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["calls"], 1)
        self.assertEqual(self.methods(), [])
        self.assertEqual(self.value("legacy"), 1)
        self.assertTrue(self.graphs.run(graph)["passed"])

    def test_legacy_gateway_receipt_and_body_free_lookup(self):
        body = external_effects.encode({"name": "legacy-gateway", "amount": 1})
        operation = "a" * 64
        payload = {"body": body.decode(), "digest": hashlib.sha256(body).hexdigest(), "operation": operation,
                   "url": self.origin + "/operations/" + operation, "timeout": 5, "max_bytes": 4096}
        context = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
        proc = subprocess.run([sys.executable, "-m", "rsi_agent.external_effects"],
                              input=json.dumps({**payload, "traceparent": context}),
                              capture_output=True, text=True, timeout=8)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bare_receipt = json.loads(proc.stdout)
        self.assertEqual(bare_receipt["idempotency_key"], operation)
        with patch.object(external_effects, "json_process", wraps=external_effects.json_process) as child:
            result = external_effects.run_gateway(payload, "lookup", context, time.monotonic() + 5, None)
            self.assertNotIn("body", child.call_args.args[1])
        self.assertEqual(result, ("get", bare_receipt))
        with patch.object(external_effects, "json_process", return_value=bare_receipt):
            result = external_effects.run_gateway(payload, "apply", context, time.monotonic() + 5, None)
        self.assertEqual(result, ("legacy_gateway", bare_receipt))
        self.assertEqual(self.methods(), ["GET", "PUT", "GET"])
        self.assertEqual(self.value("legacy-gateway"), 1)


if __name__ == "__main__":
    unittest.main()

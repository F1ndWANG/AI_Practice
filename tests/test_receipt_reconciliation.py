"""Exercise independent receipt checks across a real HTTP and process boundary."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from rsi_agent import durable, effect_service, external_effects, health_metrics, runtime_health
from rsi_agent.receipt_reconciliation import history, reconcile
from rsi_agent.runtime_export import export
from rsi_agent.runtime_planning import export_record
from rsi_agent.runtime_traces import build
from rsi_agent.workflows import Workflows


class OperatorReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runtime"
        self.receiver = Path(tmp.name) / "receiver.sqlite"
        effect_service.initialize(self.receiver)
        self.requests = []
        self.override = None
        self.reject = self.hold = self.slow_get = False
        self.applied, self.release = threading.Event(), threading.Event()
        fixture = self

        class Service(effect_service.handler(self.receiver)):
            def do_GET(self):
                fixture.requests.append(("GET", self.headers.get("traceparent"), self.headers.get("Content-Length")))
                if fixture.slow_get:
                    fixture.release.wait(8)
                if fixture.override is None:
                    super().do_GET()
                else:
                    self.reply(*fixture.override)

            def do_PUT(self):
                fixture.requests.append(("PUT", self.headers.get("traceparent"), self.headers.get("Content-Length")))
                if fixture.reject:
                    self.reply(503, {})
                else:
                    super().do_PUT()

            def reply(self, status, value):
                if self.command == "PUT" and status == 200 and fixture.hold:
                    fixture.applied.set()  # The receiver's SQLite transaction has committed.
                    fixture.release.wait(15)
                try:
                    super().reply(status, value)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The cancelled gateway may already have closed its socket.

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
        except PermissionError:
            self.skipTest("Host sandbox forbids local HTTP servers")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.origin = f"http://127.0.0.1:{server.server_port}"
        self.rt = durable.Runtime(self.root, permissions={"tools": ["copy", "http_write"], "origins": [self.origin]})
        self.addCleanup(self.rt.close)

    def source(self, name):
        return json.dumps({"url": self.origin + "/operations", "payload": {"name": name, "amount": 1}})

    def unresolved(self, name, recipe=("http_write",), source=None, **limits):
        key = self.rt.submit(name, self.source(name) if source is None else source, list(recipe),
                             [{"kind": "file"}], limits={"concurrency": 1, "max_calls": len(recipe), **limits})
        self.reject = True
        try:
            self.assertEqual(self.rt.run(key)["state"], "failed")
        finally:
            self.reject = False
        self.assertEqual(self.rt.cancel(key)["state"], "cancelled")
        self.assertEqual(self.rt.status(key)["external_operations"][0]["state"], "uncertain")
        self.requests.clear()
        return key

    def cli(self, key, *args, root=None):
        return subprocess.run([sys.executable, "-m", "rsi_agent.durable", str(root or self.root),
                               "reconcile", key, *args], capture_output=True, text=True, timeout=12)

    def test_report_reads_receipt_conflicts_labels_and_population_at_one_point(self):
        keys, labels = [], {}
        for name in ("first", "second"):
            key = self.rt.submit(name, self.source(name), ["http_write"], [{"kind": "file"}])
            self.assertEqual(self.rt.run(key)["state"], "succeeded")
            keys.append(key)
            with closing(sqlite3.connect(self.receiver)) as db:
                labels[key] = db.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()[0] == 1
        receipt = json.loads(self.rt.db.execute("SELECT receipt FROM external_effects WHERE task_id=?", (keys[1],)).fetchone()[0])
        self.override = (200, {**receipt, "result": {"name": "second", "value": 7}})

        def after_first(snapshot, key, *, success):
            self.assertEqual(snapshot.db.execute("PRAGMA query_only").fetchone()[0], 1)
            row = export_record(snapshot, key, success=success)
            if key == keys[0]:
                self.assertEqual(reconcile(self.rt, keys[1], 0)["outcome"], "conflict")
                self.rt.cancel(self.rt.submit("unlabeled", "new task", ["copy"], [{"kind": "file"}]))
            return row

        prefix = self.root.parent
        with patch("rsi_agent.runtime_export.export_record", side_effect=after_first):
            before = export(self.root, labels, prefix / "before")
        during = export(self.root, labels, prefix / "during")
        self.assertEqual((before["receipt_conflicts"]["open_operations"], before["population"]["terminal_tasks"]), (0, 2))
        self.assertEqual((during["receipt_conflicts"]["open_operations"], during["population"]["terminal_tasks"]), (1, 3))
        self.assertEqual(during["receipt_conflicts"]["labeled_successes"], 1)
        self.assertEqual(during["population"]["label_coverage"], 2/3)
        self.override = (404, {})
        self.assertEqual(reconcile(self.rt, keys[1], 0)["outcome"], "not_found")
        self.assertEqual(export(self.root, labels, prefix / "absent"), during)
        self.override = None
        self.assertEqual(reconcile(self.rt, keys[1], 0)["outcome"], "confirmed")
        after = export(self.root, labels, prefix / "after")
        self.assertEqual(after["receipt_conflicts"], before["receipt_conflicts"])
        for field in ("task_success_rate", "verifier_confusion", "p95_end_to_end_seconds", "mean_tool_calls"):
            self.assertEqual(before[field], during[field])
            self.assertEqual(during[field], after[field])

    def test_reconcile_after_receiver_commits_and_task_is_cancelled_or_times_out(self):
        graphs = Workflows(self.rt)
        for state in ("cancelled", "timed_out"):
            with self.subTest(state=state):
                self.applied.clear()
                self.release.clear()
                self.hold = True
                node = {"id": "write", "source": self.source(state), "recipe": ["http_write"],
                        "limits": {"concurrency": 1, "max_calls": 1, "timeout_seconds": 8}, "rules": [{"kind": "file"}]}
                graph = graphs.submit(state, {"limits": {"max_tool_calls": 1, "total_seconds": 3 if state == "timed_out" else 30},
                                              "nodes": [node]})
                proc = subprocess.Popen([sys.executable, "-m", "rsi_agent.workflows", str(self.root), "run", graph],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    self.assertTrue(self.applied.wait(7), "receiver did not commit")
                    if state == "cancelled":
                        graphs.cancel(graph)
                    stdout, stderr = proc.communicate(timeout=12)
                    self.assertEqual(proc.returncode, 1, stdout + stderr)
                finally:
                    self.release.set()
                    if proc.poll() is None:
                        proc.kill()
                    proc.communicate()
                graph_status = graphs.status(graph)
                self.assertEqual(graph_status["state"], state)
                key = graph_status["nodes"][0]["task_id"]
                status = self.rt.status(key)
                self.assertEqual((status["state"], status["external_operations"][0]["state"]), (state, "uncertain"))
                record = export_record(self.rt, key, success=False)
                trace = build(self.rt, status)["revision"]
                self.assertEqual((record["tool_calls"], graph_status["tool_budget"]["remaining"]), (1, 0))
                report = runtime_health.inspect(self.root)
                self.assertIn({"kind": "unconfirmed_stopped_effects", "count": 1}, report["issues"])
                self.requests.clear()
                result = self.cli(key, "--step", "0")
                self.assertEqual(result.returncode, 0, result.stderr)
                audit = json.loads(result.stdout)
                self.assertEqual((audit["outcome"], audit["task_state"], audit["effect_state"]), ("confirmed", state, "confirmed"))
                read = self.cli(key, "--step", "0", "--history")
                self.assertEqual(read.returncode, 0, read.stderr)
                self.assertEqual(json.loads(read.stdout)["observations"][0]["check_id"], audit["check_id"])
                self.assertEqual(self.rt.run(key)["state"], state)
                self.assertEqual(self.requests, [("GET", audit["traceparent"], None)])
                with closing(sqlite3.connect(self.receiver)) as db:
                    self.assertEqual(db.execute("SELECT value FROM counters WHERE name=?", (state,)).fetchone()[0], 1)
                self.assertEqual(export_record(self.rt, key, success=False), record)
                self.assertEqual(build(self.rt, self.rt.status(key))["revision"], trace)
                self.assertEqual(graphs.status(graph), graph_status)
                self.assertEqual(runtime_health.inspect(self.root)["external_effects"]["unconfirmed_stopped"], 0)

    def test_missing_invalid_and_changed_receipts_preserve_evidence(self):
        name = "private-business-key"
        key = self.unresolved(name)
        operation = external_effects.operation_key(key, 0)
        read = self.cli(key, "--step", "0")
        self.assertEqual(read.returncode, 1, read.stderr)
        self.assertEqual(json.loads(read.stdout)["outcome"], "not_found")
        self.override = (200, {"idempotency_key": operation, "status": "succeeded", "request_sha256": "wrong"})
        self.assertEqual(reconcile(self.rt, key, 0)["reason"], "invalid_response")
        self.override = (503, {})
        self.assertEqual(reconcile(self.rt, key, 0)["outcome"], "inconclusive")
        self.override = (409, {})
        explicit = reconcile(self.rt, key, 0)
        self.assertEqual((explicit["outcome"], explicit["reason"]), ("conflict", "service_conflict"))
        self.assertEqual(self.rt.status(key)["external_operations"][0]["state"], "uncertain")
        receipt = effect_service.apply(self.receiver, operation, external_effects.encode(json.loads(self.source(name))["payload"]))
        self.override = None
        observed = reconcile(self.rt, key, 0)
        self.assertEqual(observed["outcome"], "confirmed")
        self.override = (200, {**receipt, "result": {"name": name, "value": 99}})
        conflict = reconcile(self.rt, key, 0)
        self.assertEqual((conflict["outcome"], conflict["reason"]), ("conflict", "receipt_changed"))
        self.assertNotEqual(observed["receipt_sha256"], conflict["receipt_sha256"])
        self.override = (404, {})
        self.assertEqual(reconcile(self.rt, key, 0)["effect_state"], "confirmed")
        stored = self.rt.db.execute("SELECT receipt FROM external_effects WHERE operation=?", (operation,)).fetchone()[0]
        self.assertEqual(json.loads(stored), receipt)
        log = history(self.root, key, 0)
        self.assertEqual([row["outcome"] for row in log["observations"]],
                         ["not_found", "conflict", "confirmed", "conflict", "inconclusive", "inconclusive", "not_found"])
        self.assertNotIn(name, json.dumps(log))
        self.assertNotIn(self.origin, json.dumps(log))
        self.assertEqual([r[0] for r in self.requests], ["GET"] * 7)
        self.assertEqual(len({r[1] for r in self.requests}), 7)

    def test_permission_capacity_and_invalid_requests_make_no_http_calls(self):
        key = self.unresolved("restricted")
        for task, args in ((key, []), (key, ["--step", "-1"]), (key, ["--step", "1"]),
                           ("0" * 64, ["--step", "0"]), ("invalid", ["--step", "0"])):
            with self.subTest(task=task, args=args):
                self.assertEqual(self.cli(task, *args).returncode, 2)
        missing = self.root.parent / "missing"
        self.assertEqual(self.cli(key, "--step", "0", root=missing).returncode, 2)
        self.assertFalse(missing.exists())
        damaged = self.root.parent / "damaged"
        damaged.mkdir()
        (damaged / "runtime.sqlite").write_bytes(b"damaged database")
        self.assertEqual(self.cli(key, "--step", "0", root=damaged).returncode, 2)
        for field in ("tools", "origins"):
            with patch.dict(self.rt.permissions, {field: []}):
                with self.assertRaises(ValueError):
                    reconcile(self.rt, key, 0)
        for lock in (self.rt.task_lock(key), self.rt.tool_slot(1)):
            with lock:
                self.assertEqual(self.cli(key, "--step", "0").returncode, 2)
        self.assertEqual(self.requests, [])
        self.assertEqual(history(self.root, key, 0)["observations"], [])

    def test_audit_and_confirmation_commit_together(self):
        key = self.unresolved("atomic")
        operation = external_effects.operation_key(key, 0)
        effect_service.apply(self.receiver, operation, external_effects.encode(json.loads(self.source("atomic"))["payload"]))
        self.rt.db.execute("CREATE TRIGGER audit_failure BEFORE INSERT ON external_receipt_checks "
                           "BEGIN SELECT RAISE(ABORT, 'injected storage failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            reconcile(self.rt, key, 0)
        self.assertEqual(self.rt.status(key)["external_operations"][0]["state"], "uncertain")
        self.assertEqual(history(self.root, key, 0)["observations"], [])
        self.rt.db.execute("DROP TRIGGER audit_failure")
        self.assertEqual(reconcile(self.rt, key, 0)["outcome"], "confirmed")
        self.assertEqual([r[0] for r in self.requests], ["GET", "GET"])

    def test_lookup_timeout_and_response_size_release_the_slot(self):
        key = self.unresolved("bounded", timeout_seconds=1, file_bytes=200)
        self.override = (200, {"oversized": "x" * 400})
        self.assertEqual(reconcile(self.rt, key, 0)["reason"], "invalid_response")
        self.slow_get = True
        try:
            self.assertEqual(reconcile(self.rt, key, 0)["outcome"], "inconclusive")
        finally:
            self.slow_get = False
            self.release.set()
        self.override = None
        self.assertEqual(reconcile(self.rt, key, 0)["outcome"], "not_found")
        self.assertEqual([r[0] for r in self.requests], ["GET"] * 3)
        self.assertEqual(self.rt.status(key)["calls"], 1)

    def test_failed_confirmation_transaction_keeps_conflict_open(self):
        key = self.unresolved("rollback")
        operation = external_effects.operation_key(key, 0)
        receipt = effect_service.apply(self.receiver, operation, external_effects.encode({"name": "rollback", "amount": 1}))
        reconcile(self.rt, key, 0)
        self.override = (200, {**receipt, "result": {"value": 9}})
        conflict = reconcile(self.rt, key, 0)
        self.override = None
        self.rt.db.execute("CREATE TRIGGER reject_confirmation BEFORE INSERT ON external_receipt_checks "
                           "WHEN NEW.outcome='confirmed' BEGIN SELECT RAISE(ABORT, 'storage failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            reconcile(self.rt, key, 0)
        self.assertEqual(history(self.root, key, 0)["open_conflict"]["check_id"], conflict["check_id"])
        self.assertEqual(runtime_health.inspect(self.root)["external_effects"]["conflicts"]["open"], 1)
        self.rt.db.execute("DROP TRIGGER reject_confirmation")
        self.assertIsNone(reconcile(self.rt, key, 0)["open_conflict_check_id"])

    def test_rechecking_a_receipt_does_not_reclassify_an_unrelated_failure(self):
        key = self.rt.submit("budget", self.source("budget"), ["http_write", "copy"], [{"kind": "file"}],
                             limits={"max_calls": 1})
        self.assertEqual(self.rt.run(key)["state"], "failed")
        before = self.rt.status(key)
        self.assertIn("budget exhausted", before["error"])
        self.assertEqual(before["retryable"], 0)
        self.assertEqual(reconcile(self.rt, key, 0)["outcome"], "confirmed")
        self.assertEqual(self.rt.status(key), before)

    def test_conflict_while_reading_parent_artifact_blocks_only_its_consumer(self):
        graphs = Workflows(self.rt)
        nodes = [{"id": "writer", "source": self.source("writer"), "recipe": ["http_write"]},
                 {"id": "consumer", "inputs": [{"node": "writer"}], "recipe": ["copy"]},
                 {"id": "sibling", "source": "independent input", "recipe": ["copy"]}]
        for node in nodes:
            node["rules"] = [{"kind": "file"}]
        graph = graphs.submit("read-race", {"nodes": nodes})
        self.assertEqual(graphs.execute_node(graph, nodes[0], nodes[0]["source"], 3)[0], "succeeded")
        task = graphs.status(graph)["nodes"][0]["task_id"]
        source = graphs.source

        def read_after_conflict(node, completed):
            if node["id"] == "consumer":
                receipt = json.loads(self.rt.db.execute("SELECT receipt FROM external_effects").fetchone()[0])
                self.override = (200, {**receipt, "result": {"value": 55}})
                self.assertEqual(reconcile(self.rt, task, 0)["outcome"], "conflict")
                self.override = None
            return source(node, completed)

        with patch.object(graphs, "source", read_after_conflict):
            result = graphs.run(graph, workers=1)
        self.assertFalse(result["cancel_requested"])
        self.assertEqual([n["state"] for n in result["nodes"]], ["succeeded", "blocked", "succeeded"])
        self.assertIsNone(result["nodes"][1]["task_id"])
        self.assertIsNone(reconcile(self.rt, task, 0)["open_conflict_check_id"])
        self.assertTrue(graphs.run(graph)["passed"])

    def test_history_is_bounded_and_does_not_migrate_old_databases(self):
        key = self.unresolved("history")
        operation = external_effects.operation_key(key, 0)
        with self.rt.db:
            self.rt.db.executemany(
                "INSERT INTO external_receipt_checks(operation,observed_at,task_state,effect_state,outcome,"
                "reason,traceparent) VALUES (?,?,'cancelled','uncertain','not_found','http_404','old')",
                [(operation, 105 - i) for i in range(105)])
        rows = history(self.root, key, 0)["observations"]
        self.assertEqual([row["check_id"] for row in rows], list(range(105, 5, -1)))
        with self.rt.db:
            self.rt.db.execute("DROP TABLE external_receipt_checks")
            self.rt.db.execute("DROP TABLE external_effect_targets")
        with self.rt.task_lock(key):
            read = self.cli(key, "--step", "0", "--history")
        self.assertEqual(read.returncode, 0, read.stderr)
        self.assertEqual(json.loads(read.stdout)["observations"], [])
        self.assertEqual(self.requests, [])
        self.assertFalse(self.rt.db.execute("SELECT 1 FROM sqlite_master WHERE name IN "
                                            "('external_receipt_checks','external_effect_targets')").fetchone())

    def test_legacy_later_step_uses_only_hash_verified_checkpoint_and_pins_destination(self):
        # This registered fixture tool writes a different request into the next step's input.
        source = self.source("legacy-step")
        rewrite = (sys.executable, "-c", "from pathlib import Path; Path('input.txt').write_text(" + repr(source) + ")")
        with patch.dict(durable.TOOLS, {"copy": rewrite}):
            key = self.unresolved("legacy-step", ("copy", "http_write"), source=self.source("original-input"))
        with self.rt.db:
            self.rt.db.execute("DELETE FROM external_effect_targets")
        path = self.root / key / "checkpoint-1" / "input.txt"
        path.write_text(self.source("changed"))
        with self.assertRaisesRegex(ValueError, "committed checkpoint"):
            reconcile(self.rt, key, 1)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.rt.db.execute("SELECT count(*) FROM external_effect_targets").fetchone()[0], 0)
        path.write_text(source)
        self.assertEqual(reconcile(self.rt, key, 1)["outcome"], "not_found")
        path.unlink()
        self.assertEqual(reconcile(self.rt, key, 1)["outcome"], "not_found")
        self.assertEqual([r[0] for r in self.requests], ["GET", "GET"])


class ReceiptHealthTests(unittest.TestCase):
    def test_prior_audit_is_read_without_migration_and_conflicts_survive_the_history_limit(self):
        with tempfile.TemporaryDirectory() as root, closing(durable.Runtime(root)) as rt:
            keys = [f"{n:064x}" for n in range(8)]
            operations = [external_effects.operation_key(key, 0) for key in keys]
            with rt.db:
                rt.db.execute("DROP TABLE external_receipt_checks")
                rt.db.execute("CREATE TABLE external_receipt_checks (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                              "operation TEXT,observed_at REAL,task_state TEXT,effect_state TEXT,outcome TEXT,"
                              "reason TEXT,receipt_sha256 TEXT,traceparent TEXT)")
                insert = ("INSERT INTO external_receipt_checks(operation,observed_at,task_state,effect_state,outcome,"
                          "reason,traceparent) VALUES (?,?,'succeeded','confirmed',?,?,'historical')")
                for key, op in zip(keys, operations):
                    rt.db.execute("INSERT INTO tasks(id,spec,state) VALUES (?,?,'succeeded')",
                                  (key, '{"recipe":["http_write"]}'))
                    rt.db.execute("INSERT INTO external_effects VALUES (?,0,?,'digest','confirmed','{}')", (key, op))
                    rt.db.execute(insert, (op, 100, "conflict", "receipt_changed"))
                # Repeated conflicts count once. Later observations deliberately have older wall times.
                last = rt.db.execute(insert, (operations[0], 90, "conflict", "service_conflict")).lastrowid
                rt.db.execute(insert, (operations[-1], 80, "confirmed", None))
                rt.db.executemany(insert, [(operations[0], 70, "not_found", "http_404")] * 105)
            report = runtime_health.inspect(root)
            active = report["external_effects"]["conflicts"]
            self.assertEqual(active["open"], 7)
            self.assertEqual([row["task_id"] for row in active["sample"]], keys[1:6])
            metrics = health_metrics.render(report)
            self.assertIn('agent_runtime_issues{kind="open_receipt_conflicts"} 7', metrics)
            self.assertNotIn(keys[0], metrics)
            old = history(root, keys[0], 0)
            self.assertEqual(len(old["observations"]), 100)
            self.assertTrue(all(row["outcome"] == "not_found" for row in old["observations"]))
            self.assertEqual((old["open_conflict"]["check_id"], old["open_conflict"]["source"]), (last, "operator"))
            self.assertNotIn("source", [r["name"] for r in rt.db.execute("PRAGMA table_info(external_receipt_checks)")])

            def reopen(_):
                with closing(durable.Runtime(root)) as opened:
                    return opened.status(keys[0])["external_operations"][0]["open_conflict_check_id"]

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(reopen, range(4))), [last] * 4)
            self.assertEqual(history(root, keys[0], 0), old)
            self.assertEqual([row[0] for row in rt.db.execute("SELECT DISTINCT source FROM external_receipt_checks")],
                             ["operator"])

    def test_bounded_stopped_sample_and_old_read_only_database(self):
        with tempfile.TemporaryDirectory() as directory:
            rt = durable.Runtime(directory)
            self.addCleanup(rt.close)
            with rt.db:
                for i, state in enumerate(["cancelled", "timed_out"] * 4 + ["failed", "running", "cancelled"]):
                    key = f"{i:064x}"
                    rt.db.execute("INSERT INTO tasks(id,spec,state) VALUES (?,?,?)", (key, "{}", state))
                    effect = "confirmed" if i == 10 else ("intent", "uncertain")[i % 2]
                    rt.db.execute("INSERT INTO external_effects VALUES (?,0,?,'digest',?,NULL)",
                                  (key, external_effects.operation_key(key, 0), effect))
            report = runtime_health.inspect(directory)
            self.assertEqual(report["external_effects"]["unconfirmed_stopped"], 8)
            self.assertEqual([item["task_id"] for item in report["external_effects"]["sample"]],
                             [f"{i:064x}" for i in range(5)])
            metrics = health_metrics.render(report)
            self.assertIn('agent_runtime_issues{kind="unconfirmed_stopped_effects"} 8', metrics)
            self.assertNotIn(f"{0:064x}", metrics)
            with rt.db:
                rt.db.execute("DROP TABLE external_receipt_checks")
            pre_audit = runtime_health.inspect(directory)
            self.assertIsNone(pre_audit["external_effects"]["conflicts"])
            self.assertNotIn("open_receipt_conflicts", health_metrics.render(pre_audit))
            with rt.db:
                rt.db.execute("DROP TABLE external_effects")
            old = runtime_health.inspect(directory)
            self.assertIsNone(old["external_effects"])
            self.assertNotIn("unconfirmed_stopped_effects", health_metrics.render(old))
            self.assertFalse(rt.db.execute("SELECT 1 FROM sqlite_master WHERE name='external_effects'").fetchone())


if __name__ == "__main__":
    unittest.main()

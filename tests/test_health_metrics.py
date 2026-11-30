"""Exercise the metrics format against actual persisted runtime state."""

import subprocess
import sys
import tempfile
import unittest

from rsi_agent.durable import Runtime
from rsi_agent.health_metrics import render
from rsi_agent.runtime_health import inspect
from rsi_agent.workflows import Workflows
from rsi_agent.workflow_worker import WorkflowWorker


class HealthMetricsTests(unittest.TestCase):
    def test_unknown_usage_and_optional_schema_are_not_zero_filled(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = Runtime(root)
            runtime.submit("one", "private input", ["copy"], [{"kind": "file"}])
            output = render(inspect(root))
            self.assertIn('agent_runtime_tasks{state="pending"} 1\n', output)
            self.assertIn('agent_runtime_tasks{state="succeeded"} 0\n', output)
            self.assertIn("agent_runtime_usage_token_coverage 0.0\n", output)
            self.assertNotIn("agent_runtime_usage_known_tokens ", "\n".join(
                line for line in output.splitlines() if not line.startswith("#")))
            self.assertNotIn('agent_runtime_workers{', output)
            self.assertNotIn("private input", output)
            runtime.close()

    def test_metrics_follow_queue_and_budget_state(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = Runtime(root)
            graphs = Workflows(runtime)
            key = graphs.submit("one", {"limits": {"max_tool_calls": 1}, "nodes": [
                {"id": "one", "source": "input", "recipe": ["copy"], "rules": [{"kind": "file"}]}]})
            worker = WorkflowWorker(graphs, max_errors=1)
            worker.record_failure(key, ValueError("private error"))
            output = render(inspect(root))
            self.assertIn('agent_runtime_queue{kind="quarantined"} 1\n', output)
            self.assertIn('agent_runtime_budget{kind="tool_limit"} 1\n', output)
            self.assertIn("agent_runtime_attention_required 1\n", output)
            self.assertNotIn("private error", output)
            result = subprocess.run([sys.executable, "-m", "rsi_agent.runtime_health", root,
                                     "--format", "prometheus", "--check"],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn('agent_runtime_issues{kind="quarantined_workflows"} 1\n', result.stdout)
            worker.release(key, reason="repaired")
            self.assertTrue(graphs.run(key)["passed"])
            self.assertIn('agent_runtime_queue{kind="quarantined"} 0\n', render(inspect(root)))
            runtime.close()

    def test_known_zero_is_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = Runtime(root)
            runtime.submit("one", "input", ["copy"], [{"kind": "file"}],
                           usage={"tokens": 0, "cost": 0, "evidence": {}})
            output = render(inspect(root))
            self.assertIn("agent_runtime_usage_known_tokens 0\n", output)
            self.assertIn("agent_runtime_usage_token_coverage 1.0\n", output)
            runtime.close()

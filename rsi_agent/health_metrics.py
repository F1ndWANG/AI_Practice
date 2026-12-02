"""Render read-only runtime health snapshots as Prometheus text exposition."""

import math

TASK_STATES = ("pending", "running", "interrupted", "verifying", "failed",
               "succeeded", "rejected", "cancelled", "timed_out")
GRAPH_STATES = ("pending", "running", "incomplete", "cancelling", "timing_out",
                "failed", "succeeded", "cancelled", "timed_out")
ISSUES = ("quarantined_workflows", "expired_unfinished_workflows", "no_recent_worker_heartbeat")


def render(report):
    lines = []

    def gauge(name, description, samples):
        name = "agent_runtime_" + name
        lines.extend([f"# HELP {name} {description}", f"# TYPE {name} gauge"])
        for labels, value in samples:
            if value is None:
                continue
            if type(value) not in (int, float, bool) or not math.isfinite(value):
                raise ValueError("Invalid metric value")
            lines.append(f"{name}{labels} {int(value) if isinstance(value, bool) else value}")

    def scalar(name, description, value):
        gauge(name, description, [("", value)])

    def buckets(name, description, label, values, allowed):
        gauge(name, description, [(f'{{{label}="{key}"}}', values.get(key, 0)) for key in allowed])

    scalar("snapshot_timestamp_seconds", "Wall time of the persisted snapshot.", report["observed_at"])
    scalar("attention_required", "Persisted health check requires attention.", report["attention_required"])
    tasks = report["tasks"]
    buckets("tasks", "Persisted tasks by state.", "state", tasks["states"], TASK_STATES)
    for key in ("count", "tool_calls", "active_execution_seconds", "recoveries"):
        scalar("task_" + key, "Snapshot sum for tasks: " + key + ".", tasks[key])
    usage = report["usage"]
    for key in ("known_tokens", "known_cost", "token_records", "cost_records", "token_coverage", "cost_coverage"):
        scalar("usage_" + key, "Recorded usage: " + key + ".", usage[key])
    workflows = report["workflows"]
    if workflows["available"]:
        buckets("workflows", "Persisted workflows by state.", "state", workflows["states"], GRAPH_STATES)
    for name, values, allowed in (
        ("queue", workflows["queue"], ("total", "eligible", "backoff", "quarantined", "expired")),
        ("budget", workflows["budgets"], ("configured_workflows", "tool_limit", "tool_used", "unfinished_at_limit")),
        ("workers", report["workers"], ("total", "fresh", "stale", "stopped", "clock_anomalies")),
    ):
        if values is not None:
            buckets(name, "Persisted snapshot: " + name + ".", "kind", values, allowed)
    issue_kinds = ISSUES
    if report.get("external_effects") is not None:
        issue_kinds += ("unconfirmed_stopped_effects",)
        if report["external_effects"].get("conflicts") is not None:
            issue_kinds += ("open_receipt_conflicts",)
    for key, prefix, eligible, issue in (
        ("progress", "workflow", "eligible_running", "stalled_workflows"),
        ("node_progress", "workflow_node", "eligible_nodes", "stalled_workflow_nodes"),
    ):
        progress = workflows.get(key)
        if progress is not None:
            buckets(prefix + "_progress", "Coverage of durable progress observations.", "kind",
                    progress, (eligible, "measured", "clock_anomalies", "missing_evidence"))
            scalar(prefix + "_max_idle_seconds", "Longest observed gap since durable progress.",
                   progress["max_idle_seconds"])
            scalar(prefix + "_stall_after_seconds", "Configured no-progress alert threshold.",
                   progress["stall_after_seconds"])
            if progress["stall_after_seconds"] is not None:
                issue_kinds += (issue,)
    buckets("issues", "Current persisted health issues.", "kind",
            {item["kind"]: item["count"] for item in report["issues"]}, issue_kinds)
    buckets("capability", "Optional persisted schema available.", "name", report["capabilities"],
            ("usage", "workflow_faults", "workflow_deadlines", "workflow_budgets", "workflow_workers",
             "workflow_starts", "workflow_node_admissions", "external_effects", "external_receipt_checks"))
    return "\n".join(lines) + "\n"

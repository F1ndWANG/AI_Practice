"""Inspect persisted runtime health using one read-only SQLite snapshot."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time

from .durable import read_snapshot
from .receipt_evidence import OPEN_CONFLICT
from .workflow_progress import summarize_node_progress, summarize_progress
from .workflow_worker import QUEUED

QUEUED_SQL = "(" + ",".join("'" + state + "'" for state in QUEUED) + ")"


def _counts(db, table):
    # Table names are internal constants, never CLI input.
    return {row[0]: row[1] for row in db.execute(f"SELECT state,count(*) FROM {table} GROUP BY state")}


def _external_effects(db, tables):
    if "external_effects" not in tables:
        return None
    stopped = (" FROM external_effects e JOIN tasks t ON t.id=e.task_id "
               "WHERE e.state IN ('intent','uncertain') AND t.state IN ('cancelled','timed_out')")
    count = db.execute("SELECT count(*)" + stopped).fetchone()[0]
    rows = db.execute("SELECT e.task_id,e.step,t.state AS task_state,e.state AS effect_state" + stopped +
                      " ORDER BY e.task_id,e.step LIMIT 5")
    result = {"unconfirmed_stopped": count, "sample": [dict(row) for row in rows], "conflicts": None}
    if "external_receipt_checks" in tables:
        active = " FROM external_effects e JOIN " + OPEN_CONFLICT
        count = db.execute("SELECT count(*)" + active).fetchone()[0]
        sample = db.execute("SELECT e.task_id,e.step,c.seq AS check_id,c.reason,c.observed_at" + active +
                            " ORDER BY c.seq LIMIT 5")
        result["conflicts"] = {"open": count, "sample": [dict(row) for row in sample]}
    return result


def _snapshot(db, stall_after_seconds, node_stall_after_seconds):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    # Pin the WAL read snapshot before observing the clock so that concurrent
    # commits cannot appear to be in the future simply because inspection began.
    now = time.time()
    if "tasks" not in tables:
        raise ValueError("Database is not an initialized durable runtime")
    states = _counts(db, "tasks")
    totals = dict(db.execute(
        "SELECT count(*) AS count,coalesce(sum(calls),0) AS tool_calls,"
        "coalesce(sum(seconds),0) AS active_execution_seconds,coalesce(sum(recoveries),0) AS recoveries "
        "FROM tasks").fetchone())
    if "usage" in tables:
        usage = dict(db.execute(
            "SELECT count(u.tokens) AS token_records,sum(u.tokens) AS known_tokens,"
            "count(u.cost) AS cost_records,sum(u.cost) AS known_cost "
            "FROM tasks t LEFT JOIN usage u ON u.task_id=t.id").fetchone())
    else:
        usage = {"token_records": 0, "known_tokens": None, "cost_records": 0, "known_cost": None}
    usage["token_coverage"] = usage["token_records"] / totals["count"] if totals["count"] else None
    usage["cost_coverage"] = usage["cost_records"] / totals["count"] if totals["count"] else None
    workflow_states, queue, budgets = {}, None, None
    if "workflows" in tables:
        workflow_states = _counts(db, "workflows")
        joins = []
        quarantined, retry, deadline = "0", "0", "NULL"
        if "workflow_faults" in tables:
            joins.append("LEFT JOIN workflow_faults f ON f.workflow_id=w.id")
            quarantined, retry = "coalesce(f.quarantined,0)", "coalesce(f.next_retry_at,0)"
        if "workflow_deadlines" in tables:
            joins.append("LEFT JOIN workflow_deadlines d ON d.workflow_id=w.id")
            deadline = "d.deadline_at"
        queue = dict(db.execute(
            "SELECT count(*) AS total,"
            f"coalesce(sum(CASE WHEN {quarantined}=1 THEN 1 ELSE 0 END),0) AS quarantined,"
            f"coalesce(sum(CASE WHEN {quarantined}=0 AND {retry}>:now THEN 1 ELSE 0 END),0) AS backoff,"
            f"coalesce(sum(CASE WHEN {quarantined}=0 AND {retry}<=:now THEN 1 ELSE 0 END),0) AS eligible,"
            f"coalesce(sum(CASE WHEN {deadline}<=:now THEN 1 ELSE 0 END),0) AS expired "
            "FROM workflows w " + " ".join(joins)
            + f" WHERE w.state IN {QUEUED_SQL}",
            {"now": now}).fetchone())
        if "workflow_budgets" in tables:
            budgets = dict(db.execute(
                "SELECT count(*) AS configured_workflows,coalesce(sum(b.max_calls),0) AS tool_limit,"
                "coalesce(sum(b.calls),0) AS tool_used,"
                f"coalesce(sum(CASE WHEN w.state IN {QUEUED_SQL} "
                "AND b.calls>=b.max_calls THEN 1 ELSE 0 END),0) AS unfinished_at_limit "
                "FROM workflow_budgets b JOIN workflows w ON w.id=b.workflow_id").fetchone())
    progress = summarize_progress(db, tables, now, stall_after_seconds)
    node_progress = summarize_node_progress(db, tables, now, node_stall_after_seconds)
    effects = _external_effects(db, tables)
    issues = []
    if effects and effects["unconfirmed_stopped"]:
        issues.append({"kind": "unconfirmed_stopped_effects", "count": effects["unconfirmed_stopped"]})
    if effects and effects["conflicts"] and effects["conflicts"]["open"]:
        issues.append({"kind": "open_receipt_conflicts", "count": effects["conflicts"]["open"]})
    if progress and progress["stalled"]:
        issues.append({"kind": "stalled_workflows", "count": progress["stalled"]})
    if node_progress and node_progress["stalled"]:
        issues.append({"kind": "stalled_workflow_nodes", "count": node_progress["stalled"]})
    if queue and queue["quarantined"]:
        issues.append({"kind": "quarantined_workflows", "count": queue["quarantined"]})
    if queue and queue["expired"]:
        issues.append({"kind": "expired_unfinished_workflows", "count": queue["expired"]})
    workers = None
    liveness = "unknown"
    if "workflow_workers" in tables:
        workers = dict(db.execute(
            "SELECT count(*) AS total,"
            "coalesce(sum(CASE WHEN stopped_at IS NOT NULL THEN 1 ELSE 0 END),0) AS stopped,"
            "coalesce(sum(CASE WHEN stopped_at IS NULL AND heartbeat_at>:now THEN 1 ELSE 0 END),0) AS clock_anomalies,"
            "coalesce(sum(CASE WHEN stopped_at IS NULL AND heartbeat_at<=:now AND expires_at>:now "
            "THEN 1 ELSE 0 END),0) AS fresh,"
            "coalesce(sum(CASE WHEN stopped_at IS NULL AND heartbeat_at<=:now AND expires_at<=:now "
            "THEN 1 ELSE 0 END),0) AS stale FROM workflow_workers", {"now": now}).fetchone())
        liveness = ("recent_heartbeat" if workers["fresh"] else "clock_anomaly" if workers["clock_anomalies"]
                    else "stale_heartbeat" if workers["stale"] else "no_active_records" if workers["total"] else "unknown")
        if queue and queue["eligible"] and workers["total"] and not workers["fresh"]:
            issues.append({"kind": "no_recent_worker_heartbeat", "count": queue["eligible"]})
    return {"kind": "agent_runtime_health", "observed_at": now,
            "scope": "persisted_runtime_state", "worker_liveness": liveness, "workers": workers,
            "attention_required": bool(issues), "issues": issues,
            "tasks": {**totals, "states": states}, "usage": usage, "external_effects": effects,
            "workflows": {"available": "workflows" in tables, "states": workflow_states,
                          "queue": queue, "budgets": budgets, "progress": progress, "node_progress": node_progress},
            "capabilities": {name: name in tables for name in
                             ("usage", "workflow_faults", "workflow_deadlines", "workflow_budgets", "workflow_workers",
                              "workflow_starts", "workflow_node_admissions", "external_effects", "external_receipt_checks")}}


def inspect(root, *, stall_after_seconds=None, node_stall_after_seconds=None):
    for name, threshold in (("stall_after_seconds", stall_after_seconds),
                            ("node_stall_after_seconds", node_stall_after_seconds)):
        if threshold is not None and (type(threshold) not in (int, float)
                                      or not 0 < threshold <= sys.float_info.max):
            raise ValueError(f"{name} must be a finite positive number of seconds")
    with read_snapshot(root) as db:
        return _snapshot(db, stall_after_seconds, node_stall_after_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true", help="Exit 1 when persisted state needs attention")
    parser.add_argument("--format", choices=("json", "prometheus"), default="json")
    parser.add_argument("--stall-after-seconds", type=float, metavar="SECONDS",
                        help="Flag eligible running workflows with no committed progress for at least SECONDS")
    parser.add_argument("--node-stall-after-seconds", type=float, metavar="SECONDS",
                        help="Flag individual admitted nodes with no committed progress for at least SECONDS")
    args = parser.parse_args()
    try:
        report = inspect(args.root, stall_after_seconds=args.stall_after_seconds,
                         node_stall_after_seconds=args.node_stall_after_seconds)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, f"Runtime inspection failed: {error}\n")
    if args.format == "prometheus":
        from .health_metrics import render
        print(render(report), end="")
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    if args.check and report["attention_required"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

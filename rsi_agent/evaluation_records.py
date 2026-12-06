"""Read task outcomes and their evidence from a single durable runtime snapshot."""

import json
import math

from .durable import TRANSITIONS
from .receipt_evidence import OPEN_CONFLICT
from .runtime_metrics import TERMINAL_STATES


def _verdict(raw, rules):
    if raw is None:
        return None, "missing"
    try:
        checks = json.loads(raw)
    except (TypeError, ValueError):
        return None, "invalid"
    if not isinstance(rules, list) or not rules or not isinstance(checks, list) or len(checks) != len(rules):
        return None, "invalid"
    for rule, check in zip(rules, checks):
        if (not isinstance(rule, dict) or not isinstance(rule.get("kind"), str)
                or not isinstance(check, dict) or type(check.get("passed")) is not bool
                or not isinstance(check.get("evidence"), dict) or check["evidence"].get("kind") != rule["kind"]):
            return None, "invalid"
    return all(check["passed"] for check in checks), "recorded"


def _timestamp(value):
    return type(value) in (float, int) and math.isfinite(value)


def _lifecycle(db, task, planning_start):
    events = db.execute("SELECT kind,timestamp,payload FROM events WHERE task_id=? "
                        "AND kind IN ('submitted','state') ORDER BY seq", (task["id"],))
    submitted = ended = None
    previous, continuous = "pending", True
    fault = task["recoveries"] > 0 or task["state"] == "failed"
    for row in events:
        if row["kind"] == "submitted":
            if submitted is None:
                submitted = row["timestamp"]
            continue
        try:
            change = json.loads(row["payload"])
        except (TypeError, ValueError):
            change = None
        if not isinstance(change, dict) or not all(isinstance(change.get(k), str) for k in ("from", "to")):
            continuous, previous, ended = False, None, None
            continue
        origin, target = change["from"], change["to"]
        valid = target in TRANSITIONS.get(origin, ())
        if origin != previous or not valid:
            continuous = False
        if valid and (origin in {"failed", "interrupted"} or target in {"failed", "interrupted"}
                      or (origin == "verifying" and target == "running")):
            fault = True
        previous, ended = target, row["timestamp"]
    complete = submitted is not None and continuous and previous == task["state"]
    seconds = None
    if previous == task["state"] and _timestamp(ended) and _timestamp(submitted) and ended >= submitted:
        start = min(submitted, planning_start) if _timestamp(planning_start) else submitted
        seconds = ended - start
    # A recorded fault is positive evidence even when some old transitions are missing.
    return (fault if fault or complete else None), seconds


class EvaluationSnapshot:
    """Schema capabilities are inspected once per batch, inside the caller's read transaction."""

    def __init__(self, db):
        self.db = db
        self.tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def population(self, labeled):
        states = dict(self.db.execute("SELECT state,count(*) FROM tasks GROUP BY state"))
        terminal = sum(states.get(state, 0) for state in TERMINAL_STATES)
        return {"terminal_tasks": terminal, "labeled_terminal_tasks": labeled,
                "unlabeled_terminal_tasks": terminal - labeled, "label_coverage": labeled / terminal if terminal else None,
                "nonterminal_tasks": sum(states.values()) - terminal,
                "interrupted_tasks_awaiting_outcome": states.get("interrupted", 0)}

    def record(self, task_id, success):
        if type(success) is not bool:
            raise ValueError("An independent boolean success label is required")
        task = self.db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None or task["state"] not in TERMINAL_STATES:
            raise ValueError("Only terminal task attempts can be exported")
        spec = json.loads(task["spec"])
        usage = None
        if "usage" in self.tables:
            usage = self.db.execute("SELECT * FROM usage WHERE task_id=?", (task_id,)).fetchone()
        planning_start = json.loads(usage["evidence"]).get("started_at") if usage else None
        if "events" in self.tables:
            fault, seconds = _lifecycle(self.db, task, planning_start)
        else:
            fault = True if task["recoveries"] > 0 or task["state"] == "failed" else None
            seconds = None
        verdict, evidence = _verdict(task["verification"], spec.get("rules"))
        control = None
        if "task_controls" in self.tables:
            control = self.db.execute("SELECT attempts FROM task_controls WHERE task_id=?", (task_id,)).fetchone()
        conflicts = None
        if {"external_effects", "external_receipt_checks"} <= self.tables:
            conflicts = self.db.execute("SELECT count(*) FROM external_effects e JOIN " + OPEN_CONFLICT +
                                        " WHERE e.task_id=?", (task_id,)).fetchone()[0]
        return {"task_id": task_id, "success": success, "state": task["state"],
                "attempts": control["attempts"] if control else None, "recoveries": task["recoveries"],
                "fault_observed": fault, "verifier_passed": verdict, "verifier_evidence": evidence,
                "open_receipt_conflicts": conflicts, "tool_calls": task["calls"], "seconds": seconds,
                "active_seconds": task["seconds"], "cost": usage["cost"] if usage else None,
                "tokens": usage["tokens"] if usage else (None if "memory_subject" in spec else 0),
                "latency_scope": "submission_to_last_terminal_event_including_recovery_downtime"}


def export_record(runtime, task_id, *, success):
    """Support single-record Runtime callers and batch callers sharing one snapshot."""
    if isinstance(runtime, EvaluationSnapshot):
        return runtime.record(task_id, success)
    if runtime.db.in_transaction:
        return EvaluationSnapshot(runtime.db).record(task_id, success)
    with runtime.db:
        runtime.db.execute("BEGIN")
        return EvaluationSnapshot(runtime.db).record(task_id, success)

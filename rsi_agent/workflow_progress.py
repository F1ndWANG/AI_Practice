"""Measure workflow and node progress in the caller's read-only snapshot."""

import math


PROGRESS_TABLES = {"workflows", "workflow_nodes", "events"}


def _eligible_workflows(tables):
    # Only graphs that are actively eligible to advance are candidates. Existing
    # health signals account for a controller backoff, quarantine or deadline.
    filters = ["w.state='running'"]
    if "workflow_faults" in tables:
        filters.append("""NOT EXISTS (
            SELECT 1 FROM workflow_faults f WHERE f.workflow_id=w.id
            AND (f.quarantined=1 OR f.next_retry_at>:now))""")
    if "workflow_deadlines" in tables:
        filters.append("""NOT EXISTS (
            SELECT 1 FROM workflow_deadlines d WHERE d.workflow_id=w.id AND d.deadline_at<=:now)""")
    return " AND ".join(filters)


def _finite_timestamp(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _summarize(rows, now, threshold, eligible_key, detail_fields):
    summary = {eligible_key: 0, "measured": 0, "missing_evidence": 0, "clock_anomalies": 0,
               "max_idle_seconds": None, "stall_after_seconds": threshold,
               "stalled": None if threshold is None else 0, "oldest_stalled": []}
    for row in rows:
        summary[eligible_key] += 1
        timestamp, baseline = row["evidence_at"], row["baseline_at"]
        if timestamp is None:
            summary["missing_evidence"] += 1
            continue
        if (not _finite_timestamp(timestamp) or timestamp > now
                or (baseline is not None and (not _finite_timestamp(baseline) or timestamp < baseline))):
            summary["clock_anomalies"] += 1
            continue
        idle = now - timestamp
        summary["measured"] += 1
        if summary["max_idle_seconds"] is None:  # both queries order the oldest evidence first
            summary["max_idle_seconds"] = idle
        if threshold is not None and idle >= threshold:
            summary["stalled"] += 1
            if len(summary["oldest_stalled"]) < 5:
                detail = {field: row[field] for field in detail_fields}
                detail.update(evidence=row["evidence"], evidence_at=timestamp, idle_seconds=idle)
                summary["oldest_stalled"].append(detail)
    return summary


def summarize_progress(db, tables, now, stall_after_seconds):
    if not PROGRESS_TABLES <= tables:
        return None

    start_join, start_at = "", "NULL"
    if "workflow_starts" in tables:
        start_join = "LEFT JOIN workflow_starts s ON s.workflow_id=m.workflow_id"
        start_at = "s.started_at"

    # Each node needs only the two ends of its (task_id, kind, rowid) index
    # ranges. seq is the rowid and orders commits across parallel branches.
    # A verdict is immutable, so its final state event follows every checkpoint.
    query = f"""
        WITH marks AS (
            SELECT w.id AS workflow_id,
                   min((SELECT min(seq) FROM events
                        WHERE task_id=n.task_id AND kind='submitted')) AS admission_seq,
                   max((SELECT max(seq) FROM events WHERE task_id=n.task_id
                        AND kind=CASE WHEN t.state IN ('succeeded','rejected')
                                      THEN 'state' ELSE 'checkpoint' END)) AS progress_seq
            FROM workflows w
            LEFT JOIN workflow_nodes n ON n.workflow_id=w.id
            LEFT JOIN tasks t ON t.id=n.task_id
            WHERE {_eligible_workflows(tables)}
            GROUP BY w.id
        )
        SELECT m.workflow_id, {start_at} AS baseline_at, coalesce(p.timestamp,{start_at},a.timestamp) AS evidence_at,
               CASE WHEN p.kind='checkpoint' THEN 'checkpoint'
                    WHEN p.kind='state' THEN 'verification'
                    WHEN {start_at} IS NOT NULL THEN 'workflow_started'
                    ELSE 'first_submission' END AS evidence
        FROM marks m
        {start_join}
        LEFT JOIN events p ON p.seq=m.progress_seq
            AND ({start_at} IS NULL OR p.timestamp>={start_at})
        LEFT JOIN events a ON a.seq=m.admission_seq
        ORDER BY evidence_at,m.workflow_id
    """
    return _summarize(db.execute(query, {"now": now}), now, stall_after_seconds, "eligible_running", ("workflow_id",))


def summarize_node_progress(db, tables, now, stall_after_seconds):
    if not PROGRESS_TABLES <= tables:
        return None
    joins = ""
    evidence = "NULL AS baseline_at, NULL AS evidence_at, NULL AS evidence"
    if "workflow_node_admissions" in tables:
        joins = """
            LEFT JOIN workflow_node_admissions a ON a.workflow_id=n.workflow_id AND a.node_id=n.node_id
            LEFT JOIN events p ON p.seq=(SELECT max(seq) FROM events
                WHERE task_id=n.task_id AND kind='checkpoint' AND seq>a.event_cursor)
        """
        evidence = """a.observed_at AS baseline_at,
            CASE WHEN p.seq IS NULL THEN a.observed_at ELSE p.timestamp END AS evidence_at,
            CASE WHEN p.seq IS NULL THEN 'binding_observed' ELSE 'checkpoint' END AS evidence"""
    # A bound pending task has been admitted. An unbound dependency has no
    # task row and must not acquire its upstream node's idle time.
    query = f"""
        SELECT w.id AS workflow_id, n.node_id, t.state AS task_state, t.next_step AS completed_steps, {evidence}
        FROM workflows w
        JOIN workflow_nodes n ON n.workflow_id=w.id
        JOIN tasks t ON t.id=n.task_id
        {joins}
        WHERE {_eligible_workflows(tables)}
          AND n.state IN ('pending','running','verifying') AND t.state IN ('pending','running','verifying')
        ORDER BY evidence_at,w.id,n.node_id
    """
    return _summarize(db.execute(query, {"now": now}), now, stall_after_seconds, "eligible_nodes",
                      ("workflow_id", "node_id", "task_state", "completed_steps"))

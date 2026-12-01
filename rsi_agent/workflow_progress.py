"""Derive graph progress from committed node events in the caller's read snapshot."""

import math


def summarize_progress(db, tables, now, stall_after_seconds):
    if not {"workflows", "workflow_nodes", "events"} <= tables:
        return None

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
            WHERE {' AND '.join(filters)}
            GROUP BY w.id
        )
        SELECT m.workflow_id, coalesce(p.timestamp,{start_at},a.timestamp) AS evidence_at,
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
    summary = {"eligible_running": 0, "measured": 0, "missing_evidence": 0, "clock_anomalies": 0,
               "max_idle_seconds": None, "stall_after_seconds": stall_after_seconds,
               "stalled": None if stall_after_seconds is None else 0, "oldest_stalled": []}
    for row in db.execute(query, {"now": now}):
        summary["eligible_running"] += 1
        timestamp = row["evidence_at"]
        if timestamp is None:
            summary["missing_evidence"] += 1
            continue
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp > now:
            summary["clock_anomalies"] += 1
            continue
        idle = now - timestamp
        summary["measured"] += 1
        if summary["max_idle_seconds"] is None:  # rows ordered oldest first
            summary["max_idle_seconds"] = idle
        if stall_after_seconds is not None and idle >= stall_after_seconds:
            summary["stalled"] += 1
            if len(summary["oldest_stalled"]) < 5:
                summary["oldest_stalled"].append({"workflow_id": row["workflow_id"], "evidence": row["evidence"],
                                                 "evidence_at": timestamp, "idle_seconds": idle})
    return summary

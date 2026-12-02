"""Current receipt conflicts derived from the append-only observation history."""

import json


# The sequence is commit order, including when the system clock moves backwards.
# A 404 or unavailable service has no bearing on an earlier contradiction.
OPEN_CONFLICT = """
    external_receipt_checks c ON c.operation=e.operation AND c.outcome='conflict'
    AND c.seq=(SELECT d.seq FROM external_receipt_checks d WHERE d.operation=e.operation
               AND d.outcome IN ('confirmed','conflict') ORDER BY d.seq DESC LIMIT 1)
"""


class OpenReceiptConflict(RuntimeError):
    def __init__(self, task_id, step, check_id):
        super().__init__(f"Receipt conflict on task {task_id}, step {step}, check {check_id}. "
                         "Use reconcile to verify the external receipt before continuing.")


def require_clear_receipts(db, task_id):
    row = db.execute("SELECT e.step,c.seq FROM external_effects e JOIN " + OPEN_CONFLICT +
                     " WHERE e.task_id=? ORDER BY e.step LIMIT 1", (task_id,)).fetchone()
    if row:
        raise OpenReceiptConflict(task_id, row["step"], row["seq"])


def dependency_ids(node):
    return set(node.get("depends_on", ())).union(item["node"] for item in node.get("inputs", ()))


def require_clear_dependencies(db, workflow_id, node_id):
    """Check all upstream operations in the transaction admitting or resuming this node."""
    if not db.execute("SELECT 1 FROM workflow_dependency_index WHERE workflow_id=?", (workflow_id,)).fetchone():
        plan = db.execute("SELECT plan FROM workflows WHERE id=?", (workflow_id,)).fetchone()[0]
        db.executemany("INSERT INTO workflow_dependency_edges(workflow_id,node_id,parent_id) VALUES (?,?,?)",
                       ((workflow_id, node["id"], parent) for node in json.loads(plan)["nodes"]
                        for parent in dependency_ids(node)))
        db.execute("INSERT INTO workflow_dependency_index(workflow_id) VALUES (?)", (workflow_id,))
    if not db.execute("SELECT 1 FROM external_receipt_checks WHERE outcome='conflict' LIMIT 1").fetchone():
        return
    row = db.execute("""
        WITH RECURSIVE upstream(node_id) AS (
            SELECT parent_id FROM workflow_dependency_edges WHERE workflow_id=:workflow AND node_id=:node
            UNION
            SELECT d.parent_id FROM upstream u JOIN workflow_dependency_edges d
              ON d.workflow_id=:workflow AND d.node_id=u.node_id
        )
        SELECT e.task_id,e.step,c.seq FROM upstream u JOIN workflow_nodes n
          ON n.workflow_id=:workflow AND n.node_id=u.node_id
          JOIN external_effects e ON e.task_id=n.task_id JOIN """ + OPEN_CONFLICT + " ORDER BY c.seq LIMIT 1",
        {"workflow": workflow_id, "node": node_id}).fetchone()
    if row:
        raise OpenReceiptConflict(row["task_id"], row["step"], row["seq"])


def has_source_column(db):
    return any(row["name"] == "source" for row in db.execute("PRAGMA table_info(external_receipt_checks)"))


def add_source_to_legacy_checks(db):
    if not has_source_column(db):
        with db:
            db.execute("BEGIN IMMEDIATE")
            if not has_source_column(db):  # Another opener may have completed the migration.
                db.execute("ALTER TABLE external_receipt_checks ADD COLUMN source TEXT NOT NULL DEFAULT 'operator'")


def record_check(db, operation, observed_at, task_state, effect_state, outcome, reason, receipt_digest, context, source):
    return db.execute(
        "INSERT INTO external_receipt_checks(operation,observed_at,task_state,effect_state,outcome,reason,"
        "receipt_sha256,traceparent,source) VALUES (?,?,?,?,?,?,?,?,?)",
        (operation, observed_at, task_state, effect_state, outcome, reason, receipt_digest, context, source)).lastrowid


def resolved_execution_failure(db, task_id):
    """A worker may retry a 409 only after independent confirmation of that same operation."""
    error = db.execute("SELECT payload FROM events WHERE task_id=? AND kind='error' ORDER BY seq DESC LIMIT 1",
                       (task_id,)).fetchone()
    if not error:
        return False
    try:
        details = json.loads(error["payload"])
    except (TypeError, ValueError):
        return False
    if not isinstance(details, dict):
        return False
    check_id = details.get("receipt_check_id")
    if details.get("type") != "ReceiptConflict" or type(check_id) is not int:
        return False
    row = db.execute(
        "SELECT later.outcome,later.source FROM external_receipt_checks failed JOIN external_effects e "
        "ON e.operation=failed.operation JOIN external_receipt_checks later ON later.operation=e.operation "
        "WHERE failed.seq=? AND e.task_id=? AND failed.source='execution' AND failed.outcome='conflict' "
        "AND later.seq>failed.seq AND later.outcome IN ('confirmed','conflict') ORDER BY later.seq DESC LIMIT 1",
        (check_id, task_id)).fetchone()
    return bool(row and row["outcome"] == "confirmed" and row["source"] == "operator")

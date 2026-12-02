"""Operator-initiated receipt checks, independent of task execution and its timing."""

import hashlib
import json
import subprocess
import time
import uuid

from .durable import DEFAULTS, read_snapshot, validate_task_id
from .external_effects import (GatewayError, ReceiptConflict, bind_target, check_origin, checked_receipt, encode,
                               operation_key, prepare_request, run_gateway)
from .governance import artifact
from .receipt_evidence import OPEN_CONFLICT, has_source_column, record_check
from .runtime_traces import traceparent


def _validate_step(key, step):
    validate_task_id(key)
    if type(step) is not int or step < 0:
        raise ValueError("Step must be a nonnegative integer")


def _operation(db, key, step):
    row = db.execute(
        "SELECT e.*,t.spec,d.url FROM external_effects e JOIN tasks t ON t.id=e.task_id "
        "LEFT JOIN external_effect_targets d ON d.operation=e.operation WHERE e.task_id=? AND e.step=?",
        (key, step)).fetchone()
    if row is None:
        raise ValueError("No recorded external operation for this task and step")
    if row["operation"] != operation_key(key, step):
        raise ValueError("Recorded operation does not match its task and step")
    return row


def _legacy_url(runtime, key, step, spec, limits, digest):
    # The original input is sufficient when its bytes still match the step's
    # committed manifest. A previous tool may have changed input.txt.
    raw = spec["source"].encode()
    row = runtime.db.execute("SELECT manifest FROM checkpoints WHERE task_id=? AND step=?", (key, step)).fetchone()
    if row is None and step != 0:
        raise ValueError("Cannot verify the historical step input")
    if row is not None:
        manifest = json.loads(row["manifest"])
        if not isinstance(manifest, dict) or not isinstance(manifest.get("input.txt"), str):
            raise ValueError("Historical checkpoint has no input digest")
        expected = manifest["input.txt"]
        if hashlib.sha256(raw).hexdigest() != expected:
            checkpoint = runtime.root / key / f"checkpoint-{step}"
            with artifact(checkpoint, "input.txt").open("rb") as stream:
                raw = stream.read(limits["workspace_bytes"] + 1)
            if len(raw) > limits["workspace_bytes"] or hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Historical input does not match its committed checkpoint")
    payload = prepare_request(runtime, key, step, json.loads(raw), limits)
    if payload["digest"] != digest:
        raise ValueError("Historical input does not match the recorded request digest")
    return payload["url"]


def _observe(payload, context):
    try:
        result = run_gateway(payload, "lookup", context, time.monotonic() + payload["timeout"], check=None)
    except subprocess.TimeoutExpired:
        return "inconclusive", "timeout", None
    except (GatewayError, OSError):
        return "inconclusive", "gateway_unavailable", None
    except ReceiptConflict:
        return "conflict", "service_conflict", None
    except ValueError:
        return "inconclusive", "invalid_response", None
    if result is None:
        return "not_found", "http_404", None
    return "confirmed", None, result[1]


def reconcile(runtime, key, step):
    _validate_step(key, step)
    with runtime.task_lock(key):
        effect = _operation(runtime.db, key, step)
        operation, digest, state = effect["operation"], effect["request_sha256"], effect["state"]
        spec = json.loads(effect["spec"])
        if step >= len(spec["recipe"]) or spec["recipe"][step] != "http_write":
            raise ValueError("The recorded step is not an HTTP write")
        if "http_write" not in runtime.permissions["tools"]:
            raise ValueError("External tool permission was revoked")
        if state not in {"intent", "uncertain", "confirmed"}:
            raise ValueError("Unknown external operation state")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid recorded request digest")
        limits = {**DEFAULTS, **spec["limits"]}
        url = effect["url"]
        if url is None:
            url = _legacy_url(runtime, key, step, spec, limits, digest)
        if not isinstance(url, str) or not url.endswith("/" + operation):
            raise ValueError("Recorded destination does not match the operation")
        check_origin(runtime, url)
        payload = {"url": url, "operation": operation, "digest": digest,
                   "timeout": limits["timeout_seconds"], "max_bytes": limits["file_bytes"]}
        context = traceparent(uuid.uuid4().hex, "operator-receipt-check")
        with runtime.tool_slot(limits["concurrency"]):
            outcome, reason, receipt = _observe(payload, context)
        observed_at = time.time()
        remote_bytes = encode(receipt) if receipt is not None else None
        receipt_hash = hashlib.sha256(remote_bytes).hexdigest() if remote_bytes is not None else None
        if remote_bytes is not None and state == "confirmed":
            try:
                cached = checked_receipt(json.loads(effect["receipt"]), operation, digest)
            except (TypeError, ValueError):
                outcome, reason = "conflict", "invalid_stored_receipt"
            else:
                if encode(cached) != remote_bytes:
                    outcome, reason = "conflict", "receipt_changed"

        # Keep HTTP outside the transaction. A failed audit insert must roll
        # back the confirmation, and post-task observations must not extend spans.
        with runtime.db:
            runtime.db.execute("BEGIN IMMEDIATE")
            bind_target(runtime.db, operation, url)
            if outcome == "confirmed" and state != "confirmed":
                runtime.db.execute("UPDATE external_effects SET state='confirmed',receipt=? WHERE operation=?",
                                   (remote_bytes.decode(), operation))
                state = "confirmed"
            task_state = runtime.db.execute("SELECT state FROM tasks WHERE id=?", (key,)).fetchone()[0]
            check_id = record_check(runtime.db, operation, observed_at, task_state, state, outcome, reason,
                                    receipt_hash, context, "operator")
            open_check = runtime.db.execute("SELECT c.seq FROM external_effects e JOIN " + OPEN_CONFLICT +
                                            " WHERE e.operation=?", (operation,)).fetchone()
        return {"kind": "external_receipt_check", "task_id": key, "step": step, "operation": operation,
                "check_id": check_id, "observed_at": observed_at, "task_state": task_state, "effect_state": state,
                "outcome": outcome, "reason": reason, "receipt_sha256": receipt_hash, "traceparent": context,
                "source": "operator", "open_conflict_check_id": open_check["seq"] if open_check else None}


def history(root, key, step):
    _validate_step(key, step)
    operation = operation_key(key, step)
    with read_snapshot(root) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                               "AND name IN ('external_effects','external_receipt_checks')")}
        if "external_effects" not in tables or not db.execute(
                "SELECT 1 FROM external_effects WHERE task_id=? AND step=? AND operation=?",
                (key, step, operation)).fetchone():
            raise ValueError("No recorded external operation for this task and step")
        observations, open_conflict = [], None
        if "external_receipt_checks" in tables:
            source = "c.source" if has_source_column(db) else "'operator'"
            fields = ("SELECT c.seq AS check_id,c.observed_at,c.task_state,c.effect_state,c.outcome,c.reason,"
                      f"c.receipt_sha256,c.traceparent,{source} AS source ")
            rows = db.execute(fields + "FROM external_receipt_checks c WHERE c.operation=? "
                              "ORDER BY c.seq DESC LIMIT 100", (operation,))
            observations = [dict(row) for row in rows]
            conflict = db.execute(fields + "FROM external_effects e JOIN " + OPEN_CONFLICT +
                                  " WHERE e.operation=?", (operation,)).fetchone()
            if conflict:
                open_conflict = dict(conflict)
    return {"kind": "external_receipt_history", "task_id": key, "step": step,
            "operation": operation, "observations": observations, "open_conflict": open_conflict}

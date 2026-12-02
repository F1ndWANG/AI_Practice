"""Durable HTTP writes against an explicitly idempotent service contract."""

import hashlib
import json
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from .live_verifier import NoRedirect, origin
from .execution_control import json_process
from .receipt_evidence import record_check, require_clear_receipts
from .runtime_traces import traceparent


class GatewayError(RuntimeError):
    pass


class ReceiptConflict(ValueError):
    """The service explicitly rejected the operation key or request digest."""

    check_id = None


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def response_json(opener, request, timeout, max_bytes):
    with opener.open(request, timeout=timeout) as response:
        raw = response.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("External response exceeds byte budget")
        return json.loads(raw)


def checked_receipt(receipt, operation, digest):
    if (not isinstance(receipt, dict) or receipt.get("idempotency_key") != operation
            or receipt.get("request_sha256") != digest or receipt.get("status") != "succeeded"):
        raise ValueError("External operation has no matching, successful service receipt")
    return receipt


def remaining_time(deadline, timeout):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("http_write", timeout)
    return remaining


def run_gateway(payload, mode, context, deadline, check):
    remaining = remaining_time(deadline, payload["timeout"])
    message = {**payload, "mode": mode, "traceparent": context, "timeout": remaining}
    if mode == "lookup":
        # A receipt reader only needs the key and digest, including during a rolling upgrade.
        message.pop("body", None)
    try:
        reply = json_process("rsi_agent.external_effects", message, remaining, check=check)
    except RuntimeError as error:
        raise GatewayError(str(error)) from error
    if mode == "lookup" and reply == {"source": "absent"}:
        return None
    if reply == {"source": "conflict"}:
        raise ReceiptConflict("External service rejected the operation key or request")
    if isinstance(reply, dict) and "idempotency_key" in reply:  # older gateway response
        source = "get" if mode == "lookup" else "legacy_gateway"
        return source, checked_receipt(reply, payload["operation"], payload["digest"])
    allowed_sources = {"apply": ("get", "put"), "lookup": ("get",), "write": ("put",)}
    if not isinstance(reply, dict) or reply.get("source") not in allowed_sources[mode]:
        raise ValueError("Invalid external service response")
    return reply["source"], checked_receipt(reply.get("receipt"), payload["operation"], payload["digest"])


def check_origin(runtime, url):
    if origin(url) not in {origin(value) for value in runtime.permissions["origins"]}:
        raise ValueError("External service origin is not permitted")


def operation_key(task_id, index):
    return hashlib.sha256(f"{task_id}:{index}".encode()).hexdigest()


def prepare_request(runtime, task_id, index, request, limits):
    if not isinstance(request, dict) or set(request) != {"url", "payload"} or not isinstance(request["url"], str):
        raise ValueError("External request requires a URL and a payload")
    url = request["url"].rstrip("/")
    check_origin(runtime, url)
    body = encode(request["payload"])
    if len(body) > limits["file_bytes"]:
        raise ValueError("External request exceeds byte budget")
    operation = operation_key(task_id, index)
    return {"url": url + "/" + operation, "body": body.decode(), "operation": operation,
            "digest": hashlib.sha256(body).hexdigest(), "timeout": limits["timeout_seconds"],
            "max_bytes": limits["file_bytes"]}


def bind_target(db, operation, url):
    """Pin the destination inside the caller's transaction, including for older intents."""
    inserted = db.execute("INSERT OR IGNORE INTO external_effect_targets(operation,url) VALUES (?,?)", (operation, url))
    if not inserted.rowcount:
        old = db.execute("SELECT url FROM external_effect_targets WHERE operation=?", (operation,)).fetchone()
        if old[0] != url:
            raise ValueError("External operation destination changed")


def execute(runtime, task_id, index, request, limits, check=None):
    payload = prepare_request(runtime, task_id, index, request, limits)
    operation, digest = payload["operation"], payload["digest"]
    details = {"step": index, "operation": operation}
    deadline = time.monotonic() + limits["timeout_seconds"]
    with runtime.db:
        runtime.db.execute("BEGIN IMMEDIATE")
        runtime.guard(task_id)
        old = runtime.db.execute(
            "SELECT * FROM external_effects WHERE task_id=? AND step=?", (task_id, index)).fetchone()
        bind_target(runtime.db, operation, payload["url"])
        if old is None:
            remaining_time(deadline, limits["timeout_seconds"])
            seq = runtime.reserve_tool_call(task_id, index, "http_write", limits["max_calls"])
            runtime.db.execute("INSERT INTO external_effects VALUES (?,?,?,?,'intent',NULL)",
                               (task_id, index, operation, digest))
            runtime.event(task_id, "external_intent", {**details, "request_sha256": digest})
            mode, span = "apply", f"tool:{seq}"
        else:
            if old["operation"] != operation or old["request_sha256"] != digest:
                raise ValueError("External operation key or payload changed")
            require_clear_receipts(runtime.db, task_id)
            if old["state"] == "confirmed":
                try:
                    cached = json.loads(old["receipt"])
                except (TypeError, ValueError) as error:
                    raise ValueError("Invalid stored external receipt") from error
                receipt = checked_receipt(cached, operation, digest)
                runtime.event(task_id, "external_receipt_reused", details)
                return receipt
            if old["state"] not in {"intent", "uncertain"}:
                raise ValueError("Unknown external operation state")
            seq = runtime.event(task_id, "external_lookup_started", details)
            mode, span = "lookup", f"lookup:{seq}"
    context = traceparent(task_id, span)
    try:
        result = run_gateway(payload, mode, context, deadline, check)
        if result is None:  # Only a GET with HTTP 404 reaches this branch.
            with runtime.db:
                runtime.event(task_id, "external_lookup_absent", details)
            with runtime.db:
                runtime.db.execute("BEGIN IMMEDIATE")
                remaining_time(deadline, limits["timeout_seconds"])
                seq = runtime.reserve_tool_call(task_id, index, "http_write", limits["max_calls"])
            context = traceparent(task_id, f"tool:{seq}")
            result = run_gateway(payload, "write", context, deadline, check)
        source, receipt = result
        with runtime.db:
            runtime.db.execute(
                "UPDATE external_effects SET state='confirmed',receipt=? WHERE task_id=? AND step=?",
                (encode(receipt).decode(), task_id, index))
            runtime.event(task_id, "external_confirmed", {**details, "source": source})
    except Exception as error:
        with runtime.db:
            runtime.db.execute("UPDATE external_effects SET state='uncertain' WHERE task_id=? AND step=?",
                               (task_id, index))
            if isinstance(error, ReceiptConflict):
                task_state = runtime.db.execute("SELECT state FROM tasks WHERE id=?", (task_id,)).fetchone()[0]
                error.check_id = record_check(runtime.db, operation, time.time(), task_state, "uncertain",
                                              "conflict", "service_conflict", None, context, "execution")
                details["receipt_check_id"] = error.check_id
            runtime.event(task_id, "external_uncertain", details)
        raise
    return receipt


def exchange(request):
    mode = request["mode"]
    if mode not in {"apply", "lookup", "write"}:
        raise ValueError("Unknown external request mode")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    headers = {"Idempotency-Key": request["operation"], "X-Request-SHA256": request["digest"],
               "Content-Type": "application/json", "traceparent": request["traceparent"]}
    if mode != "write":
        try:
            receipt = response_json(opener, Request(request["url"], headers=headers),
                                    request["timeout"], request["max_bytes"])
            return {"source": "get", "receipt": receipt}
        except HTTPError as error:
            if error.code != 404:
                raise
            error.close()
            if mode == "lookup":
                return {"source": "absent"}
    receipt = response_json(
        opener, Request(request["url"], data=request["body"].encode(), headers=headers, method="PUT"),
        request["timeout"], request["max_bytes"])
    return {"source": "put", "receipt": receipt}


def main():
    request = json.load(sys.stdin)
    legacy = "mode" not in request
    try:
        # Older workers already reserved a write attempt and expect a bare receipt.
        reply = exchange({"mode": "apply", **request})
    except ValueError:
        reply = {"source": "invalid"}
    except HTTPError as error:
        if error.code != 409:
            raise
        error.close()
        reply = {"source": "conflict"}
    print(json.dumps(reply.get("receipt", reply) if legacy else reply))


if __name__ == "__main__":
    main()

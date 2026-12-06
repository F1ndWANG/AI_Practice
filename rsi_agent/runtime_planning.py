"""Persist planning decisions, governed memory selection and model usage."""

import hashlib
import json
import math
import time

from .durable import canonical
from .evaluation_records import export_record  # Public single-task export entry point.
from .governance import GovernedMemory
from .runtime import HINTS, POLICIES, Task, model_recipe


def submit(runtime, key, source, family, rules, *, model=None, limits=None, token_price=None):
    if family not in HINTS:
        raise ValueError("Unknown task family")
    if token_price is not None and (type(token_price) not in (int, float)
                                    or not math.isfinite(token_price) or token_price < 0):
        raise ValueError("Token price must be finite and nonnegative")
    binding = canonical({"source": source, "family": family, "rules": rules,
                         "model": model, "limits": limits, "token_price": token_price})
    task_id = hashlib.sha256(key.encode()).hexdigest()
    subject = "family:" + family
    runtime.db.execute("""CREATE TABLE IF NOT EXISTS planning (
        task_id TEXT PRIMARY KEY, binding TEXT, state TEXT, decision TEXT)""")
    runtime.db.commit()
    with runtime.task_lock(task_id + ".planner"):
        previous = runtime.db.execute("SELECT * FROM planning WHERE task_id=?", (task_id,)).fetchone()
        if previous is not None and previous["binding"] != binding:
            raise ValueError("Planning idempotency key is bound to different inputs")
        if previous is not None and previous["state"] == "resolved":
            decision = json.loads(previous["decision"])
        else:
            memory = GovernedMemory(runtime.root / "memory.sqlite")
            try:
                recalled = memory.recall(subject, require_calibrated=True)
            finally:
                memory.close()
            recipe = None
            selection = recalled["selected"]
            if (selection and isinstance(selection["value"], dict)
                    and selection["value"].get("passed") is True):
                recipe = selection["value"].get("recipe")
            transport = []
            tokens = 0
            evidence = {"memory": recalled, "method": "memory" if recipe else "local",
                        "model": model, "started_at": time.time()}
            if previous is not None:
                # An interrupted HTTP request has unknown billing. Avoid issuing it twice.
                recipe = None
                if previous["decision"]:
                    evidence["started_at"] = json.loads(previous["decision"])["started_at"]
                tokens = None
                evidence["method"] = "interrupted_request_fallback"
            elif recipe is None and model:
                with runtime.db:
                    runtime.db.execute("INSERT INTO planning VALUES (?,?,'requesting',?)",
                                       (task_id, binding, canonical({"started_at": evidence["started_at"]})))
                evidence["method"] = "model"
                try:
                    recipe, tokens = model_recipe(Task(family, source, ""), [], [], model, transport)
                except (OSError, ValueError, RuntimeError) as error:
                    evidence["error"] = str(error)
                    tokens = None
                if len(transport) > 1:
                    tokens = None
                evidence["transport"] = transport
            if (not recipe or any(tool not in runtime.permissions["tools"] for tool in recipe)):
                recipe = POLICIES[family][-1]
                evidence["fallback"] = True
            cost = tokens * token_price if tokens is not None and token_price is not None else None
            decision = {"recipe": list(recipe), "tokens": tokens, "cost": cost, "evidence": evidence}
            with runtime.db:
                runtime.db.execute("INSERT OR REPLACE INTO planning VALUES (?,?,'resolved',?)",
                                   (task_id, binding, canonical(decision)))
        submitted = runtime.submit(key, source, decision["recipe"], rules,
                                   limits=limits, memory_subject=subject, usage=decision)
        return submitted

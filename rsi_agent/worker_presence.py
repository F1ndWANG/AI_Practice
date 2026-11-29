"""Best-effort persisted worker heartbeats, independent of graph execution."""

import math
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid


class WorkerPresence:
    def __init__(self, root, *, interval=5, ttl=15):
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in (interval, ttl)) or ttl < 2 * interval
                or interval > threading.TIMEOUT_MAX):
            raise ValueError("Heartbeat interval must be positive and TTL at least twice the interval")
        self.path = Path(root).resolve() / "runtime.sqlite"
        self.interval, self.ttl = interval, ttl
        self.worker_id = uuid.uuid4().hex
        self.stop = threading.Event()
        self.thread = None

    def connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=0.25)

    def __enter__(self):
        if self.thread is not None:
            raise ValueError("Worker presence instances cannot be reused")
        db = self.connect()
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS workflow_workers ("
                           "worker_id TEXT PRIMARY KEY,pid INTEGER NOT NULL,started_at REAL NOT NULL,"
                           "heartbeat_at REAL NOT NULL,expires_at REAL NOT NULL,stopped_at REAL,exit_reason TEXT)")
                now = time.time()
                db.execute("INSERT INTO workflow_workers VALUES (?,?,?,?,?,NULL,NULL)",
                           (self.worker_id, os.getpid(), now, now, now + self.ttl))
        finally:
            db.close()
        self.thread = threading.Thread(target=self.loop, name="runtime-worker-heartbeat", daemon=True)
        self.thread.start()
        return self

    def beat(self, *, exit_reason=None):
        db = self.connect()
        try:
            with db:
                now = time.time()
                db.execute("UPDATE workflow_workers SET heartbeat_at=?,expires_at=?,stopped_at=?,exit_reason=? "
                           "WHERE worker_id=? AND stopped_at IS NULL",
                           (now, now + self.ttl, now if exit_reason else None, exit_reason, self.worker_id))
        finally:
            db.close()

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.beat()
            except sqlite3.Error:
                # Storage contention is reflected by an aging heartbeat. Do not
                # abort in-flight business work or manufacture a fresh timestamp.
                continue

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.thread.join()
        try:
            self.beat(exit_reason="error" if exc_type else "stopped")
        except sqlite3.Error:
            if exc_type is None:
                raise
        return False

"""Tiny in-memory task registry: long operations run in a thread; the UI polls GET /api/tasks/{id}.

Every task is bounded in time; nothing here polls a warehouse on its own.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("launchpad.tasks")

_TTL_S = 30 * 60
_MAX_RUNNING = 8


@dataclass
class Task:
    id: str
    kind: str
    status: str = "running"  # running | done | error
    progress: dict = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, **kv: Any) -> None:
        with self._lock:
            self.progress.update(kv)
            self.updated = time.time()

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "status": self.status,
                "progress": dict(self.progress),
                "result": self.result,
                "error": self.error,
                "elapsed_s": round(((self.updated if self.status != "running" else time.time()) - self.created), 2),
            }


_tasks: dict[str, Task] = {}
_lock = threading.Lock()


def _gc() -> None:
    now = time.time()
    with _lock:
        for tid in [k for k, t in _tasks.items() if now - t.updated > _TTL_S and t.status != "running"]:
            _tasks.pop(tid, None)


def running(kind: str | None = None) -> list[Task]:
    with _lock:
        return [t for t in _tasks.values() if t.status == "running" and (kind is None or t.kind == kind)]


def start(kind: str, fn: Callable[[Task], Any]) -> Task:
    _gc()
    if len(running()) >= _MAX_RUNNING:
        raise RuntimeError("Too many operations in progress; wait for one to finish")
    task = Task(id=uuid.uuid4().hex[:16], kind=kind)
    with _lock:
        _tasks[task.id] = task

    def _run() -> None:
        try:
            res = fn(task)
            with task._lock:
                task.result = res
                task.status = "done"
                task.updated = time.time()
        except Exception as exc:  # surfaced to the UI
            log.warning("task %s (%s) failed: %s\n%s", task.id, kind, exc, traceback.format_exc(limit=4))
            with task._lock:
                task.error = str(exc)[:1000] or exc.__class__.__name__
                task.status = "error"
                task.updated = time.time()

    threading.Thread(target=_run, name=f"task-{kind}-{task.id}", daemon=True).start()
    return task


def get(task_id: str) -> Task | None:
    with _lock:
        return _tasks.get(task_id)

"""Tiny, notebook-friendly logging helpers."""

from __future__ import annotations

import sys
import time

_START = time.time()


def _emit(symbol: str, msg: str) -> None:
    elapsed = time.time() - _START
    print(f"{symbol} [{elapsed:7.1f}s] {msg}", file=sys.stdout, flush=True)


def step(msg: str) -> None:
    _emit("▶", msg)


def ok(msg: str) -> None:
    _emit("✔", msg)


def info(msg: str) -> None:
    _emit("·", msg)


def warn(msg: str) -> None:
    _emit("⚠", msg)


def fail(msg: str) -> None:
    _emit("✖", msg)


def banner(title: str) -> None:
    line = "═" * max(20, len(title) + 4)
    print(f"\n{line}\n  {title}\n{line}", flush=True)

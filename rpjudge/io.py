"""Small file helpers. Every pipeline stage appends to JSONL so it can be stopped and resumed."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def iter_jsonl(path: Path) -> Iterator[dict]:
    if not Path(path).exists():
        return
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                # A half-written last line from an interrupted run: skip it, the stage will redo it.
                print(f"warning: {path}:{i} is not valid JSON ({exc}); skipped")


_THREAD_LOCK = threading.Lock()


@contextmanager
def _file_lock(path: Path, timeout_s: float = 60):
    """Cross-process lock (a sidecar .lock file created exclusively), so several pipeline processes
    and threads can append to the same JSONL without interleaving lines."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.time() + timeout_s
    with _THREAD_LOCK:
        while True:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if time.time() > deadline:  # stale lock from a killed process
                    try:
                        os.remove(lock)
                    except OSError:
                        pass
                    deadline = time.time() + timeout_s
                time.sleep(0.02)
        try:
            yield
        finally:
            os.close(fd)
            try:
                os.remove(lock)
            except OSError:
                pass


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _file_lock(path):
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted({k for r in rows for k in r})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stable_hash(*parts, n: int = 16) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:n]

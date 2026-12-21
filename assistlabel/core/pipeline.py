"""Manifest-driven batch pipeline with crash-safe resume.

``manifest.jsonl`` holds one JSON line per image: path, content hash, per-task
status/timings and result counts. During a run changed records are appended
incrementally (throttled) so large datasets avoid O(N) full rewrites every few
seconds; ``save()`` compacts atomically (tmp + rename) on phase/final saves.
An interrupted run can be resumed with ``--resume``; later lines win.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from ..io.dataset import atomic_write, durable_writes_enabled

STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_PENDING = "pending"


class TaskEntry(TypedDict, total=False):
    """One task entry inside a manifest record."""

    status: str
    seconds: float
    error: str
    n_objects: int
    source_image_hash: str
    model: str
    depth_saturated_ratio: float
    depth_width: int
    depth_height: int
    ontology_hash: str
    ontology_order_hash: str
    detect_params_hash: str
    detect_geometry_hash: str


class ManifestRecord(TypedDict, total=False):
    image: str
    tasks: dict[str, TaskEntry]
    total_objects: int


Runner = Callable[[Path], dict[str, Any] | None]


class ManifestLockedError(RuntimeError):
    """Raised when another process holds the manifest lock."""


# Strings repeated across every manifest record; interning shares one object
# per value instead of creating a fresh string from json.loads per line.
_INTERN_ENTRY_KEYS = (
    "status",
    "model",
    "ontology_hash",
    "ontology_order_hash",
    "detect_params_hash",
    "detect_geometry_hash",
)


def _intern_manifest_record(rec: dict) -> ManifestRecord:
    out: dict[str, Any] = {}
    for key, value in rec.items():
        if key == "tasks" and isinstance(value, dict):
            tasks: dict[str, Any] = {}
            for task, entry in value.items():
                if isinstance(entry, dict):
                    clean: dict[str, Any] = {}
                    for ek, ev in entry.items():
                        if ek in _INTERN_ENTRY_KEYS and isinstance(ev, str):
                            ev = sys.intern(ev)
                        clean[sys.intern(ek)] = ev
                    entry = clean
                tasks[sys.intern(task)] = entry
            value = tasks
        out[sys.intern(key)] = value
    return out


class Manifest:
    def __init__(self, path: str | Path, lock: bool = False, lock_timeout: float = 0.0):
        self.path = Path(path)
        self.records: dict[str, ManifestRecord] = {}  # keyed by image path string
        self._last_save = 0.0
        self._lock_fh = None
        # paths changed since the last persistence (mark/get -> incremental append)
        self._dirty: set[str] = set()
        # write-pool threads mark() while the main thread save()s
        self._mu = threading.RLock()
        # serialize file writes between concurrent phases' maybe_save()
        self._file_lock = threading.Lock()
        # serialize concurrent maybe_save() callers (parallel depth+detect)
        self._maybe_save_lock = threading.Lock()
        if lock:
            self._acquire(timeout=lock_timeout)
        self.load()

    def _acquire(self, timeout: float = 0.0) -> None:
        """Exclusive lock on ``<manifest>.lock`` (optionally waiting up to
        ``timeout`` seconds).

        Prevents two concurrent ``run`` processes from silently overwriting
        each other's progress. The lock file is created next to the manifest
        and is harmless to delete once no instance is running.
        """
        lock_path = self.path.with_name(self.path.name + ".lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            fh = open(lock_path, "a+")
            try:
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write("0")
                    fh.flush()
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_fh = fh
                return
            except OSError as exc:
                fh.close()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ManifestLockedError(
                        f"Manifest is locked by another AssistLabel process ({lock_path}). "
                        "Stop it, pass --wait-lock <seconds>, or delete the .lock file "
                        "if it was left behind by a crash."
                    ) from exc
                time.sleep(min(0.5, remaining))

    def release(self) -> None:
        if self._lock_fh is None:
            return
        try:
            self._lock_fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_fh.close()
            self._lock_fh = None

    # -- persistence -------------------------------------------------------
    def load(self) -> None:
        self.records = {}
        self._dirty = set()
        if not self.path.exists():
            return
        corrupt_middle = 0
        pending_bad = False
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if pending_bad:
                    corrupt_middle += 1
                    pending_bad = False
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    pending_bad = True  # tolerate a torn final line from a crash
                    continue
                if isinstance(rec, dict) and "image" in rec:
                    self.records[rec["image"]] = _intern_manifest_record(rec)
                else:
                    pending_bad = True
        if corrupt_middle:
            warnings.warn(
                f"{self.path}: ignored {corrupt_middle} corrupted manifest line(s) "
                "in the middle",
                RuntimeWarning,
                stacklevel=2,
            )

    def save(self) -> None:
        """Atomically compact all records into one line per image.

        A shallow snapshot of records is taken under ``self._mu`` and
        serialized/streamed to the temp file outside that lock, so writer
        threads calling ``mark()`` only block for the fast copy instead of the
        whole JSON encoding pass (measured ~186ms -> ~50ms at 50k records).
        ``_file_lock`` is held across the snapshot+write so an incremental
        maybe_save() cannot append between snapshot and rename and be lost;
        records changed after the snapshot are appended once before returning.
        """
        with self._file_lock:
            with self._mu:
                snapshot_dirty = set(self._dirty)
                self._dirty.clear()
                snapshot = []
                for rec in self.records.values():
                    snap = dict(rec)
                    tasks = rec.get("tasks")
                    if isinstance(tasks, dict):
                        snap["tasks"] = dict(tasks)
                    snapshot.append(snap)
            try:
                with atomic_write(
                    self.path, prefix=".manifest_", suffix=".tmp",
                    durable=durable_writes_enabled(),
                ) as f:
                    first = True
                    for rec in snapshot:
                        if not first:
                            f.write("\n")
                        f.write(json.dumps(
                            rec, ensure_ascii=False, separators=(",", ":")
                        ))
                        first = False
                    if not first:
                        f.write("\n")
            except BaseException:
                with self._mu:
                    self._dirty |= snapshot_dirty
                raise
            # Marks racing with serialization arrived after the snapshot;
            # append their latest state so save() still persists everything
            # that existed before it returns.
            with self._mu:
                pending = sorted(self._dirty)
                pending_snapshots = []
                for p in pending:
                    rec = self.records.get(p)
                    if rec is None:
                        continue
                    snap = dict(rec)
                    tasks = rec.get("tasks")
                    if isinstance(tasks, dict):
                        snap["tasks"] = dict(tasks)
                    pending_snapshots.append(snap)
                self._dirty.clear()
            if pending_snapshots:
                try:
                    lines = [
                        json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
                        for rec in pending_snapshots
                    ]
                    self._append_dirty(lines)
                except BaseException:
                    with self._mu:
                        self._dirty.update(pending)
                    raise
            self._last_save = time.monotonic()

    def _append_dirty(self, lines: list[str]) -> None:
        """Append changed records without rewriting the whole manifest."""
        if not lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_newline = rf.read(1) != b"\n"
        with open(self.path, "a", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            f.write("\n".join(lines) + "\n")
            f.flush()
            if durable_writes_enabled():
                os.fsync(f.fileno())

    def maybe_save(self, interval: float = 5.0) -> None:
        """Persist dirty records at most once per ``interval`` seconds.

        Incremental append keeps this O(changed images) instead of rewriting an
        ever-growing manifest; ``save()`` compacts once at phase/final end.
        Losing the last few seconds of status after a crash is harmless —
        affected images are simply reprocessed on resume.
        """
        with self._maybe_save_lock:
            now = time.monotonic()
            if now - self._last_save < interval:
                return
            with self._mu:
                if not self._dirty:
                    self._last_save = now
                    return
                dirty_paths = sorted(self._dirty)
                # Shallow-copy records (and their tasks dict): mark() replaces
                # entry dicts under _mu, so serialization can run outside the
                # lock without blocking writer threads.
                snapshots = []
                for p in dirty_paths:
                    rec = self.records.get(p)
                    if rec is None:
                        continue
                    snap = dict(rec)
                    tasks = rec.get("tasks")
                    if isinstance(tasks, dict):
                        snap["tasks"] = dict(tasks)
                    snapshots.append(snap)
                self._dirty.clear()
            try:
                lines = [
                    json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
                    for rec in snapshots
                ]
                with self._file_lock:
                    self._append_dirty(lines)
            except BaseException:
                with self._mu:
                    self._dirty.update(dirty_paths)
                raise
            self._last_save = now

    # -- record access -----------------------------------------------------
    def get(self, image_path: str) -> ManifestRecord:
        with self._mu:
            self._dirty.add(image_path)
            return self.records.setdefault(
                image_path, {"image": image_path, "tasks": {}, "total_objects": 0}
            )

    def mark(self, image_path: str, task: str, status: str, **extra: Any) -> TaskEntry:
        with self._mu:
            rec = self.get(image_path)
            entry: TaskEntry = {
                "status": sys.intern(status),
                **{
                    sys.intern(k): (
                        sys.intern(v)
                        if k in _INTERN_ENTRY_KEYS and isinstance(v, str)
                        else v
                    )
                    for k, v in extra.items()
                },
            }
            rec["tasks"][sys.intern(task)] = entry
            return entry

    def task_status(self, image_path: str, task: str) -> str | None:
        with self._mu:
            entry = self.records.get(image_path, {}).get("tasks", {}).get(task)
        return entry.get("status") if entry else None

    def is_done(self, image_path: str, task: str) -> bool:
        return self.task_status(image_path, task) == STATUS_DONE

    def summary(self) -> dict[str, Any]:
        with self._mu:
            per_task: dict[str, dict[str, int]] = {}
            for rec in self.records.values():
                for task, entry in rec.get("tasks", {}).items():
                    bucket = per_task.setdefault(task, {STATUS_DONE: 0, STATUS_FAILED: 0})
                    if entry.get("status") in bucket:
                        bucket[entry["status"]] += 1
        return {"images": len(self.records), "tasks": per_task}


@dataclass
class RunReport:
    total: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    seconds: float = 0.0
    failures: list[dict] = field(default_factory=list)

    def merge(self, other: "RunReport") -> None:
        self.total += other.total
        self.processed += other.processed
        self.skipped += other.skipped
        self.failed += other.failed
        self.seconds += other.seconds
        self.failures.extend(other.failures)


def run_image_tasks(
    image_path: Path,
    tasks: list[str],
    *,
    depth_runner: Runner | None = None,
    detect_runner: Runner | None = None,
    fuse_runner: Runner | None = None,
    manifest: Manifest | None = None,
    resume: bool = True,
) -> RunReport:
    """Run the requested tasks for one image.

    ``*_runner`` are callables ``fn(image_path) -> dict`` that do the actual
    work for each task; they are injected by the pipeline orchestrator so this
    function stays engine-agnostic and unit-testable with mock runners.
    """
    report = RunReport(total=1)
    runners = {"depth": depth_runner, "detect": detect_runner, "fuse": fuse_runner}
    key = str(image_path)
    start = time.perf_counter()

    for task in tasks:
        runner = runners[task]
        if runner is None:
            continue
        if resume and manifest is not None and manifest.is_done(key, task):
            report.skipped += 1
            continue
        t0 = time.perf_counter()
        try:
            result = runner(image_path) or {}
            elapsed = round(time.perf_counter() - t0, 3)
            if manifest is not None:
                result.pop("seconds", None)  # reserved: measured here
                manifest.mark(key, task, STATUS_DONE, seconds=elapsed, **result)
        except Exception as exc:  # noqa: BLE001 - batch must not die on one image
            elapsed = round(time.perf_counter() - t0, 3)
            report.failed += 1
            report.failures.append({"image": key, "task": task, "error": str(exc)})
            if manifest is not None:
                manifest.mark(key, task, STATUS_FAILED, seconds=elapsed, error=str(exc))
        else:
            report.processed += 1
            n = result.get("n_objects")
            if task == "detect" and isinstance(n, int) and manifest is not None:
                manifest.get(key)["total_objects"] = n

    report.seconds = time.perf_counter() - start
    return report

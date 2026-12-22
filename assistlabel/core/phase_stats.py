"""Measured phase wall-time stats (SQLite store with legacy JSON fallback)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ..io.dataset import atomic_write
from .store import RunStore, store_path

_PHASE_STATS_FILE = "run_stats.json"
_PHASE_STATS_LOCK = threading.Lock()


def _read_phase_stats(out_dir: str | Path) -> dict[str, dict[str, float]]:
    """Read phase stats from SQLite store when present, else run_stats.json."""
    db = store_path(out_dir)
    if db.exists():
        try:
            store = RunStore(db, lock=False, migrate_legacy=False)
            try:
                stats = store.read_phase_stats()
            finally:
                store.release()
            if stats:
                return stats
        except Exception:  # noqa: BLE001 - fall back to legacy file
            pass
    path = Path(out_dir) / _PHASE_STATS_FILE
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(tasks, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for task, entry in tasks.items():
        if not isinstance(entry, dict):
            continue
        processed = entry.get("processed")
        seconds = entry.get("seconds")
        if (
            isinstance(processed, (int, float))
            and isinstance(seconds, (int, float))
            and processed > 0 and seconds > 0
        ):
            out[str(task)] = {
                "processed": float(processed),
                "seconds": float(seconds),
            }
    return out


def _write_phase_stats(out_dir: str | Path, tasks: dict[str, dict[str, float]]) -> None:
    path = Path(out_dir) / _PHASE_STATS_FILE
    try:
        with atomic_write(path, prefix=".stats_", suffix=".json") as f:
            json.dump(
                {"version": 1, "tasks": tasks}, f,
                ensure_ascii=False, separators=(",", ":"),
            )
    except OSError:
        pass


def record_phase_stats(
    out_dir: str | Path, task: str, processed: int, seconds: float
) -> None:
    """Persist measured wall throughput for a phase (best effort).

    ``manifest.seconds`` only covers GPU inference, so ETA based on it is
    optimistic on decode/write-bound datasets (e.g. 4K PNG). Recording the
    actual phase wall time gives ``status`` a realistic per-image rate.
    """
    if processed <= 0 or seconds <= 0:
        return
    if store_path(out_dir).exists():
        try:
            store = RunStore(
                store_path(out_dir), lock=False, migrate_legacy=False
            )
            try:
                store.record_phase_stats(
                    str(task), int(processed), round(float(seconds), 4)
                )
            finally:
                store.release()
            return
        except Exception:  # noqa: BLE001 - fall back to legacy stats file
            pass
    with _PHASE_STATS_LOCK:
        tasks = _read_phase_stats(out_dir)
        tasks[str(task)] = {
            "processed": float(processed),
            "seconds": round(float(seconds), 4),
        }
        _write_phase_stats(out_dir, tasks)


def load_phase_wall_seconds(out_dir: str | Path) -> dict[str, float]:
    """Per-task wall seconds/image from ``run_stats.json`` (empty if absent)."""
    return {
        task: entry["seconds"] / entry["processed"]
        for task, entry in _read_phase_stats(out_dir).items()
    }

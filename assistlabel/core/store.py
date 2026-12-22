"""SQLite/WAL-backed persistent state and annotation store (v2 architecture).

A single database (``state.sqlite3``) replaces the three separate JSONL/JSON
state files as the authoritative run state:

- task status/timing/metadata (formerly ``manifest.jsonl``)
- per-image COCO fragments (formerly ``annotations.jsonl`` journal)
- images metadata and phase stats

WAL mode gives crash-safe atomic transactions and concurrent readers while a
single writer commits batches. Legacy ``manifest.jsonl`` / ``annotations.jsonl``
/ ``annotations.json`` files are still exported as compatibility views at
checkpoints and at the end of a run so existing tooling/CLI commands keep
working unchanged. New runs can also auto-migrate an existing legacy out_dir.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..io.dataset import atomic_write, durable_writes_enabled

# Lazy import keeps status/CLI startup free of annotation dependencies
# (cv2/numpy) while still sharing annotations' optional-orjson encoder.
_compact_dumps_impl = None


def _compact_dumps(obj: Any) -> str:
    global _compact_dumps_impl
    if _compact_dumps_impl is None:
        from ..io.annotations import _compact_dumps as impl
        _compact_dumps_impl = impl
    return _compact_dumps_impl(obj)


STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_PENDING = "pending"

STORE_FILENAME = "state.sqlite3"
SCHEMA_VERSION = 5


from .pipeline import ManifestLockedError


class StoreLockedError(ManifestLockedError):
    """Raised when another process holds the store lock."""


def _encode_payload(raw: bytes) -> tuple[bytes, int]:
    """Compress annotation payload (zlib level 1); fallback raw if not smaller."""
    try:
        compressed = zlib.compress(raw, 1)
        if len(compressed) < len(raw):
            return compressed, 1
    except zlib.error:
        pass
    return raw, 0


def encode_annotation_payload(raw: bytes) -> tuple[bytes, int]:
    """Public wrapper used by detect write workers to compress off ingest."""
    return _encode_payload(raw)


def _decode_payload(blob: bytes | memoryview | None, encoding: int | None) -> bytes:
    raw = bytes(blob or b"")
    if int(encoding or 0) == 1:
        return zlib.decompress(raw)
    return raw


_QA_SCORE_BUCKETS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.01)


def _score_bucket(score: float) -> str | None:
    for i, edge in enumerate(_QA_SCORE_BUCKETS):
        if score < edge:
            low = _QA_SCORE_BUCKETS[i - 1] if i else 0.0
            return f"{low:.1f}-{edge:.1f}"
    return None


def _annotation_stats_from_fragment(
    fragment: dict[str, Any] | None,
) -> tuple[int, float | None, str, str]:
    """Compute lightweight QA aggregates stored alongside each fragment."""
    anns = fragment.get("annotations") if isinstance(fragment, dict) else None
    if not isinstance(anns, list):
        anns = []
    category_counts: dict[str, int] = {}
    score_hist: dict[str, int] = {}
    min_score: float | None = None
    for ann in anns:
        if not isinstance(ann, dict):
            continue
        cid = ann.get("category_id")
        if cid is not None:
            key = str(cid)
            category_counts[key] = category_counts.get(key, 0) + 1
        try:
            score = float(ann.get("score", 1.0))
        except (TypeError, ValueError):
            score = 1.0
        if min_score is None or score < min_score:
            min_score = score
        bucket = _score_bucket(score)
        if bucket is not None:
            score_hist[bucket] = score_hist.get(bucket, 0) + 1
    return (
        len(anns),
        min_score,
        _compact_dumps(category_counts),
        _compact_dumps(score_hist),
    )


def open_read_store(out_dir: str | Path) -> "RunStore | None":
    """Open the sqlite state store read-only-ish without creating/migrating it."""
    path = store_path(out_dir)
    if not path.exists():
        return None
    try:
        return RunStore(path, lock=False, migrate_legacy=False)
    except (sqlite3.Error, OSError):
        return None


def store_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / STORE_FILENAME


def legacy_manifest_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / "manifest.jsonl"


def _task_entry_from_row(
    status: str, seconds: float | None, error: str | None, extras: str | None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"status": status}
    if extras:
        try:
            data = json.loads(extras)
            if isinstance(data, dict):
                entry.update(data)
        except (TypeError, ValueError):
            pass
    if seconds is not None:
        entry["seconds"] = float(seconds)
    if error is not None:
        entry["error"] = error
    return entry


class _RecordView:
    """Live mapping-like view over ``images``/``tasks`` tables.

    Supports the subset of the legacy ``Manifest.records`` dict interface used
    by runner/CLI/verify helpers (iteration, ``values``, ``items``, ``get``,
    ``__setitem__``) without loading everything into Python memory at once.
    """

    def __init__(self, store: "RunStore"):
        self._store = store

    _CHUNK = 256

    def __iter__(self) -> Iterator[str]:
        last = ""
        chunk = self._CHUNK
        while True:
            with self._store._mu:
                rows = self._store._conn.execute(
                    "SELECT key FROM images WHERE key > ? ORDER BY key LIMIT ?",
                    (last, chunk),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            for (key,) in rows:
                yield key

    def __len__(self) -> int:
        with self._store._mu:
            return int(
                self._store._conn.execute(
                    "SELECT COUNT(*) FROM images"
                ).fetchone()[0]
            )

    def __contains__(self, key: object) -> bool:
        with self._store._mu:
            row = self._store._conn.execute(
                "SELECT 1 FROM images WHERE key=?", (str(key),)
            ).fetchone()
        return row is not None

    def keys(self):
        return list(iter(self))

    def _iter_joined(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream image records in bounded chunks (no full-table fetchall)."""
        last = ""
        chunk = self._CHUNK
        while True:
            with self._store._mu:
                rows = self._store._conn.execute(
                    "SELECT key, total_objects FROM images WHERE key > ? "
                    "ORDER BY key LIMIT ?",
                    (last, chunk),
                ).fetchall()
                if not rows:
                    return
                last = rows[-1][0]
                keys = [row[0] for row in rows]
                placeholders = ",".join("?" for _ in keys)
                task_rows = self._store._conn.execute(
                    "SELECT image_key, task, status, seconds, error, extras "
                    f"FROM tasks WHERE image_key IN ({placeholders}) "
                    "ORDER BY image_key, task",
                    keys,
                ).fetchall()
            tasks_by_key: dict[str, dict[str, Any]] = {}
            for key, task, status, seconds, error, extras in task_rows:
                bucket = tasks_by_key.setdefault(key, {})
                bucket[task] = _task_entry_from_row(
                    status, seconds, error, extras
                )
            for key, total in rows:
                yield key, {
                    "image": key,
                    "tasks": tasks_by_key.get(key, {}),
                    "total_objects": int(total or 0),
                }

    def values(self) -> Iterator[dict[str, Any]]:
        for _key, rec in self._iter_joined():
            yield rec

    def items(self) -> Iterator[tuple[str, dict[str, Any]]]:
        yield from self._iter_joined()

    def get(self, key: str, default=None):
        rec = self._store.get_record(key)
        return default if rec is None else rec

    def __getitem__(self, key: str) -> dict[str, Any]:
        rec = self._store.get_record(key)
        if rec is None:
            raise KeyError(key)
        return rec

    def __setitem__(self, key: str, rec: dict[str, Any]) -> None:
        self._store.upsert_record(str(key), rec)


class _StoreFragmentView:
    """Fragment-store adapter over SQLite rows for COCO/journal exports."""

    def __init__(
        self,
        store: "RunStore",
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
    ):
        self._store = store
        self._ontology_hash = ontology_hash
        self._ontology_order_hash = ontology_order_hash
        self._drop_stale = drop_stale
        self.stale_names: set[str] = set()
        self.needs_rewrite = False
        self._meta: dict[str, tuple[int, int, str | None, str | None]] = {}
        self._load_meta()

    def _load_meta(self) -> None:
        with self._store._mu:
            rows = self._store._conn.execute(
                "SELECT file_name, width, height, ontology_hash, "
                "ontology_order_hash FROM annotations ORDER BY file_name"
            ).fetchall()
        for name, width, height, ont, order in rows:
            if self._drop_stale:
                same_ont = ont == self._ontology_hash
                same_order = (
                    self._ontology_order_hash is None
                    or order is None
                    or order == self._ontology_order_hash
                )
                if not (same_ont and same_order):
                    self.stale_names.add(name)
                    continue
            self._meta[name] = (
                int(width or 0), int(height or 0), ont, order
            )

    def __len__(self) -> int:
        return len(self._meta)

    def __contains__(self, name: object) -> bool:
        return name in self._meta

    def __iter__(self):
        return iter(self._meta)

    def keys(self):
        return self._meta.keys()

    def image_info(self, name: str) -> dict[str, Any]:
        width, height, _ont, _order = self._meta[name]
        return {"file_name": name, "width": width, "height": height}

    def __getitem__(self, name: str) -> dict[str, Any]:
        with self._store._mu:
            row = self._store._conn.execute(
                "SELECT payload, encoding FROM annotations WHERE file_name=?",
                (name,),
            ).fetchone()
        if row is None:
            raise KeyError(name)
        raw = _decode_payload(row[0], row[1])
        if not raw.strip():
            raise KeyError(name)
        return json.loads(raw.decode("utf-8"))

    def get(self, name: str, default=None):
        try:
            return self[name]
        except KeyError:
            return default

    def iter_fragments_sorted(self):
        for name in sorted(self._meta):
            yield name, self[name]

    def items(self):
        yield from self.iter_fragments_sorted()

    def values(self):
        for _name, frag in self.iter_fragments_sorted():
            yield frag

    def iter_raw_fragments_sorted(self):
        with self._store._mu:
            for name in sorted(self._meta):
                row = self._store._conn.execute(
                    "SELECT payload, encoding FROM annotations WHERE file_name=?",
                    (name,),
                ).fetchone()
                if row is None:
                    continue
                raw = _decode_payload(row[0], row[1])
                if not raw.endswith(b"\n"):
                    raw += b"\n"
                yield name, raw


class RunStore:
    """SQLite/WAL-backed task state + annotation fragment store."""

    def __init__(
        self,
        path: str | Path,
        *,
        lock: bool = False,
        lock_timeout: float = 0.0,
        legacy_out_dir: str | Path | None = None,
        migrate_legacy: bool = True,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._legacy_out_dir = (
            Path(legacy_out_dir) if legacy_out_dir is not None
            else self.path.parent
        )
        self._lock_fh = None
        self._mu = threading.RLock()
        self._last_save = 0.0
        self._closed = False
        if lock:
            self._acquire(timeout=lock_timeout)
        timeout_s = 30.0
        self._conn = sqlite3.connect(
            str(self.path), timeout=timeout_s, check_same_thread=False,
            isolation_level=None,
        )
        self._conn.execute("PRAGMA busy_timeout = 30000")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA wal_autocheckpoint = 1000")
        self._conn.execute("PRAGMA journal_size_limit = 67108864")
        self._setup_schema()
        if migrate_legacy:
            self._migrate_legacy_if_needed()
        self._sync_legacy_if_newer()

    # -- locking -----------------------------------------------------------
    def _lock_path(self) -> Path:
        # Same lock path as legacy Manifest so tools/tests and v2 runs exclude
        # each other on one out_dir.
        return self.path.parent / "manifest.jsonl.lock"

    def _acquire(self, timeout: float = 0.0) -> None:
        lock_path = self._lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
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
                    raise StoreLockedError(
                        f"State store is locked by another AssistLabel process "
                        f"({lock_path}). Stop it, pass --wait-lock <seconds>, or "
                        "delete the .lock file if left behind by a crash."
                    ) from exc
                time.sleep(min(0.5, remaining))

    def release(self) -> None:
        if self._lock_fh is not None:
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
        if not self._closed:
            try:
                with self._mu:
                    self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._closed = True

    def close(self) -> None:
        self.release()

    # -- schema / config ---------------------------------------------------
    def _setup_schema(self) -> None:
        durable = durable_writes_enabled()
        with self._mu:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute(
                f"PRAGMA synchronous = {'FULL' if durable else 'NORMAL'}"
            )
            try:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS images (
                        key TEXT PRIMARY KEY,
                        file_name TEXT,
                        width INTEGER NOT NULL DEFAULT 0,
                        height INTEGER NOT NULL DEFAULT 0,
                        total_objects INTEGER NOT NULL DEFAULT 0,
                        updated REAL NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS tasks (
                        image_key TEXT NOT NULL,
                        task TEXT NOT NULL,
                        status TEXT NOT NULL,
                        seconds REAL,
                        error TEXT,
                        extras TEXT NOT NULL DEFAULT '{}',
                        updated REAL NOT NULL DEFAULT 0,
                        PRIMARY KEY (image_key, task)
                    );
                    CREATE TABLE IF NOT EXISTS annotations (
                        file_name TEXT PRIMARY KEY,
                        image_key TEXT NOT NULL,
                        width INTEGER NOT NULL DEFAULT 0,
                        height INTEGER NOT NULL DEFAULT 0,
                        ontology_hash TEXT,
                        ontology_order_hash TEXT,
                        payload BLOB NOT NULL,
                        encoding INTEGER NOT NULL DEFAULT 0,
                        n_annotations INTEGER NOT NULL DEFAULT 0,
                        min_score REAL,
                        category_counts TEXT NOT NULL DEFAULT '{}',
                        score_hist TEXT NOT NULL DEFAULT '{}',
                        updated REAL NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS phase_stats (
                        task TEXT PRIMARY KEY,
                        wall_seconds REAL NOT NULL DEFAULT 0,
                        images INTEGER NOT NULL DEFAULT 0,
                        updated REAL NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS work_items (
                        image_key TEXT NOT NULL,
                        task TEXT NOT NULL,
                        weight INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'pending',
                        owner TEXT,
                        claimed_at REAL NOT NULL DEFAULT 0,
                        lease_until REAL NOT NULL DEFAULT 0,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        updated REAL NOT NULL DEFAULT 0,
                        PRIMARY KEY (image_key, task)
                    );
                    CREATE TABLE IF NOT EXISTS work_counters (
                        task TEXT NOT NULL,
                        status TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (task, status)
                    );
                    CREATE INDEX IF NOT EXISTS idx_tasks_task ON tasks(task, status);
                    CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotations(image_key);
                    CREATE INDEX IF NOT EXISTS idx_work_items_pending
                        ON work_items(status, weight DESC, image_key);
                    CREATE INDEX IF NOT EXISTS idx_work_items_task
                        ON work_items(task, status, weight DESC, image_key);
                    CREATE INDEX IF NOT EXISTS idx_work_items_image_status
                        ON work_items(image_key, status, task);
                    """
                )
                cols = {
                    row[1] for row in self._conn.execute(
                        "PRAGMA table_info(annotations)"
                    ).fetchall()
                }
                if "encoding" not in cols:
                    self._conn.execute(
                        "ALTER TABLE annotations ADD COLUMN "
                        "encoding INTEGER NOT NULL DEFAULT 0"
                    )
                for name, ddl in (
                    ("n_annotations",
                     "ALTER TABLE annotations ADD COLUMN "
                     "n_annotations INTEGER NOT NULL DEFAULT 0"),
                    ("min_score",
                     "ALTER TABLE annotations ADD COLUMN min_score REAL"),
                    ("category_counts",
                     "ALTER TABLE annotations ADD COLUMN "
                     "category_counts TEXT NOT NULL DEFAULT '{}'"),
                    ("score_hist",
                     "ALTER TABLE annotations ADD COLUMN "
                     "score_hist TEXT NOT NULL DEFAULT '{}'"),
                ):
                    if name not in cols:
                        self._conn.execute(ddl)
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) "
                    "VALUES('schema_version',?)",
                    (str(SCHEMA_VERSION),),
                )
            except BaseException:
                raise
        # Existing v4 databases may still have work_items rows from a crashed
        # run; rebuild the materialized counters once on upgrade.
        self._ensure_work_counters()
        self._backfill_annotation_stats_if_needed()

    def _migrate_legacy_if_needed(self) -> None:
        with self._mu:
            count = int(
                self._conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            )
            ann_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM annotations"
                ).fetchone()[0]
            )
            migrated = self._conn.execute(
                "SELECT value FROM meta WHERE key='legacy_migrated'"
            ).fetchone()
        if count or ann_count or migrated:
            return
        out_dir = self._legacy_out_dir
        manifest_path = out_dir / "manifest.jsonl"
        journal_path = out_dir / "annotations.jsonl"
        coco_path = out_dir / "annotations.json"
        has_legacy = manifest_path.exists() or journal_path.exists() or coco_path.exists()
        if not has_legacy:
            return
        # Import legacy manifest rows.
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict) and "image" in rec:
                            self.upsert_record(str(rec["image"]), rec)
            except OSError:
                pass
        # Import journal fragments; fall back to reconstructing from COCO.
        fragments: dict[str, dict] = {}
        if journal_path.exists():
            try:
                from ..io.annotations import fragment_store_iter

                for frag in fragment_store_iter(journal_path):
                    name = (frag.get("image") or {}).get("file_name")
                    if name:
                        fragments[name] = frag
            except Exception:  # noqa: BLE001
                pass
        if not fragments and coco_path.exists():
            try:
                from ..io.annotations import coco_load

                coco = coco_load(coco_path)
                fragments = _fragments_from_coco_dict(coco)
            except Exception:  # noqa: BLE001
                fragments = {}
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                for name, frag in fragments.items():
                    self._upsert_annotation_in_tx(str(name), frag, None)
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES('legacy_migrated','1')"
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        for key, path in (
            ("manifest_mtime_ns", manifest_path),
            ("journal_mtime_ns", journal_path),
        ):
            if path.exists():
                self._record_legacy_mtime(key, path)

    def _backfill_annotation_stats_if_needed(self) -> None:
        if self._meta("annotation_stats_version") == "1":
            return
        # Backfill old v2 rows that have payloads but zero/unset stats.
        last = ""
        updated = 0
        while True:
            with self._mu:
                rows = self._conn.execute(
                    "SELECT file_name, payload, encoding FROM annotations "
                    "WHERE file_name > ? ORDER BY file_name LIMIT 256",
                    (last,),
                ).fetchall()
            if not rows:
                break
            last = rows[-1][0]
            updates = []
            for name, payload, encoding in rows:
                try:
                    raw = _decode_payload(payload, encoding)
                    frag = json.loads(raw.decode("utf-8"))
                    stats = _annotation_stats_from_fragment(frag)
                except Exception:  # noqa: BLE001 - leave bad payload for verify
                    continue
                updates.append((stats[0], stats[1], stats[2], stats[3], name))
            if updates:
                with self._mu:
                    self._conn.execute("BEGIN")
                    try:
                        self._conn.executemany(
                            "UPDATE annotations SET n_annotations=?, min_score=?, "
                            "category_counts=?, score_hist=? WHERE file_name=?",
                            updates,
                        )
                        self._conn.execute("COMMIT")
                    except BaseException:
                        self._conn.execute("ROLLBACK")
                        raise
                updated += len(updates)
        with self._mu:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) "
                "VALUES('annotation_stats_version','1')"
            )

    def _meta(self, key: str) -> str | None:
        with self._mu:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key=?", (key,)
            ).fetchone()
        return str(row[0]) if row is not None else None

    def _record_legacy_mtime(self, key: str, path: Path) -> None:
        try:
            stat = path.stat()
        except OSError:
            return
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES(?, ?)",
                    (key, str(stat.st_mtime_ns)),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES(?, ?)",
                    (key + "_size", str(stat.st_size)),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _mtime_meta(self, key: str) -> int | None:
        raw = self._meta(key)
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def _sync_legacy_if_newer(self) -> None:
        """Import external edits to legacy manifest/journal files.

        Compatibility files are exported at the end of v2 runs; if a user or
        legacy tool later edits manifest.jsonl or annotations.jsonl, the next
        open of the store syncs those edits back into SQLite so resume/verify/
        repair interoperability matches v1 behavior. Stamps are recorded from
        the filesystem mtime itself (wall clock can differ by a few ms).
        """
        out_dir = self._legacy_out_dir
        manifest_path = out_dir / "manifest.jsonl"
        journal_path = out_dir / "annotations.jsonl"
        try:
            manifest_stat = (
                manifest_path.stat() if manifest_path.exists() else None
            )
            journal_stat = (
                journal_path.stat() if journal_path.exists() else None
            )
        except OSError:
            return
        stamp_manifest = self._mtime_meta("manifest_mtime_ns")
        stamp_journal = self._mtime_meta("journal_mtime_ns")
        size_manifest = self._mtime_meta("manifest_mtime_ns_size")
        size_journal = self._mtime_meta("journal_mtime_ns_size")
        manifest_changed = (
            manifest_stat is not None
            and stamp_manifest is not None
            and (
                manifest_stat.st_mtime_ns > stamp_manifest
                or (
                    size_manifest is not None
                    and manifest_stat.st_size != size_manifest
                )
            )
        )
        journal_changed = (
            journal_stat is not None
            and stamp_journal is not None
            and (
                journal_stat.st_mtime_ns > stamp_journal
                or (
                    size_journal is not None
                    and journal_stat.st_size != size_journal
                )
            )
        )
        try:
            if manifest_changed:
                self._replace_from_manifest_file(manifest_path)
                self._record_legacy_mtime("manifest_mtime_ns", manifest_path)
            if journal_changed:
                self._replace_annotations_from_journal_file(journal_path)
                self._record_legacy_mtime("journal_mtime_ns", journal_path)
        except (OSError, ValueError, sqlite3.Error):
            return

    def _replace_from_manifest_file(self, manifest_path: Path) -> None:
        records: dict[str, dict[str, Any]] = {}
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and "image" in rec:
                    records[str(rec["image"])] = rec
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("DELETE FROM tasks")
                self._conn.execute("DELETE FROM images")
                for key, rec in records.items():
                    tasks = rec.get("tasks") if isinstance(rec.get("tasks"), dict) else {}
                    total_objects = int(rec.get("total_objects", 0) or 0)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO images(key, file_name, "
                        "total_objects, updated) VALUES(?, ?, ?, ?)",
                        (key, Path(key).name, total_objects, now),
                    )
                    for task, entry in tasks.items():
                        if not isinstance(entry, dict):
                            continue
                        extra = dict(entry)
                        status = str(extra.pop("status", STATUS_PENDING))
                        seconds, error, extras_json = self._split_extra(extra)
                        self._conn.execute(
                            "INSERT OR REPLACE INTO tasks(image_key, task, status, "
                            "seconds, error, extras, updated) VALUES(?,?,?,?,?,?,?)",
                            (key, str(task), status, seconds, error,
                             extras_json, now),
                        )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _replace_annotations_from_journal_file(self, journal_path: Path) -> None:
        from ..io.annotations import fragment_store_iter

        fragments: dict[str, dict[str, Any]] = {}
        for frag in fragment_store_iter(journal_path):
            if not isinstance(frag, dict):
                continue
            name = (frag.get("image") or {}).get("file_name")
            if name:
                fragments[str(name)] = frag
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("DELETE FROM annotations")
                for name, frag in fragments.items():
                    self._upsert_annotation_in_tx(name, frag, None)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    # -- manifest-compatible API ------------------------------------------
    @property
    def records(self) -> _RecordView:
        return _RecordView(self)

    def _split_extra(
        self, extra: dict[str, Any]
    ) -> tuple[float | None, str | None, str]:
        seconds = extra.pop("seconds", None)
        error = extra.pop("error", None)
        if seconds is not None:
            try:
                seconds = float(seconds)
            except (TypeError, ValueError):
                seconds = None
        extras_json = _compact_dumps(extra or {})
        return seconds, (str(error) if error is not None else None), extras_json

    def mark(self, image_key: str, task: str, status: str, **extra: Any) -> dict[str, Any]:
        key = str(image_key)
        task = str(task)
        status = str(status)
        seconds, error, extras_json = self._split_extra(dict(extra))
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO images(key, file_name, updated) "
                    "VALUES(?, ?, ?)",
                    (key, Path(key).name, now),
                )
                self._conn.execute(
                    "INSERT INTO tasks(image_key, task, status, seconds, error, "
                    "extras, updated) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(image_key, task) DO UPDATE SET "
                    "status=excluded.status, seconds=excluded.seconds, "
                    "error=excluded.error, extras=excluded.extras, "
                    "updated=excluded.updated",
                    (key, task, status, seconds, error, extras_json, now),
                )
                self._conn.execute(
                    "UPDATE images SET updated=? WHERE key=?", (now, key)
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        entry: dict[str, Any] = {"status": status}
        entry.update(extra)
        if seconds is not None:
            entry["seconds"] = seconds
        if error is not None:
            entry["error"] = error
        return entry

    def mark_many(
        self, items: list[tuple[str, str, str, dict[str, Any]]]
    ) -> int:
        """Apply multiple task marks in one SQLite transaction.

        ``items`` is ``[(image_key, task, status, extra_dict), ...]``. Used by
        the depth write phase to amortize WAL/fsync overhead across a batch of
        completed writes.
        """
        if not items:
            return 0
        now = time.time()
        prepared = []
        for image_key, task, status, extra in items:
            extra_copy = dict(extra or {})
            seconds, error, extras_json = self._split_extra(extra_copy)
            prepared.append((
                str(image_key), str(task), str(status),
                seconds, error, extras_json,
            ))
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                for key, task, status, seconds, error, extras_json in prepared:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO images(key, file_name, updated) "
                        "VALUES(?, ?, ?)",
                        (key, Path(key).name, now),
                    )
                    self._conn.execute(
                        "INSERT INTO tasks(image_key, task, status, seconds, error, "
                        "extras, updated) VALUES(?,?,?,?,?,?,?) "
                        "ON CONFLICT(image_key, task) DO UPDATE SET "
                        "status=excluded.status, seconds=excluded.seconds, "
                        "error=excluded.error, extras=excluded.extras, "
                        "updated=excluded.updated",
                        (key, task, status, seconds, error, extras_json, now),
                    )
                    self._conn.execute(
                        "UPDATE images SET updated=? WHERE key=?", (now, key)
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return len(prepared)

    def get_record(self, image_key: str) -> dict[str, Any] | None:
        key = str(image_key)
        with self._mu:
            row = self._conn.execute(
                "SELECT total_objects FROM images WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                return None
            task_rows = self._conn.execute(
                "SELECT task, status, seconds, error, extras FROM tasks "
                "WHERE image_key=? ORDER BY task",
                (key,),
            ).fetchall()
        tasks = {
            task: _task_entry_from_row(status, seconds, error, extras)
            for task, status, seconds, error, extras in task_rows
        }
        return {
            "image": key,
            "tasks": tasks,
            "total_objects": int(row[0] or 0),
        }

    def get(self, image_key: str) -> dict[str, Any]:
        rec = self.get_record(image_key)
        if rec is None:
            rec = {"image": str(image_key), "tasks": {}, "total_objects": 0}
        return rec

    def _upsert_record_in_tx(
        self, key: str, rec: dict[str, Any], now: float
    ) -> None:
        tasks = rec.get("tasks") if isinstance(rec.get("tasks"), dict) else {}
        total_objects = int(rec.get("total_objects", 0) or 0)
        self._conn.execute(
            "INSERT INTO images(key, file_name, total_objects, updated) "
            "VALUES(?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
            "total_objects=excluded.total_objects, updated=excluded.updated",
            (key, Path(key).name, total_objects, now),
        )
        self._conn.execute("DELETE FROM tasks WHERE image_key=?", (key,))
        for task, entry in tasks.items():
            if not isinstance(entry, dict):
                continue
            extra = dict(entry)
            status = str(extra.pop("status", STATUS_PENDING))
            seconds, error, extras_json = self._split_extra(extra)
            self._conn.execute(
                "INSERT OR REPLACE INTO tasks(image_key, task, status, "
                "seconds, error, extras, updated) VALUES(?,?,?,?,?,?,?)",
                (key, str(task), status, seconds, error, extras_json, now),
            )

    def upsert_record(self, image_key: str, rec: dict[str, Any]) -> None:
        key = str(image_key)
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._upsert_record_in_tx(key, rec, now)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def delete_tasks(self, tasks: list[str] | set[str]) -> int:
        tasks = [str(t) for t in tasks]
        if not tasks:
            return 0
        placeholders = ",".join("?" for _ in tasks)
        with self._mu:
            cur = self._conn.execute(
                f"DELETE FROM tasks WHERE task IN ({placeholders})", tasks
            )
            return int(cur.rowcount or 0)

    def task_status(self, image_key: str, task: str) -> str | None:
        with self._mu:
            row = self._conn.execute(
                "SELECT status FROM tasks WHERE image_key=? AND task=?",
                (str(image_key), str(task)),
            ).fetchone()
        return str(row[0]) if row else None

    def is_done(self, image_key: str, task: str) -> bool:
        return self.task_status(image_key, task) == STATUS_DONE

    def iter_task_rows(
        self, tasks: list[str] | set[str] | None = None,
        *, chunk_size: int = 1024, include_extras: bool = True,
    ) -> Iterator[tuple[str, str, str, float | None, str | None, str]]:
        """Stream task status rows ``(image_key, task, status, seconds, error, extras)``.

        Uses a ``(image_key, task)`` keyset cursor so status/parameter checks do
        not materialize full per-image record dicts or rescan the images table;
        memory stays O(chunk_size) even for million-image stores. Pass
        ``include_extras=False`` for status aggregation to skip decoding the
        extras JSON column (yielded as ``""``).
        """
        wanted = None if tasks is None else {str(t) for t in tasks}
        if wanted is not None and not wanted:
            return
        chunk = max(1, int(chunk_size))
        last_key = ""
        last_task = ""
        cols = (
            "image_key, task, status, seconds, error, extras"
            if include_extras
            else "image_key, task, status, seconds, error"
        )
        while True:
            with self._mu:
                rows = self._conn.execute(
                    f"SELECT {cols} FROM tasks "
                    "WHERE (image_key, task) > (?, ?) "
                    "ORDER BY image_key, task LIMIT ?",
                    (last_key, last_task, chunk),
                ).fetchall()
            if not rows:
                return
            last_key = str(rows[-1][0])
            last_task = str(rows[-1][1])
            if include_extras:
                for key, task, status, seconds, error, extras in rows:
                    task_s = str(task)
                    if wanted is not None and task_s not in wanted:
                        continue
                    yield (
                        str(key), task_s, str(status), seconds, error,
                        str(extras or "{}"),
                    )
            else:
                for key, task, status, seconds, error in rows:
                    task_s = str(task)
                    if wanted is not None and task_s not in wanted:
                        continue
                    yield (
                        str(key), task_s, str(status), seconds, error, "",
                    )

    def done_image_keys(self, task: str) -> set[str]:
        """Image keys with ``task`` marked done (single indexed query)."""
        with self._mu:
            rows = self._conn.execute(
                "SELECT image_key FROM tasks WHERE task=? AND status=?",
                (str(task), STATUS_DONE),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def task_extras_mismatch_count(
        self, task: str, expected: dict[str, str]
    ) -> int:
        """Count done rows whose extras has any expected key mismatching.

        Missing/JSON-null keys are treated as compatible (legacy records);
        otherwise a present value unequal to the expected hash is a mismatch.
        Runs the comparison in SQLite's JSON1 in C instead of materializing and
        json-decoding every row in Python; falls back to Python on SQLite builds
        without JSON support or malformed extras JSON.
        """
        keys: list[tuple[str, str]] = []
        for key, value in expected.items():
            key_s = str(key)
            if not key_s.replace("_", "").isalnum():
                raise ValueError(f"invalid extras key: {key_s!r}")
            keys.append((key_s, str(value)))
        if not keys:
            return 0
        task_s = str(task)
        clauses = []
        params: list[Any] = [task_s]
        for key_s, value in keys:
            expr = f"json_extract(extras, '$.{key_s}')"
            clauses.append(f"({expr} IS NOT NULL AND {expr} != ?)")
            params.append(value)
        sql = (
            f"SELECT COUNT(*) FROM tasks WHERE task=? AND status=? AND ("
            + " OR ".join(clauses) + ")"
        )
        params.insert(1, STATUS_DONE)
        try:
            with self._mu:
                row = self._conn.execute(sql, params).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            pass
        count = 0
        for _key, _task, status, _sec, _err, extras_json in self.iter_task_rows(
            [task_s], include_extras=True
        ):
            if status != STATUS_DONE:
                continue
            try:
                data = json.loads(extras_json or "{}")
            except (TypeError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            if any(
                data.get(key_s) not in (None, value)
                for key_s, value in keys
            ):
                count += 1
        return count

    def summary(self) -> dict[str, Any]:
        with self._mu:
            images = int(
                self._conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            )
            rows = self._conn.execute(
                "SELECT task, status, COUNT(*) FROM tasks GROUP BY task, status"
            ).fetchall()
        per_task: dict[str, dict[str, int]] = {}
        for task, status, count in rows:
            bucket = per_task.setdefault(task, {STATUS_DONE: 0, STATUS_FAILED: 0})
            if status in bucket:
                bucket[status] += int(count)
        return {"images": images, "tasks": per_task}

    # -- annotations -------------------------------------------------------
    def _upsert_annotation_in_tx(
        self, file_name: str, fragment: dict[str, Any], image_key: str | None
    ) -> None:
        image = fragment.get("image") or {}
        width = int(image.get("width", 0) or 0)
        height = int(image.get("height", 0) or 0)
        raw = _compact_dumps(fragment).encode("utf-8")
        payload, encoding = _encode_payload(raw)
        n_ann, min_score, cat_counts, score_hist = (
            _annotation_stats_from_fragment(fragment)
        )
        ont = fragment.get("ontology_hash")
        order = fragment.get("ontology_order_hash")
        now = time.time()
        ikey = image_key or ""
        if image_key is not None:
            self._conn.execute(
                "INSERT OR IGNORE INTO images(key, file_name, width, height, updated) "
                "VALUES(?, ?, ?, ?, ?)",
                (ikey, Path(ikey).name, width, height, now),
            )
        self._conn.execute(
            "INSERT INTO annotations(file_name, image_key, width, height, "
            "ontology_hash, ontology_order_hash, payload, encoding, "
            "n_annotations, min_score, category_counts, score_hist, updated) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(file_name) DO UPDATE SET "
            "image_key=excluded.image_key, width=excluded.width, "
            "height=excluded.height, ontology_hash=excluded.ontology_hash, "
            "ontology_order_hash=excluded.ontology_order_hash, "
            "payload=excluded.payload, encoding=excluded.encoding, "
            "n_annotations=excluded.n_annotations, "
            "min_score=excluded.min_score, "
            "category_counts=excluded.category_counts, "
            "score_hist=excluded.score_hist, updated=excluded.updated",
            (file_name, ikey, width, height, ont, order, payload, encoding,
             n_ann, min_score, cat_counts, score_hist, now),
        )

    def record_detect_result(
        self,
        image_key: str,
        fragment: dict[str, Any],
        task_extra: dict[str, Any],
        raw_line: bytes | None = None,
    ) -> None:
        """Atomically store annotation fragment + done task state."""
        key = str(image_key)
        image = fragment.get("image") or {}
        name = str(image.get("file_name") or "")
        width = int(image.get("width", 0) or 0)
        height = int(image.get("height", 0) or 0)
        if raw_line is not None:
            raw = bytes(raw_line).rstrip(b"\r\n")
        else:
            raw = _compact_dumps(fragment).encode("utf-8")
        payload, encoding = _encode_payload(raw)
        n_ann, min_score, cat_counts, score_hist = (
            _annotation_stats_from_fragment(fragment)
        )
        ont = fragment.get("ontology_hash")
        order = fragment.get("ontology_order_hash")
        extra = dict(task_extra)
        seconds, error, extras_json = self._split_extra(extra)
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT INTO images(key, file_name, width, height, updated) "
                    "VALUES(?, ?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                    "file_name=excluded.file_name, updated=excluded.updated",
                    (key, Path(key).name, width, height, now),
                )
                self._conn.execute(
                    "INSERT INTO annotations(file_name, image_key, width, height, "
                    "ontology_hash, ontology_order_hash, payload, encoding, "
                    "n_annotations, min_score, category_counts, score_hist, updated) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(file_name) DO UPDATE SET "
                    "image_key=excluded.image_key, width=excluded.width, "
                    "height=excluded.height, ontology_hash=excluded.ontology_hash, "
                    "ontology_order_hash=excluded.ontology_order_hash, "
                    "payload=excluded.payload, encoding=excluded.encoding, "
                    "n_annotations=excluded.n_annotations, "
                    "min_score=excluded.min_score, "
                    "category_counts=excluded.category_counts, "
                    "score_hist=excluded.score_hist, updated=excluded.updated",
                    (name, key, width, height, ont, order, payload, encoding,
                     n_ann, min_score, cat_counts, score_hist, now),
                )
                self._conn.execute(
                    "INSERT INTO tasks(image_key, task, status, seconds, error, "
                    "extras, updated) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(image_key, task) DO UPDATE SET "
                    "status=excluded.status, seconds=excluded.seconds, "
                    "error=excluded.error, extras=excluded.extras, "
                    "updated=excluded.updated",
                    (key, "detect", STATUS_DONE, seconds, error, extras_json, now),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def record_detect_batch(
        self,
        rows: list[tuple[str, dict[str, Any], dict[str, Any], bytes | None]],
    ) -> None:
        """Persist a batch of detect results in one SQLite transaction."""
        if not rows:
            return
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                for row in rows:
                    if len(row) >= 5:
                        image_key, fragment, task_extra, raw_line, enc_in = row[:5]
                    else:
                        image_key, fragment, task_extra, raw_line = row
                        enc_in = None
                    key = str(image_key)
                    image = fragment.get("image") or {}
                    name = str(image.get("file_name") or "")
                    width = int(image.get("width", 0) or 0)
                    height = int(image.get("height", 0) or 0)
                    if raw_line is not None and enc_in is not None:
                        payload, encoding = bytes(raw_line), int(enc_in)
                    else:
                        if raw_line is not None:
                            raw = bytes(raw_line).rstrip(b"\r\n")
                        else:
                            raw = _compact_dumps(fragment).encode("utf-8")
                        payload, encoding = _encode_payload(raw)
                    n_ann, min_score, cat_counts, score_hist = (
                        _annotation_stats_from_fragment(fragment)
                    )
                    ont = fragment.get("ontology_hash")
                    order = fragment.get("ontology_order_hash")
                    extra = dict(task_extra)
                    seconds, error, extras_json = self._split_extra(extra)
                    self._conn.execute(
                        "INSERT INTO images(key, file_name, width, height, updated) "
                        "VALUES(?, ?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                        "file_name=excluded.file_name, updated=excluded.updated",
                        (key, Path(key).name, width, height, now),
                    )
                    self._conn.execute(
                        "INSERT INTO annotations(file_name, image_key, width, "
                        "height, ontology_hash, ontology_order_hash, payload, "
                        "encoding, n_annotations, min_score, category_counts, "
                        "score_hist, updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(file_name) DO UPDATE SET "
                        "image_key=excluded.image_key, width=excluded.width, "
                        "height=excluded.height, "
                        "ontology_hash=excluded.ontology_hash, "
                        "ontology_order_hash=excluded.ontology_order_hash, "
                        "payload=excluded.payload, encoding=excluded.encoding, "
                        "n_annotations=excluded.n_annotations, "
                        "min_score=excluded.min_score, "
                        "category_counts=excluded.category_counts, "
                        "score_hist=excluded.score_hist, "
                        "updated=excluded.updated",
                        (name, key, width, height, ont, order, payload,
                         encoding, n_ann, min_score, cat_counts, score_hist, now),
                    )
                    self._conn.execute(
                        "INSERT INTO tasks(image_key, task, status, seconds, "
                        "error, extras, updated) VALUES(?,?,?,?,?,?,?) "
                        "ON CONFLICT(image_key, task) DO UPDATE SET "
                        "status=excluded.status, seconds=excluded.seconds, "
                        "error=excluded.error, extras=excluded.extras, "
                        "updated=excluded.updated",
                        (key, "detect", STATUS_DONE, seconds, error,
                         extras_json, now),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def annotation_count(self) -> int:
        with self._mu:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM annotations"
                ).fetchone()[0]
            )

    def fragment_view(
        self,
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
    ) -> _StoreFragmentView:
        return _StoreFragmentView(
            self, ontology_hash, ontology_order_hash, drop_stale
        )

    def has_annotation(self, file_name: str) -> bool:
        with self._mu:
            row = self._conn.execute(
                "SELECT 1 FROM annotations WHERE file_name=?",
                (str(file_name),),
            ).fetchone()
        return row is not None

    # -- persistence / compatibility exports -------------------------------
    def maybe_save(self, interval: float = 5.0) -> None:
        """Checkpoint WAL periodically (all task writes are already committed)."""
        now = time.monotonic()
        if now - self._last_save < interval:
            return
        self._maybe_checkpoint()
        self._last_save = now

    def _maybe_checkpoint(self) -> None:
        try:
            with self._mu:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except sqlite3.Error:
            pass

    def save(self) -> None:
        """Checkpoint/truncate WAL; SQLite is the sole default persistence.

        Legacy JSON/COCO files are only written on explicit export requests
        (``export --format coco`` / ``export_manifest`` / ``export_journal``)
        or when ``compat_exports: true``.
        """
        try:
            with self._mu:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self._last_save = time.monotonic()

    # -- DB-native read helpers (verify/qa/viz/export/scheduler) -----------
    def iter_annotations(
        self,
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
        *,
        chunk_size: int = 64,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(file_name, fragment)`` ordered by name, bounded memory."""
        last = ""
        chunk = max(1, int(chunk_size))
        while True:
            with self._mu:
                rows = self._conn.execute(
                    "SELECT file_name, ontology_hash, ontology_order_hash, "
                    "payload, encoding FROM annotations WHERE file_name > ? "
                    "ORDER BY file_name LIMIT ?",
                    (last, chunk),
                ).fetchall()
            if not rows:
                return
            for name, ont, order, payload, encoding in rows:
                last = str(name)
                if drop_stale:
                    same_ont = ont == ontology_hash
                    same_order = (
                        ontology_order_hash is None
                        or order is None
                        or order == ontology_order_hash
                    )
                    if not (same_ont and same_order):
                        continue
                raw = _decode_payload(payload, encoding)
                yield last, json.loads(raw.decode("utf-8"))

    def get_annotation(self, file_name: str) -> dict[str, Any] | None:
        with self._mu:
            row = self._conn.execute(
                "SELECT payload, encoding FROM annotations WHERE file_name=?",
                (str(file_name),),
            ).fetchone()
        if row is None:
            return None
        raw = _decode_payload(row[0], row[1])
        return json.loads(raw.decode("utf-8"))

    def delete_task(self, image_key: str, task: str) -> bool:
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                cur = self._conn.execute(
                    "DELETE FROM tasks WHERE image_key=? AND task=?",
                    (str(image_key), str(task)),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return bool(cur.rowcount)

    def integrity_check(self, *, quick: bool = False) -> list[str]:
        pragma = "PRAGMA quick_check" if quick else "PRAGMA integrity_check"
        with self._mu:
            rows = self._conn.execute(pragma).fetchall()
        return [str(row[0]) for row in rows if str(row[0]).lower() != "ok"]

    def record_phase_stats(self, task: str, processed: int, seconds: float) -> None:
        if processed <= 0 or seconds <= 0:
            return
        now = time.time()
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT INTO phase_stats(task, wall_seconds, images, updated) "
                    "VALUES(?,?,?,?) ON CONFLICT(task) DO UPDATE SET "
                    "wall_seconds=excluded.wall_seconds, images=excluded.images, "
                    "updated=excluded.updated",
                    (str(task), float(seconds), int(processed), now),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def read_phase_stats(self) -> dict[str, dict[str, float]]:
        with self._mu:
            rows = self._conn.execute(
                "SELECT task, wall_seconds, images FROM phase_stats"
            ).fetchall()
        out: dict[str, dict[str, float]] = {}
        for task, wall, images in rows:
            if float(images or 0) > 0 and float(wall or 0) > 0:
                out[str(task)] = {
                    "processed": float(images),
                    "seconds": float(wall),
                }
        return out

    def export_coco(
        self,
        path: str | Path,
        categories: list[dict[str, Any]],
        *,
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
    ) -> Path:
        """Materialize a standard header-first COCO file on demand."""
        from ..io.annotations import coco_write_from_fragments

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fragments = self.fragment_view(
            ontology_hash, ontology_order_hash, drop_stale
        )
        coco_write_from_fragments(target, fragments, categories)
        return target

    def put_annotation(
        self, fragment: dict[str, Any], image_key: str | None = None
    ) -> None:
        name = str((fragment.get("image") or {}).get("file_name") or "")
        if not name:
            return
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                self._upsert_annotation_in_tx(name, fragment, image_key)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def set_categories(self, names: list[str]) -> None:
        cats = [
            {"id": i + 1, "name": str(name), "supercategory": ""}
            for i, name in enumerate(names)
        ]
        value = _compact_dumps(cats)
        with self._mu:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES('categories',?)",
                (value,),
            )

    def get_categories(self) -> list[dict[str, Any]]:
        raw = self._meta("categories")
        if not raw:
            return []
        try:
            cats = json.loads(raw)
            return cats if isinstance(cats, list) else []
        except ValueError:
            return []

    def list_annotation_images(self) -> list[tuple[str, int, int]]:
        with self._mu:
            rows = self._conn.execute(
                "SELECT file_name, width, height FROM annotations "
                "ORDER BY file_name"
            ).fetchall()
        return [
            (str(name), int(width or 0), int(height or 0))
            for name, width, height in rows
        ]

    def iter_raw_annotation_rows(
        self, *, chunk_size: int = 256
    ) -> Iterator[tuple]:
        """Stream raw annotation rows (compressed payload untouched)."""
        last = ""
        while True:
            with self._mu:
                rows = self._conn.execute(
                    "SELECT file_name, image_key, width, height, ontology_hash, "
                    "ontology_order_hash, payload, encoding, n_annotations, "
                    "min_score, category_counts, score_hist, updated "
                    "FROM annotations WHERE file_name > ? ORDER BY file_name "
                    "LIMIT ?",
                    (last, int(chunk_size)),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            for row in rows:
                yield row

    def iter_annotation_stats(
        self, *, chunk_size: int = 512
    ) -> Iterator[tuple[str, int, float | None, str, str]]:
        """Stream lightweight QA stats without decompressing payloads."""
        last = ""
        while True:
            with self._mu:
                rows = self._conn.execute(
                    "SELECT file_name, n_annotations, min_score, "
                    "category_counts, score_hist FROM annotations "
                    "WHERE file_name > ? ORDER BY file_name LIMIT ?",
                    (last, int(chunk_size)),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            for row in rows:
                yield row

    def merge_from_store(
        self,
        other_path: str | Path,
        *,
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
    ) -> tuple[int, int, int]:
        """Merge another RunStore (e.g. shard DB) into this one.

        Streaming/chunked both for records and raw compressed annotation
        payloads (no decompress/recompress when merging); returns
        ``(records_merged, annotations_merged, skipped_stale)``.
        """
        other = RunStore(
            other_path, lock=False, migrate_legacy=False,
        )
        records = 0
        annotations = 0
        skipped = 0
        try:
            now = time.time()
            chunk_records: list[tuple[str, dict[str, Any]]] = []
            for key, rec in other.records.items():
                chunk_records.append((key, rec))
                if len(chunk_records) >= 256:
                    with self._mu:
                        self._conn.execute("BEGIN")
                        try:
                            for k, r in chunk_records:
                                self._upsert_record_in_tx(k, r, now)
                            self._conn.execute("COMMIT")
                        except BaseException:
                            self._conn.execute("ROLLBACK")
                            raise
                    records += len(chunk_records)
                    chunk_records.clear()
            if chunk_records:
                with self._mu:
                    self._conn.execute("BEGIN")
                    try:
                        for k, r in chunk_records:
                            self._upsert_record_in_tx(k, r, now)
                        self._conn.execute("COMMIT")
                    except BaseException:
                        self._conn.execute("ROLLBACK")
                        raise
                records += len(chunk_records)

            pending_ann: list[tuple] = []
            for row in other.iter_raw_annotation_rows():
                (name, image_key, width, height, ont, order, payload, enc,
                 n_ann, min_score, cat_counts, score_hist, updated) = row
                if drop_stale:
                    same_ont = ont == ontology_hash
                    same_order = (
                        ontology_order_hash is None
                        or order is None
                        or order == ontology_order_hash
                    )
                    if not (same_ont and same_order):
                        skipped += 1
                        continue
                pending_ann.append((
                    name, image_key, width, height, ont, order,
                    payload, enc, n_ann, min_score, cat_counts,
                    score_hist, updated,
                ))
                if len(pending_ann) >= 256:
                    annotations += self._insert_raw_annotations(pending_ann)
                    pending_ann.clear()
            if pending_ann:
                annotations += self._insert_raw_annotations(pending_ann)
        finally:
            other.release()
        return records, annotations, skipped

    def _insert_raw_annotations(self, rows: list[tuple]) -> int:
        with self._mu:
            self._conn.execute("BEGIN")
            try:
                for (name, image_key, width, height, ont, order,
                     payload, enc, n_ann, min_score, cat_counts,
                     score_hist, updated) in rows:
                    self._conn.execute(
                        "INSERT INTO annotations(file_name, image_key, width, "
                        "height, ontology_hash, ontology_order_hash, payload, "
                        "encoding, n_annotations, min_score, category_counts, "
                        "score_hist, updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(file_name) DO UPDATE SET "
                        "image_key=excluded.image_key, width=excluded.width, "
                        "height=excluded.height, "
                        "ontology_hash=excluded.ontology_hash, "
                        "ontology_order_hash=excluded.ontology_order_hash, "
                        "payload=excluded.payload, encoding=excluded.encoding, "
                        "n_annotations=excluded.n_annotations, "
                        "min_score=excluded.min_score, "
                        "category_counts=excluded.category_counts, "
                        "score_hist=excluded.score_hist, "
                        "updated=excluded.updated",
                        (name, image_key, width, height, ont, order,
                         payload, enc, n_ann, min_score, cat_counts,
                         score_hist, updated),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return len(rows)

    def export_manifest(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else (
            self._legacy_out_dir / "manifest.jsonl"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(
            target, "w", encoding="utf-8",
            prefix=".manifest_", suffix=".tmp",
            durable=durable_writes_enabled(),
        ) as f:
            for _key, rec in self.records.items():
                f.write(_compact_dumps(rec))
                f.write("\n")
        self._record_legacy_mtime("manifest_mtime_ns", target)
        return target

    def export_journal(
        self,
        path: str | Path,
        *,
        ontology_hash: str | None = None,
        ontology_order_hash: str | None = None,
        drop_stale: bool = False,
    ) -> int:
        """Write legacy annotations.jsonl from SQLite rows (one line/image)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with self._mu:
            rows = self._conn.execute(
                "SELECT file_name, ontology_hash, ontology_order_hash, payload, "
                "encoding FROM annotations ORDER BY file_name"
            ).fetchall()
        with atomic_write(
            target, "wb", prefix=".coco_", suffix=".jsonl",
            durable=durable_writes_enabled(),
        ) as f:
            for _name, ont, order, payload, encoding in rows:
                if drop_stale:
                    same_ont = ont == ontology_hash
                    same_order = (
                        ontology_order_hash is None
                        or order is None
                        or order == ontology_order_hash
                    )
                    if not (same_ont and same_order):
                        continue
                raw = _decode_payload(payload, encoding)
                if not raw.endswith(b"\n"):
                    raw += b"\n"
                f.write(raw)
                count += 1
        self._record_legacy_mtime("journal_mtime_ns", target)
        return count

    # -- dynamic multi-worker work queue (v3) -----------------------------
    @staticmethod
    def _adjust_counter_tx(
        conn: sqlite3.Connection, task: str, status: str, delta: int
    ) -> None:
        if not delta:
            return
        cur = conn.execute(
            "UPDATE work_counters SET count=count+? WHERE task=? AND status=?",
            (int(delta), str(task), str(status)),
        )
        if cur.rowcount == 0:
            conn.execute(
                "INSERT INTO work_counters(task, status, count) "
                "VALUES(?, ?, ?)",
                (str(task), str(status), int(delta)),
            )

    def _ensure_work_counters(self) -> None:
        if self._meta("work_counters_version") == "1":
            return
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DROP INDEX IF EXISTS idx_work_items_status")
                self._conn.execute("DELETE FROM work_counters")
                self._conn.execute(
                    "INSERT INTO work_counters(task, status, count) "
                    "SELECT task, status, COUNT(*) FROM work_items "
                    "GROUP BY task, status"
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) "
                    "VALUES('work_counters_version','1')"
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def replace_work_items(self, items: list[tuple[str, str, int]]) -> int:
        """Atomically replace the dynamic-scheduler work queue.

        ``items`` is ``[(image_key, task, weight), ...]``. The coordinator
        calls this once before launching GPU workers; stale claims from a
        crashed previous run are dropped along with the old queue. Materialized
        ``work_counters`` are rebuilt in the same transaction.
        """
        now = time.time()
        unique: dict[tuple[str, str], int] = {}
        for key, task, weight in items:
            unique[(str(key), str(task))] = max(0, int(weight))
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM work_items")
                self._conn.execute("DELETE FROM work_counters")
                if unique:
                    self._conn.executemany(
                        "INSERT INTO work_items(image_key, task, weight, "
                        "status, updated) VALUES(?, ?, ?, 'pending', ?)",
                        [
                            (key, task, weight, now)
                            for (key, task), weight in unique.items()
                        ],
                    )
                    self._conn.execute(
                        "INSERT INTO work_counters(task, status, count) "
                        "SELECT task, 'pending', COUNT(*) FROM work_items "
                        "GROUP BY task"
                    )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) "
                    "VALUES('work_counters_version','1')"
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return len(unique)

    def _requeue_expired_tx(self, now: float) -> int:
        """Requeue expired claims inside an open write transaction."""
        rows = self._conn.execute(
            "SELECT task, COUNT(*) FROM work_items WHERE status='claimed' "
            "AND lease_until <= ? GROUP BY task",
            (now,),
        ).fetchall()
        if not rows:
            return 0
        cur = self._conn.execute(
            "UPDATE work_items SET status='pending', owner=NULL, "
            "lease_until=0, updated=? WHERE status='claimed' "
            "AND lease_until <= ?",
            (now, now),
        )
        for task, count in rows:
            self._adjust_counter_tx(
                self._conn, str(task), "claimed", -int(count)
            )
            self._adjust_counter_tx(
                self._conn, str(task), "pending", int(count)
            )
        return int(cur.rowcount or 0)

    def claim_work_items(
        self,
        owner: str,
        *,
        task: str | None = None,
        limit: int = 1,
        lease_seconds: float = 300.0,
        now: float | None = None,
    ) -> list[tuple[str, str]]:
        """Atomically claim pending work for one worker.

        ``task=None`` claims up to ``limit`` distinct images and all pending
        tasks for those images (image-centric fused worker); a task name
        claims up to ``limit`` task rows of that phase (phased fallback).
        Expired claims from crashed workers are requeued inside the same
        ``BEGIN IMMEDIATE`` transaction, so concurrent workers never double
        claim the same row. Returns ``[(image_key, task), ...]``.

        The image-wise claim streams the ``(status, weight DESC, image_key)``
        index in order and deduplicates in Python, avoiding an expensive
        SQL ``GROUP BY + MAX`` temporary B-tree on large queues.
        """
        now = time.time() if now is None else float(now)
        owner = str(owner)
        limit = max(1, int(limit))
        lease = max(1.0, float(lease_seconds))
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._requeue_expired_tx(now)
                if task is None:
                    keys: list[str] = []
                    seen: set[str] = set()
                    cur = self._conn.execute(
                        "SELECT image_key FROM work_items "
                        "WHERE status='pending' "
                        "ORDER BY weight DESC, image_key"
                    )
                    try:
                        while len(keys) < limit:
                            chunk = cur.fetchmany(max(64, limit * 4))
                            if not chunk:
                                break
                            for (image_key,) in chunk:
                                key_s = str(image_key)
                                if key_s in seen:
                                    continue
                                seen.add(key_s)
                                keys.append(key_s)
                                if len(keys) >= limit:
                                    break
                    finally:
                        cur.close()
                    rows: list[tuple[str, str]] = []
                    if keys:
                        placeholders = ",".join("?" for _ in keys)
                        rows = self._conn.execute(
                            "SELECT image_key, task FROM work_items "
                            "WHERE status='pending' AND image_key IN "
                            f"({placeholders}) ORDER BY image_key, task",
                            keys,
                        ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT image_key, task FROM work_items "
                        "WHERE task=? AND status='pending' "
                        "ORDER BY weight DESC, image_key LIMIT ?",
                        (str(task), limit),
                    ).fetchall()
                claimed_by_task: dict[str, int] = {}
                for key, row_task in rows:
                    self._conn.execute(
                        "UPDATE work_items SET status='claimed', owner=?, "
                        "claimed_at=?, lease_until=?, attempts=attempts+1, "
                        "updated=? WHERE image_key=? AND task=?",
                        (owner, now, now + lease, now, key, row_task),
                    )
                    task_s = str(row_task)
                    claimed_by_task[task_s] = claimed_by_task.get(task_s, 0) + 1
                for task_s, count in claimed_by_task.items():
                    self._adjust_counter_tx(
                        self._conn, task_s, "pending", -count
                    )
                    self._adjust_counter_tx(
                        self._conn, task_s, "claimed", count
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return [(str(key), str(row_task)) for key, row_task in rows]

    def complete_work_item(
        self, image_key: str, task: str, owner: str | None = None
    ) -> bool:
        """Mark a claimed work row done (only the owning worker unless None)."""
        now = time.time()
        task_s = str(task)
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if owner is None:
                    cur = self._conn.execute(
                        "UPDATE work_items SET status='done', owner=NULL, "
                        "lease_until=0, updated=? WHERE image_key=? AND task=? "
                        "AND status='claimed'",
                        (now, str(image_key), task_s),
                    )
                else:
                    cur = self._conn.execute(
                        "UPDATE work_items SET status='done', owner=NULL, "
                        "lease_until=0, updated=? WHERE image_key=? AND task=? "
                        "AND status='claimed' AND owner=?",
                        (now, str(image_key), task_s, str(owner)),
                    )
                changed = int(cur.rowcount or 0) > 0
                if changed:
                    self._adjust_counter_tx(self._conn, task_s, "claimed", -1)
                    self._adjust_counter_tx(self._conn, task_s, "done", 1)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return changed

    def requeue_owner(self, owner: str, now: float | None = None) -> int:
        """Return all claimed rows of a dead worker to the pending pool."""
        now = time.time() if now is None else float(now)
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT task, COUNT(*) FROM work_items "
                    "WHERE status='claimed' AND owner=? GROUP BY task",
                    (str(owner),),
                ).fetchall()
                if not rows:
                    self._conn.execute("COMMIT")
                    return 0
                cur = self._conn.execute(
                    "UPDATE work_items SET status='pending', owner=NULL, "
                    "lease_until=0, updated=? WHERE status='claimed' AND owner=?",
                    (now, str(owner)),
                )
                for task_s, count in rows:
                    self._adjust_counter_tx(
                        self._conn, str(task_s), "claimed", -int(count)
                    )
                    self._adjust_counter_tx(
                        self._conn, str(task_s), "pending", int(count)
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return int(cur.rowcount or 0)

    def requeue_expired(self, now: float | None = None) -> int:
        """Return lease-expired claimed rows to the pending pool."""
        now = time.time() if now is None else float(now)
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                changed = self._requeue_expired_tx(now)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return int(changed)

    def renew_work_lease(
        self, owner: str, lease_seconds: float = 300.0,
        now: float | None = None,
    ) -> int:
        """Extend all claims owned by a live worker (heartbeat)."""
        now = time.time() if now is None else float(now)
        lease = max(1.0, float(lease_seconds))
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE work_items SET lease_until=?, updated=? "
                    "WHERE status='claimed' AND owner=?",
                    (now + lease, now, str(owner)),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return int(cur.rowcount or 0)

    def work_status(self, task: str | None = None) -> dict[str, int]:
        """Counts of work rows by status (optionally for one task).

        Reads the materialized counters maintained transactionally by
        claim/complete/requeue/replace, so progress polling is O(tasks)
        regardless of queue size.
        """
        counts = {"total": 0, "pending": 0, "claimed": 0, "done": 0}
        with self._mu:
            if task is None:
                rows = self._conn.execute(
                    "SELECT status, SUM(count) FROM work_counters "
                    "GROUP BY status"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT status, count FROM work_counters WHERE task=?",
                    (str(task),),
                ).fetchall()
        for status, count in rows:
            status_s = str(status)
            value = int(count or 0)
            if status_s in counts and value > 0:
                counts[status_s] += value
                counts["total"] += value
        return counts

    def work_active_tasks(self) -> list[str]:
        """Tasks that still have pending or claimed work rows."""
        with self._mu:
            rows = self._conn.execute(
                "SELECT DISTINCT task FROM work_counters "
                "WHERE status IN ('pending', 'claimed') AND count > 0 "
                "ORDER BY task"
            ).fetchall()
        return [str(row[0]) for row in rows]

    def work_failures(self) -> list[dict[str, str]]:
        """Failed work items (joined to the task table for error text)."""
        with self._mu:
            rows = self._conn.execute(
                "SELECT wi.image_key, wi.task, COALESCE(t.error, '') "
                "FROM work_items wi LEFT JOIN tasks t "
                "ON t.image_key = wi.image_key AND t.task = wi.task "
                "WHERE t.status = 'failed' ORDER BY wi.image_key, wi.task"
            ).fetchall()
        return [
            {"image": str(key), "task": str(task), "error": str(err or "failed")}
            for key, task, err in rows
        ]

    def clear_work_items(self) -> int:
        """Remove the dynamic work queue after a run is finalized."""
        with self._mu:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute("DELETE FROM work_items")
                self._conn.execute("DELETE FROM work_counters")
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return int(cur.rowcount or 0)

    def export_phase_stats(self, path: str | Path | None = None) -> Path | None:
        with self._mu:
            rows = self._conn.execute(
                "SELECT task, wall_seconds, images FROM phase_stats"
            ).fetchall()
        if not rows:
            return None
        target = Path(path) if path is not None else (
            self._legacy_out_dir / "run_stats.json"
        )
        payload = {
            "tasks": {
                task: {
                    "wall_seconds": float(wall or 0.0),
                    "images": int(images or 0),
                    "updated": time.time(),
                }
                for task, wall, images in rows
            }
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(
            target, "w", encoding="utf-8",
            prefix=".stats_", suffix=".json",
            durable=durable_writes_enabled(),
        ) as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        return target


def _fragments_from_coco_dict(coco: dict[str, Any]) -> dict[str, dict[str, Any]]:
    images = {
        im.get("id"): im
        for im in coco.get("images", []) if isinstance(im, dict)
    }
    frags: dict[str, dict[str, Any]] = {}
    for im in images.values():
        name = im.get("file_name")
        if not name:
            continue
        frags[name] = {
            "image": {
                "file_name": name,
                "width": int(im.get("width", 0) or 0),
                "height": int(im.get("height", 0) or 0),
            },
            "annotations": [],
        }
    for ann in coco.get("annotations", []):
        if not isinstance(ann, dict):
            continue
        im = images.get(ann.get("image_id"))
        if not im or im.get("file_name") not in frags:
            continue
        item = {
            k: v for k, v in ann.items() if k not in ("image_id", "id")
        }
        frags[im["file_name"]]["annotations"].append(item)
    return frags

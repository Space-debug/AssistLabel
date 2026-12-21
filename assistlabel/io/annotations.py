"""Annotation I/O: COCO (detect 原生产物) + 语义 PNG + RLE 工具。

detect 任务直接产出：
- ``annotations.json``   COCO（polygon/RLE 实例掩码 + bbox + score）
- ``annotations.jsonl``  每图一行 fragment 的增量日志（崩溃后可重建）
- ``semantic_viz/``      由 ``assistlabel viz`` 从 COCO 派生，非 run 产物

本模块提供：RLE 编解码、COCO store 增删存取、ultralytics 训练布局导出、
以及 labelme 兼容读写（互操作用）。
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import warnings
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.engine import Detection
from ..core.geometry import mask_to_polygons, mask_to_ultralytics_polygons
from .dataset import (
    atomic_write,
    durable_writes_enabled,
    output_stem,
    raise_on_output_collisions,
    resolve_image_path,
)

LABELME_VERSION = "5.4.1"

# Compact JSON for machine-read artifacts (annotations/journal/manifest):
# drops separator spaces, ~13% smaller on polygon-heavy files and slightly
# faster to serialize/parse. Human-edited labelme files keep indentation.
_COMPACT_JSON: dict[str, Any] = {"ensure_ascii": False, "separators": (",", ":")}

try:  # optional 2-4x faster JSON encoder for polygon-heavy journals
    import orjson as _orjson
except Exception:  # noqa: BLE001 - stdlib fallback keeps zero extra deps
    _orjson = None


def _compact_dumps(obj: Any) -> str:
    if _orjson is not None:
        try:
            return _orjson.dumps(obj).decode("utf-8")
        except Exception:  # noqa: BLE001 - unsupported value types -> stdlib
            pass
    return json.dumps(obj, **_COMPACT_JSON)


def _fragment_json(fragment: dict) -> str:
    """Serialize a journal fragment with ``annotations`` as the last key.

    Putting the bulky array last lets the lazy index read only the small
    metadata prefix (image/width/height/ontology hashes) without parsing all
    polygon coordinates on resume/merge.
    """
    if "annotations" in fragment and next(reversed(fragment)) != "annotations":
        ordered = {k: v for k, v in fragment.items() if k != "annotations"}
        ordered["annotations"] = fragment["annotations"]
        fragment = ordered
    return _compact_dumps(fragment)


def fragment_line_bytes(fragment: dict) -> bytes:
    """One journal line (JSON + newline) encoded for append_many_raw."""
    return (_fragment_json(fragment) + "\n").encode("utf-8")


def _parse_fragment_line(raw: bytes) -> dict:
    """Parse a journal line, using the metadata prefix when ``annotations`` is last."""
    stripped = raw.rstrip()
    if stripped.endswith(b"]}"):
        idx = raw.find(b'"annotations"')
        if idx > 0:
            prefix = raw[:idx].rstrip()
            if prefix.endswith(b","):
                prefix = prefix[:-1].rstrip()
            try:
                frag = json.loads(prefix + b',"annotations":[]}')
            except (UnicodeDecodeError, json.JSONDecodeError):
                frag = None
            if isinstance(frag, dict):
                return frag
    return json.loads(raw.decode("utf-8"))


def _intern_hash(value: Any) -> Any:
    """Share repeated short ontology hash strings across indexed entries."""
    return sys.intern(value) if isinstance(value, str) else value


class _FdReader:
    """Read-only file cache using ``os.pread`` where available (POSIX)."""

    def __init__(self):
        self._fds: dict[str, int] = {}
        self._pread = None if os.name == "nt" else getattr(os, "pread", None)

    def read_at(self, path: str | Path, offset: int, length: int) -> bytes:
        if self._pread is not None:
            key = str(path)
            try:
                fd = self._fds.get(key)
                if fd is None:
                    fd = os.open(key, os.O_RDONLY)
                    self._fds[key] = fd
                chunks = []
                pos = int(offset)
                remaining = int(length)
                while remaining > 0:
                    chunk = self._pread(fd, remaining, pos)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    pos += len(chunk)
                    remaining -= len(chunk)
                return b"".join(chunks) if len(chunks) != 1 else chunks[0]
            except OSError:
                self.close_file(path)
        with open(path, "rb") as f:
            f.seek(int(offset))
            return f.read(int(length))

    def close_file(self, path: str | Path) -> None:
        fd = self._fds.pop(str(path), None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        for fd in list(self._fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# COCO store utilities (detect 任务的原生输出格式)
# ---------------------------------------------------------------------------
def coco_load(path: str | Path) -> dict:
    """Load an existing COCO dict (or an empty one) with stable sections."""
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            coco = json.load(f)
    else:
        coco = {}
    coco.setdefault("images", [])
    coco.setdefault("annotations", [])
    coco.setdefault("categories", [])
    return coco


def coco_save(coco: dict, path: str | Path) -> None:
    """Atomically write a COCO dict (tmp + rename, like the manifest)."""
    # Header-first key order lets streaming consumers read categories/images
    # without scanning the annotations array (JSON object order is irrelevant
    # to standard COCO readers).
    ordered: dict[str, Any] = {}
    for key in ("categories", "images", "annotations"):
        if key in coco:
            ordered[key] = coco[key]
    for key, value in coco.items():
        if key not in ordered:
            ordered[key] = value
    with atomic_write(
        path, prefix=".coco_", suffix=".json",
        durable=durable_writes_enabled(),
    ) as f:
        json.dump(ordered, f, **_COMPACT_JSON)


def coco_empty_store(class_names: list[str]) -> dict:
    return {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i + 1, "name": name, "supercategory": ""}
            for i, name in enumerate(class_names)
        ],
    }


def coco_upsert_image(coco: dict, file_name: str, width: int, height: int) -> int:
    """Insert or replace an image entry; drops that image's old annotations.

    Returns the (possibly new) image_id.
    """
    for im in coco["images"]:
        if im["file_name"] == file_name:
            im["width"], im["height"] = int(width), int(height)
            coco["annotations"] = [
                a for a in coco["annotations"] if a["image_id"] != im["id"]
            ]
            return im["id"]
    nid = max((im["id"] for im in coco["images"]), default=0) + 1
    coco["images"].append(
        {"id": nid, "file_name": file_name, "width": int(width), "height": int(height)}
    )
    return nid


def coco_next_annotation_id(coco: dict) -> int:
    return max((a["id"] for a in coco["annotations"]), default=0) + 1


# ---------------------------------------------------------------------------
# Incremental fragment journal (annotations.jsonl)
#
# Rewriting annotations.json after every few seconds is O(N^2) on large
# datasets. Instead each finished image appends one fragment:
#     {"image": {...}, "annotations": [...]}
# to a JSONL journal; annotations.json is rebuilt once at the end of the phase.
# A line is flushed before the manifest marks the image done, so a crash can
# never leave a ``done`` record whose labels were never persisted.
# ---------------------------------------------------------------------------
def fragment_store_path(coco_path: str | Path) -> Path:
    """Journal path next to annotations.json (``annotations.jsonl``)."""
    return Path(coco_path).with_suffix(".jsonl")


def fragment_store_iter(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield journal fragments line by line (streaming, O(1) memory).

    A torn final line (crash mid-write) is ignored silently; corrupted lines
    in the middle are skipped with a RuntimeWarning so they do not hide data
    loss. Later duplicate lines for the same image simply yield later.
    """
    p = Path(path)
    if not p.exists():
        return
    corrupt_middle = 0
    pending_bad = False
    with open(p, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if pending_bad:
                corrupt_middle += 1
                pending_bad = False
            try:
                frag = json.loads(line)
            except json.JSONDecodeError:
                pending_bad = True
                continue
            if not isinstance(frag, dict):
                pending_bad = True
                continue
            yield frag
    if corrupt_middle:
        warnings.warn(
            f"{p}: ignored {corrupt_middle} corrupted journal line(s) in the middle",
            RuntimeWarning,
            stacklevel=2,
        )


def fragment_store_load(path: str | Path) -> dict[str, dict]:
    """Load fragments keyed by COCO ``file_name``; later lines win."""
    out: dict[str, dict] = {}
    for frag in fragment_store_iter(path):
        name = (frag.get("image") or {}).get("file_name")
        if name:
            out[name] = frag
    return out


class FragmentJournalWriter:
    """Persistent append handle for the journal, with batched fsync.

    Opens the journal once per phase instead of per write and remembers
    whether the existing file needs a separating newline (torn tail repair).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = None
        self._needs_newline = False

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._needs_newline = False
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                self._needs_newline = rf.read(1) != b"\n"
        self._fh = open(self.path, "ab")

    def append_many(
        self, fragments: list[dict], *, durable: bool = False
    ) -> list[tuple[int, int]]:
        if not fragments:
            return []
        lines = [fragment_line_bytes(fragment) for fragment in fragments]
        return self.append_many_raw(lines, durable=durable)

    def append_many_raw(
        self, lines: list[bytes], *, durable: bool = False
    ) -> list[tuple[int, int]]:
        """Append pre-encoded journal lines (one newline-terminated line each).

        Lets write-pool workers perform JSON serialization off the single
        ingest thread; ingest only handles ordered append + fsync + manifest.
        """
        if not lines:
            return []
        if self._fh is None:
            self._open()
        positions: list[tuple[int, int]] = []
        try:
            if self._needs_newline:
                self._fh.write(b"\n")
                self._needs_newline = False
            for raw in lines:
                line = raw if raw.endswith(b"\n") else raw + b"\n"
                start = self._fh.tell()
                self._fh.write(line)
                positions.append((start, len(line)))
            self._fh.flush()
            if durable:
                os.fsync(self._fh.fileno())
        except BaseException:
            # A partial write may have left the tail mid-line; close so the
            # next open re-checks the file's trailing byte.
            self.close()
            raise
        return positions

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None


def fragment_store_append_many(
    path: str | Path, fragments: list[dict], *, durable: bool = False
) -> list[tuple[int, int]]:
    """Append several fragments in one write; returns ``(offset, length)`` per
    line in the written file (byte offsets, useful for lazy readers).

    Groups per-image journal writes (one open + one flush/fsync instead of one
    per image) while preserving the torn-tail repair and durability contract
    of :func:`fragment_store_append`.
    """
    writer = FragmentJournalWriter(path)
    try:
        return writer.append_many(fragments, durable=durable)
    finally:
        writer.close()


def fragment_store_append(
    path: str | Path, fragment: dict, *, durable: bool = False
) -> None:
    """Append one fragment and flush it to the OS before returning.

    If a previous crash left a torn line without a trailing newline, repair
    the separator first: otherwise the new JSON would be glued onto the torn
    bytes and become unparseable too (silently losing a ``done`` image's
    labels on the next resume). With ``durable=True`` the append is fsynced
    so a power loss cannot lose it after the image is marked done.
    """
    fragment_store_append_many(path, [fragment], durable=durable)


class LazyFragmentStore:
    """Journal-backed fragment mapping that keeps only small metadata in RAM.

    Every fragment's payload (polygon coordinates / RLE strings) stays on
    disk; the store indexes ``file_name -> (offset, length, width, height)``
    by scanning the journal once. Reading a fragment seeks and parses just
    that line. This keeps detect-phase memory proportional to the number of
    images rather than the total annotation volume while preserving the
    mapping interface used by the COCO writer / compaction helpers.
    """

    def __init__(
        self,
        path: str | Path,
        entries: dict[str, tuple[int, int, int, int, str | None, str | None]],
        stale_names: set[str],
        needs_rewrite: bool = False,
    ):
        self.path = Path(path)
        self._entries = entries
        self.stale_names = stale_names
        self._reader = _FdReader()
        # True when the on-disk journal has duplicate/corrupt/stale lines or
        # an image was overwritten; otherwise the journal is already compact
        # and the end-of-phase rewrite can be skipped.
        self.needs_rewrite = needs_rewrite

    def close(self) -> None:
        self._reader.close()

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def keys(self):
        return self._entries.keys()

    def items(self):
        for name in self._entries:
            yield name, self[name]

    def values(self):
        for name in self._entries:
            yield self[name]

    def get(self, name: str, default=None):
        if name not in self._entries:
            return default
        return self[name]

    def entry_meta(self, name: str) -> tuple[str | None, str | None, int, int]:
        _offset, _length, width, height, ont, order = self._entries[name]
        return ont, order, width, height

    def image_info(self, name: str) -> dict[str, Any]:
        _offset, _length, width, height, _ont, _order = self._entries[name]
        return {"file_name": name, "width": width, "height": height}

    def __getitem__(self, name: str) -> dict:
        offset, length, *_meta = self._entries[name]
        raw = self._reader.read_at(self.path, offset, length)
        frag = json.loads(raw.decode("utf-8"))
        if not isinstance(frag, dict):
            raise KeyError(f"fragment for {name!r} is not a JSON object")
        return frag

    def iter_fragments_sorted(self):
        """Yield ``(file_name, fragment)`` in sorted name order, one at a time."""
        for name in sorted(self._entries):
            yield name, self[name]

    def _raw_fragment(self, name: str) -> bytes:
        offset, length, *_meta = self._entries[name]
        return self._reader.read_at(self.path, offset, length)

    def iter_raw_fragments_sorted(self):
        """Yield ``(file_name, raw_line_bytes)`` for compaction without re-encoding."""
        for name in sorted(self._entries):
            yield name, self._raw_fragment(name)

    def record_written(
        self, name: str, offset: int, length: int, fragment: dict
    ) -> None:
        if name in self._entries:
            self.needs_rewrite = True
        image = fragment.get("image") or {}
        self._entries[name] = (
            int(offset),
            int(length),
            int(image.get("width", 0) or 0),
            int(image.get("height", 0) or 0),
            _intern_hash(fragment.get("ontology_hash")),
            _intern_hash(fragment.get("ontology_order_hash")),
        )
        self.stale_names.discard(name)


class MergedFragmentStore:
    """Read-only union of lazy fragment stores (shard merge).

    Keeps only per-image offsets/paths in RAM; fragment payloads are read from
    whichever journal/COCO source owns each image, one at a time.
    """

    def __init__(self):
        # name -> ("disk", Path, offset, length, width, height)
        #      or ("mem", dict)
        self._entries: dict[str, tuple] = {}
        self.stale_names: set[str] = set()
        self._reader = _FdReader()

    def close(self) -> None:
        self._reader.close()

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def keys(self):
        return self._entries.keys()

    def items(self):
        for name in self._entries:
            yield name, self[name]

    def values(self):
        for name in self._entries:
            yield self[name]

    def get(self, name: str, default=None):
        if name not in self._entries:
            return default
        return self[name]

    def put_lazy(self, name: str, src: LazyFragmentStore) -> None:
        offset, length, width, height, _ont, _order = src._entries[name]
        self._entries[name] = ("disk", src.path, offset, length, width, height)

    def put_fragment(self, name: str, frag: dict) -> None:
        self._entries[name] = ("mem", frag)

    def image_info(self, name: str) -> dict[str, Any]:
        entry = self._entries[name]
        if entry[0] == "mem":
            image = entry[1].get("image") or {}
            return {
                "file_name": name,
                "width": int(image.get("width", 0) or 0),
                "height": int(image.get("height", 0) or 0),
            }
        _tag, _path, _offset, _length, width, height = entry
        return {"file_name": name, "width": width, "height": height}

    def __getitem__(self, name: str) -> dict:
        entry = self._entries[name]
        if entry[0] == "mem":
            return entry[1]
        _tag, path, offset, length, _width, _height = entry
        raw = self._reader.read_at(path, offset, length)
        frag = json.loads(raw.decode("utf-8"))
        if not isinstance(frag, dict):
            raise KeyError(f"fragment for {name!r} is not a JSON object")
        return frag

    def iter_fragments_sorted(self):
        for name in sorted(self._entries):
            yield name, self[name]

    def iter_raw_fragments_sorted(self):
        for name in sorted(self._entries):
            entry = self._entries[name]
            if entry[0] == "mem":
                raw = (_fragment_json(entry[1]) + "\n").encode("utf-8")
            else:
                _tag, path, offset, length, _width, _height = entry
                raw = self._reader.read_at(path, offset, length)
            yield name, raw


def fragment_store_lazy(
    path: str | Path,
    *,
    ontology_hash: str | None = None,
    ontology_order_hash: str | None = None,
    drop_stale: bool = False,
) -> LazyFragmentStore:
    """Index a journal into a :class:`LazyFragmentStore` with optional
    ontology filtering (same last-line-wins semantics as
    :func:`fragment_store_load` + ``_load_ontology_fragments``)."""
    p = Path(path)
    entries: dict[str, tuple[int, int, int, int, str | None, str | None]] = {}
    stale_names: set[str] = set()
    needs_rewrite = False
    if not p.exists():
        return LazyFragmentStore(p, entries, stale_names, needs_rewrite)
    with open(p, "rb") as f:
        while True:
            offset = f.tell()
            raw = f.readline()
            if not raw:
                break
            line = raw.strip()
            if not line:
                continue
            try:
                frag = _parse_fragment_line(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                needs_rewrite = True
                continue
            if not isinstance(frag, dict):
                needs_rewrite = True
                continue
            image = frag.get("image") or {}
            name = image.get("file_name")
            if not name:
                needs_rewrite = True
                continue
            if name in entries:
                needs_rewrite = True
            ont = _intern_hash(frag.get("ontology_hash"))
            order = _intern_hash(frag.get("ontology_order_hash"))
            if drop_stale:
                same_ont = ont == ontology_hash
                same_order = (
                    ontology_order_hash is None
                    or order is None
                    or order == ontology_order_hash
                )
                if not (same_ont and same_order):
                    entries.pop(name, None)
                    stale_names.add(name)
                    needs_rewrite = True
                    continue
                stale_names.discard(name)
            entries[name] = (
                offset,
                len(raw),
                int(image.get("width", 0) or 0),
                int(image.get("height", 0) or 0),
                ont,
                order,
            )
    return LazyFragmentStore(p, entries, stale_names, needs_rewrite)


def fragment_store_rewrite(path: str | Path, fragments: dict[str, dict]) -> None:
    """Atomically compact the journal to one line per image."""
    if hasattr(fragments, "iter_raw_fragments_sorted"):
        # Copy existing journal lines byte-for-byte: compaction must not
        # re-parse/re-serialize every polygon list.
        with atomic_write(
            path, "wb", prefix=".coco_", suffix=".jsonl",
            durable=durable_writes_enabled(),
        ) as f:
            for _name, raw in fragments.iter_raw_fragments_sorted():
                if raw and not raw.endswith(b"\n"):
                    raw += b"\n"
                f.write(raw)
        return
    if hasattr(fragments, "iter_fragments_sorted"):
        items = fragments.iter_fragments_sorted()
    else:
        items = ((name, fragments[name]) for name in sorted(fragments))
    with atomic_write(
        path, prefix=".coco_", suffix=".jsonl",
        durable=durable_writes_enabled(),
    ) as f:
        for _name, frag in items:
            f.write(_fragment_json(frag) + "\n")


class _JsonStream:
    """Incremental JSON token reader backed by a sliding text buffer."""

    def __init__(self, f, chunk_size: int):
        self._f = f
        self._chunk_size = max(1, int(chunk_size))
        self._buf = ""
        self._pos = 0
        self._eof = False
        # Reuse one decoder instead of constructing it for every token.
        self._decoder = json.JSONDecoder()

    def _fill(self, grow: bool = False) -> bool:
        if self._eof:
            return False
        if grow:
            # A single token larger than the current chunk: grow geometrically
            # so repeated raw_decode retries stay linear instead of quadratic.
            self._chunk_size = min(self._chunk_size * 2, 128 * 1024 * 1024)
        chunk = self._f.read(self._chunk_size)
        if not chunk:
            self._eof = True
            return False
        if self._pos:
            self._buf = self._buf[self._pos:] + chunk
            self._pos = 0
        else:
            self._buf += chunk
        return True

    def skip_ws(self) -> None:
        while True:
            buf, n = self._buf, len(self._buf)
            pos = self._pos
            while pos < n and buf[pos] in " \t\r\n":
                pos += 1
            self._pos = pos
            if pos < n:
                return
            if not self._fill():
                return

    def peek(self) -> str:
        self.skip_ws()
        if self._pos >= len(self._buf):
            return ""
        return self._buf[self._pos]

    def consume(self, ch: str) -> None:
        self.skip_ws()
        if self._pos >= len(self._buf) or self._buf[self._pos] != ch:
            got = self._buf[self._pos:self._pos + 1]
            raise json.JSONDecodeError(
                f"Expected {ch!r}, got {got!r}", self._buf, self._pos
            )
        self._pos += 1

    def decode(self):
        decoder = self._decoder
        while True:
            self.skip_ws()
            if self._pos >= len(self._buf):
                raise json.JSONDecodeError(
                    "Unexpected end of JSON", self._buf, self._pos
                )
            try:
                obj, end = decoder.raw_decode(self._buf, self._pos)
            except json.JSONDecodeError:
                if self._fill(grow=True):
                    continue
                raise
            # A token ending exactly at the buffer boundary may be split (e.g.
            # a number whose remaining digits live in the next chunk); reload
            # once before accepting it when not at EOF.
            if end >= len(self._buf) and not self._eof and self._fill():
                continue
            self._pos = end
            return obj

def iter_coco(
    path: str | Path, chunk_size: int = 1 << 20
) -> Iterator[tuple[str, str, Any]]:
    """Stream a COCO JSON file without materializing it.

    Yields ``(event, key, value)`` events:

    - ``("array_start", key, None)`` / ``("array_end", key, None)`` around a
      top-level JSON array (``images`` / ``annotations`` / ``categories`` ...)
    - ``("item", key, element)`` for each element of such an array
    - ``("value", key, value)`` for a non-array top-level member (``info`` ...)

    Memory stays bounded by the chunk size plus the largest single element;
    malformed input raises :class:`json.JSONDecodeError`.
    """
    with open(path, "r", encoding="utf-8") as f:
        stream = _JsonStream(f, chunk_size)
        if stream.peek() != "{":
            raise json.JSONDecodeError(
                "Expected a JSON object for COCO", stream._buf, stream._pos
            )
        stream.consume("{")
        if stream.peek() == "}":
            stream.consume("}")
            if stream.peek() != "":
                raise json.JSONDecodeError("Extra data after COCO object", stream._buf, stream._pos)
            return
        while True:
            key = stream.decode()
            if not isinstance(key, str):
                raise json.JSONDecodeError("COCO keys must be strings", stream._buf, stream._pos)
            stream.consume(":")
            if stream.peek() == "[":
                stream.consume("[")
                yield "array_start", key, None
                if stream.peek() == "]":
                    stream.consume("]")
                else:
                    while True:
                        item = stream.decode()
                        yield "item", key, item
                        ch = stream.peek()
                        if ch == ",":
                            stream.consume(",")
                        elif ch == "]":
                            stream.consume("]")
                            break
                        else:
                            raise json.JSONDecodeError(
                                f"Expected ',' or ']' in COCO array {key!r}",
                                stream._buf, stream._pos,
                            )
                yield "array_end", key, None
            else:
                value = stream.decode()
                yield "value", key, value
            ch = stream.peek()
            if ch == ",":
                stream.consume(",")
                continue
            if ch == "}":
                stream.consume("}")
                if stream.peek() != "":
                    raise json.JSONDecodeError(
                        "Extra data after COCO object", stream._buf, stream._pos
                    )
                return
            raise json.JSONDecodeError(
                "Expected ',' or '}' after COCO member", stream._buf, stream._pos
            )


def coco_header_streamable(
    path: str | Path, chunk_size: int = 1 << 20
) -> tuple[list[dict], list[dict]] | None:
    """Read COCO ``categories`` + ``images`` from a headered file cheaply.

    Returns ``None`` when the file is not in the stream-friendly layout
    (categories/images arrays before annotations), so callers can fall back to
    a full ``coco_load``. Stops as soon as both header arrays end, never
    scanning the annotations array.
    """
    categories: list[dict] = []
    images: list[dict] = []
    started_cat = started_img = False
    done_cat = done_img = False
    try:
        for event, key, value in iter_coco(path, chunk_size=chunk_size):
            if key == "annotations":
                return None  # annotations before complete header
            if key == "categories":
                if event == "array_start":
                    started_cat = True
                elif event == "array_end":
                    done_cat = True
                elif event == "item":
                    categories.append(value)
                elif event == "value":
                    return None
            elif key == "images":
                if event == "array_start":
                    started_img = True
                elif event == "array_end":
                    done_img = True
                elif event == "item":
                    if not isinstance(value, dict):
                        return None
                    images.append(value)
                elif event == "value":
                    return None
            if started_cat and started_img and done_cat and done_img:
                break
    except (OSError, ValueError):
        return None
    if not (done_cat and done_img):
        return None
    return categories, images


def iter_coco_annotation_groups(
    path: str | Path, chunk_size: int = 1 << 20
) -> Iterator[tuple[Any, list[dict]]]:
    """Yield contiguous ``(image_id, annotations)`` groups from a COCO file.

    Only the annotations array is materialized one image group at a time.
    Raises ``ValueError`` if an image's annotations are non-contiguous (a
    layout the streaming exporters fall back to full load for).
    """
    closed_ids: set = set()
    current_id = None
    current: list[dict] = []
    started = False
    for event, key, value in iter_coco(path, chunk_size=chunk_size):
        if key != "annotations" or event != "item":
            continue
        if not isinstance(value, dict):
            raise ValueError("COCO annotation entry is not an object")
        iid = value.get("image_id")
        if not started:
            started = True
            current_id = iid
            current = [value]
        elif iid == current_id:
            current.append(value)
        else:
            if current_id in closed_ids:
                raise ValueError("non-contiguous COCO annotations for an image")
            closed_ids.add(current_id)
            yield current_id, current
            current_id = iid
            current = [value]
    if started:
        if current_id in closed_ids:
            raise ValueError("non-contiguous COCO annotations for an image")
        yield current_id, current


def coco_write_from_fragments(
    path: str | Path, fragments: dict[str, dict], categories: list[dict]
) -> None:
    """Write a fresh COCO aggregate directly from journal fragments.

    Unlike ``apply_fragments_to_coco`` + ``coco_save`` this never materializes
    the full in-memory annotation list (or loads an old annotations.json), so
    peak RAM stays roughly ``fragments`` instead of ~2-3x for large datasets.
    The output is identical to merging the fragments into an empty COCO store.
    """
    names = sorted(fragments)
    image_ids = {name: i + 1 for i, name in enumerate(names)}
    lazy_images = hasattr(fragments, "image_info")
    lazy_frags = hasattr(fragments, "iter_fragments_sorted")
    with atomic_write(
        path, prefix=".coco_", suffix=".json",
        durable=durable_writes_enabled(),
    ) as f:
        f.write('{"categories":')
        f.write(_compact_dumps(categories))
        f.write(',"images":[')
        for i, name in enumerate(names):
            if lazy_images:
                image = fragments.image_info(name)
            else:
                image = fragments[name].get("image") or {}
            entry = {
                "id": image_ids[name],
                "file_name": name,
                "width": int(image.get("width", 0)),
                "height": int(image.get("height", 0)),
            }
            if i:
                f.write(",")
            f.write(_compact_dumps(entry))

        f.write('],"annotations":[')
        ann_id = 1
        first = True
        if lazy_frags:
            frag_items = fragments.iter_fragments_sorted()
        else:
            frag_items = ((name, fragments[name]) for name in names)
        for name, frag in frag_items:
            iid = image_ids[name]
            for ann in frag.get("annotations", []):
                item = dict(ann)
                item["image_id"] = iid
                item["id"] = ann_id
                ann_id += 1
                if not first:
                    f.write(",")
                first = False
                f.write(_compact_dumps(item))

        f.write("]}")


def coco_merge_fragments_streamed(
    path: str | Path,
    fragments: dict[str, dict],
    categories: list[dict],
    drop_names: set[str] | None = None,
) -> None:
    """Stream-merge fragments into an existing COCO file in place.

    Equivalent to ``coco_load`` + ``apply_fragments_to_coco`` + ``coco_save``
    but keeps only image metadata and the set of covered image IDs in RAM,
    streaming kept old annotations and fragment payloads one at a time.
    """
    p = Path(path)
    old_images: list[dict] = []
    # Header-first files (the layout written by coco_save) expose categories +
    # images before annotations, so the first pass never decodes the huge
    # annotations array. Legacy layouts fall back to a full scan for images.
    header = coco_header_streamable(p)
    if header is not None:
        _categories, old_images = header
    else:
        for event, key, value in iter_coco(p):
            if key == "images" and event == "item" and isinstance(value, dict):
                old_images.append(value)

    by_name = {im["file_name"]: im for im in old_images}
    drop = set(drop_names or ())
    stale_ids: set = set()
    if drop:
        stale_ids = {
            by_name[name]["id"]
            for name in drop
            if name in by_name and name not in fragments
        }
        if stale_ids:
            old_images = [
                im for im in old_images if im.get("id") not in stale_ids
            ]
            by_name = {im["file_name"]: im for im in old_images}
    next_image_id = max((im["id"] for im in old_images), default=0) + 1
    names = sorted(fragments)
    for name in names:
        if hasattr(fragments, "image_info"):
            image = fragments.image_info(name)
        else:
            image = fragments[name].get("image") or {}
        entry = by_name.get(name)
        if entry is None:
            entry = {
                "id": next_image_id,
                "file_name": name,
                "width": int(image.get("width", 0)),
                "height": int(image.get("height", 0)),
            }
            next_image_id += 1
            by_name[name] = entry
            old_images.append(entry)
        else:
            entry["width"] = int(image.get("width", entry.get("width", 0)))
            entry["height"] = int(image.get("height", entry.get("height", 0)))

    remove_ids = {by_name[name]["id"] for name in names} | stale_ids
    with atomic_write(
        p, prefix=".coco_", suffix=".json",
        durable=durable_writes_enabled(),
    ) as f:
        f.write('{"categories":')
        f.write(_compact_dumps(categories))
        f.write(',"images":[')
        for i, im in enumerate(old_images):
            if i:
                f.write(",")
            f.write(_compact_dumps(im))
        f.write('],"annotations":[')
        first = True
        next_ann_id = 1
        extra: dict[str, Any] = {}
        for event, key, value in iter_coco(p):
            if event == "value":
                extra[key] = value
                continue
            if key != "annotations" or event != "item" or not isinstance(value, dict):
                continue
            if value.get("image_id") in remove_ids:
                continue
            if not first:
                f.write(",")
            first = False
            f.write(_compact_dumps(value))
            try:
                ann_id = int(value.get("id", 0) or 0)
            except (TypeError, ValueError):
                ann_id = 0
            if ann_id >= next_ann_id:
                next_ann_id = ann_id + 1
        image_ids = {name: by_name[name]["id"] for name in names}
        for name in names:
            iid = image_ids[name]
            for ann in fragments[name].get("annotations", []):
                item = dict(ann)
                item["image_id"] = iid
                item["id"] = next_ann_id
                next_ann_id += 1
                if not first:
                    f.write(",")
                first = False
                f.write(_compact_dumps(item))
        f.write("]")
        for key, value in extra.items():
            f.write(",")
            f.write(_compact_dumps(key))
            f.write(":")
            f.write(_compact_dumps(value))
        f.write("}")


def apply_fragments_to_coco(
    coco: dict,
    fragments: dict[str, dict],
    drop_names: set[str] | None = None,
) -> dict:
    """Merge the journal into a COCO store, replacing any earlier annotations
    for the same image (so re-runs / ``--redo-detect`` never duplicate).

    ``drop_names`` are image ``file_name``s whose old annotations must be
    removed even though they are not covered by ``fragments`` (e.g. stale
    ontology fragments dropped during ``--redo-detect``).
    """
    coco.setdefault("images", [])
    by_name = {im["file_name"]: im for im in coco["images"]}
    drop_names = set(drop_names or ())
    stale_ids: set[int] = set()
    if drop_names:
        stale_ids = {
            by_name[name]["id"]
            for name in drop_names
            if name in by_name and name not in fragments
        }
        if stale_ids:
            coco["images"] = [
                im for im in coco["images"] if im.get("id") not in stale_ids
            ]
            by_name = {im["file_name"]: im for im in coco["images"]}
    next_image_id = max((im["id"] for im in coco["images"]), default=0) + 1

    for name in sorted(fragments):
        frag = fragments[name]
        image = frag.get("image") or {}
        entry = by_name.get(name)
        if entry is None:
            entry = {
                "id": next_image_id,
                "file_name": name,
                "width": int(image.get("width", 0)),
                "height": int(image.get("height", 0)),
            }
            next_image_id += 1
            by_name[name] = entry
            coco["images"].append(entry)
        else:
            entry["width"] = int(image.get("width", entry.get("width", 0)))
            entry["height"] = int(image.get("height", entry.get("height", 0)))

    # drop previous annotations for every image the journal covers (plus
    # explicitly dropped stale images)
    remove_ids = {by_name[name]["id"] for name in fragments} | stale_ids
    kept = [a for a in coco.get("annotations", []) if a.get("image_id") not in remove_ids]

    next_ann_id = max((a.get("id", 0) for a in kept), default=0) + 1
    for name in sorted(fragments):
        image_id = by_name[name]["id"]
        for ann in fragments[name].get("annotations", []):
            item = dict(ann)
            item["image_id"] = image_id
            item["id"] = next_ann_id
            next_ann_id += 1
            kept.append(item)

    coco["annotations"] = kept
    return coco


# ---------------------------------------------------------------------------
# RLE helpers (COCO 压缩 RLE，pycocotools 标准格式)
# ---------------------------------------------------------------------------
def rle_encode(mask: np.ndarray) -> dict:
    """bool (H, W) mask -> COCO compressed RLE via pycocotools.

    Returns {"size": [h, w], "counts": str} — counts 为 LEB128 紧凑字符串，
    JSON 体积远小于未压缩的 int 列表，是标准 COCO 分割格式。
    """
    from pycocotools import mask as _mask

    arr = np.asarray(mask)
    if arr.dtype != np.bool_:
        arr = arr > 0
    # pycocotools accepts bool Fortran-order directly — only one layout copy
    # instead of the old bool->uint8 + assignment chain (2.5x faster).
    arr = np.asfortranarray(arr)
    rle = _mask.encode(arr)
    counts = rle["counts"]
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("latin-1")  # bytes -> str for JSON
    return {"size": list(rle["size"]), "counts": counts}


def rle_encode_roi(
    mask: np.ndarray, bbox: tuple[int, int, int, int],
    height: int, width: int,
) -> dict:
    """Encode a cropped ROI mask to COCO compressed RLE without full-mask alloc.

    Builds the uncompressed run counts from an ``height x ROI_width`` Fortran
    buffer (only the object's columns), merges the leading/trailing all-zero
    columns, then lets pycocotools compress via ``frPyObjects``. Output is
    byte-identical to encoding a full-resolution mask with pycocotools.
    """
    from pycocotools import mask as _mask

    x0, y0, x1, y1 = (int(v) for v in bbox)
    arr = np.asarray(mask)
    if arr.dtype != np.bool_:
        arr = arr > 0
    rh, rw = y1 - y0, x1 - x0
    if (
        rh <= 0 or rw <= 0 or x0 < 0 or y0 < 0
        or x1 > width or y1 > height or arr.shape != (rh, rw)
    ):
        raise ValueError("invalid ROI/mask shape for rle_encode_roi")
    block = np.zeros((height, rw), dtype=bool, order="F")
    block[y0:y1, :] = arr
    flat = block.ravel(order="F")
    transitions = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(
        np.concatenate(([0], transitions, [flat.size]))
    ).astype(np.int64)
    if flat[0]:
        counts = np.concatenate(([0], counts))
    prefix_zeros = x0 * height
    suffix_zeros = (width - x1) * height
    if prefix_zeros:
        counts[0] += prefix_zeros
    if suffix_zeros:
        if len(counts) % 2 == 1:
            counts[-1] += suffix_zeros
        else:
            counts = np.concatenate((counts, [suffix_zeros]))
    rle = _mask.frPyObjects(
        {"size": [height, width], "counts": counts.tolist()},
        height, width,
    )
    if isinstance(rle, list):
        rle = rle[0]
    out_counts = rle["counts"]
    if isinstance(out_counts, (bytes, bytearray)):
        out_counts = out_counts.decode("latin-1")
    return {"size": list(rle["size"]), "counts": out_counts}


def rle_area(rle: dict) -> int:
    """Compute mask area directly from a COCO RLE without decoding it."""
    from pycocotools import mask as _mask

    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    return int(_mask.area({"size": rle["size"], "counts": counts}))


def rle_bbox(rle: dict) -> list[float]:
    """Compute ``[x, y, w, h]`` bbox from a COCO RLE without decoding it."""
    from pycocotools import mask as _mask

    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    box = _mask.toBbox({"size": rle["size"], "counts": counts})
    return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]


def rle_decode(rle: dict) -> np.ndarray:
    """COCO RLE (compressed str counts or uncompressed int list) -> bool (H, W)."""
    from pycocotools import mask as _mask

    rle = dict(rle)  # shallow copy, 不修改调用方
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("latin-1")
    return _mask.decode(rle).astype(bool)


# ---------------------------------------------------------------------------
# labelme interop（可编辑工作格式的读写；当前 run 直接产 COCO，不再经过它）
# ---------------------------------------------------------------------------
def detection_to_shapes(det: Detection, mask_to: str = "polygon") -> list[dict]:
    """One Detection -> list of labelme shape dicts.

    - polygon (default): simplified contours — compact and X-AnyLabeling
      editable, but edges are ~95% IoU vs the raw mask
    - rle: pixel-exact mask stored as shape_type "mask" with COCO uncompressed
      RLE; not X-AnyLabeling-editable
    """
    shapes: list[dict] = []
    if det.mask is not None and mask_to == "polygon":
        for poly in mask_to_polygons(det.mask):
            shapes.append(
                {
                    "label": det.label,
                    "points": [[float(x), float(y)] for x, y in poly],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "score": float(det.score),
                    "extra": dict(det.extra),
                }
            )
    elif det.mask is not None and mask_to == "rle":
        shapes.append(
            {
                "label": det.label,
                "points": [],
                "group_id": None,
                "shape_type": "mask",
                "rle": rle_encode(det.mask),
                "flags": {},
                "score": float(det.score),
                "extra": dict(det.extra),
            }
        )
    if not shapes:  # box-only (no mask or conversion unusable)
        x1, y1, x2, y2 = [float(v) for v in det.box]
        shapes.append(
            {
                "label": det.label,
                "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
                "score": float(det.score),
                "extra": dict(det.extra),
            }
        )
    return shapes


def build_labelme(
    image_filename: str,
    image_size: tuple[int, int],
    shapes: list[dict],
    image_path: str | None = None,
) -> dict:
    w, h = image_size
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path or image_filename,
        "imageData": None,
        "imageHeight": int(h),
        "imageWidth": int(w),
    }


def save_labelme(data: dict, path: str | Path) -> None:
    with atomic_write(path, prefix=".labelme_", suffix=".json") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_labelme(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Ultralytics 训练布局导出（从 detect 的 COCO store 派生）
# ---------------------------------------------------------------------------
def _segmentation_polygons(ann: dict, w: float, h: float) -> list[np.ndarray]:
    """Return COCO polygon/mask segmentation as a list of (N,2) pixel arrays."""
    seg = ann.get("segmentation")
    polys: list[np.ndarray] = []
    if isinstance(seg, dict):
        try:
            mask = rle_decode(seg)
            polys = mask_to_ultralytics_polygons(mask)
        except Exception:  # noqa: BLE001 - malformed RLE -> fall back to bbox
            polys = []
    elif isinstance(seg, list) and seg:
        for poly in seg:
            try:
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            except (TypeError, ValueError):
                continue
            if len(pts) >= 3 and np.isfinite(pts).all():
                polys.append(pts)
    return polys


def _labelme_shapes(anns: list[dict], cats: dict) -> list[dict]:
    shapes: list[dict] = []
    for ann in anns:
        label = cats.get(ann.get("category_id"), "?")
        score = float(ann.get("score", 1.0))
        seg = ann.get("segmentation")
        polys: list[np.ndarray] = []
        if isinstance(seg, dict):
            try:
                polys = [p.astype(np.float64) for p in mask_to_polygons(rle_decode(seg))]
            except Exception:  # noqa: BLE001
                polys = []
        elif isinstance(seg, list) and seg:
            for poly in seg:
                try:
                    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                except (TypeError, ValueError):
                    continue
                if len(pts) >= 3 and np.isfinite(pts).all():
                    polys.append(pts)
        if polys:
            for poly in polys:
                shapes.append({
                    "label": label,
                    "points": [[float(x), float(y)] for x, y in poly],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "score": score,
                })
        else:
            x, y, bw, bh = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
            shapes.append({
                "label": label,
                "points": [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
                "score": score,
            })
    return shapes


def _map_bounded(fn, items, workers: int):
    """Yield ``fn(item)`` in order with at most ~2*workers tasks in flight."""
    workers = max(1, int(workers))
    if workers <= 1:
        for item in items:
            yield fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending: deque = deque()
        for item in items:
            pending.append(ex.submit(fn, item))
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _write_labelme_image(
    im: dict, anns: list[dict], cats: dict,
    out_dir: Path, image_dir: Path,
) -> int | None:
    name = im.get("file_name")
    if not name:
        return None
    h, w = int(im.get("height", 0)), int(im.get("width", 0))
    src = resolve_image_path(image_dir, name)
    if src is None:
        return None
    shapes = _labelme_shapes(anns, cats)
    stem = output_stem(src, image_dir)
    data = build_labelme(
        name, (w, h), shapes,
        image_path=str(src) if src.exists() else name,
    )
    save_labelme(data, out_dir / f"{stem}.json")
    return len(shapes)


def _check_coco_stem_collisions(images: list, image_dir: Path, action: str) -> None:
    """Fail before writing derived per-image files if stems would collide."""
    paths = []
    for im in images:
        if not isinstance(im, dict):
            continue
        src = resolve_image_path(image_dir, im.get("file_name", ""))
        if src is not None:
            paths.append(src)
    raise_on_output_collisions(paths, image_dir, action=action)


def _export_labelme_full(
    coco_json: str | Path, out_dir: Path, image_dir: Path, workers: int = 1
) -> dict:
    coco = coco_load(coco_json)
    _check_coco_stem_collisions(
        coco.get("images", []), image_dir, "exporting labelme"
    )
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns_by_img: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    n_images = 0
    n_shapes = 0

    def job(item):
        im, anns = item
        return _write_labelme_image(im, anns, cats, out_dir, image_dir)

    items = (
        (im, anns_by_img.get(im["id"], []))
        for im in coco.get("images", [])
    )
    for n in _map_bounded(job, items, workers):
        if n is None:
            continue
        n_images += 1
        n_shapes += n
    return {"images": n_images, "shapes": n_shapes}


def export_labelme(
    coco_json: str | Path, out_dir: str | Path, image_dir: str | Path,
    *, workers: int = 1,
) -> dict:
    """Export a labelme-compatible JSON per image (X-AnyLabeling interop).

    Masks/polygons become labelme ``polygon`` shapes with ``score`` attached;
    annotations without usable segmentation fall back to rectangle shapes.
    Output files live in ``out_dir/<flattened_stem>.json``. Streams a
    header-first COCO file image-group by image-group; falls back to full load
    for files with another layout. ``workers > 1`` writes images concurrently.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = Path(image_dir)
    header = coco_header_streamable(coco_json)
    if header is None:
        return _export_labelme_full(
            coco_json, out_dir, image_dir, workers=workers
        )
    categories, images = header
    _check_coco_stem_collisions(images, image_dir, "exporting labelme")
    cats = {c["id"]: c["name"] for c in categories if isinstance(c, dict)}
    images_by_id = {
        im.get("id"): im for im in images if isinstance(im, dict)
    }
    n_images = 0
    n_shapes = 0

    def jobs():
        done: set = set()
        for iid, anns in iter_coco_annotation_groups(coco_json):
            done.add(iid)
            im = images_by_id.get(iid)
            if im is not None:
                yield im, anns
        for im in images:
            if isinstance(im, dict) and im.get("id") not in done:
                yield im, []

    def job(item):
        im, anns = item
        return _write_labelme_image(im, anns, cats, out_dir, image_dir)

    try:
        for n in _map_bounded(job, jobs(), workers):
            if n is None:
                continue
            n_images += 1
            n_shapes += n
        return {"images": n_images, "shapes": n_shapes}
    except ValueError:
        return _export_labelme_full(
            coco_json, out_dir, image_dir, workers=workers
        )


def _simplify_polygon(poly: np.ndarray, ratio: float) -> np.ndarray:
    """Douglas-Peucker simplify an (N,2) polygon; ratio is fraction of perimeter."""
    if ratio <= 0 or len(poly) < 4:
        return poly
    contour = poly.reshape(-1, 1, 2).astype(np.float32)
    eps = float(ratio) * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps, True)
    if len(approx) < 3:
        return poly
    return approx.reshape(-1, 2).astype(np.float64)


def _reset_ultralytics_dirs(out_dir: Path) -> None:
    for stale in ("images", "labels"):
        target = out_dir / stale
        if target.exists():
            shutil.rmtree(target)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def _write_ultralytics_meta(out_dir: Path, cats: dict) -> dict:
    ordered_ids = sorted(cats)
    names = [cats[cid] for cid in ordered_ids]
    (out_dir / "data.yaml").write_text(
        f"path: .\ntrain: images/train\nval: images/val\n"
        f"nc: {len(names)}\nnames: {names!r}\n",
        encoding="utf-8",
    )
    return {cid: i for i, cid in enumerate(ordered_ids)}  # 0-based


def _ultralytics_lines(
    im: dict, anns: list[dict], yolo_id: dict,
    segmentation: bool, simplify: float,
) -> list[str]:
    w, h = float(im.get("width", 0)), float(im.get("height", 0))
    lines: list[str] = []
    for ann in anns:
        cid = ann.get("category_id")
        if cid not in yolo_id:  # stale annotation from an older ontology
            continue
        if w <= 0 or h <= 0:
            continue
        cls = yolo_id[cid]
        x, y, bw, bh = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        if segmentation:
            polys = _segmentation_polygons(ann, w, h)
            if not polys and bw > 0 and bh > 0:
                polys = [np.array(
                    [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                    dtype=np.float64,
                )]
            for poly in polys:
                poly = _simplify_polygon(poly, simplify)
                xs = np.clip(poly[:, 0] / w, 0.0, 1.0)
                ys = np.clip(poly[:, 1] / h, 0.0, 1.0)
                coords = " ".join(
                    f"{float(v):.6f}" for pair in zip(xs, ys) for v in pair
                )
                lines.append(f"{cls} {coords}")
            continue
        if bw <= 0 or bh <= 0:
            continue
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        lines.append(
            f"{cls} "
            f"{cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"
        )
    return lines


def _write_ultralytics_image(
    im: dict, anns: list[dict], src_img: Path, bucket: str,
    out_dir: Path, image_dir: Path, yolo_id: dict,
    segmentation: bool, simplify: float, copy_fallback: bool,
) -> None:
    lines = _ultralytics_lines(im, anns, yolo_id, segmentation, simplify)
    # flattened relative stem keeps nested datasets from colliding
    stem = output_stem(src_img, image_dir)
    dst_label = out_dir / "labels" / bucket / f"{stem}.txt"
    dst_label.write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    dst_img = out_dir / "images" / bucket / f"{stem}{src_img.suffix}"
    if dst_img.exists():
        dst_img.unlink()  # allow re-export over a previous run
    try:
        os.link(src_img, dst_img)  # same volume: zero-copy
    except OSError:  # cross-volume or locked -> copy
        if not copy_fallback:
            raise
        shutil.copy2(src_img, dst_img)


class _SplitAssigner:
    """Deterministic class-aware train/val split assignment.

    Ensures each class appearing in the dataset is represented in train and
    (when split < 1 and there are enough images) val before falling back to a
    global quota, while keeping the result independent of worker count.
    """

    def __init__(self, split: float, seed: int):
        self.split = max(0.0, min(1.0, float(split)))
        self.rng = random.Random(seed)
        self.total = 0
        self.train_total = 0
        self.train_counts: dict = {}
        self.val_counts: dict = {}

    def assign(self, anns: list[dict]) -> str:
        self.total += 1
        if self.split >= 1.0:
            bucket = "train"
        elif self.split <= 0.0:
            bucket = "val"
        else:
            classes = {
                a.get("category_id") for a in anns
                if isinstance(a, dict) and a.get("category_id") is not None
            }
            if not classes:
                bucket = "train" if self.rng.random() < self.split else "val"
            else:
                missing_train = any(
                    self.train_counts.get(c, 0) == 0 for c in classes
                )
                missing_val = any(
                    self.val_counts.get(c, 0) == 0 for c in classes
                )
                if missing_train:
                    bucket = "train"
                elif missing_val:
                    bucket = "val"
                else:
                    bucket = (
                        "train"
                        if self.train_total < self.split * self.total
                        else "val"
                    )
        if bucket == "train":
            self.train_total += 1
            for a in anns:
                if isinstance(a, dict) and a.get("category_id") is not None:
                    c = a.get("category_id")
                    self.train_counts[c] = self.train_counts.get(c, 0) + 1
        else:
            for a in anns:
                if isinstance(a, dict) and a.get("category_id") is not None:
                    c = a.get("category_id")
                    self.val_counts[c] = self.val_counts.get(c, 0) + 1
        return bucket


def _export_ultralytics_full(
    coco_json: str | Path, out_dir: Path, image_dir: Path,
    split: float, seed: int, copy_fallback: bool,
    segmentation: bool, simplify: float, workers: int = 1,
) -> dict:
    coco = coco_load(coco_json)
    _check_coco_stem_collisions(
        coco.get("images", []), image_dir, "exporting ultralytics"
    )
    _reset_ultralytics_dirs(out_dir)
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    yolo_id = _write_ultralytics_meta(out_dir, cats)
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    assigner = _SplitAssigner(split, seed)
    stats = {"train": 0, "val": 0}
    jobs_list = []
    for im in coco.get("images", []):
        src_img = resolve_image_path(image_dir, im.get("file_name", ""))
        if src_img is None or not src_img.exists():
            continue  # never emit label sidecars for missing source images
        anns = anns_by_image.get(im["id"], [])
        bucket = assigner.assign(anns)
        jobs_list.append((im, anns, src_img, bucket))

    def job(item):
        im, anns, src_img, bucket = item
        _write_ultralytics_image(
            im, anns, src_img, bucket,
            out_dir, image_dir, yolo_id, segmentation, simplify, copy_fallback,
        )
        return bucket

    for bucket in _map_bounded(job, jobs_list, workers):
        stats[bucket] += 1
    return stats


def export_ultralytics(
    coco_json: str | Path,
    out_dir: str | Path,
    image_dir: str | Path,
    split: float = 0.8,
    seed: int = 0,
    copy_fallback: bool = True,
    segmentation: bool = False,
    simplify: float = 0.0,
    *,
    workers: int = 1,
) -> dict:
    """Write a ready-to-train ultralytics dataset layout from the detect
    COCO store::

        out_dir/
          data.yaml
          images/{train,val}/...   (hard links; falls back to copies)
          labels/{train,val}/...   (YOLO txt)

    With ``segmentation=False`` labels are detection boxes
    (``class cx cy w h``); with ``segmentation=True`` labels are YOLO-seg
    polygons (``class x1 y1 x2 y2 ...``, normalized; RLE masks and polygon
    segmentations are both supported, falling back to the bbox rectangle when
    a usable mask is absent). ``simplify`` optionally applies Douglas-Peucker
    simplification (fraction of perimeter) to polygons.

    Train/val assignment is a seeded random split over images. Streams
    header-first COCO files without materializing all annotations; falls back
    to full load for other layouts. Returns {"train": n, "val": n}.
    """
    out_dir = Path(out_dir)
    image_dir = Path(image_dir)
    header = coco_header_streamable(coco_json)
    if header is None:
        return _export_ultralytics_full(
            coco_json, out_dir, image_dir, split, seed,
            copy_fallback, segmentation, simplify, workers=workers,
        )
    categories, images = header
    _check_coco_stem_collisions(images, image_dir, "exporting ultralytics")
    _reset_ultralytics_dirs(out_dir)
    cats = {c["id"]: c["name"] for c in categories if isinstance(c, dict)}
    yolo_id = _write_ultralytics_meta(out_dir, cats)
    assigner = _SplitAssigner(split, seed)
    plan: dict = {}
    plan_order: list[tuple[dict, Path]] = []
    for im in images:
        if not isinstance(im, dict):
            continue
        src_img = resolve_image_path(image_dir, im.get("file_name", ""))
        if src_img is None or not src_img.exists():
            continue
        plan[im.get("id")] = (im, src_img)
        plan_order.append((im, src_img))
    stats = {"train": 0, "val": 0}

    def jobs():
        done: set = set()
        for iid, anns in iter_coco_annotation_groups(coco_json):
            done.add(iid)
            item = plan.get(iid)
            if item is None:
                continue
            im, src_img = item
            bucket = assigner.assign(anns)
            yield im, anns, src_img, bucket
        for im, src_img in plan_order:
            if im.get("id") in done:
                continue
            bucket = assigner.assign([])
            yield im, [], src_img, bucket

    def job(item):
        im, anns, src_img, bucket = item
        _write_ultralytics_image(
            im, anns, src_img, bucket, out_dir, image_dir,
            yolo_id, segmentation, simplify, copy_fallback,
        )
        return bucket

    try:
        for bucket in _map_bounded(job, jobs(), workers):
            stats[bucket] += 1
        return stats
    except ValueError:
        return _export_ultralytics_full(
            coco_json, out_dir, image_dir, split, seed,
            copy_fallback, segmentation, simplify, workers=workers,
        )

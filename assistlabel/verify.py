"""Output integrity verification: manifest claims vs files actually on disk.

A crash / power cut can leave a task marked done while its output PNG or JSON
is torn. ``verify_outputs`` re-reads every artifact a "done" record claims;
``repair`` clears the broken manifest entries so the next ``run --resume``
reprocesses exactly those images.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .core.config import RunConfig
from .core.pipeline import STATUS_DONE, Manifest
from .io.annotations import fragment_store_iter, fragment_store_path, iter_coco
from .io.dataset import (
    file_hash, image_dimensions, out_paths, relative_image_name,
)
from .core.store import open_read_store
from .io.depth_io import imread_unchanged


@dataclass
class Issue:
    image: str
    task: str
    kind: str  # missing | corrupt | empty | mismatch | stale | suspicious | invalid
    detail: str


def _manifest(cfg: RunConfig) -> Manifest:
    return Manifest(out_paths(cfg.dataset.out_dir, "x")["manifest"])


def verify_outputs(
    cfg: RunConfig, deep: bool = False, workers: int = 1, quick: bool = False
) -> list[Issue]:
    store = None
    if getattr(cfg, "storage", "sqlite") == "sqlite":
        store = open_read_store(cfg.dataset.out_dir)
    if store is not None:
        try:
            return _verify_outputs_store(
                cfg, store, deep=deep, workers=workers, quick=quick
            )
        finally:
            store.release()
    manifest = _manifest(cfg)
    issues: list[Issue] = []
    detect_done: list[tuple[str, dict]] = []
    depth_done: list[tuple[str, dict]] = []
    for key, rec in manifest.records.items():
        tasks = rec.get("tasks", {})
        if tasks.get("depth", {}).get("status") == STATUS_DONE:
            depth_done.append((key, rec))
        if tasks.get("detect", {}).get("status") == STATUS_DONE:
            detect_done.append((key, rec))
    workers = max(1, int(workers))
    if depth_done:
        if workers > 1 and len(depth_done) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for res in pool.map(lambda item: _verify_depth(cfg, *item), depth_done):
                    issues.extend(res)
        else:
            for key, rec in depth_done:
                issues.extend(_verify_depth(cfg, key, rec))
    if detect_done:
        issues.extend(_verify_detect_all(
            cfg, detect_done, workers=workers,
            validate_annotations=not quick,
        ))
        if deep:
            issues.extend(_verify_journal(cfg, detect_done, workers=workers))
    return issues


def _verify_outputs_store(
    cfg: RunConfig, store, *, deep: bool = False, workers: int = 1,
    quick: bool = False,
) -> list[Issue]:
    issues: list[Issue] = []
    detect_done: list[tuple[str, dict]] = []
    depth_done: list[tuple[str, dict]] = []
    for rec in store.records.values():
        tasks = rec.get("tasks", {})
        if tasks.get("depth", {}).get("status") == STATUS_DONE:
            depth_done.append((rec["image"], rec))
        if tasks.get("detect", {}).get("status") == STATUS_DONE:
            detect_done.append((rec["image"], rec))
    workers = max(1, int(workers))
    if depth_done:
        if workers > 1 and len(depth_done) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for res in pool.map(lambda item: _verify_depth(cfg, *item), depth_done):
                    issues.extend(res)
        else:
            for key, rec in depth_done:
                issues.extend(_verify_depth(cfg, key, rec))
    if detect_done:
        issues.extend(_verify_detect_store(
            cfg, store, detect_done, workers=workers,
            validate_annotations=not quick, deep=deep,
        ))
    return issues


def _verify_detect_store(
    cfg: RunConfig, store, records: list[tuple[str, dict]],
    *, workers: int = 1, validate_annotations: bool = True,
    deep: bool = False,
) -> list[Issue]:
    issues: list[Issue] = []
    builtin_cats = list(cfg.detect.classes)
    stored_cats = store.get_categories()
    if builtin_cats:
        category_ids = set(range(1, len(builtin_cats) + 1))
    else:
        category_ids = {
            c.get("id") for c in stored_cats if isinstance(c, dict)
        }
    expected: dict[str, tuple[str, dict, object, object]] = {}
    for key, rec in records:
        entry = rec.get("tasks", {}).get("detect", {})
        rel = relative_image_name(key, cfg.dataset.image_dir)
        expected[rel] = (
            key, entry, entry.get("n_objects"), entry.get("source_image_hash")
        )
    seen: set[str] = set()
    hash_tasks: list[tuple[str, str]] = []
    dims_tasks: list[tuple[str, Path, int, int]] = []

    # Single streaming pass over SQLite fragments instead of one point query
    # per image: avoids N queries/repeated index lookups on large datasets.
    for rel, frag in store.iter_annotations():
        info = expected.get(rel)
        if info is None:
            continue
        seen.add(rel)
        key, entry, expected_n, stored_hash = info
        if not isinstance(frag, dict):
            issues.append(Issue(
                key, "detect", "corrupt",
                f"annotation fragment {rel} is not an object",
            ))
            continue
        anns = frag.get("annotations")
        if not isinstance(anns, list):
            issues.append(Issue(
                key, "detect", "invalid", "fragment annotations is not a list"
            ))
            anns = []
        if isinstance(expected_n, int) and len(anns) != expected_n:
            issues.append(Issue(
                key, "detect", "mismatch",
                f"manifest n_objects={expected_n} but store fragment has {len(anns)}",
            ))
        image = frag.get("image") if isinstance(frag.get("image"), dict) else {}
        if validate_annotations:
            dims = (
                int(image.get("width", 0) or 0),
                int(image.get("height", 0) or 0),
            )
            invalid: list[str] = []
            for ann in anns:
                if not isinstance(ann, dict):
                    invalid.append("annotation entry is not an object")
                    continue
                for problem in _annotation_problems(ann, category_ids, dims):
                    if len(invalid) < 4:
                        invalid.append(problem)
            if invalid:
                extra = len(invalid) - 3
                detail = "; ".join(invalid[:3])
                if extra > 0:
                    detail += f"; ... (+{extra} more)"
                issues.append(Issue(key, "detect", "invalid", detail))
        if deep:
            for field in ("ontology_hash", "ontology_order_hash"):
                h_entry = entry.get(field)
                h_frag = frag.get(field)
                if h_entry and h_frag and h_entry != h_frag:
                    issues.append(Issue(
                        key, "detect", "mismatch",
                        f"task {field} differs from annotation fragment",
                    ))
        source = Path(key)
        if stored_hash and source.exists():
            hash_tasks.append((key, str(stored_hash)))
        if deep:
            w = int(image.get("width", 0) or 0)
            h = int(image.get("height", 0) or 0)
            if w > 0 and h > 0 and source.exists():
                dims_tasks.append((key, source, w, h))

    for rel, (key, _entry, _expected_n, _stored_hash) in expected.items():
        if rel not in seen:
            issues.append(Issue(
                key, "detect", "missing",
                f"annotation fragment {rel} not found in state store",
            ))

    stale_by_key: dict[str, Issue] = {}

    def _check_stale(task: tuple[str, str]) -> None:
        key, stored_hash = task
        try:
            changed = file_hash(key) != stored_hash
        except OSError:
            changed = False
        if changed:
            stale_by_key[key] = Issue(
                key, "detect", "stale", "source image changed since labeling",
            )

    if hash_tasks:
        if workers > 1 and len(hash_tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_check_stale, hash_tasks))
        else:
            for task in hash_tasks:
                _check_stale(task)

    dims_by_key: dict[str, Issue] = {}

    def _check_dims(task) -> None:
        key, source, w, h = task
        dims = image_dimensions(source)
        if dims is None:
            return
        sw, sh = dims
        if (sw, sh) != (w, h):
            dims_by_key[key] = Issue(
                key, "detect", "mismatch",
                f"annotation image size {w}x{h} differs from source {sw}x{sh}",
            )

    if dims_tasks:
        if workers > 1 and len(dims_tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_check_dims, dims_tasks))
        else:
            for task in dims_tasks:
                _check_dims(task)

    if stale_by_key:
        issues.extend(stale_by_key.values())
    if dims_by_key:
        issues.extend(dims_by_key.values())

    if deep:
        try:
            problems = store.integrity_check(quick=True)
        except Exception as exc:  # noqa: BLE001
            problems = [str(exc)]
        if problems:
            issues.append(Issue(
                records[0][0], "detect", "corrupt",
                "SQLite integrity check failed: " + "; ".join(problems[:3]),
            ))
    return issues


_SIG_MASK = (1 << 128) - 1


def _annotation_signature(ann: dict) -> tuple[int, int]:
    """Order-insensitive per-annotation digest (ignores COCO id/image_id).

    pickle protocol 5 is ~8x faster than canonical JSON for polygon-heavy
    annotations (deep verify profile); top-level and nested dict keys are
    sorted first so field ordering differences do not affect the digest.
    """
    if not isinstance(ann, dict):
        return 0, 0
    norm = {}
    for key in sorted(ann):
        if key in ("id", "image_id"):
            continue
        value = ann[key]
        if isinstance(value, dict):
            value = {k: value[k] for k in sorted(value)}
        norm[key] = value
    raw = pickle.dumps(norm, protocol=5)
    digest = int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")
    return 1, digest


def _collect_coco_deep(coco_path: Path):
    """Read per-image annotation count/signature + image sizes from COCO."""
    images_by_id: dict = {}
    counts: Counter = Counter()
    sigs: dict = {}
    try:
        for event, key, value in iter_coco(coco_path):
            if key == "images" and event == "item" and isinstance(value, dict):
                iid = value.get("id")
                if iid is not None:
                    images_by_id[iid] = value
            elif key == "annotations" and event == "item":
                if not isinstance(value, dict):
                    continue
                iid = value.get("image_id")
                counts[iid] += 1
                one, digest = _annotation_signature(value)
                if one:
                    prev = sigs.get(iid, 0)
                    sigs[iid] = (prev + digest) & _SIG_MASK
    except (ValueError, OSError):
        return None
    by_rel = {}
    for iid, image in images_by_id.items():
        rel = image.get("file_name")
        if isinstance(rel, str):
            by_rel[rel] = (counts.get(iid, 0), sigs.get(iid, 0), image)
    return by_rel


def _verify_journal(
    cfg: RunConfig, records: list[tuple[str, dict]], workers: int = 1
) -> list[Issue]:
    """Deep cross-check journal fragments, COCO annotations and source sizes.

    Streams both the append-only journal and COCO file so memory stays flat
    even when annotations.jsonl is hundreds of MB. The journal fragment's
    annotation count, multiset signature and image dimensions must agree with
    the generated COCO entry; COCO image width/height must agree with the
    actual source image header.
    """
    out_dir = Path(cfg.dataset.out_dir)
    journal = fragment_store_path(out_dir / "annotations.json")
    if not journal.exists():
        return [Issue(
            records[0][0], "detect", "journal",
            f"{journal.name} not found (cannot verify fragments)",
        )]
    expected: dict[str, tuple[str, object]] = {}
    for key, rec in records:
        rel = relative_image_name(key, cfg.dataset.image_dir)
        expected[rel] = (
            key, rec.get("tasks", {}).get("detect", {}).get("n_objects"),
        )
    coco_path = out_dir / "annotations.json"
    coco = _collect_coco_deep(coco_path) if coco_path.exists() else None
    last_state: dict[str, tuple[int, int, int, int]] = {}
    for frag in fragment_store_iter(journal):
        if not isinstance(frag, dict):
            continue
        image = frag.get("image") or {}
        name = image.get("file_name")
        if name not in expected:
            continue
        anns = frag.get("annotations", [])
        count = 0
        sig = 0
        if isinstance(anns, list):
            for ann in anns:
                one, digest = _annotation_signature(ann)
                if one:
                    count += 1
                    sig = (sig + digest) & _SIG_MASK
        try:
            fw = int(image.get("width", 0) or 0)
            fh = int(image.get("height", 0) or 0)
        except (TypeError, ValueError):
            fw = fh = 0
        last_state[name] = (count, sig, fw, fh)

    issues: list[Issue] = []
    dims_tasks: list[tuple[str, Path, int, int]] = []
    for rel, (key, exp) in expected.items():
        state = last_state.get(rel)
        if state is None:
            issues.append(Issue(
                key, "detect", "journal", f"journal missing fragment for {rel}",
            ))
            continue
        jcount, jsig, jw, jh = state
        if isinstance(exp, int) and jcount != exp:
            issues.append(Issue(
                key, "detect", "journal",
                f"journal has {jcount} annotations, manifest expects {exp}",
            ))
        if coco is None:
            continue
        entry = coco.get(rel)
        if entry is None:
            continue
        ccount, csig, image = entry
        if ccount != jcount:
            issues.append(Issue(
                key, "detect", "journal",
                f"journal has {jcount} annotations, COCO has {ccount}",
            ))
        elif csig != jsig:
            issues.append(Issue(
                key, "detect", "journal",
                f"journal annotations differ from COCO for {rel}",
            ))
        try:
            cw = int(image.get("width", 0) or 0)
            ch = int(image.get("height", 0) or 0)
        except (TypeError, ValueError):
            cw = ch = 0
        if jw > 0 and jh > 0 and cw > 0 and ch > 0 and (jw, jh) != (cw, ch):
            issues.append(Issue(
                key, "detect", "journal",
                f"journal image size {jw}x{jh} differs from COCO {cw}x{ch}",
            ))
        if cw > 0 and ch > 0:
            source = Path(key)
            if source.exists():
                dims_tasks.append((key, source, cw, ch))

    if dims_tasks:
        def _check_dims(task: tuple[str, Path, int, int]) -> Issue | None:
            key, source, cw, ch = task
            dims = image_dimensions(source)
            if dims is None:
                return None
            sw, sh = dims
            if (sw, sh) != (cw, ch):
                return Issue(
                    key, "detect", "mismatch",
                    f"COCO image size {cw}x{ch} differs from source {sw}x{sh}",
                )
            return None

        if workers > 1 and len(dims_tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for issue in pool.map(_check_dims, dims_tasks):
                    if issue is not None:
                        issues.append(issue)
        else:
            for task in dims_tasks:
                issue = _check_dims(task)
                if issue is not None:
                    issues.append(issue)
    return issues


def _verify_depth(cfg: RunConfig, key: str, rec: dict) -> list[Issue]:
    issues: list[Issue] = []
    paths = out_paths(cfg.dataset.out_dir, key, cfg.dataset.image_dir)
    png = paths["depth_png"]
    if not png.exists():
        return [Issue(key, "depth", "missing", f"{png.name} not found")]
    raw = imread_unchanged(png)
    if raw is None:
        issues.append(Issue(key, "depth", "corrupt", f"{png.name} is not readable"))
    elif raw.dtype != np.uint16:
        issues.append(Issue(key, "depth", "corrupt", f"expected uint16, got {raw.dtype}"))
    else:
        if not (raw > 0).any():
            issues.append(Issue(key, "depth", "empty", "all pixels invalid (0)"))
        else:
            invalid_ratio = 1.0 - float(np.count_nonzero(raw)) / float(max(raw.size, 1))
            if invalid_ratio > 0.95:
                issues.append(Issue(
                    key, "depth", "suspicious",
                    f"{invalid_ratio:.0%} pixels invalid (>95% sentinel threshold)",
                ))
        depth_entry = rec.get("tasks", {}).get("depth", {})
        stored_h = depth_entry.get("depth_height")
        stored_w = depth_entry.get("depth_width")
        if isinstance(stored_h, int) and isinstance(stored_w, int):
            h, w = raw.shape[:2]
            if (w, h) != (stored_w, stored_h):
                issues.append(Issue(
                    key, "depth", "mismatch",
                    f"depth PNG is {w}x{h}, expected {stored_w}x{stored_h}",
                ))
    # P2-3: source image content changed after labeling -> annotations stale
    stored_hash = rec.get("tasks", {}).get("depth", {}).get("source_image_hash")
    source = Path(key)
    if stored_hash and source.exists() and file_hash(source) != stored_hash:
        issues.append(Issue(key, "depth", "stale", "source image changed since labeling"))
    return issues



def _annotation_problems(
    ann: dict, category_ids: set, dims: tuple[int, int] | None
) -> list[str]:
    """Lightweight structural/geometry validation for one COCO annotation."""
    problems: list[str] = []
    if category_ids:
        cid = ann.get("category_id")
        if cid not in category_ids:
            problems.append(f"category_id {cid!r} not in categories")
    bbox = ann.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        problems.append("bbox must be a 4-element list")
    else:
        try:
            x, y, bw, bh = (float(v) for v in bbox)
            vals = np.asarray([x, y, bw, bh], dtype=np.float64)
            if not np.isfinite(vals).all():
                problems.append("bbox contains non-finite values")
            elif bw <= 0 or bh <= 0:
                problems.append(f"bbox has non-positive size ({bw:g}x{bh:g})")
            else:
                if x < -0.5 or y < -0.5:
                    problems.append("bbox starts outside image")
                if dims is not None and dims[0] > 0 and dims[1] > 0:
                    w, h = dims
                    if x + bw > w + 1.0 or y + bh > h + 1.0:
                        problems.append("bbox extends outside image")
        except (TypeError, ValueError):
            problems.append("bbox is not numeric")
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        size = seg.get("size")
        counts = seg.get("counts")
        if not (
            isinstance(size, list) and len(size) == 2
            and isinstance(counts, (str, list))
        ):
            problems.append("invalid RLE segmentation")
        else:
            try:
                rle_h, rle_w = (int(size[0]), int(size[1]))
            except (TypeError, ValueError):
                rle_h = rle_w = -1
            if rle_h <= 0 or rle_w <= 0:
                problems.append("invalid RLE size")
            elif dims is not None and dims[0] > 0 and dims[1] > 0:
                w, h = dims
                if (rle_h, rle_w) != (h, w):
                    problems.append(
                        f"RLE size {rle_w}x{rle_h} does not match image {w}x{h}"
                    )
            if isinstance(counts, list) and any(
                not isinstance(v, (int, np.integer)) or v < 0 for v in counts
            ):
                problems.append("RLE counts contain invalid values")
    elif isinstance(seg, list):
        if seg:
            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2:
                    problems.append("invalid polygon segmentation")
                    break
                try:
                    vals = np.asarray(poly, dtype=np.float64)
                except (TypeError, ValueError):
                    problems.append("polygon coordinates are not numeric")
                    break
                if not np.isfinite(vals).all():
                    problems.append("polygon contains non-finite coordinates")
                    break
        # empty list is tolerated for legacy/box-only entries
    else:
        problems.append("missing segmentation")
    score = ann.get("score")
    if score is not None:
        try:
            if not np.isfinite(float(score)):
                problems.append("score is not finite")
        except (TypeError, ValueError):
            problems.append("score is not numeric")
    area = ann.get("area")
    if area is not None:
        try:
            if float(area) < 0:
                problems.append("negative area")
        except (TypeError, ValueError):
            problems.append("area is not numeric")
    return problems


def _verify_detect_all(
    cfg: RunConfig, records: list[tuple[str, dict]], workers: int = 1,
    validate_annotations: bool = True,
) -> list[Issue]:
    """Validate every done detect record against one in-memory COCO load.

    Loading annotations.json once (instead of once per image) keeps verify
    O(N) on large datasets; each record is also checked for presence,
    annotation count, and lightweight annotation structure/geometry
    (category id, bbox bounds, segmentation shape, score/area types).
    Source-image hashes are re-read in parallel when ``workers > 1``.
    """
    out_dir = Path(cfg.dataset.out_dir)
    cj = out_dir / "annotations.json"
    if not cj.exists():
        return [Issue(key, "detect", "missing", f"{cj.name} not found")
                for key, _rec in records]
    images_by_name: dict = {}
    dims_by_id: dict = {}
    category_ids: set = set()
    invalid_by_image: dict = {}
    ann_counts: Counter = Counter()
    annotations_is_list = False
    has_categories = False

    def _note_invalid(iid, msg: str) -> None:
        bucket = invalid_by_image.setdefault(iid, [])
        if len(bucket) < 4:
            bucket.append(msg)

    try:
        for event, section, value in iter_coco(cj):
            if section == "categories":
                if event == "item" and isinstance(value, dict):
                    has_categories = True
                    cid = value.get("id")
                    if cid is not None:
                        category_ids.add(cid)
                elif event == "value" and value:
                    has_categories = True
            elif section == "images":
                if event == "item" and isinstance(value, dict):
                    images_by_name[value.get("file_name")] = value
                    iid = value.get("id")
                    try:
                        dims_by_id[iid] = (
                            int(value.get("width", 0)),
                            int(value.get("height", 0)),
                        )
                    except (TypeError, ValueError):
                        dims_by_id[iid] = (0, 0)
            elif section == "annotations":
                if event == "array_start":
                    annotations_is_list = True
                elif event == "item":
                    if not isinstance(value, dict):
                        raise ValueError("COCO annotation entry is not an object")
                    iid = value.get("image_id")
                    ann_counts[iid] += 1
                    if validate_annotations:
                        problems = _annotation_problems(
                            value, category_ids, dims_by_id.get(iid)
                        )
                        for problem in problems:
                            _note_invalid(iid, problem)
                elif event == "value":
                    annotations_is_list = False
    except (ValueError, OSError) as exc:
        return [Issue(key, "detect", "corrupt", f"COCO unreadable: {exc}")
                for key, _rec in records]
    if not annotations_is_list or not has_categories:
        return [Issue(key, "detect", "corrupt", "COCO missing annotations or categories")
                for key, _rec in records]

    prepared = []
    hash_tasks: list[tuple[int, str, str]] = []
    for i, (key, rec) in enumerate(records):
        rel = relative_image_name(key, cfg.dataset.image_dir)
        image = images_by_name.get(rel)
        entry = rec.get("tasks", {}).get("detect", {})
        expected = entry.get("n_objects")
        stored_hash = entry.get("source_image_hash")
        prepared.append((key, rel, image, expected, stored_hash))
        if image is not None and stored_hash:
            source = Path(key)
            if source.exists():
                hash_tasks.append((i, key, stored_hash))

    stale_by_idx: dict[int, Issue] = {}

    def _check_stale(task: tuple[int, str, str]) -> None:
        idx, key, stored_hash = task
        try:
            changed = file_hash(key) != stored_hash
        except OSError:
            changed = False
        if changed:
            stale_by_idx[idx] = Issue(
                key, "detect", "stale", "source image changed since labeling",
            )

    if hash_tasks:
        if workers > 1 and len(hash_tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_check_stale, hash_tasks))
        else:
            for task in hash_tasks:
                _check_stale(task)

    issues: list[Issue] = []
    for i, (key, rel, image, expected, _stored_hash) in enumerate(prepared):
        if image is None:
            issues.append(Issue(
                key, "detect", "missing",
                f"image {rel} not found in {cj.name}",
            ))
            continue
        if isinstance(expected, int):
            actual = ann_counts.get(image.get("id"), 0)
            if actual != expected:
                issues.append(Issue(
                    key, "detect", "mismatch",
                    f"manifest n_objects={expected} but COCO has {actual}",
                ))
        stale_issue = stale_by_idx.get(i)
        if stale_issue is not None:
            issues.append(stale_issue)
        invalid = invalid_by_image.get(image.get("id"))
        if invalid:
            extra = len(invalid) - 3
            detail = "; ".join(invalid[:3])
            if extra > 0:
                detail += f"; ... (+{extra} more)"
            issues.append(Issue(key, "detect", "invalid", detail))
    return issues


def repair(cfg: RunConfig, issues: list[Issue]) -> int:
    """Clear broken task entries; returns how many were reset.

    Cleared tasks are re-executed by the next ``assistlabel run --resume``.
    """
    if not issues:
        return 0
    if getattr(cfg, "storage", "sqlite") == "sqlite":
        store = open_read_store(cfg.dataset.out_dir)
        if store is not None:
            try:
                changed = 0
                for issue in issues:
                    if store.delete_task(issue.image, issue.task):
                        changed += 1
                store.save()
                return changed
            finally:
                store.release()
    manifest = _manifest(cfg)
    changed = 0
    for issue in issues:
        rec = manifest.records.get(issue.image)
        if rec and issue.task in rec.get("tasks", {}):
            del rec["tasks"][issue.task]
            changed += 1
    manifest.save()
    return changed

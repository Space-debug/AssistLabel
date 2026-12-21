"""Output integrity verification: manifest claims vs files actually on disk.

A crash / power cut can leave a task marked done while its output PNG or JSON
is torn. ``verify_outputs`` re-reads every artifact a "done" record claims;
``repair`` clears the broken manifest entries so the next ``run --resume``
reprocesses exactly those images.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .core.config import RunConfig
from .core.pipeline import STATUS_DONE, Manifest
from .io.annotations import fragment_store_iter, fragment_store_path, iter_coco
from .io.dataset import file_hash, out_paths, relative_image_name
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
            issues.extend(_verify_journal(cfg, detect_done))
    return issues


def _verify_journal(cfg: RunConfig, records: list[tuple[str, dict]]) -> list[Issue]:
    """Stream the append-only journal and cross-check done detect records.

    Streaming keeps memory flat even when annotations.jsonl is hundreds of MB.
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
    last_counts: dict[str, int] = {}
    for frag in fragment_store_iter(journal):
        name = (frag.get("image") or {}).get("file_name")
        if name in expected:
            last_counts[name] = len(frag.get("annotations", []))
    issues: list[Issue] = []
    for rel, (key, exp) in expected.items():
        if rel not in last_counts:
            issues.append(Issue(
                key, "detect", "journal", f"journal missing fragment for {rel}",
            ))
            continue
        if isinstance(exp, int) and last_counts[rel] != exp:
            issues.append(Issue(
                key, "detect", "journal",
                f"journal has {last_counts[rel]} annotations, manifest expects {exp}",
            ))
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
    """Clear broken manifest entries; returns how many were reset.

    Cleared tasks are re-executed by the next ``assistlabel run --resume``.
    """
    if not issues:
        return 0
    manifest = _manifest(cfg)
    changed = 0
    for issue in issues:
        rec = manifest.records.get(issue.image)
        if rec and issue.task in rec.get("tasks", {}):
            del rec["tasks"][issue.task]
            changed += 1
    manifest.save()
    return changed

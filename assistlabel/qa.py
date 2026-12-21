"""QA: dataset-level statistics, HTML report, stratified review sampling.

Stats are derived from the native ``detect/annotations.json`` COCO store.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .core.resources import available_cpu_count
from .core.store import open_read_store

from .io.annotations import iter_coco
from .io.dataset import out_paths
from .io.depth_io import imread_unchanged

SCORE_BUCKETS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def _coco_path(out_dir: Path) -> Path:
    return Path(out_dir) / "annotations.json"


def _manifest_errors(out_dir: Path) -> list[str]:
    """Collect failed task records from manifest.jsonl for the QA report.

    Streamed line by line, retaining only images whose latest record has a
    failure (tens/hundreds instead of every manifest record).
    """
    store = open_read_store(out_dir)
    if store is not None:
        store_errors: list[str] = []
        try:
            for rec in store.records.values():
                key = str(rec.get("image", "?"))
                for task, entry in rec.get("tasks", {}).items():
                    if isinstance(entry, dict) and entry.get("status") == "failed":
                        store_errors.append(
                            f"{Path(key).name} [{task}]: {entry.get('error') or 'failed'}"
                        )
                        if len(store_errors) >= 201:
                            break
                if len(store_errors) >= 201:
                    break
        finally:
            store.release()
        if len(store_errors) > 200:
            extra = len(store_errors) - 200
            store_errors = store_errors[:200] + [
                f"... and {extra} more failures (see state.sqlite3)"
            ]
        return store_errors
    manifest_path = out_dir / "manifest.jsonl"
    if not manifest_path.exists():
        return []
    errors: list[str] = []
    latest_failed: dict[str, tuple[object, list[tuple[str, str]]]] = {}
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
                if not (isinstance(rec, dict) and "image" in rec):
                    continue
                key = str(rec["image"])
                failures = []
                for task, entry in rec.get("tasks", {}).items():
                    if isinstance(entry, dict) and entry.get("status") == "failed":
                        failures.append((task, entry.get("error") or "failed"))
                if failures:
                    latest_failed[key] = (rec.get("image"), failures)
                else:
                    latest_failed.pop(key, None)
    except OSError:
        return errors
    for image_raw, failures in latest_failed.values():
        image = Path(str(image_raw if image_raw is not None else "?")).name
        for task, error in failures:
            errors.append(f"{image} [{task}]: {error}")
    if len(errors) > 200:
        extra = len(errors) - 200
        errors = errors[:200] + [f"... and {extra} more failures (see manifest.jsonl)"]
    return errors


def _collect_stats_data(
    out_dir: Path, coco: dict | None = None, *, collect_review: bool = False
) -> tuple[dict, dict, dict[int, float]]:
    """Single-pass stats + optional review-list data collection.

    Returns ``(stats, files_by_id, min_score_by_id)``. ``files``/``min_score``
    stay empty unless ``collect_review`` is set, so plain stats collection
    does not retain per-image review metadata.
    """
    coco_path = _coco_path(out_dir)
    files: dict = {}
    min_score: dict[int, float] = {}
    store = open_read_store(out_dir) if coco is None else None
    if coco is None and store is None and not coco_path.exists():
        return {
            "images": 0, "class_counts": {}, "score_hist": {},
            "objects_per_image": {"mean": 0, "max": 0, "min": 0},
            "depth_valid_ratio_mean": None, "errors": _manifest_errors(out_dir),
        }, files, min_score
    score_hist: Counter = Counter()
    if coco is None and store is not None:
        try:
            cats = {
                c.get("id"): c.get("name")
                for c in store.get_categories() if isinstance(c, dict)
            }
            class_counts = Counter()
            per_image = Counter()
            image_ids: list = []
            for (name, n_ann, min_s, counts_json, hist_json
                 ) in store.iter_annotation_stats():
                iid = len(image_ids) + 1
                image_ids.append(iid)
                if collect_review:
                    files[iid] = name
                per_image[iid] = int(n_ann)
                if counts_json:
                    try:
                        counts_map = json.loads(counts_json)
                    except ValueError:
                        counts_map = {}
                    if isinstance(counts_map, dict):
                        for cid_raw, count in counts_map.items():
                            try:
                                cid = int(cid_raw)
                            except (TypeError, ValueError):
                                cid = cid_raw
                            class_counts[cats.get(cid, str(cid))] += int(count)
                if hist_json:
                    try:
                        hist_map = json.loads(hist_json)
                    except ValueError:
                        hist_map = {}
                    if isinstance(hist_map, dict):
                        for bucket, count in hist_map.items():
                            score_hist[str(bucket)] += int(count)
                if collect_review and int(n_ann) > 0:
                    min_score[iid] = (
                        float(min_s) if min_s is not None else 1.0
                    )
            n_images = len(image_ids)
            counts = [per_image.get(iid, 0) for iid in image_ids]
        finally:
            store.release()
    elif coco is None:
        cats: dict = {}
        class_counts_by_id: Counter = Counter()
        per_image = Counter()
        image_ids: list = []
        for event, section, value in iter_coco(coco_path):
            if event != "item" or not isinstance(value, dict):
                continue
            if section == "categories":
                cats[value.get("id")] = value.get("name")
            elif section == "images":
                iid = value.get("id")
                image_ids.append(iid)
                if collect_review:
                    files[iid] = value.get("file_name")
            elif section == "annotations":
                class_counts_by_id[value.get("category_id")] += 1
                score = float(value.get("score", 1.0))
                _add_score_hist(score_hist, score)
                iid = value.get("image_id")
                per_image[iid] += 1
                if collect_review:
                    min_score[iid] = min(min_score.get(iid, 1.01), score)
        class_counts: Counter = Counter()
        for cid, n in class_counts_by_id.items():
            class_counts[cats.get(cid, "?")] += n
        n_images = len(image_ids)
        counts = [per_image.get(iid, 0) for iid in image_ids]
    else:
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        class_counts = Counter()
        for ann in coco.get("annotations", []):
            class_counts[cats.get(ann.get("category_id"), "?")] += 1
            _add_score_hist(score_hist, float(ann.get("score", 1.0)))
        # include labeled images with zero detections; otherwise the mean is
        # biased upward and missed-detection images are invisible in QA stats
        per_image = Counter(a["image_id"] for a in coco.get("annotations", []))
        image_ids = [im["id"] for im in coco.get("images", [])]
        n_images = len(image_ids)
        counts = [per_image.get(iid, 0) for iid in image_ids]
        if collect_review:
            files = {im["id"]: im["file_name"] for im in coco.get("images", [])}
            for ann in coco.get("annotations", []):
                iid = ann.get("image_id")
                s = float(ann.get("score", 1.0))
                min_score[iid] = min(min_score.get(iid, 1.01), s)

    # depth validity: sampled from the depth PNGs (capped for big sets)
    ratios = _sample_depth_valid_ratios(out_dir, limit=200)

    stats = {
        "images": n_images,
        "class_counts": dict(class_counts.most_common()),
        "score_hist": dict(score_hist),
        "objects_per_image": {
            "mean": round(sum(counts) / len(counts), 2) if counts else 0,
            "max": max(counts) if counts else 0,
            "min": min(counts) if counts else 0,
        },
        "depth_valid_ratio_mean": (
            round(sum(ratios) / len(ratios), 4) if ratios else None
        ),
        "errors": _manifest_errors(out_dir),
    }
    return stats, files, min_score


def collect_stats(out_dir: str | Path, coco: dict | None = None) -> dict:
    stats, _files, _min_score = _collect_stats_data(
        Path(out_dir), coco, collect_review=False
    )
    return stats


def collect_stats_and_review(
    out_dir: str | Path, n: int = 50, seed: int = 0, coco: dict | None = None
) -> tuple[dict, list[str]]:
    """Collect QA stats and the stratified review list in one COCO pass.

    The ``validate`` command used to stream ``annotations.json`` twice (once
    for stats, once for the review list); this halves the parse cost on large
    datasets.
    """
    stats, files, min_score = _collect_stats_data(
        Path(out_dir), coco, collect_review=n > 0
    )
    review = (
        _select_review_list(files, min_score, n=n, seed=seed) if n > 0 else []
    )
    return stats, review


def _add_score_hist(score_hist: Counter, score: float) -> None:
    for i, edge in enumerate(SCORE_BUCKETS):
        if score < edge:
            low = SCORE_BUCKETS[i - 1] if i else 0.0
            score_hist[f"{low:.1f}-{edge:.1f}"] += 1
            return


def _sample_depth_valid_ratios(out_dir: Path, limit: int = 200) -> list[float]:
    depth_dir = out_dir / "depth"
    if not depth_dir.is_dir():
        return []
    files = sorted(depth_dir.glob("*.png"))
    if limit <= 0:
        return []
    if len(files) > limit:
        step = len(files) / float(limit)
        files = [files[min(len(files) - 1, int(i * step))] for i in range(limit)]

    def one(p: Path) -> float | None:
        raw = imread_unchanged(p)
        if raw is None or raw.dtype != np.uint16:
            return None
        return round(float((raw > 0).mean()), 4)

    if len(files) >= 4:
        # PNG decode releases the GIL; parallelize the sampled reads.
        workers = min(8, len(files), available_cpu_count())
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(one, files))
            return [r for r in results if r is not None]
    ratios = []
    for p in files:
        value = one(p)
        if value is not None:
            ratios.append(value)
    return ratios


def write_report(stats: dict, path: str | Path) -> None:
    import html

    obj = stats["objects_per_image"]
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in stats["class_counts"].items()
    )
    score_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in stats["score_hist"].items()
    )
    error_rows = "".join(f"<li>{html.escape(e)}</li>" for e in stats["errors"]) or "<li>none</li>"
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>AssistLabel QA report</title>
<style>
body{{font-family:Segoe UI,Helvetica,sans-serif;margin:2rem;color:#222}}
h1{{font-size:1.4rem}} table{{border-collapse:collapse;margin:1rem 0}}
td,th{{border:1px solid #ccc;padding:4px 12px}} th{{background:#f5f5f5}}
.kpi{{display:inline-block;margin-right:2rem;padding:1rem 1.4rem;background:#f0f6ff;border-radius:8px}}
.kpi b{{font-size:1.6rem;display:block}}
</style></head><body>
<h1>AssistLabel QA report</h1>
<div class="kpi"><b>{stats['images']}</b>labeled images</div>
<div class="kpi"><b>{obj['mean']}</b>objects/image (mean)</div>
<div class="kpi"><b>{obj['max']}</b>max objects/image</div>
<div class="kpi"><b>{stats.get('depth_valid_ratio_mean')}</b>mean depth valid ratio</div>
<h2>Class distribution</h2><table><tr><th>class</th><th>count</th></tr>{rows}</table>
<h2>Confidence histogram</h2><table><tr><th>score</th><th>count</th></tr>{score_rows}</table>
<h2>Per-file errors</h2><ul>{error_rows}</ul>
</body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")


def _review_stratum(min_score: float, has_annotations: bool) -> int:
    """Risk stratum: zero-detection first, then the score histogram buckets."""
    if not has_annotations:
        return 0
    for i, edge in enumerate(SCORE_BUCKETS):
        if min_score < edge:
            return i + 1
    return len(SCORE_BUCKETS) + 1


def _select_review_list(
    files: dict, min_score: dict[int, float], n: int = 50, seed: int = 0
) -> list[str]:
    """Stratified review selection over already-read image metadata."""
    if n <= 0:
        return []
    strata: dict[int, list[tuple[float, str, int]]] = {}
    for iid, name in files.items():
        has_ann = iid in min_score
        score = min_score[iid] if has_ann else 0.0
        bucket = _review_stratum(score, has_ann)
        strata.setdefault(bucket, []).append((score, name, iid))
    total = len(files)
    if total == 0:
        return []
    if n >= total:
        selected_ids = list(files)
    else:
        rng = random.Random(seed)
        buckets = sorted(strata)
        quotas = {b: 0 for b in buckets}
        allocated = 0
        remainders: list[tuple[float, int]] = []
        for b in buckets:
            exact = n * len(strata[b]) / total
            quotas[b] = int(exact)
            allocated += quotas[b]
            remainders.append((exact - quotas[b], b))
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _frac, b in remainders:
            if allocated >= n:
                break
            if quotas[b] < len(strata[b]):
                quotas[b] += 1
                allocated += 1
        i = 0
        while allocated < n:
            b = buckets[i % len(buckets)]
            if quotas[b] < len(strata[b]):
                quotas[b] += 1
                allocated += 1
            i += 1
        selected_ids = []
        for b in buckets:
            quota = quotas[b]
            if quota <= 0:
                continue
            candidates = sorted(strata[b], key=lambda t: (t[0], t[1]))
            picked = (
                candidates if quota >= len(candidates)
                else rng.sample(candidates, quota)
            )
            selected_ids.extend(t[2] for t in picked)
    selected = set(selected_ids)
    ordered = sorted(
        (iid for iid in files if iid in selected),
        key=lambda iid: (
            0 if iid not in min_score else 1,
            min_score.get(iid, 0.0),
            files[iid],
        ),
    )
    return [files[iid] for iid in ordered]


def sample_review_list(
    out_dir: str | Path, n: int = 50, seed: int = 0, coco: dict | None = None
) -> list[str]:
    """Stratified review list (zero-detection + score buckets).

    Strata are the zero-detection images (most likely false negatives) and the
    confidence buckets used by the QA histogram. When ``n`` is smaller than
    the dataset, quotas are allocated proportionally across strata and images
    within each stratum are sampled with ``seed`` for reproducibility. The
    returned list is ordered by review risk: zero-detection images first, then
    lowest minimum score, then file name.
    """
    out_dir = Path(out_dir)
    coco_path = _coco_path(out_dir)
    if n <= 0:
        return []
    files: dict = {}
    min_score: dict[int, float] = {}
    if coco is not None:
        files = {im["id"]: im["file_name"] for im in coco.get("images", [])}
        for ann in coco.get("annotations", []):
            iid = ann.get("image_id")
            s = float(ann.get("score", 1.0))
            min_score[iid] = min(min_score.get(iid, 1.01), s)
    else:
        if not coco_path.exists():
            return []
        for event, section, value in iter_coco(coco_path):
            if event != "item" or not isinstance(value, dict):
                continue
            if section == "images":
                files[value["id"]] = value["file_name"]
            elif section == "annotations":
                iid = value.get("image_id")
                s = float(value.get("score", 1.0))
                min_score[iid] = min(min_score.get(iid, 1.01), s)
    return _select_review_list(files, min_score, n=n, seed=seed)

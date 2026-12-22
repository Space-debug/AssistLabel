"""Config parameter hashes and stale-record mismatch checks.

Kept separate from ``runner`` so lightweight CLI commands (``status``) can
check stale labels without importing cv2/numpy/torch machinery.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .pipeline import STATUS_DONE


def _task_extras_dict(extras_json: str) -> dict[str, Any]:
    try:
        data = json.loads(extras_json or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _depth_params_hash(cfg: Any) -> str:
    """Hash label-affecting depth parameters (model/processing resolution/precision)."""
    data = {
        "model": cfg.depth.model,
        "process_res": cfg.depth.process_res,
        "half": cfg.depth.half,
        # Precision-affecting DA3 compute settings (fp32 default; opt-in reductions).
        "autocast": bool(getattr(cfg.depth, "autocast", False)),
        "tf32": bool(getattr(cfg.depth, "tf32", False)),
    }
    jpeg_scale = getattr(cfg.depth, "jpeg_decode_scale", 1)
    if jpeg_scale != 1:
        data["jpeg_decode_scale"] = jpeg_scale
    if getattr(cfg.depth, "fusion", False):
        data["fusion"] = True
        data["mono_model"] = cfg.depth.mono_model
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def _ontology_hash(cfg: Any) -> str:
    """Legacy order-insensitive ontology hash (kept for compatibility with
    manifests/journals written before ontology_order_hash existed)."""
    return hashlib.sha1(repr(sorted(cfg.detect.classes.items())).encode()).hexdigest()[:12]


def _ontology_order_hash(cfg: Any) -> str:
    """Order-sensitive ontology hash.

    Class order assigns COCO category_ids, so reordering ``detect.classes``
    changes label semantics even though the set of classes is unchanged.
    """
    payload = [
        [name, v if isinstance(v, str) else v.model_dump()]
        for name, v in cfg.detect.classes.items()
    ]
    return hashlib.sha1(
        json.dumps(payload, ensure_ascii=False).encode()
    ).hexdigest()[:12]


def _detect_geometry_hash(cfg: Any) -> str:
    """Hash geometry-affecting detect params (tracked separately so adding a
    field here does not invalidate hashes in existing manifests)."""
    data = {"polygon_simplify": cfg.detect.polygon_simplify}
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def _detect_params_hash(cfg: Any) -> str:
    """Hash detect parameters that affect label content (not perf knobs)."""
    data = {
        "model": cfg.detect.model,
        "conf_thres": cfg.detect.conf_thres,
        "max_objects_per_prompt": cfg.detect.max_objects_per_prompt,
        "nms_iou": cfg.detect.nms_iou,
        "seg_format": cfg.detect.seg_format,
        "fuse_depth": cfg.detect.fuse_depth,
    }
    # Optional precision-changing accelerators: include only when active so
    # default (precision-preserving) records keep their historical hash, while
    # toggling them on/off invalidates stale labels instead of mixing outputs.
    input_size = getattr(cfg.detect, "input_size", None)
    if input_size is not None:
        data["input_size"] = int(input_size)
    if getattr(cfg.detect, "fast_preprocess", False):
        data["fast_preprocess"] = True
    if getattr(cfg.detect, "half", False):
        data["half"] = True
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def ontology_mismatch_count(cfg: Any, manifest: Any) -> int:
    """Detect records whose labels predate an ontology change."""
    current = _ontology_hash(cfg)
    current_order = _ontology_order_hash(cfg)
    expected = {
        "ontology_hash": current,
        "ontology_order_hash": current_order,
    }
    fast = getattr(manifest, "task_extras_mismatch_count", None)
    if fast is not None:
        return int(fast("detect", expected))
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["detect"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("ontology_hash") not in (None, current):
                count += 1
                continue
            stored_order = entry.get("ontology_order_hash")
            if stored_order is not None and stored_order != current_order:
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        if entry.get("status") != STATUS_DONE:
            continue
        if entry.get("ontology_hash") not in (None, current):
            count += 1
            continue
        # order_hash is absent on records written by older versions; those
        # keep the legacy order-insensitive check so upgrades don't false-positive
        stored_order = entry.get("ontology_order_hash")
        if stored_order is not None and stored_order != current_order:
            count += 1
    return count


def depth_params_mismatch_count(cfg: Any, manifest: Any) -> int:
    """Done depth records produced with a different depth model/process_res/half."""
    current = _depth_params_hash(cfg)
    fast = getattr(manifest, "task_extras_mismatch_count", None)
    if fast is not None:
        return int(fast("depth", {"depth_params_hash": current}))
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["depth"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("depth_params_hash") not in (None, current):
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("depth", {})
        if entry.get("status") != STATUS_DONE:
            continue
        # Records written by older versions have no hash; keep them compatible.
        if entry.get("depth_params_hash") not in (None, current):
            count += 1
    return count


def detect_params_mismatch_count(cfg: Any, manifest: Any) -> int:
    """Done detect records whose label-affecting params differ from current."""
    current = _detect_params_hash(cfg)
    current_geometry = _detect_geometry_hash(cfg)
    expected = {
        "detect_params_hash": current,
        "detect_geometry_hash": current_geometry,
    }
    fast = getattr(manifest, "task_extras_mismatch_count", None)
    if fast is not None:
        return int(fast("detect", expected))
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["detect"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("detect_params_hash") not in (None, current):
                count += 1
                continue
            stored_geometry = entry.get("detect_geometry_hash")
            if stored_geometry is not None and stored_geometry != current_geometry:
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        if entry.get("status") != STATUS_DONE:
            continue
        if entry.get("detect_params_hash") not in (None, current):
            count += 1
            continue
        stored_geometry = entry.get("detect_geometry_hash")
        if stored_geometry is not None and stored_geometry != current_geometry:
            count += 1
    return count

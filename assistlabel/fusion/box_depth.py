"""Fuse depth maps with detections: per-object depth statistics.

Median inside the mask is the headline stat (robust to mask-edge noise and
to the occasional mismatched pixel at object borders). Invalid depth pixels
(zero / NaN) are excluded from all statistics.
"""

from __future__ import annotations

import numpy as np

from ..core.engine import Detection


def _valid_mask(depth: np.ndarray) -> np.ndarray:
    """Precompute the per-image valid-depth mask (callers reuse it per object)."""
    return np.isfinite(depth) & (depth > 0)


def mask_depth_stats(
    depth_m: np.ndarray,
    mask: np.ndarray | None = None,
    box=None,
    valid: np.ndarray | None = None,
) -> dict:
    """Depth statistics for one object region.

    ``mask`` (bool HxW) wins when given; otherwise the interior of ``box``
    (xyxy) is used. Returns {} when the region has no valid depth.

    ``valid`` optionally supplies a precomputed ``_valid_mask(depth_m)``; the
    detect writer reuses one per image instead of rescanning the full depth
    map for every detection.
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if valid is None:
        valid = _valid_mask(depth)

    if mask is not None:
        raw_region = np.asarray(mask)
        if raw_region.dtype != np.bool_:
            raw_region = raw_region > 0
        # Crop to the mask's bounding box before the valid-depth AND/extract
        # (large objects avoid full-frame temporaries; tiny objects avoid
        # scanning almost the whole depth map).
        rows = np.flatnonzero(raw_region.any(axis=1))
        if rows.size == 0:
            return {}
        cols = np.flatnonzero(raw_region.any(axis=0))
        y1, y2 = int(rows[0]), int(rows[-1]) + 1
        x1, x2 = int(cols[0]), int(cols[-1]) + 1
        sub_mask = raw_region[y1:y2, x1:x2]
        sub_valid = valid[y1:y2, x1:x2]
        region = sub_mask & sub_valid
        values = depth[y1:y2, x1:x2][region]
        if values.size == 0:
            return {}
        total = int(np.count_nonzero(sub_mask))
    elif box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, depth.shape[1]), min(y2, depth.shape[0])
        if x2 <= x1 or y2 <= y1:
            return {}
        # Slice to the box instead of allocating a full-frame boolean mask.
        sub_valid = valid[y1:y2, x1:x2]
        values = depth[y1:y2, x1:x2][sub_valid]
        if values.size == 0:
            return {}
        total = int(sub_valid.size)
    else:
        raise ValueError("mask_depth_stats needs a mask or a box")

    return {
        "depth_median_m": round(float(np.median(values)), 3),
        "depth_min_m": round(float(values.min()), 3),
        "depth_max_m": round(float(values.max()), 3),
        "valid_ratio": round(float(values.size) / float(max(total, 1)), 4),
    }


# fuse.stats config uses short names; result keys are prefixed for clarity
STAT_KEYS = {
    "median": "depth_median_m",
    "min": "depth_min_m",
    "max": "depth_max_m",
}


def annotate_detections_with_depth(
    detections: list[Detection], depth_m: np.ndarray, stats: list[str] | None = None
) -> list[Detection]:
    """Fill ``det.extra`` with depth statistics in place. ``stats`` accepts
    short names (``median``/``min``/``max``, as used in run.yaml) or the full
    result keys; ``valid_ratio`` is always kept."""
    keep = {STAT_KEYS.get(s, s) for s in stats} if stats else None
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = _valid_mask(depth)
    for det in detections:
        if det.mask is not None:
            bbox = getattr(det, "mask_bbox", None)
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                if x1 <= x0 or y1 <= y0:
                    continue
                # ROI-cropped mask: slice the depth/valid maps to the same ROI
                # so full-image coordinates stay aligned without rebuilding a
                # full-resolution mask.
                result = mask_depth_stats(
                    depth[y0:y1, x0:x1],
                    mask=det.mask,
                    valid=valid[y0:y1, x0:x1],
                )
                if not result:
                    continue
                if keep is not None:
                    result = {
                        k: v for k, v in result.items()
                        if k in keep or k == "valid_ratio"
                    }
                det.extra.update(result)
                continue
            result = mask_depth_stats(
                depth, mask=det.mask, valid=valid
            )
        else:
            result = mask_depth_stats(
                depth, box=det.box, valid=valid
            )
        if not result:
            continue
        if keep is not None:
            result = {k: v for k, v in result.items() if k in keep or k == "valid_ratio"}
        det.extra.update(result)
    return detections

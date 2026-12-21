"""Pure numpy/cv2 geometry helpers: IoU, NMS, mask<->polygon conversion.

Kept free of torch so the whole module is unit-testable without GPU deps.
Coordinate convention: boxes are xyxy ``[x1, y1, x2, y2]`` float arrays of
shape ``(N, 4)``; masks are ``np.bool_`` arrays of shape ``(H, W)``.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "box_iou",
    "nms_boxes",
    "mask_to_polygons",
    "mask_to_ultralytics_polygons",
    "mask_to_coco_segmentation",
    "polygons_to_mask",
    "polygon_area",
]


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes -> (N, M) float array."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.7) -> list[int]:
    """Greedy NMS on xyxy boxes; returns kept indices sorted by score desc.

    Cross-class suppression is intentionally *not* performed here — callers
    run NMS per class.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[i][None, :], boxes[rest])[0]
        order = rest[ious <= iou_thres]
    return keep


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace area of an (N, 2) polygon."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _mask_to_u8(mask: np.ndarray) -> np.ndarray:
    """uint8 view/copy for cv2.findContours avoiding bool->bool->uint8 copies.

    A contiguous bool array and a uint8 array have the same one-byte layout
    with values 0/1, so ``view`` is zero-copy; OpenCV only reads the buffer
    and treats any non-zero as foreground.
    """
    arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return arr.view(np.uint8)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    return (arr > 0).astype(np.uint8)


def mask_to_polygons(
    mask: np.ndarray,
    epsilon_ratio: float = 0.002,
    min_component_area_ratio: float = 0.05,
    max_components: int = 4,
    max_points: int = 500,
) -> list[np.ndarray]:
    """Convert a boolean instance mask into simplified polygons (Nx2 int32).

    - Contours are extracted with RETR_EXTERNAL (holes dropped).
    - Each contour is simplified with Douglas-Peucker, ``epsilon =
      epsilon_ratio * perimeter``.
    - Disjoint components smaller than ``min_component_area_ratio`` of the
      largest component are dropped; at most ``max_components`` are returned.
    - If simplification leaves more than ``max_points`` vertices, the polygon
      is re-simplified with progressively larger epsilon.
    """
    mask_u8 = _mask_to_u8(mask)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []

    areas = [cv2.contourArea(c) for c in contours]
    largest = max(areas) if areas else 0.0
    if largest <= 0:
        return []

    picked = [
        (c, a)
        for c, a in zip(contours, areas)
        if a >= min_component_area_ratio * largest
    ]
    picked.sort(key=lambda ca: ca[1], reverse=True)
    picked = picked[:max_components]

    polygons: list[np.ndarray] = []
    for contour, _area in picked:
        poly = _simplify(contour, epsilon_ratio, max_points)
        if poly is not None and len(poly) >= 3:
            polygons.append(poly)
    return polygons


def mask_to_ultralytics_polygons(mask: np.ndarray) -> list[np.ndarray]:
    """Extract polygons matching ultralytics' mask->polygon precision exactly.

    Uses ``cv2.findContours`` with ``CHAIN_APPROX_SIMPLE`` — the identical
    call ultralytics' ``convert_segment_masks_to_yolo_masks`` makes. No
    Douglas-Peucker simplification or component filtering.
    """
    contours, _ = cv2.findContours(
        _mask_to_u8(mask),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    return [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 3]


def mask_to_coco_segmentation_with_bbox(
    mask: np.ndarray, epsilon_ratio: float = 0.0
) -> tuple[list[list[float]], float, list[float] | None]:
    """One contour pass returning COCO polygon segmentation, area and bbox.

    The bbox is computed from the external contours already extracted for the
    polygon conversion, so callers avoid the two extra full-resolution
    row/column projection scans (``mask.any(axis=...)``) per object.
    """
    contours, _ = cv2.findContours(
        _mask_to_u8(mask),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    segmentation: list[list[float]] = []
    total_area = 0.0
    x_min = y_min = x_max = y_max = None
    for contour in contours:
        pts = contour.reshape(-1, 2)
        if pts.size:
            cx_min, cy_min = pts.min(axis=0)
            cx_max, cy_max = pts.max(axis=0)
            x_min = int(cx_min) if x_min is None else min(x_min, int(cx_min))
            y_min = int(cy_min) if y_min is None else min(y_min, int(cy_min))
            x_max = int(cx_max) if x_max is None else max(x_max, int(cx_max))
            y_max = int(cy_max) if y_max is None else max(y_max, int(cy_max))
        if len(contour) < 3:
            continue
        poly = pts.astype(float)
        pts_f = poly
        if epsilon_ratio > 0 and len(pts_f) >= 3:
            c = pts_f.reshape(-1, 1, 2).astype(np.float32)
            eps = float(epsilon_ratio) * cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, eps, True)
            if len(approx) >= 3:
                pts_f = approx.reshape(-1, 2).astype(np.float64)
        segmentation.append([round(float(c), 2) for pt in pts_f for c in pt])
        x, y = pts_f[:, 0], pts_f[:, 1]
        total_area += abs(0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    bbox = None
    if x_min is not None:
        bbox = [
            float(x_min), float(y_min),
            float(x_max - x_min + 1), float(y_max - y_min + 1),
        ]
    return segmentation, total_area, bbox


def mask_to_coco_segmentation(
    mask: np.ndarray, epsilon_ratio: float = 0.0
) -> tuple[list[list[float]], float]:
    """bool (H, W) mask -> COCO polygon segmentation + total area.

    With ``epsilon_ratio == 0`` (default) contour extraction matches
    ultralytics' mask->polygon converter exactly (same findContours call, no
    simplification), so a COCO polygon produced here survives ultralytics'
    ``convert_coco`` round-trip bit-for-bit. A positive ``epsilon_ratio``
    applies Douglas-Peucker simplification (fraction of contour perimeter).

    Returns ``(segmentation, area)`` where ``segmentation`` is a list of flat
    coordinate lists ``[[x1,y1,...,xn,yn], ...]`` and ``area`` is the sum of
    individual polygon areas (shoelace).
    """
    segmentation, total_area, _bbox = mask_to_coco_segmentation_with_bbox(
        mask, epsilon_ratio
    )
    return segmentation, total_area


def _simplify(contour: np.ndarray, epsilon_ratio: float, max_points: int) -> np.ndarray | None:
    eps = epsilon_ratio * cv2.arcLength(contour, closed=True)
    approx = cv2.approxPolyDP(contour, eps, closed=True)
    tries = 0
    while len(approx) > max_points and tries < 6:
        eps *= 2.0
        approx = cv2.approxPolyDP(contour, eps, closed=True)
        tries += 1
    if approx is None or len(approx) < 3:
        return None
    return approx.reshape(-1, 2).astype(np.int32)


def polygons_to_mask(polygons: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Rasterize polygons (list of Nx2) into a single boolean mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        poly = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [poly], 1)
    return mask.astype(bool)

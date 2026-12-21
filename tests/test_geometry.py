import numpy as np
import pytest

from assistlabel.core.geometry import (
    box_iou,
    mask_to_polygons,
    nms_boxes,
    polygon_area,
    polygons_to_mask,
)


def test_box_iou_perfect_and_disjoint():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    assert box_iou(a, a)[0, 0] == 1.0
    b = np.array([[100, 100, 110, 110]], dtype=float)
    assert box_iou(a, b)[0, 0] == 0.0


def test_box_iou_partial():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[5, 0, 15, 10]], dtype=float)
    # intersection 5x10=50, union 100+100-50=150
    assert abs(box_iou(a, b)[0, 0] - 50 / 150) < 1e-9


def test_nms_suppresses_overlap_keeps_distinct():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float
    )
    scores = np.array([0.9, 0.8, 0.7])
    keep = nms_boxes(boxes, scores, iou_thres=0.5)
    assert keep == [0, 2]


def test_mask_to_polygons_roundtrip():
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:60, 30:70] = True
    polys = mask_to_polygons(mask, epsilon_ratio=0.001)
    assert len(polys) == 1
    rebuilt = polygons_to_mask(polys, 100, 100)
    iou = (mask & rebuilt).sum() / max((mask | rebuilt).sum(), 1)
    assert iou > 0.95


def test_mask_to_polygons_drops_tiny_components():
    mask = np.zeros((200, 200), dtype=bool)
    mask[10:100, 10:100] = True          # big
    mask[150:155, 150:155] = True        # tiny speck (25 px vs 8100 px)
    polys = mask_to_polygons(mask, min_component_area_ratio=0.2)
    assert len(polys) == 1
    rebuilt = polygons_to_mask(polys, 200, 200)
    assert rebuilt[152, 152] is False or not rebuilt[152, 152]


def test_mask_to_polygons_empty():
    assert mask_to_polygons(np.zeros((50, 50), dtype=bool)) == []


def test_polygon_area():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert polygon_area(square) == 100.0


def test_bbox_cropped_contour_conversion_is_exact():
    import cv2

    from assistlabel.core.geometry import (
        _mask_to_u8,
        mask_to_coco_segmentation_with_bbox,
        mask_to_ultralytics_polygons,
    )

    def ref_coco(mask, eps=0.0):
        contours, _ = cv2.findContours(
            _mask_to_u8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        seg = []
        area = 0.0
        xmin = ymin = xmax = ymax = None
        for contour in contours:
            pts = contour.reshape(-1, 2)
            if pts.size:
                a, b = pts.min(axis=0)
                c, d = pts.max(axis=0)
                xmin = int(a) if xmin is None else min(xmin, int(a))
                ymin = int(b) if ymin is None else min(ymin, int(b))
                xmax = int(c) if xmax is None else max(xmax, int(c))
                ymax = int(d) if ymax is None else max(ymax, int(d))
            if len(contour) < 3:
                continue
            pts_f = pts.astype(float)
            if eps > 0 and len(pts_f) >= 3:
                c = pts_f.reshape(-1, 1, 2).astype(np.float32)
                e = float(eps) * cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, e, True)
                if len(approx) >= 3:
                    pts_f = approx.reshape(-1, 2).astype(np.float64)
            seg.append([round(float(v), 2) for pt in pts_f for v in pt])
            x, y = pts_f[:, 0], pts_f[:, 1]
            area += abs(0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
        bbox = None
        if xmin is not None:
            bbox = [float(xmin), float(ymin),
                    float(xmax - xmin + 1), float(ymax - ymin + 1)]
        return seg, area, bbox

    rng = np.random.default_rng(7)
    for h, w in ((32, 48), (120, 200)):
        for _ in range(4):
            mask = np.zeros((h, w), dtype=bool)
            for _ in range(3):
                y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
                y1 = min(h, y0 + int(rng.integers(1, max(2, h // 3))))
                x1 = min(w, x0 + int(rng.integers(1, max(2, w // 3))))
                mask[y0:y1, x0:x1] = True
            cv2.circle(mask.view(np.uint8), (w // 2, h // 2), min(h, w) // 6, 1, -1)
            for eps in (0.0, 0.002, 0.02):
                assert mask_to_coco_segmentation_with_bbox(mask, eps) == ref_coco(mask, eps)
            contours, _ = cv2.findContours(
                _mask_to_u8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            ref_polys = [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 3]
            got = mask_to_ultralytics_polygons(mask)
            assert len(ref_polys) == len(got)
            assert all(np.array_equal(a, b) for a, b in zip(ref_polys, got))
    u8 = np.zeros((48, 32), dtype=np.uint8)
    u8[5:20, 7:25] = 1
    nc = u8.T
    assert mask_to_coco_segmentation_with_bbox(nc) == ref_coco(nc)
    empty = np.zeros((10, 10), dtype=bool)
    assert mask_to_coco_segmentation_with_bbox(empty) == ([], 0.0, None)

"""Regression tests for ROI RLE encoding, model cache verification, preview resize."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from assistlabel import hub
from assistlabel.cli import app
from assistlabel.core.config import RunConfig
from assistlabel.io.annotations import rle_encode, rle_encode_roi
from assistlabel.io.depth_io import save_depth_png
from assistlabel.runner import (
    _cpu_budget,
    _effective_depth_prefetch,
    _effective_detect_prefetch,
    _effective_write_workers,
    build_viz,
)


def test_rle_encode_roi_matches_full_mask_random_and_edges():
    rng = np.random.default_rng(0)
    for _ in range(150):
        h = int(rng.integers(1, 24))
        w = int(rng.integers(1, 24))
        mask = np.zeros((h, w), dtype=bool)
        x0 = int(rng.integers(0, w))
        x1 = int(rng.integers(x0 + 1, w + 1))
        y0 = int(rng.integers(0, h))
        y1 = int(rng.integers(y0 + 1, h + 1))
        roi = rng.random((y1 - y0, x1 - x0)) > rng.uniform(0.1, 0.9)
        mask[y0:y1, x0:x1] = roi
        full = rle_encode(mask)
        got = rle_encode_roi(roi, (x0, y0, x1, y1), h, w)
        assert got == full

    # all-zero / all-one / touching every edge combination
    for shape in ((4, 6), (1, 1), (8, 5)):
        h, w = shape
        for fill in (False, True):
            mask = np.full(shape, fill, dtype=bool)
            assert rle_encode_roi(mask, (0, 0, w, h), h, w) == rle_encode(mask)

    # invalid ROI gracefully rejected (writer falls back)
    with pytest.raises(ValueError):
        rle_encode_roi(np.zeros((2, 2), bool), (0, 0, 3, 2), 4, 4)


def test_models_verify_reports_ok_and_truncated(tmp_path, monkeypatch):
    cache = tmp_path / "ms"
    snap = cache / "models" / "depth-anything--DA3METRIC-LARGE" / "snapshots" / "master"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    # minimal safetensors file: 8-byte LE header length + JSON header
    header = b"{}"
    (snap / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header
    )
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))

    res = CliRunner().invoke(app, ["models", "verify", "da3-metric-L"])
    assert res.exit_code == 0, res.output
    assert "ok" in res.output
    res_hash = CliRunner().invoke(
        app, ["models", "verify", "da3-metric-L", "--hash"]
    )
    assert res_hash.exit_code == 0, res_hash.output
    assert "config.json" in res_hash.output and "model.safetensors" in res_hash.output

    # truncated safetensors header is rejected
    (snap / "model.safetensors").write_bytes(
        (99999).to_bytes(8, "little") + b"{}"
    )
    checked = hub.check_cached_files(
        snap, ["config.json", "model.safetensors"]
    )
    assert checked["issues"]
    res_bad = CliRunner().invoke(app, ["models", "verify", "da3-metric-L"])
    assert res_bad.exit_code == 1


def test_viz_depth_max_side_resizes_before_pseudocolor(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((60, 80, 3), np.uint8))
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu"},
    })
    depth_dir = cfg.dataset.out_dir / "depth"
    depth_dir.mkdir(parents=True)
    yy, xx = np.mgrid[0:60, 0:80].astype(np.float32)
    save_depth_png(1.0 + xx / 10.0 + yy / 20.0, depth_dir / "a.png")
    counts = build_viz(cfg, ["depth"], max_side=20)
    assert counts["depth"] == 1
    out_img = cv2.imread(
        str(cfg.dataset.out_dir / "depth_viz" / "a.jpg")
    )
    assert out_img is not None
    assert max(out_img.shape[:2]) <= 20


def test_cpu_budget_shared_between_parallel_phases(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("assistlabel.runner.available_cpu_count", lambda: 64)
    monkeypatch.delenv("ASSISTLABEL_CPU_SHARDS", raising=False)
    monkeypatch.delenv("ASSISTLABEL_MAX_WORKERS", raising=False)
    depth_cfg = SimpleNamespace(
        model_fields_set=set(), prefetch=4, prefetch_workers=2, write_workers=4
    )
    detect_cfg = SimpleNamespace(
        model_fields_set=set(), prefetch=2, prefetch_workers=2, write_workers=2
    )
    assert _cpu_budget() == 64
    assert _cpu_budget(2.0) == 32
    # Parallel phases each get half the CPU budget for auto worker sizing.
    assert _effective_depth_prefetch(depth_cfg, True)[1] == 16
    assert _effective_depth_prefetch(depth_cfg, True, cpu_divisor=2.0)[1] == 8
    assert _effective_detect_prefetch(detect_cfg)[1] == 16
    assert _effective_detect_prefetch(detect_cfg, cpu_divisor=2.0)[1] == 8
    assert _effective_write_workers(depth_cfg) == 32
    # Explicit values always win, and multi-GPU shards still divide the budget.
    explicit = SimpleNamespace(
        model_fields_set={"prefetch_workers", "write_workers"},
        prefetch=4, prefetch_workers=5, write_workers=7,
    )
    assert _effective_depth_prefetch(
        explicit, True, cpu_divisor=2.0
    )[1] == 5
    assert _effective_write_workers(explicit, cpu_divisor=2.0) == 7
    monkeypatch.setenv("ASSISTLABEL_CPU_SHARDS", "4")
    assert _cpu_budget() == 16
    assert _cpu_budget(2.0) == 8


def test_viz_preview_renders_at_scaled_resolution(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "poly.png"), np.zeros((60, 80, 3), np.uint8))
    cv2.imwrite(str(raw / "rle.png"), np.zeros((60, 80, 3), np.uint8))
    from assistlabel.io.annotations import (
        coco_empty_store, coco_save, coco_upsert_image, rle_encode,
    )

    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "poly.png", 80, 60)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [[10.0, 10.0, 70.0, 10.0, 70.0, 50.0, 10.0, 50.0]],
        "bbox": [10.0, 10.0, 60.0, 40.0], "area": 2400.0,
        "iscrowd": 0, "score": 0.9,
    })
    iid2 = coco_upsert_image(coco, "rle.png", 80, 60)
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[10:50, 10:70] = 1
    coco["annotations"].append({
        "id": 2, "image_id": iid2, "category_id": 1,
        "segmentation": rle_encode(mask.astype(bool)),
        "bbox": [10.0, 10.0, 60.0, 40.0], "area": 2400.0,
        "iscrowd": 0, "score": 0.9,
    })
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    })
    cfg.dataset.out_dir.mkdir(parents=True)
    coco_save(coco, cfg.dataset.out_dir / "annotations.json")
    counts = build_viz(cfg, ["semantic", "detect"], max_side=20)
    assert counts == {"depth": 0, "detect": 2, "semantic": 2}
    for sub in ("semantic_viz", "detect_viz"):
        for name in ("poly.jpg", "rle.jpg"):
            out = cv2.imread(str(cfg.dataset.out_dir / sub / name))
            assert out is not None
            # 80x60 -> max side 20 => 20x15 (width x height), aspect kept
            assert out.shape[:2] == (15, 20), (sub, name, out.shape)
            assert int(out.max()) > 0


def test_verify_annotation_structure_rejects_bad_polygon_and_rle():
    from assistlabel.verify import _annotation_problems

    base = {
        "category_id": 1, "bbox": [1, 1, 4, 4], "area": 16, "score": 0.9,
    }
    poly_ok = dict(base, segmentation=[[1, 1, 5, 1, 5, 5, 1, 5]])
    assert _annotation_problems(poly_ok, {1}, (10, 8)) == []
    poly_bad = dict(base, segmentation=[[1, 1, "x", 1, 5, 5, 1, 5]])
    assert any("not numeric" in p for p in _annotation_problems(
        poly_bad, {1}, (10, 8)
    ))
    poly_nan = dict(base, segmentation=[[1, 1, 5, float("nan"), 5, 5, 1, 5]])
    assert any("non-finite" in p for p in _annotation_problems(
        poly_nan, {1}, (10, 8)
    ))
    rle_ok = dict(base, segmentation={
        "size": [8, 10], "counts": [0, 16, 144],
    })
    assert _annotation_problems(rle_ok, {1}, (10, 8)) == []
    rle_wrong_size = dict(base, segmentation={
        "size": [10, 8], "counts": [0, 16, 144],
    })
    assert any("does not match" in p for p in _annotation_problems(
        rle_wrong_size, {1}, (10, 8)
    ))
    rle_bad_counts = dict(base, segmentation={
        "size": [8, 10], "counts": [0, -1, 144],
    })
    assert any("counts" in p for p in _annotation_problems(
        rle_bad_counts, {1}, (10, 8)
    ))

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
from assistlabel.runner import build_viz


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

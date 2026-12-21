"""Regression tests for the v1.29 follow-up optimizations."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from assistlabel import runner as runner_mod
from assistlabel.cli import app
from assistlabel.core.config import load_run_config
from assistlabel.core.engine import compile_mode_setting
from assistlabel.core.pipeline import Manifest
from assistlabel.engines.sam3 import Sam3Engine
from assistlabel.io.dataset import scan_images
from assistlabel.runner import (
    _balanced_shard,
    _schedule_detect_images,
)


def test_tiled_roi_mask_matches_full_interpolate():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    engine = Sam3Engine("x")
    engine._torch = torch
    engine.device = "cuda"  # forces gpu_crop branch; tensors stay on CPU

    low_h, low_w = 16, 20
    h, w = 128, 160
    probs = torch.sigmoid(torch.randn(2, low_h, low_w))
    full = torch.nn.functional.interpolate(
        probs[:, None], size=(h, w), mode="bilinear", align_corners=False
    )[:, 0] > 0.5

    # medium ROI (<50%) uses tiled ROI interpolation; large ROI (>50%) uses
    # single-mask full interpolate fallback. Both must match the full result.
    bboxes = [(10, 8, 70, 52), (0, 0, 160, 128)]
    rois = engine._mask_rois_from_probs(probs, h, w, bboxes)
    for j, (mask, bbox) in enumerate(rois):
        x0, y0, x1, y1 = bbox
        assert mask.dtype == torch.bool
        assert torch.equal(mask, full[j, y0:y1, x0:x1])


def test_manifest_maybe_save_serializes_outside_lock(tmp_path, monkeypatch):
    import assistlabel.core.pipeline as pipeline_mod

    manifest = Manifest(tmp_path / "manifest.jsonl")
    manifest.mark("a.png", "depth", "done", seconds=1.0)
    entered = threading.Event()
    release = threading.Event()
    real_dumps = pipeline_mod.json.dumps

    def slow_dumps(obj, **kwargs):
        if isinstance(obj, dict) and obj.get("image") == "a.png":
            entered.set()
            assert release.wait(timeout=5.0)
        return real_dumps(obj, **kwargs)

    monkeypatch.setattr(pipeline_mod.json, "dumps", slow_dumps)
    errors = []

    def saver():
        try:
            manifest.maybe_save(interval=0.0)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=saver)
    t.start()
    assert entered.wait(timeout=5.0)
    # mark() from another thread must not block while serialization runs
    t0 = time.monotonic()
    manifest.mark("b.png", "depth", "done", seconds=1.0)
    assert time.monotonic() - t0 < 1.0
    release.set()
    t.join(timeout=5.0)
    assert not errors
    manifest.save()
    reloaded = Manifest(tmp_path / "manifest.jsonl")
    assert reloaded.is_done("a.png", "depth")
    assert reloaded.is_done("b.png", "depth")


def test_schedule_detect_images_largest_cost_first(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    specs = [(40, 60), (240, 320), (120, 160)]
    for i, (h, w) in enumerate(specs):
        p = raw / f"img{i}.png"
        cv2.imwrite(str(p), np.zeros((h, w, 3), np.uint8))
        paths.append(p)
    ordered = _schedule_detect_images(paths)
    assert set(ordered) == set(paths)
    assert ordered[0].name == "img1.png"  # largest pixels first
    assert ordered[-1].name == "img0.png"  # smallest last
    # equal-cost inputs preserve original order
    same = [paths[0], paths[0]]
    assert _schedule_detect_images(same) == same


def test_shard_meta_records_limit_assignment_for_status(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((16, 20, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu", "batch_size": 2,
                  "prefetch": 2, "prefetch_workers": 1, "write_workers": 1},
    }, sort_keys=False), encoding="utf-8")
    res = CliRunner().invoke(app, [
        "run", "-c", str(cfg_path), "--limit", "2",
        "--shard-index", "0", "--shard-count", "2",
    ])
    assert res.exit_code == 0, res.output
    meta_path = tmp_path / "out" / "shards" / "shard_0" / "shard_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    images = scan_images(raw)
    expected_assigned = len(_balanced_shard(images[:2], 0, 2))
    assert meta["assigned"] == expected_assigned

    status_res = CliRunner().invoke(
        app, ["status", "-c", str(cfg_path), "--json"]
    )
    assert status_res.exit_code == 0, status_res.output
    payload = json.loads(status_res.output)
    row = next(r for r in payload["shards"] if r["shard"] == "shard_0")
    assert row["assigned"] == expected_assigned
    assert row["tasks"]["depth"]["done"] == expected_assigned
    assert row["tasks"]["depth"]["pending"] == 0


def test_compile_mode_setting_and_wrapper(monkeypatch):
    monkeypatch.delenv("ASSISTLABEL_COMPILE_MODE", raising=False)
    assert compile_mode_setting({}) == "default"
    assert compile_mode_setting({"compile_mode": "reduce-overhead"}) == "reduce-overhead"
    monkeypatch.setenv("ASSISTLABEL_COMPILE_MODE", "max-autotune")
    assert compile_mode_setting({}) == "max-autotune"
    assert compile_mode_setting({"compile_mode": "default"}) == "default"

    from assistlabel.engines.sam3 import _ShapeBucketCompiledCall

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    seen_modes = []

    def compile_fn(fn, dynamic=False, mode="default"):
        seen_modes.append(mode)

        def compiled(pixel_values=None):
            return "compiled"

        return compiled

    wrapper = _ShapeBucketCompiledCall(
        lambda pixel_values=None: "eager", compile_fn, mode="reduce-overhead"
    )
    assert wrapper(pixel_values=_FakeTensor((1, 3, 4, 4))) == "compiled"
    assert seen_modes == ["reduce-overhead"]

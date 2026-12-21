"""Regression tests for the v1.28 mask postprocess / sharding / collision work."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from assistlabel import runner as runner_mod
from assistlabel.cli import app
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.pipeline import RunReport
from assistlabel.engines.sam3 import Sam3Engine, _LazyMaskEmbeddings
from assistlabel.io.annotations import (
    coco_empty_store,
    coco_save,
    coco_upsert_image,
    export_labelme,
    export_ultralytics,
)
from assistlabel.io.dataset import (
    raise_on_output_collisions,
    scan_images,
)
from assistlabel.runner import build_viz


def test_scan_images_explicit_patterns_allow_custom_extensions(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.heic").write_bytes(b"x")
    (raw / "b.JPG").write_bytes(b"x")
    assert [p.name for p in scan_images(raw, ["*.heic"])] == ["a.heic"]
    assert [p.name for p in scan_images(raw, ["*.jpg"])] == ["b.JPG"]
    # No patterns still uses the built-in image suffix list (heic excluded).
    assert [p.name for p in scan_images(raw)] == ["b.JPG"]


def test_raise_on_output_collisions_and_derived_writer_guards(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("img.jpg", "img.png"):
        cv2.imwrite(str(raw / name), np.zeros((16, 20, 3), np.uint8))
    with pytest.raises(RuntimeError, match="collision"):
        raise_on_output_collisions(
            [raw / "img.jpg", raw / "img.png"], raw, action="test"
        )

    coco = coco_empty_store(["car"])
    coco_upsert_image(coco, "img.jpg", 20, 16)
    coco_upsert_image(coco, "img.png", 20, 16)
    coco_path = tmp_path / "annotations.json"
    coco_save(coco, coco_path)

    with pytest.raises(RuntimeError, match="collision"):
        export_labelme(coco_path, tmp_path / "labelme", raw)
    assert not list((tmp_path / "labelme").glob("*.json"))
    with pytest.raises(RuntimeError, match="collision"):
        export_ultralytics(coco_path, tmp_path / "ultra", raw)
    assert not (tmp_path / "ultra").exists()

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    })
    cfg.dataset.out_dir.mkdir(parents=True)
    coco_save(coco, cfg.dataset.out_dir / "annotations.json")
    with pytest.raises(RuntimeError, match="collision"):
        build_viz(cfg, ["semantic", "detect"])


def test_shard_normalizes_indexed_cuda_device(tmp_path, monkeypatch):
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cuda:1", "batch_size": 2},
    }, sort_keys=False), encoding="utf-8")
    seen = []

    def fake_run_pipeline(cfg, *args, **kwargs):
        seen.append((cfg.depth.device, cfg.detect.device, str(cfg.dataset.out_dir)))
        return RunReport(processed=1)

    monkeypatch.setattr(runner_mod, "run_pipeline", fake_run_pipeline)
    res = CliRunner().invoke(app, [
        "run", "-c", str(cfg_path), "--shard-index", "1", "--shard-count", "2",
    ])
    assert res.exit_code == 0, res.output
    assert seen[-1][0] == "cuda"
    assert seen[-1][1] == "cuda"  # default detect device, also cuda
    assert seen[-1][2].endswith("shards/shard_1")

    # non-sharded run keeps the explicit device
    res2 = CliRunner().invoke(app, ["run", "-c", str(cfg_path)])
    assert res2.exit_code == 0, res2.output
    assert seen[-1][0] == "cuda:1"


def test_sam3_upsample_chunk_size_bounds_temporaries():
    assert Sam3Engine._upsample_chunk_size(1080, 1920) == 8
    assert Sam3Engine._upsample_chunk_size(2160, 3840) == 3
    assert Sam3Engine._upsample_chunk_size(4320, 7680) == 1


def test_sam3_postprocess_cropped_masks_match_full_exactly():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    engine = Sam3Engine("x")
    engine._torch = torch
    engine.device = "cpu"

    B, Q = 2, 3
    low_h, low_w = 4, 5
    h, w = 16, 20
    scores = torch.tensor([[8.0, 7.0, -8.0], [8.0, -8.0, 7.0]])
    boxes = torch.tensor([
        [[0.05, 0.05, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9], [0.1, 0.1, 0.2, 0.2]],
        [[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.3, 0.3], [0.5, 0.5, 0.9, 0.9]],
    ])
    mask_logits = torch.randn(B, Q, low_h, low_w)
    outputs = SimpleNamespace(
        pred_logits=scores,
        pred_boxes=boxes,
        pred_masks=mask_logits,
        presence_logits=None,
    )
    targets = [(h, w), (h, w)]

    engine.params["crop_masks"] = False
    full = engine._postprocess(outputs, targets, 0.1, 10, 0.7)
    full_masks = [[d.mask.copy() for d in per] for per in full]
    assert all(len(per) == 2 for per in full)
    assert all(m.shape == (h, w) for per in full_masks for m in per)

    def _reconstruct(per: list, hh: int, ww: int):
        out = []
        for det in per:
            full_mask = np.zeros((hh, ww), bool)
            assert det.mask_bbox is not None
            x0, y0, x1, y1 = det.mask_bbox
            full_mask[y0:y1, x0:x1] = det.mask
            out.append(full_mask)
        return out

    # CPU crop path (host-side crop) must match full masks bit-for-bit.
    engine.params["crop_masks"] = True
    cropped_cpu = engine._postprocess(outputs, targets, 0.1, 10, 0.7)
    for i, per in enumerate(cropped_cpu):
        for got, ref in zip(_reconstruct(per, h, w), full_masks[i]):
            assert np.array_equal(got, ref)

    # CUDA GPU-crop path (simulated host transfer) must also match exactly.
    engine.device = "cuda"

    def fake_gpu_crop(_self, entries):
        out = []
        for t, bbox in entries:
            if t is None:
                out.append((np.zeros((0, 0), bool), bbox))
            else:
                out.append((t.detach().bool().cpu().numpy().copy(), bbox))
        return out

    engine._cropped_gpu_masks_to_cpu = fake_gpu_crop.__get__(
        engine, Sam3Engine
    )
    cropped_gpu = engine._postprocess(outputs, targets, 0.1, 10, 0.7)
    for i, per in enumerate(cropped_gpu):
        for got, ref in zip(_reconstruct(per, h, w), full_masks[i]):
            assert np.array_equal(got, ref)

    # Lazy mask embeddings follow the same cropped path and results.
    C = 3
    mask_embeddings = torch.randn(B, Q, C)
    instance_embeds = torch.randn(B, C, low_h, low_w)
    lazy_outputs = SimpleNamespace(
        pred_logits=scores,
        pred_boxes=boxes,
        pred_masks=_LazyMaskEmbeddings(mask_embeddings, instance_embeds),
        presence_logits=None,
    )
    engine.device = "cpu"
    engine.params["crop_masks"] = False
    lazy_full = engine._postprocess(lazy_outputs, targets, 0.1, 10, 0.7)
    engine.params["crop_masks"] = True
    lazy_crop = engine._postprocess(lazy_outputs, targets, 0.1, 10, 0.7)
    for i, per in enumerate(lazy_crop):
        for got in _reconstruct(per, h, w):
            assert got.shape == (h, w)
            assert got.any()
    for i in range(B):
        assert len(lazy_full[i]) == len(lazy_crop[i]) == 2

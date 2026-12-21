"""Regression tests for the v1.25 correctness/performance improvements.

- output stem collisions fail fast before writing outputs
- sharded disk estimate accounts for the root merge peak and merge precheck
- depth model/process_res changes require --redo-depth on resume
- decode worker auto-tuning scales with CPU and an RGB memory budget
- DA3 preprocessed batches stay uint8 and normalize on-device
- detect prefetch/preprocess pipeline works when image_batch == 1
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from rich.console import Console
from rich.progress import Progress

from assistlabel import runner as runner_mod
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.pipeline import Manifest, RunReport
from assistlabel.engines.mock import MockDetectEngine
from assistlabel.io.dataset import find_output_collisions, out_paths, scan_images
from assistlabel.runner import (
    _effective_detect_prefetch,
    _effective_depth_prefetch,
    _estimate_output_bytes,
    _run_detect_phase,
    merge_shards,
    run_pipeline,
)


def _write_cfg(tmp_path: Path, data: dict) -> RunConfig:
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path)


def test_find_output_collisions_detects_suffix_and_flattening_clashes(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    collisions = find_output_collisions(
        [raw / "img.jpg", raw / "img.png"], raw
    )
    assert set(collisions) == {"img"}
    assert len(collisions["img"]) == 2

    nested = find_output_collisions(
        [raw / "a__b" / "c.png", raw / "a" / "b__c.png"], raw
    )
    assert set(nested) == {"a__b__c"}
    # unique images are not reported
    assert find_output_collisions([raw / "a" / "x.png", raw / "b" / "y.png"], raw) == {}


def test_run_pipeline_rejects_output_stem_collision(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    img = np.zeros((12, 16, 3), np.uint8)
    cv2.imwrite(str(raw / "img.jpg"), img)
    cv2.imwrite(str(raw / "img.png"), img)
    cfg = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu"},
    })
    with pytest.raises(RuntimeError, match="collision"):
        run_pipeline(cfg, ["depth"], resume=False)
    # fails before creating any manifest/output
    assert not (tmp_path / "out" / "manifest.jsonl").exists()


def test_estimate_output_bytes_sharded_counts_root_merge_peak(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((20, 30, 3), np.uint8))
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "detect": {"classes": {"car": "car"}},
    })
    single, _ = _estimate_output_bytes(cfg, [raw / "a.png"], ["detect"], shard_count=1)
    sharded, _ = _estimate_output_bytes(cfg, [raw / "a.png"], ["detect"], shard_count=4)
    # shard outputs (4x) + full merged root annotations/journal (4x) = 8x
    assert sharded == single * 8


def test_merge_shards_disk_precheck_and_force(tmp_path, monkeypatch):
    root = tmp_path / "out"
    shard = root / "shards" / "shard_0"
    shard.mkdir(parents=True)
    frag = {
        "image": {"file_name": "a.png", "width": 8, "height": 8},
        "annotations": [],
    }
    (shard / "annotations.jsonl").write_text(
        __import__("json").dumps(frag) + "\n", encoding="utf-8"
    )
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(root)},
        "tasks": ["detect"],
        "detect": {"classes": {"car": "car"}},
    })
    monkeypatch.setattr(runner_mod, "_disk_free_bytes", lambda path: 1)
    with pytest.raises(RuntimeError, match="free"):
        merge_shards(cfg)
    stats = merge_shards(cfg, force=True)
    assert stats["shards"] == 1


def test_depth_params_change_requires_redo_depth(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu"},
    })
    assert run_pipeline(cfg, ["depth"], resume=False).failed == 0
    from assistlabel.core.store import open_read_store
    store = open_read_store(cfg.dataset.out_dir)
    assert store is not None
    try:
        first = next(iter(store.records.values()))
    finally:
        store.release()
    assert first["tasks"]["depth"]["depth_params_hash"]

    cfg2 = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu", "process_res": 756},
    })
    with pytest.raises(RuntimeError, match="redo-depth"):
        run_pipeline(cfg2, ["depth"], resume=True)
    report = run_pipeline(cfg2, ["depth"], resume=True, redo_tasks=["depth"])
    assert report.failed == 0 and report.processed == 2


def test_effective_decode_workers_scale_and_respect_memory_cap(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ASSISTLABEL_CPU_SHARDS", "1")
    monkeypatch.setattr(runner_mod, "available_cpu_count", lambda: 128)

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth"},
        "detect": {"classes": {"car": "car"}},
    })
    # 1080p-sized images: high-core cap (32 workers on 128 CPUs) wins
    monkeypatch.setattr(runner_mod, "image_dimensions", lambda p: (1080, 1920))
    assert _effective_depth_prefetch(cfg.depth, True, [tmp_path / "x.png"]) == (32, 32)
    assert _effective_detect_prefetch(cfg.detect, [tmp_path / "x.png"]) == (2, 32)

    # 8K images (~100MB RGB): 512MB budget caps worker count
    monkeypatch.setattr(runner_mod, "image_dimensions", lambda p: (4320, 7680))
    _prefetch, d_workers = _effective_depth_prefetch(
        cfg.depth, True, [tmp_path / "x.png"]
    )
    assert d_workers == 5  # 512MB // 99.5MB
    assert _effective_detect_prefetch(cfg.detect, [tmp_path / "x.png"]) == (2, 3)

    # explicit config always wins
    cfg.detect.prefetch = 5
    cfg.detect.prefetch_workers = 3
    assert _effective_detect_prefetch(cfg.detect, [tmp_path / "x.png"]) == (5, 3)


def test_da3_preprocessed_batch_stays_uint8_and_normalizes():
    torch = pytest.importorskip("torch")
    from assistlabel.engines.depth_anything3 import DepthAnything3Engine

    engine = DepthAnything3Engine("x")
    engine._torch = torch
    arr_a = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    arr_b = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)[::-1].copy()
    items = [
        (torch.from_numpy(arr_a).permute(2, 0, 1), (4, 6)),
        (torch.from_numpy(arr_b).permute(2, 0, 1), (4, 6)),
    ]
    batch, sizes = engine._assemble_preprocessed_batch(items)
    assert batch.dtype == torch.uint8
    assert tuple(batch.shape) == (2, 3, 4, 6)
    assert sizes == [(4, 6), (4, 6)]

    # Simulate model._prepare_model_inputs' on-device fp32 tensor shape
    # (1, B, 3, H, W); normalization must match the CPU reference arithmetic.
    imgs = batch.unsqueeze(0).float().clone()
    out = engine._normalize_inputs(imgs)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)
    ref = batch.unsqueeze(0).float().div_(255.0).sub_(mean).div_(std)
    assert torch.allclose(out, ref, atol=1e-6)


def test_detect_batch_one_uses_prepared_prefetch(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu", "image_batch": 1,
            "prefetch": 2, "prefetch_workers": 1,
            "classes": {"car": "car"},
        },
    })

    class _PrepEngine(MockDetectEngine):
        def __init__(self):
            super().__init__()
            self.prepared_calls = []
            self.prepared_infer = 0

        def prepare_images(self, rgbs):
            self.prepared_calls.append(len(rgbs))
            return {"pixel_values": np.zeros((len(rgbs), 3, 4, 4), np.float32)}

        def infer_many_prepared(self, prepared, prompts, **kwargs):
            self.prepared_infer += 1
            n = int(prepared["pixel_values"].shape[0])
            return [
                MockDetectEngine.infer(
                    self, np.zeros((4, 4, 3), np.uint8), prompts=prompts, **kwargs
                )
                for _ in range(n)
            ]

    images = scan_images(raw)
    engine = _PrepEngine()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=len(images))
        failed = _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert failed == 0 and report.processed == 2
    assert engine.prepared_calls == [1, 1]
    assert engine.prepared_infer == 2
    for im in images:
        assert manifest.is_done(str(im), "detect")

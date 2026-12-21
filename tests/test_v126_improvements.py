"""Regression tests for the v1.26 inference/IO/runtime improvements.

- optional SAM3 cv2 fast preprocessing path
- detect prepared-batch OOM splits into sub-batches without reading sources
- cropped mask D2H accepts strided ROI views directly
- depth input pre-scheduling by processed-shape bucket (largest first)
- hub: parallel file downloads, retries, progress, revision, stricter cache
- phase wall throughput stats + status ETA based on wall timing
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from rich.console import Console
from rich.progress import Progress
from typer.testing import CliRunner

from assistlabel import hub
from assistlabel.cli import app
from assistlabel.core.config import load_run_config
from assistlabel.core.engine import Detection
from assistlabel.core.pipeline import Manifest, RunReport
from assistlabel.engines.mock import MockDepthEngine, MockDetectEngine
from assistlabel.engines.sam3 import Sam3Engine
from assistlabel.io.dataset import out_paths, scan_images
from assistlabel.runner import (
    _depth_batch_key_from_size,
    _run_detect_phase,
    _schedule_depth_images,
    run_pipeline,
)


def _write_cfg(tmp_path: Path, data: dict):
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path)


def test_sam3_fast_preprocess_matches_processor_semantics():
    torch = pytest.importorskip("torch")

    class _IP:
        size = SimpleNamespace(height=8, width=8)
        image_mean = (0.5, 0.5, 0.5)
        image_std = (0.5, 0.5, 0.5)
        rescale_factor = 1.0 / 255.0
        do_rescale = True
        do_normalize = True

    class _Proc:
        image_processor = _IP()

        def __call__(self, *args, **kwargs):
            raise AssertionError("fast path must not fall back to the processor")

    engine = Sam3Engine("x", {"fast_preprocess": True})
    engine._torch = torch
    engine._processor = _Proc()
    engine.device = "cpu"
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    prepared = engine.prepare_images([img])
    pv = prepared["pixel_values"]
    assert tuple(pv.shape) == (1, 3, 8, 8)
    assert prepared["original_sizes"].tolist() == [[4, 6]]
    resized = cv2.resize(img, (8, 8), interpolation=cv2.INTER_LINEAR)
    expected = (
        torch.from_numpy(resized).permute(2, 0, 1).float()
        .sub(127.5).div(127.5)
    )
    assert torch.allclose(pv[0], expected, atol=1e-6)


def test_sam3_fast_preprocess_falls_back_to_processor():
    torch = pytest.importorskip("torch")

    class _BadIP:
        size = {"height": None, "width": None}  # unsupported -> fast path fails

    class _Processor:
        image_processor = _BadIP()

        def __call__(self, images=None, return_tensors=None):
            return {
                "pixel_values": torch.zeros((len(images), 3, 2, 2)),
                "original_sizes": torch.tensor([[1, 1]] * len(images)),
            }

    engine = Sam3Engine("x", {"fast_preprocess": True})
    engine._torch = torch
    engine._processor = _Processor()
    engine.device = "cpu"
    img = np.zeros((4, 4, 3), np.uint8)
    prepared = engine.prepare_images([img])
    assert tuple(prepared["pixel_values"].shape) == (1, 3, 2, 2)


def test_detect_prepared_oom_splits_without_reloading_source(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu", "image_batch": 2,
            "prefetch": 2, "prefetch_workers": 1,
            "classes": {"car": "car"},
        },
    })

    class _OOMOnce(MockDetectEngine):
        def __init__(self):
            super().__init__()
            self.prepared_calls = []
            self.infer_calls = []

        def prepare_images(self, rgbs):
            self.prepared_calls.append(len(rgbs))
            return {"pixel_values": np.zeros((len(rgbs), 3, 2, 2), np.float32)}

        def infer_many_prepared(self, prepared, prompts, **kwargs):
            n = int(prepared["pixel_values"].shape[0])
            self.infer_calls.append(n)
            if n > 1:
                raise RuntimeError("CUDA out of memory")
            mask = np.zeros((20, 24), bool)
            mask[2:6, 2:6] = True
            return [[
                Detection(
                    label=prompts[0], score=0.9, box=(2, 2, 6, 6), mask=mask,
                )
            ]]

        def infer(self, *args, **kwargs):
            raise AssertionError("source image must not be reloaded")

    images = scan_images(raw)
    engine = _OOMOnce()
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
    assert engine.prepared_calls == [2]
    assert engine.infer_calls == [2, 1, 1]
    for im in images:
        assert manifest.is_done(str(im), "detect")


def test_cropped_mask_d2h_accepts_strided_roi():
    torch = pytest.importorskip("torch")
    engine = Sam3Engine("x")
    engine._torch = torch
    engine.device = "cpu"
    full = torch.zeros((1, 10, 12), dtype=torch.bool)
    full[0, 2:7, 3:9] = True
    roi = full[0, 2:7, 3:9]
    assert not roi.is_contiguous()
    out = engine._cropped_gpu_masks_to_cpu([(roi, (3, 2, 9, 7))])
    mask, bbox = out[0]
    assert bbox == (3, 2, 9, 7)
    assert mask.shape == (5, 6) and bool(mask.all())


def test_schedule_depth_images_groups_buckets_largest_first(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    paths = []
    # two shapes, different compressed sizes within each shape
    for i, (h, w) in enumerate([(30, 40), (40, 30), (30, 40), (40, 30)]):
        p = raw / f"img{i}.png"
        if i % 2 == 0:
            img = np.zeros((h, w, 3), np.uint8)  # small PNG
        else:
            img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)  # larger PNG
        cv2.imwrite(str(p), img)
        paths.append(p)

    class _Engine:
        def batch_key_size(self, h, w):
            return (h, w)

    ordered = _schedule_depth_images(paths, _Engine())
    assert set(ordered) == set(paths)
    # buckets are contiguous; within a bucket larger source files come first
    groups: list[tuple[tuple[int, int], list[Path]]] = []
    for p in ordered:
        wh = cv2.imread(str(p)).shape[:2]
        if not groups or groups[-1][0] != wh:
            groups.append((wh, [p]))
        else:
            groups[-1][1].append(p)
    assert len(groups) == 2
    for _wh, items in groups:
        sizes = [p.stat().st_size for p in items]
        assert sizes == sorted(sizes, reverse=True)
    # fallback key from header without engine support
    assert _depth_batch_key_from_size(SimpleNamespace(), 10, 20) == (10, 20)


def test_hub_parallel_download_retries_progress_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(hub, "has_modelscope", lambda: True)
    attempts: dict[str, int] = {}
    seen_revisions = []

    def fake_ms(rid, fn, rev=None):
        seen_revisions.append(rev)
        attempts[fn] = attempts.get(fn, 0) + 1
        if fn == "model.safetensors" and attempts[fn] == 1:
            raise ConnectionError("transient")
        return f"/cache/{fn}"

    monkeypatch.setattr(hub, "_ms_file", fake_ms)
    seen: list[str] = []
    path = hub.resolve_model_dir_files(
        "org/model", "", ["config.json", "model.safetensors"],
        source="modelscope", revision="rev1", progress=seen.append,
    )
    assert path == "/cache"
    assert set(seen) == {"config.json", "model.safetensors"}
    assert attempts["model.safetensors"] == 2
    assert set(seen_revisions) == {"rev1"}


def test_hub_cache_rejects_empty_files_and_reads_legacy_layout(tmp_path, monkeypatch):
    cache = tmp_path / "ms"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    snap = cache / "hub" / "org" / "model"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"")
    assert hub._find_cached_files(
        "modelscope", "org/model", ["config.json", "model.safetensors"]
    ) is None
    (snap / "model.safetensors").write_bytes(b"x")
    assert hub._find_cached_files(
        "modelscope", "org/model", ["config.json", "model.safetensors"]
    ) == str(snap)


def test_run_stats_recorded_and_status_uses_wall_rate(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg = _write_cfg(tmp_path, {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    })
    from assistlabel.core.store import RunStore, store_path

    assert run_pipeline(cfg, ["depth", "detect"], resume=False).failed == 0
    store = RunStore(store_path(cfg.dataset.out_dir))
    try:
        stats = {"tasks": store.read_phase_stats()}
    finally:
        store.release()
    for task in ("depth", "detect"):
        assert stats["tasks"][task]["processed"] == 2
        assert stats["tasks"][task]["seconds"] > 0

    # Simulate a slow wall-clock phase and one pending image.
    store = RunStore(store_path(cfg.dataset.out_dir))
    try:
        store.record_phase_stats("depth", 2, 20.0)
    finally:
        store.release()
    cv2.imwrite(str(raw / "img2.png"), np.zeros((20, 24, 3), np.uint8))
    res = CliRunner().invoke(app, ["status", "-c", str(tmp_path / "run.yaml"), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    row = next(r for r in payload["tasks"] if r["task"] == "depth")
    assert row["wall_seconds"] == 10.0
    assert row["pending"] == 1
    assert row["eta"] == "10s"

"""Precision-preserving vs opt-in acceleration + multi-GPU pipeline tests."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from assistlabel import runner as R
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.params import _detect_params_hash
from assistlabel.engines.sam3 import Sam3Engine


def _cfg(tmp_path: Path, **detect_overrides) -> RunConfig:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    detect = {"classes": {"car": "car"}}
    detect.update(detect_overrides)
    return RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "detect": detect,
    })


def test_detect_input_size_is_optional_and_hashed(tmp_path):
    default = _cfg(tmp_path)
    assert default.detect.input_size is None
    assert default.detect.half is False
    assert default.detect.fast_preprocess is False
    # Default auto compile: enabled automatically when enough images.
    assert default.detect.compile == "auto"
    # DA3 compile has no steady speedup + adds compile startup: default off.
    assert default.depth.compile is False

    sized = _cfg(tmp_path, input_size=896)
    assert sized.detect.input_size == 896
    base_hash = _detect_params_hash(default)
    assert _detect_params_hash(sized) != base_hash
    assert _detect_params_hash(_cfg(tmp_path, fast_preprocess=True)) != base_hash
    assert _detect_params_hash(_cfg(tmp_path, half=True)) != base_hash

    # Acceleration params reach the detect engine only when explicitly set.
    assert "input_size" not in R._detect_extra_params(default)
    assert R._detect_extra_params(sized)["input_size"] == 896

    with pytest.raises(Exception, match="input_size"):
        _cfg(tmp_path, input_size=64)


def test_decode_group_overlap_only_when_multiple_groups(tmp_path):
    assert R._decode_groups_per_call(8, 5, 5, 64) == 1
    assert R._decode_groups_per_call(8, 22, 22, 64) == 4
    assert R._decode_groups_per_call(16, 5, 5, 64) == 2

    cfg = _cfg(tmp_path)
    cfg.detect.classes = {f"c{i}": f"c{i}" for i in range(5)}

    def engine(free_gb):
        cuda = SimpleNamespace(
            get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(80 * 1024 ** 3)
            ),
            mem_get_info=lambda dev: (
                int(free_gb * 1024 ** 3), int(80 * 1024 ** 3)
            ),
        )
        return SimpleNamespace(
            _torch=SimpleNamespace(cuda=cuda), device="cuda",
            params={"prompt_batch": 8},
        )

    e = engine(60)
    R._auto_detect_batching(cfg, e, 5)
    assert e.params["decode_batch"] == 64
    assert e.params["stream_overlap"] is False  # single group: overlap useless

    many = _cfg(tmp_path)
    many.detect.classes = {f"c{i}": f"c{i}" for i in range(22)}
    e22 = engine(60)
    R._auto_detect_batching(many, e22, 22)
    assert e22.params["stream_overlap"] is True

    forced = _cfg(tmp_path, stream_overlap=True)
    ef = engine(60)
    R._auto_detect_batching(forced, ef, 5)
    assert ef.params["stream_overlap"] is True


def test_sam3_configure_input_size_updates_grid_and_validates():
    torch = pytest.importorskip("torch")
    eng = Sam3Engine(params={"input_size": 896})
    global_layer = SimpleNamespace(
        window_size=0, position_ids=torch.zeros((5184, 2), dtype=torch.float32)
    )
    window_layer = SimpleNamespace(
        window_size=24, position_ids=torch.zeros((576, 2), dtype=torch.float32)
    )
    backbone_cfg = SimpleNamespace(patch_size=14, window_size=24, image_size=1008)
    eng._torch = torch
    eng.device = "cpu"
    eng._processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 1008, "width": 1008})
    )
    eng._model = SimpleNamespace(
        vision_encoder=SimpleNamespace(
            backbone=SimpleNamespace(
                config=backbone_cfg,
                layers=[global_layer, window_layer],
            )
        )
    )
    eng._configure_input_size(None)
    assert eng._processor.image_processor.size["height"] == 1008

    eng._configure_input_size(896)
    assert eng._processor.image_processor.size == {"height": 896, "width": 896}
    assert tuple(global_layer.position_ids.shape) == (64 * 64, 2)
    assert float(global_layer.position_ids[-1, 0]) == pytest.approx(63 * 24 / 64)
    assert tuple(window_layer.position_ids.shape) == (576, 2)

    with pytest.raises(Exception, match="multiple"):
        eng._configure_input_size(1000)


class _PreparedDetectEngine:
    """Minimal detect engine instrumenting prepare_images thread usage."""

    def __init__(self):
        self.params: dict = {}
        self.device = "cpu"
        self.prepare_threads: list[str] = []
        self.prepare_calls = 0
        self.infer_calls = 0

    def validate_prompts(self, prompts):
        return None

    def prepare_images(self, rgbs):
        self.prepare_threads.append(threading.current_thread().name)
        self.prepare_calls += 1
        return {"pixel_values": np.zeros((len(rgbs), 1))}

    def infer_many_prepared(self, prepared, prompts, **kwargs):
        self.infer_calls += 1
        n = int(prepared["pixel_values"].shape[0])
        return [[] for _ in range(n)]


def test_dynamic_worker_prepares_detect_in_producer_thread(
    tmp_path, monkeypatch
):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(
            str(raw / f"img{i}.png"),
            np.zeros((16, 20, 3), np.uint8),
        )
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    fake = _PreparedDetectEngine()
    monkeypatch.setattr(R, "_load_task_engine", lambda *a, **k: fake)
    info = R.initialize_dynamic_run(cfg, ["detect"], resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, ["detect"], "prep-worker")
        R.finalize_dynamic_run(
            cfg, store, tasks=["detect"], total_items=info["total_items"],
            skipped=0, elapsed=0.1,
        )
    finally:
        try:
            store.release()
        except Exception:
            pass
    assert fake.prepare_calls == fake.infer_calls
    assert fake.prepare_calls >= 1
    # Preparation happens in the producer (claim/decode) thread, overlapping
    # the previous batch's GPU inference, not synchronously in the consumer.
    assert all(
        name.startswith("assistlabel-fused-claim-")
        for name in fake.prepare_threads
    )


class _AsyncDetectEngine:
    """Fake engine exposing the async batch API to test pipeline ordering."""

    def __init__(self):
        self.params: dict = {}
        self.device = "cuda"
        self.events: list[tuple[str, int]] = []

    def prepare_images(self, rgbs):
        return {"pixel_values": np.zeros((len(rgbs), 1))}

    def start_many_prepared(self, prepared, prompts, **kwargs):
        idx = sum(1 for kind, _ in self.events if kind == "start")
        self.events.append(("start", idx))
        return {"idx": idx, "n": int(prepared["pixel_values"].shape[0])}

    def finish_many_prepared(self, job):
        self.events.append(("finish", job["idx"]))
        return [[] for _ in range(job["n"])], 10.0

    def infer_many_prepared(self, prepared, prompts, **kwargs):
        n = int(prepared["pixel_values"].shape[0])
        return [[] for _ in range(n)]

    def unload(self):
        pass


def test_phased_detect_starts_next_batch_before_finishing_previous(
    tmp_path, monkeypatch
):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((12, 16, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "image_batch": 2, "classes": {"car": "car"},
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    fake = _AsyncDetectEngine()
    monkeypatch.setattr(R, "_load_engine", lambda *a, **k: fake)
    report = R.run_pipeline(cfg, ["detect"], resume=False)
    assert report.processed == 4 and report.failed == 0
    # Two batches: batch 1's GPU work is started before batch 0's postprocess
    # (finish), so postprocess overlaps the next GPU forward.
    assert fake.events == [
        ("start", 0), ("start", 1), ("finish", 0), ("finish", 1)
    ]


def test_compile_auto_adaptive_cache_thresholds_and_marker(tmp_path, monkeypatch):
    from assistlabel.core.engine import (
        compile_cache_ready, mark_compile_ready,
    )

    monkeypatch.delenv("ASSISTLABEL_COMPILE", raising=False)
    monkeypatch.delenv("ASSISTLABEL_COMPILE_AUTO_MIN_DETECT", raising=False)
    # Warm-cache break-even ~650 images; cold-cache break-even ~2800.
    assert R.resolve_compile_param("auto", "detect", 649, cache_ready=True) is False
    assert R.resolve_compile_param("auto", "detect", 650, cache_ready=True) is True
    assert R.resolve_compile_param("auto", "detect", 2799, cache_ready=False) is False
    assert R.resolve_compile_param("auto", "detect", 2800, cache_ready=False) is True
    # Explicit env overrides win over adaptive cache selection.
    monkeypatch.setenv("ASSISTLABEL_COMPILE_AUTO_MIN_DETECT", "7")
    assert R.resolve_compile_param("auto", "detect", 7, cache_ready=False) is True
    monkeypatch.delenv("ASSISTLABEL_COMPILE_AUTO_MIN_DETECT")
    monkeypatch.setenv("ASSISTLABEL_COMPILE", "1")
    assert R.resolve_compile_param("auto", "detect", 1, cache_ready=False) is True
    monkeypatch.setenv("ASSISTLABEL_COMPILE", "0")
    assert R.resolve_compile_param("auto", "detect", 99999, cache_ready=True) is False

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "ind"))
    assert compile_cache_ready("detect") is False
    mark_compile_ready("detect")
    assert compile_cache_ready("detect") is True


def test_sam3_compile_ready_marker_written_after_both_graphs_compile(
    tmp_path, monkeypatch
):
    from assistlabel.core.engine import compile_cache_ready
    from assistlabel.engines.sam3 import (
        _ShapeBucketCompiledCall, _ShapeBucketCompiledModel,
    )

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache"))
    eng = Sam3Engine()
    eng._compile_requested = True
    eng._vision_features = _ShapeBucketCompiledCall(
        lambda **k: None, lambda f, **k: f
    )
    eng._model = _ShapeBucketCompiledModel(
        SimpleNamespace(), lambda f, **k: f
    )
    eng._mark_compile_ready_if_compiled()
    assert compile_cache_ready("detect") is False
    eng._vision_features._compiled = object()
    eng._model._compiled = object()
    eng._mark_compile_ready_if_compiled()
    assert compile_cache_ready("detect") is True


def test_depth_default_is_full_fp32_and_hashed(tmp_path):
    from assistlabel.core.params import _depth_params_hash

    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    base_dict = {
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth"},
    }
    default = RunConfig.model_validate(base_dict)
    assert default.depth.autocast is False
    assert default.depth.tf32 is True  # balanced default: fp32 + TF32
    params = R._depth_extra_params(default)
    assert params["autocast"] is False and params["tf32"] is True

    base_hash = _depth_params_hash(default)
    ac = RunConfig.model_validate({
        **base_dict,
        "depth": {"model": "mock-depth", "autocast": True},
    })
    strict_fp32 = RunConfig.model_validate({
        **base_dict,
        "depth": {"model": "mock-depth", "tf32": False},
    })
    assert _depth_params_hash(ac) != base_hash
    assert _depth_params_hash(strict_fp32) != base_hash


def test_depth_fusion_config_hash_and_extras(tmp_path):
    from assistlabel.core.params import _depth_params_hash

    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    base_dict = {
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth"},
    }
    default = RunConfig.model_validate(base_dict)
    assert default.depth.fusion is False
    assert default.depth.mono_model == "da3-mono-L"
    assert R._depth_extra_params(default)["fusion"] is False
    assert "mono_model" in R._depth_extra_params(default)

    fused = RunConfig.model_validate({
        **base_dict,
        "depth": {"model": "mock-depth", "fusion": True},
    })
    assert _depth_params_hash(fused) != _depth_params_hash(default)
    extras = R._depth_extra_params(fused)
    assert extras["fusion"] is True and extras["mono_model"] == "da3-mono-L"


def test_metric_mono_robust_affine_fusion_math():
    torch = pytest.importorskip("torch")
    from assistlabel.engines.depth_anything3 import _fuse_metric_mono_depth

    torch.manual_seed(0)
    true = torch.linspace(1.0, 20.0, 64).reshape(1, 8, 8)
    mono = 2.0 * true + 3.0
    metric = true + 0.05 * torch.randn_like(true)
    metric[0, 0, 0] = 0.0          # invalid metric -> invalid fused
    mono[0, 0, 1] = -1.0           # invalid mono -> invalid fused
    metric[0, 1, :] = 100.0        # outliers must not skew the robust fit
    fused = _fuse_metric_mono_depth(metric, mono, torch)
    assert fused.shape == true.shape
    assert float(fused[0, 0, 0]) == 0.0 and float(fused[0, 0, 1]) == 0.0
    # Fused detail stays on the metric scale despite the outlier row.
    err = float((fused[0, 2:, 1:] - true[0, 2:, 1:]).abs().mean())
    assert err < 0.05
    assert float(fused[0, 4, 4]) == pytest.approx(float(true[0, 4, 4]), rel=0.02)


def test_depth_write_workers_low_res_and_async_marks(tmp_path):
    from assistlabel.runner import _effective_write_workers
    from assistlabel.core.config import DepthCfg

    cfg = DepthCfg()
    cpu = R._cpu_budget(1.0)
    # 1080p-class images use a small writer pool to avoid GIL/CPU contention.
    assert _effective_write_workers(cfg, avg_pixels=1920 * 1080) == max(
        2, min(8, R.max_auto_workers(cpu), cpu // 2)
    )
    # 4K keeps the high-core fan-out.
    assert _effective_write_workers(cfg, avg_pixels=3840 * 2160) == max(
        2, min(R.max_auto_workers(cpu), cpu // 2)
    )

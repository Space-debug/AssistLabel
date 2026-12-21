"""Regression tests for the v1.27 parallelism/compiler/QA improvements.

- parallel_tasks: auto policy + free-VRAM-aware batch sizing
- torch.compile config override + persistent inductor cache dir
- optional orjson compact serializer fallback
- verify annotation structure/geometry + depth sentinel checks
- models check weight-cache status
- viz --skip-empty
- run banner/effective batch logging
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from assistlabel import runner as runner_mod
from assistlabel.cli import app
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.engine import compile_setting, configure_compile_cache
from assistlabel.io.annotations import (
    _compact_dumps,
    coco_empty_store,
    coco_save,
    coco_upsert_image,
)
from assistlabel.io.dataset import out_paths, scan_images
from assistlabel.io.depth_io import save_depth_png
from assistlabel.runner import (
    _auto_image_batch,
    _auto_parallel_allowed,
    _effective_depth_batch_size,
    _log_effective_phase,
    _parallel_memory_decision,
    build_viz,
    run_pipeline,
)
from assistlabel.verify import verify_outputs


def _cfg(tmp_path: Path, **overrides) -> RunConfig:
    data = {
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }
    data.update(overrides)
    return RunConfig.model_validate(data)


def test_parallel_tasks_config_accepts_bool_and_auto():
    cfg = _cfg(Path("/tmp"))
    assert cfg.parallel_tasks == "auto"
    assert _cfg(Path("/tmp"), parallel_tasks=True).parallel_tasks is True
    assert _cfg(Path("/tmp"), parallel_tasks=False).parallel_tasks is False
    assert _cfg(Path("/tmp"), parallel_tasks="auto").parallel_tasks == "auto"
    assert _cfg(Path("/tmp"), parallel_tasks="yes").parallel_tasks is True
    with pytest.raises(Exception, match="parallel_tasks"):
        _cfg(Path("/tmp"), parallel_tasks="sometimes")


def test_parallel_auto_memory_policy_and_cpu_disable(tmp_path):
    assert _parallel_memory_decision(80, 70, 80, 70, same_device=True) is True
    assert _parallel_memory_decision(24, 12, 24, 12, same_device=True) is False
    assert _parallel_memory_decision(20, 18, 20, 18, same_device=True) is False
    assert _parallel_memory_decision(24, 16, 24, 16, same_device=False) is True
    assert _parallel_memory_decision(16, 8, 16, 8, same_device=False) is True
    assert _parallel_memory_decision(16, 6, 16, 8, same_device=False) is False

    images = [tmp_path / "a.png"]
    pending = {"depth": images, "detect": images}
    cfg = _cfg(tmp_path)
    # CPU/mock config never enables auto concurrency
    assert _auto_parallel_allowed(cfg, ["depth", "detect"], pending) is False
    # fuse_depth disables bridge even with plenty of VRAM
    cfg_gpu = _cfg(tmp_path, parallel_tasks="auto")
    cfg_gpu.depth.device = "cuda"
    cfg_gpu.detect.device = "cuda"
    cfg_gpu.detect.fuse_depth = True
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        current_device=lambda: 0,
        get_device_properties=lambda dev: SimpleNamespace(
            total_memory=int(80 * 1024 ** 3)
        ),
        mem_get_info=lambda dev: (int(70 * 1024 ** 3), int(80 * 1024 ** 3)),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda)
    old = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        assert _auto_parallel_allowed(cfg_gpu, ["depth", "detect"], pending) is False
        cfg_gpu.detect.fuse_depth = False
        assert _auto_parallel_allowed(cfg_gpu, ["depth", "detect"], pending) is True
        fake_cuda.mem_get_info = lambda dev: (
            int(10 * 1024 ** 3), int(80 * 1024 ** 3)
        )
        assert _auto_parallel_allowed(cfg_gpu, ["depth", "detect"], pending) is False
    finally:
        if old is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = old


def test_free_vram_lowers_auto_batches(tmp_path):
    def engine(total_gb, free_gb):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                get_device_properties=lambda dev: SimpleNamespace(
                    total_memory=int(total_gb * 1024 ** 3)
                ),
                mem_get_info=lambda dev: (
                    int(free_gb * 1024 ** 3), int(total_gb * 1024 ** 3)
                ),
            )
        )
        return SimpleNamespace(_torch=fake_torch, device="cuda")

    cfg = _cfg(tmp_path)
    # depth auto batch: total 24GB would pick 8, but free 10GB picks 4
    assert _effective_depth_batch_size(cfg.depth, engine(24, 24), True) == 8
    assert _effective_depth_batch_size(cfg.depth, engine(24, 10), True) == 4
    # detect image_batch: total 80GB -> 8, free 10GB -> 1 (parallel-safe)
    assert _auto_image_batch(cfg, engine(80, 80)) == 8
    assert _auto_image_batch(cfg, engine(80, 10)) == 1
    # cuda:N device strings also work
    e = engine(80, 70)
    e.device = "cuda:0"
    assert _auto_image_batch(cfg, e) == 8


def test_compile_setting_and_persistent_cache(tmp_path, monkeypatch):
    assert compile_setting({}, True) is True
    assert compile_setting({"compile": False}, True) is False
    assert compile_setting({"compile": True}, False) is True
    assert compile_setting(None, False) is False

    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    try:
        path = configure_compile_cache()
        expected = tmp_path / ".cache" / "assistlabel" / "torchinductor"
        assert path == str(expected) and expected.is_dir()
        assert os.environ.get("TORCHINDUCTOR_CACHE_DIR") == str(expected)
    finally:
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "custom"))
    assert configure_compile_cache() == str(tmp_path / "custom")


def test_load_engine_reloads_on_compile_flag_change(monkeypatch):
    from assistlabel.core.engine import BaseEngine
    from assistlabel.core.registry import ModelRegistry

    class _Dummy(BaseEngine):
        name = "dummy"

        def __init__(self, hf_id, params=None):
            self.hf_id = hf_id
            self.params = dict(params or {})
            self.calls = 0
            self._model = None
            self._loaded_sig = None

        def load(self, device="cuda", half=False, source="auto"):
            self.calls += 1
            self._model = object()

        def infer(self, image_rgb, **params):
            return {}

        def unload(self):
            self._model = None

    dummy = _Dummy("", {})
    monkeypatch.setattr(runner_mod, "_ENGINE_CACHE", {("mock_detect", "", ""): dummy})
    registry = ModelRegistry.load()
    runner_mod._load_engine(
        None, registry, "mock-detect", "cpu", False, "auto",
        extra_params={"compile": True},
    )
    runner_mod._load_engine(
        None, registry, "mock-detect", "cpu", False, "auto",
        extra_params={"compile": True},
    )
    assert dummy.calls == 1
    runner_mod._load_engine(
        None, registry, "mock-detect", "cpu", False, "auto",
        extra_params={"compile": False},
    )
    assert dummy.calls == 2


def test_compact_dumps_uses_optional_orjson_and_falls_back(monkeypatch):
    import assistlabel.io.annotations as ann

    assert json.loads(_compact_dumps({"a": 1, "b": [1.5]})) == {
        "a": 1, "b": [1.5],
    }
    monkeypatch.setattr(ann, "_orjson", SimpleNamespace(
        dumps=lambda obj: b'{"fast":true}'
    ))
    assert _compact_dumps({"slow": 1}) == '{"fast":true}'
    # unsupported TypeError -> stdlib fallback
    def boom(obj):
        raise TypeError("unsupported")

    monkeypatch.setattr(ann, "_orjson", SimpleNamespace(dumps=boom))
    assert json.loads(_compact_dumps({"slow": 1})) == {"slow": 1}


def test_verify_catches_malformed_annotations_and_suspicious_depth(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((24, 32, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    assert run_pipeline(cfg, ["depth", "detect"], resume=False).failed == 0
    assert verify_outputs(cfg) == []

    from assistlabel.core.store import RunStore, store_path
    from assistlabel.io.dataset import relative_image_name

    store = RunStore(store_path(cfg.dataset.out_dir))
    try:
        rel = relative_image_name(str(scan_images(raw)[0]), cfg.dataset.image_dir)
        frag = store.get_annotation(rel)
        bad = frag["annotations"][0]
        bad["category_id"] = 999
        bad["bbox"] = [0, 0, 0, 5]
        bad["segmentation"] = {"bad": 1}
        store.put_annotation(frag)
    finally:
        store.release()

    image = scan_images(raw)[0]
    depth_path = out_paths(cfg.dataset.out_dir, image, cfg.dataset.image_dir)["depth_png"]
    sparse = np.zeros((24, 32), dtype=np.float32)
    sparse[0, 0] = 5.0  # >95% invalid -> suspicious
    save_depth_png(sparse, depth_path)

    issues = verify_outputs(cfg)
    detect_invalid = [i for i in issues if i.task == "detect" and i.kind == "invalid"]
    depth_suspicious = [
        i for i in issues if i.task == "depth" and i.kind == "suspicious"
    ]
    assert detect_invalid and "category_id" in detect_invalid[0].detail
    assert depth_suspicious


def test_models_check_reports_weights_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["models", "check"])
    assert res.exit_code == 0, res.output
    assert "Weights cache" in res.output
    assert "Default models" in res.output


def test_viz_skip_empty_and_cli_option(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(raw / name), np.zeros((20, 24, 3), np.uint8))
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.png", 24, 20)
    iid_b = coco_upsert_image(coco, "b.png", 24, 20)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [[1.0, 1.0, 10.0, 1.0, 10.0, 10.0, 1.0, 10.0]],
        "bbox": [1.0, 1.0, 9.0, 9.0], "area": 81.0,
        "iscrowd": 0, "score": 0.9,
    })
    cfg = _cfg(tmp_path, tasks=["detect"], depth={},
               detect={"model": "mock-detect", "device": "cpu",
                       "classes": {"car": "car"}})
    cfg.dataset.out_dir.mkdir(parents=True, exist_ok=True)
    coco_save(coco, cfg.dataset.out_dir / "annotations.json")
    counts = build_viz(cfg, ["semantic", "detect"], skip_empty=True)
    assert counts["semantic"] == 1 and counts["detect"] == 1
    assert sorted(p.name for p in (cfg.dataset.out_dir / "semantic_viz").glob("*")) == ["a.jpg"]
    assert sorted(p.name for p in (cfg.dataset.out_dir / "detect_viz").glob("*")) == ["a.jpg"]
    res = CliRunner().invoke(app, ["help", "viz"])
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.output)
    assert res.exit_code == 0 and "--skip-empty" in plain


def test_run_banner_shows_auto_and_effective_batches(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    buf = io.StringIO()
    fake_console = Console(file=buf)
    monkeypatch.setattr(runner_mod, "console", fake_console)
    assert run_pipeline(cfg, ["depth", "detect"], resume=False).failed == 0
    out = buf.getvalue()
    assert "depth batch:" in out and "auto" in out
    assert "effective:" in out and "depth(batch=" in out

"""Regression tests for CPU affinity/caps, compile auto, deep digest and download resume."""

from __future__ import annotations

import pytest

from assistlabel.core import resources
from assistlabel.core.config import RunConfig


def test_available_cpu_count_affinity_and_cgroup(monkeypatch):
    monkeypatch.setattr(
        resources.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False
    )
    monkeypatch.setattr(resources, "_cgroup_cpu_limit", lambda: 3)
    assert resources.available_cpu_count() == 3
    monkeypatch.setattr(resources, "_cgroup_cpu_limit", lambda: None)
    assert resources.available_cpu_count() == 8
    monkeypatch.delenv("ASSISTLABEL_MAX_WORKERS", raising=False)
    assert resources.max_auto_workers(8) == 16
    assert resources.max_auto_workers(128) == 32
    monkeypatch.setenv("ASSISTLABEL_MAX_WORKERS", "40")
    assert resources.max_auto_workers(8) == 40
    monkeypatch.setenv("ASSISTLABEL_MAX_WORKERS", "bogus")
    assert resources.max_auto_workers(128) == 32


def test_compile_auto_config_and_thresholds(monkeypatch):
    from assistlabel.runner import compile_auto_min_images, resolve_compile_param

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "compile": "auto"},
        "detect": {
            "model": "mock-detect", "compile": "auto",
            "classes": {"car": "car"},
        },
    })
    assert cfg.depth.compile == "auto"
    assert cfg.detect.compile == "auto"
    assert compile_auto_min_images("depth") == 5000
    assert compile_auto_min_images("detect") == 1000
    assert resolve_compile_param("auto", "detect", 999) is False
    assert resolve_compile_param("auto", "detect", 1000) is True
    assert resolve_compile_param("auto", "depth", 4999) is False
    assert resolve_compile_param("auto", "depth", 5000) is True
    monkeypatch.setenv("ASSISTLABEL_COMPILE_AUTO_MIN_DETECT", "7")
    assert compile_auto_min_images("detect") == 7
    assert resolve_compile_param("auto", "detect", 7) is True
    assert resolve_compile_param(True, "depth", 0) is True
    assert resolve_compile_param(None, "depth", 0) is None
    cfg2 = RunConfig.model_validate({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {"compile": "false"},
        "detect": {"compile": "true", "classes": {"car": "car"}},
    })
    assert cfg2.depth.compile is False
    assert cfg2.detect.compile is True
    with pytest.raises(Exception, match="compile"):
        RunConfig.model_validate({
            "dataset": {"image_dir": "raw", "out_dir": "out"},
            "depth": {"compile": "maybe"},
        })


def test_annotation_signature_canonical_and_ignores_ids():
    from assistlabel.verify import _annotation_signature

    a = {
        "id": 10, "image_id": 2, "category_id": 1,
        "segmentation": {"size": [4, 5], "counts": [0, 3, 17]},
        "bbox": [1, 2, 3, 4], "score": 0.9,
    }
    b = {
        "score": 0.9, "bbox": [1, 2, 3, 4],
        "segmentation": {"counts": [0, 3, 17], "size": [4, 5]},
        "category_id": 1, "image_id": 99, "id": 123,
    }
    assert _annotation_signature(a) == _annotation_signature(b)
    c = dict(a, score=0.91)
    assert _annotation_signature(a) != _annotation_signature(c)
    assert _annotation_signature("not-a-dict") == (0, 0)


def test_load_engine_resolves_compile_auto(monkeypatch):
    import assistlabel.runner as runner
    from assistlabel.core.registry import ModelRegistry
    from assistlabel.runner import _load_engine

    monkeypatch.setenv("ASSISTLABEL_COMPILE_AUTO_MIN_DETECT", "5")
    monkeypatch.setattr(runner, "_ENGINE_CACHE", {})
    engine = _load_engine(
        None, ModelRegistry.load(), "mock-detect", "cpu", False, "auto",
        extra_params={
            "compile": "auto", "prompt_batch": 8,
            "validate_prompts": ["car"],
        },
        announce=False, pending_images=5,
    )
    assert engine.params["compile"] is True
    monkeypatch.setattr(runner, "_ENGINE_CACHE", {})
    engine2 = _load_engine(
        None, ModelRegistry.load(), "mock-detect", "cpu", False, "auto",
        extra_params={
            "compile": "auto", "prompt_batch": 8,
            "validate_prompts": ["car"],
        },
        announce=False, pending_images=4,
    )
    assert engine2.params["compile"] is False


def test_prune_cached_snapshots_dry_run_and_delete(tmp_path, monkeypatch):
    from assistlabel import hub

    cache = tmp_path / "ms"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    repo = cache / "models" / "org--model"
    snaps = []
    for i, name in enumerate(("old", "mid", "new")):
        d = repo / "snapshots" / name
        d.mkdir(parents=True)
        (d / "config.json").write_bytes(b"{}")
        import os
        os.utime(d, (i + 1, i + 1))
        snaps.append(d)
    selected = hub.prune_cached_snapshots(
        hub.SOURCE_MODELSCOPE, "org/model", keep=2, dry_run=True
    )
    assert selected == [str(snaps[0])]
    assert snaps[0].exists()
    removed = hub.prune_cached_snapshots(
        hub.SOURCE_MODELSCOPE, "org/model", keep=2, dry_run=False
    )
    assert removed == [str(snaps[0])]
    assert not snaps[0].exists() and snaps[1].exists() and snaps[2].exists()


def test_models_prune_cli_dry_run(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from assistlabel.cli import app

    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["models", "prune", "--keep", "1"])
    assert res.exit_code == 0, res.output

"""Regression tests for v3.1 single-process fused pipeline + status scaling."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from assistlabel import runner as R
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.store import RunStore, store_path


def _project(tmp_path: Path, *, pipeline: str | None = None, **extra):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for i in range(3):
        cv2.imwrite(
            str(raw / f"img{i}.png"),
            rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
        )
    data = {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "compat_exports": True,
        "tasks": ["depth", "detect"],
        "depth": {
            "model": "mock-depth", "device": "cpu", "batch_size": 2,
            "prefetch_workers": 1, "write_workers": 1,
        },
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "classes": {"car": "car"}, "fuse_depth": True,
            "prefetch_workers": 1, "write_workers": 1,
        },
    }
    if pipeline is not None:
        data["pipeline"] = pipeline
    data.update(extra)
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path), cfg_path


def test_pipeline_config_and_single_process_auto_policy(tmp_path, monkeypatch):
    cfg_auto, _ = _project(tmp_path)
    assert cfg_auto.pipeline == "auto"
    cfg_phased, _ = _project(tmp_path, pipeline="phased")
    assert cfg_phased.pipeline == "phased"
    cfg_fused, _ = _project(tmp_path, pipeline="fused")
    assert cfg_fused.pipeline == "fused"
    with pytest.raises(Exception, match="pipeline"):
        _project(tmp_path, pipeline="sometimes")

    # CPU/mock auto stays on the existing phased path.
    images = sorted((tmp_path / "raw").glob("*.png"))
    pending = {"depth": images, "detect": images}
    assert R._should_use_fused_pipeline(
        cfg_auto, ["depth", "detect"], pending, 1, object()
    ) is False
    store = RunStore(store_path(tmp_path / "policy_out"))
    try:
        assert R._should_use_fused_pipeline(
            cfg_auto, ["depth", "detect"], pending, 1, store
        ) is False
        # Explicit fused forces the fused path (both mock CPU and sqlite).
        assert R._should_use_fused_pipeline(
            cfg_fused, ["depth", "detect"], pending, 1, store
        ) is True
        # Auto with CUDA + enough VRAM chooses fused, unless parallel_tasks is
        # explicitly pinned or pipeline is phased.
        cfg_gpu = cfg_auto.model_copy(deep=True)
        cfg_gpu.depth.device = "cuda"
        cfg_gpu.detect.device = "cuda"
        monkeypatch.setattr(R, "_can_load_both_engines", lambda cfg, tasks: True)
        assert R._should_use_fused_pipeline(
            cfg_gpu, ["depth", "detect"], pending, 1, store
        ) is True
        cfg_gpu.parallel_tasks = True
        assert R._should_use_fused_pipeline(
            cfg_gpu, ["depth", "detect"], pending, 1, store
        ) is False
        cfg_gpu.parallel_tasks = "auto"
        cfg_gpu.pipeline = "phased"
        assert R._should_use_fused_pipeline(
            cfg_gpu, ["depth", "detect"], pending, 1, store
        ) is False
        # Legacy jsonl storage is rejected for explicit fused, ignored by auto.
        cfg_bad = cfg_fused.model_copy(deep=True)
        cfg_bad.storage = "jsonl"
        with pytest.raises(R.EngineError, match="pipeline: fused"):
            R._should_use_fused_pipeline(
                cfg_bad, ["depth", "detect"], pending, 1, store
            )
    finally:
        store.release()


def test_single_process_fused_pipeline_mock_single_decode(tmp_path, monkeypatch):
    cfg, _ = _project(tmp_path, pipeline="fused")
    decoded: list[str] = []
    orig_decode = R._decode_rgb_and_hash

    def spy(path, decode_override=None, png_backend="auto"):
        decoded.append(str(path))
        return orig_decode(path, decode_override, png_backend)

    monkeypatch.setattr(R, "_decode_rgb_and_hash", spy)
    report = R.run_pipeline(cfg, ["depth", "detect"], resume=False, force=True)
    assert report.processed == 6 and report.failed == 0
    assert len(decoded) == 3 and len(set(decoded)) == 3
    out = Path(cfg.dataset.out_dir)
    assert len(list((out / "depth").glob("*.png"))) == 3
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 3 and len(coco["annotations"]) == 3
    assert all("depth_median_m" in a for a in coco["annotations"])
    check = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        assert check.work_status()["total"] == 0  # work items cleaned up
        stats = check.read_phase_stats()
        assert stats["depth"]["processed"] == 3
        assert stats["detect"]["processed"] == 3
    finally:
        check.release()
    from assistlabel.verify import verify_outputs
    assert verify_outputs(cfg) == []


def test_single_process_auto_mock_stays_phased(tmp_path, monkeypatch):
    cfg, _ = _project(tmp_path)

    def fail_fused(*args, **kwargs):
        raise AssertionError("CPU/mock auto must not enter fused path")

    monkeypatch.setattr(R, "_run_single_process_fused", fail_fused)
    report = R.run_pipeline(cfg, ["depth", "detect"], resume=False, force=True)
    assert report.processed == 6 and report.failed == 0


def test_iter_task_rows_keyset_chunks_and_status_aggregation(tmp_path):
    cfg, cfg_path = _project(tmp_path)
    out = Path(cfg.dataset.out_dir)
    store = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        for i in range(3):
            key = str(cfg.dataset.image_dir / f"img{i}.png")
            store.mark(key, "depth", "done", seconds=1.0 + i)
            store.mark(
                key, "detect", "failed" if i == 2 else "done", seconds=0.5,
                error="boom" if i == 2 else None,
            )
        # Stripped image not in the current dataset is ignored by status.
        store.mark("/elsewhere/removed.png", "depth", "done", seconds=99.0)
    finally:
        store.release()
    check = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        rows_chunked = list(check.iter_task_rows(chunk_size=1))
        rows_all = list(check.iter_task_rows(["depth", "detect"], chunk_size=100))
        assert len(rows_chunked) == len(rows_all) == 7  # 3 images x 2 tasks + 1 removed
        assert len(set((r[0], r[1]) for r in rows_chunked)) == 7
        depth_rows = list(check.iter_task_rows(["depth"], chunk_size=2))
        assert len(depth_rows) == 4 and all(r[1] == "depth" for r in depth_rows)
        # Mismatch counts use the same streaming rows and find stale hash data.
        from assistlabel.runner import ontology_mismatch_count
        stale = store_path(tmp_path / "stale")
        stale_store = RunStore(stale, lock=False, migrate_legacy=False)
        try:
            stale_store.mark(
                str(cfg.dataset.image_dir / "img0.png"), "detect", "done",
                ontology_hash="old-hash", detect_params_hash="old-params",
                seconds=0.1,
            )
            assert ontology_mismatch_count(cfg, stale_store) == 1
        finally:
            stale_store.release()
    finally:
        check.release()

    from typer.testing import CliRunner
    from assistlabel.cli import app
    res = CliRunner().invoke(
        app, ["status", "-c", str(cfg_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    by_task = {row["task"]: row for row in payload["tasks"]}
    assert by_task["depth"]["done"] == 3
    assert by_task["depth"]["pending"] == 0
    assert by_task["detect"]["done"] == 2
    assert by_task["detect"]["failed"] == 1
    assert by_task["detect"]["pending"] == 0
    assert payload["failures"] and payload["failures"][0]["error"] == "boom"

"""v2 architecture tests: SQLite/WAL state store + unified scheduler."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.pipeline import Manifest
from assistlabel.core.scheduler import UnifiedScheduler, build_work_plan
from assistlabel.core.store import RunStore, StoreLockedError, store_path
from assistlabel.io.annotations import fragment_store_path
from assistlabel.io.dataset import out_paths, scan_images
from assistlabel.runner import run_pipeline
from assistlabel.verify import verify_outputs


def _project(tmp_path: Path, **cfg_overrides):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    data = {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "classes": {"car": "car"},
        },
    }
    data.update(cfg_overrides)
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path), cfg_path


def test_sqlite_store_wal_lock_rollback_and_exports(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    db = store_path(out)
    store = RunStore(db, lock=True)
    try:
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        with pytest.raises(StoreLockedError):
            RunStore(db, lock=True)
        store.mark("/x/a.png", "depth", "done", seconds=1.25, depth_width=24)
        frag = {
            "image": {"file_name": "a.png", "width": 24, "height": 20},
            "ontology_hash": "h", "ontology_order_hash": "o",
            "annotations": [{"category_id": 1, "score": 0.9}],
        }
        store.record_detect_result(
            "/x/a.png", frag, {"seconds": 0.5, "n_objects": 1}, None
        )
        assert store.is_done("/x/a.png", "depth")
        assert store.is_done("/x/a.png", "detect")
        rec = store.records["/x/a.png"]
        assert rec["tasks"]["depth"]["depth_width"] == 24
        assert rec["tasks"]["detect"]["n_objects"] == 1
        assert store.annotation_count() == 1
        store.save()
        assert (out / "manifest.jsonl").is_file()
        assert store.export_journal(out / "annotations.jsonl") == 1
    finally:
        store.release()

    # atomic batch rollback: invalid payload leaves no partial rows
    store2 = RunStore(db)
    try:
        bad_frag = {
            "image": {"file_name": "bad.png", "width": 1, "height": 1},
            "annotations": [{"bad": {1, 2}}],
        }
        with pytest.raises(TypeError):
            store2.record_detect_batch([
                ("/x/b.png", bad_frag, {"seconds": 1}, None),
            ])
        assert not store2.is_done("/x/b.png", "detect")
        assert not store2.has_annotation("bad.png")
        assert store2.annotation_count() == 1
    finally:
        store2.release()


def test_v2_sqlite_default_exports_resume_and_scheduler(tmp_path, monkeypatch):
    import assistlabel.runner as runner_mod

    cfg, _ = _project(tmp_path)
    assert cfg.storage == "sqlite"
    calls = []
    orig = runner_mod.UnifiedScheduler.run_parallel_phases

    def spy(self, runners, **kwargs):
        calls.append(sorted(runners))
        return orig(self, runners, **kwargs)

    monkeypatch.setattr(runner_mod.UnifiedScheduler, "run_parallel_phases", spy)
    cfg.parallel_tasks = True
    report = run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0 and report.processed == 4
    assert calls == [["depth", "detect"]]
    out = cfg.dataset.out_dir
    assert store_path(out).is_file()
    assert (out / "manifest.jsonl").is_file()
    assert (out / "annotations.jsonl").is_file()
    assert (out / "annotations.json").is_file()
    assert verify_outputs(cfg) == []
    assert verify_outputs(cfg, deep=True) == []

    store = RunStore(store_path(out))
    try:
        assert store.summary()["tasks"]["depth"]["done"] == 2
        assert store.summary()["tasks"]["detect"]["done"] == 2
        assert store.annotation_count() == 2
    finally:
        store.release()
    report2 = run_pipeline(cfg, ["depth", "detect"], resume=True)
    assert report2.skipped == 2 and report2.processed == 0


def test_v2_jsonl_storage_still_supported_then_migrates(tmp_path):
    cfg, cfg_path = _project(tmp_path, storage="jsonl")
    report = run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0
    out = cfg.dataset.out_dir
    assert not store_path(out).exists()
    assert (out / "manifest.jsonl").is_file()
    assert verify_outputs(cfg) == []

    # Switch to the v2 default: legacy state/annotations migrate on open.
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["storage"] = "sqlite"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg2 = load_run_config(cfg_path)
    report2 = run_pipeline(cfg2, ["depth", "detect"], resume=True)
    assert report2.failed == 0 and report2.skipped == 2 and report2.processed == 0
    assert store_path(out).is_file()
    store = RunStore(store_path(out))
    try:
        assert store.summary()["tasks"]["depth"]["done"] == 2
        assert store.summary()["tasks"]["detect"]["done"] == 2
        assert store.annotation_count() == 2
    finally:
        store.release()
    assert verify_outputs(cfg2) == []


def test_v2_external_legacy_edit_syncs_into_store(tmp_path):
    cfg, _ = _project(tmp_path, tasks=["depth"])
    run_pipeline(cfg, ["depth"], resume=False)
    out_dir = cfg.dataset.out_dir
    images = scan_images(cfg.dataset.image_dir)
    manifest = Manifest(out_paths(out_dir, images[0])["manifest"])
    key = str(images[0])
    manifest.get(key)["tasks"].pop("depth")
    manifest.save()
    store = RunStore(store_path(out_dir))
    try:
        assert not store.is_done(key, "depth")
    finally:
        store.release()
    report = run_pipeline(cfg, ["depth"], resume=True)
    assert report.processed == 1 and report.failed == 0


def test_unified_scheduler_plan_parallel_and_cancellation(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(3):
        p = raw / f"{i}.png"
        p.write_bytes(b"x")
        paths.append(p)

    class _State:
        def __init__(self, done):
            self.done = done

        def is_done(self, key, task):
            return (key, task) in self.done

    state = _State({
        (str(paths[0]), "depth"), (str(paths[0]), "detect"),
    })
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth", "detect"],
        "parallel_tasks": True,
        "detect": {"classes": {"car": "car"}},
    })
    plan = build_work_plan(
        cfg, state, ["depth", "detect"], paths, resume=True,
        can_parallel=lambda pending: False,
    )
    assert plan.skipped == 1
    assert plan.pending_by_task["depth"] == paths[1:]
    assert plan.pending_by_task["detect"] == paths[1:]
    assert plan.parallel is True
    assert plan.active_tasks == ["depth", "detect"]
    scheduler = UnifiedScheduler(plan)
    assert scheduler.cpu_divisor("depth") == 2.0
    assert scheduler.cpu_divisor("detect") == 2.0

    # auto parallel policy delegates to callback
    cfg.parallel_tasks = "auto"
    plan_auto = build_work_plan(
        cfg, state, ["depth", "detect"], paths, resume=True,
        can_parallel=lambda pending: True,
    )
    assert plan_auto.parallel is True
    plan_no = build_work_plan(
        cfg, state, ["depth", "detect"], paths, resume=True,
        can_parallel=lambda pending: False,
    )
    assert plan_no.parallel is False
    assert UnifiedScheduler(plan_no).cpu_divisor("depth") == 1.0

    # parallel execution: phases overlap; exception cancels sibling
    entered = threading.Event()
    release = threading.Event()

    def slow():
        entered.set()
        release.wait(timeout=2.0)
        return 1

    def fast():
        assert entered.wait(timeout=2.0)
        release.set()
        return 0

    res = scheduler.run_parallel_phases({"depth": slow, "detect": fast})
    assert res.failures == {"depth": 1, "detect": 0}
    assert res.first_exception is None

    cancel = threading.Event()
    def boom():
        cancel.set()
        raise RuntimeError("fail")
    res2 = scheduler.run_parallel_phases(
        {"depth": boom, "detect": lambda: (cancel.wait(1.0), 0)[1]},
        cancel_event=cancel,
    )
    assert isinstance(res2.first_exception, RuntimeError)
    assert res2.failures["detect"] == 0

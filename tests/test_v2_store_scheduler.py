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
        assert not (out / "manifest.jsonl").exists()  # DB-only default
        assert store.export_manifest(out / "manifest.jsonl").is_file()
        assert store.export_journal(out / "annotations.jsonl") == 1
        # payload is compressed in the DB and decodes exactly
        enc, size = store._conn.execute(
            "SELECT encoding, length(payload) FROM annotations"
        ).fetchone()
        assert enc == 1
        assert store.get_annotation("a.png")["annotations"][0]["score"] == 0.9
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
    assert not (out / "manifest.jsonl").exists()
    assert not (out / "annotations.jsonl").exists()
    assert not (out / "annotations.json").exists()
    assert verify_outputs(cfg) == []
    assert verify_outputs(cfg, deep=True) == []

    store = RunStore(store_path(out))
    try:
        assert store.summary()["tasks"]["depth"]["done"] == 2
        assert store.summary()["tasks"]["detect"]["done"] == 2
        assert store.annotation_count() == 2
        assert store.get_categories() == [
            {"id": 1, "name": "car", "supercategory": ""}
        ]
    finally:
        store.release()
    report2 = run_pipeline(cfg, ["depth", "detect"], resume=True)
    assert report2.skipped == 2 and report2.processed == 0

    # on-demand compatibility exports only when requested
    from assistlabel.cli import app
    from typer.testing import CliRunner

    res = CliRunner().invoke(
        app, ["export", "-c", str(tmp_path / "run.yaml"), "--format", "coco"]
    )
    assert res.exit_code == 0, res.output
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2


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
    cfg, _ = _project(tmp_path, tasks=["depth"], compat_exports=True)
    run_pipeline(cfg, ["depth"], resume=False)
    assert (cfg.dataset.out_dir / "manifest.jsonl").is_file()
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


def test_v2_db_only_tools_work_without_legacy_files(tmp_path):
    from typer.testing import CliRunner
    from assistlabel.cli import app
    from assistlabel.core.store import open_read_store
    from assistlabel.qa import collect_stats
    from assistlabel.runner import build_viz

    cfg, cfg_path = _project(tmp_path)
    report = run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0
    out = cfg.dataset.out_dir
    assert not (out / "annotations.json").exists()
    assert not (out / "annotations.jsonl").exists()
    assert not (out / "manifest.jsonl").exists()
    assert (out / "state.sqlite3").is_file()

    counts = build_viz(cfg, ["semantic", "detect"])
    assert counts["semantic"] == 2 and counts["detect"] == 2
    stats = collect_stats(out)
    assert stats["images"] == 2 and stats["class_counts"] == {"car": 2}
    assert verify_outputs(cfg, deep=True) == []

    runner = CliRunner()
    res = runner.invoke(app, ["status", "-c", str(cfg_path), "--json"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["validate", "-c", str(cfg_path), "--sample", "2"])
    assert res.exit_code == 0, res.output
    # yolo-seg / labelme export from DB without materializing COCO
    res = runner.invoke(app, ["export", "-c", str(cfg_path), "--format", "yolo-seg"])
    assert res.exit_code == 0, res.output
    assert (out / "ultralytics" / "data.yaml").is_file()
    res = runner.invoke(app, ["export", "-c", str(cfg_path), "--format", "labelme"])
    assert res.exit_code == 0, res.output
    assert list((out / "labelme").glob("*.json"))
    assert not (out / "annotations.json").exists()
    # COCO materializes only when explicitly requested
    res = runner.invoke(
        app, ["export", "-c", str(cfg_path), "--format", "coco", "--output",
              str(tmp_path / "custom_coco.json")]
    )
    assert res.exit_code == 0, res.output
    coco = json.loads((tmp_path / "custom_coco.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2


def test_v2_payload_compression_and_compat_exports_opt_in(tmp_path):
    from assistlabel.core.store import open_read_store

    assert RunConfig.model_validate({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {},
    }).compat_exports is False

    cfg, _ = _project(tmp_path, compat_exports=True)
    report = run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0
    out = cfg.dataset.out_dir
    assert (out / "manifest.jsonl").is_file()
    assert (out / "annotations.jsonl").is_file()
    assert (out / "annotations.json").is_file()
    store = open_read_store(out)
    assert store is not None
    try:
        enc, raw_len, comp_len = store._conn.execute(
            "SELECT encoding, length(payload), "
            "length(payload) FROM annotations LIMIT 1"
        ).fetchone()
        assert enc in (0, 1)
        # repetitive large annotations always compress
        big = {
            "image": {"file_name": "big.png", "width": 100, "height": 100},
            "ontology_hash": "h",
            "annotations": [{
                "category_id": 1, "bbox": [1, 1, 20, 20],
                "segmentation": [[1.0, 1.0] * 200],
                "score": 0.9,
            }],
        }
        store.put_annotation(big)
        row = store._conn.execute(
            "SELECT encoding, length(payload) FROM annotations "
            "WHERE file_name='big.png'"
        ).fetchone()
        assert row[0] == 1
        assert store.get_annotation("big.png") == big
    finally:
        store.release()


def test_v2_sqlite_shards_merge_without_legacy_files(tmp_path):
    from typer.testing import CliRunner
    from assistlabel.cli import app

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "classes": {"car": "car"},
        },
    }, sort_keys=False), encoding="utf-8")
    runner = CliRunner()
    for i in range(2):
        res = runner.invoke(app, [
            "run", "-c", str(cfg_path),
            "--shard-index", str(i), "--shard-count", "2",
        ])
        assert res.exit_code == 0, res.output
    out = tmp_path / "out"
    assert store_path(out / "shards" / "shard_0").is_file()
    assert not (out / "shards" / "shard_0" / "manifest.jsonl").exists()
    res = runner.invoke(app, ["merge-shards", "-c", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert store_path(out).is_file()
    assert not (out / "annotations.json").exists()
    assert not (out / "manifest.jsonl").exists()
    cfg = load_run_config(cfg_path)
    assert verify_outputs(cfg, deep=True) == []
    report = run_pipeline(cfg, ["depth", "detect"], resume=True)
    assert report.skipped == 4 and report.processed == 0


def test_store_mark_many_batches_and_rolls_back(tmp_path):
    db = tmp_path / "state.sqlite3"
    store = RunStore(db)
    try:
        n = store.mark_many([
            ("/x/a.png", "depth", "done", {"seconds": 0.2, "depth_width": 24}),
            ("/x/b.png", "depth", "done", {"seconds": 0.3, "depth_width": 24}),
            ("/x/c.png", "depth", "failed", {"error": "boom"}),
        ])
        assert n == 3
        assert store.is_done("/x/a.png", "depth")
        assert store.is_done("/x/b.png", "depth")
        assert store.task_status("/x/c.png", "depth") == "failed"
        with pytest.raises(TypeError):
            store.mark_many([
                ("/x/d.png", "depth", "done", {"seconds": 0.1}),
                ("/x/e.png", "depth", "done", {"bad": {1, 2}}),
            ])
        assert not store.is_done("/x/d.png", "depth")
        assert not store.is_done("/x/e.png", "depth")
    finally:
        store.release()


def test_store_streaming_merge_chunks_and_preserves_compression(tmp_path):
    src = RunStore(tmp_path / "src.sqlite3")
    dst = RunStore(tmp_path / "dst.sqlite3")
    try:
        for i in range(300):
            key = f"/x/img_{i:04d}.png"
            src.mark(key, "depth", "done", seconds=0.1, depth_width=24)
            frag = {
                "image": {"file_name": f"img_{i:04d}.png", "width": 24, "height": 20},
                "ontology_hash": "h", "ontology_order_hash": "o",
                "annotations": [{
                    "category_id": 1, "bbox": [1, 1, 10, 10],
                    "segmentation": [[1.0, 1.0] * 100],
                    "score": 0.9,
                }],
            }
            src.put_annotation(frag, image_key=key)
        src.release()
        src = RunStore(tmp_path / "src.sqlite3")
        assert dst.merge_from_store(
            tmp_path / "src.sqlite3", ontology_hash="h",
            ontology_order_hash="o", drop_stale=True,
        ) == (300, 300, 0)
        # streaming records reader covers all pages with tasks intact
        recs = list(dst.records.values())
        assert len(recs) == 300
        assert all(r["tasks"]["depth"]["status"] == "done" for r in recs)
        assert dst.annotation_count() == 300
        enc = dst._conn.execute(
            "SELECT DISTINCT encoding FROM annotations"
        ).fetchall()
        assert enc == [(1,)]
        frag = dst.get_annotation("img_0150.png")
        assert frag["annotations"][0]["score"] == 0.9
        # stale ontology filtered on merge
        other = RunStore(tmp_path / "other.sqlite3")
        try:
            other.put_annotation({
                "image": {"file_name": "stale.png", "width": 1, "height": 1},
                "ontology_hash": "old", "annotations": [],
            })
        finally:
            other.release()
        assert dst.merge_from_store(
            tmp_path / "other.sqlite3", ontology_hash="h",
            ontology_order_hash="o", drop_stale=True,
        )[2] == 1
        assert not dst.has_annotation("stale.png")
    finally:
        src.release()
        dst.release()


def test_verify_store_single_pass_no_point_queries(tmp_path, monkeypatch):
    from assistlabel.core.store import RunStore as Store

    cfg, _ = _project(tmp_path, tasks=["detect"])
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0

    def boom(self, file_name):
        raise AssertionError("verify must stream annotations, not point-query")

    monkeypatch.setattr(Store, "get_annotation", boom)
    assert verify_outputs(cfg, deep=True) == []


def test_detect_write_worker_returns_precompressed_for_store(tmp_path):
    from assistlabel import runner as R
    from assistlabel.core.store import RunStore

    store = RunStore(tmp_path / "state.sqlite3")
    try:
        def write(_path, _size, _dets):
            return {
                "image": {"file_name": "a.png", "width": 24, "height": 20},
                "annotations": [{
                    "category_id": 1, "bbox": [1, 1, 10, 10],
                    "segmentation": [[1.0, 1.0] * 100], "score": 0.9,
                }],
            }

        res = R._detect_write_worker(
            write, store, "h", "o", tmp_path / "a.png", (20, 24), []
        )
        assert len(res) == 6
        _path, ok, err, stored, payload, encoding = res
        assert ok and err is None and stored is not None
        assert encoding == 1 and len(payload) > 0
        assert payload != R.fragment_line_bytes(stored).rstrip(b"\r\n")
    finally:
        store.release()


def test_store_annotation_stats_drive_qa_without_payload_decode(tmp_path):
    from assistlabel.qa import collect_stats
    from assistlabel.core.store import open_read_store

    cfg, _ = _project(tmp_path, tasks=["detect"])
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0
    out = cfg.dataset.out_dir
    stats = collect_stats(out)
    assert stats["images"] == 2
    assert stats["class_counts"] == {"car": 2}
    assert stats["score_hist"] == {"0.9-1.0": 2}
    assert stats["objects_per_image"]["mean"] == 1.0

    store = open_read_store(out)
    assert store is not None
    try:
        rows = list(store.iter_annotation_stats())
        assert len(rows) == 2
        assert all(row[1] == 1 for row in rows)
        assert all(row[2] == 0.9 for row in rows)
        # overwrite one fragment with two lower-score annotations -> metadata
        frag = store.get_annotation("img0.png")
        frag["annotations"].extend([
            dict(frag["annotations"][0], score=0.72),
            dict(frag["annotations"][0], score=0.95),
        ])
        store.put_annotation(frag)
        # corrupt all payload blobs: QA still works from stored stats only
        store._conn.execute(
            "UPDATE annotations SET payload=x'00', encoding=0"
        )
    finally:
        store.release()
    stats2 = collect_stats(out)
    assert stats2["class_counts"] == {"car": 4}
    assert stats2["objects_per_image"]["max"] == 3
    assert stats2["score_hist"] == {"0.7-0.8": 1, "0.9-1.0": 3}


def test_store_schema_v2_stats_backfill(tmp_path):
    import sqlite3

    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE images (key TEXT PRIMARY KEY, file_name TEXT,
            width INTEGER NOT NULL DEFAULT 0, height INTEGER NOT NULL DEFAULT 0,
            total_objects INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL DEFAULT 0);
        CREATE TABLE tasks (image_key TEXT NOT NULL, task TEXT NOT NULL,
            status TEXT NOT NULL, seconds REAL, error TEXT,
            extras TEXT NOT NULL DEFAULT '{}', updated REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (image_key, task));
        CREATE TABLE annotations (file_name TEXT PRIMARY KEY,
            image_key TEXT NOT NULL, width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0, ontology_hash TEXT,
            ontology_order_hash TEXT, payload BLOB NOT NULL,
            encoding INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL DEFAULT 0);
        CREATE TABLE phase_stats (task TEXT PRIMARY KEY,
            wall_seconds REAL NOT NULL DEFAULT 0,
            images INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL DEFAULT 0);
    """)
    frag = {
        "image": {"file_name": "a.png", "width": 10, "height": 10},
        "ontology_hash": "h", "ontology_order_hash": "o",
        "annotations": [
            {"category_id": 2, "bbox": [1, 1, 2, 2], "score": 0.65},
            {"category_id": 2, "bbox": [1, 1, 2, 2], "score": 0.85},
        ],
    }
    import json as _json
    conn.execute(
        "INSERT INTO annotations(file_name, image_key, width, height, "
        "ontology_hash, ontology_order_hash, payload, encoding) "
        "VALUES(?,?,?,?,?,?,?,?)",
        ("a.png", "/x/a.png", 10, 10, "h", "o",
         _json.dumps(frag).encode(), 0),
    )
    conn.execute("INSERT INTO meta(key,value) VALUES('schema_version','2')")
    conn.commit()
    conn.close()

    store = RunStore(db)
    try:
        rows = list(store.iter_annotation_stats())
        assert rows == [(
            "a.png", 2, 0.65,
            '{"2":2}', '{"0.6-0.7":1,"0.8-0.9":1}',
        )]
        assert store.get_annotation("a.png")["annotations"][0]["score"] == 0.65
    finally:
        store.release()

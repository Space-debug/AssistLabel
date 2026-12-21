"""Regression tests for v3 dynamic multi-GPU scheduling + fused pipeline."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from assistlabel import runner as R
from assistlabel.core.config import load_run_config
from assistlabel.core.store import RunStore, store_path


def _v3_project(
    tmp_path: Path,
    *,
    n_images: int = 4,
    tasks: list[str] | None = None,
    fuse_depth: bool = False,
    extra: dict | None = None,
):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for i in range(n_images):
        cv2.imwrite(
            str(raw / f"img{i}.png"),
            rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
        )
    data = {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": tasks or ["depth", "detect"],
        "compat_exports": True,
        "depth": {
            "model": "mock-depth", "device": "cpu",
            "batch_size": 2, "prefetch": 2,
            "prefetch_workers": 1, "write_workers": 1,
        },
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "classes": {"car": "car"}, "prefetch": 2,
            "prefetch_workers": 1, "write_workers": 1,
            "fuse_depth": fuse_depth,
        },
    }
    if extra:
        data.update(extra)
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path), cfg_path


def test_v3_work_queue_atomic_claims_grouping_leases_and_requeue(tmp_path):
    store = RunStore(store_path(tmp_path / "out"))
    try:
        rows = []
        for i in range(8):
            rows.append((f"/x/img{i}.png", "depth", 100 - i))
            rows.append((f"/x/img{i}.png", "detect", 100 - i))
        assert store.replace_work_items(rows) == 16

        # claim_work_items(task=None) claims whole images (all pending tasks).
        batch = store.claim_work_items("w0", task=None, limit=3)
        claimed_images = {key for key, _task in batch}
        assert len(claimed_images) == 3 and len(batch) == 6
        assert batch[0][0] == "/x/img0.png"
        # Weight order: img0, img1, img2 were claimed first.
        assert claimed_images == {
            "/x/img0.png", "/x/img1.png", "/x/img2.png"
        }

        # Concurrent task-specific claims from independent connections never
        # hand the same row to two workers.
        db = store.path
        results: list[list[tuple[str, str]]] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def claimer(idx: int) -> None:
            conn = RunStore(db, lock=False, migrate_legacy=False)
            try:
                barrier.wait(timeout=10)
                got: list[tuple[str, str]] = []
                while True:
                    part = conn.claim_work_items(
                        f"t{idx}", task="depth", limit=1,
                        lease_seconds=60.0,
                    )
                    if not part:
                        break
                    got.extend(part)
                results.append(got)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                conn.release()

        threads = [
            threading.Thread(target=claimer, args=(i,)) for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        assert not errors
        flat = [item for part in results for item in part]
        assert len(flat) == 5  # remaining img3..img7 depth rows
        assert len(set(flat)) == len(flat)
        assert all(task == "depth" for _key, task in flat)

        # Lease expiry and owner requeue enable crash takeover. Use a fresh
        # queue so the claimed keys are deterministic.
        store.replace_work_items([
            ("/x/a.png", "depth", 10),
            ("/x/a.png", "detect", 10),
            ("/x/b.png", "depth", 5),
        ])
        claim = store.claim_work_items(
            "dead", task=None, limit=1, lease_seconds=10.0, now=1000.0
        )
        assert claim == [("/x/a.png", "depth"), ("/x/a.png", "detect")]
        # renew_work_lease keeps the claim alive past its original expiry.
        assert store.renew_work_lease("dead", 60.0, now=1005.0) == 2
        assert store.claim_work_items(
            "alive", task=None, limit=1, lease_seconds=60.0, now=1015.0
        ) == [("/x/b.png", "depth")]
        # Without renewal the expired claim is atomically reassigned.
        assert store.requeue_expired(now=1070.0) == 2
        reassigned = store.claim_work_items(
            "alive", task=None, limit=1, lease_seconds=60.0, now=1070.0
        )
        assert reassigned == [("/x/a.png", "depth"), ("/x/a.png", "detect")]

        # complete_work_item honours the owner token.
        key, task = reassigned[0]
        assert store.complete_work_item(key, task, owner="other") is False
        assert store.complete_work_item(key, task, owner="alive") is True
        assert store.complete_work_item(key, task, owner="alive") is False
        # requeue_owner returns the dead worker's remaining claim (if any).
        assert store.requeue_owner("dead") == 0
        st = store.work_status()
        assert st["done"] == 1
        assert store.work_active_tasks()
        assert store.clear_work_items() > 0
        assert store.work_status()["total"] == 0
    finally:
        store.release()


def test_v3_dynamic_fused_pipeline_single_decode_and_fuse_depth(
    tmp_path, monkeypatch
):
    cfg, _ = _v3_project(tmp_path, n_images=4, fuse_depth=True)
    decoded: list[str] = []
    orig_decode = R._decode_rgb_and_hash

    def spy_decode(path, decode_override=None, png_backend="auto"):
        decoded.append(str(path))
        return orig_decode(path, decode_override, png_backend)

    monkeypatch.setattr(R, "_decode_rgb_and_hash", spy_decode)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(
        cfg, tasks, resume=False, force=True
    )
    store = info["store"]
    try:
        assert info["total_items"] == 8
        R.run_dynamic_worker(cfg, tasks, "worker-0")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.5,
        )
        assert report.processed == 8 and report.failed == 0
        # Each source image decoded exactly once for both tasks.
        assert len(decoded) == 4 and len(set(decoded)) == 4
        out = Path(cfg.dataset.out_dir)
        assert len(list((out / "depth").glob("*.png"))) == 4
        coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
        assert len(coco["images"]) == 4 and len(coco["annotations"]) == 4
        # In-memory fused depth stats were attached without a depth PNG reread.
        assert all("depth_median_m" in a for a in coco["annotations"])
        check = RunStore(store_path(out), lock=False, migrate_legacy=False)
        try:
            assert check.work_status()["total"] == 0  # queue cleared on finalize
        finally:
            check.release()
        from assistlabel.verify import verify_outputs
        assert verify_outputs(cfg) == []
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_dynamic_phased_fallback_single_engine_at_a_time(
    tmp_path, monkeypatch
):
    cfg, _ = _v3_project(tmp_path, n_images=3)
    monkeypatch.setattr(R, "_can_load_both_engines", lambda cfg, tasks: False)
    events: list[str] = []
    orig_depth = R.MockDepthEngine.infer_batch
    orig_detect = R.MockDetectEngine.infer

    def depth_infer(self, images, **params):
        events.append("depth")
        return orig_depth(self, images, **params)

    def detect_infer(self, rgb, **params):
        events.append("detect")
        return orig_detect(self, rgb, **params)

    monkeypatch.setattr(R.MockDepthEngine, "infer_batch", depth_infer)
    monkeypatch.setattr(R.MockDetectEngine, "infer", detect_infer)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, tasks, "worker-phased")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.2,
        )
        assert report.processed == 6 and report.failed == 0
        # Phased fallback drains depth before loading the detect engine.
        assert events.index("depth") < events.index("detect")
        assert len(list((cfg.dataset.out_dir / "depth").glob("*.png"))) == 3
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_dynamic_takeover_after_worker_claims_then_resume_skip(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=4)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        claimed = store.claim_work_items(
            "crashed-worker", task=None, limit=2, lease_seconds=300.0
        )
        assert claimed
        # Coordinator requeues a dead worker's claims; another worker drains all.
        assert store.requeue_owner("crashed-worker") == len(claimed)
        R.run_dynamic_worker(cfg, tasks, "survivor")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.4,
        )
        assert report.processed == 8 and report.failed == 0
    finally:
        try:
            store.release()
        except Exception:
            pass

    # Resume sees everything done -> zero work items, skipped=4.
    info2 = R.initialize_dynamic_run(cfg, tasks, resume=True, force=True)
    store2 = info2["store"]
    try:
        assert info2["total_items"] == 0 and info2["skipped"] == 4
        report2 = R.finalize_dynamic_run(
            cfg, store2, tasks=tasks, total_items=0,
            skipped=info2["skipped"], elapsed=0.01,
        )
        assert report2.processed == 0 and report2.failed == 0
    finally:
        try:
            store2.release()
        except Exception:
            pass


def test_v3_dynamic_records_per_image_failures(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=2)
    (cfg.dataset.image_dir / "broken.png").write_bytes(b"not an image")
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, tasks, "w0")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.2,
        )
        # broken.png fails both tasks; 2 good images produce 4 successes.
        assert report.processed == 4
        assert report.failed == 2
        assert any("broken.png" in f["image"] for f in report.failures)
        assert len(list((cfg.dataset.out_dir / "depth").glob("*.png"))) == 2
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_dynamic_cli_gpus_uses_shared_store_and_worker_logs(
    tmp_path, monkeypatch
):
    from assistlabel import cli
    import typer

    cfg, cfg_path = _v3_project(tmp_path, n_images=3)
    # Make sure we exercise the coordinator without touching real GPUs.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    class _Proc:
        def __init__(self, cmd, env, log_path):
            self.cmd = cmd
            self.env = env
            self.log_path = log_path
            self.rc = None
            self._polls = 0
            calls.append(self)

        def poll(self):
            # Simulate workers running briefly, then succeeding only after
            # the coordinator has launched both. Actual work is done by the
            # in-process dynamic worker helper below.
            self._polls += 1
            if self._polls == 1:
                # run the work in this test process while parent waits
                worker_id = self.cmd[self.cmd.index("--worker-id") + 1]
                R.run_dynamic_worker(cfg, ["depth", "detect"], worker_id)
            return 0

    def fake_popen(cmd, **kwargs):
        log_fh = kwargs["stdout"]
        proc = _Proc(cmd, kwargs.get("env", {}), getattr(log_fh, "name", ""))
        return proc

    class _Log:
        def __init__(self, path):
            self.name = str(path)
            self.closed = False

        def close(self):
            self.closed = True

    import builtins

    real_open = builtins.open

    def fake_open(path, *a, **k):
        if "workers" in Path(path).parts and str(path).endswith(".log"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("worker log\n", encoding="utf-8")
            return _Log(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(builtins, "open", fake_open)
    cli._run_multi_gpu(
        cfg_path, cfg, gpus=2, tasks=None, resume=False, limit=None,
        redo_detect=False, redo_depth=False, force=True, wait_lock=0.0,
    )
    assert len(calls) == 2
    assert all("--worker-id" in p.cmd for p in calls)
    assert all("--shard-count" not in p.cmd for p in calls)
    assert all(p.env.get("ASSISTLABEL_CPU_SHARDS") == "2" for p in calls)
    out = Path(cfg.dataset.out_dir)
    assert (out / "workers" / "logs" / "worker_0.log").exists()
    assert not (out / "shards").exists()
    assert len(list((out / "depth").glob("*.png"))) == 3


def test_v3_finalize_marks_unfinished_work_as_failed(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=2)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.1,
        )
        assert report.processed == 0
        assert report.failed == 4
        assert all(
            "not completed" in f["error"] for f in report.failures
        )
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_coordinator_requeues_crashed_worker_and_survivor_finishes(
    tmp_path, monkeypatch
):
    from assistlabel import cli

    cfg, cfg_path = _v3_project(tmp_path, n_images=3)
    out = Path(cfg.dataset.out_dir)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    class _Proc:
        def __init__(self, cmd):
            self.cmd = cmd
            self.worker_id = cmd[cmd.index("--worker-id") + 1]
            self._done = False
            calls.append(self)

        def poll(self):
            if self._done:
                return self._rc
            self._done = True
            if self.worker_id == "worker-0":
                # Claim some work then crash like a dying GPU process.
                store = RunStore(
                    store_path(out), lock=False, migrate_legacy=False
                )
                try:
                    claimed = store.claim_work_items(
                        self.worker_id, task=None, limit=2,
                        lease_seconds=300.0,
                    )
                    assert claimed
                finally:
                    store.release()
                self._rc = 1
                return 1
            # Surviving worker drains the requeued queue.
            R.run_dynamic_worker(cfg, ["depth", "detect"], self.worker_id)
            self._rc = 0
            return 0

    monkeypatch.setattr(
        cli.subprocess, "Popen",
        lambda cmd, **kwargs: _Proc(cmd),
    )
    cli._run_multi_gpu(
        cfg_path, cfg, gpus=2, tasks=None, resume=False, limit=None,
        redo_detect=False, redo_depth=False, force=True, wait_lock=0.0,
    )
    assert len(calls) == 2
    assert len(list((out / "depth").glob("*.png"))) == 3
    check = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        assert check.summary()["tasks"]["depth"]["done"] == 3
        assert check.summary()["tasks"]["detect"]["done"] == 3
        assert check.annotation_count() == 3
        assert check.work_status()["total"] == 0
    finally:
        check.release()


@pytest.mark.parametrize("task", ["depth", "detect"])
def test_v3_dynamic_single_task_worker(tmp_path, task):
    cfg, _ = _v3_project(tmp_path, n_images=3, tasks=[task])
    tasks = [task]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, tasks, f"worker-{task}")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.1,
        )
        assert report.processed == 3 and report.failed == 0
        out = Path(cfg.dataset.out_dir)
        if task == "depth":
            assert len(list((out / "depth").glob("*.png"))) == 3
        else:
            coco = json.loads(
                (out / "annotations.json").read_text(encoding="utf-8")
            )
            assert len(coco["images"]) == 3
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_dynamic_resume_retries_previously_failed_tasks(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=1)
    tasks = ["depth", "detect"]
    out = Path(cfg.dataset.out_dir)
    st = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        img = str(cfg.dataset.image_dir / "img0.png")
        st.mark(img, "depth", "failed", error="transient depth")
        st.mark(img, "detect", "failed", error="transient detect")
    finally:
        st.release()
    info = R.initialize_dynamic_run(cfg, tasks, resume=True, force=True)
    store = info["store"]
    try:
        assert info["total_items"] == 2
        R.run_dynamic_worker(cfg, tasks, "retry-worker")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=info["skipped"], elapsed=0.2,
        )
        assert report.processed == 2 and report.failed == 0
        assert len(list((out / "depth").glob("*.png"))) == 1
    finally:
        try:
            store.release()
        except Exception:
            pass


def test_v3_dynamic_run_records_phase_wall_stats(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=2)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    R.run_dynamic_worker(cfg, tasks, "stats-worker")
    report = R.finalize_dynamic_run(
        cfg, store, tasks=tasks, total_items=info["total_items"],
        skipped=0, elapsed=1.5,
    )
    assert report.processed == 4 and report.failed == 0
    out = Path(cfg.dataset.out_dir)
    check = RunStore(store_path(out), lock=False, migrate_legacy=False)
    try:
        stats = check.read_phase_stats()
        assert stats["depth"]["processed"] == 2
        assert stats["detect"]["processed"] == 2
        assert stats["depth"]["seconds"] == pytest.approx(1.5)
        assert stats["detect"]["seconds"] == pytest.approx(1.5)
    finally:
        check.release()
    from assistlabel.runner import load_phase_wall_seconds
    wall = load_phase_wall_seconds(out)
    assert wall["depth"] == pytest.approx(0.75)
    assert wall["detect"] == pytest.approx(0.75)


def test_v3_fused_pipeline_depth_preprocess_runs_in_decode_workers(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    cfg, _ = _v3_project(tmp_path, n_images=3)
    threads: list[str] = []

    class _PreDepthEngine(R.MockDepthEngine):
        _inline_ready = True

        def preprocess_image(self, image_rgb):
            threads.append(threading.current_thread().name)
            h, w = image_rgb.shape[:2]
            depth = self.infer(image_rgb)["depth_m"]
            # Payload shape matches a preprocessed (tensor, original_size) item.
            return depth, (h, w)

        def infer_batch_preprocessed(self, items):
            return self.infer_batch_preprocessed_raw(items)

        def infer_batch_preprocessed_raw(self, items):
            return [
                {"depth_m": item[0], "meta": {"model": "mock-pre"}}
                for item in items
            ]

    R._ENGINE_CACHE.clear()
    monkeypatch.setattr(R, "MockDepthEngine", _PreDepthEngine)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, tasks, "pre-worker")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=0, elapsed=0.3,
        )
        assert report.processed == 6 and report.failed == 0
        assert len(threads) == 3
        assert all(t.startswith("assistlabel-fused-decode") for t in threads)
        assert len(list((cfg.dataset.out_dir / "depth").glob("*.png"))) == 3
    finally:
        try:
            store.release()
        except Exception:
            pass
        R._ENGINE_CACHE.clear()


def test_v3_fused_depth_stats_match_phased_png_path(tmp_path):
    cfg, _ = _v3_project(tmp_path, n_images=2, fuse_depth=True)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        R.run_dynamic_worker(cfg, tasks, "fused-parity")
        report = R.finalize_dynamic_run(
            cfg, store, tasks=tasks, total_items=info["total_items"],
            skipped=0, elapsed=0.2,
        )
        assert report.failed == 0
    finally:
        try:
            store.release()
        except Exception:
            pass
    fused_coco = json.loads(
        (Path(cfg.dataset.out_dir) / "annotations.json").read_text(encoding="utf-8")
    )
    # Phased run of the same inputs/out_dir copy for comparison.
    phased_cfg = cfg.model_copy(deep=True)
    phased_cfg.dataset.out_dir = tmp_path / "out_phased"
    R.run_pipeline(phased_cfg, tasks, resume=False, force=True)
    phased_coco = json.loads(
        (Path(phased_cfg.dataset.out_dir) / "annotations.json").read_text(
            encoding="utf-8"
        )
    )

    def summary(coco):
        by_name = {im["id"]: im["file_name"] for im in coco["images"]}
        out = {}
        for ann in coco["annotations"]:
            row = (
                ann["category_id"], ann["score"], tuple(ann["bbox"]),
                ann.get("depth_median_m"), ann.get("depth_min_m"),
                ann.get("depth_max_m"), ann.get("depth_valid_ratio"),
            )
            out.setdefault(by_name[ann["image_id"]], []).append(row)
        return {k: sorted(v) for k, v in out.items()}

    assert summary(fused_coco) == summary(phased_coco)


def test_v3_select_gpu_devices_respects_explicit_config_and_env(
    tmp_path, monkeypatch
):
    from assistlabel import cli

    cfg, _ = _v3_project(tmp_path, n_images=1)
    cfg.depth.device = "cuda:3"
    cfg.detect.device = "cuda:3"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cli._select_gpu_devices(1, cfg=cfg, task_list=["depth", "detect"]) == ["3"]
    cfg.detect.device = "cuda:4"
    assert cli._select_gpu_devices(2, cfg=cfg, task_list=["depth", "detect"]) == ["3", "4"]
    # Explicit CUDA_VISIBLE_DEVICES takes precedence and pins the prefix.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,6")
    assert cli._select_gpu_devices(2, cfg=cfg, task_list=["depth", "detect"]) == ["7", "6"]
    assert cli._select_gpu_devices(1, cfg=cfg, task_list=["depth"]) == ["7"]


def test_v3_worker_exits_if_coordinator_already_gone(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("process-parent check is POSIX-specific")
    cfg, _ = _v3_project(tmp_path, n_images=1)
    tasks = ["depth", "detect"]
    info = R.initialize_dynamic_run(cfg, tasks, resume=False, force=True)
    store = info["store"]
    try:
        monkeypatch.setenv("ASSISTLABEL_COORDINATOR_PID", str(os.getpid() + 999999))
        summary = R.run_dynamic_worker(cfg, tasks, "orphan")
        assert summary.get("orphan") is True
        assert store.work_status()["pending"] == 2
    finally:
        store.release()


def test_v3_work_counters_rebuild_after_upgrade(tmp_path):
    db = store_path(tmp_path / "out")
    st = RunStore(db)
    st.replace_work_items([
        ("/x/a.png", "depth", 2),
        ("/x/a.png", "detect", 2),
        ("/x/b.png", "depth", 1),
    ])
    claimed = st.claim_work_items("w", task=None, limit=1)
    assert claimed
    # Simulate a v4 database upgrading to v5: counters table empty/no marker.
    with st._mu:
        st._conn.execute("DELETE FROM work_counters")
        st._conn.execute(
            "DELETE FROM meta WHERE key='work_counters_version'"
        )
    st.release()
    st2 = RunStore(db, lock=False, migrate_legacy=False)
    try:
        status = st2.work_status()
        assert status == {"total": 3, "pending": 1, "claimed": 2, "done": 0}
        assert st2.work_active_tasks() == ["depth", "detect"]
    finally:
        st2.release()


def test_v3_cli_gpus_caps_worker_count_and_stall_watchdog(
    tmp_path, monkeypatch
):
    from assistlabel import cli
    import typer

    cfg, cfg_path = _v3_project(tmp_path, n_images=1)
    calls = []

    class _Proc:
        def __init__(self, cmd):
            self.cmd = cmd
            self._done = False
            calls.append(self)

        def poll(self):
            if not self._done:
                self._done = True
                worker_id = self.cmd[self.cmd.index("--worker-id") + 1]
                R.run_dynamic_worker(cfg, ["depth", "detect"], worker_id)
                return 0
            return 0

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd, **kw: _Proc(cmd))
    cli._run_multi_gpu(
        cfg_path, cfg, gpus=2, tasks=None, resume=False, limit=None,
        redo_detect=False, redo_depth=False, force=True, wait_lock=0.0,
    )
    assert len(calls) == 1  # only one pending image -> one worker launched

    # Stall watchdog: a worker that never exits and makes no progress is
    # terminated, its work counted as failed, and the command exits non-zero.
    cfg2, cfg_path2 = _v3_project(tmp_path / "stall", n_images=1)

    class _HungProc:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return -15

        def kill(self):
            self.terminated = True

    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda cmd, **kw: _HungProc()
    )
    monkeypatch.setenv("ASSISTLABEL_DYNAMIC_STALL_TIMEOUT", "0.01")
    with pytest.raises(typer.Exit) as excinfo:
        cli._run_multi_gpu(
            cfg_path2, cfg2, gpus=1, tasks=None, resume=False, limit=None,
            redo_detect=False, redo_depth=False, force=True, wait_lock=0.0,
        )
    assert excinfo.value.exit_code == 1

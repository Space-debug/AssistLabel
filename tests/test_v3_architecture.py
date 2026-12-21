"""Regression tests for v3 dynamic multi-GPU scheduling + fused pipeline."""

from __future__ import annotations

import json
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

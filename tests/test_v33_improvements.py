"""Tests for v3.3 latency/correctness improvements."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:  # optional GPU/test dependency (clean minimal env)
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

from assistlabel.core.store import RunStore, store_path
from assistlabel.engines.depth_anything3 import (
    DepthAnything3Engine,
    _process_mono_sky_per_view,
)


def _output(depth: torch.Tensor, sky: torch.Tensor):
    return SimpleNamespace(depth=depth, sky=sky)


@requires_torch
def test_da3_sky_per_view_is_independent_and_order_invariant():
    torch.manual_seed(0)
    h, w = 48, 64
    depth = torch.rand(1, 4, h, w) * 30.0 + 1.0
    sky = torch.full_like(depth, 0.9)  # >= 0.3 means sky
    # view 0: top 10 rows non-sky, rest sky
    sky[0, 0, :10, :] = 0.1
    depth[0, 0, :10, :] = torch.linspace(1.0, 10.0, 10)[:, None]
    # view 1: left half non-sky with a wide depth range
    sky[0, 1, :, :20] = 0.1
    depth[0, 1] = torch.linspace(5.0, 50.0, h * w).reshape(h, w)
    # view 2: all sky -> skipped/unchanged
    depth[0, 2] = torch.rand(h, w) * 10.0 + 1.0
    # view 3: only <=10 sky pixels -> skipped/unchanged
    sky[0, 3] = 0.1
    sky[0, 3, 0, :5] = 0.9
    depth[0, 3] = torch.rand(h, w) * 7.0 + 2.0

    before = depth.clone()
    batch = _output(depth.clone(), sky)
    _process_mono_sky_per_view(batch)
    singles = []
    for i in range(4):
        single = _output(depth[:, i:i + 1].clone(), sky[:, i:i + 1])
        _process_mono_sky_per_view(single)
        singles.append(single.depth)
    expected = torch.cat(singles, dim=1)
    assert torch.equal(batch.depth, expected)
    # skipped views unchanged
    assert torch.equal(batch.depth[:, 2], before[:, 2])
    assert torch.equal(batch.depth[:, 3], before[:, 3])
    # view 0 sky pixels filled with exact per-view 0.99 quantile
    mask0 = sky[0, 0] < 0.3
    q0 = torch.quantile(depth[0, 0][mask0], 0.99)
    sky_px = ~mask0
    assert torch.allclose(
        batch.depth[0, 0][sky_px],
        torch.full_like(q0.expand(sky_px.sum()), q0),
    )
    # non-sky pixels untouched
    assert torch.equal(batch.depth[0, 0][mask0], depth[0, 0][mask0])

    # order/permutation invariance and determinism
    order = [2, 0, 3, 1]
    permuted = _output(
        depth[:, order].clone(), sky[:, order]
    )
    _process_mono_sky_per_view(permuted)
    for new_i, orig_i in enumerate(order):
        assert torch.equal(
            permuted.depth[:, new_i:new_i + 1], batch.depth[:, orig_i:orig_i + 1]
        )
    repeat = _output(depth.clone(), sky)
    _process_mono_sky_per_view(repeat)
    assert torch.equal(repeat.depth, batch.depth)


@requires_torch
def test_da3_sky_large_mask_sampling_deterministic_and_per_view():
    torch.manual_seed(1)
    h, w = 320, 320  # 102400 px; non-sky 315 rows = 100800 > 100k
    depth = torch.empty(1, 2, h, w)
    sky = torch.full_like(depth, 0.9)
    sky[:, :, :315, :] = 0.1
    depth[0, 0] = torch.linspace(1.0, 100.0, h * w).reshape(h, w)
    depth[0, 1] = torch.linspace(100.0, 200.0, h * w).reshape(h, w)
    out = _output(depth.clone(), sky)
    _process_mono_sky_per_view(out)
    singles = []
    for i in range(2):
        single = _output(depth[:, i:i + 1].clone(), sky[:, i:i + 1])
        _process_mono_sky_per_view(single)
        singles.append(single.depth)
    assert torch.equal(out.depth, torch.cat(singles, dim=1))
    # distinct non-sky depth ranges must not share a batch-wide max
    assert float(out.depth[0, 0, -1, 0]) != float(out.depth[0, 1, -1, 0])
    again = _output(depth.clone(), sky)
    _process_mono_sky_per_view(again)
    assert torch.equal(again.depth, out.depth)


@requires_torch
def test_da3_engine_installs_per_view_sky_wrapper():
    class Inner:
        def __init__(self):
            self.orig_calls = 0

        def _process_mono_sky_estimation(self, output):
            self.orig_calls += 1
            return output

    inner = Inner()
    engine = DepthAnything3Engine("fake-da3")
    engine._torch = torch
    engine._model = SimpleNamespace(model=inner)
    engine._install_per_view_sky()
    engine._install_per_view_sky()  # idempotent
    assert inner._assistlabel_per_view_sky is True

    h, w = 24, 32
    depth = torch.linspace(1.0, 20.0, 2 * h * w).reshape(1, 2, h, w)
    sky = torch.zeros_like(depth)
    sky[:, :, :8, :] = 0.9  # top 8 rows sky
    out = _output(depth.clone(), sky)
    result = inner._process_mono_sky_estimation(out)
    assert result is out
    non_sky = sky < 0.3
    for i in range(2):
        q = torch.quantile(depth[0, i][non_sky[0, i]], 0.99)
        assert torch.allclose(
            out.depth[0, i, :8, :],
            torch.full_like(out.depth[0, i, :8, :], q),
        )
    assert inner.orig_calls == 0

    # Unsupported sky/depth shape mismatch falls back to upstream method.
    bad = SimpleNamespace(
        sky=torch.zeros(1, 2, 1, h, w),
        depth=torch.ones(1, 2, h, w),
    )
    assert inner._process_mono_sky_estimation(bad) is bad
    assert inner.orig_calls == 1


def test_store_sql_extras_mismatch_and_lightweight_iteration(tmp_path):
    store = RunStore(store_path(tmp_path))
    try:
        def mark(key, task="detect", status="done", **extra):
            store.mark(key, task, status, **extra)

        mark("a.jpg", ontology_hash="ont", ontology_order_hash="order",
             detect_params_hash="p", detect_geometry_hash="g")
        mark("b.jpg")  # legacy row without hashes -> compatible
        mark("c.jpg", ontology_hash="old")
        mark("d.jpg", ontology_order_hash="old")
        mark("e.jpg", detect_params_hash="old")
        mark("f.jpg", detect_geometry_hash="old")
        mark("g.jpg", ontology_hash="old", detect_params_hash="old")
        mark("h.jpg", status="failed", ontology_hash="old")
        mark("i.jpg", task="depth", depth_params_hash="dep")
        mark("j.jpg", task="depth", depth_params_hash="old")
        mark("k.jpg", task="depth")

        assert store.task_extras_mismatch_count(
            "detect",
            {"ontology_hash": "ont", "ontology_order_hash": "order"},
        ) == 3  # c, d, g
        assert store.task_extras_mismatch_count(
            "detect",
            {"detect_params_hash": "p", "detect_geometry_hash": "g"},
        ) == 3  # e, f, g
        assert store.task_extras_mismatch_count(
            "depth", {"depth_params_hash": "dep"}
        ) == 1  # j
        assert store.task_extras_mismatch_count("detect", {}) == 0

        rows = list(store.iter_task_rows(["depth"], include_extras=False))
        assert len(rows) == 3
        assert all(r[1] == "depth" and r[5] == "" for r in rows)
        assert len(list(store.iter_task_rows(["detect"]))) == 8
        assert list(store.iter_task_rows([])) == []

        # done_image_keys only returns done rows for that task
        assert store.done_image_keys("depth") == {
            "i.jpg", "j.jpg", "k.jpg",
        }
        assert "h.jpg" not in store.done_image_keys("detect")
    finally:
        store.release()

    # Malformed extras JSON forces the Python fallback without crashing.
    bad_store = RunStore(store_path(tmp_path / "bad"))
    try:
        bad_store.mark("ok.jpg", "detect", "done", ontology_hash="ont")
        bad_store.mark("stale.jpg", "detect", "done", ontology_hash="old")
        with bad_store._mu:
            bad_store._conn.execute(
                "INSERT INTO tasks(image_key, task, status, seconds, error, "
                "extras, updated) VALUES(?,?,?,?,?,?,?)",
                ("broken.jpg", "detect", "done", None, None, "{bad", 0.0),
            )
        assert bad_store.task_extras_mismatch_count(
            "detect", {"ontology_hash": "ont"}
        ) == 1
    finally:
        bad_store.release()


def test_scheduler_uses_bulk_done_keys(tmp_path):
    from assistlabel.core.scheduler import build_work_plan

    paths = [tmp_path / f"{i}.jpg" for i in range(4)]

    class BulkState:
        def done_image_keys(self, task):
            return {
                "depth": {str(paths[0]), str(paths[1])},
                "detect": {str(paths[0])},
            }[task]

        def is_done(self, image_key, task):
            raise AssertionError("is_done should not be called in bulk mode")

    cfg = SimpleNamespace(
        parallel_tasks="auto",
        detect=SimpleNamespace(fuse_depth=False),
    )
    plan = build_work_plan(
        cfg, BulkState(), ["depth", "detect"], paths, resume=True,
        can_parallel=lambda pending: True,
    )
    assert plan.skipped == 1
    assert plan.pending_by_task["depth"] == paths[2:]
    assert plan.pending_by_task["detect"] == paths[1:]
    assert plan.parallel is True
    # resume=False ignores the bulk done sets
    plan2 = build_work_plan(
        cfg, BulkState(), ["depth", "detect"], paths, resume=False,
        can_parallel=lambda pending: False,
    )
    assert plan2.skipped == 0
    assert plan2.pending_by_task["depth"] == paths
    assert plan2.pending_by_task["detect"] == paths


def test_scan_images_scandir_patterns_exclude_and_symlink(tmp_path):
    from assistlabel.io.dataset import scan_images

    raw = tmp_path / "raw"
    (raw / "sub").mkdir(parents=True)
    out = raw / "out"
    out.mkdir()
    (raw / "a.jpg").write_bytes(b"x")
    (raw / "sub" / "B.JPG").write_bytes(b"x")
    (raw / "sub" / "c.png").write_bytes(b"x")
    (raw / "notes.txt").write_text("x")
    (out / "generated.jpg").write_bytes(b"x")
    link = raw / "link_to_out.jpg"
    try:
        link.symlink_to(out / "generated.jpg")
        symlink_ok = True
    except OSError:
        symlink_ok = False

    found = scan_images(raw, ["*.jpg"], exclude_dir=out)
    assert [p.relative_to(raw).as_posix() for p in found] == [
        "a.jpg", "sub/B.JPG",
    ]
    by_rel = scan_images(raw, ["sub/*.jpg"], exclude_dir=out)
    assert [p.relative_to(raw).as_posix() for p in by_rel] == [
        "sub/B.JPG",
    ]
    if symlink_ok:
        assert all("link_to_out" not in p.name for p in found)
    assert scan_images(raw, ["*.png"], exclude_dir=out) == [
        raw / "sub" / "c.png",
    ]
    assert scan_images(raw, ["*.txt"], exclude_dir=out) == [
        raw / "notes.txt",
    ]
    with pytest.raises(NotADirectoryError):
        scan_images(tmp_path / "missing")

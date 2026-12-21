"""Regression tests for memory/CPU resource optimizations."""

import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.engine import Detection
from assistlabel.io.annotations import (
    MergedFragmentStore,
    apply_fragments_to_coco,
    coco_empty_store,
    coco_write_from_fragments,
    fragment_store_append,
    fragment_store_append_many,
    fragment_store_lazy,
    fragment_store_rewrite,
)
from assistlabel.io.dataset import file_hash
from assistlabel.runner import (
    _DecodeProducer,
    _auto_detect_batching,
    _can_preload_detect,
    _effective_write_workers,
    _read_image_rgb,
    _read_image_rgb_and_hash,
    make_detect_writer,
)


def _write_png(path, h=8, w=10, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return img


def test_decode_hash_matches_file_hash_and_rgb_order(tmp_path):
    p = tmp_path / "blue.png"
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[:, :, 0] = 255  # OpenCV BGR: pure blue
    cv2.imwrite(str(p), bgr)
    rgb, digest = _read_image_rgb_and_hash(p)
    assert digest == file_hash(p)
    assert rgb.shape == (4, 4, 3)
    assert tuple(rgb[0, 0]) == (0, 0, 255)  # RGB order
    assert np.array_equal(rgb, _read_image_rgb(p))


def test_decode_producer_parallel_preserves_order_and_stops(tmp_path):
    paths = []
    for i in range(5):
        p = tmp_path / f"img{i}.png"
        _write_png(p, seed=i)
        paths.append(p)
    producer = _DecodeProducer(paths, maxsize=2, workers=3)
    seen = []
    while True:
        item = producer.q.get(timeout=5)
        if item is producer.sentinel:
            break
        path, rgb, err, digest = item
        assert err is None and rgb is not None
        assert digest == file_hash(path)
        seen.append(path)
    assert seen == paths
    producer._thread.join(timeout=2)
    assert not producer._thread.is_alive()

    # stop must let a producer blocked on a full queue terminate cleanly
    many = [paths[0]] * 100
    p2 = _DecodeProducer(many, maxsize=1, workers=2)
    p2.stop()
    p2._thread.join(timeout=5)
    assert not p2._thread.is_alive()


def test_append_many_positions_and_single_fsync(tmp_path, monkeypatch):
    calls = []
    orig = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), orig(fd))[1])
    journal = tmp_path / "annotations.jsonl"
    frags = [
        {"image": {"file_name": f"a{i}.png", "width": 10 + i, "height": 20}, "annotations": []}
        for i in range(3)
    ]
    positions = fragment_store_append_many(journal, frags, durable=True)
    assert len(calls) == 1 and len(positions) == 3
    store = fragment_store_lazy(journal)
    for i, frag in enumerate(frags):
        name = f"a{i}.png"
        assert store[name] == frag
        assert store.image_info(name)["width"] == 10 + i
    assert [n for n, _ in store.iter_fragments_sorted()] == ["a0.png", "a1.png", "a2.png"]


def test_lazy_fragment_store_filtering_and_streaming_coco(tmp_path):
    journal = tmp_path / "annotations.jsonl"
    names = sorted(["a.png", "b.png", "c.png"])
    frags = {
        n: {
            "image": {"file_name": n, "width": 8, "height": 6},
            "annotations": [{
                "category_id": 1, "segmentation": [], "bbox": [0, 0, 1, 1],
                "area": 1, "iscrowd": 0, "score": 0.9,
            }],
            "ontology_hash": "h",
        }
        for n in names
    }
    for n in names:
        fragment_store_append(journal, frags[n])
    # duplicate later line for a.png must win
    newest = dict(frags["a.png"])
    newest["annotations"] = []
    fragment_store_append(journal, newest)

    store = fragment_store_lazy(journal)
    assert sorted(store) == names
    assert store["a.png"]["annotations"] == []
    assert len(store) == 3

    # stale ontology filtering drops old-hash (and legacy None) on redo
    old = {
        "image": {"file_name": "old.png", "width": 8, "height": 6},
        "annotations": [], "ontology_hash": "old",
    }
    fragment_store_append(journal, old)
    filtered = fragment_store_lazy(journal, ontology_hash="h", drop_stale=True)
    assert "old.png" not in filtered and "old.png" in filtered.stale_names
    assert sorted(filtered) == names

    cats = [{"id": 1, "name": "car", "supercategory": ""}]
    out_lazy = tmp_path / "lazy.json"
    coco_write_from_fragments(out_lazy, store, cats)
    coco_ref = coco_empty_store(["car"])
    apply_fragments_to_coco(coco_ref, {n: store[n] for n in names})
    assert __import__("json").loads(out_lazy.read_text(encoding="utf-8")) == coco_ref

    # compaction rewrites one line per unique image, readable via lazy store
    fragment_store_rewrite(journal, store)
    compacted = [l for l in journal.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(compacted) == 3
    assert fragment_store_lazy(journal)["b.png"] == frags["b.png"]


def test_merged_fragment_store_reads_multiple_journals(tmp_path):
    shard_a = tmp_path / "a" / "annotations.jsonl"
    shard_b = tmp_path / "b" / "annotations.jsonl"
    fa = {"image": {"file_name": "a.png", "width": 8, "height": 6}, "annotations": []}
    fb = {"image": {"file_name": "b.png", "width": 8, "height": 6}, "annotations": []}
    fb2 = {"image": {"file_name": "b.png", "width": 9, "height": 7}, "annotations": []}
    fragment_store_append(shard_a, fa)
    fragment_store_append(shard_b, fb)
    fragment_store_append(shard_b, fb2)  # later line wins
    sa = fragment_store_lazy(shard_a)
    sb = fragment_store_lazy(shard_b)
    merged = MergedFragmentStore()
    for n in sa:
        merged.put_lazy(n, sa)
    for n in sb:
        merged.put_lazy(n, sb)
    assert sorted(merged) == ["a.png", "b.png"]
    assert merged["a.png"] == fa
    assert merged["b.png"] == fb2
    assert merged.image_info("b.png")["width"] == 9


def test_make_detect_writer_accepts_size_tuple(tmp_path):
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "detect": {"classes": {"car": "car"}},
    })
    (tmp_path / "raw").mkdir()
    (tmp_path / "out").mkdir()
    writer = make_detect_writer(
        cfg, prompts_by_class=[("car", "car")], class_ids={"car": 1},
        conf_by_class={"car": 0.5},
    )
    h, w = 16, 20
    rgb = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    mask[2:8, 3:9] = True

    def dets():
        return [Detection(label="car", score=0.9, box=(3, 2, 9, 8), mask=mask.copy())]

    p = tmp_path / "raw" / "img.png"
    a = writer(p, rgb, dets())
    b = writer(p, (h, w), dets())
    assert a == b and a["image"]["height"] == h and a["image"]["width"] == w


def test_effective_write_workers_and_preload_vram(tmp_path):
    explicit_path = tmp_path / "run_explicit.yaml"
    explicit_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {"write_workers": 3},
        "detect": {"write_workers": 2},
    }), encoding="utf-8")
    cfg = load_run_config(explicit_path)
    assert _effective_write_workers(cfg.depth) == 3
    assert _effective_write_workers(cfg.detect) == 2

    auto_path = tmp_path / "run_auto.yaml"
    auto_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
    }), encoding="utf-8")
    cfg2 = load_run_config(auto_path)
    assert _effective_write_workers(cfg2.depth) == max(2, min(16, (os.cpu_count() or 4) // 2))
    # detect defaults to 2 writer threads even on many-core hosts (less GIL contention)
    assert _effective_write_workers(cfg2.detect, detect=True) == 2

    def fake_engine(total_gb, free_gb=None):
        cuda = SimpleNamespace(
            get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(total_gb * 1024 ** 3)
            ),
        )
        if free_gb is not None:
            cuda.mem_get_info = lambda dev: (int(free_gb * 1024 ** 3), int(total_gb * 1024 ** 3))
        return SimpleNamespace(_torch=SimpleNamespace(cuda=cuda), device="cuda")

    assert _can_preload_detect(fake_engine(16, 12)) is False
    assert _can_preload_detect(fake_engine(80, 4)) is False
    assert _can_preload_detect(fake_engine(80, 20)) is True
    # no torch handle (mock engines) falls back to total memory
    assert _can_preload_detect(SimpleNamespace(_torch=None, device="cpu")) is False


def test_group_vision_broadcasts_only_detr_level_in_fast_mode():
    class _Arr:
        def __init__(self, n):
            self.n = n

        def __getitem__(self, sl):
            return _Arr(len(range(*sl.indices(self.n))))

        def repeat_interleave(self, count, dim=0):
            return _Arr(self.n * count)

    from assistlabel.engines.sam3 import Sam3Engine

    engine = Sam3Engine()
    engine._fast_vision_repeat = True
    vision = SimpleNamespace(
        fpn_hidden_states=[_Arr(3) for _ in range(4)],
        fpn_position_encoding=[_Arr(3) for _ in range(4)],
    )
    out = engine._group_vision(vision, 0, 2, 4)
    assert [x.n for x in out.fpn_hidden_states] == [2, 2, 8, 2]
    assert [x.n for x in out.fpn_position_encoding] == [2, 2, 8, 2]
    # single image, single prompt stays zero-copy slices
    out1 = engine._group_vision(vision, 1, 2, 1)
    assert [x.n for x in out1.fpn_hidden_states] == [1, 1, 1, 1]
    engine._fast_vision_repeat = False
    out2 = engine._group_vision(vision, 0, 2, 3)
    assert [x.n for x in out2.fpn_hidden_states] == [6, 6, 6, 6]


def test_merge_shards_is_idempotent_with_root_journal(tmp_path):
    import json

    from assistlabel.runner import merge_shards

    out = tmp_path / "out"
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "detect": {"classes": {"car": "car"}},
    }), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    for shard_i, names in enumerate((["s0_a.png", "s0_b.png"], ["s1_a.png"])):
        sdir = out / "shards" / f"shard_{shard_i}"
        sdir.mkdir(parents=True)
        for name in names:
            fragment_store_append(
                sdir / "annotations.jsonl",
                {
                    "image": {"file_name": name, "width": 8, "height": 6},
                    "annotations": [{
                        "category_id": 1, "segmentation": [], "bbox": [0, 0, 1, 1],
                        "area": 1, "iscrowd": 0, "score": 0.9,
                    }],
                    "ontology_hash": __import__("assistlabel.runner", fromlist=["_ontology_hash"])._ontology_hash(cfg),
                },
            )
    stats1 = merge_shards(cfg)
    assert stats1["detect_images"] == 3
    coco1 = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    stats2 = merge_shards(cfg)
    assert stats2["detect_images"] == 3
    coco2 = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert coco2 == coco1
    assert sorted(im["file_name"] for im in coco2["images"]) == ["s0_a.png", "s0_b.png", "s1_a.png"]


def test_auto_detect_batching_keeps_decode_batch_bounded(tmp_path):
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "detect": {"classes": {"car": "car"}},
    })

    def engine(mem_gb, params):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(mem_gb * 1024 ** 3)
            ))
        )
        return SimpleNamespace(_torch=fake_torch, device="cuda", params=params)

    e = engine(80, {"prompt_batch": 8})
    _auto_detect_batching(cfg, e, 22)
    assert e.params["decode_batch"] == 16
    assert e.params["prompt_batch"] == 22


def test_depth_phase_uses_preprocessed_pipeline(tmp_path):
    import io

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDepthEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.runner import _run_depth_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {
            "model": "mock-depth", "device": "cpu", "batch_size": 2,
            "prefetch": 4, "prefetch_workers": 2, "write_workers": 1,
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _PrepDepth(MockDepthEngine):
        def __init__(self):
            super().__init__()
            self.preprocessed = 0
            self.rounds = 0

        def preprocess_image(self, image_rgb):
            self.preprocessed += 1
            h, w = image_rgb.shape[:2]
            return SimpleNamespace(shape=(3, h, w)), (h, w)

        def infer_batch_preprocessed(self, items):
            self.rounds += 1
            outs = []
            for _tensor, (h, w) in items:
                outs.append({"depth_m": np.full((h, w), 5.0, np.float32)})
            return outs

        def infer_batch(self, images, **params):
            raise AssertionError("preprocessed path should be used")

    images = scan_images(raw)
    engine = _PrepDepth()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=4)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=4)
        failed = _run_depth_phase(cfg, engine, images, manifest, report, progress, pid)
    assert failed == 0 and report.processed == 4
    assert engine.preprocessed == 4 and engine.rounds == 2
    for im in images:
        assert manifest.is_done(str(im), "depth")


def test_sam3_vision_shape_bucket_compile_wrapper():
    from assistlabel.engines.sam3 import _ShapeBucketCompiledCall

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    eager = []
    compiled = []

    def fn(pixel_values=None):
        eager.append(tuple(pixel_values.shape))
        return "eager"

    def compile_fn(target, dynamic=False, mode="default"):
        assert dynamic is False
        def run(pixel_values=None):
            compiled.append(tuple(pixel_values.shape))
            return "compiled"
        return run

    wrapper = _ShapeBucketCompiledCall(fn, compile_fn)
    a = _FakeTensor((8, 3, 1008, 1008))
    b = _FakeTensor((4, 3, 1008, 1008))
    assert wrapper(pixel_values=a) == "compiled"
    assert wrapper(pixel_values=a) == "compiled"
    assert len(compiled) == 2 and eager == []
    assert wrapper(pixel_values=b) == "eager"
    assert len(compiled) == 2 and len(eager) == 1

    def failing(target, **kw):
        raise RuntimeError("compile failed")
    fb = _ShapeBucketCompiledCall(fn, failing)
    assert fb(pixel_values=a) == "eager"
    assert fb(pixel_values=a) == "eager"


def test_depth_phase_keeps_multiple_write_batches_in_flight(tmp_path):
    import io

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel import runner as R
    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDepthEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.runner import _run_depth_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(8):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {
            "model": "mock-depth", "device": "cpu", "batch_size": 2,
            "prefetch": 4, "prefetch_workers": 1, "write_workers": 2,
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    max_seen = [0]
    orig = R._DepthPhase._enforce_write_backpressure

    def spy(self):
        max_seen[0] = max(max_seen[0], len(self.write_futs))
        return orig(self)

    R._DepthPhase._enforce_write_backpressure = spy
    try:
        images = scan_images(raw)
        engine = MockDepthEngine()
        manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
        report = RunReport(total=8)
        progress = Progress(console=Console(file=io.StringIO()))
        with progress:
            pid = progress.add_task("depth", total=8)
            failed = _run_depth_phase(
                cfg, engine, images, manifest, report, progress, pid
            )
    finally:
        R._DepthPhase._enforce_write_backpressure = orig
    assert failed == 0 and report.processed == 8
    # 8 images / batch 2: writes are submitted without waiting for the
    # previous batch to finish, so > 1 batch can be pending.
    assert max_seen[0] >= 4


def test_depth_phase_buckets_nonconsecutive_shapes(tmp_path):
    import io

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDepthEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.runner import _run_depth_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    sizes = [(30, 40), (40, 30)] * 4
    for i, (h, w) in enumerate(sizes):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((h, w, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {
            "model": "mock-depth", "device": "cpu",
            "batch_size": 2, "prefetch": 6, "write_workers": 1,
            "prefetch_workers": 1,
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _RecordingDepth(MockDepthEngine):
        def __init__(self):
            super().__init__()
            self.batches = []

        def infer_batch(self, images, **params):
            self.batches.append([im.shape[:2] for im in images])
            return super().infer_batch(images, **params)

    images = scan_images(raw)
    engine = _RecordingDepth()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=len(images))
        failed = _run_depth_phase(cfg, engine, images, manifest, report, progress, pid)
    assert failed == 0 and report.processed == 8
    # Interleaved portrait/landscape images are bucketed: every batch has 2
    # images of one shape instead of 8 single-image batches.
    assert len(engine.batches) == 4
    for batch in engine.batches:
        assert len(batch) == 2 and batch[0] == batch[1]


def test_lazy_store_tracks_compaction_need(tmp_path):
    journal = tmp_path / "annotations.jsonl"
    frag = {
        "image": {"file_name": "a.png", "width": 8, "height": 6},
        "annotations": [], "ontology_hash": "h",
    }
    fragment_store_append(journal, frag)
    store = fragment_store_lazy(journal)
    assert store.needs_rewrite is False
    # overwriting an existing image creates a duplicate line needing compaction
    store.record_written("a.png", 0, 1, frag)
    assert store.needs_rewrite is True
    store2 = fragment_store_lazy(journal)
    store2.record_written("b.png", 0, 1, {
        "image": {"file_name": "b.png", "width": 8, "height": 6},
        "annotations": [],
    })
    assert store2.needs_rewrite is False
    # duplicate line already on disk is detected during indexing
    fragment_store_append(journal, frag)
    assert fragment_store_lazy(journal).needs_rewrite is True


def test_semantic_viz_fills_polygons_without_mask_buffer(tmp_path):
    from assistlabel.io.dataset import out_paths
    from assistlabel.runner import build_viz
    from assistlabel.viz.overlay import palette_color

    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((10, 10, 3), np.uint8))
    out = tmp_path / "out"
    out.mkdir()
    coco = {
        "categories": [{"id": 1, "name": "car", "supercategory": ""}],
        "images": [{"id": 1, "file_name": "a.png", "width": 10, "height": 10}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1,
            "segmentation": [[2, 2, 7, 2, 7, 7, 2, 7]],
            "bbox": [2, 2, 5, 5], "area": 25, "iscrowd": 0, "score": 0.9,
        }],
    }
    import json
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(out)},
    })
    counts = build_viz(cfg, ["semantic"], workers=1)
    assert counts == {"depth": 0, "detect": 0, "semantic": 1}
    jpg = cv2.imread(str(out / "semantic_viz" / "a.jpg"))
    # interior pixel is the class palette color (BGR, JPEG-lossy), outside black
    assert int(np.max(np.abs(
        jpg[4, 4].astype(int) - np.array(palette_color(1), dtype=int)
    ))) <= 30
    assert int(jpg[0, 0].max()) <= 5


def test_coco_bbox_from_contours_and_rle_matches_projection():
    from assistlabel.core.geometry import (
        mask_to_coco_segmentation,
        mask_to_coco_segmentation_with_bbox,
    )
    from assistlabel.io.annotations import rle_bbox, rle_encode

    rng = np.random.default_rng(4)
    mask = np.zeros((60, 80), dtype=bool)
    mask[5:9, 3:10] = True
    mask[20:45, 30:52] = True
    mask[25:30, 60:61] = True  # narrow single-column component
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    expected = [float(cols[0]), float(rows[0]),
                float(cols[-1] - cols[0] + 1), float(rows[-1] - rows[0] + 1)]
    seg, area = mask_to_coco_segmentation(mask)
    seg2, area2, bbox = mask_to_coco_segmentation_with_bbox(mask)
    assert seg2 == seg and area2 == area and bbox == expected
    rle = rle_encode(mask)
    assert rle_bbox(rle) == expected
    empty_seg, _empty_area, empty_bbox = mask_to_coco_segmentation_with_bbox(
        np.zeros((10, 10), dtype=bool)
    )
    assert empty_seg == [] and empty_bbox is None
    assert rle_bbox(rle_encode(np.zeros((10, 10), dtype=bool))) == [0.0, 0.0, 0.0, 0.0]


def test_quantize_reuses_precomputed_valid_mask():
    from assistlabel.io.depth_io import quantize_m_to_uint16

    depth = np.array([[0.0, np.nan, 5.0], [-1.0, 65.535, 200.0]], dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    a = quantize_m_to_uint16(depth)
    b = quantize_m_to_uint16(depth, valid=valid)
    assert np.array_equal(a, b)
    assert b[0, 0] == 0 and b[0, 1] == 0 and b[1, 0] == 0
    assert b[1, 1] == 65535


def test_auto_decode_batch_scales_with_free_vram(tmp_path):
    from assistlabel.runner import _auto_detect_batching

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "detect": {"classes": {"car": "car"}},
    })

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
            _torch=SimpleNamespace(cuda=cuda), device="cuda", params={"prompt_batch": 8}
        )

    e64 = engine(60)
    _auto_detect_batching(cfg, e64, 22)
    assert e64.params["decode_batch"] == 64
    e32 = engine(30)
    _auto_detect_batching(cfg, e32, 22)
    assert e32.params["decode_batch"] == 32
    e16 = engine(10)
    _auto_detect_batching(cfg, e16, 22)
    assert e16.params["decode_batch"] == 16


def test_detect_decode_batch_config_overrides_auto():
    from assistlabel.runner import _DetectInference

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": "/tmp/raw", "out_dir": "/tmp/out"},
        "detect": {"classes": {"car": "car"}, "decode_batch": 32},
    })
    assert cfg.detect.decode_batch == 32
    engine = SimpleNamespace(params={})
    _DetectInference(cfg, engine, ["car"], 0.5)
    assert engine.params["decode_batch"] == 32


def test_detect_phase_prewarms_prompts_before_prefetch(tmp_path):
    import io

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDetectEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.runner import _run_detect_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu", "image_batch": 2,
            "classes": {"car": "car"},
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _WarmEngine(MockDetectEngine):
        def __init__(self):
            super().__init__()
            self.events = []

        def prewarm_prompts(self, prompts):
            self.events.append(("prewarm", list(prompts)))

        def prepare_images(self, rgbs):
            self.events.append(("prepare", len(rgbs)))
            return {"pixel_values": np.zeros((len(rgbs), 3, 4, 4), np.float32)}

        def infer_many_prepared(self, prepared, prompts, **kwargs):
            self.events.append(("infer", len(prompts)))
            n = int(prepared["pixel_values"].shape[0])
            return [MockDetectEngine.infer(
                self, np.zeros((4, 4, 3), np.uint8), prompts=prompts, **kwargs
            ) for _ in range(n)]

    engine = _WarmEngine()
    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=2)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=2)
        failed = _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert failed == 0 and report.processed == 2
    assert engine.events[0] == ("prewarm", ["car"])


def test_parallel_tasks_run_depth_and_detect_concurrently(tmp_path, monkeypatch):
    import threading

    from assistlabel import runner as R
    from assistlabel.engines.mock import MockDepthEngine, MockDetectEngine
    from assistlabel.runner import run_pipeline

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "parallel_tasks": True,
        "depth": {"model": "mock-depth", "device": "cpu", "batch_size": 4},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    depth_started = threading.Event()
    detect_started = threading.Event()
    orig_depth = MockDepthEngine.infer_batch
    orig_detect = MockDetectEngine.infer

    def depth_infer(self, images, **params):
        depth_started.set()
        assert detect_started.wait(timeout=3.0), "detect phase did not start"
        return orig_depth(self, images, **params)

    def detect_infer(self, image_rgb, **params):
        detect_started.set()
        assert depth_started.wait(timeout=3.0), "depth phase did not start"
        return orig_detect(self, image_rgb, **params)

    monkeypatch.setattr(MockDepthEngine, "infer_batch", depth_infer)
    monkeypatch.setattr(MockDetectEngine, "infer", detect_infer)
    report = R.run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0
    assert report.processed == 8  # 4 depth + 4 detect
    out = cfg.dataset.out_dir
    assert len(list((out / "depth").glob("*.png"))) == 4
    import json
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 4 and len(coco["annotations"]) == 4


def test_detect_phase_ingests_on_background_thread(tmp_path):
    import io
    import threading

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel import runner as R
    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDetectEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.runner import _run_detect_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu", "image_batch": 2,
            "write_workers": 2, "classes": {"car": "car"},
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    names = []
    orig = R._DetectPhase._ingest

    def spy(self, done):
        names.append(threading.current_thread().name)
        return orig(self, done)

    R._DetectPhase._ingest = spy
    try:
        images = scan_images(raw)
        engine = MockDetectEngine()
        manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
        report = RunReport(total=4)
        progress = Progress(console=Console(file=io.StringIO()))
        with progress:
            pid = progress.add_task("detect", total=4)
            failed = _run_detect_phase(
                cfg, engine, images, manifest, report, progress, pid,
                ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
            )
    finally:
        R._DetectPhase._ingest = orig
    assert failed == 0 and report.processed == 4
    assert names and all(name != "MainThread" for name in names)


def test_effective_depth_batch_size_auto_by_vram(tmp_path):
    from assistlabel.runner import _effective_depth_batch_size

    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {},
    }), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    def engine(mem_gb):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(mem_gb * 1024 ** 3)
            ))
        )
        return SimpleNamespace(_torch=fake_torch, device="cuda")

    assert _effective_depth_batch_size(cfg.depth, engine(80), True) == 8
    assert _effective_depth_batch_size(cfg.depth, engine(24), True) == 8
    assert _effective_depth_batch_size(cfg.depth, engine(12), True) == 4
    assert _effective_depth_batch_size(cfg.depth, engine(4), True) == 2
    # non-preprocessed engines keep the configured default
    assert _effective_depth_batch_size(cfg.depth, engine(80), False) == 4
    # explicit config always wins
    cfg.depth.batch_size = 3
    assert _effective_depth_batch_size(cfg.depth, engine(80), True) == 3


def test_effective_depth_prefetch_auto_tuning(tmp_path):
    from assistlabel.runner import _effective_depth_prefetch

    auto_path = tmp_path / "run.yaml"
    auto_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {},
    }), encoding="utf-8")
    cfg = load_run_config(auto_path)
    expected = (
        (max(4, 8), max(2, 4)) if (os.cpu_count() or 4) >= 16 else (4, 2)
    )
    assert _effective_depth_prefetch(cfg.depth, preprocess_mode=True) == expected
    # non-preprocessed engines keep the configured defaults
    assert _effective_depth_prefetch(cfg.depth, preprocess_mode=False) == (4, 2)
    cfg.depth.prefetch = 3
    cfg.depth.prefetch_workers = 1
    assert _effective_depth_prefetch(cfg.depth, preprocess_mode=True) == (3, 1)


def test_verify_parallel_workers_matches_sequential(tmp_path):
    from assistlabel.runner import run_pipeline
    from assistlabel.verify import verify_outputs

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((24, 32, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    run_pipeline(cfg, ["depth", "detect"], resume=False)
    seq = verify_outputs(cfg)
    par = verify_outputs(cfg, workers=3)
    assert par == seq == []
    # corrupt one depth PNG and change one source image; both modes agree
    out = cfg.dataset.out_dir
    pngs = sorted((out / "depth").glob("*.png"))
    pngs[0].write_bytes(b"broken")
    cv2.imwrite(str(raw / "img1.png"), np.full((24, 32, 3), 200, np.uint8))
    seq = verify_outputs(cfg, workers=1)
    par = verify_outputs(cfg, workers=3)
    assert par == seq and seq
    assert {(i.kind, i.image) for i in seq} >= {
        ("corrupt", str(raw / "img0.png")),
        ("stale", str(raw / "img1.png")),
    }


def test_da3_shape_bucket_compile_wrapper():
    from assistlabel.engines.depth_anything3 import _ShapeBucketCompiledForward

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    calls = []
    compiled_calls = []

    def compiled_fn(*args, **kwargs):
        compiled_calls.append(tuple(a.shape for a in args))
        return "compiled"

    def compile_fn(fn, dynamic=False, mode="default"):
        assert dynamic is False

        def compiled(*args, **kwargs):
            return compiled_fn(*args, **kwargs)
        return compiled

    fn = lambda *args, **kwargs: (calls.append(args), "eager")[1]
    wrapper = _ShapeBucketCompiledForward(fn, compile_fn)
    a = (_FakeTensor((2, 3, 504, 504)),)
    b = (_FakeTensor((1, 3, 504, 504)),)
    assert wrapper(*a) == "compiled"
    assert wrapper(*a) == "compiled"
    assert len(compiled_calls) == 2 and calls == []
    assert wrapper(*b) == "eager"
    assert len(compiled_calls) == 2 and len(calls) == 1

    def failing_compile(fn, **kw):
        raise RuntimeError("compile failed")
    fallback = _ShapeBucketCompiledForward(fn, failing_compile)
    assert fallback(*a) == "eager"
    assert fallback(*a) == "eager"


def test_streaming_coco_merge_matches_in_memory_merge(tmp_path):
    import json

    from assistlabel.io.annotations import (
        coco_merge_fragments_streamed,
        coco_save,
    )

    cats = [
        {"id": 1, "name": "car", "supercategory": ""},
        {"id": 2, "name": "person", "supercategory": ""},
    ]
    old = {
        "info": {"description": "old"},
        "images": [
            {"id": 5, "file_name": "old1.png", "width": 10, "height": 8},
            {"id": 9, "file_name": "old2.png", "width": 10, "height": 8},
            {"id": 12, "file_name": "old3.png", "width": 10, "height": 8},
        ],
        "annotations": [
            {"id": 40, "image_id": 5, "category_id": 1,
             "segmentation": [], "bbox": [1, 1, 2, 2], "area": 4,
             "iscrowd": 0, "score": 0.9},
            {"id": 44, "image_id": 9, "category_id": 2,
             "segmentation": [], "bbox": [2, 2, 2, 2], "area": 4,
             "iscrowd": 0, "score": 0.8},
            {"id": 47, "image_id": 12, "category_id": 1,
             "segmentation": [], "bbox": [3, 3, 2, 2], "area": 4,
             "iscrowd": 0, "score": 0.7},
        ],
        "categories": cats,
    }
    fragments = {
        "new1.png": {
            "image": {"file_name": "new1.png", "width": 20, "height": 16},
            "annotations": [{
                "category_id": 2, "segmentation": [], "bbox": [1, 1, 3, 3],
                "area": 9, "iscrowd": 0, "score": 0.95,
            }],
        },
        "old1.png": {
            "image": {"file_name": "old1.png", "width": 12, "height": 9},
            "annotations": [{
                "category_id": 1, "segmentation": [], "bbox": [0, 0, 4, 4],
                "area": 16, "iscrowd": 0, "score": 0.85,
            }],
        },
    }
    for drop in (set(), {"old2.png"}):
        # header-first and legacy (annotations before images) layouts
        for order in ("header", "legacy"):
            path = tmp_path / f"old_{order}_{len(drop)}.json"
            ordered = old if order == "header" else {
                "images": old["images"], "annotations": old["annotations"],
                "categories": old["categories"], "info": old["info"],
            }
            path.write_text(json.dumps(ordered), encoding="utf-8")
            ref = json.loads(json.dumps(old))
            ref["categories"] = cats
            apply_fragments_to_coco(ref, fragments, drop_names=drop)
            coco_save(ref, tmp_path / "ref.json")
            coco_merge_fragments_streamed(path, fragments, cats, drop_names=drop)
            assert json.loads(path.read_text(encoding="utf-8")) == json.loads(
                (tmp_path / "ref.json").read_text(encoding="utf-8")
            )


def test_fragment_journal_writer_persistent_handle(tmp_path):
    from assistlabel.io.annotations import FragmentJournalWriter

    p = tmp_path / "annotations.jsonl"
    p.write_text('{"image": {"file_name": "torn.png"}, "annotations": [',
                 encoding="utf-8")
    writer = FragmentJournalWriter(p)
    try:
        frag_a = {"image": {"file_name": "a.png", "width": 2, "height": 2},
                  "annotations": []}
        frag_b = {"image": {"file_name": "b.png", "width": 2, "height": 2},
                  "annotations": []}
        pos_a = writer.append_many([frag_a])
        pos_b = writer.append_many([frag_b])
    finally:
        writer.close()
    store = fragment_store_lazy(p)
    assert store["a.png"] == frag_a and store["b.png"] == frag_b
    assert len(pos_a) == 1 and len(pos_b) == 1


def test_mask_depth_stats_crops_to_mask_bbox():
    from assistlabel.fusion.box_depth import mask_depth_stats

    depth = np.arange(40 * 40, dtype=np.float32).reshape(40, 40)
    depth[5:10, 25:35] = 0.0  # invalid region inside mask
    mask = np.zeros((40, 40), dtype=bool)
    mask[4:14, 24:36] = True
    stats = mask_depth_stats(depth, mask=mask)
    region = mask & (depth > 0)
    values = depth[region]
    assert stats["depth_median_m"] == round(float(np.median(values)), 3)
    assert stats["depth_min_m"] == round(float(values.min()), 3)
    assert stats["depth_max_m"] == round(float(values.max()), 3)
    assert stats["valid_ratio"] == round(
        float(values.size) / float(np.count_nonzero(mask)), 4
    )


def test_hub_prefers_any_local_cache_before_network(tmp_path, monkeypatch):
    from assistlabel import hub

    ms = tmp_path / "ms"
    hf = tmp_path / "hf"
    ms.mkdir()
    hf.mkdir()
    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms))
    monkeypatch.setenv("HF_HUB_CACHE", str(hf))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hf))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    snapshot = hf / "models--orbit--x" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(hub, "has_modelscope", lambda: True)
    monkeypatch.setattr(hub, "_ms_snapshot", lambda rid: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(hub, "_ms_file", lambda rid, fn: (_ for _ in ()).throw(AssertionError("network")))
    assert hub.resolve_model_dir("orbit/x", "", hub.SOURCE_AUTO) == str(snapshot)
    assert hub.resolve_model_dir_files(
        "orbit/x", "", ["config.json", "model.safetensors"], hub.SOURCE_AUTO
    ) == str(snapshot)

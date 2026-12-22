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
    from assistlabel.core.resources import available_cpu_count, max_auto_workers
    cpu = available_cpu_count() // max(1, int(os.environ.get("ASSISTLABEL_CPU_SHARDS", "1")))
    assert _effective_write_workers(cfg2.depth) == max(2, min(max_auto_workers(cpu), cpu // 2))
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
        "compat_exports": True,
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

    assert _effective_depth_batch_size(cfg.depth, engine(80), True) == 32
    assert _effective_depth_batch_size(cfg.depth, engine(48), True) == 16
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
    from assistlabel.core.resources import available_cpu_count, max_auto_workers
    cpu = max(1, available_cpu_count() // max(1, int(os.environ.get("ASSISTLABEL_CPU_SHARDS", "1"))))
    if cpu >= 16:
        cap = max_auto_workers(cpu)
        workers = min(cap, max(4, cpu // 4))
        prefetch = max(4, min(cap, max(8, workers)))
        expected = (prefetch, workers)
    else:
        expected = (4, 2)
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


# -- 1.18.0 P0 optimizations -------------------------------------------------
def test_detect_prepared_batch_drops_rgb_buffers():
    import queue as _queue
    import threading
    from pathlib import Path

    from assistlabel.runner import _DetectPhase

    class _PrepEngine:
        def prepare_images(self, rgbs):
            return {"pixel_values": np.zeros((len(rgbs), 3, 2, 2), np.float32)}

    phase = SimpleNamespace(
        engine=_PrepEngine(),
        _prep_stop=threading.Event(),
        _prepared_q=_queue.Queue(maxsize=2),
    )
    rgb_a = np.zeros((12, 16, 3), np.uint8)
    rgb_b = np.zeros((8, 10, 3), np.uint8)
    batch = [
        (Path("a.png"), rgb_a, None, "hash-a"),
        (Path("b.png"), rgb_b, None, "hash-b"),
        (Path("c.png"), None, ValueError("bad"), None),
    ]
    _DetectPhase._emit_prepared_batch(phase, batch)
    queued_batch, prepared = phase._prepared_q.get_nowait()
    assert prepared is not None
    assert queued_batch[0][1] == (12, 16)
    assert queued_batch[1][1] == (8, 10)
    assert isinstance(queued_batch[2][2], ValueError)
    assert all(
        not isinstance(item[1], np.ndarray)
        for item in batch if item[2] is None
    )


def test_detect_prepared_oom_fallback_reloads_source(tmp_path):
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

    class _OOMEngine(MockDetectEngine):
        def __init__(self):
            super().__init__()
            self.reloaded = []

        def prepare_images(self, rgbs):
            return {"pixel_values": np.zeros((len(rgbs), 3, 2, 2), np.float32)}

        def infer_many_prepared(self, prepared, prompts, **kwargs):
            raise RuntimeError("CUDA out of memory")

        def infer(self, image_rgb, prompts=None, **params):
            self.reloaded.append(image_rgb.shape)
            return super().infer(image_rgb, prompts=prompts, **params)

    images = scan_images(raw)
    engine = _OOMEngine()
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
    assert sorted(engine.reloaded) == [(20, 24, 3), (20, 24, 3)]
    assert manifest.is_done(str(images[0]), "detect")


def test_depth_raw_writer_resizes_in_worker_and_quantize_inplace(tmp_path):
    from assistlabel.io.dataset import out_paths
    from assistlabel.io.depth_io import (
        quantize_m_to_uint16,
        read_depth_png,
    )
    from assistlabel.runner import make_depth_writer

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "da3-metric-L"},
    })
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    img_path = raw / "a.png"
    cv2.imwrite(str(img_path), np.zeros((20, 24, 3), np.uint8))
    depth_raw = np.full((4, 6), 5.0, dtype=np.float32)
    extra = make_depth_writer(cfg)(
        img_path, {"depth_m": depth_raw, "original_size": (20, 24)}
    )
    assert extra["depth_height"] == 20 and extra["depth_width"] == 24
    loaded = read_depth_png(
        out_paths(cfg.dataset.out_dir, img_path, cfg.dataset.image_dir)["depth_png"]
    )
    assert loaded.shape == (20, 24)
    assert loaded[10, 12] == pytest.approx(5.0, abs=1e-3)

    a = np.array([[1.5, 2.5]], dtype=np.float32)
    b = np.array([[1.5, 2.5]], dtype=np.float32)
    out_inplace = quantize_m_to_uint16(a, inplace=True)
    out_copy = quantize_m_to_uint16(b)
    assert np.array_equal(out_inplace, out_copy)
    assert a[0, 0] == pytest.approx(1500.0)  # input buffer reused/mutated
    assert b[0, 0] == pytest.approx(1.5)     # default keeps caller's array
    ro = np.full((2, 2), 1.0, np.float32)
    ro.flags.writeable = False
    assert np.array_equal(
        quantize_m_to_uint16(ro, inplace=True),
        quantize_m_to_uint16(np.full((2, 2), 1.0, np.float32)),
    )


def test_da3_format_results_raw_keeps_process_resolution():
    from assistlabel.engines.depth_anything3 import DepthAnything3Engine

    engine = DepthAnything3Engine("depth-anything/DA3METRIC-LARGE")
    fake = SimpleNamespace(depth=[np.ones((7, 9), np.float32)])
    raw = engine._format_results(fake, [(20, 24)], resize=False)[0]
    assert raw["depth_m"].shape == (7, 9)
    assert raw["original_size"] == (20, 24)
    full = engine._format_results(fake, [(20, 24)])[0]
    assert full["depth_m"].shape == (20, 24)
    assert "original_size" not in full


def test_depth_phase_uses_raw_engine_and_background_manifest_save(tmp_path, monkeypatch):
    import io
    import threading

    from rich.console import Console
    from rich.progress import Progress

    from assistlabel.core.pipeline import Manifest, RunReport
    from assistlabel.engines.mock import MockDepthEngine
    from assistlabel.io.dataset import out_paths, scan_images
    from assistlabel.io.depth_io import imread_unchanged
    from assistlabel.runner import _run_depth_phase

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu", "batch_size": 2,
                  "prefetch": 2, "prefetch_workers": 1, "write_workers": 1},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _RawDepth(MockDepthEngine):
        def __init__(self):
            super().__init__()
            self.raw_calls = 0

        def preprocess_image(self, image_rgb):
            h, w = image_rgb.shape[:2]
            return SimpleNamespace(shape=(3, h, w)), (h, w)

        def infer_batch_preprocessed(self, items):
            raise AssertionError("raw path preferred when available")

        def infer_batch_preprocessed_raw(self, items):
            self.raw_calls += 1
            return [
                {"depth_m": np.full((4, 6), 5.0, np.float32),
                 "original_size": (int(h), int(w))}
                for _t, (h, w) in items
            ]

    seen_threads = []
    orig_maybe_save = Manifest.maybe_save

    def spy_maybe_save(self, interval=5.0):
        seen_threads.append(threading.current_thread().name)
        return orig_maybe_save(self, interval)

    monkeypatch.setattr(Manifest, "maybe_save", spy_maybe_save)
    images = scan_images(raw)
    engine = _RawDepth()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=2)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=2)
        failed = _run_depth_phase(cfg, engine, images, manifest, report, progress, pid)
    assert failed == 0 and report.processed == 2 and engine.raw_calls == 1
    for im in images:
        assert manifest.is_done(str(im), "depth")
        p = out_paths(cfg.dataset.out_dir, im, cfg.dataset.image_dir)["depth_png"]
        assert imread_unchanged(p).shape == (20, 24)
    assert any(t.startswith("assistlabel-depth-manifest") for t in seen_threads)


def test_compact_json_artifacts_and_large_token_chunk_growth(tmp_path):
    import json

    from assistlabel.core.pipeline import Manifest
    from assistlabel.io.annotations import (
        FragmentJournalWriter,
        coco_load,
        coco_save,
        iter_coco,
    )

    coco = {
        "categories": [{"id": 1, "name": "car", "supercategory": ""}],
        "images": [{"id": 1, "file_name": "a.png", "width": 10, "height": 8}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1,
            "segmentation": [[1.5, 2.5, 3.5, 4.5, 5.5, 6.5]],
            "bbox": [1.5, 2.5, 4.0, 4.0], "area": 9.0,
            "iscrowd": 0, "score": 0.9,
        }],
    }
    p = tmp_path / "annotations.json"
    coco_save(coco, p)
    raw_text = p.read_text(encoding="utf-8")
    assert '": ' not in raw_text and ", " not in raw_text
    assert coco_load(p) == coco

    jp = tmp_path / "annotations.jsonl"
    writer = FragmentJournalWriter(jp)
    try:
        writer.append_many([{"image": {"file_name": "a.png", "width": 10},
                             "annotations": []}])
    finally:
        writer.close()
    jtext = jp.read_text(encoding="utf-8")
    assert '": ' not in jtext and ", " not in jtext

    m = Manifest(tmp_path / "manifest.jsonl")
    m.mark("a.png", "depth", "done", seconds=0.5)
    m.save()
    mtext = (tmp_path / "manifest.jsonl").read_text(encoding="utf-8")
    assert '": ' not in mtext and ", " not in mtext

    big = {"images": [], "annotations": [], "categories": [],
           "info": {"blob": "x" * 5000}}
    bp = tmp_path / "big.json"
    bp.write_text(json.dumps(big), encoding="utf-8")
    seen = {}
    for event, key, value in iter_coco(bp, chunk_size=16):
        if event == "value" and key == "info":
            seen[key] = value
    assert seen["info"] == {"blob": "x" * 5000}


def test_streaming_merge_header_fast_path_preserves_extras_and_matches(tmp_path):
    import json

    from assistlabel.io.annotations import (
        apply_fragments_to_coco,
        coco_merge_fragments_streamed,
        coco_save,
    )

    cats = [{"id": 1, "name": "car", "supercategory": ""}]
    old = {
        "categories": cats,
        "images": [
            {"id": 5, "file_name": "old1.png", "width": 10, "height": 8},
            {"id": 9, "file_name": "old2.png", "width": 10, "height": 8},
        ],
        "annotations": [
            {"id": 40, "image_id": 5, "category_id": 1,
             "segmentation": [], "bbox": [1, 1, 2, 2], "area": 4,
             "iscrowd": 0, "score": 0.9},
            {"id": 44, "image_id": 9, "category_id": 1,
             "segmentation": [], "bbox": [2, 2, 2, 2], "area": 4,
             "iscrowd": 0, "score": 0.8},
        ],
        "info": {"description": "preserve me"},
    }
    fragments = {
        "new1.png": {
            "image": {"file_name": "new1.png", "width": 20, "height": 16},
            "annotations": [{
                "category_id": 1, "segmentation": [], "bbox": [1, 1, 3, 3],
                "area": 9, "iscrowd": 0, "score": 0.95,
            }],
        }
    }
    src = tmp_path / "old.json"
    coco_save(old, src)
    ref = json.loads(json.dumps(old))
    apply_fragments_to_coco(ref, fragments)
    coco_save(ref, tmp_path / "ref.json")
    coco_merge_fragments_streamed(src, fragments, cats)
    assert json.loads(src.read_text(encoding="utf-8")) == json.loads(
        (tmp_path / "ref.json").read_text(encoding="utf-8")
    )


def test_validate_single_coco_pass_and_auto_workers(tmp_path, monkeypatch):
    import json

    from assistlabel import cli
    from assistlabel import qa
    from assistlabel.io.annotations import coco_empty_store, coco_upsert_image

    out = tmp_path / "out"
    out.mkdir()
    coco = coco_empty_store(["car"])
    ids = [coco_upsert_image(coco, f"img{i}.png", 10, 10) for i in range(3)]
    for n, (iid, score) in enumerate(zip(ids, [0.8, 0.65, 0.95]), start=1):
        coco["annotations"].append({
            "id": n, "image_id": iid, "category_id": 1,
            "segmentation": [], "bbox": [0, 0, 2, 2], "area": 4,
            "iscrowd": 0, "score": score,
        })
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")

    calls = []
    orig = qa.iter_coco

    def spy(path, *args, **kwargs):
        calls.append(str(path))
        yield from orig(path, *args, **kwargs)

    monkeypatch.setattr(qa, "iter_coco", spy)
    stats, review = qa.collect_stats_and_review(out, n=2, seed=3)
    assert len(calls) == 1
    assert stats == qa.collect_stats(out, coco=coco)
    assert review == qa.sample_review_list(out, n=2, seed=3, coco=coco)
    from assistlabel.core.resources import available_cpu_count, max_auto_workers
    cpu = available_cpu_count()
    expected = max(2, min(max_auto_workers(cpu), cpu // 2))
    assert cli._auto_workers(0) == expected
    assert cli._auto_workers(3) == 3


def test_stream_overlap_auto_and_param_reset(tmp_path, monkeypatch):
    from assistlabel.core.registry import ModelRegistry
    from assistlabel.runner import _load_engine

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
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
            _torch=SimpleNamespace(cuda=cuda), device="cuda",
            params={"prompt_batch": 8},
        )

    monkeypatch.delenv("ASSISTLABEL_STREAM_OVERLAP", raising=False)
    e60 = engine(60)
    _auto_detect_batching(cfg, e60, 22)
    assert e60.params["stream_overlap"] is True
    e10 = engine(10)
    _auto_detect_batching(cfg, e10, 22)
    assert e10.params["stream_overlap"] is False

    cfg.detect.stream_overlap = False
    e60b = engine(60)
    _auto_detect_batching(cfg, e60b, 22)
    assert e60b.params["stream_overlap"] is False

    cfg.detect.stream_overlap = None
    monkeypatch.setenv("ASSISTLABEL_STREAM_OVERLAP", "0")
    e60c = engine(60)
    _auto_detect_batching(cfg, e60c, 22)
    assert e60c.params["stream_overlap"] is False
    monkeypatch.setenv("ASSISTLABEL_STREAM_OVERLAP", "1")
    e10b = engine(10)
    _auto_detect_batching(cfg, e10b, 22)
    assert e10b.params["stream_overlap"] is True

    monkeypatch.setattr("assistlabel.runner._ENGINE_CACHE", {})
    from assistlabel.runner import build_engine

    stale = build_engine("mock_detect", "", {})
    stale.params.update({
        "prompt_batch": 99, "decode_batch": 64, "stream_overlap": True,
    })
    _load_engine(None, ModelRegistry.load(), "mock-detect", "cpu", False, "auto")
    assert "prompt_batch" not in stale.params
    assert "decode_batch" not in stale.params
    assert "stream_overlap" not in stale.params


def test_sam3_overlap_streams_cached_per_device():
    from assistlabel.engines.sam3 import Sam3Engine

    created = []

    def make_stream(device=None):
        obj = object()
        created.append(device)
        return obj

    engine = Sam3Engine()
    engine._torch = SimpleNamespace(cuda=SimpleNamespace(Stream=make_stream))
    a = engine._get_overlap_streams("cuda:0")
    b = engine._get_overlap_streams("cuda:0")
    assert a is b and len(created) == 2
    c = engine._get_overlap_streams("cuda:1")
    assert c is not a and len(created) == 4


def test_cli_multi_gpu_forwards_parallel_tasks_and_cpu_budget(tmp_path, monkeypatch):
    """v3 coordinator pins devices, splits CPU budget, and uses worker mode."""
    from pathlib import Path

    from assistlabel import cli
    import assistlabel.runner as R
    from assistlabel.core.config import load_run_config
    from assistlabel.core.pipeline import RunReport

    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu"},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    cmds = []
    envs = []

    class _Proc:
        def __init__(self, cmd, env):
            self.cmd = cmd
            self.env = env
            self._polled = False

        def poll(self):
            if not self._polled:
                self._polled = True
                return None
            return 0

    class _Log:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class _FakeStore:
        def work_status(self):
            return {"total": 1, "pending": 1, "claimed": 0, "done": 0}

        def requeue_owner(self, owner):
            return 0

        def release(self):
            pass

    def fake_popen(cmd, **kwargs):
        cmds.append(cmd)
        envs.append(kwargs.get("env", {}))
        return _Proc(cmd, kwargs.get("env", {}))

    real_open = open

    def fake_open(path, *a, **k):
        if "workers" in Path(path).parts and str(path).endswith(".log"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            return _Log()
        return real_open(path, *a, **k)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(
        R, "initialize_dynamic_run",
        lambda *a, **k: {
            "store": _FakeStore(), "total_items": 1, "skipped": 0,
            "pending_by_task": {"depth": [raw / "a.png"]},
            "redo": set(),
        },
    )
    monkeypatch.setattr(
        R, "finalize_dynamic_run",
        lambda *a, **k: RunReport(total=1, processed=1, failed=0),
    )
    cli._run_multi_gpu(
        cfg_path, cfg, gpus=2, tasks=None, resume=True, limit=None,
        redo_detect=False, redo_depth=False, force=False, wait_lock=0.0,
        parallel_tasks=True,
    )
    assert len(cmds) == 2
    assert all("--worker-id" in cmd for cmd in cmds)
    assert all("--shard-count" not in cmd for cmd in cmds)
    assert all(env.get("ASSISTLABEL_CPU_SHARDS") == "2" for env in envs)
    assert envs[0].get("CUDA_VISIBLE_DEVICES") == "0"
    assert envs[1].get("CUDA_VISIBLE_DEVICES") == "1"
    expected_threads = str(cli._worker_cpu_threads(2))
    assert expected_threads == str(max(1, cli.available_cpu_count() // 2))
    assert all(
        env.get("OMP_NUM_THREADS") == expected_threads
        and env.get("MKL_NUM_THREADS") == expected_threads
        and env.get("OPENBLAS_NUM_THREADS") == expected_threads
        for env in envs
    )


def test_cpu_shards_divides_auto_worker_budget(tmp_path, monkeypatch):
    from assistlabel.runner import _effective_depth_prefetch

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth"},
    })
    monkeypatch.setenv("ASSISTLABEL_CPU_SHARDS", "4")
    from assistlabel.core.resources import available_cpu_count, max_auto_workers
    cpu = (available_cpu_count() or 4) // 4
    assert _effective_write_workers(cfg.depth) == max(2, min(max_auto_workers(cpu), cpu // 2))
    prefetch, workers = _effective_depth_prefetch(cfg.depth, True)
    if cpu >= 16:
        cap = max_auto_workers(cpu)
        expected_workers = min(cap, max(4, cpu // 4))
        expected_prefetch = max(4, min(cap, max(8, expected_workers)))
        assert (prefetch, workers) == (expected_prefetch, expected_workers)
    else:
        assert (prefetch, workers) == (4, 2)


def test_detect_writer_skips_out_paths_without_fuse_depth(tmp_path, monkeypatch):
    import assistlabel.runner as R

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "detect": {"classes": {"car": "car"}, "fuse_depth": False},
    })
    monkeypatch.setattr(
        R, "out_paths",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("out_paths called")),
    )
    write = make_detect_writer(cfg, [("car", "car")], {"car": 1})
    det = Detection(label="car", score=0.9, box=(1, 1, 5, 5),
                    mask=np.ones((10, 10), bool))
    frag = write(tmp_path / "raw" / "a.png", (10, 10), [det])
    assert frag["image"]["file_name"] == "a.png"
    assert len(frag["annotations"]) == 1


def test_journal_metadata_prefix_and_raw_rewrite(tmp_path):
    import json

    from assistlabel.io.annotations import (
        _fragment_json,
        _parse_fragment_line,
        fragment_store_lazy,
        fragment_store_rewrite,
    )

    frag = {
        "image": {"file_name": "a.png", "width": 100, "height": 80},
        "annotations": [{
            "category_id": 1,
            "segmentation": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
            "bbox": [1.0, 2.0, 4.0, 4.0], "area": 8.0,
            "iscrowd": 0, "score": 0.9,
        }],
        "ontology_hash": "ont-1",
        "ontology_order_hash": "order-1",
    }
    line = (_fragment_json(frag) + "\n").encode("utf-8")
    assert line.rstrip().endswith(b"]}")  # annotations is the last key
    meta = _parse_fragment_line(line.rstrip())
    assert meta["image"] == frag["image"]
    assert meta["ontology_hash"] == "ont-1"
    assert meta["annotations"] == []  # metadata-only fast path

    journal = tmp_path / "annotations.jsonl"
    journal.write_bytes(line)
    store = fragment_store_lazy(journal)
    assert store.entry_meta("a.png") == ("ont-1", "order-1", 100, 80)
    assert store["a.png"] == frag

    # legacy layout (hashes after annotations) still indexes correctly
    legacy = {
        "image": {"file_name": "b.png", "width": 10, "height": 8},
        "annotations": [{"category_id": 1, "segmentation": []}],
        "ontology_hash": "old-ont",
        "ontology_order_hash": "old-order",
    }
    legacy_line = (json.dumps(legacy) + "\n").encode("utf-8")
    with open(journal, "ab") as f:
        f.write(legacy_line)
    store = fragment_store_lazy(journal)
    assert store.entry_meta("b.png") == (
        "old-ont", "old-order", 10, 8
    )
    assert store["b.png"] == legacy

    # compaction copies raw journal lines byte-for-byte (no reserialization)
    store = fragment_store_lazy(journal)
    fragment_store_rewrite(journal, store)
    raw_lines = journal.read_bytes().splitlines(keepends=True)
    assert raw_lines == [line, legacy_line]


def test_cropped_mask_writer_matches_full_mask_polygon_rle_and_fuse(tmp_path):
    from assistlabel.core.engine import crop_detection_masks
    from assistlabel.io.depth_io import save_depth_png
    from assistlabel.runner import make_detect_writer

    raw = tmp_path / "raw"
    raw.mkdir()
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:25, 20:50] = True
    mask[12:20, 24:30] = False
    depth = np.linspace(1.0, 10.0, 60 * 80, dtype=np.float32).reshape(60, 80)
    out = tmp_path / "out"
    save_depth_png(depth, out / "depth" / "a.png")

    def det():
        return Detection(label="car", score=0.9, box=(20, 10, 50, 25),
                         mask=mask.copy())

    for fmt, simplify in (("polygon", 0.0), ("polygon", 0.002), ("rle", 0.0)):
        cfg = RunConfig.model_validate({
            "dataset": {"image_dir": str(raw), "out_dir": str(out)},
            "tasks": ["detect"],
            "detect": {"classes": {"car": "car"}, "seg_format": fmt,
                       "polygon_simplify": simplify, "fuse_depth": True},
        })
        write = make_detect_writer(cfg, [("car", "car")], {"car": 1})
        full = det()
        cropped = det()
        crop_detection_masks([cropped], 60, 80)
        assert cropped.mask_bbox == (20, 10, 50, 25)
        assert cropped.mask.shape == (15, 30)
        frag_full = write(raw / "a.png", (60, 80), [full])
        frag_crop = write(raw / "a.png", (60, 80), [cropped])
        assert frag_full["annotations"] == frag_crop["annotations"]
        assert "depth_median_m" in frag_crop["annotations"][0]

    # all-empty mask is represented as an empty ROI and skipped
    empty = Detection(label="car", score=0.9, box=(0, 0, 1, 1),
                      mask=np.zeros((60, 80), dtype=bool))
    crop_detection_masks([empty], 60, 80)
    assert empty.mask.shape == (0, 0) and empty.mask_bbox == (0, 0, 0, 0)
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(out)},
        "tasks": ["detect"], "detect": {"classes": {"car": "car"}},
    })
    frag = make_detect_writer(cfg, [("car", "car")], {"car": 1})(
        raw / "a.png", (60, 80), [empty]
    )
    assert frag["annotations"] == []


def test_export_parallel_workers_matches_sequential(tmp_path):
    from assistlabel.io.annotations import (
        coco_save,
        coco_upsert_image,
        export_labelme,
        export_ultralytics,
    )

    raw = tmp_path / "raw"
    (raw / "a").mkdir(parents=True)
    (raw / "b").mkdir(parents=True)
    for rel in ("a/img0.png", "a/img1.png", "b/img2.png", "b/img3.png", "img4.png"):
        out = raw / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.zeros((20, 30, 3), np.uint8))
    coco = coco_empty_store(["car"])
    for i, rel in enumerate(
        ("a/img0.png", "a/img1.png", "b/img2.png", "b/img3.png", "img4.png")
    ):
        iid = coco_upsert_image(coco, rel, 30, 20)
        mask = np.zeros((20, 30), dtype=bool)
        mask[5:15, 5 + i:15 + i] = True
        poly = [[5.0, 5.0, 15.0, 5.0, 15.0, 15.0, 5.0, 15.0]]
        coco["annotations"].append({
            "id": i + 1, "image_id": iid, "category_id": 1,
            "segmentation": poly if i % 2 else
                __import__("assistlabel.io.annotations", fromlist=["rle_encode"]).rle_encode(mask),
            "bbox": [5.0, 5.0, 10.0, 10.0], "area": 100.0,
            "iscrowd": 0, "score": 0.9,
        })
    coco_path = tmp_path / "annotations.json"
    coco_save(coco, coco_path)

    for segmentation in (False, True):
        seq_dir = tmp_path / f"ultra_seq_{segmentation}"
        par_dir = tmp_path / f"ultra_par_{segmentation}"
        seq = export_ultralytics(
            coco_path, seq_dir, raw, split=0.6, seed=3,
            segmentation=segmentation, workers=1,
        )
        par = export_ultralytics(
            coco_path, par_dir, raw, split=0.6, seed=3,
            segmentation=segmentation, workers=4,
        )
        assert seq == par
        seq_files = sorted(p.relative_to(seq_dir) for p in seq_dir.rglob("*") if p.is_file())
        par_files = sorted(p.relative_to(par_dir) for p in par_dir.rglob("*") if p.is_file())
        assert seq_files == par_files
        for rel in seq_files:
            assert (seq_dir / rel).read_bytes() == (par_dir / rel).read_bytes()

    lm_seq = tmp_path / "lm_seq"
    lm_par = tmp_path / "lm_par"
    s1 = export_labelme(coco_path, lm_seq, raw, workers=1)
    s2 = export_labelme(coco_path, lm_par, raw, workers=3)
    assert s1 == s2
    f1 = sorted(p.name for p in lm_seq.glob("*.json"))
    f2 = sorted(p.name for p in lm_par.glob("*.json"))
    assert f1 == f2
    for name in f1:
        assert (lm_seq / name).read_text(encoding="utf-8") == \
            (lm_par / name).read_text(encoding="utf-8")


def test_crop_mask_rows_and_polygon_roi_mask_are_exact():
    from assistlabel.engines.sam3 import _crop_mask_rows
    from assistlabel.runner import _polygon_seg_to_roi_mask, _seg_to_mask

    masks = np.zeros((3, 60, 80), dtype=bool)
    masks[1, 10:25, 20:50] = True
    masks[1, 30:32, 60:65] = True
    masks[2, 5:9, 3:7] = True
    packed = _crop_mask_rows(masks)
    assert len(packed) == 3
    assert packed[0][0].shape == (0, 0) and packed[0][1] == (0, 0, 0, 0)
    for i, (roi, bbox) in enumerate(packed):
        recon = np.zeros((60, 80), dtype=bool)
        x0, y0, x1, y1 = bbox
        if x1 > x0 and y1 > y0:
            recon[y0:y1, x0:x1] = roi
        assert np.array_equal(recon, masks[i])

    seg = [
        [10.5, 12.2, 40.7, 12.2, 40.7, 35.9, 10.5, 35.9],
        [50.0, 40.0, 70.0, 40.0, 70.0, 55.0, 50.0, 55.0],
    ]
    for h, w in ((60, 80), (200, 300)):
        got = _polygon_seg_to_roi_mask(seg, h, w)
        assert got is not None
        roi, bbox = got
        recon = np.zeros((h, w), dtype=bool)
        x0, y0, x1, y1 = bbox
        recon[y0:y1, x0:x1] = roi
        assert np.array_equal(recon, _seg_to_mask(seg, h, w))


def test_qa_depth_sampling_parallel_matches_sequential(tmp_path):
    from assistlabel.io.depth_io import save_depth_png
    from assistlabel.qa import _sample_depth_valid_ratios

    out = tmp_path / "out"
    depth = out / "depth"
    depth.mkdir(parents=True)
    for i in range(10):
        arr = np.ones((4, 4), np.float32) if i % 2 == 0 else np.zeros((4, 4), np.float32)
        save_depth_png(arr, depth / f"f{i:02d}.png")
    ratios = _sample_depth_valid_ratios(out, limit=10)
    assert ratios == [1.0 if i % 2 == 0 else 0.0 for i in range(10)]


def test_shared_decode_producer_fans_out_once_and_handles_errors(tmp_path, monkeypatch):
    import queue as _queue

    from assistlabel import runner as R
    from assistlabel.runner import _SharedDecodeProducer

    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(4):
        p = raw / f"img{i}.png"
        cv2.imwrite(str(p), np.full((10, 12, 3), i, np.uint8))
        paths.append(p)
    bad = raw / "bad.png"
    bad.write_bytes(b"not-an-image")
    paths.append(bad)

    calls = []
    orig = R._read_image_rgb_and_hash

    def spy(p):
        calls.append(str(p))
        return orig(p)

    monkeypatch.setattr(R, "_read_image_rgb_and_hash", spy)

    def preprocess(rgb):
        if rgb is None:
            raise ValueError("no rgb")
        return ("pre", rgb.shape)

    shared = _SharedDecodeProducer(
        paths, depth_maxsize=2, depth_workers=2,
        detect_maxsize=2, detect_workers=2, preprocess=preprocess,
    )

    def drain(q, sentinel, out):
        while True:
            item = q.get(timeout=5.0)
            if item is sentinel:
                return
            out.append(item)

    depth_items: list = []
    detect_items: list = []
    import threading
    t1 = threading.Thread(target=drain, args=(shared.depth_q, shared.sentinel, depth_items))
    t2 = threading.Thread(target=drain, args=(shared.detect_q, shared.sentinel, detect_items))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive() and not t2.is_alive()
    shared.consumer_done()
    shared.consumer_done()
    shared.force_stop()
    assert len(calls) == len(paths)  # decoded once, not twice
    assert [str(it[0]) for it in depth_items] == [str(p) for p in paths]
    assert [str(it[0]) for it in detect_items] == [str(p) for p in paths]
    for p, d_item, c_item in zip(paths, depth_items, detect_items):
        d_path, d_payload, d_err, d_digest = d_item
        c_path, c_rgb, c_err, c_digest = c_item
        assert d_path == c_path == p
        if p == bad:
            assert d_err is not None and c_err is not None
            assert d_payload is None and c_rgb is None
        else:
            assert d_err is None and c_err is None
            assert isinstance(d_payload, tuple) and d_payload[0] == "pre"
            assert isinstance(c_rgb, np.ndarray)
            assert d_digest == c_digest


def test_parallel_tasks_shared_decode_reads_each_image_once(tmp_path, monkeypatch):
    from assistlabel import runner as R

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth", "detect"],
        "parallel_tasks": True,
        "compat_exports": True,
        "depth": {"model": "mock-depth", "device": "cpu", "batch_size": 2,
                  "prefetch": 2, "prefetch_workers": 2, "write_workers": 1},
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}, "prefetch": 2,
                   "prefetch_workers": 2, "write_workers": 1},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    calls = []
    orig = R._read_image_rgb_and_hash

    def spy(p):
        calls.append(str(p))
        return orig(p)

    monkeypatch.setattr(R, "_read_image_rgb_and_hash", spy)
    report = R.run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0 and report.processed == 8
    assert len(calls) == 4  # each source image decoded/hashed once
    out = cfg.dataset.out_dir
    assert len(list((out / "depth").glob("*.png"))) == 4
    import json
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 4 and len(coco["annotations"]) == 4


def test_manifest_load_interns_repeated_strings(tmp_path):
    from assistlabel.core.pipeline import Manifest

    path = tmp_path / "manifest.jsonl"
    m = Manifest(path)
    m.mark("a.png", "depth", "done", model="da3-metric-L", ontology_hash="h1")
    m.mark("b.png", "depth", "done", model="da3-metric-L", ontology_hash="h1")
    m.save()
    loaded = Manifest(path)
    a = loaded.records["a.png"]["tasks"]["depth"]
    b = loaded.records["b.png"]["tasks"]["depth"]
    assert a["status"] is b["status"]
    assert a["model"] is b["model"]
    assert a["ontology_hash"] is b["ontology_hash"]


def test_image_dimensions_reads_png_jpg_bmp_headers(tmp_path):
    from assistlabel.io.dataset import image_dimensions

    img = np.zeros((24, 36, 3), np.uint8)
    for suffix in (".png", ".jpg", ".bmp"):
        p = tmp_path / f"img{suffix}"
        cv2.imwrite(str(p), img)
        assert image_dimensions(p) == (36, 24)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not-an-image")
    assert image_dimensions(bad) is None
    assert image_dimensions(tmp_path / "missing.png") is None


def test_estimate_output_bytes_scales_with_pixels_and_shards(tmp_path):
    from assistlabel.runner import _estimate_output_bytes

    raw = tmp_path / "raw"
    raw.mkdir()
    small = raw / "small.png"
    large = raw / "large.png"
    cv2.imwrite(str(small), np.zeros((20, 30, 3), np.uint8))
    cv2.imwrite(str(large), np.zeros((200, 300, 3), np.uint8))
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth", "detect"],
        "detect": {"classes": {"car": "car"}},
    })
    est_small, detail_small = _estimate_output_bytes(cfg, [small], ["depth", "detect"])
    est_large, _ = _estimate_output_bytes(cfg, [large], ["depth", "detect"])
    assert est_large > est_small
    assert "depth" in detail_small and "detect" in detail_small
    depth_small, _ = _estimate_output_bytes(cfg, [small], ["depth"])
    depth_large, _ = _estimate_output_bytes(cfg, [large], ["depth"])
    assert depth_large > depth_small * 20
    est_detect, detail_detect = _estimate_output_bytes(cfg, [large], ["detect"])
    assert est_detect < est_large and "depth" not in detail_detect
    est_sharded, _ = _estimate_output_bytes(
        cfg, [large], ["depth", "detect"], shard_count=4
    )
    assert est_sharded > est_large
    assert _estimate_output_bytes(cfg, [], ["depth"]) == (0, "")


def test_balanced_shard_covers_images_deterministically(tmp_path):
    from assistlabel.runner import _balanced_shard

    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    sizes = [100, 10, 10, 10, 10, 10]
    for i, size in enumerate(sizes):
        p = raw / f"img{i}.png"
        p.write_bytes(b"x" * size)
        paths.append(p)
    parts = [_balanced_shard(paths, i, 3) for i in range(3)]
    flat = [p for part in parts for p in part]
    assert sorted(flat) == sorted(paths)
    assert len(flat) == len(set(flat))
    # deterministic across calls (independent shard processes agree)
    assert [_balanced_shard(paths, i, 3) for i in range(3)] == parts
    # large image isolated, small ones spread
    assert paths[0] in parts[0] and all(paths[0] not in parts[i] for i in (1, 2))
    assert all(len(part) >= 1 for part in parts)
    # original order preserved inside each shard
    for part in parts:
        idxs = [paths.index(p) for p in part]
        assert idxs == sorted(idxs)

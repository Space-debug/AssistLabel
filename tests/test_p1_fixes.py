"""Regression tests for the P1 fixes:

- scan_images is case-insensitive and can exclude out_dir
- output stems flatten nested paths consistently for viz/export
- semantic palette handles more than 16 classes
- build_viz honors limit and isolates corrupt files
- imwrite_safe writes atomically (no temp leftovers)
- depth phase drains in-flight writes on KeyboardInterrupt
- QA counts zero-detection images and ranks them first for review
- export_ultralytics keeps nested paths distinct and skips missing sources
- init refuses to overwrite run.yaml unless --force
- engine cache is keyed by provider + hf_id
"""

from __future__ import annotations

import errno
import io
import json
import os
import threading
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from rich.console import Console
from rich.progress import Progress
from typer.testing import CliRunner

from assistlabel import runner as runner_mod
from assistlabel.cli import app
from assistlabel.core.config import load_run_config
from assistlabel.core.engine import Detection, EngineError
from assistlabel.core.pipeline import Manifest, ManifestLockedError, RunReport
from assistlabel.engines.mock import MockDepthEngine, MockDetectEngine
from assistlabel.engines.sam3 import Sam3Engine
from assistlabel.io.annotations import (
    apply_fragments_to_coco,
    coco_empty_store,
    coco_upsert_image,
    coco_write_from_fragments,
    export_ultralytics,
    rle_encode,
)
from assistlabel.io.dataset import out_paths, output_stem, scan_images
from assistlabel.io.depth_io import imwrite_safe, save_depth_png
from assistlabel.qa import collect_stats, sample_review_list
from assistlabel.runner import _run_depth_phase, _run_detect_phase, _semantic_palette, build_viz


# -- scan_images ------------------------------------------------------------
def test_scan_images_case_insensitive_patterns_and_exclude(tmp_path):
    raw = tmp_path / "raw"
    (raw / "sub").mkdir(parents=True)
    (raw / "out").mkdir()
    for name in ["a.JPG", "b.jpg", "sub/C.PNG", "sub/OUT.JPG"]:
        (raw / name).write_bytes(b"x")
    (raw / "out" / "generated.jpg").write_bytes(b"x")

    found = [p.relative_to(raw).as_posix() for p in scan_images(raw, ["*.jpg"], exclude_dir=raw / "out")]
    assert found == ["a.JPG", "b.jpg", "sub/OUT.JPG"]
    pngs = [p.name for p in scan_images(raw, ["*.png"], exclude_dir=raw / "out")]
    assert pngs == ["C.PNG"]


def test_output_stem_flattens_nested_paths(tmp_path):
    raw = tmp_path / "raw"
    (raw / "a").mkdir(parents=True)
    (raw / "b").mkdir(parents=True)
    p1 = raw / "a" / "img.png"
    p2 = raw / "b" / "img.png"
    assert output_stem(p1, raw) == "a__img"
    assert output_stem(p2, raw) == "b__img"
    assert output_stem(raw / "top.png", raw) == "top"


# -- visualizations ---------------------------------------------------------
def _viz_project(tmp_path, nested: bool = False):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(3)
    if nested:
        for sub in ("a", "b"):
            (raw / sub).mkdir()
            cv2.imwrite(
                str(raw / sub / "img.png"),
                rng.integers(0, 255, (40, 60, 3), dtype=np.uint8),
            )
    else:
        for i in range(2):
            cv2.imwrite(
                str(raw / f"img{i}.png"),
                rng.integers(0, 255, (40, 60, 3), dtype=np.uint8),
            )
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "compat_exports": True,
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    return load_run_config(cfg_path), cfg_path


def test_semantic_palette_covers_many_classes():
    pal = _semantic_palette(32)
    assert pal.shape == (32, 3)
    assert not np.array_equal(pal[16], pal[20])
    assert not np.array_equal(pal[20], pal[28])


def test_build_viz_nested_no_collision_and_limit(tmp_path):
    cfg, _ = _viz_project(tmp_path, nested=True)
    runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)

    counts = build_viz(cfg, ["depth", "detect", "semantic"], limit=1)
    assert counts == {"depth": 1, "detect": 1, "semantic": 1}

    counts = build_viz(cfg, ["depth", "detect", "semantic"])
    assert counts == {"depth": 2, "detect": 2, "semantic": 2}
    out = cfg.dataset.out_dir
    for kind in ("depth_viz", "detect_viz", "semantic_viz"):
        assert (out / kind / "a__img.jpg").exists()
        assert (out / kind / "b__img.jpg").exists()


def test_build_viz_with_worker_threads(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)
    counts = build_viz(cfg, ["depth", "detect", "semantic"], workers=3)
    assert counts == {"depth": 2, "detect": 2, "semantic": 2}
    out = cfg.dataset.out_dir
    for kind in ("depth_viz", "detect_viz", "semantic_viz"):
        assert len(list((out / kind).glob("*.jpg"))) == 2


def test_build_viz_skips_corrupt_depth_file(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    out = cfg.dataset.out_dir
    save_depth_png(np.full((20, 20), 5.0, np.float32), out / "depth" / "a.png")
    save_depth_png(np.full((20, 20), 6.0, np.float32), out / "depth" / "b.png")
    (out / "depth" / "c.png").write_bytes(b"not-a-png")
    counts = build_viz(cfg, ["depth"])
    assert counts["depth"] == 2
    assert (out / "depth_viz" / "a.jpg").exists()
    assert (out / "depth_viz" / "b.jpg").exists()


# -- atomic image write -----------------------------------------------------
def test_imwrite_safe_atomic_replaces_without_temp_leftovers(tmp_path):
    p = tmp_path / "x.png"
    imwrite_safe(p, np.zeros((10, 10, 3), np.uint8))
    first = p.read_bytes()
    imwrite_safe(p, np.full((10, 10, 3), 200, np.uint8))
    assert p.read_bytes() != first
    leftovers = list(tmp_path.glob(".img_*"))
    assert leftovers == []


# -- depth phase interruption ----------------------------------------------
class _InterruptDepthEngine(MockDepthEngine):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def infer_batch(self, images, **params):
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt()
        return super().infer_batch(images, **params)


def test_depth_phase_drains_writes_on_keyboard_interrupt(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.tasks = ["depth"]
    cfg.depth.batch_size = 1
    images = scan_images(cfg.dataset.image_dir)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=len(images))
        with pytest.raises(KeyboardInterrupt):
            _run_depth_phase(cfg, _InterruptDepthEngine(), images, manifest, report, progress, pid)

    assert report.processed == 1
    assert report.failed == 0
    assert manifest.is_done(str(images[0]), "depth")
    paths = out_paths(cfg.dataset.out_dir, images[0], cfg.dataset.image_dir)
    assert paths["depth_png"].exists()


# -- QA ---------------------------------------------------------------------
def test_qa_counts_zero_detection_images_and_reviews_them_first(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    coco = coco_empty_store(["car"])
    iid1 = coco_upsert_image(coco, "with.png", 10, 10)
    coco_upsert_image(coco, "empty.png", 10, 10)
    coco["annotations"].append({
        "id": 1, "image_id": iid1, "category_id": 1,
        "segmentation": [], "bbox": [1, 1, 2, 2], "area": 4,
        "iscrowd": 0, "score": 0.8,
    })
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")

    stats = collect_stats(out)
    assert stats["objects_per_image"]["mean"] == 0.5
    assert stats["objects_per_image"]["min"] == 0
    assert sample_review_list(out, n=2)[0] == "empty.png"


def test_qa_depth_sampling_spreads_across_dataset(tmp_path):
    from assistlabel.io.depth_io import save_depth_png
    from assistlabel.qa import _sample_depth_valid_ratios

    out = tmp_path / "out"
    depth = out / "depth"
    depth.mkdir(parents=True)
    for i in range(10):
        arr = np.ones((4, 4), np.float32) if i < 5 else np.zeros((4, 4), np.float32)
        save_depth_png(arr, depth / f"f{i}.png")
    # evenly spaced picks index 0 (valid) and index 5 (all invalid)
    assert _sample_depth_valid_ratios(out, limit=2) == [1.0, 0.0]


def test_qa_reports_manifest_failures(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    coco = coco_empty_store(["car"])
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    (out / "manifest.jsonl").write_text(json.dumps({
        "image": "/data/x/broken.png",
        "tasks": {"depth": {"status": "failed", "error": "Cannot decode image"}},
        "total_objects": 0,
    }) + "\n", encoding="utf-8")
    stats = collect_stats(out)
    assert stats["errors"] == ["broken.png [depth]: Cannot decode image"]


# -- ultralytics export -----------------------------------------------------
def test_export_ultralytics_nested_no_collision_and_missing_source_skipped(tmp_path):
    raw = tmp_path / "raw"
    (raw / "a").mkdir(parents=True)
    (raw / "b").mkdir(parents=True)
    for sub in ("a", "b"):
        cv2.imwrite(str(raw / sub / "img.jpg"), np.zeros((20, 20, 3), np.uint8))

    coco = coco_empty_store(["car"])
    for name in ("a/img.jpg", "b/img.jpg", "missing/img.jpg"):
        iid = coco_upsert_image(coco, name, 20, 20)
        coco["annotations"].append({
            "id": iid, "image_id": iid, "category_id": 1,
            "segmentation": [], "bbox": [1, 1, 10, 10], "area": 100,
            "iscrowd": 0, "score": 0.9,
        })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    stats = export_ultralytics(coco_path, tmp_path / "ultra", image_dir=raw, split=0.5, seed=0)
    assert stats["train"] + stats["val"] == 2
    images = sorted(p.name for p in (tmp_path / "ultra" / "images").rglob("*") if p.is_file())
    labels = sorted(p.name for p in (tmp_path / "ultra" / "labels").rglob("*") if p.is_file())
    assert images == ["a__img.jpg", "b__img.jpg"]
    assert labels == ["a__img.txt", "b__img.txt"]


def test_export_clears_stale_bucket_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(raw / name), np.zeros((20, 20, 3), np.uint8))
    coco = coco_empty_store(["car"])
    for name in ("a.jpg", "b.jpg"):
        iid = coco_upsert_image(coco, name, 20, 20)
        coco["annotations"].append({
            "id": iid, "image_id": iid, "category_id": 1,
            "segmentation": [], "bbox": [1, 1, 5, 5], "area": 25,
            "iscrowd": 0, "score": 0.9,
        })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    out = tmp_path / "ultra"
    export_ultralytics(coco_path, out, image_dir=raw, split=0.5, seed=0)
    stale_img = out / "images" / "train" / "stale.jpg"
    stale_lbl = out / "labels" / "train" / "stale.txt"
    stale_img.write_bytes(b"old")
    stale_lbl.write_text("old", encoding="utf-8")
    export_ultralytics(coco_path, out, image_dir=raw, split=0.5, seed=1)
    assert not stale_img.exists() and not stale_lbl.exists()
    files = [p.name for p in (out / "images").rglob("*.jpg")]
    assert sorted(files) == ["a.jpg", "b.jpg"]


def test_global_detect_params_change_requires_redo(tmp_path):
    cfg, cfg_path = _viz_project(tmp_path)
    assert runner_mod.run_pipeline(cfg, ["detect"], resume=False).failed == 0
    cfg2 = load_run_config(cfg_path)
    cfg2.detect.max_objects_per_prompt = 25
    with pytest.raises(RuntimeError, match="redo-detect"):
        runner_mod.run_pipeline(cfg2, ["detect"], resume=True)
    report = runner_mod.run_pipeline(cfg2, ["detect"], resume=True, redo_tasks=["detect"])
    assert report.failed == 0 and report.processed == 2


def test_class_order_change_requires_redo(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.detect.classes = {"car": "car", "pedestrian": "pedestrian"}
    assert runner_mod.run_pipeline(cfg, ["detect"], resume=False).failed == 0
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detect.classes = {"pedestrian": "pedestrian", "car": "car"}
    with pytest.raises(RuntimeError, match="redo-detect"):
        runner_mod.run_pipeline(cfg2, ["detect"], resume=True)
    report = runner_mod.run_pipeline(cfg2, ["detect"], resume=True, redo_tasks=["detect"])
    assert report.failed == 0 and report.processed == 2
    coco = json.loads((cfg2.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in coco["categories"]] == ["pedestrian", "car"]


def test_polygon_simplify_change_requires_redo(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    assert runner_mod.run_pipeline(cfg, ["detect"], resume=False).failed == 0
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detect.polygon_simplify = 0.002
    with pytest.raises(RuntimeError, match="redo-detect"):
        runner_mod.run_pipeline(cfg2, ["detect"], resume=True)


def test_shard_limit_is_global(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "compat_exports": True,
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    runner = CliRunner()
    for i in range(2):
        res = runner.invoke(app, [
            "run", "-c", str(cfg_path), "--limit", "3",
            "--shard-index", str(i), "--shard-count", "2",
        ])
        assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["merge-shards", "-c", str(cfg_path)])
    assert res.exit_code == 0, res.output
    coco = json.loads((tmp_path / "out" / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 3


def test_export_labelme_and_qa_json_commands(tmp_path):
    from assistlabel.io.annotations import export_labelme, load_labelme

    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.jpg"), np.zeros((100, 100, 3), np.uint8))
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.jpg", 100, 100)
    mask = np.zeros((100, 100), bool)
    mask[20:50, 30:70] = True
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": rle_encode(mask),
        "bbox": [30.0, 20.0, 40.0, 30.0], "area": 1200,
        "iscrowd": 0, "score": 0.9,
    })
    coco["annotations"].append({
        "id": 2, "image_id": iid, "category_id": 1,
        "segmentation": [], "bbox": [5.0, 5.0, 10.0, 10.0],
        "area": 100, "iscrowd": 0, "score": 0.8,
    })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    out = tmp_path / "labelme"
    stats = export_labelme(coco_path, out, image_dir=raw)
    assert stats == {"images": 1, "shapes": 2}
    data = load_labelme(out / "a.json")
    types = {s["shape_type"] for s in data["shapes"]}
    assert types == {"polygon", "rectangle"}
    assert all(s["label"] == "car" for s in data["shapes"])

    cfg, cfg_path = _viz_project(tmp_path / "proj")
    runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)
    res = CliRunner().invoke(app, ["status", "-c", str(cfg_path), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert {row["task"]: row["done"] for row in payload["tasks"]} == {
        "depth": 2, "detect": 2,
    }
    res2 = CliRunner().invoke(app, ["verify", "-c", str(cfg_path), "--json"])
    assert res2.exit_code == 0, res2.output
    assert json.loads(res2.output)["issues"] == []


def test_export_yolo_seg_supports_polygon_and_rle(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.jpg"), np.zeros((100, 100, 3), np.uint8))
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.jpg", 100, 100)
    # polygon segmentation (flat x,y list)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [[10.0, 20.0, 40.0, 20.0, 40.0, 60.0, 10.0, 60.0]],
        "bbox": [10.0, 20.0, 30.0, 40.0], "area": 1200, "iscrowd": 0, "score": 0.9,
    })
    # RLE segmentation
    mask = np.zeros((100, 100), bool)
    mask[10:30, 50:80] = True
    coco["annotations"].append({
        "id": 2, "image_id": iid, "category_id": 1,
        "segmentation": rle_encode(mask),
        "bbox": [50.0, 10.0, 30.0, 20.0], "area": int(mask.sum()),
        "iscrowd": 0, "score": 0.8,
    })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    export_ultralytics(
        coco_path, tmp_path / "ultra", image_dir=raw, split=0.5,
        segmentation=True,
    )
    label = next((tmp_path / "ultra" / "labels").rglob("*.txt"))
    lines = [ln.split() for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2  # one polygon per annotation
    for tokens in lines:
        assert tokens[0] == "0"
        assert len(tokens) >= 7 and (len(tokens) - 1) % 2 == 0
        coords = [float(v) for v in tokens[1:]]
        assert all(0.0 <= v <= 1.0 for v in coords)
        xs, ys = coords[0::2], coords[1::2]
        assert max(xs) > min(xs) and max(ys) > min(ys)


def test_merge_shards_refuses_active_shard(tmp_path):
    from assistlabel.runner import merge_shards

    cfg, _ = _viz_project(tmp_path)
    shard = cfg.dataset.out_dir / "shards" / "shard_0"
    shard.mkdir(parents=True)
    lock = Manifest(shard / "manifest.jsonl", lock=True)
    try:
        with pytest.raises(RuntimeError, match="still running"):
            merge_shards(cfg)
    finally:
        lock.release()


def test_rle_area_and_noncontiguous_mask_encode():
    from assistlabel.io.annotations import rle_area, rle_decode, rle_encode

    mask = np.zeros((40, 60), dtype=bool)
    mask[5:25, 10:40] = True
    rle = rle_encode(mask)
    assert rle_area(rle) == int(mask.sum())
    assert np.array_equal(rle_decode(rle), mask)
    # non-contiguous view (sliced) must still encode correctly
    big = np.zeros((80, 120), dtype=bool)
    big[10:50, 20:80] = mask
    view = big[10:50, 20:80]
    assert not view.flags["C_CONTIGUOUS"]
    view_rle = rle_encode(view)
    assert rle_area(view_rle) == int(mask.sum())
    assert np.array_equal(rle_decode(view_rle), mask)


def test_hub_uses_local_modelscope_cache_without_network(tmp_path, monkeypatch):
    import assistlabel.hub as hub_mod

    cache = tmp_path / "mscache"
    snap = cache / "models" / "org--model" / "snapshots" / "master"
    snap.mkdir(parents=True)
    for name in ("config.json", "model.safetensors"):
        (snap / name).write_bytes(b"x")
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setattr(hub_mod, "_ms_file", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("network call should not happen")
    ))
    got = hub_mod.resolve_model_dir_files(
        "org/model", "", ["config.json", "model.safetensors"], source="modelscope"
    )
    assert Path(got) == snap


def test_da3_process_res_affects_batch_key():
    from assistlabel.engines.depth_anything3 import DepthAnything3Engine

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    default = DepthAnything3Engine("x", {})
    finer = DepthAnything3Engine("x", {"process_res": 756})
    assert default.batch_key(img) == (280, 504)
    assert finer.batch_key(img) == (420, 756)


def test_polygon_simplify_reduces_points():
    from assistlabel.core.geometry import mask_to_coco_segmentation

    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(mask, (60, 60), 35, 1, -1)
    # add a few jagged pixels to make the raw contour verbose
    for x in range(30, 90, 3):
        mask[25 + (x % 3), x] = 1
    seg_raw, area_raw = mask_to_coco_segmentation(mask.astype(bool))
    seg_simp, area_simp = mask_to_coco_segmentation(
        mask.astype(bool), epsilon_ratio=0.01
    )
    n_raw = sum(len(p) // 2 for p in seg_raw)
    n_simp = sum(len(p) // 2 for p in seg_simp)
    assert n_simp < n_raw
    assert area_raw > 0 and area_simp > 0


def test_export_yolo_seg_simplify_reduces_polygon_points(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.jpg"), np.zeros((100, 100, 3), np.uint8))
    zigzag = []
    for x in range(10, 90, 4):
        zigzag += [float(x), float(20 if (x // 4) % 2 else 30)]
    zigzag += [90.0, 80.0, 10.0, 80.0]
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.jpg", 100, 100)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [zigzag],
        "bbox": [10.0, 20.0, 80.0, 60.0], "area": 1000, "iscrowd": 0, "score": 0.9,
    })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    def point_count(out_name: str, simplify: float) -> int:
        export_ultralytics(
            coco_path, tmp_path / out_name, image_dir=raw,
            split=1.0, segmentation=True, simplify=simplify,
        )
        label = next((tmp_path / out_name / "labels").rglob("*.txt"))
        toks = label.read_text(encoding="utf-8").split()
        return (len(toks) - 1) // 2

    assert point_count("raw_seg", 0.0) > point_count("simp_seg", 0.05)


def test_fragment_load_warns_on_corrupt_middle_line(tmp_path):
    from assistlabel.io.annotations import fragment_store_load

    p = tmp_path / "annotations.jsonl"
    good1 = json.dumps({"image": {"file_name": "a.png"}, "annotations": []})
    bad = '{"image": {"file_name": "broken'  # corrupt middle line
    good2 = json.dumps({"image": {"file_name": "b.png"}, "annotations": []})
    p.write_text("\n".join([good1, bad, good2]) + "\n", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="corrupted journal line"):
        loaded = fragment_store_load(p)
    assert set(loaded) == {"a.png", "b.png"}


def test_sam3_validate_prompts_before_model_loaded():
    class _Tok:
        def encode(self, text, add_special_tokens=True):
            return list(range(len(text.split())))

    engine = Sam3Engine()
    engine._processor = types.SimpleNamespace(tokenizer=_Tok())
    engine._model = None
    engine.validate_prompts(["car"])
    with pytest.raises(EngineError, match="32-token"):
        engine.validate_prompts([" ".join(["word"] * 40)])


def test_disk_full_error_fast_fail(tmp_path):
    from assistlabel.runner import _depth_write_worker, _is_disk_full_error

    assert _is_disk_full_error(OSError(errno.ENOSPC, "No space left on device"))
    assert not _is_disk_full_error(RuntimeError("CUDA out of memory"))

    manifest = Manifest(tmp_path / "manifest.jsonl")

    def write(_path, _result):
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError):
        _depth_write_worker(write, manifest, Path("x.png"), {})


# -- CLI init ---------------------------------------------------------------
def test_init_refuses_overwrite_without_force(tmp_path):
    r = CliRunner()
    res1 = r.invoke(app, ["init", "--dir", str(tmp_path), "--engine", "mock"])
    assert res1.exit_code == 0, res1.output
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text("custom: true\n", encoding="utf-8")

    res2 = r.invoke(app, ["init", "--dir", str(tmp_path), "--engine", "mock"])
    assert res2.exit_code == 1
    assert run_yaml.read_text(encoding="utf-8") == "custom: true\n"

    res3 = r.invoke(app, ["init", "--dir", str(tmp_path), "--engine", "mock", "--force"])
    assert res3.exit_code == 0
    assert "detect:" in run_yaml.read_text(encoding="utf-8")


# -- engine cache -----------------------------------------------------------
def test_engine_cache_keyed_by_provider_and_hf_id(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "_ENGINE_CACHE", {})
    e1 = runner_mod.build_engine("depth_anything3", "org/model-a", {})
    e2 = runner_mod.build_engine("depth_anything3", "org/model-b", {})
    e3 = runner_mod.build_engine("depth_anything3", "org/model-a", {})
    assert e1 is not e2
    assert e3 is e1


# -- model reuse / run-batch ------------------------------------------------
def test_load_engine_reuses_loaded_model(monkeypatch):
    from assistlabel.core.engine import BaseEngine
    from assistlabel.core.registry import ModelRegistry

    class _Dummy(BaseEngine):
        name = "dummy"

        def __init__(self, hf_id, params=None):
            self.hf_id = hf_id
            self.params = params or {}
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
    runner_mod._load_engine(None, registry, "mock-detect", "cpu", False, "auto")
    runner_mod._load_engine(None, registry, "mock-detect", "cpu", False, "auto")
    assert dummy.calls == 1  # second call reused the loaded checkpoint
    runner_mod._load_engine(None, registry, "mock-detect", "cpu", True, "auto")
    assert dummy.calls == 2  # precision change forces a reload
    runner_mod.unload_all_engines()
    assert dummy._model is None
    runner_mod._load_engine(None, registry, "mock-detect", "cpu", True, "auto")
    assert dummy.calls == 3  # reloads after unload


def test_cli_run_batch_multiple_configs(tmp_path):
    cfg_paths = []
    for name in ("a", "b"):
        d = tmp_path / name
        raw = d / "raw"
        raw.mkdir(parents=True)
        cv2.imwrite(str(raw / "img.png"), np.zeros((20, 24, 3), np.uint8))
        cfg = d / "run.yaml"
        cfg.write_text(yaml.safe_dump({
            "dataset": {"image_dir": "raw", "out_dir": "out"},
            "compat_exports": True,
            "tasks": ["detect"],
            "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
        }, sort_keys=False), encoding="utf-8")
        cfg_paths.append(str(cfg))

    res = CliRunner().invoke(app, ["run-batch", *cfg_paths])
    assert res.exit_code == 0, res.output
    for name in ("a", "b"):
        out = tmp_path / name / "out"
        assert (out / "annotations.json").exists()
        coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
        assert len(coco["images"]) == 1


def test_cli_tasks_validation(tmp_path):
    cfg, cfg_path = _viz_project(tmp_path)
    res = CliRunner().invoke(app, ["run", "-c", str(cfg_path), "--tasks", "depth,bogus"])
    assert res.exit_code == 2
    assert "Unknown task" in res.output


def test_verify_catches_depth_dimension_mismatch(tmp_path):
    from assistlabel.verify import verify_outputs

    cfg, _ = _viz_project(tmp_path)
    runner_mod.run_pipeline(cfg, ["depth"], resume=False)
    images = scan_images(cfg.dataset.image_dir)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    rec = manifest.get(str(images[0]))
    rec["tasks"]["depth"]["depth_width"] = 999
    manifest.save()
    issues = verify_outputs(cfg)
    assert any(i.kind == "mismatch" and i.task == "depth" for i in issues)


def test_manifest_records_seconds_and_status_shows_avg(tmp_path):
    cfg, cfg_path = _viz_project(tmp_path)
    runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)
    lines = (cfg.dataset.out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(line) for line in lines if line.strip()]
    assert len(recs) == 2
    for rec in recs:
        for task in ("depth", "detect"):
            assert isinstance(rec["tasks"][task]["seconds"], (int, float))
            assert rec["tasks"][task]["seconds"] >= 0
    res = CliRunner().invoke(app, ["status", "-c", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "0.00" in res.output  # avg s/img no longer "-"


def test_verify_deep_catches_missing_journal_fragment(tmp_path):
    from assistlabel.verify import verify_outputs

    cfg, _ = _viz_project(tmp_path)
    cfg.storage = "jsonl"
    runner_mod.run_pipeline(cfg, ["detect"], resume=False)
    assert verify_outputs(cfg, deep=True) == []
    journal = cfg.dataset.out_dir / "annotations.jsonl"
    lines = [ln for ln in journal.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    journal.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert verify_outputs(cfg) == []  # COCO/manifest still consistent
    issues = verify_outputs(cfg, deep=True)
    assert any(i.kind == "journal" for i in issues)


def test_cli_shards_and_merge(tmp_path):
    from assistlabel.verify import verify_outputs

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(3):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "compat_exports": True,
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    runner = CliRunner()
    for i in range(2):
        res = runner.invoke(app, [
            "run", "-c", str(cfg_path),
            "--shard-index", str(i), "--shard-count", "2",
        ])
        assert res.exit_code == 0, res.output
    out = tmp_path / "out"
    assert (out / "shards" / "shard_0" / "manifest.jsonl").exists()
    assert (out / "shards" / "shard_1" / "manifest.jsonl").exists()
    assert not (out / "annotations.json").exists()
    status_res = runner.invoke(app, ["status", "-c", str(cfg_path)])
    assert status_res.exit_code == 0 and "merge-shards" in status_res.output

    res = runner.invoke(app, ["merge-shards", "-c", str(cfg_path), "--cleanup"])
    assert res.exit_code == 0, res.output
    assert not (out / "shards").exists()
    cfg = load_run_config(cfg_path)
    assert verify_outputs(cfg) == []
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 3 and len(coco["annotations"]) == 3
    assert len(list((out / "depth").glob("*.png"))) == 3
    report = runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=True)
    assert report.skipped == 3 and report.processed == 0 and report.failed == 0


# -- robustness -------------------------------------------------------------
def test_fatal_cuda_error_aborts_depth_phase(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.tasks = ["depth"]

    class _FatalEngine(MockDepthEngine):
        def infer_batch(self, images, **params):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    images = scan_images(cfg.dataset.image_dir)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=len(images))
        with pytest.raises(RuntimeError, match="illegal memory access"):
            _run_depth_phase(cfg, _FatalEngine(), images, manifest, report, progress, pid)
    assert report.failed == 0  # aborted instead of marking every image failed


def test_fatal_cuda_error_aborts_detect_phase(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "img.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _FatalDetect:
        params = {}

        def validate_prompts(self, prompts):
            pass

        def infer(self, image_rgb, prompts=None, **kwargs):
            raise RuntimeError("CUDA error: device-side assert triggered")

    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=1)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=1)
        with pytest.raises(RuntimeError, match="device-side assert"):
            _run_detect_phase(
                cfg, _FatalDetect(), images, manifest, report, progress, pid,
                ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
            )
    assert report.failed == 0
def test_corrupt_annotations_json_recovered_from_journal(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    runner_mod.run_pipeline(cfg, ["detect"], resume=False)
    coco_path = cfg.dataset.out_dir / "annotations.json"
    coco_path.write_text("{truncated", encoding="utf-8")

    report = runner_mod.run_pipeline(cfg, ["detect"], resume=True)
    assert report.failed == 0
    backup = coco_path.with_name(coco_path.name + ".corrupt")
    assert backup.exists()
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2
    from assistlabel.verify import verify_outputs
    assert verify_outputs(cfg) == []


def test_disk_precheck_counts_only_pending_images(tmp_path, monkeypatch):
    cfg, _ = _viz_project(tmp_path)
    runner_mod.run_pipeline(cfg, ["detect"], resume=False)
    monkeypatch.setattr(runner_mod, "_disk_free_bytes", lambda _p: 1)
    # everything is done -> no pending output estimate, resume must not fail
    report = runner_mod.run_pipeline(cfg, ["detect"], resume=True)
    assert report.skipped == 2
    # a non-resume run still needs space and must abort
    with pytest.raises(RuntimeError, match="Estimated output"):
        runner_mod.run_pipeline(cfg, ["detect"], resume=False)


def test_detect_image_batch_groups_requests(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(3):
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
    assert cfg.detect.image_batch == 2

    class _BatchEngine:
        def __init__(self):
            self.params = {}
            self.batch_sizes = []
            self.single_calls = 0

        def validate_prompts(self, prompts):
            pass

        def _dets(self, prompts):
            h, w = 20, 24
            mask = np.zeros((h, w), bool)
            mask[2:6, 2:6] = True
            return [Detection(label=prompts[0], score=0.9, box=(2, 2, 6, 6), mask=mask)]

        def infer(self, image_rgb, prompts=None, **kwargs):
            self.single_calls += 1
            return self._dets(prompts)

        def infer_many(self, images_rgb, prompts=None, **kwargs):
            self.batch_sizes.append(len(images_rgb))
            return [self._dets(prompts) for _ in images_rgb]

    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=3)
    engine = _BatchEngine()
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=3)
        _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert engine.batch_sizes == [2] and engine.single_calls == 1
    assert report.processed == 3 and report.failed == 0
    coco = json.loads((cfg.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 3 and len(coco["annotations"]) == 3


def test_streaming_coco_writer_matches_in_memory_merge(tmp_path):
    cats = [{"id": 1, "name": "car", "supercategory": ""}]
    frags = {
        f"b/img{i}.png": {
            "image": {"file_name": f"b/img{i}.png", "width": 10, "height": 12},
            "annotations": [{
                "category_id": 1, "segmentation": [], "bbox": [0, 0, 1, 1],
                "area": 1, "iscrowd": 0, "score": 0.9,
            }],
            "ontology_hash": "h",
        }
        for i in range(3)
    }
    coco = coco_empty_store(["car"])
    apply_fragments_to_coco(coco, frags)
    path = tmp_path / "stream.json"
    coco_write_from_fragments(path, frags, cats)
    assert json.loads(path.read_text(encoding="utf-8")) == coco


def test_fuse_depth_attaches_mask_stats(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.detect.fuse_depth = True
    report = runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0
    coco = json.loads((cfg.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    anns = coco["annotations"]
    assert anns
    for ann in anns:
        assert "depth_median_m" in ann
        assert ann["depth_min_m"] <= ann["depth_median_m"] <= ann["depth_max_m"]
        assert 0 < ann["depth_valid_ratio"] <= 1

    # without depth PNGs the same config must still succeed without stats
    cfg2 = cfg.model_copy(deep=True)
    cfg2.dataset.out_dir = tmp_path / "out_no_depth"
    cfg2.tasks = ["detect"]
    report2 = runner_mod.run_pipeline(cfg2, ["detect"], resume=False)
    assert report2.failed == 0
    coco2 = json.loads((cfg2.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert all("depth_median_m" not in a for a in coco2["annotations"])


def test_manifest_lock_wait_retries_until_released(tmp_path):
    import threading
    import time

    p = tmp_path / "manifest.jsonl"
    m1 = Manifest(p, lock=True)
    t = threading.Thread(target=lambda: (time.sleep(0.2), m1.release()))
    t.start()
    m2 = Manifest(p, lock=True, lock_timeout=3.0)
    assert m2._lock_fh is not None
    m2.release()
    t.join()

    m3 = Manifest(p, lock=True)
    with pytest.raises(ManifestLockedError):
        Manifest(p, lock=True, lock_timeout=0.1)
    m3.release()


def test_detect_oom_retries_with_halved_prompt_batch(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "img.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect", "device": "cpu",
            "classes": {"car": "car"},
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _RetryEngine:
        def __init__(self):
            self.params = {"prompt_batch": 8}
            self.calls = []

        def validate_prompts(self, prompts):
            pass

        def infer(self, image_rgb, prompts=None, **kwargs):
            self.calls.append(self.params["prompt_batch"])
            if len(self.calls) == 1:
                raise RuntimeError("CUDA out of memory")
            h, w = image_rgb.shape[:2]
            mask = np.zeros((h, w), bool)
            mask[2:6, 2:6] = True
            return [Detection(label=prompts[0], score=0.9, box=(2, 2, 6, 6), mask=mask)]

    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=1)
    engine = _RetryEngine()
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=1)
        _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert engine.calls == [8, 4]
    assert engine.params["prompt_batch"] == 4
    assert report.processed == 1 and report.failed == 0


def test_detect_image_batch_failure_falls_back_per_image(tmp_path):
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

    class _FailingBatchEngine:
        def __init__(self):
            self.params = {}
            self.single_calls = 0

        def validate_prompts(self, prompts):
            pass

        def infer(self, image_rgb, prompts=None, **kwargs):
            self.single_calls += 1
            h, w = image_rgb.shape[:2]
            mask = np.zeros((h, w), bool)
            mask[2:6, 2:6] = True
            return [Detection(label=prompts[0], score=0.9, box=(2, 2, 6, 6), mask=mask)]

        def infer_many(self, images_rgb, prompts=None, **kwargs):
            raise RuntimeError("simulated vision batch OOM")

    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=2)
    engine = _FailingBatchEngine()
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=2)
        _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert engine.single_calls == 2
    assert report.processed == 2 and report.failed == 0


# -- regression tests for robustness/performance refactors -----------------
def test_manifest_load_warns_on_corrupt_middle_line(tmp_path):
    p = tmp_path / "manifest.jsonl"
    p.write_text(
        '{"image": "a.png", "tasks": {}}\n'
        "{not json\n"
        '{"image": "b.png", "tasks": {}}\n',
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match="corrupted manifest line"):
        m = Manifest(p)
    assert set(m.records) == {"a.png", "b.png"}


def test_manifest_load_tolerates_torn_tail_silently(tmp_path, recwarn):
    p = tmp_path / "manifest.jsonl"
    p.write_text(
        '{"image": "a.png", "tasks": {}}\n'
        '{"image": "b.png", "tasks": {',
        encoding="utf-8",
    )
    m = Manifest(p)
    assert set(m.records) == {"a.png"}
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_run_pipeline_releases_lock_when_final_save_fails(tmp_path, monkeypatch):
    cfg, _ = _viz_project(tmp_path)
    cfg.tasks = ["depth"]

    def _boom(self):
        raise OSError("disk full")

    if getattr(cfg, "storage", "sqlite") == "sqlite":
        from assistlabel.core.store import RunStore
        monkeypatch.setattr(RunStore, "save", _boom)
    else:
        monkeypatch.setattr(runner_mod.Manifest, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        runner_mod.run_pipeline(cfg, ["depth"], resume=False)

    manifest_path = out_paths(cfg.dataset.out_dir, "x")["manifest"]
    m = Manifest(manifest_path, lock=True)  # must not raise ManifestLockedError
    m.release()


def test_detect_cleanup_failure_does_not_mask_fatal_error(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "img.png"), np.zeros((20, 24, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu", "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)

    class _FatalDetect:
        params = {}

        def validate_prompts(self, prompts):
            pass

        def infer(self, image_rgb, prompts=None, **kwargs):
            raise RuntimeError("CUDA error: device-side assert triggered")

    def _persist_boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runner_mod, "coco_write_from_fragments", _persist_boom)
    images = scan_images(raw)
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=1)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=1)
        with pytest.raises(RuntimeError, match="device-side assert"):
            _run_detect_phase(
                cfg, _FatalDetect(), images, manifest, report, progress, pid,
                ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
            )


def test_phase_failure_count_is_local_to_phase(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.tasks = ["depth"]
    images = scan_images(cfg.dataset.image_dir)

    class _OneBadDepth(MockDepthEngine):
        def infer_batch(self, images, **params):
            outs = super().infer_batch(images)
            outs[0] = {"depth_m": np.zeros_like(outs[0]["depth_m"])}
            return outs

    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images), failed=7)  # failures from an earlier task
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=len(images))
        phase_failed = _run_depth_phase(
            cfg, _OneBadDepth(), images, manifest, report, progress, pid
        )
    assert phase_failed == 1
    assert report.failed == 8
    assert report.processed == 1


def test_legacy_detect_records_without_new_hashes_stay_compatible(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    assert runner_mod.run_pipeline(cfg, ["detect"], resume=False).failed == 0
    manifest_path = out_paths(cfg.dataset.out_dir, "x")["manifest"]
    m = Manifest(manifest_path)
    for rec in m.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        entry.pop("ontology_order_hash", None)
        entry.pop("detect_geometry_hash", None)
    m.save()
    report = runner_mod.run_pipeline(cfg, ["detect"], resume=True)
    assert report.failed == 0 and report.skipped == 2 and report.processed == 0


def test_coco_unsafe_filenames_rejected(tmp_path):
    from assistlabel.io.annotations import export_labelme, export_ultralytics
    from assistlabel.io.dataset import resolve_image_path

    raw = tmp_path / "raw"
    raw.mkdir()
    outside = tmp_path / "outside.png"
    cv2.imwrite(str(outside), np.zeros((10, 10, 3), np.uint8))
    cv2.imwrite(str(raw / "ok.png"), np.zeros((10, 10, 3), np.uint8))

    assert resolve_image_path(raw, "ok.png") == raw / "ok.png"
    assert resolve_image_path(raw, "../outside.png") is None
    assert resolve_image_path(raw, str(outside)) is None
    link = raw / "escape.png"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        link = None
    if link is not None:
        assert resolve_image_path(raw, "escape.png") is None

    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "ok.png", 10, 10)
    coco_upsert_image(coco, "../outside.png", 10, 10)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1, "segmentation": [],
        "bbox": [1, 1, 2, 2], "area": 4, "iscrowd": 0, "score": 0.9,
    })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    stats = export_ultralytics(coco_path, tmp_path / "ultra", image_dir=raw, split=1.0)
    assert stats == {"train": 1, "val": 0}
    lm = export_labelme(coco_path, tmp_path / "lm", image_dir=raw)
    assert lm["images"] == 1


def test_palette_is_unique_and_consistent_between_viz_overlays():
    from assistlabel.viz.overlay import _color_for_class, class_palette, palette_color

    pal = _semantic_palette(40)
    assert pal.shape == (40, 3)
    # base colors (background + 20 tab20 classes) must all be distinct
    base = pal[:21]
    assert len({tuple(int(v) for v in row) for row in base}) == 21
    # detect_viz and semantic_viz use the exact same BGR value per category_id
    for cid in (0, 1, 7, 20, 27):
        assert tuple(int(v) for v in pal[cid]) == palette_color(cid)
        assert _color_for_class("car", {"car": cid}) == palette_color(cid)
    assert np.array_equal(class_palette(32), _semantic_palette(32))


def test_review_list_is_stratified_and_seed_reproducible(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    coco = coco_empty_store(["car"])
    # 10 zero-detection images, 10 low-score images, 10 high-score images
    for i in range(10):
        coco_upsert_image(coco, f"empty_{i:02d}.png", 10, 10)
    ann_id = 1
    for prefix, score in (("low", 0.55), ("high", 0.95)):
        for i in range(10):
            iid = coco_upsert_image(coco, f"{prefix}_{i:02d}.png", 10, 10)
            coco["annotations"].append({
                "id": ann_id, "image_id": iid, "category_id": 1,
                "segmentation": [], "bbox": [1, 1, 2, 2], "area": 4,
                "iscrowd": 0, "score": score,
            })
            ann_id += 1
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")

    picked = sample_review_list(out, n=3, seed=7)
    assert len(picked) == 3
    assert picked[0].startswith("empty_")  # zero-detection first
    assert any(p.startswith("low_") for p in picked)
    assert any(p.startswith("high_") for p in picked)  # stratified coverage
    assert sample_review_list(out, n=3, seed=7) == picked
    # all 30 selected when n >= dataset
    assert len(sample_review_list(out, n=100, seed=7)) == 30
    assert sample_review_list(out, n=0) == []


def test_iter_coco_streams_across_small_chunks(tmp_path):
    from assistlabel.io.annotations import iter_coco

    data = {
        "info": {"description": "测试数据", "nums": [1, 2, 3]},
        "images": [
            {"id": 1, "file_name": "a.png", "width": 10, "height": 10},
            {"id": 2, "file_name": "子目录/b.png", "width": 20, "height": 20},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1,
             "segmentation": {"size": [10, 10], "counts": "abc"},
             "bbox": [1, 1, 2, 2], "area": 4, "iscrowd": 0, "score": 0.9},
            {"id": 2, "image_id": 2, "category_id": 1,
             "segmentation": [], "bbox": [0, 0, 1, 1], "area": 1,
             "iscrowd": 0, "score": 0.5},
        ],
        "categories": [{"id": 1, "name": "car", "supercategory": ""}],
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    for chunk in (1, 3, 17, 4096):
        sections = {}
        for event, key, value in iter_coco(path, chunk_size=chunk):
            if event == "array_start":
                sections[key] = []
            elif event == "item":
                sections[key].append(value)
            elif event == "value":
                sections[key] = value
        assert sections == data


def test_iter_coco_rejects_malformed(tmp_path):
    from assistlabel.io.annotations import iter_coco

    truncated = tmp_path / "truncated.json"
    truncated.write_text('{"images": [{"id": 1', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        list(iter_coco(truncated, chunk_size=4))

    not_object = tmp_path / "list.json"
    not_object.write_text("[]", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        list(iter_coco(not_object))


def test_streaming_stats_matches_in_memory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    coco = coco_empty_store(["car", "pedestrian"])
    ids = [coco_upsert_image(coco, f"img{i}.png", 10, 10) for i in range(3)]
    for n, (iid, score) in enumerate(zip(ids, [0.8, 0.65, 0.95]), start=1):
        coco["annotations"].append({
            "id": n, "image_id": iid, "category_id": 1 + (n % 2),
            "segmentation": [], "bbox": [0, 0, 2, 2], "area": 4,
            "iscrowd": 0, "score": score,
        })
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")

    streamed = collect_stats(out)
    in_memory = collect_stats(out, coco=coco)
    assert streamed == in_memory
    assert sample_review_list(out, n=2) == sample_review_list(out, n=2, coco=coco)


def test_depth_phase_halves_runtime_batch_on_oom(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.tasks = ["depth"]
    cfg.depth.batch_size = 2
    images = scan_images(cfg.dataset.image_dir)

    class _OOMOnce(MockDepthEngine):
        def __init__(self):
            super().__init__()
            self.batch_calls = 0
            self.single_calls = 0

        def infer_batch(self, images, **params):
            self.batch_calls += 1
            if self.batch_calls == 1:
                raise RuntimeError("CUDA out of memory")
            return super().infer_batch(images, **params)

        def infer(self, image_rgb, **params):
            self.single_calls += 1
            return super().infer(image_rgb, **params)

    engine = _OOMOnce()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("depth", total=len(images))
        phase_failed = _run_depth_phase(
            cfg, engine, images, manifest, report, progress, pid
        )
    assert phase_failed == 0
    assert report.processed == 2 and report.failed == 0
    assert engine.single_calls == 2  # first batch degraded to per-image calls
    assert manifest.is_done(str(images[0]), "depth")
    assert manifest.is_done(str(images[1]), "depth")


def test_atomic_write_durable_fsync_and_env_toggle(tmp_path, monkeypatch):
    from assistlabel.io.dataset import atomic_write, durable_writes_enabled

    calls = []
    orig_fsync = os.fsync

    def counting_fsync(fd):
        calls.append(fd)
        return orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)
    p = tmp_path / "x.json"
    with atomic_write(p, durable=True) as f:
        f.write("ok")
    assert p.read_text(encoding="utf-8") == "ok"
    assert calls  # at least the temp file (and dir on POSIX)
    calls.clear()
    with atomic_write(p, durable=False) as f:
        f.write("ok2")
    assert calls == []

    monkeypatch.setenv("ASSISTLABEL_FSYNC", "0")
    assert durable_writes_enabled() is False
    monkeypatch.setenv("ASSISTLABEL_FSYNC", "1")
    assert durable_writes_enabled() is True


def test_fragment_store_append_durable_fsync(tmp_path, monkeypatch):
    from assistlabel.io.annotations import fragment_store_append

    calls = []
    orig_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), orig_fsync(fd))[1])
    p = tmp_path / "annotations.jsonl"
    fragment_store_append(p, {"image": {"file_name": "a.png"}, "annotations": []})
    assert calls == []
    fragment_store_append(
        p, {"image": {"file_name": "b.png"}, "annotations": []}, durable=True
    )
    assert calls
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2


def test_auto_image_batch_uses_config_or_device_memory(tmp_path):
    from assistlabel.runner import _auto_image_batch
    from assistlabel.core.config import RunConfig
    from types import SimpleNamespace

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "detect": {"classes": {"car": "car"}},
    })

    def engine(mem_gb, device="cuda"):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(mem_gb * (1024 ** 3))
            ))
        )
        return SimpleNamespace(_torch=fake_torch, device=device)

    assert _auto_image_batch(cfg, engine(80)) == 8
    assert _auto_image_batch(cfg, engine(24)) == 4
    assert _auto_image_batch(cfg, engine(16)) == 2
    assert _auto_image_batch(cfg, engine(8)) == 1
    assert _auto_image_batch(cfg, engine(80, device="cpu")) == 1

    cfg.detect.image_batch = 3
    assert _auto_image_batch(cfg, engine(80)) == 3


def test_auto_detect_batching_prompt_and_decode_defaults(tmp_path):
    from assistlabel.runner import _auto_detect_batching
    from assistlabel.core.config import RunConfig
    from types import SimpleNamespace

    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "out")},
        "detect": {"classes": {"car": "car"}},
    })

    def engine(mem_gb, params):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(get_device_properties=lambda dev: SimpleNamespace(
                total_memory=int(mem_gb * (1024 ** 3))
            ))
        )
        return SimpleNamespace(_torch=fake_torch, device="cuda", params=params)

    e80 = engine(80, {"prompt_batch": 8})
    _auto_detect_batching(cfg, e80, 22)
    # decode batch is capped at the memory-safe 16 even on 80GB cards
    assert e80.params["prompt_batch"] == 22 and e80.params["decode_batch"] == 16

    e24 = engine(24, {"prompt_batch": 8})
    _auto_detect_batching(cfg, e24, 22)
    assert e24.params["prompt_batch"] == 16 and e24.params["decode_batch"] == 16

    # explicit prompt_batch wins; decode_batch still auto-set when absent
    cfg.detect.prompt_batch = 6
    e_exp = engine(80, {"prompt_batch": 6})
    _auto_detect_batching(cfg, e_exp, 22)
    assert e_exp.params["prompt_batch"] == 6 and e_exp.params["decode_batch"] == 16


def test_run_pipeline_preloads_detect_in_background_on_high_vram(tmp_path, monkeypatch):
    cfg, _ = _viz_project(tmp_path)
    calls = []
    orig_load = runner_mod._load_engine

    def spy_load(cfg_, registry, model_key, *args, **kwargs):
        calls.append((model_key, kwargs.get("announce", True), threading.current_thread().name))
        return orig_load(cfg_, registry, model_key, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "_load_engine", spy_load)
    monkeypatch.setattr(runner_mod, "_device_memory_gb", lambda _engine: 80.0)
    report = runner_mod.run_pipeline(cfg, ["depth", "detect"], resume=False)
    assert report.failed == 0 and report.processed == 4
    # detect engine was preloaded (quietly, off the main thread) during depth
    preloads = [c for c in calls if c[0] == "mock-detect" and c[1] is False]
    assert preloads and preloads[0][2] != "MainThread"
    # depth model is unloaded before detect phase, detect results still complete
    coco = json.loads((cfg.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2


def test_qa_manifest_errors_use_last_record_per_image(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "annotations.json").write_text(json.dumps(coco_empty_store(["car"])), encoding="utf-8")
    lines = [
        json.dumps({"image": "/data/x/broken.png",
                    "tasks": {"depth": {"status": "failed", "error": "boom"}}}),
        json.dumps({"image": "/data/x/broken.png",
                    "tasks": {"depth": {"status": "done", "error": "fixed"}}}),
    ]
    (out / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert collect_stats(out)["errors"] == []


def test_cli_run_gpus_dynamic_workers_share_root_store(tmp_path):
    cfg, cfg_path = _viz_project(tmp_path)
    res = CliRunner().invoke(app, [
        "run", "-c", str(cfg_path), "--gpus", "2", "--no-resume",
    ])
    assert res.exit_code == 0, res.output
    out = cfg.dataset.out_dir
    coco = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2
    assert len(list((out / "depth").glob("*.png"))) == 2
    assert (out / "state.sqlite3").is_file()
    # v3 dynamic pool writes directly to the root out_dir (no shard merge).
    assert not (out / "shards").exists()
    assert (out / "workers" / "logs" / "worker_0.log").exists()
    assert (out / "workers" / "logs" / "worker_1.log").exists()


def test_cli_run_gpus_conflicts_with_manual_shards(tmp_path):
    _, cfg_path = _viz_project(tmp_path)
    res = CliRunner().invoke(app, [
        "run", "-c", str(cfg_path), "--gpus", "2", "--shard-index", "0",
        "--shard-count", "2",
    ])
    assert res.exit_code == 2


def test_detect_phase_prefetch_pipeline_uses_prepared_batches(tmp_path):
    cfg, _ = _viz_project(tmp_path)
    cfg.detect.image_batch = 2
    images = scan_images(cfg.dataset.image_dir)

    class _PrepEngine(MockDetectEngine):
        def __init__(self):
            super().__init__()
            self.prepared_calls = []
            self.prepared_infer = 0

        def prepare_images(self, rgbs):
            self.prepared_calls.append(len(rgbs))
            return {"pixel_values": np.zeros((len(rgbs), 3, 4, 4), np.float32)}

        def infer_many_prepared(self, prepared, prompts, **kwargs):
            self.prepared_infer += 1
            n = int(prepared["pixel_values"].shape[0])
            return [MockDetectEngine.infer(
                self, np.zeros((4, 4, 3), np.uint8), prompts=prompts, **kwargs
            ) for _ in range(n)]

    engine = _PrepEngine()
    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"])
    report = RunReport(total=len(images))
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=len(images))
        phase_failed = _run_detect_phase(
            cfg, engine, images, manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    assert phase_failed == 0 and report.processed == 2 and report.failed == 0
    assert engine.prepared_calls == [2] and engine.prepared_infer == 1
    assert manifest.is_done(str(images[0]), "detect")
    assert manifest.is_done(str(images[1]), "detect")

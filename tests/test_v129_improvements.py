"""Regression tests for the remaining P1/P2/P3 optimization round."""

from __future__ import annotations

import json
import queue
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from assistlabel import runner as runner_mod
from assistlabel.cli import app
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.pipeline import Manifest
from assistlabel.io.annotations import (
    coco_empty_store,
    coco_save,
    coco_upsert_image,
    export_ultralytics,
    fragment_line_bytes,
)
from assistlabel.io.dataset import (
    image_dimensions,
    out_paths,
    scan_images,
)
from assistlabel.io.depth_io import (
    read_depth_png,
    resolve_png_strategy,
    save_depth_png,
)
from assistlabel.runner import (
    _balanced_shard,
    _decode_rgb_and_hash,
    _make_gpu_jpeg_decoder,
    _SharedDecodeProducer,
    build_viz,
    run_pipeline,
)
from assistlabel.verify import verify_outputs


def _cfg(tmp_path: Path, **overrides) -> RunConfig:
    data = {
        "dataset": {"image_dir": str(tmp_path / "raw"),
                    "out_dir": str(tmp_path / "out")},
        "tasks": ["depth", "detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    }
    data.update(overrides)
    return RunConfig.model_validate(data)


def test_gpu_jpeg_decoder_override_selective_and_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSISTLABEL_GPU_JPEG", raising=False)
    assert _make_gpu_jpeg_decoder("cuda") is None

    jpg = tmp_path / "a.jpg"
    png = tmp_path / "b.png"
    img = np.full((12, 16, 3), 77, np.uint8)
    cv2.imwrite(str(jpg), img)
    cv2.imwrite(str(png), img)
    calls = []

    def override(path):
        calls.append(path.name)
        return np.full((12, 16, 3), 5, np.uint8), "override-hash"

    rgb, digest = _decode_rgb_and_hash(jpg, override)
    assert calls == ["a.jpg"] and digest == "override-hash"
    assert int(rgb[0, 0, 0]) == 5
    # PNG never uses the JPEG override
    rgb2, digest2 = _decode_rgb_and_hash(png, override)
    assert calls == ["a.jpg"] and digest2 != "override-hash"
    assert rgb2.shape == (12, 16, 3)
    # An override error falls back to the normal CPU decoder
    def broken(path):
        raise RuntimeError("nvjpeg failed")

    rgb3, digest3 = _decode_rgb_and_hash(jpg, broken)
    assert rgb3.shape == (12, 16, 3)
    assert int(rgb3[0, 0, 0]) == 77


def test_png_strategy_auto_and_roundtrip(tmp_path):
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    smooth = 1.0 + 10.0 * (xx / 256.0 + yy / 256.0)
    noise = np.random.default_rng(0).random((256, 256), dtype=np.float32) * 20 + 1
    assert resolve_png_strategy(smooth, "auto") == "default"
    assert resolve_png_strategy(noise, "auto") == "rle"
    assert resolve_png_strategy(smooth, "rle") == "rle"
    assert resolve_png_strategy(smooth, "bogus") == "default"
    p = tmp_path / "smooth.png"
    save_depth_png(smooth, p, compression=1, strategy="auto")
    back = read_depth_png(p)
    assert np.abs(back - smooth).max() < 1e-3
    p2 = tmp_path / "noise.png"
    save_depth_png(noise, p2, compression=1, strategy="auto")
    assert np.abs(read_depth_png(p2) - noise).max() < 1e-3
    with pytest.raises(Exception, match="png_strategy"):
        _cfg(tmp_path, depth={"model": "mock-depth", "png_strategy": "bogus"})


def test_shared_decode_partial_subsets_and_preprocess_skip(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(3):
        p = raw / f"img{i}.png"
        cv2.imwrite(str(p), np.full((8, 10, 3), i * 20, np.uint8))
        paths.append(p)
    decode_calls = []
    orig = runner_mod._read_image_rgb_and_hash

    def spy(p):
        decode_calls.append(p.name)
        return orig(p)

    monkeypatch.setattr(runner_mod, "_read_image_rgb_and_hash", spy)
    prep_calls = []

    def preprocess(rgb):
        prep_calls.append(rgb.shape)
        return ("pre", rgb.shape)

    shared = _SharedDecodeProducer(
        paths, depth_maxsize=2, depth_workers=2,
        detect_maxsize=2, detect_workers=2, preprocess=preprocess,
        depth_paths={str(paths[0]), str(paths[2])},
        detect_paths={str(paths[1]), str(paths[2])},
    )

    def drain(q, sentinel):
        out = []
        while True:
            item = q.get(timeout=5.0)
            if item is sentinel:
                return out
            out.append(item)

    depth_items = []
    detect_items = []
    t1 = threading.Thread(target=lambda: depth_items.extend(
        drain(shared.depth_q, shared.sentinel)))
    t2 = threading.Thread(target=lambda: detect_items.extend(
        drain(shared.detect_q, shared.sentinel)))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    shared.consumer_done()
    shared.consumer_done()
    shared.force_stop()
    assert sorted(decode_calls) == ["img0.png", "img1.png", "img2.png"]
    assert [Path(it[0]).name for it in depth_items] == ["img0.png", "img2.png"]
    assert [Path(it[0]).name for it in detect_items] == ["img1.png", "img2.png"]
    assert len(prep_calls) == 2  # skipped for detect-only img1
    # detect-only item has no depth payload; depth-only item has no RGB
    assert depth_items[0][1] is not None
    assert detect_items[0][1] is not None
    assert detect_items[0][1].shape == (8, 10, 3)


def test_weighted_shard_uses_pixel_cost_not_file_size(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    paths = []
    # small-file 4K smooth PNGs vs large-file 1080p noisy JPEGs
    for i in range(2):
        p = raw / f"big_px_{i}.png"
        cv2.imwrite(str(p), np.zeros((1080, 1920, 3), np.uint8))
        paths.append(p)
    for i in range(2):
        p = raw / f"big_file_{i}.jpg"
        cv2.imwrite(
            str(p),
            rng.integers(0, 255, (540, 960, 3), dtype=np.uint8),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        paths.append(p)
    parts = [_balanced_shard(paths, i, 2) for i in range(2)]
    assert sorted(p for part in parts for p in part) == sorted(paths)
    # each shard should contain one 1080p-pixel PNG and one small JPEG
    for part in parts:
        names = sorted(p.name.rsplit("_", 1)[0] + p.suffix for p in part)
        assert names == ["big_file.jpg", "big_px.png"]


def test_webp_and_tiff_dimensions(tmp_path):
    img = np.zeros((24, 36, 3), np.uint8)
    for suffix in (".webp", ".tiff", ".tif"):
        p = tmp_path / f"img{suffix}"
        assert cv2.imwrite(str(p), img)
        assert image_dimensions(p) == (36, 24), suffix


def test_verify_quick_skips_annotation_geometry_checks(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.png"), np.zeros((24, 32, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0
    from assistlabel.core.store import RunStore, store_path

    store = RunStore(store_path(cfg.dataset.out_dir))
    try:
        frag = store.get_annotation("a.png")
        frag["annotations"][0]["bbox"] = [0, 0, 0, 5]
        frag["annotations"][0]["category_id"] = 999
        store.put_annotation(frag)
    finally:
        store.release()
    assert any(i.kind == "invalid" for i in verify_outputs(cfg))
    assert not any(
        i.kind == "invalid" for i in verify_outputs(cfg, quick=True)
    )
    res = CliRunner().invoke(
        app, ["verify", "-c", str(cfg_path), "--quick", "--json"]
    )
    assert res.exit_code == 0, res.output


def test_export_ultralytics_stratified_split_covers_rare_class(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    names = []
    for i in range(12):
        name = f"img{i}.jpg"
        cv2.imwrite(str(raw / name), np.zeros((20, 20, 3), np.uint8))
        names.append(name)
    coco = coco_empty_store(["car", "rare"])
    for i, name in enumerate(names):
        iid = coco_upsert_image(coco, name, 20, 20)
        classes = [1] if i >= 2 else [2]
        for cid in classes:
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1,
                "image_id": iid, "category_id": cid,
                "segmentation": [], "bbox": [1, 1, 8, 8],
                "area": 64, "iscrowd": 0, "score": 0.9,
            })
    coco_path = tmp_path / "annotations.json"
    coco_save(coco, coco_path)
    out = tmp_path / "ultra"
    stats = export_ultralytics(
        coco_path, out, raw, split=0.8, seed=0, workers=2,
    )
    assert stats["train"] + stats["val"] == 12
    seen = {"train": set(), "val": set()}
    for bucket in ("train", "val"):
        for f in (out / "labels" / bucket).glob("*.txt"):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen[bucket].add(int(line.split()[0]))
    assert 0 in seen["train"] and 0 in seen["val"]
    # rare class appears in both splits (2 images, one per split)
    assert 1 in seen["train"] and 1 in seen["val"]


def test_status_shard_rows_have_pending_and_eta(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        cv2.imwrite(str(raw / f"img{i}.png"), np.zeros((16, 20, 3), np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "depth": {"model": "mock-depth", "device": "cpu"},
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    images = scan_images(raw)
    assigned0 = _balanced_shard(images, 0, 2)
    assert assigned0
    shard0 = cfg.dataset.out_dir / "shards" / "shard_0"
    shard1 = cfg.dataset.out_dir / "shards" / "shard_1"
    shard0.mkdir(parents=True)
    shard1.mkdir(parents=True)
    sm = Manifest(shard0 / "manifest.jsonl")
    sm.mark(str(assigned0[0]), "depth", "done", seconds=2.0)
    sm.save()
    res = CliRunner().invoke(
        app, ["status", "-c", str(cfg_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    row = next(r for r in payload["shards"] if r["shard"] == "shard_0")
    depth = row["tasks"]["depth"]
    assert row["assigned"] == len(assigned0)
    assert depth["done"] == 1
    assert depth["pending"] == len(assigned0) - 1
    assert depth["avg_seconds"] == 2.0
    if len(assigned0) > 1:
        assert depth["eta"] != "-"


def test_viz_max_side_downscales_previews(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("a.png",):
        cv2.imwrite(str(raw / name), np.zeros((60, 80, 3), np.uint8))
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.png", 80, 60)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [[5.0, 5.0, 70.0, 5.0, 70.0, 50.0, 5.0, 50.0]],
        "bbox": [5.0, 5.0, 65.0, 45.0], "area": 2925.0,
        "iscrowd": 0, "score": 0.9,
    })
    cfg = _cfg(tmp_path, tasks=["detect"], depth={},
               detect={"model": "mock-detect", "device": "cpu",
                       "classes": {"car": "car"}})
    cfg.dataset.out_dir.mkdir(parents=True)
    coco_save(coco, cfg.dataset.out_dir / "annotations.json")
    counts = build_viz(cfg, ["semantic", "detect"], max_side=20)
    assert counts["semantic"] == 1 and counts["detect"] == 1
    for sub in ("semantic_viz", "detect_viz"):
        out_img = cv2.imread(str(cfg.dataset.out_dir / sub / "a.jpg"))
        assert max(out_img.shape[:2]) <= 20
    res = CliRunner().invoke(app, ["help", "viz"])
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.output)
    assert res.exit_code == 0 and "--max-side" in plain


def test_sam3_fast_preprocess_bf16_on_cuda_device():
    torch = pytest.importorskip("torch")

    class _IP:
        size = SimpleNamespace(height=8, width=8)
        image_mean = (0.5, 0.5, 0.5)
        image_std = (0.5, 0.5, 0.5)
        rescale_factor = 1.0 / 255.0
        do_rescale = True
        do_normalize = True

    from assistlabel.engines.sam3 import Sam3Engine

    engine = Sam3Engine("x", {"fast_preprocess": True})
    engine._torch = torch
    engine._processor = SimpleNamespace(image_processor=_IP())
    engine.device = "cuda"  # CPU torch is fine for dtype/shape check
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    prepared = engine.prepare_images([img])
    assert prepared["pixel_values"].dtype == torch.bfloat16
    assert tuple(prepared["pixel_values"].shape) == (1, 3, 8, 8)
    assert prepared["original_sizes"].tolist() == [[4, 6]]


def test_fragment_line_bytes_ends_with_newline_and_annotations_last():
    frag = {
        "image": {"file_name": "a.png", "width": 8, "height": 6},
        "ontology_hash": "h",
        "annotations": [{"category_id": 1}],
    }
    raw = fragment_line_bytes(frag)
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert text.rfind('"annotations"') > text.find('"ontology_hash"')
    parsed = json.loads(text)
    assert parsed["annotations"] == [{"category_id": 1}]

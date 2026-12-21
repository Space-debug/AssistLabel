"""Regression tests for the P0 robustness fixes:

- config rejects duplicate / empty prompts and duplicate YAML keys
- SAM3 prompt token-length validation fails early with a clear error
- rle mode checks pycocotools up front
- depth sentinel judges median (single far outlier allowed) and records saturation
- journal append repairs a torn tail line
- verify loads COCO once and catches missing/mismatched/stale detect records
- ontology/redo fragment filtering + classes.txt rebuild + export guard
- detect fallback halves prompt_batch and reuses vision via infer_fallback
"""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.core.engine import Detection, EngineError
from assistlabel.core.pipeline import Manifest, RunReport
from assistlabel.engines.sam3 import Sam3Engine
from assistlabel.io.annotations import (
    apply_fragments_to_coco,
    coco_empty_store,
    coco_upsert_image,
    export_ultralytics,
    fragment_store_append,
    fragment_store_load,
    fragment_store_path,
    rle_encode,
)
from assistlabel.io.dataset import out_paths
from assistlabel.io.depth_io import read_depth_png
from assistlabel.runner import (
    _check_rle_dependency,
    _load_ontology_fragments,
    _run_detect_phase,
    make_depth_writer,
    rebuild_detect_coco,
    run_pipeline,
)
from assistlabel.verify import verify_outputs


# -- config validation ------------------------------------------------------
def test_config_rejects_duplicate_prompts():
    with pytest.raises(ValidationError, match="share the same prompt"):
        RunConfig.model_validate({
            "dataset": {"image_dir": "raw", "out_dir": "out"},
            "tasks": ["detect"],
            "detect": {"classes": {"car": "car", "vehicle": "car"}},
        })


def test_config_rejects_empty_prompt():
    with pytest.raises(ValidationError, match="empty prompt"):
        RunConfig.model_validate({
            "dataset": {"image_dir": "raw", "out_dir": "out"},
            "tasks": ["detect"],
            "detect": {"classes": {"car": "   "}},
        })


def test_config_load_rejects_duplicate_yaml_keys(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(
        "dataset: {image_dir: raw, out_dir: out}\n"
        "tasks: [detect]\n"
        "detect:\n"
        "  classes:\n"
        "    car: car\n"
        "    car: truck\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate key in run config"):
        load_run_config(cfg)


def test_detect_requires_nonempty_classes(tmp_path):
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(tmp_path), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
    })
    with pytest.raises(EngineError, match="non-empty detect.classes"):
        run_pipeline(cfg, ["detect"])


# -- SAM3 prompt length validation ------------------------------------------
class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split())))


def _engine_with_fake_text_stack():
    engine = Sam3Engine()
    engine._processor = types.SimpleNamespace(tokenizer=_FakeTokenizer())
    engine._model = types.SimpleNamespace(
        text_encoder=types.SimpleNamespace(
            config=types.SimpleNamespace(max_position_embeddings=32)
        )
    )
    return engine


def test_sam3_validate_prompts_accepts_short():
    engine = _engine_with_fake_text_stack()
    engine.validate_prompts(["car", "pedestrian walking on the road"])


def test_sam3_validate_prompts_rejects_overlong():
    engine = _engine_with_fake_text_stack()
    long_prompt = " ".join(["word"] * 33)
    with pytest.raises(EngineError, match="32-token"):
        engine.validate_prompts(["car", long_prompt])


# -- rle dependency ---------------------------------------------------------
def test_rle_missing_pycocotools_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    with pytest.raises(EngineError, match="pycocotools"):
        _check_rle_dependency()


# -- depth sentinel ---------------------------------------------------------
def _depth_cfg(tmp_path: Path) -> RunConfig:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    return RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["depth"],
        "depth": {"model": "da3-metric-L"},
    })


def test_depth_sentinel_allows_single_far_outlier(tmp_path):
    cfg = _depth_cfg(tmp_path)
    img_path = tmp_path / "raw" / "a.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), np.uint8))
    depth = np.full((8, 8), 5.0, dtype=np.float32)
    depth[0, 0] = 250.0
    extra = make_depth_writer(cfg)(img_path, {"depth_m": depth})
    assert extra["depth_saturated_ratio"] > 0
    loaded = read_depth_png(out_paths(cfg.dataset.out_dir, img_path, cfg.dataset.image_dir)["depth_png"])
    assert loaded[1, 1] == pytest.approx(5.0, abs=1e-3)
    assert loaded[0, 0] == pytest.approx(65.535, abs=1e-3)  # clipped at uint16 mm


def test_depth_sentinel_rejects_all_far(tmp_path):
    cfg = _depth_cfg(tmp_path)
    img_path = tmp_path / "raw" / "a.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="median"):
        make_depth_writer(cfg)(img_path, {"depth_m": np.full((8, 8), 250.0, np.float32)})


def test_depth_sentinel_rejects_mostly_invalid(tmp_path):
    cfg = _depth_cfg(tmp_path)
    img_path = tmp_path / "raw" / "a.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), np.uint8))
    depth = np.zeros((8, 8), np.float32)
    depth[0, 0] = 5.0
    with pytest.raises(ValueError, match="invalid pixels"):
        make_depth_writer(cfg)(img_path, {"depth_m": depth})


# -- journal torn tail ------------------------------------------------------
def test_journal_append_repairs_torn_tail(tmp_path):
    journal = tmp_path / "annotations.jsonl"
    journal.write_text('{"image": {"file_name": "torn.png"}, "annotations": [', encoding="utf-8")
    frag = {
        "image": {"file_name": "next.png", "width": 8, "height": 8},
        "annotations": [{"category_id": 1}],
        "ontology_hash": "abc",
    }
    fragment_store_append(journal, frag)
    loaded = fragment_store_load(journal)
    assert "next.png" in loaded
    assert loaded["next.png"]["annotations"] == [{"category_id": 1}]


# -- ontology fragment filtering / drop old annotations ---------------------
def test_load_ontology_fragments_drops_stale_hash(tmp_path):
    journal = tmp_path / "annotations.jsonl"
    fragment_store_append(journal, {
        "image": {"file_name": "old.png", "width": 8, "height": 8},
        "annotations": [], "ontology_hash": "old",
    })
    fragment_store_append(journal, {
        "image": {"file_name": "new.png", "width": 8, "height": 8},
        "annotations": [], "ontology_hash": "new",
    })
    fragment_store_append(journal, {
        "image": {"file_name": "legacy.png", "width": 8, "height": 8},
        "annotations": [],
    })
    kept, dropped = _load_ontology_fragments(journal, "new", drop_stale=True)
    # both old-hash and legacy (unhashed) fragments are dropped during redo
    assert set(kept) == {"new.png"}
    assert dropped == {"old.png", "legacy.png"}
    # without redo the fragments are preserved (backward-compatible resume)
    kept2, dropped2 = _load_ontology_fragments(journal, "new", drop_stale=False)
    assert len(kept2) == 3 and dropped2 == set()


def test_apply_fragments_drop_names_removes_old_images_and_annotations():
    coco = coco_empty_store(["car"])
    for name in ("old.png", "new.png"):
        iid = coco_upsert_image(coco, name, 8, 8)
        coco["annotations"].append({
            "id": iid, "image_id": iid, "category_id": 1,
            "segmentation": [], "bbox": [0, 0, 1, 1], "area": 1,
            "iscrowd": 0, "score": 0.9,
        })
    frags = {"new.png": {"image": {"file_name": "new.png", "width": 8, "height": 8},
                          "annotations": []}}
    apply_fragments_to_coco(coco, frags, drop_names={"old.png"})
    assert [im["file_name"] for im in coco["images"]] == ["new.png"]
    assert coco["annotations"] == []


def _detect_project(tmp_path: Path, classes: dict | None = None, storage: str = "sqlite"):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for i in range(2):
        cv2.imwrite(str(raw / f"img{i}.png"), rng.integers(0, 255, (40, 60, 3), np.uint8))
    run_yaml = tmp_path / "run.yaml"
    cfg_data = {
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "storage": storage,
        "tasks": ["detect"],
        "detect": {
            "model": "mock-detect",
            "device": "cpu",
            "classes": classes or {"car": "car"},
        },
    }
    run_yaml.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return load_run_config(run_yaml), run_yaml


def test_rebuild_updates_classes_and_drops_stale_after_redo(tmp_path):
    cfg, run_yaml = _detect_project(tmp_path, {"car": "car"}, storage="jsonl")
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0

    # simulate an interrupted --redo-detect after an ontology change:
    # journal has one old-hash fragment and one new-hash fragment only
    cfg2 = load_run_config(run_yaml)
    cfg2.detect.classes = {"pedestrian": "person"}
    runner_mod = __import__("assistlabel.runner", fromlist=["_ontology_hash"])
    new_hash = runner_mod._ontology_hash(cfg2)
    new_order_hash = runner_mod._ontology_order_hash(cfg2)
    journal = fragment_store_path(cfg2.dataset.out_dir / "annotations.json")
    lines = journal.read_text(encoding="utf-8").splitlines()
    old = [json.loads(l) for l in lines if l.strip()]
    # replace second image fragment with a new-hash fragment
    new_frag = {
        **old[1],
        "ontology_hash": new_hash,
        "ontology_order_hash": new_order_hash,
    }
    journal.write_text(
        "\n".join([json.dumps(old[0]), json.dumps(new_frag)]) + "\n",
        encoding="utf-8",
    )
    rebuild_detect_coco(cfg2, drop_stale_ontology=True)
    coco = json.loads((cfg2.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 1
    assert coco["categories"] == [{"id": 1, "name": "pedestrian", "supercategory": ""}]
    assert (cfg2.dataset.out_dir / "classes.txt").read_text(encoding="utf-8") == "pedestrian\n"


# -- verify per-image checks ------------------------------------------------
def test_verify_catches_missing_image_and_count_mismatch(tmp_path):
    from assistlabel.core.store import RunStore, store_path

    cfg, _ = _detect_project(tmp_path)
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0
    assert verify_outputs(cfg) == []

    store = RunStore(store_path(cfg.dataset.out_dir))
    try:
        store._conn.execute(
            "DELETE FROM annotations WHERE file_name=?", ("img0.png",)
        )
        key1 = next(
            rec["image"] for rec in store.records.values()
            if Path(rec["image"]).name == "img1.png"
        )
        store.mark(key1, "detect", "done", n_objects=0)
    finally:
        store.release()
    issues = verify_outputs(cfg)
    kinds = {(Path(i.image).name, i.kind) for i in issues}
    assert ("img0.png", "missing") in kinds
    assert ("img1.png", "mismatch") in kinds


def test_verify_detects_stale_detect_source(tmp_path):
    cfg, _ = _detect_project(tmp_path)
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0
    src = cfg.dataset.image_dir / "img0.png"
    # change content (keep size/hash head difference)
    src.write_bytes(src.read_bytes() + b"changed")
    issues = verify_outputs(cfg)
    stale = [i for i in issues if i.kind == "stale"]
    assert len(stale) == 1 and stale[0].task == "detect"


# -- export guard against stale category ids --------------------------------
def test_export_skips_unknown_category(tmp_path):
    img_path = tmp_path / "a.jpg"
    cv2.imwrite(str(img_path), np.zeros((20, 20, 3), np.uint8))
    store = coco_empty_store(["car"])
    iid = coco_upsert_image(store, "a.jpg", 20, 20)
    store["annotations"].append({
        "image_id": iid, "category_id": 99,
        "segmentation": rle_encode(np.ones((20, 20), bool)),
        "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0, "score": 0.9,
    })
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(store), encoding="utf-8")
    stats = export_ultralytics(coco_path, tmp_path / "ultra", image_dir=tmp_path)
    assert stats["train"] + stats["val"] == 1
    label_files = list((tmp_path / "ultra" / "labels").rglob("*.txt"))
    assert len(label_files) == 1 and label_files[0].read_text() == ""


# -- detect fallback shares vision / lowers prompt_batch --------------------
class _FakeDetectEngine:
    def __init__(self):
        self.params = {"prompt_batch": 8}
        self.fallback_calls = 0

    def infer(self, image_rgb, prompts=None, **kwargs):
        raise RuntimeError("simulated OOM")

    def infer_fallback(self, image_rgb, prompts, **kwargs):
        self.fallback_calls += 1
        h, w = image_rgb.shape[:2]
        mask = np.zeros((h, w), bool)
        mask[2:6, 2:6] = True
        return [Detection(label=prompts[0], score=0.9, box=(2, 2, 6, 6), mask=mask)], []

    def validate_prompts(self, prompts):
        pass


def test_limit_zero_and_negative_rejected(tmp_path):
    cfg, _ = _detect_project(tmp_path)
    with pytest.raises(ValueError, match="limit must be >= 1"):
        run_pipeline(cfg, ["detect"], resume=False, limit=0)
    with pytest.raises(ValueError, match="limit must be >= 1"):
        run_pipeline(cfg, ["detect"], resume=False, limit=-2)


def test_run_pipeline_rejects_stale_ontology_and_recovers_with_redo(tmp_path):
    cfg, run_yaml = _detect_project(tmp_path, {"car": "car"})
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0

    cfg2 = load_run_config(run_yaml)
    cfg2.detect.classes = {"pedestrian": "person"}
    with pytest.raises(RuntimeError, match="redo-detect"):
        run_pipeline(cfg2, ["detect"], resume=True)

    report = run_pipeline(cfg2, ["detect"], resume=True, redo_tasks=["detect"])
    assert report.failed == 0
    from assistlabel.core.store import open_read_store
    store = open_read_store(cfg2.dataset.out_dir)
    assert store is not None
    try:
        assert len(store.list_annotation_images()) == 2
        assert [c["name"] for c in store.get_categories()] == ["pedestrian"]
        frags = list(store.iter_annotations())
        assert all(
            a["category_id"] == 1
            for _name, frag in frags for a in frag["annotations"]
        )
    finally:
        store.release()
    assert (cfg2.dataset.out_dir / "classes.txt").read_text(encoding="utf-8") == "pedestrian\n"


def test_verify_loads_coco_once(tmp_path, monkeypatch):
    import assistlabel.verify as verify_mod

    cfg, _ = _detect_project(tmp_path, storage="jsonl")
    assert run_pipeline(cfg, ["detect"], resume=False).failed == 0
    calls = []
    orig = verify_mod.iter_coco

    def counting_stream(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(verify_mod, "iter_coco", counting_stream)
    assert verify_outputs(cfg) == []
    assert len(calls) == 1


def test_detect_fallback_halves_prompt_batch_and_reuses_engine(tmp_path):
    from rich.console import Console
    from rich.progress import Progress

    cfg, _ = _detect_project(tmp_path)
    engine = _FakeDetectEngine()
    manifest_path = out_paths(cfg.dataset.out_dir, tmp_path / "raw" / "img0.png")["manifest"]
    manifest = Manifest(manifest_path)
    report = RunReport(total=2)
    progress = Progress(console=Console(file=io.StringIO()))
    with progress:
        pid = progress.add_task("detect", total=2)
        _run_detect_phase(
            cfg, engine, [tmp_path / "raw" / "img0.png", tmp_path / "raw" / "img1.png"],
            manifest, report, progress, pid,
            ontology_hash="h", coco_path=cfg.dataset.out_dir / "annotations.json",
        )
    # fake engine always fails the batched path: 8 -> 4 -> 2 across two images
    assert engine.params["prompt_batch"] == 2
    assert engine.fallback_calls == 2
    assert report.processed == 2 and report.failed == 0
    coco = json.loads((cfg.dataset.out_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2

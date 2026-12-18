"""Pipeline orchestrator: wires config + registry + engines + manifest.

Phases run serially (depth -> detect) so one GPU serves all engines.

Outputs (per the user-facing layout):

- ``annotations.json``  COCO instance seg+det (RLE masks, bbox, score,
  per-object depth stats)
- ``semantic/<stem>.png``      class-index masks (0=background, i=ontology order)
- ``depth/<stem>.png``         16-bit millimeters (KITTI convention)

The depth phase is a three-stage pipeline for maximum throughput on large
datasets: a producer thread decodes images ahead of the GPU (``prefetch``),
the GPU runs true batched inference (``batch_size``, orientation-bucketed),
and a thread pool writes PNGs while the GPU infers the next batch. The
detect phase mirrors this: decode -> (image, prompt) pair inference -> COCO /
semantic / viz writes. Batch-level failures (OOM) degrade to per-image so one
bad image never poisons its batch.
"""

from __future__ import annotations

import hashlib
import queue
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

from .core.config import RunConfig
from .core.engine import BaseEngine, Detection, EngineError
from .core.pipeline import STATUS_DONE, STATUS_FAILED, Manifest, RunReport, run_image_tasks
from .core.registry import ModelRegistry
from .engines.mock import MockDepthEngine, MockDetectEngine
from .fusion.box_depth import annotate_detections_with_depth
from .io.annotations import (
    apply_fragments_to_coco,
    coco_load,
    coco_save,
    fragment_store_append,
    fragment_store_load,
    fragment_store_path,
    fragment_store_rewrite,
)
from .io.dataset import file_hash, out_paths, scan_images
from .io.depth_io import pseudocolor, read_depth_png, save_depth_png
from .viz.overlay import draw_detections

import json as _json  # build_viz 读取 detect COCO 使用

console = Console()

_ENGINE_CACHE: dict[str, BaseEngine] = {}


def quiet_progress() -> None:
    """Silence third-party noise (tqdm/hub bars, info-level chatter) so the
    run output only shows AssistLabel's own progress."""
    import os

    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")  # DA3 官方包自身的 INFO 噪音
    # reduce allocator fragmentation from the large per-image mask tensors; must
    # be set before torch initializes CUDA (quiet_progress runs from the CLI
    # callback). Not supported by the Windows allocator (torch warns), so only
    # enable it where it works. Users can override via their own env var.
    if os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()  # 压掉 transformers 弃用/信息级提示
    except Exception:  # noqa: BLE001 — transformers optional in some paths
        pass


def _load_engine(cfg, registry: ModelRegistry, model_key: str, device: str,
                 half: bool, source: str, extra_params: dict | None = None) -> BaseEngine:
    """engine.load with a one-line status instead of raw tqdm bars."""
    quiet_progress()  # before build_engine: engine module import reads env vars
    spec = registry.get(model_key)
    params = _engine_params(spec)
    if extra_params:
        params.update({k: v for k, v in extra_params.items() if v is not None})
    engine = build_engine(spec.provider, spec.hf_id, params)
    import time as _time

    console.print(f"Loading model [cyan]{model_key}[/] ({spec.hf_id})...")
    t0 = _time.perf_counter()
    engine.load(device=device, half=half, source=source)
    console.print(f"Model [cyan]{model_key}[/] loaded in {_time.perf_counter() - t0:.1f}s")
    return engine


def _warmup_task(progress: Progress, label: str):
    """Indeterminate spinner task shown until the first inference batch lands
    (CUDA warm-up can sit at 0/N for seconds — show it's alive). Returns a
    clear() that removes the task exactly once."""
    warm_pid = progress.add_task(label, total=None)
    state = {"cleared": False}

    def clear() -> None:
        if not state["cleared"]:
            progress.remove_task(warm_pid)
            state["cleared"] = True

    return clear


def build_engine(provider: str, hf_id: str, params: dict) -> BaseEngine:
    if provider in _ENGINE_CACHE:
        cached = _ENGINE_CACHE[provider]
        if params and hasattr(cached, "params"):
            cached.params.update(params)  # keep per-run tweaks (e.g. prompt_batch)
        return cached
    if provider == "depth_anything":
        engine = _import("DepthAnythingEngine", "assistlabel.engines.depth_anything")(hf_id, params)
    elif provider == "depth_anything3":
        engine = _import("DepthAnything3Engine", "assistlabel.engines.depth_anything3")(hf_id, params)
    elif provider == "sam3":
        engine = _import("Sam3Engine", "assistlabel.engines.sam3")(hf_id, params)
    elif provider == "mock_depth":
        engine = MockDepthEngine(params)
    elif provider == "mock_detect":
        engine = MockDetectEngine(params)
    else:
        raise EngineError(f"Unknown engine provider '{provider}'")
    _ENGINE_CACHE[provider] = engine
    return engine


def _import(symbol: str, module: str):
    import importlib

    return getattr(importlib.import_module(module), symbol)


def _read_image_rgb(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # windows-safe unicode paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write_image_jpg(path: Path, img_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img_bgr)
    if ok:
        buf.tofile(str(path))


def _relative_name(image_path: Path, image_dir: Path | None) -> str:
    """Portable COCO file_name: relative to image_dir, forward slashes."""
    import os

    if image_dir is not None:
        try:
            return os.path.relpath(image_path, image_dir).replace("\\", "/")
        except ValueError:
            pass
    return image_path.name


def _engine_params(spec) -> dict:
    """Propagate the registry ms_id; engines read params["ms_id"]."""
    return {**spec.params, "ms_id": spec.ms_id} if spec.ms_id else dict(spec.params)


# ---------------------------------------------------------------------------
# depth phase: pipelined (prefetch decode | batched GPU | async writes)
# ---------------------------------------------------------------------------
def make_depth_writer(cfg: RunConfig):
    """fn(image_path, result) -> manifest extras; writes all depth outputs."""

    def write(image_path: Path, result: dict) -> dict:
        paths = out_paths(cfg.dataset.out_dir, image_path, cfg.dataset.image_dir)
        depth: np.ndarray = result["depth_m"]

        # sanity sentinel: near-empty depth means the engine or preprocessing
        # is misaligned — fail the image instead of storing junk. Do not use
        # the raw max: a single sky/horizon outlier >200m is normal in outdoor
        # scenes and used to reject the whole image. Judge the typical value
        # (median) instead, and let quantization clip saturated far pixels.
        valid = np.isfinite(depth) & (depth > 0)
        invalid_ratio = float((~valid).mean())
        if invalid_ratio > 0.95:
            raise ValueError(
                f"depth map has {invalid_ratio:.0%} invalid pixels (engine/preprocessing misaligned?)"
            )
        median_m = float(np.median(depth[valid])) if valid.any() else 0.0
        if median_m > 200.0:
            raise ValueError(f"depth median {median_m:.1f}m exceeds 200m sanity bound")
        saturated_ratio = float((valid & (depth > 65.5)).sum() / max(int(valid.sum()), 1))

        save_depth_png(depth, paths["depth_png"], compression=cfg.depth.png_compression)
        return {
            "source_image_hash": file_hash(image_path),
            "model": cfg.depth.model,
            "depth_saturated_ratio": round(saturated_ratio, 6),
        }

    return write


def _depth_write_worker(write, manifest: Manifest, image_path: Path, result: dict):
    """Runs inside the write pool: write outputs, then mark the manifest."""
    try:
        extra = write(image_path, result)
        manifest.mark(str(image_path), "depth", STATUS_DONE, **extra)
        return str(image_path), True, None
    except Exception as exc:  # noqa: BLE001
        manifest.mark(str(image_path), "depth", STATUS_FAILED, error=str(exc))
        return str(image_path), False, str(exc)


def _run_depth_phase(
    cfg: RunConfig,
    engine: BaseEngine,
    images: list[Path],
    manifest: Manifest,
    report: RunReport,
    progress: Progress,
    pid,
) -> None:
    write = make_depth_writer(cfg)
    batch_size = max(1, cfg.depth.batch_size)

    # stage 1: producer thread keeps decoded images ready for the GPU
    q: queue.Queue = queue.Queue(maxsize=max(2, cfg.depth.prefetch))
    sentinel = object()

    def produce() -> None:
        for p in images:
            try:
                q.put((p, _read_image_rgb(p), None))
            except Exception as exc:  # corrupt / undecodable file
                q.put((p, None, exc))
        q.put(sentinel)

    threading.Thread(target=produce, daemon=True).start()

    write_pool = ThreadPoolExecutor(max_workers=max(1, cfg.depth.write_workers))
    prev_futs: list[Future] = []
    runtime_batch = [batch_size]  # halved on OOM so the run keeps going (P2-1)
    clear_warmup = _warmup_task(progress, "depth warmup")

    def collect(futs: list[Future]) -> None:
        """Wait for a batch's writes, absorb outcomes, persist the manifest."""
        n = 0
        for f in futs:
            path, ok, err = f.result()
            n += 1
            if ok:
                report.processed += 1
            else:
                report.failed += 1
                report.failures.append({"image": path, "task": "depth", "error": err})
        progress.advance(pid, n)
        if report.failed:
            progress.update(pid, description=f"depth · {report.failed} failed")
        # throttled: save() rewrites the whole manifest, so per-batch saves are
        # O(N^2) on large datasets. Crash-safe final save happens in run_pipeline.
        manifest.maybe_save(5.0)

    def infer_results(items: list[tuple[Path, np.ndarray]]) -> list[dict]:
        imgs = [im for _p, im in items]
        try:
            out = engine.infer_batch(imgs)
        except Exception:  # batch-level failure (OOM, size quirks): degrade
            runtime_batch[0] = max(1, runtime_batch[0] // 2)  # P2-1: remember the smaller batch
            console.print(
                f"[yellow]depth: batch inference failed, halving runtime batch to "
                f"{runtime_batch[0]} for the rest of this run[/]"
            )
            out = []
            for _p, im in items:
                try:
                    out.append(engine.infer(im))
                except Exception as exc:  # noqa: BLE001
                    out.append({"__error__": str(exc)})
        clear_warmup()
        return out

    def submit_writes(items, results) -> list[Future]:
        futs: list[Future] = []
        for (path, _img), res in zip(items, results):
            if isinstance(res, dict) and "__error__" in res:
                manifest.mark(str(path), "depth", STATUS_FAILED, error=res["__error__"])
                report.failed += 1
                report.failures.append(
                    {"image": str(path), "task": "depth", "error": res["__error__"]}
                )
                progress.advance(pid, 1)
                continue
            futs.append(write_pool.submit(_depth_write_worker, write, manifest, path, res))
        return futs

    batch: list[tuple[Path, np.ndarray]] = []
    batch_key: tuple | None = None

    def flush() -> None:
        nonlocal batch, prev_futs
        if not batch:
            return
        items, batch = batch, []
        results = infer_results(items)      # GPU busy
        if prev_futs:
            collect(prev_futs)              # previous batch's writes (likely done)
        prev_futs = submit_writes(items, results)

    while True:
        item = q.get()
        if item is sentinel:
            break
        path, img, err = item
        if err is not None:
            manifest.mark(str(path), "depth", STATUS_FAILED, error=str(err))
            report.failed += 1
            report.failures.append({"image": str(path), "task": "depth", "error": str(err)})
            progress.advance(pid, 1)
            continue
        # exact processed-resolution bucketing: DA3 center-crops mixed-size
        # batches to the smallest member, which would corrupt depth geometry
        key = engine.batch_key(img)
        if batch and (len(batch) >= runtime_batch[0] or key != batch_key):
            flush()
        batch.append((path, img))
        batch_key = key
    flush()
    if prev_futs:
        collect(prev_futs)
    write_pool.shutdown(wait=True)




# ---------------------------------------------------------------------------
# viz builder: 从已有标注产物生成/刷新 *_viz 可视化（不重新推理）
# ---------------------------------------------------------------------------
def build_viz(
    cfg: RunConfig,
    kinds: list[str] | None = None,
    limit: int | None = None,
) -> dict:
    """Regenerate ``depth_viz/ detect_viz/ semantic_viz/`` from stored
    annotations. Never re-runs inference; safe to repeat (overwrites).

    ``kinds`` filters which visualizations to build (default all).
    """
    import json as _json

    tasks = set(kinds or ["depth", "detect", "semantic"])
    out_dir = Path(cfg.dataset.out_dir)
    counts = {"depth": 0, "detect": 0, "semantic": 0}

    # depth: depth/*.png -> depth_viz/*.jpg（turbo 伪彩）
    if "depth" in tasks:
        depth_viz = out_dir / "depth_viz"
        depth_viz.mkdir(parents=True, exist_ok=True)
        for p in sorted((out_dir / "depth").glob("*.png")):
            d = read_depth_png(p)
            _write_image_jpg(depth_viz / (p.stem + ".jpg"), pseudocolor(d))
            counts["depth"] += 1

    # semantic: semantic_viz/*.jpg（从 COCO RLE 解码按类别上色）
    if "semantic" in tasks:
        from .io.annotations import coco_load, rle_decode

        coco_path = out_dir / "annotations.json"
        if not coco_path.exists():
            console.print(f"[yellow]semantic: skipped ({coco_path} not found) - run the detect task first[/]")
            return counts
        coco = coco_load(coco_path)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        palette = np.array([
            [0, 0, 0], [180, 119, 31], [255, 127, 14], [44, 160, 44],
            [214, 39, 40], [148, 103, 189], [140, 86, 75], [227, 119, 194],
            [127, 127, 127], [31, 119, 180], [255, 127, 14], [44, 160, 44],
            [214, 39, 40], [148, 103, 189], [140, 86, 75], [227, 119, 194],
        ], dtype=np.uint8)  # 索引 = category_id（0=背景黑）
        sem_viz_dir = out_dir / "semantic_viz"
        sem_viz_dir.mkdir(parents=True, exist_ok=True)
        anns_by_img: dict[int, list[dict]] = {}
        for ann in coco.get("annotations", []):
            anns_by_img.setdefault(ann["image_id"], []).append(ann)

        for im in coco.get("images", []):
            h, w = im.get("height", 0), im.get("width", 0)
            if h <= 0 or w <= 0:
                continue
            canvas = np.zeros((h, w), dtype=np.uint8)
            for ann in anns_by_img.get(im["id"], []):
                seg = ann["segmentation"]
                if isinstance(seg, dict):
                    mask = rle_decode(seg)
                elif isinstance(seg, list) and seg:
                    # polygon format -> rasterize
                    m = np.zeros((h, w), dtype=np.uint8)
                    for poly in seg:
                        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                        cv2.fillPoly(m, [pts], 1)
                    mask = m.astype(bool)
                else:
                    continue
                canvas[mask] = ann.get("category_id", 0)
            color = palette[np.clip(canvas, 0, len(palette) - 1)]
            stem = Path(im["file_name"]).stem
            _write_image_jpg(sem_viz_dir / (stem + ".jpg"), color)
            counts["semantic"] += 1

    # detect: COCO anns -> detect_viz/*.jpg（在源图上叠加 RLE 实例掩码 + 框 + 标签）
    if "detect" in tasks:
        from .io.annotations import coco_load, rle_decode

        coco_path = out_dir / "annotations.json"
        if not coco_path.exists():
            console.print(f"[yellow]detect: skipped ({coco_path} not found) - run the detect task first[/]")
            return counts
        coco = coco_load(coco_path)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        anns_by_img: dict[int, list[dict]] = {}
        for ann in coco.get("annotations", []):
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
        detect_viz_dir = out_dir / "detect_viz"
        detect_viz_dir.mkdir(parents=True, exist_ok=True)

        from .core.engine import Detection as _Det

        for im in coco.get("images", []):
            src = Path(cfg.dataset.image_dir) / im["file_name"]
            if not src.exists():
                console.print(f"[yellow]detect: source image missing {im['file_name']}, skipped[/]")
                continue
            rgb = _read_image_rgb(src)
            dets: list[Detection] = []
            for ann in anns_by_img.get(im["id"], []):
                seg = ann["segmentation"]
                if isinstance(seg, dict):
                    mask = rle_decode(seg)
                elif isinstance(seg, list) and seg:
                    # polygon format -> rasterize
                    import cv2 as _cv2

                    m = np.zeros((im["height"], im["width"]), dtype=np.uint8)
                    for poly in seg:
                        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                        _cv2.fillPoly(m, [pts], 1)
                    mask = m.astype(bool)
                else:
                    continue
                bx = ann.get("bbox", [0, 0, 0, 0])
                cat = cats.get(ann["category_id"], "?")
                dets.append(Detection(
                    label=cat, score=float(ann.get("score", 1.0)),
                    box=(float(bx[0]), float(bx[1]), float(bx[0] + bx[2]), float(bx[1] + bx[3])),
                    mask=mask,
                ))
            vis = draw_detections(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dets)
            _write_image_jpg(detect_viz_dir / (Path(im["file_name"]).stem + ".jpg"), vis)
            counts["detect"] += 1
    return counts


# ---------------------------------------------------------------------------
# detect phase: pipelined (prefetch decode | per-image inference | async writes)
# ---------------------------------------------------------------------------


def make_detect_writer(cfg: RunConfig, prompts_by_class: list[tuple[str, str]],
                       class_ids: dict[str, int],
                       conf_by_class: dict[str, float] | None = None):
    """fn(image_path, rgb, dets) -> fragment for the COCO store.

    Writes ``semantic/<stem>.png`` (class-index annotation) and returns a COCO
    fragment (image entry + RLE annotations, standard fields only).

    dets arrive labeled with their SAM3 prompt; the prompt -> ontology class
    mapping (from prompts_by_class) is applied here — single mapping point.
    ``conf_by_class`` maps every class to its *effective* threshold (per-class
    override, falling back to the global ``conf_thres``); the phase passes the
    engine only the floor across classes so no class is cut early.
    可视化（detect_viz / semantic_viz）不在此处生成，统一由
    ``assistlabel viz`` 按需产出。
    """
    prompt_to_class = {p: c for c, p in prompts_by_class}
    conf_by_class = conf_by_class or {}

    def write(image_path: Path, rgb: np.ndarray, dets: list[Detection]) -> dict:
        paths = out_paths(cfg.dataset.out_dir, image_path, cfg.dataset.image_dir)
        h, w = rgb.shape[:2]

        # dets arrive labeled with their SAM3 prompt -> map to ontology class,
        # then apply the per-class effective threshold (override or global)
        for det in dets:
            det.label = prompt_to_class.get(det.label, det.label)
        dets = [
            d for d in dets
            if d.score >= conf_by_class.get(d.label, cfg.detect.conf_thres)
        ]

        canvas = np.zeros((h, w), dtype=np.uint8)
        anns: list[dict] = []
        for det in sorted(dets, key=lambda d: class_ids.get(d.label, 10_000)):
            if det.mask is None or not det.mask.any():
                continue
            cid = class_ids.get(det.label)
            if cid is None:
                continue
            canvas[det.mask] = cid
            ys, xs = np.nonzero(det.mask)
            bbox = [float(xs.min()), float(ys.min()),
                    float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]

            if cfg.detect.seg_format == "rle":
                from .io.annotations import rle_encode

                segmentation = rle_encode(det.mask)
                area: float = int(det.mask.sum())
            else:
                from .core.geometry import mask_to_coco_segmentation

                segmentation, poly_area = mask_to_coco_segmentation(det.mask)
                area = round(poly_area, 1)

            anns.append({
                "category_id": cid,
                "segmentation": segmentation,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
                "score": round(float(det.score), 4),
            })

        from .io.depth_io import imwrite_safe

        return {
            "image": {"file_name": _relative_name(image_path, cfg.dataset.image_dir),
                      "width": w, "height": h},
            "annotations": anns,
        }

    return write


def _write_classes_txt(cfg: RunConfig) -> None:
    """Write classes.txt (class index -> name, matching COCO category_id)."""
    classes_txt = Path(cfg.dataset.out_dir) / "classes.txt"
    classes_txt.parent.mkdir(parents=True, exist_ok=True)
    classes_txt.write_text(
        "\n".join(name for name in cfg.detect.classes) + "\n",
        encoding="utf-8",
    )


def _check_rle_dependency() -> None:
    """Fail once with a clear message instead of failing every image."""
    try:
        import pycocotools  # noqa: F401
    except ImportError as exc:
        raise EngineError(
            "detect.seg_format='rle' requires pycocotools "
            "(pip install pycocotools)"
        ) from exc


def _load_ontology_fragments(
    journal_path: Path, ontology_hash: str, drop_stale: bool
) -> tuple[dict[str, dict], set[str]]:
    """Load journal fragments; when re-running under a changed ontology
    (``--redo-detect``), discard fragments recorded with another hash and
    report their file_names so old annotations are removed too."""
    raw = fragment_store_load(journal_path)
    if not drop_stale:
        return raw, set()
    kept: dict[str, dict] = {}
    dropped: set[str] = set()
    for name, frag in raw.items():
        # While redoing, legacy fragments (no hash) are unknown and must not
        # be mixed with the new ontology either.
        if frag.get("ontology_hash") == ontology_hash:
            kept[name] = frag
        else:
            dropped.add(name)
    return kept, dropped


def _detect_write_worker(write, manifest: Manifest, ontology_hash: str,
                         image_path: Path, rgb: np.ndarray, dets: list[Detection]):
    """Runs inside the write pool: semantic + viz, returns the COCO fragment.

    Success is *not* marked here: the caller marks ``done`` only after the
    fragment has been persisted to annotations.json, so a crash can never leave
    a ``done`` record whose labels are missing from the COCO file.
    """
    try:
        fragment = write(image_path, rgb, dets)
        return str(image_path), True, None, fragment
    except Exception as exc:  # noqa: BLE001
        manifest.mark(str(image_path), "detect", STATUS_FAILED, error=str(exc))
        return str(image_path), False, str(exc), None


def _run_detect_phase(
    cfg: RunConfig,
    engine: BaseEngine,
    images: list[Path],
    manifest: Manifest,
    report: RunReport,
    progress: Progress,
    pid,
    ontology_hash: str,
    coco_path: Path,
    drop_stale_ontology: bool = False,
) -> None:
    """Pipelined detect phase: producer decode -> (image, prompt) pair
    inference -> thread pool writes semantic/viz; COCO fragments merge in the
    main thread and are throttled-dumped to ``annotations.json``."""
    import queue

    coco = coco_load(coco_path)

    prompts_by_class = [
        (name, prompt) for name, prompt in cfg.detect.class_prompts.items()
    ]
    prompt_texts = [p for _c, p in prompts_by_class]
    # fail before touching any image: overlong prompts used to raise a
    # per-image tokenizer error, which marked every single image failed
    if hasattr(engine, "validate_prompts"):
        engine.validate_prompts(prompt_texts)
    if cfg.detect.seg_format == "rle":
        _check_rle_dependency()
    class_ids = {name: i + 1 for i, name in enumerate(cfg.detect.classes)}
    # 每类的有效阈值：单独覆盖 or 全局 conf_thres；引擎请求只用全类最低下限
    conf_overrides = cfg.detect.class_conf_overrides
    conf_by_class = {
        name: conf_overrides.get(name, cfg.detect.conf_thres)
        for name in cfg.detect.classes
    }
    conf_floor = min(conf_by_class.values()) if conf_by_class else cfg.detect.conf_thres
    # categories 是导出的权威定义（ontology 顺序，id 从 1 开始）
    coco["categories"] = [
        {"id": i + 1, "name": name, "supercategory": ""}
        for i, name in enumerate(cfg.detect.classes)
    ]

    _write_classes_txt(cfg)
    write = make_detect_writer(cfg, prompts_by_class, class_ids, conf_by_class)

    q: queue.Queue = queue.Queue(maxsize=max(2, cfg.detect.prefetch))
    sentinel = object()

    def produce() -> None:
        for p in images:
            try:
                q.put((p, _read_image_rgb(p), None))
            except Exception as exc:  # noqa: BLE001
                q.put((p, None, exc))
        q.put(sentinel)

    threading.Thread(target=produce, daemon=True).start()

    write_pool = ThreadPoolExecutor(max_workers=max(1, cfg.detect.write_workers))
    futs: list = []
    clear_warmup = _warmup_task(progress, "sam3 warmup")

    # Append-only journal: one flushed line per image, annotations.json is
    # rebuilt once at the end (full rewrites here were O(N^2) on big datasets).
    journal_path = fragment_store_path(coco_path)
    fragments, stale_fragment_names = _load_ontology_fragments(
        journal_path, ontology_hash, drop_stale_ontology
    )

    def ingest(done: list) -> None:
        """Persist each fragment, then publish ``done``; advance progress."""
        n = 0
        for f in done:
            path, ok, err, fragment = f.result()
            n += 1
            if not ok:
                report.failed += 1
                report.failures.append({"image": path, "task": "detect", "error": err})
                continue
            report.processed += 1
            n_objects = 0
            if fragment:
                name = fragment["image"]["file_name"]
                stored = {**fragment, "ontology_hash": ontology_hash}
                try:
                    fragment_store_append(journal_path, stored)
                except Exception as exc:  # noqa: BLE001 - disk full, etc.
                    manifest.mark(path, "detect", STATUS_FAILED,
                                  error=f"journal write failed: {exc}")
                    report.processed -= 1
                    report.failed += 1
                    report.failures.append({"image": path, "task": "detect",
                                            "error": f"journal write failed: {exc}"})
                    continue
                fragments[name] = stored
                n_objects = len(fragment["annotations"])
            # done only after the fragment is on disk
            extra = {"n_objects": n_objects, "ontology_hash": ontology_hash}
            try:
                extra["source_image_hash"] = file_hash(path)
            except OSError:
                pass
            manifest.mark(path, "detect", STATUS_DONE, **extra)
        progress.advance(pid, n)
        manifest.maybe_save(5.0)

    def drain_finished() -> None:
        """Non-blocking: ingest write results already done so the progress
        bar advances while inference continues."""
        if not futs:
            return
        done = [f for f in futs if f.done()]
        for f in done:
            futs.remove(f)
        if done:
            ingest(done)

    fallback_warned = False

    def infer_image(rgb: np.ndarray) -> tuple[list[Detection] | None, str | None]:
        """All prompts for one image in a single engine call, so the SAM3
        vision encoding is computed once and reused across prompts."""
        nonlocal fallback_warned
        try:
            dets = engine.infer(
                rgb, prompts=prompt_texts,
                conf_thres=conf_floor,
                max_objects_per_prompt=cfg.detect.max_objects_per_prompt,
                nms_iou=cfg.detect.nms_iou,
            )
            return dets, None
        except Exception as exc:  # batch-level failure (OOM): degrade
            # Remember a smaller prompt_batch for the rest of the run; otherwise
            # every subsequent image pays the same failing batched decode first.
            params = getattr(engine, "params", None)
            cur_batch = params.get("prompt_batch") if isinstance(params, dict) else None
            if isinstance(cur_batch, int) and cur_batch > 1:
                params["prompt_batch"] = max(1, cur_batch // 2)
            if not fallback_warned:
                fallback_warned = True
                shown_batch = (
                    params.get("prompt_batch", 1) if isinstance(params, dict) else 1
                )
                console.print(
                    f"[yellow]detect: batched decode failed ({exc}); "
                    f"retrying with prompt_batch={shown_batch} "
                    f"/ per-prompt fallback[/]"
                )
            if hasattr(engine, "infer_fallback"):
                # shares one vision encoding across all per-prompt retries
                dets, errors = engine.infer_fallback(
                    rgb, prompt_texts,
                    conf_thres=conf_floor,
                    max_objects_per_prompt=cfg.detect.max_objects_per_prompt,
                    nms_iou=cfg.detect.nms_iou,
                )
                if errors:
                    return None, "; ".join(errors)
                return dets, None
            dets, errors = [], []
            for text in prompt_texts:
                try:
                    dets.extend(engine.infer(
                        rgb, prompts=[text], conf_thres=conf_floor,
                        max_objects_per_prompt=cfg.detect.max_objects_per_prompt,
                        nms_iou=cfg.detect.nms_iou,
                    ))
                except Exception as exc2:  # noqa: BLE001
                    errors.append(str(exc2))
            if errors:
                return None, "; ".join(errors)
            return dets, None

    def persist_coco() -> None:
        """Merge the journal once and write annotations.json atomically."""
        apply_fragments_to_coco(
            coco, fragments, drop_names=stale_fragment_names
        )
        coco_save(coco, coco_path)
        fragment_store_rewrite(journal_path, fragments)

    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            path, rgb, err = item
            if err is not None:
                manifest.mark(str(path), "detect", STATUS_FAILED, error=str(err))
                report.failed += 1
                report.failures.append({"image": str(path), "task": "detect", "error": str(err)})
                progress.advance(pid, 1)
                continue
            dets, err = infer_image(rgb)
            if err is not None:
                manifest.mark(str(path), "detect", STATUS_FAILED, error=err)
                report.failed += 1
                report.failures.append({"image": str(path), "task": "detect", "error": err})
                progress.advance(pid, 1)
                drain_finished()
                continue
            clear_warmup()
            futs.append(write_pool.submit(
                _detect_write_worker, write, manifest, ontology_hash,
                path, rgb, dets,
            ))
            drain_finished()
    finally:
        # also runs on Ctrl+C: finish outstanding writes and publish the journal
        write_pool.shutdown(wait=True)
        if futs:
            ingest(futs)
            futs.clear()
        persist_coco()


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def _disk_free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(str(p)).free


def _detect_categories(cfg: RunConfig) -> list[dict]:
    return [
        {"id": i + 1, "name": name, "supercategory": ""}
        for i, name in enumerate(cfg.detect.classes)
    ]


def rebuild_detect_coco(cfg: RunConfig, drop_stale_ontology: bool = False) -> None:
    """Rebuild annotations.json from the journal.

    Needed when a previous run journaled its fragments but died before the
    final merge (or when ``resume`` finds every image already done).
    """
    _write_classes_txt(cfg)
    coco_path = Path(cfg.dataset.out_dir) / "annotations.json"
    journal_path = fragment_store_path(coco_path)
    fragments, stale_names = _load_ontology_fragments(
        journal_path, _ontology_hash(cfg), drop_stale_ontology
    )
    if not fragments and not stale_names:
        return
    coco = coco_load(coco_path)
    coco["categories"] = _detect_categories(cfg)
    apply_fragments_to_coco(coco, fragments, drop_names=stale_names)
    coco_save(coco, coco_path)
    fragment_store_rewrite(journal_path, fragments)


def ontology_mismatch_count(cfg: RunConfig, manifest: Manifest) -> int:
    """Detect records whose labels predate an ontology change."""
    current = _ontology_hash(cfg)
    return sum(
        1 for rec in manifest.records.values()
        if rec.get("tasks", {}).get("detect", {}).get("status") == STATUS_DONE
        and rec["tasks"]["detect"].get("ontology_hash") not in (None, current)
    )


def _ontology_hash(cfg: RunConfig) -> str:
    import hashlib

    return hashlib.sha1(repr(sorted(cfg.detect.classes.items())).encode()).hexdigest()[:12]


def run_pipeline(
    cfg: RunConfig,
    tasks: list[str] | None = None,
    resume: bool = True,
    limit: int | None = None,
    redo_tasks: list[str] | None = None,
    force: bool = False,
) -> RunReport:
    import time as _time

    started = _time.perf_counter()
    tasks = tasks or cfg.tasks
    if "detect" in tasks and not cfg.detect.classes:
        raise EngineError("detect task requires non-empty detect.classes in run.yaml")
    registry = ModelRegistry.load()
    images = scan_images(cfg.dataset.image_dir, cfg.dataset.patterns)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No images found under {cfg.dataset.image_dir}")

    # P2-2: cheap disk-space precheck (estimate ~2.2x input volume for outputs)
    if not force:
        est = sum(p.stat().st_size for p in images) * 2.2
        free = _disk_free_bytes(cfg.dataset.out_dir)
        if est > free:
            raise RuntimeError(
                f"Estimated output ~{est / 1e9:.1f} GB exceeds {free / 1e9:.1f} GB free "
                f"at {cfg.dataset.out_dir}. Free space or rerun with --force."
            )

    manifest = Manifest(out_paths(cfg.dataset.out_dir, images[0])["manifest"], lock=True)
    report = RunReport(total=len(images))

    # P1-7: --redo-detect clears detect statuses so resume re-runs them
    redo = set(redo_tasks or [])
    if redo:
        for rec in manifest.records.values():
            for task in redo:
                rec.get("tasks", {}).pop(task, None)
        manifest.save()

    console.print(
        f"[bold]AssistLabel[/] | images: [cyan]{len(images)}[/] | tasks: [cyan]{','.join(tasks)}[/] "
        f"| depth batch: [cyan]{cfg.depth.batch_size}[/] | source: [cyan]{cfg.download.source}[/] "
        f"| resume: {resume}"
    )
    columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )

    # count skipped images once (an image is skipped only when every requested
    # task is already done), not once per task
    if resume:
        report.skipped = sum(
            1 for im in images if all(manifest.is_done(str(im), t) for t in tasks)
        )

    try:
        # Refuse to mix labels from a different ontology; --redo-detect clears
        # stale statuses and reprocesses them cleanly.
        if resume and "detect" in tasks:
            stale = ontology_mismatch_count(cfg, manifest)
            if stale:
                raise RuntimeError(
                    f"{stale} detect labels were produced with a different "
                    "detect.classes definition in run.yaml. "
                    "Rerun with --redo-detect to refresh them consistently."
                )
        for task in tasks:
            pending = [im for im in images if not (resume and manifest.is_done(str(im), task))]
            if not pending:
                if task == "detect":
                    # a previous run may have journaled labels but died before
                    # merging them into annotations.json
                    rebuild_detect_coco(
                        cfg, drop_stale_ontology=("detect" in redo)
                    )
                continue
            # load OUTSIDE the Progress context: the bar must not render
            # while the model is still loading
            if task == "depth":
                engine = _load_engine(cfg, registry, cfg.depth.model, cfg.depth.device,
                                      cfg.depth.half, cfg.download.source)
            elif task == "detect":
                if cfg.detect.seg_format == "rle":
                    _check_rle_dependency()  # fail before loading the model
                engine = _load_engine(cfg, registry, cfg.detect.model, cfg.detect.device,
                                      cfg.detect.half, cfg.download.source,
                                      extra_params={"prompt_batch": cfg.detect.prompt_batch})
            else:
                raise EngineError(f"Unknown task: {task}")

            with Progress(*columns, console=console) as progress:
                pid = progress.add_task(task, total=len(pending))
                if task == "depth":
                    _run_depth_phase(cfg, engine, pending, manifest, report, progress, pid)
                else:
                    _run_detect_phase(cfg, engine, pending, manifest, report, progress, pid,
                                      ontology_hash=_ontology_hash(cfg),
                                      coco_path=Path(cfg.dataset.out_dir) / "annotations.json",
                                      drop_stale_ontology=("detect" in redo))
                if report.failed:
                    progress.update(pid, description=f"{task} · {report.failed} failed")
            # unload phase engines so the next phase can take the GPU
            for provider in ("depth_anything", "depth_anything3", "sam3"):
                engine = _ENGINE_CACHE.get(provider)
                if engine is not None:
                    engine.unload()
    finally:
        manifest.save()  # never lose resume state, even on Ctrl+C
        manifest.release()
        report.seconds = _time.perf_counter() - started

    return report

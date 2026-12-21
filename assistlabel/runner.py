"""Pipeline orchestrator: wires config + registry + engines + manifest.

Phases run serially (depth -> detect) so one GPU serves all engines.

Outputs (per the user-facing layout):

- ``annotations.json``  COCO instance seg+det (polygon/RLE masks, bbox, score)
- ``annotations.jsonl`` append-only detect journal used to rebuild the COCO file
- ``depth/<stem>.png``  16-bit millimeters (KITTI convention)

The depth phase is a three-stage pipeline for maximum throughput on large
datasets: a producer thread decodes images ahead of the GPU (``prefetch``),
the GPU runs true batched inference (``batch_size``, orientation-bucketed),
and a thread pool writes PNGs while the GPU infers the next batch. The
detect phase mirrors this: decode -> (image, prompt) inference -> journal /
COCO fragments. Batch-level failures (OOM) degrade to per-image so one
bad image never poisons its batch.
"""

from __future__ import annotations

import errno
import hashlib
import heapq
import json
import os
import queue
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .core.config import RunConfig
from .core.engine import BaseEngine, Detection, EngineError, crop_detection_masks
from .core.geometry import mask_to_coco_segmentation_with_bbox
from .core.pipeline import STATUS_DONE, STATUS_FAILED, Manifest, RunReport, run_image_tasks
from .core.resources import available_cpu_count, max_auto_workers
from .core.scheduler import UnifiedScheduler, build_work_plan
from .core.store import (
    RunStore, encode_annotation_payload, open_read_store, store_path,
)

from .core.registry import ModelRegistry
from .engines.mock import MockDepthEngine, MockDetectEngine
from .fusion.box_depth import annotate_detections_with_depth
from .io.annotations import (
    FragmentJournalWriter,
    MergedFragmentStore,
    apply_fragments_to_coco,
    coco_header_streamable,
    coco_load,
    coco_merge_fragments_streamed,
    coco_save,
    coco_write_from_fragments,
    fragment_store_append,
    fragment_store_append_many,
    fragment_store_lazy,
    fragment_store_load,
    fragment_store_path,
    fragment_store_rewrite,
    fragment_line_bytes,
    iter_coco_annotation_groups,
    rle_area,
    rle_bbox,
    rle_decode,
    rle_encode,
    rle_encode_roi,
)
from .io.dataset import (
    atomic_write,
    durable_writes_enabled,
    file_hash,
    image_dimensions,
    out_paths,
    output_stem,
    raise_on_output_collisions,
    relative_image_name,
    resolve_image_path,
    scan_images,
)
from .io.depth_io import (
    decode_png_rgb,
    dequantize_uint16_to_m,
    imread_unchanged,
    imwrite_safe,
    pseudocolor,
    pseudocolor_u16,
    quantize_m_to_uint16,
    read_depth_png,
    save_depth_png,
)
from .viz.overlay import class_palette, draw_detections

console = Console()

# keyed by (provider, hf_id): changing model key in one process must not reuse
# weights from a different checkpoint
_ENGINE_CACHE: dict[tuple[str, str, str], BaseEngine] = {}

_FATAL_CUDA_MARKERS = (
    "device-side assert",
    "illegal memory access",
    "cuda error",
    "cuda failure",
    "uncorrectable ecc",
    "misaligned address",
)


def _cpu_shards() -> int:
    """Number of parallel processes sharing this host's CPUs (multi-GPU shards)."""
    try:
        return max(1, int(os.environ.get("ASSISTLABEL_CPU_SHARDS", "1")))
    except (TypeError, ValueError):
        return 1


def _cpu_budget(cpu_divisor: float = 1.0) -> int:
    raw = available_cpu_count() / max(1.0, float(cpu_divisor))
    return max(1, int(raw // max(1, _cpu_shards())))


def _effective_write_workers(
    depth_or_detect_cfg: Any, *, detect: bool = False, cpu_divisor: float = 1.0
) -> int:
    """Explicit write_workers wins; otherwise scale with CPU cores.

    Depth PNG encoding is CPU-bound and benefits from many cores (cap 16,
    measured 4K PNG throughput +30% on a 128-core host). Detect fragment
    encoding is light and Python/GIL-heavy: more writer threads contend with
    the main inference thread (measured 2 workers 3.32s vs 16 workers 3.51s),
    so detect keeps its configured default of 2. ``ASSISTLABEL_CPU_SHARDS``
    divides the CPU budget across parallel shard processes.
    """
    if "write_workers" in getattr(depth_or_detect_cfg, "model_fields_set", set()):
        return max(1, int(depth_or_detect_cfg.write_workers))
    if detect:
        return max(1, int(depth_or_detect_cfg.write_workers))
    cpu = _cpu_budget(cpu_divisor)
    return max(2, min(max_auto_workers(cpu), cpu // 2))


def _effective_depth_batch_size(
    depth_cfg: Any, engine: BaseEngine, preprocess_mode: bool
) -> int:
    """VRAM-aware default batch size when not explicitly configured.

    DA3 batch scaling on A100 (steady-state): B=4 12.8ms/img, B=8 11.0ms/img,
    B=16 7.8ms/img, B=32 7.4ms/img (peak GPU memory stays ~4GB because the
    processed resolution is fixed at 504). >=70GB cards use 32, >=40GB use 16,
    >=20GB use 8, smaller cards keep 4 (or 2 under 8GB). OOM still
    auto-halves runtime_batch.
    """
    configured = max(1, int(depth_cfg.batch_size))
    if "batch_size" in getattr(depth_cfg, "model_fields_set", set()):
        return configured
    if not preprocess_mode:
        return configured
    mem_gb = _available_vram_gb(engine)
    if mem_gb is None:
        return configured
    if mem_gb >= 70.0:
        return 32
    if mem_gb >= 40.0:
        return 16
    if mem_gb >= 20.0:
        return 8
    if mem_gb >= 8.0:
        return 4
    return 2


def _depth_preprocess_callable(engine: BaseEngine) -> Callable[[np.ndarray], Any] | None:
    """The engine's CPU preprocessing hook when the preprocessed path is usable."""
    if (
        callable(getattr(engine, "preprocess_image", None))
        and hasattr(engine, "infer_batch_preprocessed")
        and getattr(engine, "_inline_ready", True)
    ):
        return getattr(engine, "preprocess_image")
    return None


_DECODE_MEMORY_BUDGET_BYTES = 512 * 1024 * 1024


def _average_image_pixels(images: list[Path] | None) -> float | None:
    """Average pixel count from sampled image headers (None if unreadable)."""
    if not images:
        return None
    n = len(images)
    sample_n = min(n, 64)
    total = 0
    seen = 0
    for i in range(sample_n):
        p = images[min(n - 1, (i * n) // sample_n)]
        wh = image_dimensions(p)
        if wh:
            total += int(wh[0]) * int(wh[1])
            seen += 1
    if not seen:
        return None
    return total / float(seen)


def _decode_worker_memory_cap(
    images: list[Path] | None,
    prefetch: int,
    *,
    transient_only: bool = False,
    budget_bytes: int = _DECODE_MEMORY_BUDGET_BYTES,
) -> int | None:
    """Upper bound on decode workers from an approximate RGB buffer budget.

    detect / non-preprocessed depth can hold roughly ``prefetch + workers``
    full RGB images (queue + in-flight futures); preprocessed depth queues
    small tensors, so only in-flight workers hold transient RGB images.
    Returns None when image dimensions cannot be sampled.
    """
    avg_px = _average_image_pixels(images)
    if avg_px is None or avg_px <= 0:
        return None
    rgb_bytes = max(1.0, avg_px * 3.0)
    max_arrays = max(1, int(budget_bytes // rgb_bytes))
    if transient_only:
        return max(1, max_arrays)
    return max(1, max_arrays - max(1, int(prefetch)))


def _effective_depth_prefetch(
    depth_cfg: Any, preprocess_mode: bool, images: list[Path] | None = None,
    cpu_divisor: float = 1.0,
) -> tuple[int, int]:
    """Effective (prefetch, prefetch_workers) for the depth phase.

    With the preprocessed pipeline the queue holds tiny 504-resolution
    tensors, so deep prefetch is cheap; on high-core hosts scale decode
    workers up to 16 (bounded by an RGB memory budget) unless the user
    explicitly configured values. Non-preprocessed engines keep the configured
    defaults (their queue holds full RGB images).
    """
    prefetch = max(1, int(depth_cfg.prefetch))
    workers = max(1, int(depth_cfg.prefetch_workers))
    if not preprocess_mode:
        return prefetch, workers
    fields = getattr(depth_cfg, "model_fields_set", set())
    cpu = _cpu_budget(cpu_divisor)
    if cpu >= 16:
        worker_cap = max_auto_workers(cpu)
        if "prefetch_workers" not in fields:
            desired = min(worker_cap, max(4, cpu // 4))
            cap = _decode_worker_memory_cap(images, prefetch, transient_only=True)
            if cap is not None:
                desired = min(desired, cap)
            workers = desired
        if "prefetch" not in fields:
            prefetch = max(prefetch, min(worker_cap, max(8, workers)))
    return prefetch, workers


def _effective_detect_prefetch(
    detect_cfg: Any, images: list[Path] | None = None,
    cpu_divisor: float = 1.0,
) -> tuple[int, int]:
    """Effective (prefetch, prefetch_workers) for the detect phase.

    Detect holds full RGB images between decode workers and the preprocessing
    thread, so the auto worker count is capped by a ~512MB buffer budget.
    Explicit ``prefetch`` / ``prefetch_workers`` values always win.
    """
    prefetch = max(1, int(detect_cfg.prefetch))
    workers = max(1, int(detect_cfg.prefetch_workers))
    fields = getattr(detect_cfg, "model_fields_set", set())
    if "prefetch_workers" not in fields:
        cpu = _cpu_budget(cpu_divisor)
        desired = min(max_auto_workers(cpu), max(2, cpu // 4))
        cap = _decode_worker_memory_cap(images, prefetch, transient_only=False)
        if cap is not None:
            desired = min(desired, cap)
        workers = desired
    return prefetch, workers


def _depth_batch_key_from_size(engine: Any, h: int, w: int) -> tuple[int, int]:
    """Processed batch bucket key for an image of size (h, w)."""
    fn = getattr(engine, "batch_key_size", None)
    if callable(fn):
        try:
            return tuple(int(v) for v in fn(int(h), int(w)))
        except Exception:  # noqa: BLE001 - optional fast path
            pass
    return int(h), int(w)


def _schedule_detect_images(images: list[Path]) -> list[Path]:
    """Order detect inputs largest-cost first to minimize tail latency.

    Detect has no shape-bucketing constraint (the processor resizes every
    image to 1008²), so processing the most expensive images first keeps the
    decode pool busy and leaves only cheap images for the pipeline tail.
    Equal-cost images keep their original order.
    """
    if len(images) <= 1:
        return list(images)
    keyed = []
    for idx, p in enumerate(images):
        keyed.append((-max(1, _shard_weight(p)), idx, p))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in keyed]


def _schedule_depth_images(images: list[Path], engine: Any) -> list[Path]:
    """Order depth inputs by processed-shape bucket, largest images first.

    Pre-grouping images by their processed resolution lets the batcher fill
    full GPU batches even when the dataset mixes many aspect ratios (the
    online bucket buffer previously flushed partially-filled buckets once its
    2*batch cap was hit). Within a bucket, larger source files decode first
    (LPT) so slow 4K images do not become tail stragglers. Header reads only;
    scheduling never changes correctness (results are keyed by image path).
    """
    if len(images) <= 1:
        return list(images)
    keyed: list[tuple[int, tuple[int, int], int, int, Path]] = []
    for idx, path in enumerate(images):
        wh = image_dimensions(path)
        try:
            size = int(path.stat().st_size)
        except OSError:
            size = 0
        if wh:
            h, w = int(wh[1]), int(wh[0])
            keyed.append((0, _depth_batch_key_from_size(engine, h, w),
                          -size, idx, path))
        else:
            keyed.append((1, (0, 0), -size, idx, path))
    keyed.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [item[4] for item in keyed]


def _set_cv2_threads(n: int) -> int | None:
    """Limit OpenCV's internal worker pool to avoid N threads x M cores
    oversubscription when our own decode/write pools run concurrently."""
    try:
        prev = int(cv2.getNumThreads())
        if prev != n:
            cv2.setNumThreads(n)
        return prev
    except Exception:  # noqa: BLE001 - optional OpenCV API
        return None


def _restore_cv2_threads(prev: int | None) -> None:
    if prev is None:
        return
    try:
        cv2.setNumThreads(prev)
    except Exception:  # noqa: BLE001
        pass


_cv2_limit_lock = threading.Lock()
_cv2_limit_count = 0
_cv2_saved_threads: int | None = None


def _acquire_cv2_single_thread() -> bool:
    """Reference-counted global limit so concurrent phases restore correctly."""
    global _cv2_limit_count, _cv2_saved_threads
    with _cv2_limit_lock:
        if _cv2_limit_count == 0:
            prev = _set_cv2_threads(1)
            if prev is None:
                return False
            _cv2_saved_threads = prev
        _cv2_limit_count += 1
        return True


def _release_cv2_single_thread() -> None:
    global _cv2_limit_count, _cv2_saved_threads
    with _cv2_limit_lock:
        if _cv2_limit_count <= 0:
            return
        _cv2_limit_count -= 1
        if _cv2_limit_count == 0:
            _restore_cv2_threads(_cv2_saved_threads)
            _cv2_saved_threads = None


def _is_disk_full_error(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOSPC:
        return True
    msg = str(exc).lower()
    return "no space left on device" in msg or "errno 28" in msg


def _is_fatal_cuda_error(exc: BaseException) -> bool:
    """True for unrecoverable CUDA failures (as opposed to recoverable OOM).

    Continuing to iterate thousands of images after a device-side assert only
    marks every image failed; aborting lets the caller restart cleanly.
    """
    msg = str(exc).lower()
    if "out of memory" in msg:
        return False
    return any(marker in msg for marker in _FATAL_CUDA_MARKERS)


def quiet_progress() -> None:
    """Silence third-party noise (tqdm/hub bars, info-level chatter) so the
    run output only shows AssistLabel's own progress."""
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


def _engine_loaded(engine: BaseEngine) -> bool:
    if hasattr(engine, "_model"):
        return getattr(engine, "_model", None) is not None
    return getattr(engine, "_loaded_sig", None) is not None


def _unload_engine(engine: BaseEngine) -> None:
    engine.unload()
    try:
        engine._loaded_sig = None
    except Exception:  # noqa: BLE001
        pass


def unload_all_engines() -> None:
    """Release every cached engine and clear its loaded-state signature."""
    for cached in list(_ENGINE_CACHE.values()):
        _unload_engine(cached)


def _engine_kind(provider: str) -> str:
    return "detect" if provider in ("sam3", "mock_detect") else "depth"


_COMPILE_AUTO_MIN_DEFAULT = {"depth": 5000, "detect": 1000}


def compile_auto_min_images(kind: str) -> int:
    """Image-count threshold used to resolve ``compile: auto``."""
    raw = os.environ.get(
        f"ASSISTLABEL_COMPILE_AUTO_MIN_{kind.upper()}", ""
    ).strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _COMPILE_AUTO_MIN_DEFAULT.get(kind, 1000)


def resolve_compile_param(
    value: Any, kind: str, pending_images: int | None = None
) -> Any:
    """Resolve config ``compile: auto`` using the pending image count.

    Explicit bool/None values pass through unchanged (None still means
    ``ASSISTLABEL_COMPILE`` env default). Auto uses the ~30% throughput gain
    from real A100 measurements and conservative break-even thresholds.
    """
    if isinstance(value, str) and value.strip().lower() == "auto":
        return bool(
            pending_images is not None
            and int(pending_images) >= compile_auto_min_images(kind)
        )
    return value


def _load_engine(cfg: RunConfig, registry: ModelRegistry, model_key: str, device: str,
                 half: bool, source: str, extra_params: dict | None = None,
                 announce: bool = True,
                 pending_images: int | None = None) -> BaseEngine:
    """engine.load with a one-line status; reuses an already-loaded identical
    checkpoint (e.g. consecutive configs in ``run-batch``).

    ``announce=False`` suppresses status prints (used when preloading from a
    background thread while another phase owns the progress bar).
    """
    quiet_progress()  # before build_engine: engine module import reads env vars
    spec = registry.get(model_key)
    params = _engine_params(spec)
    if extra_params:
        extra = dict(extra_params)
        if "compile" in extra:
            extra["compile"] = resolve_compile_param(
                extra.get("compile"), _engine_kind(spec.provider), pending_images
            )
        params.update({k: v for k, v in extra.items() if v is not None})
    engine = build_engine(spec.provider, spec.hf_id, params)
    # Reset per-run parameters on cached engines (run-batch switches configs):
    # auto-tuned values written by a previous config must not leak into this one.
    if isinstance(getattr(engine, "params", None), dict):
        fresh_params = dict(params)
        engine.params.clear()
        engine.params.update(fresh_params)
    compile_flag = params.get("compile")
    if compile_flag is None:
        env_val = os.environ.get("ASSISTLABEL_COMPILE", "").strip().lower()
        compile_flag = env_val not in ("", "0", "false", "no", "off")
    compile_mode = params.get("compile_mode")
    if not compile_mode:
        compile_mode = os.environ.get("ASSISTLABEL_COMPILE_MODE", "").strip() or "default"
    sig = (
        str(device), bool(half), str(source), bool(compile_flag),
        str(compile_mode) if compile_flag else "",
    )
    if _engine_loaded(engine) and getattr(engine, "_loaded_sig", None) == sig:
        if announce:
            console.print(f"Reusing loaded model [cyan]{model_key}[/] ({spec.hf_id})")
        return engine
    if _engine_loaded(engine):
        _unload_engine(engine)
    # run-batch may switch models of the same kind between configs; unload the
    # old checkpoint first so two models of the same kind never share VRAM.
    for (c_provider, _hf, _ms), cached in list(_ENGINE_CACHE.items()):
        if cached is engine:
            continue
        if _engine_kind(c_provider) == _engine_kind(spec.provider) and _engine_loaded(cached):
            _unload_engine(cached)
    if announce:
        console.print(f"Loading model [cyan]{model_key}[/] ({spec.hf_id})...")
    t0 = time.perf_counter()
    engine.load(device=device, half=half, source=source)
    engine._loaded_sig = sig
    if announce:
        console.print(f"Model [cyan]{model_key}[/] loaded in {time.perf_counter() - t0:.1f}s")
    return engine


def _warmup_task(progress: Progress, label: str) -> Callable[[], None]:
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


class _DecodeProducer:
    """Decode images ahead of the GPU, optionally in parallel, order-preserving.

    Items are ``(path, rgb, error, source_hash)`` tuples (``rgb`` is None on
    decode failure; the hash is computed from the same bytes decoded so the
    write/ingest path never re-reads the source file). Decode is CPU-bound and
    releases the GIL inside OpenCV/numpy, so multiple workers scale on
    high-resolution datasets. A stop event lets the phase shut the producer
    down cleanly on Ctrl+C / fatal errors instead of leaking a blocked daemon
    thread and its queued images.
    """

    def __init__(
        self, images: list[Path], maxsize: int, workers: int = 1,
        preprocess: Callable[[np.ndarray], Any] | None = None,
        decode_override: Callable[[Path], tuple[np.ndarray, str]] | None = None,
        png_backend: str = "auto",
    ):
        self.q: queue.Queue = queue.Queue(maxsize=max(2, maxsize))
        self.sentinel = object()
        self._images = list(images)
        self._workers = max(1, int(workers))
        self._preprocess = preprocess
        self._decode_override = decode_override
        self._png_backend = png_backend
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="assistlabel-decode",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _put(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _decode(self, path: Path) -> tuple[Path, Any, Exception | None, str | None]:
        try:
            if self._png_backend == "auto":
                rgb, digest = _decode_rgb_and_hash(path, self._decode_override)
            else:
                rgb, digest = _decode_rgb_and_hash(
                    path, self._decode_override, png_backend=self._png_backend
                )
            out = self._preprocess(rgb) if self._preprocess is not None else rgb
            return path, out, None, digest
        except Exception as exc:  # noqa: BLE001 - corrupt / undecodable file
            return path, None, exc, None

    def _run(self) -> None:
        try:
            if self._workers <= 1:
                for p in self._images:
                    if self._stop.is_set():
                        return
                    if not self._put(self._decode(p)):
                        return
            else:
                with ThreadPoolExecutor(max_workers=self._workers) as pool:
                    it = iter(self._images)
                    inflight: deque[Future] = deque()
                    window = max(self._workers, self.q.maxsize + self._workers - 1)
                    exhausted = False
                    while not self._stop.is_set():
                        while not exhausted and len(inflight) < window:
                            try:
                                p = next(it)
                            except StopIteration:
                                exhausted = True
                                break
                            inflight.append(pool.submit(self._decode, p))
                        if not inflight:
                            break
                        fut = inflight.popleft()
                        while True:
                            try:
                                item = fut.result(timeout=0.1)
                                break
                            except FuturesTimeoutError:
                                if self._stop.is_set():
                                    return
                        if not self._put(item):
                            return
                        if exhausted and not inflight:
                            break
            self._put(self.sentinel)
        except Exception as exc:  # noqa: BLE001 - defensive: never hang the consumer
            self._put((self._images[0] if self._images else Path(""), None, exc, None))
            self._put(self.sentinel)


class _ProducerConsumer:
    """Phase-facing view of a shared decode producer (queue + sentinel + stop)."""

    def __init__(self, owner: "_SharedDecodeProducer", q: queue.Queue, sentinel: object):
        self._owner = owner
        self.q = q
        self.sentinel = sentinel

    def stop(self) -> None:
        self._owner.consumer_done()


class _Mailbox:
    """Bounded per-consumer delivery thread for shared decode fanout.

    The decode producer only blocks when a consumer's inbox is full; the
    feeder thread remains responsible for pushing to the phase queue, so a
    full depth queue no longer directly stalls the detect path (and vice
    versa) beyond the small bounded buffer.
    """

    def __init__(
        self, out_q: queue.Queue, maxsize: int, stop_event: threading.Event,
        sentinel: object, name: str,
    ):
        self._inq: queue.Queue = queue.Queue(maxsize=max(2, int(maxsize)))
        self._out_q = out_q
        self._stop = stop_event
        self._sentinel = sentinel
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        self._thread.start()

    def put(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._inq.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _put_out(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._out_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        while True:
            try:
                item = self._inq.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if item is self._sentinel:
                self._put_out(item)
                return
            if not self._put_out(item):
                return


class _SharedDecodeProducer:
    """Decode each image once and fan out to depth + detect consumers.

    Works for both identical and partially-overlapping pending image lists
    (e.g. parallel resume where one phase has fewer pending images): the
    union is decoded once and each consumer receives only its subset. Depth
    preprocessing is skipped for detect-only images and RGB is dropped for
    depth-only images.
    """

    def __init__(
        self,
        images: list[Path],
        depth_maxsize: int,
        depth_workers: int,
        detect_maxsize: int,
        detect_workers: int,
        preprocess: Callable[[np.ndarray], Any] | None = None,
        decode_override: Callable[[Path], tuple[np.ndarray, str]] | None = None,
        depth_paths: set[str] | list[Path] | None = None,
        detect_paths: set[str] | list[Path] | None = None,
        png_backend: str = "auto",
    ):
        self.depth_q: queue.Queue = queue.Queue(maxsize=max(2, int(depth_maxsize)))
        self.detect_q: queue.Queue = queue.Queue(maxsize=max(2, int(detect_maxsize)))
        self.sentinel = object()
        self._images = list(images)
        self._workers = max(1, int(depth_workers), int(detect_workers))
        self._preprocess = preprocess
        self._decode_override = decode_override
        self._png_backend = png_backend
        self._depth_paths = (
            None if depth_paths is None else {str(p) for p in depth_paths}
        )
        self._detect_paths = (
            None if detect_paths is None else {str(p) for p in detect_paths}
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._active = 2
        self._depth_mail = _Mailbox(
            self.depth_q, depth_maxsize, self._stop, self.sentinel,
            "assistlabel-depth-mail",
        )
        self._detect_mail = _Mailbox(
            self.detect_q, detect_maxsize, self._stop, self.sentinel,
            "assistlabel-detect-mail",
        )
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="assistlabel-shared-decode",
        )
        self._thread.start()

    def consumer_done(self) -> None:
        with self._lock:
            self._active -= 1
            if self._active <= 0:
                self._stop.set()

    def force_stop(self) -> None:
        self._stop.set()

    def _need_depth(self, path: Path | str) -> bool:
        return self._depth_paths is None or str(path) in self._depth_paths

    def _need_detect(self, path: Path | str) -> bool:
        return self._detect_paths is None or str(path) in self._detect_paths

    def _decode(self, path: Path):
        need_d = self._need_depth(path)
        need_c = self._need_detect(path)
        try:
            if self._png_backend == "auto":
                rgb, digest = _decode_rgb_and_hash(path, self._decode_override)
            else:
                rgb, digest = _decode_rgb_and_hash(
                    path, self._decode_override, png_backend=self._png_backend
                )
        except Exception as exc:  # noqa: BLE001 - corrupt / undecodable file
            return path, None, exc, None, exc, None
        depth_payload = None
        depth_err = None
        if need_d:
            if self._preprocess is not None:
                try:
                    depth_payload = self._preprocess(rgb)
                except Exception as exc:  # noqa: BLE001
                    depth_payload = None
                    depth_err = exc
            else:
                depth_payload = rgb
        detect_rgb = rgb if need_c else None
        return path, depth_payload, depth_err, detect_rgb, None, digest

    def _emit(self, decoded) -> bool:
        path, depth_payload, depth_err, rgb, detect_err, digest = decoded
        if self._need_depth(path):
            if not self._depth_mail.put(
                (path, depth_payload, depth_err, digest)
            ):
                return False
        if self._need_detect(path):
            if not self._detect_mail.put(
                (path, rgb, detect_err, digest)
            ):
                return False
        return True

    def _run(self) -> None:
        try:
            if self._workers <= 1:
                for p in self._images:
                    if self._stop.is_set():
                        return
                    if not self._emit(self._decode(p)):
                        return
            else:
                with ThreadPoolExecutor(max_workers=self._workers) as pool:
                    it = iter(self._images)
                    inflight: deque[Future] = deque()
                    q_span = max(self.depth_q.maxsize, self.detect_q.maxsize)
                    window = max(self._workers, q_span + self._workers - 1)
                    exhausted = False
                    while not self._stop.is_set():
                        while not exhausted and len(inflight) < window:
                            try:
                                p = next(it)
                            except StopIteration:
                                exhausted = True
                                break
                            inflight.append(pool.submit(self._decode, p))
                        if not inflight:
                            break
                        fut = inflight.popleft()
                        while True:
                            try:
                                item = fut.result(timeout=0.1)
                                break
                            except FuturesTimeoutError:
                                if self._stop.is_set():
                                    return
                        if not self._emit(item):
                            return
                        if exhausted and not inflight:
                            break
            if not self._depth_mail.put(self.sentinel):
                return
            self._detect_mail.put(self.sentinel)
        except Exception as exc:  # noqa: BLE001 - defensive: never hang consumers
            p = self._images[0] if self._images else Path("")
            try:
                if self._need_depth(p):
                    self._depth_mail.put((p, None, exc, None))
                if self._need_detect(p):
                    self._detect_mail.put((p, None, exc, None))
                self._depth_mail.put(self.sentinel)
                self._detect_mail.put(self.sentinel)
            except Exception:  # noqa: BLE001
                pass


def _start_decode_producer(
    images: list[Path], maxsize: int, workers: int = 1,
    preprocess: Callable[[np.ndarray], Any] | None = None,
):
    """Start a decode producer.

    Returns ``(queue, sentinel)`` for callers that don't need lifecycle
    control; pipeline phases use :class:`_DecodeProducer` directly.
    """
    producer = _DecodeProducer(images, maxsize, workers, preprocess=preprocess)
    return producer.q, producer.sentinel


def _add_failure(report: RunReport, task: str, path: Path | str, error: str) -> None:
    report.failed += 1
    report.failures.append({"image": str(path), "task": task, "error": error})


def _fail_image(
    manifest: Manifest,
    report: RunReport,
    progress: Progress,
    pid,
    task: str,
    path: Path | str,
    error: str,
) -> None:
    """Common failure bookkeeping: manifest + report + progress."""
    manifest.mark(str(path), task, STATUS_FAILED, error=error)
    _add_failure(report, task, path, error)
    progress.advance(pid, 1)


def build_engine(provider: str, hf_id: str, params: dict) -> BaseEngine:
    ms_id = str((params or {}).get("ms_id", "") or "")
    key = (provider, hf_id, ms_id)
    if key in _ENGINE_CACHE:
        cached = _ENGINE_CACHE[key]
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
    _ENGINE_CACHE[key] = engine
    return engine


def _import(symbol: str, module: str) -> Any:
    import importlib

    return getattr(importlib.import_module(module), symbol)


_IMREAD_RGB = getattr(cv2, "IMREAD_COLOR_RGB", None)


def _image_hash_from_bytes(data: np.ndarray) -> str:
    """Same digest as ``dataset.file_hash`` but using already-read file bytes."""
    h = hashlib.sha1()
    h.update(int(data.size).to_bytes(8, "little"))
    h.update(memoryview(data[: 64 * 1024]))
    return h.hexdigest()[:16]


def _decode_rgb_bytes(data: np.ndarray, path: Path) -> np.ndarray:
    if _IMREAD_RGB is not None:
        img = cv2.imdecode(data, _IMREAD_RGB)
        if img is None:
            raise IOError(f"Cannot decode image: {path}")
        return img
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_image_rgb(path: Path, png_backend: str = "auto") -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # windows-safe unicode paths
    if path.suffix.lower() == ".png":
        decoded = decode_png_rgb(data, backend=png_backend)
        if decoded is not None:
            return decoded
    return _decode_rgb_bytes(data, path)


def _read_image_rgb_and_hash(
    path: Path, png_backend: str = "auto"
) -> tuple[np.ndarray, str]:
    """Decode once and compute the content hash from the same file bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    digest = _image_hash_from_bytes(data)
    if path.suffix.lower() == ".png":
        decoded = decode_png_rgb(data, backend=png_backend)
        if decoded is not None:
            return decoded, digest
    return _decode_rgb_bytes(data, path), digest


class _ReducedJPEGImage(np.ndarray):
    """RGB ndarray carrying the full source (h, w) before reduced JPEG decode."""


def _make_reduced_jpeg_decoder(
    process_res: int, scale_mode: int | str
) -> Callable[[Path], tuple[np.ndarray, str]]:
    """Opt-in depth-only reduced JPEG decode (``depth.jpeg_decode_scale``).

    OpenCV reduced decode is ~1.6x faster for 1080p JPEG; the array is tagged
    with the full source dimensions so DA3 preprocessing still records the
    original size and depth output stays full-resolution. Only used on the
    depth phase's own CPU decode path (disabled for shared parallel decode).
    """
    flags = {
        2: getattr(cv2, "IMREAD_REDUCED_COLOR_2", None),
        4: getattr(cv2, "IMREAD_REDUCED_COLOR_4", None),
        8: getattr(cv2, "IMREAD_REDUCED_COLOR_8", None),
    }

    def decode(path: Path) -> tuple[np.ndarray, str]:
        data = np.fromfile(str(path), dtype=np.uint8)
        digest = _image_hash_from_bytes(data)
        orig_wh = image_dimensions(path)
        scale = scale_mode
        if scale == "auto":
            scale = 1
            if orig_wh is not None:
                max_side = max(int(orig_wh[0]), int(orig_wh[1]))
                for candidate in (8, 4, 2):
                    if max_side // candidate >= int(process_res):
                        scale = candidate
                        break
        if scale == 1 or flags.get(int(scale)) is None:
            return _decode_rgb_bytes(data, path), digest
        img = cv2.imdecode(data, flags[int(scale)])
        if img is None:
            raise IOError(f"Cannot decode image: {path}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if orig_wh is not None:
            ow, oh = int(orig_wh[0]), int(orig_wh[1])
        else:
            ow, oh = int(rgb.shape[1]) * int(scale), int(rgb.shape[0]) * int(scale)
        tagged = rgb.view(_ReducedJPEGImage)
        tagged._assistlabel_original_size = (oh, ow)
        return tagged, digest

    return decode


def _gpu_jpeg_enabled() -> bool:
    value = os.environ.get("ASSISTLABEL_GPU_JPEG", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _make_gpu_jpeg_decoder(device: str) -> Callable[[Path], tuple[np.ndarray, str]] | None:
    """Optional nvJPEG decode path (``ASSISTLABEL_GPU_JPEG=1``).

    Measured on A100 for a 4K JPEG: cv2 CPU decode ~52ms -> nvJPEG + D2H
    ~13ms. Opt-in because GPU decode competes with inference for the device
    and JPEG pixel output can differ microscopically from libjpeg-turbo.
    Automatically falls back to the CPU decoder on any error.
    """
    if not _gpu_jpeg_enabled():
        return None
    try:
        import torch
        import torchvision
    except Exception:  # noqa: BLE001 - optional acceleration
        return None
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:  # noqa: BLE001
        return None
    dev = str(device or "")
    if not dev.startswith("cuda"):
        dev = "cuda"

    def decode(path: Path) -> tuple[np.ndarray, str]:
        data = np.fromfile(str(path), dtype=np.uint8)
        digest = _image_hash_from_bytes(data)
        tensor = torch.from_numpy(data)
        img = torchvision.io.decode_jpeg(
            tensor, mode=torchvision.io.ImageReadMode.RGB, device=dev,
            apply_exif_orientation=False,
        )
        rgb = img.permute(1, 2, 0).contiguous().cpu().numpy()
        return rgb, digest

    return decode


def _decode_rgb_and_hash(
    path: Path,
    decode_override: Callable[[Path], tuple[np.ndarray, str]] | None = None,
    png_backend: str = "auto",
) -> tuple[np.ndarray, str]:
    if decode_override is not None and path.suffix.lower() in (".jpg", ".jpeg"):
        try:
            return decode_override(path)
        except Exception:  # noqa: BLE001 - fall back to the robust CPU path
            pass
    if png_backend == "auto":
        return _read_image_rgb_and_hash(path)
    return _read_image_rgb_and_hash(path, png_backend=png_backend)


def _read_image_bgr(path: Path) -> np.ndarray:
    """Decode directly as BGR (visualization overlay path, no RGB round-trip)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot decode image: {path}")
    return img


def _read_image_bgr_preview(
    path: Path, meta_w: int, meta_h: int,
    preview_size: tuple[int, int],
) -> np.ndarray | None:
    """Decode a JPEG directly at preview resolution when metadata matches.

    For ``viz --max-side`` polygon overlays we only need a thumbnail; OpenCV
    reduced JPEG decode (1/2..1/8) skips unnecessary full-resolution pixels,
    then one INTER_AREA resize produces the exact preview target. Returns None
    when the source is not a JPEG or dimensions differ (caller falls back).
    """
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    wh = image_dimensions(path)
    if wh is None or (int(wh[0]), int(wh[1])) != (int(meta_w), int(meta_h)):
        return None
    pw, ph = int(preview_size[0]), int(preview_size[1])
    maxside = max(int(meta_w), int(meta_h))
    target = max(pw, ph)
    flags = {
        2: getattr(cv2, "IMREAD_REDUCED_COLOR_2", None),
        4: getattr(cv2, "IMREAD_REDUCED_COLOR_4", None),
        8: getattr(cv2, "IMREAD_REDUCED_COLOR_8", None),
    }
    scale = 1
    for candidate in (8, 4, 2):
        if flags.get(candidate) is not None and maxside // candidate >= target:
            scale = candidate
            break
    if scale <= 1:
        return None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, flags[scale])
    except Exception:  # noqa: BLE001 - fall back to full decode
        return None
    if img is None:
        return None
    if img.shape[:2] != (ph, pw):
        img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
    return img


def _write_image_jpg(path: Path, img_bgr: np.ndarray) -> None:
    imwrite_safe(path, img_bgr)


def _engine_params(spec) -> dict[str, Any]:
    """Propagate registry download metadata; engines read it from params."""
    params = dict(spec.params)
    if spec.ms_id:
        params["ms_id"] = spec.ms_id
    revision = getattr(spec, "revision", "")
    if revision:
        params["revision"] = revision
    return params


# ---------------------------------------------------------------------------
# depth phase: pipelined (prefetch decode | batched GPU | async writes)
# ---------------------------------------------------------------------------
def make_depth_writer(
    cfg: RunConfig,
) -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    """fn(image_path, result) -> manifest extras; writes all depth outputs."""

    def write(image_path: Path, result: dict[str, Any]) -> dict[str, Any]:
        paths = out_paths(cfg.dataset.out_dir, image_path, cfg.dataset.image_dir)
        depth: np.ndarray = result["depth_m"]
        orig_size = result.get("original_size")
        if orig_size is not None:
            oh, ow = int(orig_size[0]), int(orig_size[1])
            if depth.shape[:2] != (oh, ow):
                # Raw depth arrives at the model's processing resolution; the
                # full-res upsample runs here in the write worker instead of on
                # the GPU critical path.
                depth = cv2.resize(depth, (ow, oh), interpolation=cv2.INTER_LINEAR)

        # sanity sentinel: near-empty depth means the engine or preprocessing
        # is misaligned — fail the image instead of storing junk. Do not use
        # the raw max: a single sky/horizon outlier >200m is normal in outdoor
        # scenes and used to reject the whole image. Judge the typical value
        # (median) instead, and let quantization clip saturated far pixels.
        valid = np.isfinite(depth) & (depth > 0)
        invalid_ratio = 1.0 - float(np.count_nonzero(valid)) / float(max(depth.size, 1))
        if invalid_ratio > 0.95:
            raise ValueError(
                f"depth map has {invalid_ratio:.0%} invalid pixels (engine/preprocessing misaligned?)"
            )
        # Sanity/saturation stats tolerate a uniform subsample (~262k px): a
        # full np.median on 1080p float32 costs ~17ms per image, subsampling
        # ~1ms, and the sentinel only needs the typical depth scale.
        flat = depth.ravel()
        step = max(1, flat.size // 262144)
        sample = flat[::step]
        sv = sample[np.isfinite(sample) & (sample > 0)]
        median_m = float(np.median(sv)) if sv.size else 0.0
        if median_m > 200.0:
            raise ValueError(f"depth median {median_m:.1f}m exceeds 200m sanity bound")
        saturated_ratio = (
            float(np.count_nonzero(sv > 65.5) / sv.size) if sv.size else 0.0
        )

        save_depth_png(
            depth, paths["depth_png"], compression=cfg.depth.png_compression,
            valid=valid, inplace=True, strategy=cfg.depth.png_strategy,
            backend=getattr(cfg, "png_backend", "auto"),
        )
        dh, dw = depth.shape[:2]
        source_hash = result.get("_source_hash") or file_hash(image_path)
        return {
            "source_image_hash": source_hash,
            "model": cfg.depth.model,
            "depth_params_hash": _depth_params_hash(cfg),
            "depth_saturated_ratio": round(saturated_ratio, 6),
            "depth_width": int(dw),
            "depth_height": int(dh),
        }

    return write


def _depth_write_worker(
    write: Callable[..., dict[str, Any]], manifest: Manifest,
    image_path: Path, result: dict[str, Any],
):
    """Runs inside the write pool: write outputs, then mark the manifest.

    With the SQLite store the manifest mark is returned to ``_DepthPhase`` and
    applied via one batched transaction per collected group (``mark_many``);
    legacy JSONL manifests are marked immediately as before.
    """
    deferred = hasattr(manifest, "mark_many")
    try:
        extra = write(image_path, result)
        if isinstance(result, dict) and "_seconds" in result:
            extra.setdefault("seconds", result["_seconds"])
        if deferred:
            return str(image_path), True, None, extra
        manifest.mark(str(image_path), "depth", STATUS_DONE, **extra)
        return str(image_path), True, None
    except Exception as exc:  # noqa: BLE001
        if _is_disk_full_error(exc):
            raise
        if deferred:
            return str(image_path), False, str(exc), None
        manifest.mark(str(image_path), "depth", STATUS_FAILED, error=str(exc))
        return str(image_path), False, str(exc)


class _DepthPhase:
    """Depth phase pipeline: prefetch decode -> batched GPU -> async writes.

    Kept as a class (instead of nested closures) so each stage can be tested
    and reasoned about independently while ``_run_depth_phase`` remains the
    stable entry point used by the orchestrator and tests.
    """

    def __init__(
        self,
        cfg: RunConfig,
        engine: BaseEngine,
        images: list[Path],
        manifest: Manifest,
        report: RunReport,
        progress: Progress,
        pid,
        cancel_event: threading.Event | None = None,
        producer: Any | None = None,
        cpu_divisor: float = 1.0,
    ):
        self.cfg = cfg
        self.engine = engine
        self.manifest = manifest
        self.report = report
        self.progress = progress
        self.pid = pid
        self.cancel_event = cancel_event
        self.write = make_depth_writer(cfg)
        self.phase_failed = 0
        # DA3 exposes a CPU-only per-image preprocessing stage: run it in the
        # decode workers so resizing/normalization overlaps GPU inference and
        # the prefetch queue holds small processed tensors instead of RGB.
        base_preprocess = _depth_preprocess_callable(engine)
        self.preprocess_mode = base_preprocess is not None
        self.reduced_jpeg_scale: int | str = 1
        cfg_scale = getattr(cfg.depth, "jpeg_decode_scale", 1)
        if (
            self.preprocess_mode and producer is None and cfg_scale != 1
        ):
            self.reduced_jpeg_scale = cfg_scale
        if self.reduced_jpeg_scale != 1 and base_preprocess is not None:
            def preprocess_with_original(rgb, _base=base_preprocess):
                payload = _base(rgb)
                orig = getattr(rgb, "_assistlabel_original_size", None)
                if (
                    orig is not None
                    and isinstance(payload, tuple)
                    and len(payload) == 2
                ):
                    return payload[0], orig
                return payload
            self.preprocess_fn = preprocess_with_original
        else:
            self.preprocess_fn = base_preprocess
        # Prefer the raw-depth variant when available: it keeps process-res
        # depth so the full-resolution upsample happens in the write workers.
        self.raw_depth = (
            self.preprocess_mode
            and callable(getattr(engine, "infer_batch_preprocessed_raw", None))
        )
        self.batch_size = _effective_depth_batch_size(
            cfg.depth, engine, self.preprocess_mode
        )
        self.write_workers = _effective_write_workers(
            cfg.depth, cpu_divisor=cpu_divisor
        )
        self.prefetch, self.prefetch_workers = _effective_depth_prefetch(
            cfg.depth, self.preprocess_mode, images, cpu_divisor=cpu_divisor
        )
        concurrent = self.write_workers > 1 or self.prefetch_workers > 1
        self._cv2_limited = _acquire_cv2_single_thread() if concurrent else False
        if producer is None:
            ordered = _schedule_depth_images(images, engine)
            if self.reduced_jpeg_scale != 1:
                decode_override = _make_reduced_jpeg_decoder(
                    cfg.depth.process_res, self.reduced_jpeg_scale
                )
            else:
                decode_override = _make_gpu_jpeg_decoder(
                    getattr(engine, "device", "")
                )
            self.producer = _DecodeProducer(
                ordered, self.prefetch, self.prefetch_workers,
                preprocess=self.preprocess_fn,
                decode_override=decode_override,
                png_backend=getattr(cfg, "png_backend", "auto"),
            )
        else:
            self.producer = producer
        self.q = self.producer.q
        self.sentinel = self.producer.sentinel
        self.write_pool = ThreadPoolExecutor(
            max_workers=self.write_workers
        )
        # Manifest persistence (incremental append + optional fsync) runs on a
        # dedicated thread so a slow fsync never stalls the GPU pipeline.
        self.manifest_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="assistlabel-depth-manifest",
        )
        self._manifest_fut: Future | None = None
        # Allow several batches of writes in flight (not just one): with
        # batch_size 4 only 4 PNG encoders ran at a time even when
        # write_workers=8, and the main thread waited ~20ms per batch for the
        # previous writes. Task count and byte budgets bound memory.
        self.write_futs: deque[tuple[Future, int]] = deque()
        self.pending_write_bytes = 0
        self.max_pending_write_tasks = max(
            self.write_workers * 2, self.batch_size * 2
        )
        self.max_pending_write_bytes = 512 * 1024 * 1024
        self.runtime_batch = self.batch_size  # halved on OOM for the rest of the run
        self.clear_warmup = _warmup_task(progress, "depth warmup")

    def _collect(self, futs: list[Future]) -> None:
        """Wait for a batch's writes, absorb outcomes, persist the manifest."""
        n = 0
        deferred_marks: list[tuple[str, bool, str | None, dict | None]] = []
        for f in futs:
            item = f.result()
            if len(item) == 4:
                path, ok, err, extra = item
                deferred_marks.append((path, ok, err, extra))
            else:
                path, ok, err = item
            n += 1
            if ok:
                self.report.processed += 1
            else:
                self.phase_failed += 1
                _add_failure(self.report, "depth", path, err)
        if deferred_marks:
            marks = [
                (
                    path, "depth",
                    STATUS_DONE if ok else STATUS_FAILED,
                    extra if ok else {"error": err},
                )
                for path, ok, err, extra in deferred_marks
            ]
            try:
                self.manifest.mark_many(marks)
            except Exception:
                # Batch transaction failed: fall back to individual marks so
                # non-fatal bookkeeping errors do not hide a good output file.
                for path, task, status, extra in marks:
                    self.manifest.mark(path, task, status, **extra)
        self.progress.advance(self.pid, n)
        if self.phase_failed:
            self.progress.update(
                self.pid, description=f"depth · {self.phase_failed} failed"
            )
        # throttled: save() rewrites the whole manifest, so per-batch saves are
        # O(N^2) on large datasets. Crash-safe final save happens in run_pipeline.
        self._schedule_manifest_save()

    def _schedule_manifest_save(self) -> None:
        """Persist the manifest in the background without piling up tasks."""
        if self._manifest_fut is not None:
            if not self._manifest_fut.done():
                return
            self._manifest_fut.result()  # surface background write errors
            self._manifest_fut = None
        self._manifest_fut = self.manifest_pool.submit(
            self.manifest.maybe_save, 5.0
        )

    def _infer_results(
        self, items: list[tuple[Path, Any, str | None]]
    ) -> list[dict[str, Any]]:
        def _call_batch(batch_items):
            payloads = [item[1] for item in batch_items]
            if self.preprocess_mode:
                if self.raw_depth:
                    return self.engine.infer_batch_preprocessed_raw(payloads)
                return self.engine.infer_batch_preprocessed(payloads)
            return self.engine.infer_batch(payloads)

        try:
            t0 = time.perf_counter()
            out: list[Any] = _call_batch(items)
            per = round((time.perf_counter() - t0) / max(len(out), 1), 4)
            for res in out:
                if isinstance(res, dict):
                    res.setdefault("_seconds", per)
        except Exception as exc:  # batch-level failure (OOM, size quirks): degrade
            if _is_fatal_cuda_error(exc):
                raise
            self.runtime_batch = max(1, self.runtime_batch // 2)
            try:
                torch = getattr(self.engine, "_torch", None)
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            console.print(
                f"[yellow]depth: batch inference failed, halving runtime batch to "
                f"{self.runtime_batch} for the rest of this run[/]"
            )
            out = []
            for item in items:
                try:
                    t0 = time.perf_counter()
                    if self.preprocess_mode:
                        if self.raw_depth:
                            res = self.engine.infer_batch_preprocessed_raw(
                                [item[1]]
                            )[0]
                        else:
                            res = self.engine.infer_batch_preprocessed([item[1]])[0]
                    else:
                        res = self.engine.infer(item[1])
                    if isinstance(res, dict):
                        res.setdefault("_seconds", round(time.perf_counter() - t0, 4))
                    out.append(res)
                except Exception as exc2:  # noqa: BLE001
                    if _is_fatal_cuda_error(exc2):
                        raise
                    out.append({"__error__": str(exc2)})
        self.clear_warmup()
        return out

    def _submit_writes(
        self,
        items: list[tuple[Path, np.ndarray, str | None]],
        results: list[dict[str, Any]],
    ) -> None:
        for (path, _img, digest), res in zip(items, results):
            if isinstance(res, dict) and "__error__" in res:
                self.phase_failed += 1
                _fail_image(
                    self.manifest, self.report, self.progress, self.pid,
                    "depth", path, res["__error__"],
                )
                continue
            if isinstance(res, dict) and digest:
                res.setdefault("_source_hash", digest)
            nbytes = 0
            if isinstance(res, dict) and hasattr(res.get("depth_m"), "nbytes"):
                nbytes = int(res["depth_m"].nbytes)
                orig = res.get("original_size")
                if orig is not None:
                    oh, ow = int(orig[0]), int(orig[1])
                    shape = getattr(res["depth_m"], "shape", ())
                    if tuple(shape[:2]) != (oh, ow):
                        # Account for the full-res map the writer will allocate.
                        nbytes = max(nbytes, oh * ow * 4)
            fut = self.write_pool.submit(
                _depth_write_worker, self.write, self.manifest, path, res
            )
            self.write_futs.append((fut, nbytes))
            self.pending_write_bytes += nbytes

    def _enforce_write_backpressure(self) -> None:
        """Collect the oldest writes until backlog is back within budget."""
        if not self.write_futs:
            return
        if (
            len(self.write_futs) <= self.max_pending_write_tasks
            and self.pending_write_bytes <= self.max_pending_write_bytes
        ):
            return
        done_futs: list[Future] = []
        while self.write_futs and (
            len(self.write_futs) > self.max_pending_write_tasks
            or self.pending_write_bytes > self.max_pending_write_bytes
        ):
            fut, nbytes = self.write_futs.popleft()
            self.pending_write_bytes -= nbytes
            done_futs.append(fut)
        if done_futs:
            self._collect(done_futs)

    def _flush(self, batch: list[tuple[Path, np.ndarray, str | None]]) -> None:
        if not batch:
            return
        results = self._infer_results(batch)      # GPU busy
        self._submit_writes(batch, results)       # start writes immediately
        self._enforce_write_backpressure()

    def _drain(self) -> None:
        while self.write_futs:
            done_futs = [fut for fut, _nbytes in self.write_futs]
            self.write_futs.clear()
            self.pending_write_bytes = 0
            self._collect(done_futs)

    def run(self) -> int:
        # exact processed-resolution bucketing: DA3 center-crops mixed-size
        # batches to the smallest member, which would corrupt depth geometry.
        # Keep separate buckets so interleaved orientations/aspect ratios still
        # fill batches instead of degenerating to batch_size=1; cap the total
        # buffered decoded images to bound memory.
        pending: dict[tuple, list[tuple[Path, np.ndarray, str | None]]] = {}
        pending_count = 0
        cancelled = False
        try:
            while True:
                if self.cancel_event is not None and self.cancel_event.is_set():
                    cancelled = True
                    break
                try:
                    item = self.q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is self.sentinel:
                    break
                path, img, err, digest = item
                if err is not None:
                    self.phase_failed += 1
                    _fail_image(
                        self.manifest, self.report, self.progress, self.pid,
                        "depth", path, str(err),
                    )
                    continue
                if self.preprocess_mode:
                    # processed shape already baked into the prepared tensor
                    t = img[0]
                    key = (int(t.shape[-2]), int(t.shape[-1]))
                else:
                    key = self.engine.batch_key(img)
                bucket = pending.setdefault(key, [])
                bucket.append((path, img, digest))
                img = None  # the bucket now owns the decoded array
                pending_count += 1
                if len(bucket) >= self.runtime_batch:
                    flushed = pending.pop(key)
                    pending_count -= len(flushed)
                    self._flush(flushed)
                    flushed = None
                    continue
                max_buffered = max(2, self.runtime_batch * 2)
                if pending_count > max_buffered:
                    # flush the fullest bucket to maximize useful batching
                    flush_key = max(pending, key=lambda k: len(pending[k]))
                    flushed = pending.pop(flush_key)
                    pending_count -= len(flushed)
                    self._flush(flushed)
                    flushed = None
            if not cancelled:
                while pending:
                    flush_key = max(pending, key=lambda k: len(pending[k]))
                    flushed = pending.pop(flush_key)
                    pending_count -= len(flushed)
                    self._flush(flushed)
                    flushed = None
            self._drain()
        finally:
            # always drain in-flight writes on Ctrl+C / engine errors so their
            # manifest marks land before run_pipeline saves and releases the lock
            self.producer.stop()
            self.write_pool.shutdown(wait=True)
            drain_exc: BaseException | None = None
            try:
                self._drain()
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                drain_exc = exc
            self.manifest_pool.shutdown(wait=True)
            self.clear_warmup()
            if self._cv2_limited:
                _release_cv2_single_thread()
            if drain_exc is None and self._manifest_fut is not None:
                self._manifest_fut.result()
            if drain_exc is not None:
                raise drain_exc
        return self.phase_failed


def _run_depth_phase(
    cfg: RunConfig,
    engine: BaseEngine,
    images: list[Path],
    manifest: Manifest,
    report: RunReport,
    progress: Progress,
    pid,
    cancel_event: threading.Event | None = None,
    producer: Any | None = None,
    cpu_divisor: float = 1.0,
) -> int:
    return _DepthPhase(
        cfg, engine, images, manifest, report, progress, pid,
        cancel_event=cancel_event, producer=producer,
        cpu_divisor=cpu_divisor,
    ).run()





# ---------------------------------------------------------------------------
# viz builder: 从已有标注产物生成/刷新 *_viz 可视化（不重新推理）
# ---------------------------------------------------------------------------
def _semantic_palette(n: int) -> np.ndarray:
    """Color palette indexed by category_id (0 = background black).

    Shared with detect_viz (``viz.overlay.class_palette``) so the same class
    gets the same BGR color in both visualizations; arbitrary class counts are
    supported via deterministic HSV fallback.
    """
    return class_palette(n)


def _seg_to_mask(seg, h: int, w: int) -> np.ndarray | None:
    """Decode one COCO segmentation (RLE dict or polygon list) to bool mask."""
    if isinstance(seg, dict):
        return rle_decode(seg)
    if isinstance(seg, list) and seg:
        m = np.zeros((h, w), dtype=np.uint8)
        for poly in seg:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(m, [pts], 1)
        # uint8 0/1 buffer -> bool view without an extra full-resolution copy
        return m.view(np.bool_)
    return None


def _polygon_seg_to_roi_mask(
    seg: list, h: int, w: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Rasterize a polygon segmentation into a tight ROI mask directly.

    Avoids allocating/filling a full HxW canvas per object in detect_viz;
    equivalent to rasterizing full-frame and cropping (padded 1px ROI).
    """
    polys: list[np.ndarray] = []
    min_x = min_y = max_x = max_y = None
    for poly in seg:
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
        if not pts.size:
            continue
        polys.append(pts)
        px0, py0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        px1, py1 = int(pts[:, 0].max()), int(pts[:, 1].max())
        min_x = px0 if min_x is None else min(min_x, px0)
        min_y = py0 if min_y is None else min(min_y, py0)
        max_x = px1 if max_x is None else max(max_x, px1)
        max_y = py1 if max_y is None else max(max_y, py1)
    if not polys or min_x is None:
        return None
    x0 = max(0, min_x - 1)
    y0 = max(0, min_y - 1)
    x1 = min(w, max_x + 2)
    y1 = min(h, max_y + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    offset = np.array([x0, y0], dtype=np.int32)
    for pts in polys:
        cv2.fillPoly(roi, [pts - offset], 1)
    return roi.view(np.bool_), (x0, y0, x1, y1)


def build_viz(
    cfg: RunConfig,
    kinds: list[str] | None = None,
    limit: int | None = None,
    workers: int = 1,
    skip_empty: bool = False,
    max_side: int = 0,
) -> dict:
    """Regenerate ``depth_viz/ detect_viz/ semantic_viz/`` from stored
    annotations. Never re-runs inference; safe to repeat (overwrites).

    ``kinds`` filters which visualizations to build (default all); ``limit``
    caps the number of images handled per kind; ``workers`` > 1 renders
    independent images concurrently with a thread pool; ``skip_empty`` skips
    semantic/detect rendering for images with zero annotations. Header-first
    COCO files are consumed image-group by image-group without loading all
    annotations; other layouts fall back to full load.
    """
    workers = max(1, int(workers))
    cv2_limited = _acquire_cv2_single_thread() if workers > 1 else False
    try:
        return _build_viz(
            cfg, kinds=kinds, limit=limit, workers=workers,
            skip_empty=skip_empty, max_side=max_side,
        )
    finally:
        if cv2_limited:
            _release_cv2_single_thread()


def _build_viz(
    cfg: RunConfig,
    kinds: list[str] | None = None,
    limit: int | None = None,
    workers: int = 1,
    skip_empty: bool = False,
    max_side: int = 0,
) -> dict:
    tasks = set(kinds or ["depth", "detect", "semantic"])
    max_side = max(0, int(max_side))

    def _preview_size(hh: int, ww: int) -> tuple[int, int] | None:
        if max_side <= 0:
            return None
        longest = max(hh, ww)
        if longest <= max_side:
            return None
        scale = max_side / float(longest)
        return (
            max(1, int(round(ww * scale))),
            max(1, int(round(hh * scale))),
        )

    def _preview(img: np.ndarray) -> np.ndarray:
        size = _preview_size(img.shape[0], img.shape[1])
        if size is None:
            return img
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    def _preview_u16(raw: np.ndarray) -> np.ndarray:
        size = _preview_size(raw.shape[0], raw.shape[1])
        if size is None:
            return raw
        return cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
    out_dir = Path(cfg.dataset.out_dir)
    image_dir = Path(cfg.dataset.image_dir)
    counts = {"depth": 0, "detect": 0, "semantic": 0}
    workers = max(1, int(workers))

    def capped(seq: list[Any]) -> list[Any]:
        seq = list(seq)
        if limit is None:
            return seq
        return seq[:max(0, int(limit))]

    def run_map(fn: Callable[[Any], Any], items: list[Any]) -> list[Any]:
        if workers <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, items))

    def summarize(results: list[tuple[bool, str | None]]) -> int:
        ok_count = 0
        for ok, msg in results:
            if ok:
                ok_count += 1
            if msg:
                console.print(f"[yellow]{msg}[/]")
        return ok_count

    # depth: depth/*.png -> depth_viz/*.jpg（turbo 伪彩）
    if "depth" in tasks:
        depth_dir = out_dir / "depth"
        depth_viz = out_dir / "depth_viz"
        depth_viz.mkdir(parents=True, exist_ok=True)
        files = sorted(depth_dir.glob("*.png")) if depth_dir.is_dir() else []

        def one_depth(p: Path) -> tuple[bool, str | None]:
            try:
                raw = imread_unchanged(p)
                if raw is None:
                    raise IOError(f"cannot read depth PNG: {p}")
                if raw.ndim == 3:
                    raw = raw[:, :, 0]
                if raw.dtype != np.uint16:
                    raise ValueError(f"expected uint16 depth PNG, got {raw.dtype}")
                _write_image_jpg(
                    depth_viz / (p.stem + ".jpg"),
                    pseudocolor_u16(_preview_u16(raw)),
                )
                return True, None
            except Exception as exc:  # noqa: BLE001 - skip corrupt file, keep going
                return False, f"depth viz skipped {p.name}: {exc}"

        counts["depth"] = summarize(run_map(one_depth, capped(files)))

    # v2: annotations come from SQLite; legacy jsonl dirs use annotations.json
    coco_path = out_dir / "annotations.json"
    viz_kinds = [k for k in ("semantic", "detect") if k in tasks]
    if not viz_kinds:
        return counts
    store = None
    if getattr(cfg, "storage", "sqlite") == "sqlite":
        store = open_read_store(out_dir)
    if store is None and not coco_path.exists():
        console.print(
            f"[yellow]viz: skipped semantic/detect (state.sqlite3 / "
            f"{coco_path.name} not found) - run the detect task first[/]"
        )
        return counts

    semantic_dir = out_dir / "semantic_viz"
    detect_dir = out_dir / "detect_viz"
    if "semantic" in viz_kinds:
        semantic_dir.mkdir(parents=True, exist_ok=True)
    if "detect" in viz_kinds:
        detect_dir.mkdir(parents=True, exist_ok=True)

    def make_renderers(cats: dict, initial_max_cid: int = 0):
        class_ids = {name: cid for cid, name in cats.items()}
        palette_state = [_semantic_palette(max(int(initial_max_cid), 0) + 1)]

        def ensure_cid(cid: int) -> None:
            if cid >= len(palette_state[0]):
                palette_state[0] = _semantic_palette(cid + 1)

        def scale_seg(seg: list, sx: float, sy: float) -> list:
            scaled = []
            for poly in seg:
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                if not pts.size:
                    continue
                out = pts.copy()
                out[:, 0] *= sx
                out[:, 1] *= sy
                scaled.append(np.rint(out).astype(np.int32))
            return scaled

        def one_semantic(im: dict[str, Any], anns: list[dict]) -> tuple[bool, str | None]:
            try:
                h, w = im.get("height", 0), im.get("width", 0)
                if h <= 0 or w <= 0:
                    return False, None
                size = _preview_size(h, w)
                poly_only = all(
                    isinstance(a.get("segmentation"), list)
                    and bool(a.get("segmentation"))
                    for a in anns
                )
                if size is not None and poly_only:
                    # Preview path: rasterize polygons directly at thumbnail
                    # resolution instead of building full-res canvas + color.
                    pw, ph = size
                    canvas = np.zeros((ph, pw), dtype=np.uint8)
                    sx, sy = pw / float(w), ph / float(h)
                    for ann in anns:
                        cid = ann.get("category_id", 0)
                        ensure_cid(cid)
                        if not (0 <= cid < len(palette_state[0])):
                            continue
                        scaled = scale_seg(ann["segmentation"], sx, sy)
                        if scaled:
                            cv2.fillPoly(canvas, scaled, int(cid))
                    palette = palette_state[0]
                    color = palette[np.clip(canvas, 0, len(palette) - 1)]
                else:
                    canvas = np.zeros((h, w), dtype=np.uint8)
                    for ann in anns:
                        cid = ann.get("category_id", 0)
                        ensure_cid(cid)
                        if not (0 <= cid < len(palette_state[0])):
                            continue
                        seg = ann.get("segmentation")
                        if isinstance(seg, list) and seg:
                            # Rasterize polygons straight into the class canvas:
                            # avoids a full-resolution mask allocation per object.
                            for poly in seg:
                                pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                                if pts.size:
                                    cv2.fillPoly(canvas, [pts], int(cid))
                            continue
                        mask = _seg_to_mask(seg, h, w)
                        if mask is None or mask.shape != (h, w):
                            continue
                        canvas[mask] = cid
                    palette = palette_state[0]
                    color = palette[np.clip(canvas, 0, len(palette) - 1)]
                    color = _preview(color)
                src = resolve_image_path(image_dir, im.get("file_name", ""))
                if src is None:
                    return False, f"semantic viz skipped {im.get('file_name')}: unsafe path"
                stem = output_stem(src, image_dir)
                _write_image_jpg(
                    semantic_dir / (stem + ".jpg"), color
                )
                return True, None
            except Exception as exc:  # noqa: BLE001
                return False, f"semantic viz skipped {im.get('file_name')}: {exc}"

        def one_detect(im: dict[str, Any], anns: list[dict]) -> tuple[bool, str | None]:
            src = resolve_image_path(image_dir, im.get("file_name", ""))
            if src is None:
                return False, f"detect: unsafe source path {im.get('file_name')}, skipped"
            if not src.exists():
                return False, f"detect: source image missing {im['file_name']}, skipped"
            try:
                h, w = im.get("height", 0), im.get("width", 0)
                size = _preview_size(h, w) if h > 0 and w > 0 else None
                poly_only = all(
                    isinstance(a.get("segmentation"), list)
                    and bool(a.get("segmentation"))
                    for a in anns
                )
                preview_bgr = None
                if size is not None and poly_only and h > 0 and w > 0:
                    preview_bgr = _read_image_bgr_preview(src, w, h, size)
                if preview_bgr is not None:
                    # Decoded directly at thumbnail size via reduced JPEG scan.
                    pw, ph = size
                    sx, sy = pw / float(w), ph / float(h)
                    dets: list[Detection] = []
                    for ann in anns:
                        seg = scale_seg(ann["segmentation"], sx, sy)
                        packed = _polygon_seg_to_roi_mask(seg, ph, pw)
                        if packed is None:
                            continue
                        mask, mask_bbox = packed
                        bx = ann.get("bbox", [0, 0, 0, 0])
                        cat = cats.get(ann["category_id"], "?")
                        dets.append(Detection(
                            label=cat, score=float(ann.get("score", 1.0)),
                            box=(float(bx[0]) * sx, float(bx[1]) * sy,
                                 float(bx[0] + bx[2]) * sx,
                                 float(bx[1] + bx[3]) * sy),
                            mask=mask, mask_bbox=mask_bbox,
                        ))
                    vis = draw_detections(
                        preview_bgr, dets, class_ids=class_ids,
                    )
                else:
                    image_bgr = _read_image_bgr(src)
                    if h <= 0 or w <= 0:
                        h, w = image_bgr.shape[:2]
                        size = _preview_size(h, w)
                    fast_preview = (
                        size is not None and poly_only
                        and image_bgr.shape[:2] == (h, w)
                    )
                    if fast_preview:
                        pw, ph = size
                        sx, sy = pw / float(w), ph / float(h)
                        dets = []
                        for ann in anns:
                            seg = scale_seg(ann["segmentation"], sx, sy)
                            packed = _polygon_seg_to_roi_mask(seg, ph, pw)
                            if packed is None:
                                continue
                            mask, mask_bbox = packed
                            bx = ann.get("bbox", [0, 0, 0, 0])
                            cat = cats.get(ann["category_id"], "?")
                            dets.append(Detection(
                                label=cat, score=float(ann.get("score", 1.0)),
                                box=(float(bx[0]) * sx, float(bx[1]) * sy,
                                     float(bx[0] + bx[2]) * sx,
                                     float(bx[1] + bx[3]) * sy),
                                mask=mask, mask_bbox=mask_bbox,
                            ))
                        vis = draw_detections(
                            _preview(image_bgr), dets, class_ids=class_ids,
                        )
                    else:
                        dets = []
                        for ann in anns:
                            seg = ann.get("segmentation")
                            mask_bbox = None
                            if isinstance(seg, list) and seg:
                                packed = _polygon_seg_to_roi_mask(seg, h, w)
                                if packed is None:
                                    continue
                                mask, mask_bbox = packed
                            else:
                                mask = _seg_to_mask(seg, h, w)
                                if mask is None or mask.shape != (h, w):
                                    continue
                            bx = ann.get("bbox", [0, 0, 0, 0])
                            cat = cats.get(ann["category_id"], "?")
                            dets.append(Detection(
                                label=cat, score=float(ann.get("score", 1.0)),
                                box=(float(bx[0]), float(bx[1]),
                                     float(bx[0] + bx[2]), float(bx[1] + bx[3])),
                                mask=mask, mask_bbox=mask_bbox,
                            ))
                        if dets:
                            crop_detection_masks(dets, h, w)
                        vis = _preview(draw_detections(
                            image_bgr, dets, class_ids=class_ids,
                        ))
                stem = output_stem(src, image_dir)
                _write_image_jpg(
                    detect_dir / (stem + ".jpg"), vis
                )
                return True, None
            except Exception as exc:  # noqa: BLE001
                return False, f"detect viz skipped {im.get('file_name')}: {exc}"

        def render(im: dict[str, Any], anns: list[dict]) -> dict[str, tuple[bool, str | None]]:
            if skip_empty and not anns:
                return {}
            out: dict[str, tuple[bool, str | None]] = {}
            if "semantic" in viz_kinds:
                out["semantic"] = one_semantic(im, anns)
            if "detect" in viz_kinds:
                out["detect"] = one_detect(im, anns)
            return out

        return render

    def accumulate(results: list[dict[str, tuple[bool, str | None]]]) -> None:
        for kind in viz_kinds:
            kind_results = [r[kind] for r in results if kind in r]
            counts[kind] += summarize(kind_results)

    def check_sources_viz(image_list: list[Any], action: str) -> None:
        sources = []
        for im in image_list:
            if not isinstance(im, dict):
                continue
            src = resolve_image_path(image_dir, im.get("file_name", ""))
            if src is not None:
                sources.append(src)
        raise_on_output_collisions(sources, image_dir, action=action)

    def full_load_run() -> None:
        coco = coco_load(coco_path)
        wanted = capped(coco.get("images", []))
        check_sources_viz(wanted, "rendering visualizations")
        cats = {
            c["id"]: c["name"] for c in coco.get("categories", [])
            if isinstance(c, dict)
        }
        max_cid = max(
            list(cats) + [
                a.get("category_id", 0)
                for a in coco.get("annotations", []) if isinstance(a, dict)
            ],
            default=0,
        )
        render = make_renderers(cats, int(max_cid))
        anns_by_img: dict[int, list[dict]] = {}
        for ann in coco.get("annotations", []):
            if isinstance(ann, dict):
                anns_by_img.setdefault(ann.get("image_id"), []).append(ann)
        results = run_map(
            lambda im: render(im, anns_by_img.get(im.get("id"), [])), wanted
        )
        accumulate(results)

    if store is not None:
        try:
            cats = {
                c["id"]: c["name"] for c in store.get_categories()
                if isinstance(c, dict)
            }
            if not cats:
                cats = {
                    i + 1: name
                    for i, name in enumerate(cfg.detect.classes)
                }
            rows = store.list_annotation_images()
            if limit is not None:
                rows = rows[:max(0, int(limit))]
            images = [
                {"id": idx + 1, "file_name": name, "width": w, "height": h}
                for idx, (name, w, h) in enumerate(rows)
            ]
            check_sources_viz(images, "rendering visualizations")
            render = make_renderers(cats, max(list(cats), default=0))
            by_name = {im["file_name"]: im for im in images}
            done_names: set[str] = set()
            render_pool = (
                ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
            )
            pending_futs: list[Any] = []

            def submit(im: dict[str, Any], anns: list[dict]) -> None:
                if render_pool is None:
                    accumulate([render(im, anns)])
                else:
                    pending_futs.append(render_pool.submit(render, im, anns))
                    if len(pending_futs) >= workers * 2:
                        accumulate([pending_futs.pop(0).result()])

            try:
                for name, frag in store.iter_annotations():
                    im = by_name.get(name)
                    if im is None:
                        continue
                    anns = frag.get("annotations", []) if isinstance(frag, dict) else []
                    if not isinstance(anns, list):
                        anns = []
                    done_names.add(name)
                    submit(im, anns)
                for im in images:
                    if im["file_name"] in done_names:
                        continue
                    submit(im, [])
                while pending_futs:
                    accumulate([pending_futs.pop(0).result()])
            finally:
                if render_pool is not None:
                    render_pool.shutdown(wait=True)
        finally:
            store.release()
        return counts

    header = coco_header_streamable(coco_path)
    if header is None:
        full_load_run()
        return counts
    categories, images = header
    cats = {
        c["id"]: c["name"] for c in categories if isinstance(c, dict)
    }
    max_cid = max(list(cats), default=0)
    render = make_renderers(cats, max_cid)
    wanted = [im for im in capped(images) if isinstance(im, dict)]
    check_sources_viz(wanted, "rendering visualizations")
    wanted_by_id = {im.get("id"): im for im in wanted}
    done: set = set()
    try:
        if wanted:
            render_pool = (
                ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
            )
            pending: list[Any] = []

            def submit(im: dict[str, Any], anns: list[dict]) -> None:
                if render_pool is None:
                    results = [render(im, anns)]
                    accumulate(results)
                else:
                    pending.append(render_pool.submit(render, im, anns))
                    if len(pending) >= workers * 2:
                        accumulate([pending.pop(0).result()])

            try:
                for iid, anns in iter_coco_annotation_groups(coco_path):
                    im = wanted_by_id.get(iid)
                    if im is None:
                        continue
                    done.add(iid)
                    submit(im, anns)
                for im in wanted:
                    if im.get("id") in done:
                        continue
                    submit(im, [])
                while pending:
                    accumulate([pending.pop(0).result()])
            finally:
                if render_pool is not None:
                    render_pool.shutdown(wait=True)
        return counts
    except ValueError:
        for kind in viz_kinds:
            counts[kind] = 0
        full_load_run()
        return counts


# ---------------------------------------------------------------------------
# detect phase: pipelined (prefetch decode | per-image inference | async writes)
# ---------------------------------------------------------------------------


def make_detect_writer(
    cfg: RunConfig, prompts_by_class: list[tuple[str, str]],
    class_ids: dict[str, int],
    conf_by_class: dict[str, float] | None = None,
) -> Callable[[Path, np.ndarray | tuple[int, int], list[Detection]], dict[str, Any]]:
    """fn(image_path, rgb_or_size, dets) -> fragment for the COCO store.

    Accepts either the full RGB image (kept for direct callers/tests) or an
    ``(h, w)`` tuple; the pipeline passes only the size so write futures do
    not retain multi-megabyte decoded images.

    Returns a COCO fragment (image entry + polygon/RLE annotations, standard
    fields only). dets arrive labeled with their SAM3 prompt; the prompt ->
    ontology class mapping (from prompts_by_class) is applied here — single
    mapping point. ``conf_by_class`` maps every class to its *effective*
    threshold (per-class override, falling back to the global ``conf_thres``);
    the phase passes the engine only the floor across classes so no class is
    cut early. 可视化（detect_viz / semantic_viz）不在此处生成，统一由
    ``assistlabel viz`` 按需产出。
    """
    prompt_to_class = {p: c for c, p in prompts_by_class}
    conf_by_class = conf_by_class or {}

    def write(
        image_path: Path, rgb: np.ndarray | tuple[int, int], dets: list[Detection],
        depth_m: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if isinstance(rgb, tuple):
            h, w = int(rgb[0]), int(rgb[1])
        else:
            h, w = rgb.shape[:2]

        # dets arrive labeled with their SAM3 prompt -> map to ontology class,
        # then apply the per-class effective threshold (override or global)
        for det in dets:
            det.label = prompt_to_class.get(det.label, det.label)
        dets = [
            d for d in dets
            if d.score >= conf_by_class.get(d.label, cfg.detect.conf_thres)
        ]

        # optional depth-annotation fusion: annotate each surviving instance
        # with mask depth statistics. Image-centric fused workers pass the
        # in-memory depth map directly (avoiding a full-resolution PNG reread);
        # the phased path falls back to the aligned depth PNG on disk.
        if cfg.detect.fuse_depth and dets:
            depth_to_use = None
            if depth_m is not None:
                try:
                    d = np.asarray(depth_m, dtype=np.float32)
                    if d.shape != (h, w):
                        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
                    # Match the phased path exactly: depth PNG stores uint16
                    # millimetres (invalid -> 0, clipped to 65535) and detect
                    # reads the quantized map back.
                    depth_to_use = dequantize_uint16_to_m(
                        quantize_m_to_uint16(d, inplace=False)
                    )
                except Exception:  # noqa: BLE001 - corrupt depth must not fail detect
                    depth_to_use = None
            else:
                paths = out_paths(
                    cfg.dataset.out_dir, image_path, cfg.dataset.image_dir
                )
                depth_png = paths["depth_png"]
                if depth_png.exists():
                    try:
                        depth_to_use = read_depth_png(depth_png)
                    except Exception:  # noqa: BLE001
                        depth_to_use = None
            if depth_to_use is not None:
                try:
                    if depth_to_use.shape == (h, w):
                        annotate_detections_with_depth(dets, depth_to_use)
                except Exception:  # noqa: BLE001 - missing/corrupt depth must not fail detect
                    pass

        anns: list[dict] = []
        for det in sorted(dets, key=lambda d: class_ids.get(d.label, 10_000)):
            if det.mask is None:
                continue
            mask = np.asarray(det.mask)
            if mask.dtype != np.bool_:
                mask = mask > 0
            cid = class_ids.get(det.label)
            if cid is None:
                continue
            mask_bbox = getattr(det, "mask_bbox", None)
            if mask_bbox is not None:
                bx0, by0, bx1, by1 = (int(v) for v in mask_bbox)
                if bx1 <= bx0 or by1 <= by0:
                    continue
                if not (
                    0 <= bx0 and bx1 <= w and 0 <= by0 and by1 <= h
                    and mask.shape == (by1 - by0, bx1 - bx0)
                ):
                    # Inconsistent ROI metadata: treat mask as full-frame.
                    mask_bbox = None
                # RLE uses ROI offsets directly in rle_encode_roi below; no
                # need to rebuild a full-resolution bool mask.
            # bbox is derived from the contour/RLE conversion itself instead
            # of two extra full-resolution row/column projection scans.
            if cfg.detect.seg_format == "rle":
                try:
                    if mask_bbox is not None:
                        segmentation = rle_encode_roi(mask, mask_bbox, h, w)
                    else:
                        segmentation = rle_encode(mask)
                except ValueError:
                    full = np.zeros((h, w), dtype=bool)
                    if mask_bbox is not None:
                        bx0, by0, bx1, by1 = (int(v) for v in mask_bbox)
                        full[by0:by1, bx0:bx1] = mask
                    else:
                        full[:] = mask
                    segmentation = rle_encode(full)
                bbox = rle_bbox(segmentation)
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue
                area: float = rle_area(segmentation)
            else:
                offset = (
                    (mask_bbox[0], mask_bbox[1])
                    if mask_bbox is not None else (0, 0)
                )
                segmentation, poly_area, bbox = (
                    mask_to_coco_segmentation_with_bbox(
                        mask, epsilon_ratio=cfg.detect.polygon_simplify,
                        offset=offset,
                    )
                )
                if bbox is None:
                    continue
                area = round(poly_area, 1)

            ann = {
                "category_id": cid,
                "segmentation": segmentation,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
                "score": round(float(det.score), 4),
            }
            for key in ("depth_median_m", "depth_min_m", "depth_max_m",
                        "depth_valid_ratio"):
                if key in det.extra:
                    ann[key] = det.extra[key]
            if "valid_ratio" in det.extra:
                ann["depth_valid_ratio"] = det.extra["valid_ratio"]
            anns.append(ann)

        return {
            "image": {"file_name": relative_image_name(image_path, cfg.dataset.image_dir),
                      "width": w, "height": h},
            "annotations": anns,
        }

    return write


def _write_classes_txt(cfg: RunConfig) -> None:
    """Write classes.txt (class index -> name, matching COCO category_id).

    Uses an atomic temp-file replace: dynamic multi-GPU workers initialize
    concurrently and must not observe a half-written class list.
    """
    classes_txt = Path(cfg.dataset.out_dir) / "classes.txt"
    classes_txt.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(
        classes_txt, "w", encoding="utf-8",
        prefix=".classes_", suffix=".txt",
    ) as f:
        f.write("\n".join(name for name in cfg.detect.classes) + "\n")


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
    journal_path: Path,
    ontology_hash: str,
    drop_stale: bool,
    ontology_order_hash: str | None = None,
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
        # be mixed with the new ontology either. Fragments that predate
        # ontology_order_hash keep the legacy order-insensitive check.
        same_ont = frag.get("ontology_hash") == ontology_hash
        stored_order = frag.get("ontology_order_hash")
        same_order = (
            ontology_order_hash is None
            or stored_order is None
            or stored_order == ontology_order_hash
        )
        if same_ont and same_order:
            kept[name] = frag
        else:
            dropped.add(name)
    return kept, dropped


def _build_journal_fragment(
    fragment: dict[str, Any], ontology_hash: str, ontology_order_hash: str
) -> dict[str, Any]:
    """Order journal metadata before the bulky annotations array."""
    stored: dict[str, Any] = {"image": fragment.get("image") or {}}
    for key, value in fragment.items():
        if key not in ("image", "annotations"):
            stored[key] = value
    stored["ontology_hash"] = ontology_hash
    stored["ontology_order_hash"] = ontology_order_hash
    stored["annotations"] = fragment.get("annotations", [])
    return stored


def _detect_write_worker(
    write: Callable[..., dict[str, Any]], manifest: Manifest, ontology_hash: str,
    ontology_order_hash: str, image_path: Path, image_size: tuple[int, int],
    dets: list[Detection], depth_m: np.ndarray | None = None,
) -> tuple[str, bool, str | None, dict[str, Any] | None, bytes | None, int | None]:
    """Runs inside the write pool: encodes the COCO fragment + JSON line.

    JSON serialization runs here in the write pool (overlapping GPU inference)
    instead of on the single ingest thread; ingest only appends pre-encoded
    bytes, fsyncs, and updates the lazy index/manifest. Only the ``(h, w)``
    size is passed so queued futures do not pin decoded RGB images.
    """
    try:
        fragment = (
            write(image_path, image_size, dets, depth_m)
            if depth_m is not None else write(image_path, image_size, dets)
        )
        if not fragment:
            return str(image_path), True, None, None, None, None
        stored = _build_journal_fragment(
            fragment, ontology_hash, ontology_order_hash
        )
        raw = fragment_line_bytes(stored)
        if hasattr(manifest, "record_detect_batch"):
            # SQLite mode: compress in the write pool (parallel workers) so
            # the single ingest thread only serializes DB transactions.
            payload, encoding = encode_annotation_payload(raw.rstrip(b"\r\n"))
            return str(image_path), True, None, stored, payload, encoding
        return str(image_path), True, None, stored, raw, None
    except Exception as exc:  # noqa: BLE001
        manifest.mark(str(image_path), "detect", STATUS_FAILED, error=str(exc))
        return str(image_path), False, str(exc), None, None, None


def _coco_images_covered(
    coco_path: Path, fragments: Any, stale_names: set[str]
) -> bool:
    """True when the journal can regenerate every image in an existing
    annotations.json (so streaming from fragments is lossless and avoids a
    full in-memory COCO load + merge on resume)."""
    header = coco_header_streamable(coco_path)
    if header is None:
        return False
    _categories, images = header
    for image in images:
        if not isinstance(image, dict):
            continue
        name = image.get("file_name")
        if name and name not in fragments and name not in stale_names:
            return False
    return True


def _load_coco_or_recover(coco_path: Path) -> dict[str, Any]:
    """Load annotations.json; back up an unreadable file and start empty.

    The append-only journal can rebuild everything that was persisted, so a
    truncated/corrupt COCO aggregate must not block a resumed run.
    """
    try:
        return coco_load(coco_path)
    except (json.JSONDecodeError, OSError) as exc:
        backup = coco_path.with_name(coco_path.name + ".corrupt")
        try:
            if coco_path.exists():
                os.replace(coco_path, backup)
            console.print(
                f"[yellow]detect: {coco_path.name} unreadable ({exc}); "
                f"moved to {backup.name}, rebuilding from journal[/]"
            )
        except OSError:
            console.print(f"[yellow]detect: {coco_path.name} unreadable ({exc}); ignoring[/]")
        return {"images": [], "annotations": [], "categories": []}


def _is_cuda_device(device: Any) -> bool:
    return str(device or "").strip().lower().startswith("cuda")


def _device_memory_gb(engine: BaseEngine) -> float | None:
    torch = getattr(engine, "_torch", None)
    if not _is_cuda_device(getattr(engine, "device", "")) or torch is None:
        return None
    try:
        props = torch.cuda.get_device_properties(engine.device)
        return float(props.total_memory) / (1024 ** 3)
    except Exception:  # noqa: BLE001 - CPU/mock engines or missing CUDA
        return None


def _can_preload_detect(engine: BaseEngine, min_free_gb: float = 8.0) -> bool:
    """Whether loading SAM3 in the background during depth is safe.

    Uses the live free-VRAM figure (not just total capacity): a 20GB card
    running a large depth batch/process_res could otherwise OOM when the
    preload thread allocates ~3.4GB of SAM3 weights concurrently.
    """
    total_gb = _device_memory_gb(engine)
    if total_gb is None or total_gb < 20.0:
        return False
    torch = getattr(engine, "_torch", None)
    if torch is None:
        return True  # unit tests / mock engines without a torch handle
    try:
        free, _total = torch.cuda.mem_get_info(engine.device)
        return float(free) / (1024 ** 3) >= min_free_gb
    except Exception:  # noqa: BLE001
        return total_gb >= 20.0


def _auto_image_batch(cfg: RunConfig, engine: BaseEngine) -> int:
    """Explicit ``detect.image_batch`` or a conservative VRAM-based default.

    Uses currently-available (free) VRAM when the runtime exposes it, so a
    second resident model (``parallel_tasks``) or other process memory lowers
    the batch instead of causing repeated OOM fallbacks. Measured on A100:
    image_batch 16 vs 8 only ~2% faster for 2 prompts and no gain for 8
    prompts while raising peak VRAM by ~4-6GB; 8 remains the >=40GB default.
    """
    if cfg.detect.image_batch is not None:
        return max(1, int(cfg.detect.image_batch))
    mem_gb = _available_vram_gb(engine)
    if mem_gb is None:
        return 1
    if mem_gb >= 40:
        return 8
    if mem_gb >= 20:
        return 4
    if mem_gb >= 12:
        return 2
    return 1


def _device_free_memory_gb(engine: BaseEngine) -> float | None:
    torch = getattr(engine, "_torch", None)
    if not _is_cuda_device(getattr(engine, "device", "")) or torch is None:
        return None
    try:
        free, _total = torch.cuda.mem_get_info(engine.device)
        return float(free) / (1024 ** 3)
    except Exception:  # noqa: BLE001 - CPU/mock engines or missing CUDA
        return None


def _available_vram_gb(engine: BaseEngine) -> float | None:
    """Live free VRAM when available; falls back to total for mocks/old APIs."""
    free = _device_free_memory_gb(engine)
    if free is not None:
        return free
    return _device_memory_gb(engine)


def _parallel_memory_decision(
    depth_total_gb: float,
    depth_free_gb: float,
    detect_total_gb: float,
    detect_free_gb: float,
    *,
    same_device: bool,
) -> bool:
    """Memory policy for ``parallel_tasks: auto``."""
    if same_device:
        return depth_total_gb >= 24.0 and depth_free_gb >= 16.0
    return (
        depth_total_gb >= 12.0 and depth_free_gb >= 8.0
        and detect_total_gb >= 12.0 and detect_free_gb >= 8.0
    )


def _cuda_device_index(device: Any, torch: Any) -> int | None:
    s = str(device or "").strip().lower()
    if not s.startswith("cuda"):
        return None
    if ":" in s:
        try:
            idx = int(s.split(":", 1)[1])
        except ValueError:
            return None
        try:
            if idx < 0 or idx >= int(torch.cuda.device_count()):
                return None
        except Exception:  # noqa: BLE001 - mocks without device_count
            pass
        return idx
    try:
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return 0


def _auto_parallel_allowed(
    cfg: RunConfig, tasks: list[str], pending_by_task: dict[str, list[Path]]
) -> bool:
    """Decide whether ``parallel_tasks: auto`` should enable concurrency.

    Requires both tasks with pending work, no depth fusion, CUDA devices for
    both engines, and enough memory (same device: >=24GB total & >=16GB free;
    separate devices: >=12GB total & >=8GB free each).
    """
    if not (
        len(tasks) == 2 and set(tasks) == {"depth", "detect"}
        and not cfg.detect.fuse_depth
        and all(pending_by_task.get(t) for t in ("depth", "detect"))
    ):
        return False
    # Avoid importing torch on CPU-only/mock configs (import has noticeable
    # startup cost in tests and non-GPU environments).
    if not (
        _is_cuda_device(cfg.depth.device)
        and _is_cuda_device(cfg.detect.device)
    ):
        return False
    try:
        import torch
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is None or not cuda.is_available():
            return False
        d_idx = _cuda_device_index(cfg.depth.device, torch)
        c_idx = _cuda_device_index(cfg.detect.device, torch)
        if d_idx is None or c_idx is None:
            return False

        def info(idx: int) -> tuple[float, float]:
            props = cuda.get_device_properties(idx)
            total = float(props.total_memory) / (1024 ** 3)
            try:
                free, _total = cuda.mem_get_info(idx)
                free_gb = float(free) / (1024 ** 3)
            except Exception:  # noqa: BLE001
                free_gb = total
            return total, free_gb

        dt, df = info(d_idx)
        if d_idx == c_idx:
            return _parallel_memory_decision(
                dt, df, dt, df, same_device=True
            )
        ct, cf = info(c_idx)
        return _parallel_memory_decision(
            dt, df, ct, cf, same_device=False
        )
    except Exception:  # noqa: BLE001 - no usable CUDA runtime
        return False


def _stream_overlap_env_setting() -> bool | None:
    """Explicit ASSISTLABEL_STREAM_OVERLAP override (None when unset/empty)."""
    from .engines.sam3 import _stream_overlap_env_setting as _env_setting

    return _env_setting()


def _auto_detect_batching(
    cfg: RunConfig, engine: BaseEngine, n_prompts: int
) -> None:
    """Apply VRAM-aware prompt/decode batch defaults when not configured.

    Larger prompt batches reduce SAM3 decoder launch/under-utilization
    overhead on high-VRAM GPUs; explicit ``detect.prompt_batch`` always wins.
    Decode batch defaults to 16, but raises to 32/64 when plenty of free VRAM
    remains after model load (>=25/45GB): measured ~4% speedup on an 80GB
    card at the cost of ~8GB extra peak decoder memory. Explicit
    ``detect.decode_batch`` always wins and OOM still halves batches.
    """
    if not isinstance(getattr(engine, "params", None), dict):
        return
    mem_gb = _available_vram_gb(engine)
    if mem_gb is None:
        return
    if cfg.detect.prompt_batch is None and mem_gb >= 24:
        cap = 22 if mem_gb >= 40 else 16
        engine.params["prompt_batch"] = max(1, min(n_prompts, cap))
    free_gb = _device_free_memory_gb(engine)
    if engine.params.get("decode_batch") is None:
        if free_gb is not None and free_gb >= 45.0:
            engine.params["decode_batch"] = 64
        elif free_gb is not None and free_gb >= 25.0:
            engine.params["decode_batch"] = 32
        else:
            engine.params["decode_batch"] = 16
    # Stream overlap keeps decoder outputs for one extra group (~1-2GB): enable
    # automatically only when ample VRAM remains; explicit config/env wins.
    if cfg.detect.stream_overlap is not None:
        engine.params["stream_overlap"] = bool(cfg.detect.stream_overlap)
    else:
        env_overlap = _stream_overlap_env_setting()
        if env_overlap is not None:
            engine.params["stream_overlap"] = env_overlap
        else:
            engine.params["stream_overlap"] = bool(
                free_gb is not None and free_gb >= 20.0
            )


class _DetectInference:
    """Detect inference unit: prompt setup + OOM fallback policy."""

    def __init__(
        self,
        cfg: RunConfig,
        engine: BaseEngine,
        prompt_texts: list[str],
        conf_floor: float,
    ):
        self.cfg = cfg
        self.engine = engine
        self.prompt_texts = prompt_texts
        self.conf_floor = conf_floor
        params = getattr(engine, "params", None)
        if isinstance(params, dict) and cfg.detect.decode_batch is not None:
            params["decode_batch"] = max(1, int(cfg.detect.decode_batch))
        _auto_detect_batching(cfg, engine, len(prompt_texts))
        self.runtime_image_batch = _auto_image_batch(cfg, engine)
        self.fallback_warned = False
        self.batch_warned = False

    def _infer_kwargs(self) -> dict[str, Any]:
        return {
            "prompts": self.prompt_texts,
            "conf_thres": self.conf_floor,
            "max_objects_per_prompt": self.cfg.detect.max_objects_per_prompt,
            "nms_iou": self.cfg.detect.nms_iou,
        }

    def infer_image(
        self, rgb: np.ndarray
    ) -> tuple[list[Detection] | None, str | None]:
        """All prompts for one image in a single engine call, so the SAM3
        vision encoding is computed once and reused across prompts."""
        kwargs = self._infer_kwargs()
        try:
            dets = self.engine.infer(rgb, **kwargs)
            return dets, None
        except Exception as exc:  # batch-level failure (OOM): degrade
            if _is_fatal_cuda_error(exc):
                raise
            # Remember a smaller prompt_batch for the rest of the run; otherwise
            # every subsequent image pays the same failing batched decode first.
            params = getattr(self.engine, "params", None)
            cur_batch = params.get("prompt_batch") if isinstance(params, dict) else None
            retried_batch = None
            if isinstance(cur_batch, int) and cur_batch > 1:
                retried_batch = max(1, cur_batch // 2)
                params["prompt_batch"] = retried_batch
            if not self.fallback_warned:
                self.fallback_warned = True
                shown_batch = (
                    params.get("prompt_batch", 1) if isinstance(params, dict) else 1
                )
                console.print(
                    f"[yellow]detect: batched decode failed ({exc}); "
                    f"halving prompt_batch to {shown_batch} and retrying "
                    f"(per-prompt fallback if needed)[/]"
                )
            if retried_batch is not None:
                try:
                    dets = self.engine.infer(rgb, **kwargs)
                    return dets, None
                except Exception as exc_retry:  # noqa: BLE001
                    if _is_fatal_cuda_error(exc_retry):
                        raise
            if hasattr(self.engine, "infer_fallback"):
                # shares one vision encoding across all per-prompt retries
                dets, errors = self.engine.infer_fallback(rgb, **kwargs)
                if errors:
                    return None, "; ".join(errors)
                return dets, None
            dets, errors = [], []
            for text in self.prompt_texts:
                try:
                    dets.extend(self.engine.infer(rgb, prompts=[text],
                                                  **{k: v for k, v in kwargs.items()
                                                     if k != "prompts"}))
                except Exception as exc2:  # noqa: BLE001
                    if _is_fatal_cuda_error(exc2):
                        raise
                    errors.append(str(exc2))
            if errors:
                return None, "; ".join(errors)
            return dets, None

    def can_prefetch(self) -> bool:
        return (
            hasattr(self.engine, "prepare_images")
            and hasattr(self.engine, "infer_many_prepared")
        )

    @staticmethod
    def _payload_size(payload: Any) -> tuple[int, int]:
        """Image (h, w) from either a decoded RGB array or a shape tuple."""
        if isinstance(payload, tuple):
            return int(payload[0]), int(payload[1])
        return int(payload.shape[0]), int(payload.shape[1])

    def _reload_rgbs(
        self, items: list
    ) -> list[tuple[np.ndarray | None, str | None]]:
        """Materialize RGB for prepared batches whose RGB buffers were dropped.

        Prepared items keep only ``(h, w)`` sizes so queued batches do not pin
        multi-megabyte decoded images; rare fallback paths re-read the source.
        """
        out: list[tuple[np.ndarray | None, str | None]] = []
        for path, payload, _digest in items:
            if not isinstance(payload, tuple):
                out.append((payload, None))
                continue
            try:
                out.append((_read_image_rgb(path), None))
            except Exception as exc:  # noqa: BLE001 - unreadable source
                out.append((None, str(exc)))
        return out

    def _reload_fallback(
        self, items: list
    ) -> list[tuple[list[Detection] | None, str | None]]:
        out: list[tuple[list[Detection] | None, str | None]] = []
        for rgb, err in self._reload_rgbs(items):
            if err is not None:
                out.append((None, err))
            else:
                out.append(self.infer_image(rgb))
        return out

    def _batch_error_fallback(
        self, rgbs: list[np.ndarray], exc: Exception
    ) -> list[tuple[list[Detection] | None, str | None]]:
        if _is_fatal_cuda_error(exc):
            raise exc
        self.runtime_image_batch = max(1, self.runtime_image_batch // 2)
        if not self.batch_warned:
            self.batch_warned = True
            console.print(
                f"[yellow]detect: image batch failed ({exc}); "
                f"halving image_batch to {self.runtime_image_batch} "
                f"and retrying per image[/]"
            )
        return [self.infer_image(rgb) for rgb in rgbs]

    @staticmethod
    def _slice_prepared(prepared: Any, start: int, end: int) -> Any:
        """Slice a prepared batch mapping to ``items[start:end]``.

        SAM3's prepared batches are small dict-like mappings of per-image
        tensors (``pixel_values`` / ``original_sizes``); slicing them lets an
        OOM batch retry smaller sub-batches without re-reading source images.
        Returns None when the mapping cannot be sliced safely.
        """
        items = getattr(prepared, "items", None)
        if not callable(items):
            return None
        try:
            total = int(prepared["pixel_values"].shape[0])
        except Exception:  # noqa: BLE001 - unexpected layout
            return None
        out: dict[str, Any] = {}
        for key, value in items():
            if key in ("pixel_values", "original_sizes"):
                try:
                    sliced = value[start:end]
                except Exception:  # noqa: BLE001
                    return None
                if key == "pixel_values" and int(sliced.shape[0]) != end - start:
                    return None
                out[key] = sliced
                continue
            # Preserve optional per-image fields when their length matches.
            try:
                if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
                    if len(value) == total:
                        out[key] = value[start:end]
                        continue
            except Exception:  # noqa: BLE001
                pass
            out[key] = value
        return out

    def _prepared_error_fallback(
        self, items: list, exc: Exception, prepared: Any = None
    ) -> list[tuple[list[Detection] | None, str | None]]:
        if _is_fatal_cuda_error(exc):
            raise exc
        n = len(items)
        if n > 1 and prepared is not None:
            self.runtime_image_batch = max(
                1, min(self.runtime_image_batch, n // 2)
            )
        else:
            self.runtime_image_batch = max(1, self.runtime_image_batch // 2)
        if not self.batch_warned:
            self.batch_warned = True
            console.print(
                f"[yellow]detect: image batch failed ({exc}); "
                f"halving image_batch to {self.runtime_image_batch} "
                f"and retrying in smaller sub-batches[/]"
            )
        if n > 1 and prepared is not None:
            mid = n // 2
            left_prep = self._slice_prepared(prepared, 0, mid)
            right_prep = self._slice_prepared(prepared, mid, n)
            if left_prep is not None and right_prep is not None:
                left = self.infer_batch_images_prepared(items[:mid], left_prep)
                right = self.infer_batch_images_prepared(items[mid:], right_prep)
                return left + right
        return self._reload_fallback(items)

    def infer_batch_images(
        self, rgbs: list[np.ndarray]
    ) -> list[tuple[list[Detection] | None, str | None]]:
        """Infer up to image_batch images together; fall back per image."""
        if len(rgbs) <= 1 or not hasattr(self.engine, "infer_many"):
            return [self.infer_image(rgb) for rgb in rgbs]
        try:
            dets_list = self.engine.infer_many(rgbs, **self._infer_kwargs())
            return [(dets, None) for dets in dets_list]
        except Exception as exc:  # noqa: BLE001 - e.g. vision batch OOM
            return self._batch_error_fallback(rgbs, exc)

    def infer_batch_images_prepared(
        self, items: list, prepared: Any
    ) -> list[tuple[list[Detection] | None, str | None]]:
        """Use CPU-preprocessed inputs from the prefetch pipeline stage.

        ``items`` are ``(path, payload, digest)`` where ``payload`` is either an
        RGB array (in-line preprocessing fallback) or an ``(h, w)`` tuple
        (prepared path, RGB freed after preprocessing).
        """
        if prepared is None or not hasattr(self.engine, "infer_many_prepared"):
            return self._reload_fallback(items)
        try:
            pv = prepared["pixel_values"]
            if int(pv.shape[0]) != len(items):
                # Unexpected layout: fall back to in-line preprocessing.
                return self._reload_fallback(items)
            dets_list = self.engine.infer_many_prepared(
                prepared, **self._infer_kwargs()
            )
            return [(dets, None) for dets in dets_list]
        except Exception as exc:  # noqa: BLE001 - e.g. vision batch OOM
            return self._prepared_error_fallback(items, exc, prepared)


class _DetectPhase:
    """Detect phase pipeline: prefetch decode -> inference -> journal ingest."""

    def __init__(
        self,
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
        cancel_event: threading.Event | None = None,
        producer: Any | None = None,
        cpu_divisor: float = 1.0,
    ):
        self.cfg = cfg
        self.engine = engine
        self.manifest = manifest
        self.report = report
        self.progress = progress
        self.pid = pid
        self.cancel_event = cancel_event
        self.ontology_hash = ontology_hash
        self.coco_path = coco_path
        self.drop_stale_ontology = drop_stale_ontology
        # Old annotations.json is loaded lazily in _persist_coco only when it
        # actually needs merging (fresh runs/redo stream straight from journal).
        self.coco: dict[str, Any] = {"images": [], "annotations": [], "categories": []}
        self.params_hash = _detect_params_hash(cfg)
        self.order_hash = _ontology_order_hash(cfg)
        self.geometry_hash = _detect_geometry_hash(cfg)

        self.prompts_by_class = [
            (name, prompt) for name, prompt in cfg.detect.class_prompts.items()
        ]
        prompt_texts = [p for _c, p in self.prompts_by_class]
        # fail before touching any image: overlong prompts used to raise a
        # per-image tokenizer error, which marked every single image failed
        if hasattr(engine, "validate_prompts"):
            engine.validate_prompts(prompt_texts)
        if cfg.detect.seg_format == "rle":
            _check_rle_dependency()
        self.class_ids = {name: i + 1 for i, name in enumerate(cfg.detect.classes)}
        # 每类的有效阈值：单独覆盖 or 全局 conf_thres；引擎请求只用全类最低下限
        conf_overrides = cfg.detect.class_conf_overrides
        self.conf_by_class = {
            name: conf_overrides.get(name, cfg.detect.conf_thres)
            for name in cfg.detect.classes
        }
        self.conf_floor = (
            min(self.conf_by_class.values()) if self.conf_by_class
            else cfg.detect.conf_thres
        )
        # categories 是导出的权威定义（ontology 顺序，id 从 1 开始）
        self.coco["categories"] = [
            {"id": i + 1, "name": name, "supercategory": ""}
            for i, name in enumerate(cfg.detect.classes)
        ]
        self.inference = _DetectInference(cfg, engine, prompt_texts, self.conf_floor)
        # Ask engines that support it to return tight ROI masks (with
        # Detection.mask_bbox) directly from postprocessing, avoiding full-res
        # host copies before the write queue.
        if isinstance(getattr(engine, "params", None), dict):
            engine.params["crop_masks"] = True
        # Encode prompts once up front (also applies VRAM-aware prompt_batch)
        # so the first inference batch does not block the prefetch thread on
        # the shared processor lock.
        if hasattr(engine, "prewarm_prompts"):
            try:
                engine.prewarm_prompts(prompt_texts)
            except Exception:  # noqa: BLE001 - lazy path will report real errors
                pass

        _write_classes_txt(cfg)
        self.write = make_detect_writer(
            cfg, self.prompts_by_class, self.class_ids, self.conf_by_class
        )
        self.write_workers = _effective_write_workers(
            cfg.detect, detect=True, cpu_divisor=cpu_divisor
        )
        self.prefetch, self.prefetch_workers = _effective_detect_prefetch(
            cfg.detect, images, cpu_divisor=cpu_divisor
        )
        concurrent = self.write_workers > 1 or self.prefetch_workers > 1
        self._cv2_limited = _acquire_cv2_single_thread() if concurrent else False
        if producer is None:
            self.producer = _DecodeProducer(
                _schedule_detect_images(images),
                self.prefetch, self.prefetch_workers,
                decode_override=_make_gpu_jpeg_decoder(getattr(engine, "device", "")),
                png_backend=getattr(cfg, "png_backend", "auto"),
            )
        else:
            self.producer = producer
        self.q = self.producer.q
        self.sentinel = self.producer.sentinel
        self.write_pool = ThreadPoolExecutor(
            max_workers=self.write_workers
        )
        self.futs: list[Future] = []
        self.max_pending_writes = max(2, self.write_workers * 2)
        # Journal persistence + manifest publishing run on a dedicated thread
        # so the main thread can immediately start the next GPU batch; the
        # semaphore bounds total write results waiting in the ingest queue.
        # Capacity covers one full image batch so a batch-level enqueue can
        # never block waiting for permits it is itself supposed to release.
        self._stats_lock = threading.Lock()
        self.ingest_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="assistlabel-ingest"
        )
        self.ingest_futs: list[tuple[Future, int]] = []
        self.ingest_sem = threading.Semaphore(
            max(self.max_pending_writes, 1, self.inference.runtime_image_batch)
        )
        self.detect_seconds: dict[str, float] = {}
        # populated by the decode producer and consumed at ingest so the main
        # thread never re-opens source images just to compute their hash
        self.source_hashes: dict[str, str | None] = {}
        self.clear_warmup = _warmup_task(progress, "sam3 warmup")
        self.phase_failed = 0
        self._prep_stop = threading.Event()
        self._prep_thread: threading.Thread | None = None
        self._prepared_q: queue.Queue | None = None
        self._prep_sentinel = object()
        # v2: SQLite/WAL canonical annotation store; legacy v1: JSONL journal.
        self.store = manifest if hasattr(manifest, "record_detect_batch") else None
        self.durable = durable_writes_enabled()
        self.journal_path = fragment_store_path(coco_path)
        if self.store is not None:
            self.journal_writer = None
            self.fragments = None
            self.stale_fragment_names = set()
        else:
            # Append-only journal: one flushed line per image, annotations.json
            # is rebuilt once at the end.
            self.journal_writer = FragmentJournalWriter(self.journal_path)
            self.fragments = fragment_store_lazy(
                self.journal_path, ontology_hash=ontology_hash,
                ontology_order_hash=self.order_hash,
                drop_stale=drop_stale_ontology,
            )
            self.stale_fragment_names = self.fragments.stale_names

    def _ingest(self, done: list) -> None:
        """Persist each fragment, then publish ``done``; advance progress."""
        n = 0
        ready: list[
            tuple[str, float | None, str | None, dict | None, bytes | None,
                  str, int, int | None]
        ] = []
        for f in done:
            path, ok, err, stored, raw_line, encoding = f.result()
            sec = self.detect_seconds.pop(path, None)
            digest = self.source_hashes.pop(path, None)
            n += 1
            if not ok:
                with self._stats_lock:
                    self.phase_failed += 1
                    _add_failure(self.report, "detect", path, err)
                continue
            name = ""
            n_objects = 0
            if stored:
                name = stored["image"]["file_name"]
                n_objects = len(stored.get("annotations", []))
            ready.append((
                path, sec, digest, stored, raw_line, name, n_objects, encoding
            ))

        if self.store is not None:
            batch_rows: list[tuple] = []
            direct_marks: list[tuple[str, dict]] = []
            for path, sec, digest, stored, raw_line, name, n_objects, encoding in ready:
                extra = {
                    "n_objects": n_objects,
                    "ontology_hash": self.ontology_hash,
                    "ontology_order_hash": self.order_hash,
                    "detect_params_hash": self.params_hash,
                    "detect_geometry_hash": self.geometry_hash,
                }
                if sec is not None:
                    extra["seconds"] = sec
                if digest:
                    extra["source_image_hash"] = digest
                else:
                    try:
                        extra["source_image_hash"] = file_hash(path)
                    except OSError:
                        pass
                if stored is not None and name:
                    if encoding is not None:
                        batch_rows.append((
                            path, stored, extra, raw_line, encoding
                        ))
                    else:
                        batch_rows.append((path, stored, extra, raw_line))
                else:
                    direct_marks.append((path, extra))
            try:
                self.store.record_detect_batch(batch_rows)
                for path, extra in direct_marks:
                    self.store.mark(path, "detect", STATUS_DONE, **extra)
            except Exception as exc:  # noqa: BLE001 - disk full / SQLite error
                if _is_disk_full_error(exc):
                    raise
                error = f"store write failed: {exc}"
                for path, *_rest in ready:
                    self.store.mark(path, "detect", STATUS_FAILED, error=error)
                    with self._stats_lock:
                        self.phase_failed += 1
                        _add_failure(self.report, "detect", path, error)
                self.progress.advance(self.pid, n)
                self.store.maybe_save(5.0)
                return
            with self._stats_lock:
                self.report.processed += len(ready)
            self.progress.advance(self.pid, n)
            self.store.maybe_save(5.0)
            return

        # Persist all ready fragments in one append + one fsync. The JSON
        # lines were already encoded in the write pool; ingest only performs
        # ordered append + fsync + lazy-index/manifest updates.
        to_append_raw = [item[4] for item in ready if item[4] is not None]
        write_error: str | None = None
        positions: list[tuple[int, int]] | None = None
        if to_append_raw:
            try:
                positions = self.journal_writer.append_many_raw(
                    to_append_raw, durable=self.durable
                )
            except Exception as exc:  # noqa: BLE001 - disk full, etc.
                if _is_disk_full_error(exc):
                    raise
                write_error = f"journal write failed: {exc}"
        pos_iter = iter(positions) if positions is not None else None

        for path, sec, digest, stored, _raw, name, n_objects, _enc in ready:
            if stored is not None:
                if pos_iter is None:
                    error = write_error or "journal write failed"
                    self.manifest.mark(path, "detect", STATUS_FAILED, error=error)
                    with self._stats_lock:
                        self.phase_failed += 1
                        _add_failure(self.report, "detect", path, error)
                    continue
                start, length = next(pos_iter)
                if hasattr(self.fragments, "record_written"):
                    self.fragments.record_written(name, start, length, stored)
                else:
                    self.fragments[name] = stored
            with self._stats_lock:
                self.report.processed += 1
            # done only after the fragment is on disk
            extra = {
                "n_objects": n_objects,
                "ontology_hash": self.ontology_hash,
                "ontology_order_hash": self.order_hash,
                "detect_params_hash": self.params_hash,
                "detect_geometry_hash": self.geometry_hash,
            }
            if sec is not None:
                extra["seconds"] = sec
            if digest:
                extra["source_image_hash"] = digest
            else:
                try:
                    extra["source_image_hash"] = file_hash(path)
                except OSError:
                    pass
            self.manifest.mark(path, "detect", STATUS_DONE, **extra)
        self.progress.advance(self.pid, n)
        self.manifest.maybe_save(5.0)

    def _enqueue_ingest(self, done: list) -> None:
        """Hand write futures to the single background ingest worker."""
        if not done:
            return
        done = list(done)  # caller may clear/reuse its list immediately
        n = len(done)
        for _ in range(n):
            self.ingest_sem.acquire()

        def run_ingest() -> None:
            try:
                self._ingest(done)
            finally:
                for _ in range(n):
                    self.ingest_sem.release()

        try:
            fut = self.ingest_pool.submit(run_ingest)
        except BaseException:
            for _ in range(n):
                self.ingest_sem.release()
            raise
        self.ingest_futs.append((fut, n))

    def _prune_ingest(self) -> None:
        if not self.ingest_futs:
            return
        remaining: list[tuple[Future, int]] = []
        for fut, count in self.ingest_futs:
            if fut.done():
                fut.result()  # preserve disk-full / fatal errors on main thread
            else:
                remaining.append((fut, count))
        self.ingest_futs = remaining

    def _wait_ingest(self) -> None:
        for fut, _count in self.ingest_futs:
            fut.result()
        self.ingest_futs.clear()

    def _drain_finished(self) -> None:
        """Non-blocking: hand completed write results to the ingest thread."""
        self._prune_ingest()
        if not self.futs:
            return
        done = [f for f in self.futs if f.done()]
        for f in done:
            self.futs.remove(f)
        if done:
            self._enqueue_ingest(done)
            self._prune_ingest()

    def _persist_coco(self) -> None:
        """Export canonical annotations (SQLite) or merge journal (legacy)."""
        if self.store is not None:
            if getattr(self.cfg, "compat_exports", False):
                _export_store_detect(
                    self.cfg, self.store,
                    drop_stale_ontology=self.drop_stale_ontology,
                )
            return
        self.journal_writer.close()
        if not self.drop_stale_ontology and self.coco_path.exists():
            if not _coco_images_covered(
                self.coco_path, self.fragments, self.stale_fragment_names
            ):
                try:
                    coco_merge_fragments_streamed(
                        self.coco_path, self.fragments,
                        self.coco["categories"],
                        drop_names=self.stale_fragment_names,
                    )
                    if getattr(self.fragments, "needs_rewrite", True):
                        fragment_store_rewrite(self.journal_path, self.fragments)
                    return
                except json.JSONDecodeError:
                    # unreadable old aggregate: back it up and fall through to
                    # streaming a fresh file from the journal fragments
                    old = _load_coco_or_recover(self.coco_path)
                    if old.get("images") or old.get("annotations"):
                        old["categories"] = self.coco["categories"]
                        apply_fragments_to_coco(
                            old, self.fragments,
                            drop_names=self.stale_fragment_names,
                        )
                        coco_save(old, self.coco_path)
                        if getattr(self.fragments, "needs_rewrite", True):
                            fragment_store_rewrite(self.journal_path, self.fragments)
                        return
        # fresh run / redo / recovered from corrupt file / journal already
        # covers every image in the old aggregate: stream straight from journal
        # fragments without loading the (potentially huge) old COCO file.
        coco_write_from_fragments(
            self.coco_path, self.fragments, self.coco["categories"]
        )
        if getattr(self.fragments, "needs_rewrite", True):
            fragment_store_rewrite(self.journal_path, self.fragments)

    def _process_batch(
        self,
        items: list[tuple[Path, np.ndarray | tuple[int, int], str | None]],
        prepared: Any = None,
        depth_by_path: dict[str, np.ndarray] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        if prepared is not None and self.inference.can_prefetch():
            results = self.inference.infer_batch_images_prepared(items, prepared)
        else:
            results = self.inference.infer_batch_images([item[1] for item in items])
        per = round((time.perf_counter() - t0) / max(len(items), 1), 4)
        for (path, payload, digest), (dets, err) in zip(items, results):
            if err is not None:
                with self._stats_lock:
                    self.phase_failed += 1
                    _fail_image(
                        self.manifest, self.report, self.progress, self.pid,
                        "detect", path, err,
                    )
                continue
            self.clear_warmup()
            self.detect_seconds[str(path)] = per
            self.source_hashes[str(path)] = digest
            image_size = _DetectInference._payload_size(payload)
            if dets:
                crop_detection_masks(dets, image_size[0], image_size[1])
            depth_m = (
                depth_by_path.get(str(path)) if depth_by_path else None
            )
            self.futs.append(self.write_pool.submit(
                _detect_write_worker, self.write, self.manifest,
                self.ontology_hash, self.order_hash, path, image_size, dets,
                depth_m,
            ))
        self._drain_finished()
        # Backpressure: never let queued write futures accumulate without
        # bound (each holds its Detection masks until the fragment encoder
        # finishes). Hand the oldest ones to the ingest worker as one batch so
        # journal append/fsync stays batched instead of per-image.
        if len(self.futs) > self.max_pending_writes:
            overflow = len(self.futs) - self.max_pending_writes
            self._enqueue_ingest([self.futs.pop(0) for _ in range(overflow)])
        self._drain_finished()

    def _prefetch_batches(self) -> None:
        batch: list[tuple[Path, np.ndarray | None, Exception | None, str | None]] = []
        while not self._prep_stop.is_set():
            try:
                item = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is self.sentinel:
                if batch:
                    self._emit_prepared_batch(batch)
                while not self._prep_stop.is_set():
                    try:
                        self._prepared_q.put(self._prep_sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                return
            batch.append(item)
            item = None  # drop local ref so prepared batches can free their RGB
            if len(batch) >= max(1, self.inference.runtime_image_batch):
                self._emit_prepared_batch(batch)
                batch = []

    def _emit_prepared_batch(self, batch: list) -> None:
        if self._prep_stop.is_set():
            return
        valid_count = sum(1 for _path, _rgb, err, _digest in batch if err is None)
        valid_rgbs = [rgb for _path, rgb, err, _digest in batch if err is None]
        prepared = None
        if valid_rgbs:
            try:
                prepared = self.engine.prepare_images(valid_rgbs)
            except Exception:  # noqa: BLE001 - fall back to in-line preprocessing
                prepared = None
        valid_rgbs = None
        if prepared is not None:
            try:
                n_ready = int(prepared["pixel_values"].shape[0])
            except Exception:  # noqa: BLE001 - unexpected prepared layout
                n_ready = -1
            if n_ready == valid_count:
                # Replace full-resolution RGB arrays with (h, w) shapes so the
                # queued batch no longer pins multi-MB decoded images.
                for i, (path, rgb, err, digest) in enumerate(batch):
                    if err is None and rgb is not None:
                        batch[i] = (
                            path,
                            (int(rgb.shape[0]), int(rgb.shape[1])),
                            err,
                            digest,
                        )
                rgb = None
            else:
                prepared = None
        while not self._prep_stop.is_set():
            try:
                self._prepared_q.put((batch, prepared), timeout=0.1)
                return
            except queue.Full:
                continue

    def run(self) -> int:
        pending_batch: list[tuple[Path, np.ndarray, str | None]] = []
        pending_exc: BaseException | None = None
        # Even with image_batch=1, run SAM3 CPU preprocessing in the prefetch
        # thread so it overlaps the previous image's GPU forward (small-VRAM
        # cards default to image_batch=1).
        use_prefetch = self.inference.can_prefetch()
        if use_prefetch:
            self._prepared_q = queue.Queue(maxsize=2)
            self._prep_thread = threading.Thread(
                target=self._prefetch_batches, daemon=True,
                name="assistlabel-detect-prep",
            )
            self._prep_thread.start()
        try:
            if use_prefetch:
                while True:
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        break
                    try:
                        item = self._prepared_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is self._prep_sentinel:
                        break
                    batch_items, prepared = item
                    item = None
                    valid: list[tuple[Path, np.ndarray, str | None]] = []
                    for path, rgb, err, digest in batch_items:
                        if err is not None:
                            with self._stats_lock:
                                self.phase_failed += 1
                                _fail_image(
                                    self.manifest, self.report, self.progress, self.pid,
                                    "detect", path, str(err),
                                )
                            self._drain_finished()
                        else:
                            valid.append((path, rgb, digest))
                    rgb = None
                    if valid:
                        self._process_batch(valid, prepared=prepared)
                    # Drop decoded RGB/preprocessed tensors promptly instead of
                    # keeping them alive while blocked on the next batch.
                    valid = None
                    batch_items = None
                    prepared = None
            else:
                while True:
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        break
                    try:
                        item = self.q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is self.sentinel:
                        break
                    path, rgb, err, digest = item
                    item = None
                    if err is not None:
                        rgb = None
                        with self._stats_lock:
                            self.phase_failed += 1
                            _fail_image(
                                self.manifest, self.report, self.progress, self.pid,
                                "detect", path, str(err),
                            )
                        self._drain_finished()
                        continue
                    pending_batch.append((path, rgb, digest))
                    rgb = None
                    if len(pending_batch) >= self.inference.runtime_image_batch:
                        self._process_batch(pending_batch)
                        pending_batch.clear()
                    else:
                        self._drain_finished()
                if pending_batch and not (
                    self.cancel_event is not None and self.cancel_event.is_set()
                ):
                    self._process_batch(pending_batch)
                    pending_batch.clear()
        except BaseException as exc:
            pending_exc = exc
            raise
        finally:
            # also runs on Ctrl+C: stop background threads, finish outstanding
            # writes and publish journal
            try:
                try:
                    self._prep_stop.set()
                    self.producer.stop()
                    if self._prep_thread is not None:
                        self._prep_thread.join(timeout=1.0)
                        self._prep_thread = None
                    self.write_pool.shutdown(wait=True)
                    if self.futs:
                        self._enqueue_ingest(self.futs)
                        self.futs.clear()
                    try:
                        self._wait_ingest()
                    finally:
                        self.ingest_pool.shutdown(wait=True)
                    self._persist_coco()
                except Exception as cleanup_exc:
                    if pending_exc is None:
                        raise
                    # don't mask the original error (e.g. fatal CUDA / Ctrl+C) with
                    # a secondary persist failure; still surface it for diagnosis
                    console.print(
                        f"[yellow]detect: cleanup after abort failed: {cleanup_exc}[/]"
                    )
            finally:
                if self._cv2_limited:
                    _release_cv2_single_thread()
        return self.phase_failed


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
    cancel_event: threading.Event | None = None,
    producer: Any | None = None,
    cpu_divisor: float = 1.0,
) -> int:
    return _DetectPhase(
        cfg, engine, images, manifest, report, progress, pid,
        ontology_hash=ontology_hash, coco_path=coco_path,
        drop_stale_ontology=drop_stale_ontology, cancel_event=cancel_event,
        producer=producer, cpu_divisor=cpu_divisor,
    ).run()



# ---------------------------------------------------------------------------
# v3 architecture: image-centric fused pipeline + dynamic worker pool
# ---------------------------------------------------------------------------
class _NullProgress:
    """No-op Progress stand-in for dynamic worker subprocesses (logs only)."""

    def add_task(self, description: str, total: int | None = None, **_: Any) -> int:
        return 0

    def advance(self, task_id: int = 0, advance: int = 1) -> None:
        return None

    def update(self, task_id: int = 0, **_: Any) -> None:
        return None

    def remove_task(self, task_id: int = 0) -> None:
        return None


class _RichProgressAdapter:
    """Map phase task descriptions onto rich Progress task ids with totals."""

    def __init__(self, progress: Any, totals: dict[str, int]):
        self._progress = progress
        self._totals = dict(totals)

    def add_task(
        self, description: str, total: int | None = None, **kwargs: Any
    ) -> Any:
        key = str(description)
        if total is None and key in self._totals:
            total = int(self._totals[key])
        return self._progress.add_task(description, total=total, **kwargs)

    def advance(self, task_id: Any = 0, advance: int = 1) -> None:
        self._progress.advance(task_id, advance)

    def update(self, task_id: Any = 0, **kwargs: Any) -> None:
        self._progress.update(task_id, **kwargs)

    def remove_task(self, task_id: Any = 0) -> None:
        try:
            self._progress.remove_task(task_id)
        except Exception:  # noqa: BLE001
            pass


class _NullProducer:
    """Placeholder producer for phase objects driven by the fused pipeline."""

    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()
        self.sentinel = object()

    def stop(self) -> None:
        return None


class _ImageCentricPipeline:
    """Image-centric fused pipeline: decode each image once for both tasks.

    Reuses the existing phase inference/write/ingest components, but drives
    them from one execution thread per claimed image batch instead of two
    independent phase loops:

    - each source image is decoded + hashed once and shared by depth/detect;
    - SAM3 CPU preprocessing runs in a background thread while the depth GPU
      batch runs; depth PNG writes overlap detect GPU work;
    - when ``fuse_depth`` is enabled, the in-memory depth map is passed
      straight to the detect writer (no full-res PNG reread);
    - work completion is tracked asynchronously from the shared SQLite task
      status, so submission of the next claimed batch overlaps pending writes.
    """

    def __init__(
        self,
        cfg: RunConfig,
        manifest: Any,
        report: RunReport,
        engines: dict[str, BaseEngine],
        tasks: list[str],
        *,
        drop_stale_ontology: bool = False,
        progress: Any | None = None,
    ):
        self.cfg = cfg
        self.manifest = manifest
        self.report = report
        self.engines = dict(engines)
        self.tasks = [t for t in tasks if t in self.engines]
        self.progress = progress if progress is not None else _NullProgress()
        self._producer = _NullProducer()
        self.depth_phase: _DepthPhase | None = None
        self.detect_phase: _DetectPhase | None = None
        if "depth" in self.engines:
            self.depth_phase = _DepthPhase(
                cfg, self.engines["depth"], [], manifest, report,
                self.progress, self.progress.add_task("depth"),
                producer=self._producer,
            )
        if "detect" in self.engines:
            self.detect_phase = _DetectPhase(
                cfg, self.engines["detect"], [], manifest, report,
                self.progress, self.progress.add_task("detect"),
                ontology_hash=_ontology_hash(cfg),
                coco_path=Path(cfg.dataset.out_dir) / "annotations.json",
                drop_stale_ontology=drop_stale_ontology,
                producer=self._producer,
            )
        self.pending_jobs: dict[str, list[str]] = {}
        self.depth_preprocess = (
            self.depth_phase.preprocess_fn
            if self.depth_phase is not None else None
        )
        # Explicit prefetch_workers from either phase is honored; otherwise
        # scale with the CPU budget like the standalone phases (the previous
        # hard-coded cap of 8 underutilized large hosts for 4K inputs).
        explicit_workers: list[int] = []
        for section in (cfg.depth, cfg.detect):
            if "prefetch_workers" in getattr(section, "model_fields_set", set()):
                try:
                    explicit_workers.append(max(1, int(section.prefetch_workers)))
                except (TypeError, ValueError):
                    pass
        if explicit_workers:
            self.decode_workers = max(explicit_workers)
        else:
            cpu = _cpu_budget(1.0)
            if cpu >= 16:
                self.decode_workers = max(
                    4, min(max_auto_workers(cpu), max(4, cpu // 4))
                )
            else:
                self.decode_workers = max(
                    1,
                    min(
                        max(2, cpu),
                        max(
                            int(cfg.depth.prefetch_workers),
                            int(cfg.detect.prefetch_workers),
                        ),
                    ),
                )
        self.decode_pool = ThreadPoolExecutor(
            max_workers=self.decode_workers,
            thread_name_prefix="assistlabel-fused-decode",
        )
        self.prep_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="assistlabel-fused-prep",
        )
        device = ""
        for engine in self.engines.values():
            dev = str(getattr(engine, "device", "") or "")
            if _is_cuda_device(dev):
                device = dev
                break
        self._decode_override = _make_gpu_jpeg_decoder(device)
        self._closed = False
        depth_batch = (
            self.depth_phase.runtime_batch if self.depth_phase is not None else 1
        )
        detect_batch = (
            self.detect_phase.inference.runtime_image_batch
            if self.detect_phase is not None else 1
        )
        raw_batch = max(1, int(depth_batch), int(detect_batch))
        configured = os.environ.get("ASSISTLABEL_DYNAMIC_BATCH", "").strip()
        try:
            configured_cap = max(1, int(configured)) if configured else 0
        except ValueError:
            configured_cap = 0
        self._claim_cap = (
            configured_cap if configured_cap else max(1, min(32, raw_batch))
        )
        # Start conservative (16) and adapt after the first decoded batch
        # using its average pixel count against a ~512MB total RGB budget
        # (current + one prefetched batch, ~256MB each).
        self._claim_memory_budget = _DECODE_MEMORY_BUDGET_BYTES // 2
        self.claim_batch = max(1, min(self._claim_cap, 16))

    # -- helpers -----------------------------------------------------------
    def _mark_failed(
        self, store: RunStore, owner: str, image_key: str, task: str, error: str
    ) -> None:
        try:
            store.mark(image_key, task, STATUS_FAILED, error=error)
        except Exception:  # noqa: BLE001 - coordinator will surface DB errors
            pass
        self.report.failed += 1
        self.report.failures.append(
            {"image": image_key, "task": task, "error": error}
        )
        phase = (
            self.depth_phase if task == "depth"
            else self.detect_phase if task == "detect"
            else None
        )
        if phase is not None:
            try:
                self.progress.advance(phase.pid, 1)
            except Exception:  # noqa: BLE001 - progress is best effort
                pass

    def _decode_one(
        self, path: Path, need_depth: bool = False
    ) -> tuple[np.ndarray, str, Any, str | None]:
        rgb, digest = _decode_rgb_and_hash(
            path, self._decode_override,
            png_backend=getattr(self.cfg, "png_backend", "auto"),
        )
        depth_payload = None
        depth_error = None
        if need_depth and self.depth_preprocess is not None:
            try:
                depth_payload = self.depth_preprocess(rgb)
            except Exception as exc:  # noqa: BLE001 - depth only; detect continues
                depth_error = str(exc)
        return rgb, digest, depth_payload, depth_error

    def _prepare_detect(self, rgbs: list[np.ndarray]) -> Any:
        try:
            return self.engines["detect"].prepare_images(rgbs)
        except Exception:  # noqa: BLE001 - fall back to inline inference path
            return None

    def _remaining_work(self, store: RunStore, claim_task: str | None) -> int:
        if claim_task is not None:
            st = store.work_status(task=claim_task)
            return int(st["pending"]) + int(st["claimed"])
        total = 0
        for task in self.tasks:
            st = store.work_status(task=task)
            total += int(st["pending"]) + int(st["claimed"])
        return total

    def _poll_completions(self, store: RunStore, owner: str) -> None:
        dp = self.depth_phase
        if dp is not None and dp.write_futs:
            done_futs: list[Future] = []
            remaining: deque[tuple[Future, int]] = deque()
            for fut, nbytes in dp.write_futs:
                if fut.done():
                    done_futs.append(fut)
                    dp.pending_write_bytes -= nbytes
                else:
                    remaining.append((fut, nbytes))
            if done_futs:
                dp.write_futs = remaining
                dp._collect(done_futs)
        dc = self.detect_phase
        if dc is not None:
            dc._drain_finished()
        if not self.pending_jobs:
            return
        for key in list(self.pending_jobs):
            left: list[str] = []
            for task in self.pending_jobs[key]:
                status = store.task_status(key, task)
                if status in (STATUS_DONE, STATUS_FAILED):
                    store.complete_work_item(key, task, owner=owner)
                else:
                    left.append(task)
            if left:
                self.pending_jobs[key] = left
            else:
                del self.pending_jobs[key]

    @staticmethod
    def _queue_put(
        out_q: queue.Queue, item: Any, stop: threading.Event
    ) -> bool:
        while not stop.is_set():
            try:
                out_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _claim_and_decode_loop(
        self,
        store: RunStore,
        owner: str,
        claim_task: str | None,
        lease_seconds: float,
        out_q: queue.Queue,
        stop: threading.Event,
        sentinel: object,
    ) -> None:
        """Background producer: claim work and decode the next batch early.

        This overlaps image decode + hashing of the next claimed batch with
        the current batch's GPU inference/writes (matching the phased
        pipelines' prefetch behavior while preserving dynamic work stealing).
        """
        try:
            while not stop.is_set():
                rows = store.claim_work_items(
                    owner, task=claim_task, limit=self.claim_batch,
                    lease_seconds=lease_seconds,
                )
                if not rows:
                    remaining = self._remaining_work(store, claim_task)
                    if remaining <= 0:
                        self._queue_put(out_q, sentinel, stop)
                        return
                    time.sleep(0.05)
                    continue
                jobs: dict[str, list[str]] = {}
                for key, task in rows:
                    if task not in self.tasks:
                        continue
                    # A previously failed task is still pending in the work
                    # queue on resume and must be retried (only done tasks
                    # are skipped, e.g. completed by a crashed worker before
                    # its claim could be cleared).
                    if store.task_status(key, task) == STATUS_DONE:
                        store.complete_work_item(key, task, owner=owner)
                        continue
                    jobs.setdefault(key, []).append(task)
                if not jobs:
                    continue
                keys = list(jobs)
                futs = [
                    self.decode_pool.submit(
                        self._decode_one, Path(key),
                        self.depth_preprocess is not None
                        and "depth" in jobs[key],
                    )
                    for key in keys
                ]
                rgb_by_key: dict[str, np.ndarray] = {}
                digest_by_key: dict[str, str] = {}
                depth_payloads: dict[str, Any] = {}
                depth_errors: dict[str, str] = {}
                errors: dict[str, str] = {}
                for key, fut in zip(keys, futs):
                    try:
                        rgb, digest, depth_payload, depth_error = fut.result()
                    except Exception as exc:  # noqa: BLE001 - corrupt file
                        errors[key] = str(exc)
                    else:
                        rgb_by_key[key] = rgb
                        digest_by_key[key] = digest
                        if depth_payload is not None:
                            depth_payloads[key] = depth_payload
                        if depth_error is not None:
                            depth_errors[key] = depth_error
                if stop.is_set():
                    return
                # Adapt claim batch to average pixel size (bounds the decoded
                # RGB held by current + prefetched batches).
                if rgb_by_key:
                    total_px = sum(
                        int(rgb.shape[0]) * int(rgb.shape[1])
                        for rgb in rgb_by_key.values()
                    )
                    avg_px = total_px / max(1, len(rgb_by_key))
                    mem_cap = max(
                        1, int(self._claim_memory_budget // max(1.0, avg_px * 3.0))
                    )
                    self.claim_batch = max(
                        1, min(self._claim_cap, mem_cap)
                    )
                if not self._queue_put(
                    out_q,
                    (
                        jobs, rgb_by_key, digest_by_key, errors,
                        depth_payloads, depth_errors,
                    ),
                    stop,
                ):
                    return
        except BaseException as exc:  # noqa: BLE001 - surface in consumer
            self._queue_put(out_q, ("__error__", exc), stop)

    # -- batch processing --------------------------------------------------
    def _process_decoded_batch(
        self,
        jobs: dict[str, list[str]],
        rgb_by_key: dict[str, np.ndarray],
        digest_by_key: dict[str, str],
        errors: dict[str, str],
        depth_payloads: dict[str, Any],
        depth_errors: dict[str, str],
        store: RunStore,
        owner: str,
    ) -> None:
        for key, error in errors.items():
            for task in jobs.get(key, []):
                self._mark_failed(store, owner, key, task, error)
                store.complete_work_item(key, task, owner=owner)
        for key, error in depth_errors.items():
            if "depth" in jobs.get(key, []):
                self._mark_failed(store, owner, key, "depth", error)
        for key in rgb_by_key:
            if key in jobs:
                self.pending_jobs[key] = list(jobs[key])
        if not rgb_by_key:
            return
        keys = list(rgb_by_key)
        detect_keys = [
            key for key in keys
            if "detect" in jobs.get(key, [])
            and self.detect_phase is not None
        ]
        depth_keys = [
            key for key in keys
            if "depth" in jobs.get(key, [])
            and self.depth_phase is not None
        ]

        # Start SAM3 CPU preprocessing in the background so it overlaps the
        # depth GPU batch; fall back to inline inference if it fails.
        prep_future: Future | None = None
        if (
            detect_keys and self.detect_phase is not None
            and self.detect_phase.inference.can_prefetch()
        ):
            prep_future = self.prep_pool.submit(
                self._prepare_detect,
                [rgb_by_key[k] for k in detect_keys],
            )

        depth_maps: dict[str, np.ndarray] = {}
        dp = self.depth_phase
        if depth_keys and dp is not None:
            payloads: dict[str, Any] = {}
            for key in depth_keys:
                if key in depth_errors:
                    continue
                rgb = rgb_by_key[key]
                if not dp.preprocess_mode:
                    payloads[key] = rgb
                    continue
                payload = depth_payloads.get(key)
                if payload is None:
                    # Safety fallback when a custom engine path omitted the
                    # producer payload.
                    prep_fn = dp.preprocess_fn
                    if prep_fn is None:
                        payloads[key] = rgb
                        continue
                    try:
                        payload = prep_fn(rgb)
                    except Exception as exc:  # noqa: BLE001
                        self._mark_failed(store, owner, key, "depth", str(exc))
                        continue
                payloads[key] = payload
            buckets: dict[tuple[int, int], list[tuple[str, Any]]] = {}
            for key, payload in payloads.items():
                try:
                    if dp.preprocess_mode:
                        tensor = payload[0]
                        shape_key = (
                            int(tensor.shape[-2]), int(tensor.shape[-1])
                        )
                    else:
                        shape_key = tuple(
                            int(v) for v in self.engines["depth"].batch_key(payload)
                        )
                except Exception as exc:  # noqa: BLE001
                    self._mark_failed(store, owner, key, "depth", str(exc))
                    continue
                buckets.setdefault(shape_key, []).append((key, payload))
            for entries in buckets.values():
                idx = 0
                while idx < len(entries):
                    chunk_size = max(1, dp.runtime_batch)
                    chunk = entries[idx:idx + chunk_size]
                    items = [
                        (Path(key), payload, digest_by_key.get(key))
                        for key, payload in chunk
                    ]
                    results = dp._infer_results(items)
                    if self.detect_phase is not None and self.cfg.detect.fuse_depth:
                        for (key, _payload), res in zip(chunk, results):
                            if (
                                isinstance(res, dict)
                                and "depth_m" in res
                                and "__error__" not in res
                            ):
                                depth_map = res["depth_m"]
                                try:
                                    if (
                                        getattr(depth_map, "dtype", None)
                                        == np.float32
                                        and depth_map.flags["C_CONTIGUOUS"]
                                        and depth_map.flags["WRITEABLE"]
                                    ):
                                        depth_map = depth_map.copy()
                                except Exception:  # noqa: BLE001
                                    pass
                                depth_maps[key] = depth_map
                    dp._submit_writes(items, results)
                    dp._enforce_write_backpressure()
                    idx += len(chunk)

        prepared_all = None
        if prep_future is not None:
            try:
                prepared_all = prep_future.result()
            except Exception:  # noqa: BLE001
                prepared_all = None
        dc = self.detect_phase
        if detect_keys and dc is not None:
            start = 0
            while start < len(detect_keys):
                chunk_size = max(1, dc.inference.runtime_image_batch)
                chunk_keys = detect_keys[start:start + chunk_size]
                items = [
                    (Path(key), rgb_by_key[key], digest_by_key.get(key))
                    for key in chunk_keys
                ]
                prepared_chunk = None
                if prepared_all is not None:
                    try:
                        prepared_chunk = _DetectInference._slice_prepared(
                            prepared_all, start, start + len(chunk_keys)
                        )
                    except Exception:  # noqa: BLE001
                        prepared_chunk = None
                dc._process_batch(
                    items, prepared=prepared_chunk,
                    depth_by_path=depth_maps if depth_maps else None,
                )
                start += len(chunk_keys)
        rgb_by_key.clear()
        digest_by_key.clear()
        prepared_all = None
        self._poll_completions(store, owner)

    def _finalize(self, store: RunStore, owner: str) -> None:
        dp = self.depth_phase
        if dp is not None and dp.write_futs:
            dp._drain()
        dc = self.detect_phase
        if dc is not None:
            dc._drain_finished()
            if dc.futs:
                dc._enqueue_ingest(dc.futs)
                dc.futs.clear()
            dc._wait_ingest()
        self._poll_completions(store, owner)
        deadline = time.time() + 5.0
        while self.pending_jobs and time.time() < deadline:
            time.sleep(0.01)
            self._poll_completions(store, owner)
        if self.pending_jobs:
            console.print(
                f"[yellow]fused worker {owner}: {len(self.pending_jobs)} "
                "job(s) not marked terminal before shutdown[/]"
            )

    def _shutdown_components(self) -> None:
        dp = self.depth_phase
        if dp is not None:
            try:
                if dp._manifest_fut is not None:
                    try:
                        dp._manifest_fut.result()
                    except Exception:  # noqa: BLE001
                        pass
                dp.write_pool.shutdown(wait=True)
                dp.manifest_pool.shutdown(wait=True)
            finally:
                dp.clear_warmup()
                if dp._cv2_limited:
                    _release_cv2_single_thread()
                    dp._cv2_limited = False
            self.depth_phase = None
        dc = self.detect_phase
        if dc is not None:
            try:
                dc.write_pool.shutdown(wait=True)
                dc.ingest_pool.shutdown(wait=True)
            finally:
                dc.clear_warmup()
                if dc._cv2_limited:
                    _release_cv2_single_thread()
                    dc._cv2_limited = False
            self.detect_phase = None

    def run(
        self,
        store: RunStore,
        owner: str,
        *,
        claim_task: str | None,
        lease_seconds: float = 300.0,
    ) -> None:
        sentinel = object()
        out_q: queue.Queue = queue.Queue(maxsize=1)
        stop = threading.Event()
        self._bg_thread = threading.Thread(
            target=self._claim_and_decode_loop,
            args=(
                store, owner, claim_task, lease_seconds, out_q, stop, sentinel
            ),
            daemon=True, name=f"assistlabel-fused-claim-{owner}",
        )
        self._bg_thread.start()
        try:
            while True:
                try:
                    item = out_q.get(timeout=0.05)
                except queue.Empty:
                    self._poll_completions(store, owner)
                    if self.pending_jobs:
                        time.sleep(0.01)
                    if not self._bg_thread.is_alive() and out_q.empty():
                        break
                    continue
                if item is sentinel:
                    break
                if (
                    isinstance(item, tuple) and len(item) == 2
                    and item[0] == "__error__"
                ):
                    raise item[1]
                (
                    jobs, rgb_by_key, digest_by_key, errors,
                    depth_payloads, depth_errors,
                ) = item
                self._process_decoded_batch(
                    jobs, rgb_by_key, digest_by_key, errors,
                    depth_payloads, depth_errors, store, owner,
                )
            self._poll_completions(store, owner)
            self._finalize(store, owner)
        finally:
            stop.set()
            thread = getattr(self, "_bg_thread", None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            self._shutdown_components()
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.decode_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.prep_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass


def _can_load_both_engines(cfg: RunConfig, tasks: list[str]) -> bool:
    """Memory policy for an image-centric worker holding depth + detect."""
    if len(tasks) < 2 or set(tasks) != {"depth", "detect"}:
        return True
    if not (
        _is_cuda_device(cfg.depth.device)
        and _is_cuda_device(cfg.detect.device)
    ):
        return True  # mock/CPU engines have no VRAM admission gate
    try:
        import torch
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is None or not cuda.is_available():
            return False
        d_idx = _cuda_device_index(cfg.depth.device, torch)
        c_idx = _cuda_device_index(cfg.detect.device, torch)
        if d_idx is None or c_idx is None:
            return False

        def info(idx: int) -> tuple[float, float]:
            props = cuda.get_device_properties(idx)
            total = float(props.total_memory) / (1024 ** 3)
            try:
                free, _total = cuda.mem_get_info(idx)
                free_gb = float(free) / (1024 ** 3)
            except Exception:  # noqa: BLE001
                free_gb = total
            return total, free_gb

        dt, df = info(d_idx)
        if d_idx == c_idx:
            return _parallel_memory_decision(
                dt, df, dt, df, same_device=True
            )
        ct, cf = info(c_idx)
        return _parallel_memory_decision(
            dt, df, ct, cf, same_device=False
        )
    except Exception:  # noqa: BLE001
        return False


def _load_task_engine(
    cfg: RunConfig,
    registry: ModelRegistry,
    task: str,
    pending_images: int,
    *,
    announce: bool = False,
) -> BaseEngine:
    if task == "depth":
        return _load_engine(
            cfg, registry, cfg.depth.model, cfg.depth.device,
            cfg.depth.half, cfg.download.source,
            extra_params={
                "process_res": cfg.depth.process_res,
                "compile": cfg.depth.compile,
                "compile_mode": cfg.depth.compile_mode,
            },
            announce=announce,
            pending_images=pending_images,
        )
    if task == "detect":
        if cfg.detect.seg_format == "rle":
            _check_rle_dependency()
        return _load_engine(
            cfg, registry, cfg.detect.model, cfg.detect.device,
            cfg.detect.half, cfg.download.source,
            extra_params={
                "prompt_batch": cfg.detect.prompt_batch,
                "fast_preprocess": cfg.detect.fast_preprocess,
                "compile": cfg.detect.compile,
                "compile_mode": cfg.detect.compile_mode,
                "validate_prompts": list(cfg.detect.class_prompts.values()),
            },
            announce=announce,
            pending_images=pending_images,
        )
    raise EngineError(f"Unknown task: {task}")


def _should_use_fused_pipeline(
    cfg: RunConfig,
    tasks: list[str],
    pending_by_task: dict[str, list[Path]],
    shard_count: int,
    manifest: Any,
) -> bool:
    """Resolve single-process ``pipeline: auto/phased/fused`` policy."""
    mode = str(getattr(cfg, "pipeline", "auto") or "auto").strip().lower()
    if not any(pending_by_task.get(t) for t in tasks):
        return False
    sqlite_ok = (
        getattr(cfg, "storage", "sqlite") == "sqlite"
        and shard_count == 1
        and hasattr(manifest, "replace_work_items")
    )
    if mode == "fused":
        if not sqlite_ok:
            raise EngineError(
                "pipeline: fused requires storage: sqlite and shard_count=1"
            )
        return True
    if mode != "auto":
        return False
    if not sqlite_ok:
        return False
    # Explicit parallel_tasks true/false keeps the existing phase-bridge or
    # serial behavior for backward compatibility/tests.
    if getattr(cfg, "parallel_tasks", "auto") != "auto":
        return False
    if not (pending_by_task.get("depth") and pending_by_task.get("detect")):
        return False
    if not (
        _is_cuda_device(cfg.depth.device)
        and _is_cuda_device(cfg.detect.device)
    ):
        return False
    return _can_load_both_engines(cfg, ["depth", "detect"])


def _run_single_process_fused(
    cfg: RunConfig,
    tasks: list[str],
    pending_by_task: dict[str, list[Path]],
    manifest: RunStore,
    report: RunReport,
    registry: ModelRegistry,
    unload_engines: bool,
    columns: tuple,
) -> None:
    """Run the v3 image-centric fused pipeline in the current process."""
    active_tasks = [t for t in tasks if pending_by_task.get(t)]
    if not active_tasks:
        return
    if "detect" in active_tasks and cfg.detect.seg_format == "rle":
        _check_rle_dependency()
    engines: dict[str, BaseEngine] = {}
    queue_created = False
    phase_elapsed = 0.0
    try:
        for task in active_tasks:
            engines[task] = _load_task_engine(
                cfg, registry, task, len(pending_by_task[task]),
                announce=True,
            )
        _log_effective_phase(
            cfg,
            depth_engine=engines.get("depth"),
            detect_engine=engines.get("detect"),
            images=pending_by_task.get("depth") or None,
        )
        items = [
            (str(im), task, _shard_weight(im))
            for task in active_tasks for im in pending_by_task[task]
        ]
        manifest.replace_work_items(items)
        queue_created = True
        totals = {task: len(pending_by_task[task]) for task in active_tasks}
        phase_t0 = time.perf_counter()
        with Progress(*columns, console=console) as progress:
            adapter = _RichProgressAdapter(progress, totals)
            pipeline = _ImageCentricPipeline(
                cfg, manifest, report, engines, active_tasks,
                progress=adapter,
            )
            try:
                pipeline.run(
                    manifest, f"local-{os.getpid()}",
                    claim_task=None if len(active_tasks) == 2 else active_tasks[0],
                    lease_seconds=300.0,
                )
            finally:
                phase_elapsed = time.perf_counter() - phase_t0
        if phase_elapsed > 0:
            try:
                with manifest._mu:
                    rows = manifest._conn.execute(
                        "SELECT wi.task, COUNT(*) FROM work_items wi "
                        "JOIN tasks t ON t.image_key=wi.image_key "
                        "AND t.task=wi.task WHERE t.status=? GROUP BY wi.task",
                        (STATUS_DONE,),
                    ).fetchall()
                for task_name, count in rows:
                    if int(count or 0) > 0:
                        manifest.record_phase_stats(
                            str(task_name), int(count), round(phase_elapsed, 4)
                        )
            except Exception:  # noqa: BLE001 - stats best effort
                pass
    finally:
        if queue_created:
            try:
                manifest.clear_work_items()
            except Exception:  # noqa: BLE001
                pass
        if unload_engines:
            try:
                unload_all_engines()
            except Exception:  # noqa: BLE001
                pass


def run_dynamic_worker(
    cfg: RunConfig,
    tasks: list[str],
    worker_id: str,
    *,
    drop_stale_ontology: bool = False,
) -> dict[str, Any]:
    """Run one dynamic multi-GPU worker against the shared root store.

    The worker claims images/tasks from ``work_items`` (SQLite atomic claims)
    and runs either the image-centric fused pipeline (both engines resident)
    or a phased dynamic fallback (one engine at a time on low-VRAM cards).
    Heartbeats renew its lease; if the process dies the coordinator requeues
    its claims for the surviving workers / next resume.
    """
    if getattr(cfg, "storage", "sqlite") != "sqlite":
        raise EngineError(
            "dynamic multi-GPU workers require storage: sqlite "
            "(shared state.sqlite3 work queue)"
        )
    owner = str(worker_id)
    coordinator_pid: int | None = None
    raw_coord = os.environ.get("ASSISTLABEL_COORDINATOR_PID", "").strip()
    if raw_coord:
        try:
            coordinator_pid = int(raw_coord)
        except ValueError:
            coordinator_pid = None
    if coordinator_pid is not None and os.name != "nt":
        try:
            if os.getppid() != coordinator_pid:
                # Parent already gone before we started (orphan prevention).
                return {"worker": owner, "processed": 0, "failed": 0, "orphan": True}
        except Exception:  # noqa: BLE001
            pass
    store = RunStore(
        store_path(cfg.dataset.out_dir), lock=False, migrate_legacy=False
    )
    worker_cfg = cfg.model_copy(deep=True)
    worker_cfg.compat_exports = False
    env_dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_dev and "," not in env_dev:
        # Parent pins one physical GPU per worker; normalize cuda:N -> cuda.
        for section in (worker_cfg.depth, worker_cfg.detect):
            dev = str(getattr(section, "device", "") or "")
            if dev.lower().startswith("cuda") and ":" in dev:
                section.device = "cuda"
    report = RunReport()
    registry = ModelRegistry.load()
    lease = 300.0
    try:
        raw_lease = os.environ.get("ASSISTLABEL_DYNAMIC_LEASE", "").strip()
        if raw_lease:
            lease = max(5.0, float(raw_lease))
    except ValueError:
        lease = 300.0
    stop_hb = threading.Event()

    def coordinator_watch() -> None:
        while not stop_hb.wait(1.0):
            gone = False
            if os.name != "nt":
                try:
                    gone = os.getppid() != coordinator_pid
                except Exception:  # noqa: BLE001
                    gone = False
            else:
                try:
                    os.kill(int(coordinator_pid), 0)
                except OSError:
                    gone = True
            if gone:
                try:
                    print(
                        f"[assistlabel] coordinator {coordinator_pid} exited; "
                        f"worker {owner} stopping",
                        flush=True,
                    )
                except Exception:  # noqa: BLE001
                    pass
                os._exit(1)

    def heartbeat() -> None:
        interval = max(2.0, lease / 3.0)
        while not stop_hb.wait(interval):
            try:
                store.renew_work_lease(owner, lease)
            except Exception:  # noqa: BLE001 - best effort; lease expiry requeues
                pass

    hb_thread = threading.Thread(
        target=heartbeat, daemon=True, name=f"assistlabel-hb-{owner}"
    )
    hb_thread.start()
    if coordinator_pid is not None:
        threading.Thread(
            target=coordinator_watch, daemon=True,
            name=f"assistlabel-parent-watch-{owner}",
        ).start()
    try:
        active = set(store.work_active_tasks())
        tasks_needed = [t for t in tasks if t in active]
        if not tasks_needed:
            return {"worker": owner, "processed": 0, "failed": 0}
        if (
            len(tasks_needed) == 2
            and _can_load_both_engines(worker_cfg, tasks_needed)
        ):
            engines: dict[str, BaseEngine] = {}
            try:
                for task in tasks_needed:
                    st = store.work_status(task=task)
                    engines[task] = _load_task_engine(
                        worker_cfg, registry, task,
                        int(st["pending"]) + int(st["claimed"]),
                    )
                pipeline = _ImageCentricPipeline(
                    worker_cfg, store, report, engines, tasks_needed,
                    drop_stale_ontology=drop_stale_ontology,
                )
                try:
                    pipeline.run(
                        store, owner, claim_task=None, lease_seconds=lease
                    )
                finally:
                    pipeline.close()
            finally:
                for engine in engines.values():
                    try:
                        _unload_engine(engine)
                    except Exception:  # noqa: BLE001
                        pass
        else:
            for task in [t for t in tasks if t in tasks_needed]:
                while True:
                    st = store.work_status(task=task)
                    if int(st["pending"]) == 0:
                        if int(st["claimed"]) == 0:
                            break
                        time.sleep(0.05)
                        continue
                    engine = _load_task_engine(
                        worker_cfg, registry, task,
                        int(st["pending"]) + int(st["claimed"]),
                    )
                    try:
                        pipeline = _ImageCentricPipeline(
                            worker_cfg, store, report, {task: engine}, [task],
                            drop_stale_ontology=drop_stale_ontology,
                        )
                        try:
                            pipeline.run(
                                store, owner, claim_task=task,
                                lease_seconds=lease,
                            )
                        finally:
                            pipeline.close()
                    finally:
                        try:
                            _unload_engine(engine)
                        except Exception:  # noqa: BLE001
                            pass
                    break
        return {
            "worker": owner,
            "processed": report.processed,
            "failed": report.failed,
        }
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)
        try:
            store.release()
        except Exception:  # noqa: BLE001
            pass


def initialize_dynamic_run(
    cfg: RunConfig,
    tasks: list[str],
    *,
    resume: bool = True,
    limit: int | None = None,
    redo_tasks: list[str] | None = None,
    force: bool = False,
    lock_timeout: float = 0.0,
) -> dict[str, Any]:
    """Coordinate-side preflight + work queue initialization for v3 pool."""
    tasks = list(tasks)
    if "detect" in tasks and not cfg.detect.classes:
        raise EngineError("detect task requires non-empty detect.classes in run.yaml")
    if "detect" in tasks and cfg.detect.seg_format == "rle":
        _check_rle_dependency()
    if getattr(cfg, "storage", "sqlite") != "sqlite":
        raise EngineError(
            "dynamic multi-GPU scheduling requires storage: sqlite"
        )
    images = scan_images(
        cfg.dataset.image_dir, cfg.dataset.patterns,
        exclude_dir=cfg.dataset.out_dir,
    )
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No images found under {cfg.dataset.image_dir}")
    raise_on_output_collisions(
        images, cfg.dataset.image_dir, action="running the pipeline"
    )
    out_dir = Path(cfg.dataset.out_dir)
    store = RunStore(
        store_path(out_dir), lock=True, lock_timeout=lock_timeout,
        legacy_out_dir=out_dir,
    )
    try:
        if "detect" in tasks:
            store.set_categories(list(cfg.detect.classes))
            _write_classes_txt(cfg)
        redo = set(redo_tasks or [])
        if redo:
            store.delete_tasks(sorted(redo))
            store.save()
        if resume:
            reasons = []
            stale_ont = stale_params = 0
            if "detect" in tasks:
                stale_ont = ontology_mismatch_count(cfg, store)
                stale_params = detect_params_mismatch_count(cfg, store)
                if stale_ont:
                    reasons.append(
                        f"{stale_ont} detect labels use a different "
                        "detect.classes definition"
                    )
                if stale_params:
                    reasons.append(
                        f"{stale_params} detect labels use different detect "
                        "parameters (conf_thres/nms/seg_format/fuse_depth/model)"
                    )
            stale_depth = 0
            if "depth" in tasks:
                stale_depth = depth_params_mismatch_count(cfg, store)
                if stale_depth:
                    reasons.append(
                        f"{stale_depth} depth maps use different depth "
                        "parameters (model/process_res/half)"
                    )
            if reasons:
                msg = "; ".join(reasons) + " in run.yaml. "
                hints = []
                if stale_ont or stale_params:
                    hints.append("Rerun with --redo-detect")
                if stale_depth:
                    hints.append("Rerun with --redo-depth")
                msg += " / ".join(hints) + " to refresh them consistently."
                raise RuntimeError(msg)
        pending_by_task = {
            task: [
                im for im in images
                if not (resume and store.is_done(str(im), task))
            ]
            for task in tasks
        }
        skipped = (
            sum(
                1 for im in images
                if all(resume and store.is_done(str(im), t) for t in tasks)
            )
            if resume else 0
        )
        items: list[tuple[str, str, int]] = []
        for im in images:
            weight = _shard_weight(im)
            key = str(im)
            for task in tasks:
                if not (resume and store.is_done(key, task)):
                    items.append((key, task, weight))
        if not force and items:
            pending_precheck = list(dict.fromkeys(
                key for key, _task, _w in items
            ))
            est, detail = _estimate_output_bytes(
                cfg, [Path(k) for k in pending_precheck], tasks
            )
            free = _disk_free_bytes(out_dir)
            if est > free:
                raise RuntimeError(
                    f"Estimated output ~{est / 1e9:.1f} GB{detail} exceeds "
                    f"{free / 1e9:.1f} GB free at {out_dir}. "
                    "Free space or rerun with --force."
                )
        pending_images = len({key for key, _task, _w in items})
        store.replace_work_items(items)
        store.save()
        return {
            "store": store,
            "total_items": len(items),
            "pending_images": pending_images,
            "pending_by_task": pending_by_task,
            "skipped": skipped,
            "redo": redo,
        }
    except BaseException:
        try:
            store.release()
        except Exception:  # noqa: BLE001
            pass
        raise


def finalize_dynamic_run(
    cfg: RunConfig,
    store: RunStore,
    *,
    tasks: list[str],
    total_items: int,
    skipped: int,
    elapsed: float,
    redo_tasks: set[str] | list[str] | None = None,
) -> RunReport:
    """Collect results/failures from the shared queue and finalize exports."""
    done = 0
    done_by_task: dict[str, int] = {}
    failures: list[dict[str, str]] = []
    with store._mu:
        rows = store._conn.execute(
            "SELECT wi.image_key, wi.task, COALESCE(t.status, ''), "
            "COALESCE(t.error, '') FROM work_items wi "
            "LEFT JOIN tasks t ON t.image_key = wi.image_key "
            "AND t.task = wi.task ORDER BY wi.image_key, wi.task"
        ).fetchall()
    for key, task, status, error in rows:
        if status == STATUS_DONE:
            done += 1
            done_by_task[str(task)] = done_by_task.get(str(task), 0) + 1
        elif status == STATUS_FAILED:
            failures.append(
                {"image": str(key), "task": str(task), "error": str(error or "failed")}
            )
        else:
            failures.append({
                "image": str(key), "task": str(task),
                "error": str(error or "not completed (worker exited before finishing)"),
            })
    report = RunReport(
        total=int(total_items),
        processed=int(done),
        skipped=int(skipped),
        failed=len(failures),
        seconds=float(elapsed),
        failures=failures,
    )
    redo = set(redo_tasks or [])
    try:
        if float(elapsed) > 0:
            for task_name, count in done_by_task.items():
                if count > 0:
                    try:
                        store.record_phase_stats(
                            task_name, int(count), float(elapsed)
                        )
                    except Exception:  # noqa: BLE001 - stats best effort
                        pass
        store.clear_work_items()
        store.save()
        if getattr(cfg, "compat_exports", False):
            store.export_manifest(Path(cfg.dataset.out_dir) / "manifest.jsonl")
            if (
                "detect" in tasks
                and store.annotation_count() > 0
                and not (Path(cfg.dataset.out_dir) / "annotations.json").exists()
            ):
                _export_store_detect(
                    cfg, store,
                    drop_stale_ontology=("detect" in redo),
                )
    finally:
        store.release()
    return report


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def _disk_free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(str(p)).free


def _estimate_output_bytes(
    cfg: RunConfig,
    pending: list[Path],
    tasks: list[str],
    shard_count: int = 1,
) -> tuple[int, str]:
    """Estimate output size from image pixel dimensions and task config.

    Replaces the old ``input_bytes * 2.2`` heuristic: depth PNG size follows
    pixel count (not JPEG bytes), detect metadata follows format/objects, and
    sharded merges temporarily duplicate annotation metadata. Falls back to
    the conservative input-size heuristic when headers are unreadable.
    """
    if not pending:
        return 0, ""
    sample_n = min(len(pending), 4096)
    if sample_n == len(pending):
        sample = pending
    else:
        step = len(pending) / float(sample_n)
        sample = [
            pending[min(len(pending) - 1, int(i * step))]
            for i in range(sample_n)
        ]
    dims = []
    for p in sample:
        wh = image_dimensions(p)
        if wh:
            dims.append(wh)
    depth_est = 0.0
    detect_est = 0.0
    if dims:
        avg_px = sum(w * h for w, h in dims) / float(len(dims))
        total_px = avg_px * len(pending)
        if "depth" in tasks:
            comp = int(cfg.depth.png_compression)
            if comp == 0:
                bpp = 1.2
            elif comp == 1:
                bpp = 0.55
            else:
                bpp = max(0.35, 0.55 * (1.0 - 0.03 * (comp - 1)))
            depth_est = total_px * bpp + len(pending) * 1024.0
        if "detect" in tasks:
            n_classes = max(1, len(cfg.detect.classes))
            max_objs = max(1, int(cfg.detect.max_objects_per_prompt))
            # Typical detections per image, bounded by configured cap.
            est_objs = max(
                1, min(n_classes * max_objs, n_classes * 8)
            )
            if cfg.detect.seg_format == "rle":
                per_obj = 1024.0
            else:
                per_obj = 2048.0
                if cfg.detect.polygon_simplify > 0:
                    per_obj *= 0.65
            per_image = 512.0 + est_objs * per_obj
            # Journal + aggregate annotations.json are both written.
            detect_est = len(pending) * per_image * 2.0
    if depth_est == 0.0 and detect_est == 0.0:
        in_bytes = 0
        for p in pending:
            try:
                in_bytes += p.stat().st_size
            except OSError:
                pass
        if "depth" in tasks and "detect" in tasks:
            depth_est = in_bytes * 1.5
            detect_est = in_bytes * 0.7
        elif "depth" in tasks:
            depth_est = in_bytes * 2.2
        elif "detect" in tasks:
            detect_est = in_bytes * 2.2
    if shard_count > 1 and "detect" in tasks:
        # ``detect_est`` covers one shard's journal + aggregate for its subset.
        # At merge peak every shard's files still exist (all shards together ≈
        # ``detect_est * shard_count``) and the root writes a full merged
        # annotations.json + annotations.jsonl (another ≈ same payload), so the
        # real peak is ~2x all-shard output rather than ~1x.
        detect_est *= 2 * shard_count
    total = depth_est + detect_est
    parts = []
    if depth_est:
        parts.append(f"depth {depth_est / 1e9:.2f}GB")
    if detect_est:
        parts.append(f"detect {detect_est / 1e9:.2f}GB")
    detail = f" ({' + '.join(parts)})" if parts else ""
    return int(total), detail


def _shard_weight(path: Path) -> int:
    """Estimated relative cost for multi-GPU shard balancing.

    Pixel count dominates decode + depth PNG write cost; JPEG decoding is
    roughly 3-4x cheaper per pixel than PNG, and inference adds a per-image
    fixed cost, so weight = pixels*format_factor + fixed_overhead. Unreadable
    headers fall back to file size (keeps deterministic behavior on odd files).
    """
    try:
        size = max(1, int(path.stat().st_size))
    except OSError:
        size = 1
    wh = image_dimensions(path)
    if not wh:
        return size
    pixels = max(1, int(wh[0]) * int(wh[1]))
    factor = 0.35 if path.suffix.lower() in (".jpg", ".jpeg") else 1.0
    return max(1, int(pixels * factor) + 500_000)


def _shard_buckets(images: list[Path], shard_count: int) -> list[list[Path]]:
    """Deterministic largest-first greedy partition by estimated cost."""
    if shard_count <= 1 or len(images) <= 1:
        return [list(images)] + [[] for _ in range(max(0, shard_count - 1))]
    weighted = []
    for idx, p in enumerate(images):
        w = _shard_weight(p)
        weighted.append((-max(w, 1), idx, p))
    weighted.sort(key=lambda item: (item[0], item[1]))
    heap: list[tuple[int, int]] = [(0, s) for s in range(shard_count)]
    heapq.heapify(heap)
    buckets: list[list[tuple[int, Path]]] = [[] for _ in range(shard_count)]
    for neg_w, idx, p in weighted:
        load, s = heapq.heappop(heap)
        buckets[s].append((idx, p))
        heapq.heappush(heap, (load - neg_w, s))
    return [
        [p for _idx, p in sorted(bucket, key=lambda item: item[0])]
        for bucket in buckets
    ]


def _balanced_shard(
    images: list[Path], shard_index: int, shard_count: int
) -> list[Path]:
    """Deterministically partition images across shards by estimated cost.

    Largest-first greedy assignment to the least-loaded shard balances decode
    and write/GPU cost better than round-robin when resolutions/formats are
    mixed. All shard processes independently produce the same partition and
    preserve the original image order within each shard.
    """
    if shard_count <= 1 or len(images) <= 1:
        return list(images)
    return _shard_buckets(images, shard_count)[shard_index]


def _detect_categories(cfg: RunConfig) -> list[dict]:
    return [
        {"id": i + 1, "name": name, "supercategory": ""}
        for i, name in enumerate(cfg.detect.classes)
    ]


def _export_store_detect(
    cfg: RunConfig, store: RunStore, drop_stale_ontology: bool = False
) -> None:
    """Export canonical SQLite annotations to legacy journal + COCO files.

    The compatibility files keep existing CLI tools (viz/validate/export/
    verify/deep) working while SQLite remains the transactional source for the
    run. Uses ``coco_write_from_fragments`` so failure/backup behavior matches
    the legacy pipeline.
    """
    _write_classes_txt(cfg)
    out_dir = Path(cfg.dataset.out_dir)
    coco_path = out_dir / "annotations.json"
    journal_path = fragment_store_path(coco_path)
    ont = _ontology_hash(cfg)
    order = _ontology_order_hash(cfg)
    store.export_journal(
        journal_path, ontology_hash=ont, ontology_order_hash=order,
        drop_stale=drop_stale_ontology,
    )
    fragments = store.fragment_view(ont, order, drop_stale_ontology)
    if len(fragments) == 0 and not fragments.stale_names:
        return
    categories = _detect_categories(cfg)
    if coco_path.exists():
        # Preserve legacy corrupt-aggregate backup behavior; for large valid
        # files we avoid a full parse and simply rewrite from canonical store.
        try:
            if coco_path.stat().st_size <= 8 * 1024 * 1024:
                with open(coco_path, "r", encoding="utf-8") as f:
                    json.load(f)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            _load_coco_or_recover(coco_path)
    coco_write_from_fragments(coco_path, fragments, categories)


def rebuild_detect_coco(cfg: RunConfig, drop_stale_ontology: bool = False) -> None:
    """Rebuild annotations.json from the journal or SQLite store.

    Needed when a previous run journaled its fragments but died before the
    final merge (or when ``resume`` finds every image already done).
    """
    if getattr(cfg, "storage", "sqlite") == "sqlite":
        db_path = store_path(cfg.dataset.out_dir)
        if db_path.exists():
            store = RunStore(db_path, lock=False, migrate_legacy=True)
            try:
                if store.annotation_count() > 0:
                    _export_store_detect(cfg, store, drop_stale_ontology)
                    return
            finally:
                store.release()
    _write_classes_txt(cfg)
    coco_path = Path(cfg.dataset.out_dir) / "annotations.json"
    journal_path = fragment_store_path(coco_path)
    fragments = fragment_store_lazy(
        journal_path, ontology_hash=_ontology_hash(cfg),
        ontology_order_hash=_ontology_order_hash(cfg),
        drop_stale=drop_stale_ontology,
    )
    stale_names = fragments.stale_names
    if not fragments and not stale_names:
        return
    categories = _detect_categories(cfg)
    if coco_path.exists() and not _coco_images_covered(
        coco_path, fragments, stale_names
    ):
        try:
            coco_merge_fragments_streamed(
                coco_path, fragments, categories, drop_names=stale_names
            )
        except json.JSONDecodeError:
            coco = _load_coco_or_recover(coco_path)
            coco["categories"] = categories
            if not coco.get("images") and not coco.get("annotations"):
                coco_write_from_fragments(coco_path, fragments, categories)
            else:
                apply_fragments_to_coco(coco, fragments, drop_names=stale_names)
                coco_save(coco, coco_path)
    else:
        coco_write_from_fragments(coco_path, fragments, categories)
    if getattr(fragments, "needs_rewrite", True):
        fragment_store_rewrite(journal_path, fragments)


def _task_extras_dict(extras_json: str) -> dict[str, Any]:
    try:
        data = json.loads(extras_json or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def ontology_mismatch_count(cfg: RunConfig, manifest: Manifest) -> int:
    """Detect records whose labels predate an ontology change."""
    current = _ontology_hash(cfg)
    current_order = _ontology_order_hash(cfg)
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["detect"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("ontology_hash") not in (None, current):
                count += 1
                continue
            stored_order = entry.get("ontology_order_hash")
            if stored_order is not None and stored_order != current_order:
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        if entry.get("status") != STATUS_DONE:
            continue
        if entry.get("ontology_hash") not in (None, current):
            count += 1
            continue
        # order_hash is absent on records written by older versions; those
        # keep the legacy order-insensitive check so upgrades don't false-positive
        stored_order = entry.get("ontology_order_hash")
        if stored_order is not None and stored_order != current_order:
            count += 1
    return count


def _depth_params_hash(cfg: RunConfig) -> str:
    """Hash label-affecting depth parameters (model/processing resolution/precision)."""
    data = {
        "model": cfg.depth.model,
        "process_res": cfg.depth.process_res,
        "half": cfg.depth.half,
    }
    jpeg_scale = getattr(cfg.depth, "jpeg_decode_scale", 1)
    if jpeg_scale != 1:
        data["jpeg_decode_scale"] = jpeg_scale
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def depth_params_mismatch_count(cfg: RunConfig, manifest: Manifest) -> int:
    """Done depth records produced with a different depth model/process_res/half."""
    current = _depth_params_hash(cfg)
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["depth"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("depth_params_hash") not in (None, current):
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("depth", {})
        if entry.get("status") != STATUS_DONE:
            continue
        # Records written by older versions have no hash; keep them compatible.
        if entry.get("depth_params_hash") not in (None, current):
            count += 1
    return count


def _ontology_hash(cfg: RunConfig) -> str:
    """Legacy order-insensitive ontology hash (kept for compatibility with
    manifests/journals written before ontology_order_hash existed)."""
    return hashlib.sha1(repr(sorted(cfg.detect.classes.items())).encode()).hexdigest()[:12]


def _ontology_order_hash(cfg: RunConfig) -> str:
    """Order-sensitive ontology hash.

    Class order assigns COCO category_ids, so reordering ``detect.classes``
    changes label semantics even though the set of classes is unchanged.
    """
    payload = [
        [name, v if isinstance(v, str) else v.model_dump()]
        for name, v in cfg.detect.classes.items()
    ]
    return hashlib.sha1(
        json.dumps(payload, ensure_ascii=False).encode()
    ).hexdigest()[:12]


def _detect_geometry_hash(cfg: RunConfig) -> str:
    """Hash geometry-affecting detect params (tracked separately so adding a
    field here does not invalidate hashes in existing manifests)."""
    data = {"polygon_simplify": cfg.detect.polygon_simplify}
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def _detect_params_hash(cfg: RunConfig) -> str:
    """Hash detect parameters that affect label content (not perf knobs)."""
    data = {
        "model": cfg.detect.model,
        "conf_thres": cfg.detect.conf_thres,
        "max_objects_per_prompt": cfg.detect.max_objects_per_prompt,
        "nms_iou": cfg.detect.nms_iou,
        "seg_format": cfg.detect.seg_format,
        "fuse_depth": cfg.detect.fuse_depth,
    }
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def detect_params_mismatch_count(cfg: RunConfig, manifest: Manifest) -> int:
    """Done detect records whose label-affecting params differ from current."""
    current = _detect_params_hash(cfg)
    current_geometry = _detect_geometry_hash(cfg)
    count = 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["detect"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != STATUS_DONE:
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("detect_params_hash") not in (None, current):
                count += 1
                continue
            stored_geometry = entry.get("detect_geometry_hash")
            if stored_geometry is not None and stored_geometry != current_geometry:
                count += 1
        return count
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        if entry.get("status") != STATUS_DONE:
            continue
        if entry.get("detect_params_hash") not in (None, current):
            count += 1
            continue
        stored_geometry = entry.get("detect_geometry_hash")
        if stored_geometry is not None and stored_geometry != current_geometry:
            count += 1
    return count


_PHASE_STATS_FILE = "run_stats.json"
_PHASE_STATS_LOCK = threading.Lock()


def _read_phase_stats(out_dir: str | Path) -> dict[str, dict[str, float]]:
    """Read phase stats from SQLite store when present, else run_stats.json."""
    db = store_path(out_dir)
    if db.exists():
        try:
            store = RunStore(db, lock=False, migrate_legacy=False)
            try:
                stats = store.read_phase_stats()
            finally:
                store.release()
            if stats:
                return stats
        except Exception:  # noqa: BLE001 - fall back to legacy file
            pass
    path = Path(out_dir) / _PHASE_STATS_FILE
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(tasks, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for task, entry in tasks.items():
        if not isinstance(entry, dict):
            continue
        processed = entry.get("processed")
        seconds = entry.get("seconds")
        if (
            isinstance(processed, (int, float))
            and isinstance(seconds, (int, float))
            and processed > 0 and seconds > 0
        ):
            out[str(task)] = {
                "processed": float(processed),
                "seconds": float(seconds),
            }
    return out


def _write_phase_stats(out_dir: str | Path, tasks: dict[str, dict[str, float]]) -> None:
    path = Path(out_dir) / _PHASE_STATS_FILE
    try:
        with atomic_write(path, prefix=".stats_", suffix=".json") as f:
            json.dump(
                {"version": 1, "tasks": tasks}, f,
                ensure_ascii=False, separators=(",", ":"),
            )
    except OSError:
        pass


def record_phase_stats(
    out_dir: str | Path, task: str, processed: int, seconds: float
) -> None:
    """Persist measured wall throughput for a phase (best effort).

    ``manifest.seconds`` only covers GPU inference, so ETA based on it is
    optimistic on decode/write-bound datasets (e.g. 4K PNG). Recording the
    actual phase wall time gives ``status`` a realistic per-image rate.
    """
    if processed <= 0 or seconds <= 0:
        return
    if store_path(out_dir).exists():
        try:
            store = RunStore(
                store_path(out_dir), lock=False, migrate_legacy=False
            )
            try:
                store.record_phase_stats(
                    str(task), int(processed), round(float(seconds), 4)
                )
            finally:
                store.release()
            return
        except Exception:  # noqa: BLE001 - fall back to legacy stats file
            pass
    with _PHASE_STATS_LOCK:
        tasks = _read_phase_stats(out_dir)
        tasks[str(task)] = {
            "processed": float(processed),
            "seconds": round(float(seconds), 4),
        }
        _write_phase_stats(out_dir, tasks)


def load_phase_wall_seconds(out_dir: str | Path) -> dict[str, float]:
    """Per-task wall seconds/image from ``run_stats.json`` (empty if absent)."""
    return {
        task: entry["seconds"] / entry["processed"]
        for task, entry in _read_phase_stats(out_dir).items()
    }


def _merge_phase_stats(shard_dirs: list[Path], root: Path) -> None:
    """Combine shard ``run_stats.json`` throughput into the root out_dir."""
    totals: dict[str, dict[str, float]] = {}
    for shard in shard_dirs:
        for task, entry in _read_phase_stats(shard).items():
            acc = totals.setdefault(task, {"processed": 0.0, "seconds": 0.0})
            acc["processed"] += entry["processed"]
            acc["seconds"] += entry["seconds"]
    if totals:
        # Replace (not accumulate) so re-running merge-shards stays idempotent.
        if store_path(root).exists():
            try:
                store = RunStore(
                    store_path(root), lock=False, migrate_legacy=False
                )
                try:
                    for task, entry in totals.items():
                        store.record_phase_stats(
                            task, int(entry["processed"]), entry["seconds"]
                        )
                finally:
                    store.release()
                return
            except Exception:  # noqa: BLE001
                pass
        with _PHASE_STATS_LOCK:
            _write_phase_stats(root, totals)


def _log_effective_phase(
    cfg: RunConfig,
    *,
    depth_engine: BaseEngine | None = None,
    detect_engine: BaseEngine | None = None,
    images: list[Path] | None = None,
    cpu_divisor: float = 1.0,
) -> None:
    """Print resolved auto batch/prefetch/worker values after engine load."""
    parts: list[str] = []
    if depth_engine is not None:
        try:
            pre_mode = _depth_preprocess_callable(depth_engine) is not None
            batch = _effective_depth_batch_size(cfg.depth, depth_engine, pre_mode)
            prefetch, workers = _effective_depth_prefetch(
                cfg.depth, pre_mode, images, cpu_divisor=cpu_divisor
            )
            parts.append(
                f"depth(batch={batch}, prefetch={prefetch}, "
                f"decode_workers={workers}, "
                f"write_workers={_effective_write_workers(cfg.depth, cpu_divisor=cpu_divisor)})"
            )
        except Exception:  # noqa: BLE001 - diagnostics must not break runs
            pass
    if detect_engine is not None:
        try:
            parts.append(
                f"detect(image_batch={_auto_image_batch(cfg, detect_engine)})"
            )
        except Exception:  # noqa: BLE001
            pass
    if parts:
        console.print("[dim]effective: " + "; ".join(parts) + "[/]")


def run_pipeline(
    cfg: RunConfig,
    tasks: list[str] | None = None,
    resume: bool = True,
    limit: int | None = None,
    redo_tasks: list[str] | None = None,
    force: bool = False,
    lock_timeout: float = 0.0,
    unload_engines: bool = True,
    shard_index: int = 0,
    shard_count: int = 1,
    exclude_dir: Path | None = None,
) -> RunReport:
    started = time.perf_counter()
    tasks = tasks or cfg.tasks
    if "detect" in tasks and not cfg.detect.classes:
        raise EngineError("detect task requires non-empty detect.classes in run.yaml")
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise ValueError(
            f"Invalid shard {shard_index}/{shard_count}: need 0 <= index < count"
        )
    if (
        str(getattr(cfg, "pipeline", "auto") or "auto").strip().lower() == "fused"
        and (
            shard_count > 1
            or getattr(cfg, "storage", "sqlite") != "sqlite"
        )
    ):
        raise EngineError(
            "pipeline: fused requires storage: sqlite and shard_count=1"
        )
    registry = ModelRegistry.load()
    images = scan_images(
        cfg.dataset.image_dir, cfg.dataset.patterns,
        exclude_dir=exclude_dir if exclude_dir is not None else cfg.dataset.out_dir,
    )
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No images found under {cfg.dataset.image_dir}")
    # Every sidecar output is derived from output_stem(); two sources that map
    # to the same stem (img.jpg vs img.png, or "a__b/c.png" vs "a/b__c.png")
    # would silently overwrite each other. Check the full selected list before
    # sharding so collisions spanning shards are caught too.
    raise_on_output_collisions(
        images, cfg.dataset.image_dir, action="running the pipeline"
    )
    if shard_count > 1:
        images = _balanced_shard(images, shard_index, shard_count)
        try:
            with atomic_write(
                Path(cfg.dataset.out_dir) / "shard_meta.json",
                prefix=".shard_", suffix=".json",
            ) as f:
                json.dump(
                    {"shard_index": int(shard_index),
                     "shard_count": int(shard_count),
                     "assigned": len(images)},
                    f, ensure_ascii=False, separators=(",", ":"),
                )
        except OSError:
            pass

    if getattr(cfg, "storage", "sqlite") == "sqlite":
        manifest = RunStore(
            store_path(cfg.dataset.out_dir),
            lock=True,
            lock_timeout=lock_timeout,
            legacy_out_dir=cfg.dataset.out_dir,
        )
    else:
        manifest = Manifest(
            out_paths(cfg.dataset.out_dir, images[0])["manifest"],
            lock=True,
            lock_timeout=lock_timeout,
        )
    if "detect" in tasks and hasattr(manifest, "set_categories"):
        manifest.set_categories(list(cfg.detect.classes))
    report = RunReport(total=len(images))

    # P1-7: --redo-detect clears detect statuses so resume re-runs them
    redo = set(redo_tasks or [])
    if redo:
        if hasattr(manifest, "delete_tasks"):
            manifest.delete_tasks(sorted(redo))
            manifest.save()
        else:
            for rec in manifest.records.values():
                for task in redo:
                    rec.get("tasks", {}).pop(task, None)
            manifest.save()

    shard_note = f" | shard: [cyan]{shard_index + 1}/{shard_count}[/]" if shard_count > 1 else ""
    depth_batch_display = (
        str(cfg.depth.batch_size)
        if "batch_size" in cfg.depth.model_fields_set else "auto"
    )
    console.print(
        f"[bold]AssistLabel[/] | images: [cyan]{len(images)}[/] | tasks: [cyan]{','.join(tasks)}[/] "
        f"| depth batch: [cyan]{depth_batch_display}[/] | parallel: [cyan]{cfg.parallel_tasks}[/] "
        f"| source: [cyan]{cfg.download.source}[/] | resume: {resume}{shard_note}"
    )
    columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )

    # Unified scheduler: resolves pending work per task from the state store
    # (SQLite WAL or legacy manifest), skipped count, and parallel policy.
    scheduler = UnifiedScheduler(build_work_plan(
        cfg, manifest, tasks, images, resume,
        can_parallel=lambda pending: _auto_parallel_allowed(cfg, tasks, pending),
    ))
    pending_by_task = scheduler.pending_by_task
    report.skipped = scheduler.plan.skipped

    preload_thread: threading.Thread | None = None
    preload_state: dict[str, Any] = {}

    try:
        # P2-2: cheap disk-space precheck, counting only images that still have
        # work to do so resuming a nearly-finished huge dataset is not blocked
        if not force:
            pending_precheck = [
                p for p in images
                if any(not (resume and manifest.is_done(str(p), t)) for t in tasks)
            ]
            est, detail = _estimate_output_bytes(
                cfg, pending_precheck, tasks, shard_count=shard_count
            )
            free = _disk_free_bytes(cfg.dataset.out_dir)
            if est > free:
                raise RuntimeError(
                    f"Estimated output ~{est / 1e9:.1f} GB{detail} exceeds "
                    f"{free / 1e9:.1f} GB free at {cfg.dataset.out_dir}. "
                    "Free space or rerun with --force."
                )
        # Refuse to mix labels from a different ontology/params; --redo-detect
        # clears stale statuses and reprocesses them cleanly.
        if resume:
            reasons = []
            stale_ont = stale_params = 0
            if "detect" in tasks:
                stale_ont = ontology_mismatch_count(cfg, manifest)
                stale_params = detect_params_mismatch_count(cfg, manifest)
                if stale_ont:
                    reasons.append(
                        f"{stale_ont} detect labels use a different "
                        "detect.classes definition"
                    )
                if stale_params:
                    reasons.append(
                        f"{stale_params} detect labels use different detect "
                        "parameters (conf_thres/nms/seg_format/fuse_depth/model)"
                    )
            stale_depth = 0
            if "depth" in tasks:
                stale_depth = depth_params_mismatch_count(cfg, manifest)
                if stale_depth:
                    reasons.append(
                        f"{stale_depth} depth maps use different depth "
                        "parameters (model/process_res/half)"
                    )
            if reasons:
                msg = "; ".join(reasons) + " in run.yaml. "
                hints = []
                if stale_ont or stale_params:
                    hints.append("Rerun with --redo-detect")
                if stale_depth:
                    hints.append("Rerun with --redo-depth")
                msg += (
                    " / ".join(hints)
                    + " to refresh them consistently."
                )
                raise RuntimeError(msg)
        if _should_use_fused_pipeline(
            cfg, tasks, pending_by_task, shard_count, manifest
        ):
            _run_single_process_fused(
                cfg, tasks, pending_by_task, manifest, report,
                registry, unload_engines, columns,
            )
            return report
        detect_pending = bool(pending_by_task.get("detect"))
        preload_ok = (
            "depth" in tasks and detect_pending
            and tasks.index("depth") < tasks.index("detect")
        )

        def _preload_detect_engine() -> None:
            try:
                preload_state["engine"] = _load_engine(
                    cfg, registry, cfg.detect.model, cfg.detect.device,
                    cfg.detect.half, cfg.download.source,
                    extra_params={
                        "prompt_batch": cfg.detect.prompt_batch,
                        "fast_preprocess": cfg.detect.fast_preprocess,
                        "compile": cfg.detect.compile,
                        "compile_mode": cfg.detect.compile_mode,
                        "validate_prompts": list(cfg.detect.class_prompts.values()),
                    },
                    announce=False,
                    pending_images=len(pending_by_task.get("detect", [])),
                )
            except Exception as exc:  # noqa: BLE001 - normal detect task retries/reports
                preload_state["error"] = exc
        if scheduler.parallel:
            # depth is CPU/write-heavy while detect is GPU-heavy; run both
            # phases concurrently (separate manifests entries are merged
            # through the thread-safe Manifest, outputs are disjoint).
            if cfg.detect.seg_format == "rle":
                _check_rle_dependency()
            depth_engine = _load_engine(
                cfg, registry, cfg.depth.model, cfg.depth.device,
                cfg.depth.half, cfg.download.source,
                extra_params={
                    "process_res": cfg.depth.process_res,
                    "compile": cfg.depth.compile,
                    "compile_mode": cfg.depth.compile_mode,
                },
                pending_images=len(pending_by_task["depth"]),
            )
            try:
                detect_engine = _load_engine(
                    cfg, registry, cfg.detect.model, cfg.detect.device,
                    cfg.detect.half, cfg.download.source,
                    extra_params={
                        "prompt_batch": cfg.detect.prompt_batch,
                        "fast_preprocess": cfg.detect.fast_preprocess,
                        "compile": cfg.detect.compile,
                        "compile_mode": cfg.detect.compile_mode,
                        "validate_prompts": list(cfg.detect.class_prompts.values()),
                    },
                    pending_images=len(pending_by_task["detect"]),
                )
            except BaseException:
                if unload_engines:
                    unload_all_engines()
                raise
            parallel_cpu = scheduler.cpu_divisor("depth")
            _log_effective_phase(
                cfg, depth_engine=depth_engine, detect_engine=detect_engine,
                images=pending_by_task["depth"], cpu_divisor=parallel_cpu,
            )
            shared_producer: _SharedDecodeProducer | None = None
            try:
                cancel_event = threading.Event()
                depth_consumer = detect_consumer = None
                # Decode/hash the union once and route each image to the
                # phases that still need it (also handles partially-resumed
                # parallel runs where pending lists differ).
                depth_pre = _depth_preprocess_callable(depth_engine)
                d_prefetch, d_workers = _effective_depth_prefetch(
                    cfg.depth, depth_pre is not None,
                    pending_by_task["depth"], cpu_divisor=parallel_cpu,
                )
                c_prefetch, c_workers = _effective_detect_prefetch(
                    cfg.detect, pending_by_task["detect"], cpu_divisor=parallel_cpu
                )
                union_images = list(dict.fromkeys(
                    list(pending_by_task["depth"])
                    + list(pending_by_task["detect"])
                ))
                depth_dev = getattr(depth_engine, "device", "")
                detect_dev = getattr(detect_engine, "device", "")
                gpu_device = (
                    depth_dev if _is_cuda_device(depth_dev) else detect_dev
                )
                shared_producer = _SharedDecodeProducer(
                    _schedule_depth_images(union_images, depth_engine),
                    d_prefetch, d_workers,
                    c_prefetch, c_workers,
                    preprocess=depth_pre,
                    decode_override=_make_gpu_jpeg_decoder(gpu_device),
                    depth_paths={str(p) for p in pending_by_task["depth"]},
                    detect_paths={str(p) for p in pending_by_task["detect"]},
                    png_backend=getattr(cfg, "png_backend", "auto"),
                )
                depth_consumer = _ProducerConsumer(
                    shared_producer, shared_producer.depth_q,
                    shared_producer.sentinel,
                )
                detect_consumer = _ProducerConsumer(
                    shared_producer, shared_producer.detect_q,
                    shared_producer.sentinel,
                )
                with Progress(*columns, console=console) as progress:
                    pid_depth = progress.add_task(
                        "depth", total=len(pending_by_task["depth"])
                    )
                    pid_detect = progress.add_task(
                        "detect", total=len(pending_by_task["detect"])
                    )
                    rep_depth = RunReport(total=len(pending_by_task["depth"]))
                    rep_detect = RunReport(total=len(pending_by_task["detect"]))

                    def _run_d() -> int:
                        t0 = time.perf_counter()
                        try:
                            return _run_depth_phase(
                                cfg, depth_engine, pending_by_task["depth"],
                                manifest, rep_depth, progress, pid_depth,
                                cancel_event=cancel_event,
                                producer=depth_consumer, cpu_divisor=parallel_cpu,
                            )
                        except BaseException:
                            cancel_event.set()
                            raise
                        finally:
                            record_phase_stats(
                                cfg.dataset.out_dir, "depth",
                                rep_depth.processed, time.perf_counter() - t0,
                            )

                    def _run_c() -> int:
                        t0 = time.perf_counter()
                        try:
                            return _run_detect_phase(
                                cfg, detect_engine, pending_by_task["detect"],
                                manifest, rep_detect, progress, pid_detect,
                                ontology_hash=_ontology_hash(cfg),
                                coco_path=Path(cfg.dataset.out_dir)
                                / "annotations.json",
                                drop_stale_ontology=("detect" in redo),
                                cancel_event=cancel_event,
                                producer=detect_consumer, cpu_divisor=parallel_cpu,
                            )
                        except BaseException:
                            cancel_event.set()
                            raise
                        finally:
                            record_phase_stats(
                                cfg.dataset.out_dir, "detect",
                                rep_detect.processed, time.perf_counter() - t0,
                            )

                    run_result = scheduler.run_parallel_phases(
                        {"depth": _run_d, "detect": _run_c},
                        cancel_event=cancel_event,
                    )
                    failures = run_result.failures
                    first_exc = run_result.first_exception
                    if failures.get("depth"):
                        progress.update(
                            pid_depth,
                            description=f"depth · {failures['depth']} failed",
                        )
                    if failures.get("detect"):
                        progress.update(
                            pid_detect,
                            description=f"detect · {failures['detect']} failed",
                        )
                    report.processed += rep_depth.processed + rep_detect.processed
                    report.failed += rep_depth.failed + rep_detect.failed
                    report.failures.extend(rep_depth.failures)
                    report.failures.extend(rep_detect.failures)
                    if first_exc is not None:
                        raise first_exc
            finally:
                if shared_producer is not None:
                    shared_producer.force_stop()
                if unload_engines:
                    unload_all_engines()
            return report
        for task in tasks:
            pending = pending_by_task.get(task, [])
            if not pending:
                if task == "detect" and (
                    getattr(cfg, "compat_exports", False)
                    or not hasattr(manifest, "export_coco")
                ):
                    # legacy/compat mode: materialize annotations.json from
                    # journal or store after an interrupted merge
                    rebuild_detect_coco(
                        cfg, drop_stale_ontology=("detect" in redo)
                    )
                continue
            # load OUTSIDE the Progress context: the bar must not render
            # while the model is still loading
            if task == "depth":
                engine = _load_engine(
                    cfg, registry, cfg.depth.model, cfg.depth.device,
                    cfg.depth.half, cfg.download.source,
                    extra_params={
                        "process_res": cfg.depth.process_res,
                        "compile": cfg.depth.compile,
                        "compile_mode": cfg.depth.compile_mode,
                    },
                    pending_images=len(pending),
                )
                # High-VRAM cards can hold both models: overlap detect model
                # loading with the depth phase instead of paying ~2s serially.
                # (Loading both models concurrently in threads was benchmarked
                # slower: safetensors/load_state_dict contend on the GIL and
                # torchvision/transformers concurrent imports can race.)
                if (
                    preload_ok
                    and preload_thread is None
                    and _can_preload_detect(engine)
                ):
                    if cfg.detect.seg_format == "rle":
                        _check_rle_dependency()
                    preload_state.clear()
                    preload_thread = threading.Thread(
                        target=_preload_detect_engine, daemon=True,
                        name="assistlabel-preload-detect",
                    )
                    preload_thread.start()
            elif task == "detect":
                if cfg.detect.seg_format == "rle":
                    _check_rle_dependency()  # fail before loading the model
                engine = _load_engine(
                    cfg, registry, cfg.detect.model, cfg.detect.device,
                    cfg.detect.half, cfg.download.source,
                    extra_params={
                        "prompt_batch": cfg.detect.prompt_batch,
                        "fast_preprocess": cfg.detect.fast_preprocess,
                        "compile": cfg.detect.compile,
                        "compile_mode": cfg.detect.compile_mode,
                        "validate_prompts": list(cfg.detect.class_prompts.values()),
                    },
                    pending_images=len(pending),
                )
            else:
                raise EngineError(f"Unknown task: {task}")

            if task == "depth":
                _log_effective_phase(
                    cfg, depth_engine=engine, images=pending
                )
            else:
                _log_effective_phase(cfg, detect_engine=engine)
            with Progress(*columns, console=console) as progress:
                pid = progress.add_task(task, total=len(pending))
                before_processed = report.processed
                phase_t0 = time.perf_counter()
                if task == "depth":
                    phase_failed = _run_depth_phase(
                        cfg, engine, pending, manifest, report, progress, pid
                    )
                else:
                    phase_failed = _run_detect_phase(
                        cfg, engine, pending, manifest, report, progress, pid,
                        ontology_hash=_ontology_hash(cfg),
                        coco_path=Path(cfg.dataset.out_dir) / "annotations.json",
                        drop_stale_ontology=("detect" in redo),
                    )
                record_phase_stats(
                    cfg.dataset.out_dir, task,
                    report.processed - before_processed,
                    time.perf_counter() - phase_t0,
                )
                if phase_failed:
                    progress.update(pid, description=f"{task} · {phase_failed} failed")
            # unload phase engines so the next phase can take the GPU (unless
            # the caller is a multi-config batch reusing loaded weights)
            preloaded_detect = False
            if preload_thread is not None:
                preload_thread.join()
                preload_thread = None
                preloaded_detect = preload_state.get("engine") is not None
            if unload_engines:
                if preloaded_detect:
                    # keep the preloaded detect engine for the next phase
                    _unload_engine(engine)
                else:
                    unload_all_engines()
    finally:
        if preload_thread is not None:
            preload_thread.join()
            preload_thread = None
        try:
            manifest.save()  # never lose resume state, even on Ctrl+C
            if (
                getattr(cfg, "compat_exports", False)
                and hasattr(manifest, "export_manifest")
            ):
                manifest.export_manifest(
                    Path(cfg.dataset.out_dir) / "manifest.jsonl"
                )
                if (
                    "detect" in tasks
                    and manifest.annotation_count() > 0
                    and not (
                        Path(cfg.dataset.out_dir) / "annotations.json"
                    ).exists()
                ):
                    _export_store_detect(
                        cfg, manifest,
                        drop_stale_ontology=("detect" in redo),
                    )
        finally:
            manifest.release()
            report.seconds = time.perf_counter() - started

    return report


def _fragments_from_coco(coco: dict) -> dict[str, dict]:
    """Fallback: reconstruct journal-style fragments from an existing COCO file."""
    images = {im.get("id"): im for im in coco.get("images", []) if isinstance(im, dict)}
    frags: dict[str, dict] = {}
    for im in images.values():
        name = im.get("file_name")
        if not name:
            continue
        frags[name] = {
            "image": {
                "file_name": name,
                "width": int(im.get("width", 0)),
                "height": int(im.get("height", 0)),
            },
            "annotations": [],
        }
    for ann in coco.get("annotations", []):
        im = images.get(ann.get("image_id"))
        if not im or im.get("file_name") not in frags:
            continue
        item = {k: v for k, v in ann.items() if k not in ("image_id", "id")}
        frags[im["file_name"]]["annotations"].append(item)
    return frags


def _shard_fragments(shard_dir: Path) -> dict[str, dict[str, Any]]:
    frags = fragment_store_load(shard_dir / "annotations.jsonl")
    if frags:
        return frags
    coco_path = shard_dir / "annotations.json"
    if coco_path.exists():
        try:
            return _fragments_from_coco(coco_load(coco_path))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _shard_active(shard_dir: Path) -> bool:
    """True if a shard process currently holds its manifest lock."""
    lock_path = shard_dir / "manifest.jsonl.lock"
    if not lock_path.exists():
        return False
    fh = open(lock_path, "a+")
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        fh.close()


def _estimate_merge_output_bytes(dirs: list[Path], root: Path) -> int:
    """Conservative free-space requirement for ``merge_shards``.

    Every shard's ``annotations.jsonl``/``annotations.json`` stays on disk
    while the root writes a merged ``annotations.json`` and a compacted
    ``annotations.jsonl``. The merged payload is roughly the sum of one
    annotation copy per shard (plus any existing root payload), and the root
    writes both aggregate and journal, hence the factor of two.
    """
    payload = 0
    for shard in dirs:
        sizes = []
        for name in ("annotations.jsonl", "annotations.json", "state.sqlite3"):
            try:
                sizes.append((shard / name).stat().st_size)
            except OSError:
                pass
        if sizes:
            payload += max(sizes)
    root_sizes = []
    for name in ("annotations.jsonl", "annotations.json", "state.sqlite3"):
        try:
            root_sizes.append((root / name).stat().st_size)
        except OSError:
            pass
    if root_sizes:
        payload += max(root_sizes)
    return int(payload) * 2


def _merge_shards_sqlite(
    cfg: RunConfig,
    dirs: list[Path],
    root: Path,
    lock_timeout: float = 0.0,
    cleanup: bool = False,
) -> dict:
    current_hash = _ontology_hash(cfg)
    current_order = _ontology_order_hash(cfg)
    store = RunStore(
        store_path(root), lock=True, lock_timeout=lock_timeout,
        legacy_out_dir=root,
    )
    merged_manifest = 0
    skipped_stale = 0
    depth_merged = 0
    try:
        if "detect" in cfg.tasks or cfg.detect.classes:
            store.set_categories(list(cfg.detect.classes))
        for shard in dirs:
            db = store_path(shard)
            if db.exists():
                recs, _anns, skipped = store.merge_from_store(
                    db, ontology_hash=current_hash,
                    ontology_order_hash=current_order, drop_stale=True,
                )
                merged_manifest += recs
                skipped_stale += skipped
            else:
                # legacy shard fallback: import manifest + journal/COCO files
                mpath = shard / "manifest.jsonl"
                if mpath.exists():
                    with open(mpath, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rec = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(rec, dict) and "image" in rec:
                                store.upsert_record(str(rec["image"]), rec)
                                merged_manifest += 1
                frags = _shard_fragments(shard)
                for name, frag in frags.items():
                    ont = frag.get("ontology_hash")
                    order = frag.get("ontology_order_hash")
                    if not (
                        ont in (None, current_hash)
                        and (order is None or order == current_order)
                    ):
                        skipped_stale += 1
                        continue
                    store.put_annotation(frag, image_key=None)
        _merge_phase_stats(dirs, root)
        depth_dst = root / "depth"
        for shard in dirs:
            sdep = shard / "depth"
            if not sdep.is_dir():
                continue
            for png in sorted(sdep.glob("*.png")):
                depth_dst.mkdir(parents=True, exist_ok=True)
                dst = depth_dst / png.name
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(png, dst)
                except OSError:
                    shutil.copy2(png, dst)
                depth_merged += 1
        if cfg.detect.classes:
            _write_classes_txt(cfg)
        if getattr(cfg, "compat_exports", False):
            store.export_manifest(root / "manifest.jsonl")
            if store.annotation_count() > 0:
                _export_store_detect(cfg, store, drop_stale_ontology=True)
        store.save()
        detect_images = store.annotation_count()
    finally:
        store.release()
    if cleanup:
        for shard in dirs:
            shutil.rmtree(shard, ignore_errors=True)
        try:
            (root / "shards").rmdir()
        except OSError:
            pass
    return {
        "shards": len(dirs),
        "manifest_images": merged_manifest,
        "detect_images": detect_images,
        "depth_pngs": depth_merged,
        "skipped_stale_fragments": skipped_stale,
        "cleaned": len(dirs) if cleanup else 0,
    }


def merge_shards(
    cfg: RunConfig,
    lock_timeout: float = 0.0,
    cleanup: bool = False,
    force: bool = False,
) -> dict:
    """Merge ``<out_dir>/shards/shard_*`` outputs into the root out_dir.

    Shards write complete per-shard layouts (manifest, journal/COCO, depth
    PNGs) so parallel GPU processes never contend on the root manifest lock.
    This merges them idempotently: manifest records, detect annotations, and
    depth PNGs (hard-linked where possible). Refuses to merge shards whose
    manifest lock is still held by an active process. Unless ``force`` is set,
    estimates the merged annotation output against free disk space first
    (shards keep their files until the merge succeeds).
    """
    root = Path(cfg.dataset.out_dir)
    shards_root = root / "shards"
    if not shards_root.is_dir():
        raise RuntimeError(f"No shard directory found: {shards_root}")
    dirs = [p for p in shards_root.iterdir() if p.is_dir() and p.name.startswith("shard_")]
    if not dirs:
        raise RuntimeError(f"No shard_* directories found under {shards_root}")

    def _shard_num(p: Path) -> int:
        try:
            return int(p.name.split("_", 1)[1])
        except (IndexError, ValueError):
            return 10**9

    dirs.sort(key=_shard_num)
    active = [p.name for p in dirs if _shard_active(p)]
    if active:
        raise RuntimeError(
            f"Shard(s) still running/locked: {', '.join(active)}. "
            "Wait for them to finish before merging."
        )
    if not force:
        need = _estimate_merge_output_bytes(dirs, root)
        free = _disk_free_bytes(root)
        if need > free:
            raise RuntimeError(
                f"Estimated merge output ~{need / 1e9:.1f} GB exceeds "
                f"{free / 1e9:.1f} GB free at {root} (shard files remain until "
                "merge succeeds). Free space or rerun with --force."
            )
    if getattr(cfg, "storage", "sqlite") == "sqlite" and any(
        store_path(shard).exists() for shard in dirs
    ):
        return _merge_shards_sqlite(
            cfg, dirs, root, lock_timeout=lock_timeout, cleanup=cleanup
        )
    manifest_path = out_paths(root, "x")["manifest"]
    manifest = Manifest(manifest_path, lock=True, lock_timeout=lock_timeout)
    merged_manifest = 0
    depth_merged = 0
    fragments = MergedFragmentStore()
    skipped_stale = 0
    try:
        for shard in dirs:
            mpath = shard / "manifest.jsonl"
            if mpath.exists():
                with open(mpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict) and "image" in rec:
                            manifest.records[rec["image"]] = rec
                            merged_manifest += 1

        # detect journal / COCO fragments (root + shards filtered by ontology)
        root_coco_path = root / "annotations.json"
        root_journal = fragment_store_path(root_coco_path)
        current_hash = _ontology_hash(cfg)
        current_order_hash = _ontology_order_hash(cfg)

        def _allowed(h, order_h) -> bool:
            return h in (None, current_hash) and (
                order_h is None or order_h == current_order_hash
            )

        def _add_lazy(store) -> None:
            nonlocal skipped_stale
            for name in store:
                ont, order, *_meta = store.entry_meta(name)
                if not _allowed(ont, order):
                    skipped_stale += 1
                    continue
                fragments.put_lazy(name, store)

        def _add_dict(frags: dict[str, dict]) -> None:
            nonlocal skipped_stale
            for name, frag in frags.items():
                if not _allowed(
                    frag.get("ontology_hash"), frag.get("ontology_order_hash")
                ):
                    skipped_stale += 1
                    continue
                fragments.put_fragment(name, frag)

        root_store = fragment_store_lazy(root_journal)
        if len(root_store):
            _add_lazy(root_store)
        elif root_coco_path.exists():
            try:
                _add_dict(_fragments_from_coco(coco_load(root_coco_path)))
            except (json.JSONDecodeError, OSError):
                pass
        for shard in dirs:
            shard_store = fragment_store_lazy(shard / "annotations.jsonl")
            if len(shard_store):
                _add_lazy(shard_store)
            else:
                _add_dict(_shard_fragments(shard))
        if len(fragments):
            # Write the aggregate before compacting the journal: merged lazy
            # entries for existing root fragments point at byte offsets in the
            # current root journal, which a rewrite would invalidate.
            coco_write_from_fragments(
                root_coco_path, fragments, _detect_categories(cfg)
            )
            fragment_store_rewrite(root_journal, fragments)
            _write_classes_txt(cfg)

        _merge_phase_stats(dirs, root)
        # depth PNGs: hard-link into root/depth (fallback copy across volumes)
        depth_dst = root / "depth"
        for shard in dirs:
            sdep = shard / "depth"
            if not sdep.is_dir():
                continue
            for png in sorted(sdep.glob("*.png")):
                depth_dst.mkdir(parents=True, exist_ok=True)
                dst = depth_dst / png.name
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(png, dst)
                except OSError:
                    shutil.copy2(png, dst)
                depth_merged += 1
        # publish merged manifest only after annotations/depth succeeded
        manifest.save()
    finally:
        manifest.release()

    if cleanup:
        for shard in dirs:
            shutil.rmtree(shard, ignore_errors=True)
        try:
            shards_root.rmdir()
        except OSError:
            pass

    return {
        "shards": len(dirs),
        "manifest_images": merged_manifest,
        "detect_images": len(fragments),
        "depth_pngs": depth_merged,
        "skipped_stale_fragments": skipped_stale,
        "cleaned": len(dirs) if cleanup else 0,
    }

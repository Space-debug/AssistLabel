"""Inference engine abstraction: lazy loading, unload for GPU sharing.

All engines take/return **numpy** arrays: RGB uint8 images in, plain dicts /
dataclasses out. Torch / SAM3 / transformers imports happen inside ``load()``
so the package stays importable (and testable) on machines without GPU deps.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np


class DepthResult(TypedDict):
    """Depth engine output contract (full-resolution meters + metadata)."""

    depth_m: np.ndarray
    meta: dict[str, Any]


@dataclass
class Detection:
    """One instance result. Coordinates are xyxy floats in image space."""

    label: str
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray | None = None  # bool (H, W), image-sized (or ROI if mask_bbox set)
    extra: dict = field(default_factory=dict)
    # When set, ``mask`` is a cropped ROI and this is its (x0, y0, x1, y1)
    # location in the full image. Keeps queued detections compact without
    # changing the full-mask contract for engines/consumers that don't crop.
    mask_bbox: tuple[int, int, int, int] | None = None


class EngineError(RuntimeError):
    """Raised when an engine's heavy dependencies are missing or fail."""


def crop_detection_masks(dets: list[Detection], h: int, w: int) -> None:
    """Replace full-image bool masks with tight ROI crops, in place.

    Runs after inference and before futures enter write queues, so queued
    detections keep only the object's pixels instead of a full HxW bool buffer
    (2MB at 1080p, 8.3MB at 4K per instance). The full-frame coordinate system
    is preserved via ``Detection.mask_bbox``.
    """
    for det in dets:
        mask = det.mask
        if mask is None or getattr(det, "mask_bbox", None) is not None:
            continue
        arr = np.asarray(mask)
        if arr.ndim != 2 or arr.shape != (h, w):
            continue
        if arr.dtype != np.bool_:
            arr = arr > 0
        rows = np.flatnonzero(arr.any(axis=1))
        if rows.size == 0:
            det.mask = np.zeros((0, 0), dtype=bool)
            det.mask_bbox = (0, 0, 0, 0)
            continue
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        cols = np.flatnonzero(arr[y0:y1].any(axis=0))
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        det.mask = np.array(arr[y0:y1, x0:x1], dtype=bool, copy=True)
        det.mask_bbox = (x0, y0, x1, y1)


class BaseEngine(ABC):
    """Lazily-loaded inference engine; unload() frees GPU memory so a second
    engine can reuse the card (depth -> detect serial execution)."""

    name: str = "base"

    @abstractmethod
    def load(self, device: str = "cuda", half: bool = False, source: str = "auto") -> None: ...

    @abstractmethod
    def infer(self, image_rgb: np.ndarray, **params) -> Any: ...

    def infer_batch(self, images_rgb: list[np.ndarray], **params) -> list[Any]:
        """Batch inference. Default: sequential loop; engines with true batch
        support (GPU) override this."""
        return [self.infer(img, **params) for img in images_rgb]

    def batch_key(self, image_rgb: np.ndarray) -> tuple[int, int]:
        """Grouping key for batch inference.

        The pipeline only batches consecutive images with the same key.
        Engines that resize/pad a batch to a common shape must override this
        so images that would be cropped together never share a batch.
        """
        return image_rgb.shape[:2]

    def unload(self) -> None:  # pragma: no cover - trivial
        pass


def require(import_error: ImportError, package: str, hint: str) -> EngineError:
    return EngineError(
        f"Missing dependency '{package}' ({import_error}). {hint}"
    )


def configure_compile_cache() -> str | None:
    """Point torch.compile's Inductor cache at a persistent per-user dir.

    Without this, compiled kernels can be re-generated after /tmp cleanup or
    across processes; keeping one cache directory makes repeat runs reuse
    compiled graphs (still requires torch/triton version match). Honors an
    existing ``TORCHINDUCTOR_CACHE_DIR``.
    """
    if os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        return os.environ["TORCHINDUCTOR_CACHE_DIR"]
    try:
        from pathlib import Path

        cache = Path.home() / ".cache" / "assistlabel" / "torchinductor"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache)
        return str(cache)
    except OSError:
        return None


def compile_ready_marker(kind: str):
    """Marker file recording that a compiled graph for ``kind`` is cached."""
    from pathlib import Path

    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    base = (
        Path(cache)
        if cache
        else Path.home() / ".cache" / "assistlabel" / "torchinductor"
    )
    return base / f".assistlabel_compile_ready_{kind}"


def compile_cache_ready(kind: str) -> bool:
    """True when a previous run successfully populated compiled graphs."""
    try:
        return compile_ready_marker(kind).exists()
    except OSError:
        return False


def mark_compile_ready(kind: str) -> None:
    """Best-effort write of the compiled-cache-ready marker."""
    try:
        marker = compile_ready_marker(kind)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except OSError:
        pass


def compile_setting(params: dict | None, env_default: bool) -> bool:
    """Explicit engine ``compile`` param wins over the env-var default."""
    if isinstance(params, dict) and params.get("compile") is not None:
        value = params["compile"]
        if isinstance(value, str) and value.strip().lower() == "auto":
            return bool(env_default)
        return bool(value)
    return bool(env_default)


def compile_mode_setting(params: dict | None, env_default: str = "default") -> str:
    """Explicit engine ``compile_mode`` > ASSISTLABEL_COMPILE_MODE > default."""
    if isinstance(params, dict) and params.get("compile_mode"):
        return str(params["compile_mode"]).strip() or env_default
    value = os.environ.get("ASSISTLABEL_COMPILE_MODE", "").strip()
    return value or env_default


def weight_dtype(torch, device: str, half: bool):
    """Model weight dtype for the requested precision.

    ``half=True`` means **bf16** on CUDA, not fp16: bf16 has the same exponent
    range as fp32, so depth / box regression cannot overflow or underflow.
    Compute kernels already run under bf16 autocast in both engines; this only
    halves the resident weight footprint (~2.4 GB saved for DA3-Metric-L+SAM3).
    """
    if half and device == "cuda":
        return torch.bfloat16
    return torch.float32

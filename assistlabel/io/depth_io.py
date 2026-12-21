"""Depth map I/O: 16-bit PNG (mm) primary format and pseudo-color
visualization. KITTI-style convention: depth_m = pixel / 1000, invalid = 0.

All file I/O goes through encode/tofile + fromfile/imdecode: plain
cv2.imread/imwrite fail silently on Windows paths containing non-ASCII
characters (e.g. Chinese dataset folder names).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import atomic_write

DEPTH_SCALE = 1000.0  # mm per meter
MAX_UINT16 = 65535  # clip at 65.5 m


def quantize_m_to_uint16(
    depth_m: np.ndarray, valid: np.ndarray | None = None, *, inplace: bool = False
) -> np.ndarray:
    """Float meters -> uint16 millimeters, invalid (NaN/negative) -> 0.

    ``valid`` may supply a precomputed ``np.isfinite(depth_m) & (depth_m > 0)``
    mask (the depth writer already computes it for its sanity checks).
    ``inplace`` reuses a writable C-contiguous float32 input array instead of
    copying it (the array is mutated; used by the depth write workers which own
    the freshly upsized map and no longer need the float values).
    """
    # In-place ops on one copy avoid the 4 full-size temporary arrays of the
    # naive np.where/np.clip/np.rint/astype chain (~2.5x faster).
    can_reuse = (
        inplace
        and isinstance(depth_m, np.ndarray)
        and depth_m.dtype == np.float32
        and depth_m.flags["C_CONTIGUOUS"]
        and depth_m.flags["WRITEABLE"]
    )
    d = depth_m if can_reuse else np.array(depth_m, dtype=np.float32, copy=True)
    if valid is None:
        valid = np.isfinite(d) & (d > 0)
    d *= DEPTH_SCALE
    d[~valid] = 0.0
    np.clip(d, 0.0, MAX_UINT16, out=d)
    np.rint(d, out=d)
    return d.astype(np.uint16)


def dequantize_uint16_to_m(depth_u16: np.ndarray) -> np.ndarray:
    """uint16 millimeters -> float32 meters; zeros stay zero (invalid)."""
    return np.asarray(depth_u16, dtype=np.float32) / DEPTH_SCALE


def imread_unchanged(path: str | Path) -> np.ndarray | None:
    """cv2.imread equivalent that works on Windows non-ASCII paths.

    Returns None when the file cannot be decoded (mirrors cv2 behavior).
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def imwrite_safe(path: str | Path, img: np.ndarray, params: list | None = None) -> None:
    """cv2.imwrite equivalent that works on Windows non-ASCII paths.

    Writes to a temporary file in the destination directory and atomically
    replaces the target, so a crash or full disk never leaves a torn image
    file visible at the final path.
    """
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    with atomic_write(path, "wb", prefix=".img_", suffix=path.suffix) as f:
        buf.tofile(f)


def save_depth_png(
    depth_m: np.ndarray, path: str | Path, compression: int = 1,
    valid: np.ndarray | None = None, *, inplace: bool = False,
) -> None:
    """Write depth as 16-bit PNG (uint16 millimeters).

    ``compression`` maps to cv2.IMWRITE_PNG_COMPRESSION (0=fastest/largest,
    9=smallest/slowest); default 1 + RLE strategy is the measured sweet spot
    (~53ms, 0.64MB per 1080p map; level 3 is ~2x slower for ~10% less size).
    ``inplace`` lets the caller's float array be reused for quantization.
    """
    params = [int(cv2.IMWRITE_PNG_COMPRESSION), int(compression)]
    if compression >= 1 and hasattr(cv2, "IMWRITE_PNG_STRATEGY_RLE"):
        params += [
            int(cv2.IMWRITE_PNG_STRATEGY),
            int(cv2.IMWRITE_PNG_STRATEGY_RLE),
        ]
    imwrite_safe(
        path,
        quantize_m_to_uint16(depth_m, valid=valid, inplace=inplace),
        params,
    )


def read_depth_png(path: str | Path) -> np.ndarray:
    """Read a 16-bit depth PNG back as float32 meters (invalid = 0)."""
    raw = imread_unchanged(path)
    if raw is None:
        raise IOError(f"Failed to read depth PNG: {path}")
    if raw.ndim == 3:  # defensive: some writers store 3x8bit
        raw = raw[:, :, 0]
    if raw.dtype != np.uint16:
        raise ValueError(f"{path}: expected uint16 depth PNG, got {raw.dtype}")
    return dequantize_uint16_to_m(raw)


def pseudocolor(depth_m: np.ndarray, valid_only: bool = True) -> np.ndarray:
    """Turbo pseudo-color visualization (BGR uint8). Normalization uses the
    1st-99th percentile of valid pixels so outliers don't wash out the image."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    if valid_only and valid.any():
        lo, hi = np.percentile(d[valid], [1, 99])
        if hi - lo < 1e-6:
            hi = lo + 1.0
    else:
        lo, hi = float(np.nanmin(d)), float(np.nanmax(d))
    norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    norm[~valid] = 0.0
    u8 = (norm * 255).astype(np.uint8)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(u8, colormap)


def pseudocolor_u16(raw: np.ndarray, valid_only: bool = True) -> np.ndarray:
    """Turbo pseudo-color directly from uint16 mm depth (no float32 copy).

    Used by ``depth_viz`` to avoid dequantizing the full map to float32: the
    percentile range is sampled and OpenCV scales straight to uint8.
    """
    arr = np.asarray(raw)
    valid = arr > 0
    lo_i, hi_i = None, None
    if valid_only and valid.any():
        flat = arr.ravel()
        step = max(1, flat.size // 262144)
        sample = flat[::step]
        sample = sample[sample > 0]
        if sample.size:
            lo_i, hi_i = np.percentile(sample, [1, 99])
    if lo_i is None:
        if arr.size:
            lo_i, hi_i = arr.min(), arr.max()
        else:
            lo_i, hi_i = 0, 1
    lo, hi = float(lo_i), float(hi_i)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    scale = 255.0 / max(hi - lo, 1e-6)
    u8 = cv2.convertScaleAbs(arr, alpha=scale, beta=-lo * scale)
    if u8.dtype != np.uint8:
        u8 = np.clip(u8, 0, 255).astype(np.uint8)
    if valid_only:
        u8[~valid] = 0
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(u8, colormap)

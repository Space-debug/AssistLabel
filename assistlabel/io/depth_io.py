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


_PNG_STRATEGIES = {
    name: getattr(cv2, attr)
    for name, attr in (
        ("default", "IMWRITE_PNG_STRATEGY_DEFAULT"),
        ("filtered", "IMWRITE_PNG_STRATEGY_FILTERED"),
        ("huffman", "IMWRITE_PNG_STRATEGY_HUFFMAN_ONLY"),
        ("rle", "IMWRITE_PNG_STRATEGY_RLE"),
        ("fixed", "IMWRITE_PNG_STRATEGY_FIXED"),
    )
    if hasattr(cv2, attr)
}


def resolve_png_strategy(depth_m: np.ndarray, strategy: str = "auto") -> str:
    """Pick a PNG zlib strategy; ``auto`` adapts to depth-map smoothness.

    Benchmarks on 16-bit depth (1080p) showed default/filtered compression=1
    is faster and smaller on smooth maps (~46ms/0.56MB vs RLE 64ms/0.95MB),
    while RLE is faster on high-entropy/noisy maps (~97ms vs 159ms). Auto
    samples adjacent differences to pick without extra full-image passes.
    """
    name = str(strategy or "auto").strip().lower()
    if name != "auto":
        return name if name in _PNG_STRATEGIES else "default"
    try:
        arr = np.asarray(depth_m)
        if arr.ndim != 2 or arr.size == 0:
            return "default"
        step_y = max(1, arr.shape[0] // 128)
        step_x = max(1, arr.shape[1] // 128)
        grid = np.asarray(arr[::step_y, ::step_x], dtype=np.float64)
        valid = np.isfinite(grid) & (grid > 0)
        if int(valid.sum()) < 16 or grid.shape[1] < 2:
            return "default"
        diffs = np.abs(np.diff(grid, axis=1))
        diffs = diffs[np.isfinite(diffs) & valid[:, 1:]]
        if diffs.size == 0:
            return "default"
        return "rle" if float(np.median(diffs)) > 0.25 else "default"
    except Exception:  # noqa: BLE001 - never let strategy selection fail a write
        return "default"


def save_depth_png(
    depth_m: np.ndarray, path: str | Path, compression: int = 1,
    valid: np.ndarray | None = None, *, inplace: bool = False,
    strategy: str = "auto",
) -> None:
    """Write depth as 16-bit PNG (uint16 millimeters).

    ``compression`` maps to cv2.IMWRITE_PNG_COMPRESSION (0=fastest/largest,
    9=smallest/slowest); ``strategy`` is auto/default/rle/filtered/huffman/fixed
    (auto picks default for smooth depth, RLE for noisy/high-entropy maps).
    ``inplace`` lets the caller's float array be reused for quantization.
    """
    params = [int(cv2.IMWRITE_PNG_COMPRESSION), int(compression)]
    chosen = resolve_png_strategy(depth_m, strategy)
    if (
        compression >= 1 and chosen != "default"
        and chosen in _PNG_STRATEGIES
    ):
        params += [
            int(cv2.IMWRITE_PNG_STRATEGY),
            int(_PNG_STRATEGIES[chosen]),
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

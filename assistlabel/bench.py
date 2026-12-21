"""Reproducible performance micro-benchmarks and regression gate.

Usage::

    python -m assistlabel.bench --baseline benchmarks/baseline.json
    python -m assistlabel.bench --json bench.json --quick

Each benchmark reports milliseconds per operation (lower is better). With
``--baseline`` current values are compared against the recorded baseline and
the process exits 1 when any metric regresses by more than ``--tolerance``
(default 25%). ``--update-baseline`` writes the current results as the new
baseline. GPU/torch-only metrics are skipped when torch is unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _time_ms(fn, repeats: int, warmup: int = 1) -> float:
    """Best-of-N timing in milliseconds.

    Minimum is much less sensitive to OS scheduling/CPU migration jitter than
    median for sub-millisecond microbenchmarks; a real regression raises all
    samples and still trips the gate.
    """
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(min(times)), 3)


def _bench_decode_jpeg(tmp: Path, quick: bool, results: dict[str, float]) -> None:
    rng = np.random.default_rng(0)
    h, w = (480, 640) if quick else (1080, 1920)
    # Smooth gradient + low noise, representative of camera frames
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty((h, w, 3), dtype=np.uint8)
    base = (xx / max(w - 1, 1) * 120 + yy / max(h - 1, 1) * 80)
    for c in range(3):
        img[..., c] = np.clip(base + c * 20 + rng.normal(0, 4, (h, w)), 0, 255)
    path = tmp / "frame.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = path.read_bytes()
    repeats = 20 if quick else 12
    results["jpeg_decode_ms"] = _time_ms(
        lambda: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR),
        repeats,
    )


def _bench_depth_png(tmp: Path, quick: bool, results: dict[str, float]) -> None:
    from .io.depth_io import save_depth_png

    h, w = (240, 320) if quick else (1080, 1920)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    smooth = 1.0 + 8.0 * (xx / max(w - 1, 1) + yy / max(h - 1, 1))
    rng = np.random.default_rng(0)
    noise = (1.0 + rng.random((h, w), dtype=np.float32) * 20.0)
    for name, arr in (("smooth", smooth), ("noisy", noise)):
        out = tmp / f"{name}.png"
        results[f"depth_png_{name}_encode_ms"] = _time_ms(
            lambda a=arr, o=out: save_depth_png(
                a, o, compression=1, strategy="auto"
            ),
            5 if quick else 4,
            warmup=0,
        )


def _bench_rle_roi(tmp: Path, quick: bool, results: dict[str, float]) -> None:
    from .io.annotations import rle_encode_roi

    rng = np.random.default_rng(0)
    cases = []
    n = 10 if quick else 30
    for _ in range(n):
        h = 360 if quick else 720
        w = 480 if quick else 1080
        x0 = int(rng.integers(0, w // 3))
        y0 = int(rng.integers(0, h // 3))
        x1 = int(rng.integers(x0 + w // 4, w + 1))
        y1 = int(rng.integers(y0 + h // 4, h + 1))
        roi = rng.random((y1 - y0, x1 - x0)) > 0.55
        cases.append((roi, (x0, y0, x1, y1), h, w))
    results["rle_roi_ms"] = _time_ms(
        lambda: [rle_encode_roi(m, b, h, w) for m, b, h, w in cases],
        3 if quick else 5,
        warmup=0,
    )


def _bench_viz_preview(tmp: Path, quick: bool, results: dict[str, float]) -> None:
    from .core.config import RunConfig
    from .io.annotations import coco_empty_store, coco_save, coco_upsert_image
    from .runner import build_viz

    n_imgs = 2 if quick else 4
    h, w = (240, 320) if quick else (720, 1280)
    max_side = 160 if quick else 640
    raw = tmp / "raw"
    raw.mkdir()
    coco = coco_empty_store(["car"])
    for i in range(n_imgs):
        name = f"img{i}.png"
        cv2.imwrite(str(raw / name), np.zeros((h, w, 3), np.uint8))
        iid = coco_upsert_image(coco, name, w, h)
        for j in range(3):
            x0 = w * (0.1 + 0.2 * j)
            y0 = h * 0.2
            x1 = x0 + w * 0.25
            y1 = h * 0.8
            poly = [[x0, y0, x1, y0, x1, y1, x0, y1]]
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": iid,
                "category_id": 1, "segmentation": poly,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": (x1 - x0) * (y1 - y0),
                "iscrowd": 0, "score": 0.9,
            })
    out = tmp / "out"
    out.mkdir()
    coco_save(coco, out / "annotations.json")
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(out)},
        "tasks": ["detect"],
        "depth": {"model": "mock-depth", "device": "cpu"},
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    })
    results["viz_preview_ms"] = _time_ms(
        lambda: build_viz(cfg, ["semantic", "detect"], max_side=max_side),
        3 if quick else 4,
        warmup=1,
    )


def _bench_roi_interpolation(quick: bool, results: dict[str, float]) -> None:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return
    from .engines.sam3 import Sam3Engine

    h, w = (270, 480) if quick else (1080, 1920)
    lh, lw = (12, 16) if quick else (48, 64)
    probs = torch.sigmoid(torch.randn(2, lh, lw))
    bboxes = [(0, 0, w, h), (w // 8, h // 8, w * 7 // 8, h * 7 // 8)]
    engine = Sam3Engine("x")
    engine._torch = torch
    engine.device = "cuda"  # exercise GPU-crop path on CPU tensors

    def full_interp():
        out = []
        for j, bbox in enumerate(bboxes):
            ups = torch.nn.functional.interpolate(
                probs[j:j + 1, None], size=(h, w),
                mode="bilinear", align_corners=False,
            )[0, 0]
            x0, y0, x1, y1 = bbox
            out.append((ups[y0:y1, x0:x1] > 0.5, bbox))
        return out

    def tiled():
        return engine._mask_rois_from_probs(probs, h, w, bboxes)

    new = tiled()
    old = full_interp()
    for (m1, b1), (m2, b2) in zip(new, old):
        if (m1 is None) != (m2 is None):
            raise RuntimeError("ROI interpolation mismatch in benchmark")
        if m1 is not None and (b1 != b2 or not torch.equal(m1, m2)):
            raise RuntimeError("ROI interpolation mismatch in benchmark")
    # Sub-millisecond operations: time batches of calls to reduce timer/OS
    # jitter; min-of-batches keeps the regression gate stable on shared hosts.
    batch = 5 if quick else 10

    def batch_ms(fn) -> float:
        return _time_ms(lambda: [fn() for _ in range(batch)], 5, warmup=1) / batch

    results["roi_mask_full_interp_ms"] = round(batch_ms(full_interp), 4)
    results["roi_mask_crop_ms"] = round(batch_ms(tiled), 4)


def _bench_manifest(tmp: Path, quick: bool, results: dict[str, float]) -> None:
    from .core.pipeline import Manifest

    n = 2000 if quick else 10000
    path = tmp / "manifest.jsonl"
    manifest = Manifest(path)
    for i in range(n):
        manifest.mark(
            f"/tmp/img_{i}.jpg", "detect", "done", seconds=0.1,
            n_objects=3, model="sam3",
        )
    results["manifest_save_ms"] = _time_ms(manifest.save, 3, warmup=0)


def run_benchmarks(quick: bool = False) -> dict[str, Any]:
    """Run the micro-benchmark suite and return ``{metrics, env}``."""
    results: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="assistlabel_bench_") as td:
        tmp = Path(td)
        _bench_decode_jpeg(tmp, quick, results)
        _bench_depth_png(tmp, quick, results)
        _bench_rle_roi(tmp, quick, results)
        _bench_viz_preview(tmp, quick, results)
        _bench_roi_interpolation(quick, results)
        _bench_manifest(tmp, quick, results)
    return {
        "metrics": results,
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "quick": bool(quick),
        },
    }


def compare_with_baseline(
    current: dict[str, float], baseline: dict[str, float], tolerance: float = 0.25
) -> list[str]:
    """Return regression descriptions (empty when all metrics are within tolerance)."""
    regressions = []
    for name, value in current.items():
        if name not in baseline:
            continue
        base = float(baseline[name])
        if base <= 0:
            continue
        limit = base * (1.0 + max(0.0, float(tolerance)))
        if float(value) > limit:
            pct = (float(value) / base - 1.0) * 100.0
            regressions.append(
                f"{name}: {value:.3f}ms vs baseline {base:.3f}ms "
                f"(+{pct:.1f}% > tolerance {tolerance * 100:.0f}%)"
            )
    return regressions


def _load_baseline(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "metrics" in data:
        return {str(k): float(v) for k, v in data["metrics"].items()}
    return {str(k): float(v) for k, v in data.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller sizes, faster run")
    parser.add_argument("--json", dest="json_out", help="write results JSON to file")
    parser.add_argument("--baseline", help="baseline JSON to compare against")
    parser.add_argument(
        "--update-baseline", action="store_true",
        help="write current metrics to --baseline (no comparison)",
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.25,
        help="allowed regression fraction vs baseline (default 0.25 = 25%%)",
    )
    args = parser.parse_args(argv)
    result = run_benchmarks(quick=args.quick)
    metrics = result["metrics"]
    for name, value in metrics.items():
        print(f"{name:34s} {value:10.3f} ms")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.update_baseline:
        if not args.baseline:
            parser.error("--update-baseline requires --baseline PATH")
        target = Path(args.baseline)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Baseline written -> {target}")
        return 0
    if args.baseline:
        base_path = Path(args.baseline)
        if not base_path.exists():
            print(f"Baseline not found: {base_path}")
            return 2
        regressions = compare_with_baseline(
            metrics, _load_baseline(base_path), args.tolerance
        )
        if regressions:
            print("Performance regressions:")
            for line in regressions:
                print(f"  - {line}")
            return 1
        print("No performance regressions vs baseline.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

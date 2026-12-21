"""Regression tests for optional PNG backend and depth JPEG reduced decode."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from assistlabel import runner as runner_mod
from assistlabel.core.config import RunConfig, load_run_config
from assistlabel.io.dataset import file_hash
from assistlabel.io.depth_io import (
    decode_png_rgb,
    imread_unchanged,
    read_depth_png,
    resolve_png_backend,
    save_depth_png,
)


def test_png_backend_config_validation_and_fallback(monkeypatch):
    monkeypatch.delenv("ASSISTLABEL_PNG_BACKEND", raising=False)
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "png_backend": "opencv",
        "depth": {"model": "mock-depth", "jpeg_decode_scale": 2},
    })
    assert cfg.png_backend == "opencv"
    assert cfg.depth.jpeg_decode_scale == 2
    assert resolve_png_backend("opencv") == "opencv"
    monkeypatch.setattr(
        "assistlabel.io.depth_io.imagecodecs_available", lambda: False
    )
    assert resolve_png_backend("auto") == "opencv"
    assert resolve_png_backend("imagecodecs") == "opencv"
    with pytest.raises(ValueError, match="png_backend"):
        RunConfig.model_validate({
            "dataset": {"image_dir": "raw", "out_dir": "out"},
            "png_backend": "bogus",
        })
    for bad in (0, 3, 5, "maybe"):
        with pytest.raises(Exception, match="jpeg_decode_scale"):
            RunConfig.model_validate({
                "dataset": {"image_dir": "raw", "out_dir": "out"},
                "depth": {"jpeg_decode_scale": bad},
            })
    cfg2 = RunConfig.model_validate({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "depth": {"jpeg_decode_scale": "auto"},
    })
    assert cfg2.depth.jpeg_decode_scale == "auto"


def test_reduced_jpeg_decoder_dimensions_and_digest(tmp_path):
    path = tmp_path / "a.jpg"
    img = np.zeros((60, 80, 3), np.uint8)
    img[:, :40] = (10, 40, 200)  # BGR
    img[:, 40:] = (200, 30, 5)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    dec = runner_mod._make_reduced_jpeg_decoder(40, "auto")
    rgb, digest = dec(path)
    assert rgb.shape == (30, 40, 3)
    assert getattr(rgb, "_assistlabel_original_size") == (60, 80)
    assert digest == file_hash(path) or len(digest) == 16
    assert isinstance(rgb, runner_mod._ReducedJPEGImage)

    # explicit scale=4
    rgb4, _ = runner_mod._make_reduced_jpeg_decoder(40, 4)(path)
    assert rgb4.shape == (15, 20, 3)
    assert getattr(rgb4, "_assistlabel_original_size") == (60, 80)

    # small source with process_res=40 -> auto stays full resolution (no tag)
    small = tmp_path / "small.jpg"
    cv2.imwrite(str(small), np.zeros((30, 40, 3), np.uint8))
    rgb_s, _ = runner_mod._make_reduced_jpeg_decoder(40, "auto")(small)
    assert rgb_s.shape == (30, 40, 3)
    assert not isinstance(rgb_s, runner_mod._ReducedJPEGImage)


def test_depth_reduced_jpeg_end_to_end_preserves_full_size(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.jpg"), np.full((60, 80, 3), 100, np.uint8))
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "dataset": {"image_dir": "raw", "out_dir": "out"},
        "tasks": ["depth"],
        "png_backend": "opencv",
        "depth": {
            "model": "mock-depth", "device": "cpu", "batch_size": 1,
            "process_res": 64, "jpeg_decode_scale": 2,
            "prefetch": 1, "prefetch_workers": 1, "write_workers": 1,
        },
    }, sort_keys=False), encoding="utf-8")
    cfg = load_run_config(cfg_path)
    seen_shapes = []

    class _FakeDepth:
        name = "fake"
        device = "cpu"
        params = {}

        def load(self, device="cuda", half=False, source="auto"):
            return None

        def unload(self):
            return None

        def preprocess_image(self, rgb):
            seen_shapes.append(tuple(int(v) for v in rgb.shape[:2]))
            small = cv2.resize(rgb, (32, 24))
            return small, (int(rgb.shape[0]), int(rgb.shape[1]))

        def infer_batch_preprocessed(self, items):
            return [
                {
                    "depth_m": np.full((24, 32), 5.0, np.float32),
                    "original_size": item[1], "meta": {},
                }
                for item in items
            ]

        def infer_batch_preprocessed_raw(self, items):
            return self.infer_batch_preprocessed(items)

    monkeypatch.setattr(runner_mod, "build_engine", lambda *a, **k: _FakeDepth())
    monkeypatch.setattr(runner_mod, "_ENGINE_CACHE", {})
    report = runner_mod.run_pipeline(cfg, ["depth"], resume=False)
    assert report.failed == 0 and report.processed == 1
    # preprocess saw the reduced 30x40 image, but output kept 60x80 source size
    assert seen_shapes == [(30, 40)]
    png = cfg.dataset.out_dir / "depth" / "a.png"
    raw_depth = imread_unchanged(png)
    assert raw_depth.shape == (60, 80)
    assert float(read_depth_png(png).mean()) == pytest.approx(5.0, abs=0.01)


def test_imagecodecs_png_backend_roundtrip_and_rgb_decode(tmp_path):
    pytest.importorskip("imagecodecs")
    assert resolve_png_backend("imagecodecs") == "imagecodecs"
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    smooth = (1.0 + 20.0 * (xx / 160 + yy / 120)).astype(np.float32)
    noisy = np.random.default_rng(0).random((120, 160), dtype=np.float32) * 20 + 1
    for name, arr in (("smooth", smooth), ("noisy", noisy)):
        p = tmp_path / f"{name}.png"
        save_depth_png(
            arr, p, compression=1, strategy="auto", backend="imagecodecs"
        )
        back = read_depth_png(p, backend="imagecodecs")
        assert back.shape == arr.shape
        assert np.abs(back - arr).max() < 1e-3
        cv_back = read_depth_png(p, backend="opencv")
        assert np.abs(cv_back - arr).max() < 1e-3

    rgb = np.zeros((24, 32, 3), np.uint8)
    rgb[:, :, 0] = 10
    rgb[:, :, 1] = 80
    rgb[:, :, 2] = 200
    src = tmp_path / "src.png"
    cv2.imwrite(str(src), rgb[:, :, ::-1])
    data = src.read_bytes()
    decoded = decode_png_rgb(data, backend="imagecodecs")
    assert decoded is not None
    got_ic, h_ic = runner_mod._read_image_rgb_and_hash(src, png_backend="imagecodecs")
    got_cv, h_cv = runner_mod._read_image_rgb_and_hash(src, png_backend="opencv")
    assert np.array_equal(got_ic, got_cv)
    assert h_ic == h_cv
    assert int(got_ic[0, 0, 0]) == 10 and int(got_ic[0, 0, 2]) == 200

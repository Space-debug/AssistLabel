"""Regression tests for downloader chunks/progress, verify deep and compile fixes."""

from __future__ import annotations

import http.server
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from typer.testing import CliRunner

import pytest

from assistlabel import hub


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Small Range-capable test server with failure/ignore-range modes."""

    payload = b""
    files: dict[str, bytes] = {}
    mode = "range"
    requests: list[tuple[str, str | None]] = []
    fail_once = {"armed": False, "started": 0}
    lock = threading.Lock()

    def log_message(self, *args):  # noqa: D401 - silence test server
        return

    def _send(self, status: int, body: bytes, headers: dict | None = None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        name = (qs.get("FilePath") or [parsed.path.rsplit("/", 1)[-1]])[0]
        with self.lock:
            self.requests.append((self.path, self.headers.get("Range")))
        data = self.files.get(name, self.payload)
        rng = self.headers.get("Range")
        if self.mode == "range" and rng and rng.startswith("bytes="):
            specs = rng[len("bytes="):]
            start_s, end_s = specs.split("-", 1)
            start = int(start_s)
            end = int(end_s) if end_s else len(data) - 1
            end = min(end, len(data) - 1)
            if self.fail_once["armed"] and start > 0:
                with self.lock:
                    if not self.fail_once["fired"]:
                        self.fail_once["fired"] = True
                        self._send(500, b"boom")
                        return
            body = data[start:end + 1]
            self._send(206, body, {
                "Content-Length": str(len(body)),
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
                "Accept-Ranges": "bytes",
            })
            return
        self._send(200, data, {
            "Content-Length": str(len(data)),
            "Accept-Ranges": "bytes",
        })


def _serve(files=None, payload=b"", mode="range", fail_once=False):
    handler = type("H", (_RangeHandler,), {
        "payload": payload, "files": files or {}, "mode": mode,
        "requests": [], "fail_once": {"armed": fail_once, "fired": False},
        "lock": threading.Lock(),
    })
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, handler


def test_parallel_download_splits_ranges_reports_progress_and_retries(tmp_path):
    payload = bytes((i * 37) % 256 for i in range(512 * 1024))
    server, handler = _serve(payload=payload, mode="range", fail_once=True)
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "out.bin"
        progress = []
        hub.download_file_parallel(
            url, dest, connections=4, progress=lambda d, t: progress.append((d, t)),
            chunk_size=64 * 1024, min_range_bytes=1, retries=3,
        )
        assert dest.read_bytes() == payload
        ranges = [r for _path, r in handler.requests if r and r != "bytes=0-0"]
        assert len(ranges) >= 4
        assert progress[-1] == (len(payload), len(payload))
        # progress never regresses and reaches the final total
        dones = [d for d, _t in progress]
        assert dones == sorted(dones)
        assert all(t == len(payload) for _d, t in progress if t)
    finally:
        server.shutdown()
        server.server_close()


def test_parallel_download_falls_back_when_server_ignores_range(tmp_path):
    payload = b"x" * (200 * 1024)
    server, handler = _serve(payload=payload, mode="ignore")
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "out.bin"
        hub.download_file_parallel(
            url, dest, connections=4, min_range_bytes=1,
            chunk_size=32 * 1024,
        )
        assert dest.read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()


def test_direct_download_resolve_cache_reuse_and_revision_preference(tmp_path, monkeypatch):
    cache = tmp_path / "ms"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setattr(hub, "has_modelscope", lambda: True)
    monkeypatch.setattr(hub, "has_huggingface_hub", lambda: False)
    header = b"{}"
    weights = (2).to_bytes(8, "little") + header + b"payload" * 100
    files = {
        "config.json": b'{"model": "test"}',
        "model.safetensors": weights,
    }
    server, handler = _serve(files=files)
    monkeypatch.setenv(
        "MODELSCOPE_ENDPOINT", f"http://127.0.0.1:{server.server_port}"
    )
    monkeypatch.setenv("ASSISTLABEL_DOWNLOAD_CONNECTIONS", "2")
    try:
        progress = []
        byte_progress = []
        snap = hub.resolve_model_dir_files(
            "org/model", "", ["config.json", "model.safetensors"],
            source=hub.SOURCE_MODELSCOPE,
            progress=progress.append,
            byte_progress=lambda n, d, t: byte_progress.append((n, d, t)),
        )
        assert snap is not None
        assert (Path(snap) / "config.json").is_file()
        assert (Path(snap) / "config.json").read_bytes() == files["config.json"]
        assert (Path(snap) / "model.safetensors").read_bytes() == weights
        assert sorted(progress) == ["config.json", "model.safetensors"]
        done = {(n, d, t) for n, d, t in byte_progress if t}
        assert ("config.json", len(files["config.json"]), len(files["config.json"])) in done
        assert ("model.safetensors", len(weights), len(weights)) in done

        # second call reuses cache with no additional HTTP request
        before = len(handler.requests)
        snap2 = hub.resolve_model_dir_files(
            "org/model", "", ["config.json", "model.safetensors"],
            source=hub.SOURCE_MODELSCOPE,
        )
        assert snap2 == snap
        assert len(handler.requests) == before

        # cross-snapshot reuse: files split across two snapshots -> consolidated
        repo_dir = cache / "models" / "org--reuse"
        old = repo_dir / "snapshots" / "old"
        new = repo_dir / "snapshots" / "new"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (old / "config.json").write_bytes(b'{"v": 1}')
        (new / "model.safetensors").write_bytes(weights)
        before = len(handler.requests)
        reused = hub.resolve_model_dir_files(
            "org/reuse", "", ["config.json", "model.safetensors"],
            source=hub.SOURCE_MODELSCOPE,
        )
        assert reused is not None
        assert (Path(reused) / "config.json").read_bytes() == b'{"v": 1}'
        assert (Path(reused) / "model.safetensors").read_bytes() == weights
        assert len(handler.requests) == before

        # revision preference in cached snapshot lookup
        rev_repo = cache / "models" / "org--rev"
        v1 = rev_repo / "snapshots" / "v1"
        v2 = rev_repo / "snapshots" / "v2"
        v1.mkdir(parents=True)
        v2.mkdir(parents=True)
        (v1 / "config.json").write_bytes(b"1")
        (v2 / "config.json").write_bytes(b"2")
        os.utime(v1 / "config.json", (1, 1))
        os.utime(v2 / "config.json", (2, 2))
        os.utime(v1, (1, 1))
        os.utime(v2, (2, 2))
        found = hub._find_cached_files(
            hub.SOURCE_MODELSCOPE, "org/rev", ["config.json"], revision="v1"
        )
        assert found == str(v1)
        found_newer = hub._find_cached_files(
            hub.SOURCE_MODELSCOPE, "org/rev", ["config.json"]
        )
        assert found_newer == str(v2)
    finally:
        server.shutdown()
        server.server_close()


def test_download_truncated_safetensors_rejected(tmp_path):
    bad = (9999).to_bytes(8, "little") + b"{}"
    server, handler = _serve(payload=bad)
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        dest = tmp_path / "model.safetensors"
        with pytest.raises(hub.HubError):
            hub.download_file_parallel(url, dest, connections=1, retries=1)
        assert not dest.exists()
        assert not dest.with_name(dest.name + ".part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_verify_deep_cross_checks_journal_and_source_dims(tmp_path):
    from assistlabel.cli import app
    from assistlabel.core.config import load_run_config
    from assistlabel.runner import run_pipeline
    from assistlabel.verify import verify_outputs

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
    assert verify_outputs(cfg, deep=True) == []

    out = cfg.dataset.out_dir
    journal = out / "annotations.jsonl"
    original_lines = journal.read_text(encoding="utf-8").splitlines(keepends=True)
    first = json.loads(original_lines[0])
    first["annotations"][0]["score"] = 0.1234
    altered = json.dumps(first, ensure_ascii=False, separators=(",", ":")) + "\n"
    journal.write_text(altered + "".join(original_lines[1:]), encoding="utf-8")
    issues = verify_outputs(cfg, deep=True)
    assert any(i.kind == "journal" and "differ from COCO" in i.detail for i in issues)
    assert not any(i.kind == "journal" for i in verify_outputs(cfg))
    journal.write_text("".join(original_lines), encoding="utf-8")

    coco_path = out / "annotations.json"
    original_coco = coco_path.read_text(encoding="utf-8")
    coco = json.loads(original_coco)
    coco["images"][0]["width"] += 1
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    issues = verify_outputs(cfg, deep=True)
    assert any(
        i.kind == "mismatch" and "COCO image size" in i.detail
        and "differs from source" in i.detail
        for i in issues
    )
    coco_path.write_text(original_coco, encoding="utf-8")

    first = json.loads(original_lines[0])
    first["image"]["width"] += 1
    altered = json.dumps(first, ensure_ascii=False, separators=(",", ":")) + "\n"
    journal.write_text(altered + "".join(original_lines[1:]), encoding="utf-8")
    issues = verify_outputs(cfg, deep=True)
    assert any(
        i.kind == "journal" and "journal image size" in i.detail for i in issues
    )


def test_compile_fixes_da3_inner_target_and_sam3_cudagraph_safety():
    from assistlabel.engines.depth_anything3 import _CompiledDa3Forward
    from assistlabel.engines.sam3 import (
        Sam3Engine, _ShapeBucketCompiledCall,
    )

    class _Net:
        def __call__(self, *a, **k):
            return "net"

    net = _Net()
    api = SimpleNamespace(model=net, forward=lambda *a, **k: "api")
    wrapper = _CompiledDa3Forward(api, lambda fn, **kw: fn)
    assert wrapper._inner._fn is net
    assert wrapper._inner._mode == "default"

    calls = {"n": 0}

    def compile_fn(fn, **kw):
        def compiled(*a, **k):
            calls["n"] += 1
            if calls["n"] > 1:
                raise RuntimeError("cudagraph overwrite")
            return "compiled"
        return compiled

    class _T:
        shape = (1, 3, 4, 4)

    call = _ShapeBucketCompiledCall(lambda **k: "eager", compile_fn)
    assert call(pixel_values=_T()) == "compiled"
    assert call(pixel_values=_T()) == "eager"
    assert call._disabled is True

    engine = Sam3Engine("x", {"stream_overlap": True})
    engine._compile_cudagraphs = False
    assert engine._stream_overlap_requested() is True
    engine._compile_cudagraphs = True
    assert engine._stream_overlap_requested() is False

    class _Tensor:
        def __init__(self, value):
            self.value = value

        def clone(self):
            return _Tensor(self.value)

    vision = SimpleNamespace(
        fpn_hidden_states=[_Tensor(1), _Tensor(2)],
        fpn_position_encoding=[_Tensor(3)],
    )
    frozen = engine._freeze_vision(vision)
    assert frozen is not vision
    for a, b in zip(frozen.fpn_hidden_states, vision.fpn_hidden_states):
        assert a is not b and a.value == b.value
    engine._compile_cudagraphs = False
    assert engine._freeze_vision(vision) is vision


def test_bench_suite_and_regression_gate(tmp_path):
    from assistlabel.bench import compare_with_baseline, run_benchmarks
    from assistlabel.cli import app

    result = run_benchmarks(quick=True)
    metrics = result["metrics"]
    assert "jpeg_decode_ms" in metrics
    assert "rle_roi_ms" in metrics
    assert "viz_preview_ms" in metrics
    assert "manifest_save_ms" in metrics
    assert compare_with_baseline(metrics, metrics) == []
    regressed = compare_with_baseline(
        {"x": 130.0}, {"x": 100.0}, tolerance=0.25
    )
    assert regressed and "+30.0%" in regressed[0]
    assert compare_with_baseline({"x": 120.0}, {"x": 100.0}, 0.25) == []

    out_json = tmp_path / "bench.json"
    res = CliRunner().invoke(
        app, ["bench", "--quick", "--json", str(out_json)]
    )
    assert res.exit_code == 0, res.output
    assert out_json.is_file()
    assert "jpeg_decode_ms" in json.loads(out_json.read_text(encoding="utf-8"))["metrics"]


def test_download_resumes_partial_and_verifies_sha256(tmp_path):
    import hashlib

    payload = bytes((i * 11) % 256 for i in range(64 * 1024))
    calls: list[str | None] = []

    class _Shared:
        state = {"truncated": False}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_GET(self):
            rng = self.headers.get("Range")
            calls.append(rng)
            if rng and rng.startswith("bytes="):
                start = int(rng[len("bytes="):].split("-", 1)[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}"
                )
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if not _Shared.state["truncated"]:
                _Shared.state["truncated"] = True
                self.wfile.write(payload[: len(payload) // 3])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "out.bin"
        part = tmp_path / "out.bin.part"
        with pytest.raises(Exception):
            hub.download_file_parallel(
                url, dest, connections=1, retries=1, chunk_size=4096,
            )
        assert not dest.exists()
        assert part.is_file() and part.stat().st_size > 0
        partial_size = part.stat().st_size
        calls.clear()
        good_sha = hashlib.sha256(payload).hexdigest()
        hub.download_file_parallel(
            url, dest, connections=1, retries=1, chunk_size=4096,
            expected_sha256=good_sha,
        )
        assert dest.read_bytes() == payload
        assert calls and calls[0] == f"bytes={partial_size}-"
        assert not part.exists()

        # checksum mismatch is rejected before touching destination
        bad_dest = tmp_path / "bad.bin"
        with pytest.raises(hub.HubError, match="sha256 mismatch"):
            hub.download_file_parallel(
                url, bad_dest, connections=1, retries=1,
                expected_sha256="0" * 64,
            )
        assert not bad_dest.exists()
        assert not bad_dest.with_name("bad.bin.part").exists()
    finally:
        server.shutdown()
        server.server_close()

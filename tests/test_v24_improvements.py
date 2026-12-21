"""Regression tests for resumable chunked downloads and viz reduced preview decode."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from assistlabel import hub
from assistlabel import runner as runner_mod
from assistlabel.core.config import RunConfig
from assistlabel.io.annotations import coco_empty_store, coco_save, coco_upsert_image
from assistlabel.runner import build_viz


def _range_server(payload: bytes):
    requests: list[str | None] = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            rng = self.headers.get("Range")
            requests.append(rng)
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[len("bytes="):].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(payload) - 1
                end = min(end, len(payload) - 1)
                body = payload[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Range", f"bytes {start}-{end}/{len(payload)}"
                )
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, requests


def test_range_download_resumes_completed_chunks_from_meta(tmp_path):
    payload = bytes((i * 13) % 256 for i in range(256 * 1024))
    chunk = 64 * 1024
    server, requests = _range_server(payload)
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "model.bin"
        part = dest.with_name(dest.name + ".part")
        meta = dest.with_name(dest.name + ".part.meta")
        # Simulate a prior session that completed chunks 0 and 1 (first half).
        with open(part, "wb") as f:
            f.truncate(len(payload))
            f.seek(0)
            f.write(payload[: 2 * chunk])
        meta.write_text(json.dumps({
            "version": 1, "total": len(payload), "chunk_size": chunk,
            "completed": [0, 1], "etag": None,
        }), encoding="utf-8")
        progress = []
        hub.download_file_parallel(
            url, dest, connections=4, chunk_size=chunk,
            min_range_bytes=1, retries=2,
            progress=lambda d, t: progress.append((d, t)),
        )
        assert dest.read_bytes() == payload
        assert not part.exists() and not meta.exists()
        # only the two missing chunks (byte offsets >= 131072) were fetched
        part_ranges = [r for r in requests if r and r != "bytes=0-0"]
        assert len(part_ranges) == 2
        for rng in part_ranges:
            start = int(rng[len("bytes="):].split("-", 1)[0])
            assert start >= 2 * chunk
        assert progress[0] == (2 * chunk, len(payload))
        assert progress[-1] == (len(payload), len(payload))
    finally:
        server.shutdown()
        server.server_close()


def test_range_download_keeps_meta_for_retry_when_chunk_fails(tmp_path):
    payload = bytes((i * 7) % 256 for i in range(128 * 1024))
    chunk = 32 * 1024
    state = {"fail": True}
    requests: list[str | None] = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            rng = self.headers.get("Range")
            requests.append(rng)
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[len("bytes="):].split("-", 1)
                start = int(start_s)
                end = int(end_s)
                # Always fail the final chunk in the first call only.
                if state["fail"] and start >= 3 * chunk:
                    self.send_response(500)
                    self.end_headers()
                    return
                body = payload[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Range", f"bytes {start}-{end}/{len(payload)}"
                )
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "model.bin"
        part = dest.with_name(dest.name + ".part")
        meta = dest.with_name(dest.name + ".part.meta")
        with pytest.raises(Exception):
            hub.download_file_parallel(
                url, dest, connections=4, chunk_size=chunk,
                min_range_bytes=1, retries=1,
            )
        assert not dest.exists()
        assert part.exists() and meta.exists()
        meta_data = json.loads(meta.read_text(encoding="utf-8"))
        assert 3 not in meta_data["completed"]
        state["fail"] = False
        requests.clear()
        hub.download_file_parallel(
            url, dest, connections=4, chunk_size=chunk,
            min_range_bytes=1, retries=1,
        )
        assert dest.read_bytes() == payload
        assert not part.exists() and not meta.exists()
        # resumed call only needed the previously failed final chunk
        part_ranges = [r for r in requests if r and r != "bytes=0-0"]
        assert len(part_ranges) == 1
        start = int(part_ranges[0][len("bytes="):].split("-", 1)[0])
        assert start >= 3 * chunk
    finally:
        server.shutdown()
        server.server_close()


def test_viz_detect_preview_uses_reduced_jpeg_decode(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    src = raw / "a.jpg"
    cv2.imwrite(str(src), np.full((80, 100, 3), 120, np.uint8))
    coco = coco_empty_store(["car"])
    iid = coco_upsert_image(coco, "a.jpg", 100, 80)
    coco["annotations"].append({
        "id": 1, "image_id": iid, "category_id": 1,
        "segmentation": [[10.0, 10.0, 80.0, 10.0, 80.0, 60.0, 10.0, 60.0]],
        "bbox": [10.0, 10.0, 70.0, 50.0], "area": 3500.0,
        "iscrowd": 0, "score": 0.9,
    })
    cfg = RunConfig.model_validate({
        "dataset": {"image_dir": str(raw), "out_dir": str(tmp_path / "out")},
        "tasks": ["detect"],
        "detect": {"model": "mock-detect", "device": "cpu",
                   "classes": {"car": "car"}},
    })
    cfg.dataset.out_dir.mkdir(parents=True)
    coco_save(coco, cfg.dataset.out_dir / "annotations.json")

    def fail_full_decode(path):
        raise AssertionError("viz preview should use reduced JPEG decode")

    monkeypatch.setattr(runner_mod, "_read_image_bgr", fail_full_decode)
    counts = build_viz(cfg, ["detect"], max_side=20)
    assert counts["detect"] == 1
    img = cv2.imread(str(cfg.dataset.out_dir / "detect_viz" / "a.jpg"))
    assert img.shape[:2] == (16, 20)
    assert int(img.max()) > 0

    # helper declines PNG / metadata mismatch
    assert runner_mod._read_image_bgr_preview(
        src, 99, 80, (20, 16)
    ) is None
    png = tmp_path / "x.png"
    cv2.imwrite(str(png), np.zeros((80, 100, 3), np.uint8))
    assert runner_mod._read_image_bgr_preview(
        png, 100, 80, (20, 16)
    ) is None


def test_download_validates_sha256_from_response_headers(tmp_path):
    import hashlib

    payload = b"remote-checksum-payload" * 128
    digest = hashlib.sha256(payload).hexdigest()
    state = {"checksum": digest}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Checksum-Sha256", state["checksum"])
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/file"
        dest = tmp_path / "good.bin"
        hub.download_file_parallel(url, dest, connections=1, retries=1)
        assert dest.read_bytes() == payload

        state["checksum"] = "0" * 64
        bad = tmp_path / "bad.bin"
        with pytest.raises(hub.HubError, match="sha256 mismatch"):
            hub.download_file_parallel(url, bad, connections=1, retries=1)
        assert not bad.exists()
        assert not bad.with_name("bad.bin.part").exists()
    finally:
        server.shutdown()
        server.server_close()

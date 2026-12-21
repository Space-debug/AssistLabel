"""Manifest 并发安全：write 线程 mark() 与主线程 save() 同时进行。"""

import json
import threading

from assistlabel.core.pipeline import Manifest


def test_concurrent_mark_and_save(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    errors: list[Exception] = []

    def marker(base: int) -> None:
        try:
            for i in range(300):
                m.mark(f"img_{base}_{i}.png", "detect", "done", n_objects=i)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def saver() -> None:
        try:
            for _ in range(200):
                m.save()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=marker, args=(b,)) for b in range(4)]
    threads.append(threading.Thread(target=saver))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent mark/save raised: {errors[0]!r}"
    assert len(m.records) == 1200
    assert not errors
    # reload round-trips everything that was saved
    m2 = Manifest(tmp_path / "manifest.jsonl")
    assert len(m2.records) >= 1
    rec = m2.records["img_0_299.png"]
    assert json.loads(json.dumps(rec))["tasks"]["detect"]["status"] == "done"


def test_manifest_maybe_save_appends_dirty_records_and_save_compacts(tmp_path):
    p = tmp_path / "manifest.jsonl"
    m = Manifest(p)
    m.mark("a.jpg", "depth", "done", seconds=1.0)
    m.mark("b.jpg", "depth", "done", seconds=2.0)
    m.maybe_save(0.0)
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2

    m.mark("a.jpg", "detect", "done", n_objects=3)
    m.maybe_save(0.0)
    # incremental append adds only the changed record
    assert len(p.read_text(encoding="utf-8").splitlines()) == 3
    m2 = Manifest(p)
    assert m2.is_done("a.jpg", "depth") and m2.is_done("a.jpg", "detect")
    assert m2.is_done("b.jpg", "depth")

    m.save()
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2

    # torn final line: next append inserts a newline separator first
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"image": "c.jpg", "tasks": {')
    m.mark("d.jpg", "depth", "done")
    m.maybe_save(0.0)
    import pytest
    with pytest.warns(RuntimeWarning, match="corrupted manifest line"):
        m3 = Manifest(p)
    assert m3.is_done("d.jpg", "depth") and m3.is_done("a.jpg", "detect")

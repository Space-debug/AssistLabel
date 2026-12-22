"""Shard weighting/partition helpers shared by runner and status CLI."""

from __future__ import annotations

import heapq
from pathlib import Path

from ..io.dataset import image_dimensions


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

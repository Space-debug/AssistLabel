"""CPU resource discovery shared by pipeline, CLI and QA workers.

``os.cpu_count()`` ignores container CPU quotas and Linux CPU affinity
(``taskset`` / cpuset). Worker auto-sizing should reflect the CPUs actually
available to this process.
"""

from __future__ import annotations

import os
from pathlib import Path


def _cgroup_cpu_limit() -> int | None:
    """Best-effort cgroup v2 / v1 CPU quota in whole cores (None if unlimited)."""
    # cgroup v2: "max 100000" or "<quota> <period>"
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if len(parts) >= 2 and parts[0] != "max":
            quota = int(parts[0])
            period = int(parts[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        pass
    # cgroup v1: separate quota/period files
    try:
        quota = int(
            Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(
                encoding="utf-8"
            ).strip()
        )
        period = int(
            Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(
                encoding="utf-8"
            ).strip()
        )
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def available_cpu_count() -> int:
    """CPUs usable by this process: affinity/cpuset capped by cgroup quota."""
    count: int | None = None
    try:
        affinity = getattr(os, "sched_getaffinity", None)
        if callable(affinity):
            count = len(affinity(0))
    except (AttributeError, OSError, NotImplementedError):
        count = None
    if not count or count <= 0:
        count = os.cpu_count() or 4
    quota = _cgroup_cpu_limit()
    if quota is not None:
        count = min(count, quota)
    return max(1, int(count))


def max_auto_workers(cpu: int | None = None) -> int:
    """Upper bound for automatically sized worker pools.

    ``ASSISTLABEL_MAX_WORKERS`` overrides explicitly. Otherwise low/medium
    hosts keep the historical cap 16; >=64-core hosts cap at 32 (measured
    1080p PNG encode throughput keeps improving through 24-32 workers and
    regresses at 64). Explicit per-phase ``prefetch_workers`` /
    ``write_workers`` config values always win over this cap.
    """
    raw = os.environ.get("ASSISTLABEL_MAX_WORKERS", "").strip()
    if raw:
        try:
            return max(2, min(128, int(raw)))
        except ValueError:
            pass
    if cpu is None:
        cpu = available_cpu_count()
    return min(32, max(16, int(cpu) // 2))

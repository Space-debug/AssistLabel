"""Unified task scheduler for depth/detect phases (v2 architecture).

Centralizes pending-work planning, shared-store state checks, parallel
execution policy (depth CPU/write overlapping detect GPU with shared decode),
and cancellation/exception handling. Runner phases stay responsible for model
loading and per-phase pipelines; the scheduler owns *what runs when, with how
much CPU budget, and how failures cancel sibling phases*.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class WorkPlan:
    """Resolved work to execute in one run invocation."""

    tasks: list[str]
    pending_by_task: dict[str, list[Path]]
    skipped: int = 0
    active_tasks: list[str] = field(default_factory=list)
    parallel: bool = False

    @property
    def has_work(self) -> bool:
        return bool(self.active_tasks)


@dataclass
class ParallelRunResult:
    failures: dict[str, int] = field(default_factory=dict)
    first_exception: BaseException | None = None


def build_work_plan(
    cfg: Any,
    state: Any,
    tasks: list[str],
    images: list[Path],
    resume: bool,
    *,
    can_parallel: Callable[[dict[str, list[Path]]], bool] | None = None,
) -> WorkPlan:
    """Resolve pending images per task, skipped count, and parallel policy.

    ``state`` is any store exposing ``is_done(image_key, task)`` (SQLite
    RunStore or legacy Manifest). ``can_parallel`` is consulted only when
    ``cfg.parallel_tasks == "auto"`` and both phases have pending work.
    """
    task_list = list(tasks)
    image_keys = [str(im) for im in images]
    done_sets = None
    bulk_done = getattr(state, "done_image_keys", None) if resume else None
    if bulk_done is not None:
        done_sets = {t: set(bulk_done(t)) for t in task_list}
    if done_sets is not None:
        pending_by_task = {
            task: [
                im for im, key in zip(images, image_keys)
                if key not in done_sets[task]
            ]
            for task in task_list
        }
        if task_list:
            common = set.intersection(*(done_sets[t] for t in task_list))
            skipped = sum(1 for key in image_keys if key in common)
        else:
            skipped = len(images)
    else:
        pending_by_task = {
            task: [
                im for im in images
                if not (resume and state.is_done(str(im), task))
            ]
            for task in task_list
        }
        skipped = (
            sum(
                1 for im in images
                if all(state.is_done(str(im), t) for t in task_list)
            )
            if resume else 0
        )
    active = [t for t in task_list if pending_by_task.get(t)]
    parallel_bridge = (
        len(task_list) == 2
        and set(task_list) == {"depth", "detect"}
        and not getattr(cfg.detect, "fuse_depth", False)
        and all(pending_by_task.get(t) for t in ("depth", "detect"))
    )
    if not parallel_bridge:
        parallel = False
    elif cfg.parallel_tasks == "auto":
        parallel = bool(can_parallel(pending_by_task)) if can_parallel else False
    else:
        parallel = bool(cfg.parallel_tasks)
    return WorkPlan(
        tasks=task_list,
        pending_by_task=pending_by_task,
        skipped=int(skipped),
        active_tasks=active,
        parallel=parallel,
    )


class UnifiedScheduler:
    """Owns execution policy derived from a :class:`WorkPlan`."""

    def __init__(self, plan: WorkPlan):
        self.plan = plan

    @property
    def pending_by_task(self) -> dict[str, list[Path]]:
        return self.plan.pending_by_task

    @property
    def parallel(self) -> bool:
        return self.plan.parallel

    def cpu_divisor(self, task: str) -> float:
        """Share CPU worker budget when depth/detect phases run concurrently."""
        if self.plan.parallel and task in self.plan.active_tasks:
            return 2.0
        return 1.0

    def run_parallel_phases(
        self,
        runners: dict[str, Callable[[], int]],
        *,
        cancel_event: threading.Event | None = None,
        poll_interval: float = 0.05,
    ) -> ParallelRunResult:
        """Run phase callables concurrently with sibling cancellation.

        On any phase exception (or Ctrl+C), ``cancel_event`` is set so the
        sibling phase shuts down gracefully; KeyboardInterrupt waits for
        running phases to drain before re-raising. Returns per-phase failure
        counts plus the first exception for the caller to report/propagate.
        """
        result = ParallelRunResult()
        if not runners:
            return result
        names = list(runners)

        def guarded(name: str) -> int:
            try:
                return int(runners[name]())
            except BaseException:
                if cancel_event is not None:
                    cancel_event.set()
                raise

        with ThreadPoolExecutor(
            max_workers=len(names), thread_name_prefix="assistlabel-scheduler"
        ) as pool:
            futs = {name: pool.submit(guarded, name) for name in names}
            pending = list(futs)
            try:
                while pending:
                    for name in list(pending):
                        fut = futs[name]
                        if not fut.done():
                            continue
                        pending.remove(name)
                        try:
                            result.failures[name] = int(fut.result())
                        except BaseException as exc:  # noqa: BLE001
                            if result.first_exception is None:
                                result.first_exception = exc
                            if cancel_event is not None:
                                cancel_event.set()
                    if pending:
                        time.sleep(max(0.01, float(poll_interval)))
            except KeyboardInterrupt:
                if cancel_event is not None:
                    cancel_event.set()
                for name in pending:
                    try:
                        futs[name].result()
                    except BaseException:  # noqa: BLE001
                        pass
                raise
        return result

"""AssistLabel CLI — 批量自动标注：Depth Anything 深度真值 + SAM3 检测/实例分割。

所有命令与子命令都支持 --help 查询用法（如 assistlabel run --help），
也可用 assistlabel help <命令> 查看。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .core.pipeline import ManifestLockedError
from .core.resources import available_cpu_count, max_auto_workers
from .core.store import open_read_store, store_path
from .core.registry import ModelRegistry
from .io.dataset import out_paths, scan_images

if TYPE_CHECKING:
    from .core.config import RunConfig
    from .core.pipeline import Manifest, RunReport

app = typer.Typer(
    name="assistlabel",
    help="Batch auto-labeling: Depth Anything ground truth + SAM3 detection/segmentation.",
    no_args_is_help=True,
    add_completion=False,
)
models_app = typer.Typer(help="Model registry inspection and environment checks.", no_args_is_help=True)
app.add_typer(models_app, name="models")

console = Console()
err_console = Console(stderr=True, style="bold red")


@app.callback()
def _quiet_third_party() -> None:
    """Every subcommand silences third-party bars/chatter up front."""
    from .core.runtime import quiet_progress

    quiet_progress()

RUN_YAML_TEMPLATE = """\
# AssistLabel run config. Paths are resolved relative to this file.
dataset:
  image_dir: "data/raw"
  out_dir: "data/labeled"
  patterns: ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

# storage: sqlite             # v2 default WAL state.sqlite3 (sole store; exports on demand); or jsonl (v1)
# compat_exports: false       # true = also write manifest.jsonl/annotations.jsonl/annotations.json after run
tasks: [depth, detect]          # any of: depth / detect
# pipeline: auto               # 单进程执行管线：auto=CUDA 双模型可驻留时用 image-centric 融合；phased/fused 可强制
# parallel_tasks: auto         # 单进程 depth/detect 阶段并发（pipeline=phased 或显式 true/false 时生效；auto 同上）
#                              # 多卡动态池用 CLI --gpus N（自动选择 image-centric 融合/阶段回退）
# png_backend: auto            # PNG backend: auto (imagecodecs if installed, else opencv) / opencv / imagecodecs

download:
  source: auto                  # auto = ModelScope 优先, HF 兜底; 或 modelscope / huggingface

depth:
  model: "{depth_model}"
  device: cuda
  half: true                   # SAM3-only bf16 weights; DA3 keeps fp32 weights and runs full fp32 by default
  # autocast: false            # optional bf16 autocast for DA3 backbone (faster, loses numerical precision)
  # tf32: true                 # default true: TF32 for fp32 DA3 layers (~4x faster, mm-level depth diff); false = strict fp32
  # fusion: false              # optional ImageNet-Pseudo style fusion: da3-mono-L detail + da3-metric-L metric scale
  # mono_model: da3-mono-L     # mono model key when fusion: true
  # batch_size: 4              # GPU batch; omitted = auto (>=70GB:64, >=40GB:16, >=20GB:8, else 4/2)
  # process_res: 504           # DA3 processing resolution (longest edge)
  # prefetch: 4                # buffered items ahead of GPU; omitted = auto (8-32 on >=16 cores)
  # prefetch_workers: 2        # parallel decode+preprocess threads; omitted = auto (cap 16, 32 on >=64 cores; ASSISTLABEL_MAX_WORKERS)
  # write_workers: 4           # PNG write threads; omitted = auto min(cap, max(2, cpu//2)) (cap 32 on >=64 cores)
  png_compression: 1           # 0 fastest/largest, 1 balanced, 9 smallest/slowest
  # png_strategy: auto         # auto/default/filtered/rle/huffman/fixed (auto adapts to depth smoothness)
  # jpeg_decode_scale: 1       # depth-only JPEG reduced decode: 1 | 2 | 4 | 8 | auto (auto: best >= process_res; changes depth ~1%)
  # compile: false              # torch.compile: false(default)/true/auto (DA3 实测无稳态收益，默认关闭；auto ≥5000 图)
  # compile_mode: default      # torch.compile mode (ASSISTLABEL_COMPILE_MODE env; e.g. reduce-overhead)

detect:
  model: "{detect_model}"
  device: cuda
  half: false                   # bf16 weights; compute already runs under bf16 autocast
  conf_thres: 0.5
  max_objects_per_prompt: 50
  nms_iou: 0.7
  # prompt_batch: 8             # prompts decoded per forward (default 8; lower on <16GB)
  # image_batch: 8              # images sharing one vision forward (default: auto by VRAM)
  # decode_batch: 16            # decoder batch; omitted = by free VRAM (>=45GB→64, >=25GB→32, else 16)
  # stream_overlap: true        # omitted = auto (>=20GB free VRAM); overlap decoder with postprocess/mask D2H
  seg_format: polygon           # polygon(默认, ultralytics 兼容) | rle(压缩, 体积小)
  # polygon_simplify: 0.002    # recommended 0.002 for large datasets (default 0 = exact)
  # fuse_depth: false          # 若已有 depth PNG，将掩码内深度统计写入 COCO 标注
  # fast_preprocess: false     # optional cv2 SAM3 preprocessing (~7x faster on 4K; verify IoU first)
  # input_size: 1008           # optional SAM3 square resolution (e.g. 896/784 faster but changes detections; default native 1008)
  # compile: auto               # torch.compile vision+model: false/true/auto (default auto: warm cache >=650 / cold >=2800 pending; false = strict bitwise)
  # compile_mode: default      # torch.compile mode (ASSISTLABEL_COMPILE_MODE env; e.g. reduce-overhead)
  prefetch: 2                  # decoded images kept ready ahead of the GPU
  # prefetch_workers: 2        # parallel decode threads; omitted = auto (cap 16, 32 on >=64 cores; ASSISTLABEL_MAX_WORKERS)
  # write_workers: 2           # COCO fragment/RLE write threads (default 2; higher contends with inference)
  classes:                       # 类别名 -> SAM3 提示词（按此顺序分配 category_id）
    car: "car"
    pedestrian: "pedestrian walking on the road"

"""


def _parse_task_list(tasks: str | None, default: list[str]) -> list[str]:
    """Parse/validate CLI --tasks against the supported task names."""
    from .core.config import VALID_TASKS

    if not tasks:
        return list(default)
    out = [t.strip() for t in tasks.split(",") if t.strip()]
    valid = ", ".join(VALID_TASKS)
    if not out:
        err_console.print(f"--tasks must not be empty (valid: {valid})")
        raise typer.Exit(code=2)
    bad = [t for t in out if t not in VALID_TASKS]
    if bad:
        err_console.print(
            f"Unknown task(s): {', '.join(bad)} (valid: {valid})"
        )
        raise typer.Exit(code=2)
    return out


def _load_cfg(config: Path) -> "RunConfig":
    from .core.config import load_run_config

    try:
        return load_run_config(config)
    except FileNotFoundError as e:
        err_console.print(str(e))
        raise typer.Exit(code=2) from e
    except Exception as e:
        err_console.print(f"Invalid config: {e}")
        raise typer.Exit(code=2) from e


def _report(report: "RunReport") -> None:

    color = "green" if report.failed == 0 else "yellow"
    throughput = f" ({report.processed / report.seconds:.1f} img/s)" if report.seconds > 0 and report.processed else ""
    console.print(
        f"[{color}]done[/] processed={report.processed} skipped(resume)={report.skipped} "
        f"failed={report.failed} elapsed={report.seconds:.1f}s{throughput}"
    )
    for failure in report.failures:
        err_console.print(f"  FAILED {failure['task']}: {failure['image']} -> {failure['error']}")


# ---------------------------------------------------------------------------
# preferred default models for `assistlabel init --engine auto` (registry keys
# are iterated in sorted order otherwise, which would pick mock/beta variants)
_DEPTH_PREFERENCE = [
    "da3-metric-L",
    "da2-metric-indoor-L", "da2-metric-outdoor-L",
    "da2-metric-indoor-B", "da2-metric-outdoor-B", "da2-relative-L",
]
_DETECT_PREFERENCE = ["sam3"]

# providers whose engines need explicit file downloads (hub.resolve_model_dir_files)
_FILE_BASED_PROVIDERS = {
    "sam3": "assistlabel.engines.sam3",
    "depth_anything3": "assistlabel.engines.depth_anything3",
}


def _pick_default(registry: ModelRegistry, kind: str, preference: list[str]) -> str | None:
    models = {s.key: s for s in registry.filter_kind(kind) if not s.provider.startswith("mock")}
    for key in preference:
        if key in models:
            return key
    return next(iter(models), None)


@app.command(help="Scaffold project config: run.yaml (with class defs) + data/raw dir")
def init(
    dir: Path = typer.Option(Path("."), "--dir", help="Project directory to scaffold."),
    engine: str = typer.Option("auto", "--engine", help="auto | mock (mock = no GPU deps, for pipeline testing)."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing run.yaml."),
):
    """Scaffold run.yaml for a new dataset project."""
    run_yaml = dir / "run.yaml"
    if run_yaml.exists() and not force:
        err_console.print(
            f"{run_yaml} already exists - refusing to overwrite it "
            "(edit it directly, or pass --force to replace it)."
        )
        raise typer.Exit(code=1)
    (dir / "data" / "raw").mkdir(parents=True, exist_ok=True)

    registry = ModelRegistry.load()
    if engine == "mock":
        depth_model, detect_model = "mock-depth", "mock-detect"
    else:
        depth_model = _pick_default(registry, "depth", _DEPTH_PREFERENCE) or "da2-metric-indoor-L"
        detect_model = _pick_default(registry, "detect_segment", _DETECT_PREFERENCE) or "sam3"

    run_yaml.write_text(
        RUN_YAML_TEMPLATE.format(depth_model=depth_model, detect_model=detect_model),
        encoding="utf-8",
    )
    console.print(f"Created [cyan]{run_yaml}[/]")
    console.print(f"  depth model:  {depth_model}\n  detect model: {detect_model}")
    console.print("Next: drop images into data/raw, edit run.yaml detect.classes, then:\n"
                  "  assistlabel run -c run.yaml")


def _select_gpu_devices(
    count: int, cfg: "RunConfig | None" = None,
    task_list: list[str] | None = None,
) -> list[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env:
        devices = [d.strip() for d in env.split(",") if d.strip()]
        if len(devices) < count:
            err_console.print(
                f"--gpus {count} requires at least {count} devices in "
                f"CUDA_VISIBLE_DEVICES (found {len(devices)})"
            )
            raise typer.Exit(code=2)
        return devices[:count]
    # No explicit visibility list: respect explicit cuda:N device pins in the
    # config (e.g. a single-worker config pinned to cuda:3) instead of silently
    # falling back to GPU 0.
    explicit: list[str] = []
    if cfg is not None:
        sections = []
        if not task_list or "depth" in task_list:
            sections.append(cfg.depth)
        if not task_list or "detect" in task_list:
            sections.append(cfg.detect)
        for section in sections:
            dev = str(getattr(section, "device", "") or "").strip().lower()
            if not dev.startswith("cuda:"):
                continue
            try:
                idx = int(dev.split(":", 1)[1])
            except ValueError:
                continue
            if idx >= 0 and str(idx) not in explicit:
                explicit.append(str(idx))
    if len(explicit) >= count:
        return explicit[:count]
    return [str(i) for i in range(count)]

def _worker_cpu_threads(worker_count: int) -> int:
    """Per-worker torch/OpenMP thread budget (at least 1)."""
    return max(1, available_cpu_count() // max(1, int(worker_count)))


def _prefetch_weights(cfg: "RunConfig", task_list: list[str]) -> None:
    """Resolve/download model weights once in the parent before dynamic GPU workers.

    Without this, N shard subprocesses race to download the same large repo on
    a cold cache (duplicate API calls / lock contention). Failures are only
    advisory: each shard still reports real load errors normally.
    """
    import importlib

    from . import hub

    try:
        registry = ModelRegistry.load()
    except Exception:  # noqa: BLE001
        return

    def _prefetch_one(model_key: str) -> None:
        try:
            spec = registry.get(model_key)
        except KeyError:
            return
        if spec.provider.startswith("mock"):
            return
        try:
            if spec.provider in _FILE_BASED_PROVIDERS:
                mod = importlib.import_module(_FILE_BASED_PROVIDERS[spec.provider])
                hub.resolve_model_dir_files(
                    spec.hf_id, spec.ms_id, mod.REQUIRED_FILES,
                    source=cfg.download.source, revision=spec.revision,
                )
            else:
                hub.resolve_model_dir(
                    spec.hf_id, spec.ms_id,
                    source=cfg.download.source, revision=spec.revision,
                )
        except Exception as exc:  # noqa: BLE001 - workers will surface the error
            console.print(
                f"[yellow]Weight prefetch skipped for {model_key}: {exc}[/]"
            )

    for task in task_list:
        if task == "depth":
            _prefetch_one(cfg.depth.model)
            if getattr(cfg.depth, "fusion", False):
                _prefetch_one(cfg.depth.mono_model)
        elif task == "detect":
            _prefetch_one(cfg.detect.model)


def _run_multi_gpu(
    config: Path, cfg: "RunConfig", *, gpus: int, tasks: str | None,
    resume: bool, limit: int | None, redo_detect: bool,
    redo_depth: bool, force: bool, wait_lock: float,
    parallel_tasks: bool = False,
) -> None:
    """v3 dynamic multi-GPU pool: shared SQLite queue, no shard merge.

    All GPU workers open the root ``state.sqlite3`` and atomically claim
    pending ``(image, task)`` rows with leases. Each worker runs the
    image-centric fused pipeline when both engines fit in VRAM, otherwise a
    phased dynamic fallback. Outputs are written directly to the root out_dir.
    """
    from .runner import (
        finalize_dynamic_run, initialize_dynamic_run,
    )

    task_list = _parse_task_list(tasks, cfg.tasks)
    devices = _select_gpu_devices(gpus, cfg=cfg, task_list=task_list)
    _prefetch_weights(cfg, task_list)
    root_out = Path(cfg.dataset.out_dir)
    logs_dir = root_out / "workers" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    redo: list[str] = []
    if redo_detect:
        redo.append("detect")
    if redo_depth:
        redo.append("depth")
    started = time.perf_counter()
    try:
        info = initialize_dynamic_run(
            cfg, task_list, resume=resume, limit=limit,
            redo_tasks=redo, force=force, lock_timeout=wait_lock,
        )
    except ManifestLockedError as exc:
        err_console.print(str(exc))
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"Pipeline error: {exc}")
        raise typer.Exit(code=1) from exc
    store = info["store"]
    total_items = int(info["total_items"])
    skipped = int(info["skipped"])
    if total_items == 0:
        report = finalize_dynamic_run(
            cfg, store, tasks=task_list, total_items=0, skipped=skipped,
            elapsed=time.perf_counter() - started, redo_tasks=redo,
        )
        _report(report)
        return

    worker_count = int(gpus)
    pending_images = info.get("pending_images")
    if isinstance(pending_images, int) and pending_images > 0:
        worker_count = max(1, min(gpus, pending_images))
    if worker_count < gpus:
        console.print(
            f"[yellow]Only {pending_images} pending image(s); launching "
            f"{worker_count} of {gpus} dynamic worker(s).[/]"
        )
    devices = devices[:worker_count]
    cmd_base = [
        sys.executable, "-m", "assistlabel", "run",
        "-c", str(config.resolve()), "--tasks", ",".join(task_list),
    ]
    console.print(
        f"Launching [cyan]{worker_count}[/] dynamic GPU workers "
        f"(devices: {', '.join(devices)}) -> {root_out}\n"
        f"[dim]shared store: {store_path(root_out)} | "
        f"pending work items: {total_items}[/]"
    )
    procs: list[dict] = []
    worker_failed: list[dict] = []

    def _cleanup_workers(recs: list[dict], *, requeue: bool = True) -> None:
        for rec in recs:
            proc = rec["proc"]
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
        for rec in recs:
            proc = rec["proc"]
            rc = proc.poll()
            if rc is None:
                try:
                    rc = proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                    rc = -1
            rec["done"] = True
            rec["rc"] = int(rc) if rc is not None else -1
            try:
                if not rec["log"].closed:
                    rec["log"].close()
            except Exception:  # noqa: BLE001
                pass
            if requeue:
                try:
                    rec["requeued"] = int(store.requeue_owner(rec["worker_id"]))
                except Exception:  # noqa: BLE001
                    rec["requeued"] = 0

    try:
        cpu_threads = _worker_cpu_threads(worker_count)
        for i, dev in enumerate(devices):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = dev
            env.setdefault("ASSISTLABEL_CPU_SHARDS", str(worker_count))
            # Keep per-worker torch/OpenMP pools from oversubscribing the
            # host (8 workers x 64 default threads -> 512 threads competing
            # with GPU kernel-launch/preprocess threads). Explicit user env
            # values still win.
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env.setdefault(var, str(cpu_threads))
            env["ASSISTLABEL_COORDINATOR_PID"] = str(os.getpid())
            log_path = logs_dir / f"worker_{i}.log"
            log_fh = open(log_path, "w", encoding="utf-8")
            worker_id = f"worker-{i}"
            cmd = [*cmd_base, "--worker-id", worker_id]
            try:
                proc = subprocess.Popen(
                    cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                    cwd=str(Path.cwd()), env=env,
                )
            except BaseException:
                log_fh.close()
                raise
            procs.append({
                "index": i, "proc": proc, "log": log_fh,
                "log_path": log_path, "worker_id": worker_id,
                "done": False, "rc": None, "requeued": 0,
            })
    except BaseException:
        _cleanup_workers([r for r in procs if not r["done"]])
        try:
            store.save()
            store.release()
        except Exception:  # noqa: BLE001
            pass
        raise

    stall_timeout = 1800.0
    raw_stall = os.environ.get("ASSISTLABEL_DYNAMIC_STALL_TIMEOUT", "").strip()
    if raw_stall:
        try:
            stall_timeout = max(0.0, float(raw_stall))
        except ValueError:
            pass
    last_state: tuple | None = None
    last_change = time.monotonic()
    stalled = False
    from rich.progress import (
        BarColumn, MofNCompleteColumn, Progress, TextColumn,
        TimeElapsedColumn,
    )
    columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
    )
    try:
        with Progress(*columns, console=console) as progress:
            pid = progress.add_task(f"dynamic ×{worker_count}", total=total_items)
            while True:
                alive = False
                for rec in procs:
                    if rec["done"]:
                        continue
                    rc = rec["proc"].poll()
                    if rc is None:
                        alive = True
                        continue
                    rec["done"] = True
                    rec["rc"] = int(rc)
                    try:
                        rec["log"].close()
                    except Exception:  # noqa: BLE001
                        pass
                    if rc != 0:
                        try:
                            rec["requeued"] = int(
                                store.requeue_owner(rec["worker_id"])
                            )
                        except Exception:  # noqa: BLE001
                            rec["requeued"] = 0
                        worker_failed.append(rec)
                try:
                    st = store.work_status()
                except Exception:  # noqa: BLE001
                    st = {"done": 0, "pending": 0, "claimed": 0}
                completed = int(st.get("done", 0))
                progress.update(
                    pid,
                    completed=min(completed, total_items),
                    description=(
                        f"dynamic ×{worker_count} pending={st.get('pending', 0)} "
                        f"running={st.get('claimed', 0)}"
                    ),
                )
                now = time.monotonic()
                snapshot = (
                    st.get("done", 0), st.get("pending", 0), st.get("claimed", 0)
                )
                if snapshot != last_state:
                    last_state = snapshot
                    last_change = now
                if (
                    alive and stall_timeout > 0
                    and now - last_change >= stall_timeout
                ):
                    stalled = True
                    err_console.print(
                        f"[red]No work progress for {stall_timeout:.0f}s; "
                        "terminating stalled GPU workers.[/]"
                    )
                    alive_recs = [r for r in procs if not r["done"]]
                    _cleanup_workers(alive_recs)
                    worker_failed.extend(alive_recs)
                    break
                if not alive:
                    break
                time.sleep(0.15)
    except KeyboardInterrupt:
        _cleanup_workers([r for r in procs if not r["done"]])
        try:
            store.save()
            store.release()
        except Exception:  # noqa: BLE001
            pass
        err_console.print(
            "Interrupted - GPU workers stopped; state saved, rerun with --resume."
        )
        raise typer.Exit(code=130) from None

    for rec in procs:
        try:
            if not rec["log"].closed:
                rec["log"].close()
        except Exception:  # noqa: BLE001
            pass
    if worker_failed:
        for rec in worker_failed:
            console.print(
                f"[yellow]Worker {rec['index']} exited ({rec['rc']}); "
                f"requeued {rec['requeued']} item(s). Log: {rec['log_path']}[/]"
            )
    try:
        report = finalize_dynamic_run(
            cfg, store, tasks=task_list, total_items=total_items,
            skipped=skipped, elapsed=time.perf_counter() - started,
            redo_tasks=redo,
        )
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"Finalize failed: {exc}")
        raise typer.Exit(code=1) from exc
    if worker_failed and report.failed:
        for rec in worker_failed:
            err_console.print(f"Worker {rec['index']} log tail ({rec['log_path']}):")
            try:
                tail = rec["log_path"].read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[-20:]
                for line in tail:
                    err_console.print(f"  {line}")
            except OSError:
                pass
    console.print(f"Worker logs: {logs_dir}")
    _report(report)
    if report.failed or stalled:
        raise typer.Exit(code=1)


@app.command(help="Batch labeling pipeline: resumable, crash-safe; depth+detect in sequence")
def run(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    tasks: str = typer.Option(None, "--tasks", help="Comma list overriding config tasks, e.g. depth,detect."),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip images already done in manifest."),
    limit: int = typer.Option(None, "--limit", help="Only process the first N images overall (applied before sharding)."),
    parallel_tasks: bool = typer.Option(
        False, "--parallel-tasks",
        help="Run depth and detect phases concurrently when fuse_depth=false.",
    ),
    redo_detect: bool = typer.Option(False, "--redo-detect", help="Clear all detect statuses first (e.g. after ontology changes)."),
    redo_depth: bool = typer.Option(False, "--redo-depth", help="Clear all depth statuses first (e.g. after a batching/precision fix)."),
    force: bool = typer.Option(False, "--force", help="Skip the free-disk-space precheck."),
    wait_lock: float = typer.Option(
        0.0, "--wait-lock",
        help="Seconds to wait for another process to release the manifest lock (0 = fail fast).",
    ),
    shard_index: int = typer.Option(
        0, "--shard-index",
        help="Zero-based shard index for multi-GPU parallel runs (use with --shard-count).",
    ),
    shard_count: int = typer.Option(
        1, "--shard-count",
        help="Total shards; each shard writes under <out_dir>/shards/shard_<i> for merge-shards.",
    ),
    gpus: int = typer.Option(
        0, "--gpus",
        help="Launch N dynamic GPU workers sharing the root SQLite store "
        "(1 = single-GPU image-centric fused pipeline; automatic failover/requeue).",
    ),
    worker_id: str = typer.Option(
        None, "--worker-id", hidden=True,
        help="Internal: run as one dynamic GPU worker.",
    ),
):
    """Run the batch labeling pipeline (resumable, crash-safe)."""
    from .runner import run_pipeline

    if worker_id is None:
        console.clear()  # 上次中断残留的进度条帧会让新运行看起来“提前出条”，启动即清屏
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        err_console.print(
            f"Invalid shard {shard_index}/{shard_count}: need shard_count >= 1 "
            "and 0 <= shard_index < shard_count."
        )
        raise typer.Exit(code=2)
    if gpus < 0:
        err_console.print(f"--gpus must be >= 1, got {gpus}")
        raise typer.Exit(code=2)
    if gpus >= 1 and (shard_count != 1 or shard_index != 0):
        err_console.print("--gpus cannot be combined with --shard-index/--shard-count.")
        raise typer.Exit(code=2)
    cfg = _load_cfg(config)
    task_list = _parse_task_list(tasks, cfg.tasks)
    if worker_id is not None:
        from .runner import run_dynamic_worker

        try:
            summary = run_dynamic_worker(cfg, task_list, worker_id)
        except KeyboardInterrupt:
            raise typer.Exit(code=130) from None
        except Exception:  # noqa: BLE001 - full traceback goes to worker log
            import traceback

            traceback.print_exc()
            raise typer.Exit(code=1) from None
        console.print(
            f"worker {worker_id}: processed={summary.get('processed', 0)} "
            f"failed={summary.get('failed', 0)}"
        )
        return
    if parallel_tasks:
        cfg.parallel_tasks = True
    if gpus >= 1:
        _run_multi_gpu(
            config, cfg, gpus=gpus, tasks=tasks, resume=resume, limit=limit,
            redo_detect=redo_detect, redo_depth=redo_depth,
            force=force, wait_lock=wait_lock,
            parallel_tasks=cfg.parallel_tasks is True,
        )
        return
    redo = []
    if redo_detect:
        redo.append("detect")
    if redo_depth:
        redo.append("depth")
    run_cfg = cfg
    exclude_dir = None
    if shard_count > 1:
        root_out = cfg.dataset.out_dir
        run_cfg = cfg.model_copy(deep=True)
        run_cfg.dataset.out_dir = root_out / "shards" / f"shard_{shard_index}"
        # Some shard launchers restrict CUDA_VISIBLE_DEVICES to one physical
        # card, remapping it to logical cuda:0; a config pinned to cuda:N
        # would then point at a non-existent device. Normalize indexed CUDA
        # devices to the shard's visible "cuda" while leaving CPU devices alone.
        for section in (run_cfg.depth, run_cfg.detect):
            dev = str(getattr(section, "device", "") or "")
            if dev.lower().startswith("cuda") and ":" in dev:
                section.device = "cuda"
        exclude_dir = root_out
        console.print(
            f"Shard [cyan]{shard_index}/{shard_count}[/] -> {run_cfg.dataset.out_dir}"
        )
    prev_cpu_shards = os.environ.get("ASSISTLABEL_CPU_SHARDS")
    if shard_count > 1 and prev_cpu_shards is None:
        os.environ["ASSISTLABEL_CPU_SHARDS"] = str(shard_count)
    try:
        report = run_pipeline(
            run_cfg, task_list, resume=resume, limit=limit,
            redo_tasks=redo, force=force, lock_timeout=wait_lock,
            shard_index=shard_index, shard_count=shard_count,
            exclude_dir=exclude_dir,
        )
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted - manifest saved, rerun with --resume to continue.[/]")
        raise typer.Exit(code=130) from None
    except ManifestLockedError as e:
        err_console.print(str(e))
        raise typer.Exit(code=1) from e
    except Exception as e:
        err_console.print(f"Pipeline error: {e}")
        raise typer.Exit(code=1) from e
    finally:
        if shard_count > 1 and prev_cpu_shards is None:
            os.environ.pop("ASSISTLABEL_CPU_SHARDS", None)
    _report(report)
    if shard_count > 1:
        console.print(
            f"Shard {shard_index}/{shard_count} finished. After all shards complete run:\n"
            f"  assistlabel merge-shards -c {config}"
        )
    if report.failed:
        raise typer.Exit(code=1)


@app.command("run-batch", help="Run multiple run.yaml configs sequentially in one process, reusing loaded models.")
def run_batch(
    configs: list[Path] = typer.Argument(..., help="One or more run.yaml paths."),
    tasks: str = typer.Option(None, "--tasks", help="Comma list overriding each config's tasks."),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip images already done in manifest."),
    limit: int = typer.Option(None, "--limit", help="Only process the first N images per config."),
    redo_detect: bool = typer.Option(False, "--redo-detect", help="Clear detect statuses first in every config."),
    redo_depth: bool = typer.Option(False, "--redo-depth", help="Clear depth statuses first in every config."),
    force: bool = typer.Option(False, "--force", help="Skip the free-disk-space precheck."),
    wait_lock: float = typer.Option(
        0.0, "--wait-lock",
        help="Seconds to wait for another process to release a manifest lock (0 = fail fast).",
    ),
    unload_between: bool = typer.Option(
        False, "--unload-between",
        help="Unload models after each config (lower VRAM, disables reuse).",
    ),
):
    """Run several configs sequentially while keeping shared models loaded."""
    from .runner import run_pipeline, unload_all_engines

    console.clear()
    redo = []
    if redo_detect:
        redo.append("detect")
    if redo_depth:
        redo.append("depth")
    failed_any = False
    try:
        for cfg_path in configs:
            try:
                cfg = _load_cfg(cfg_path)
                task_list = _parse_task_list(tasks, cfg.tasks)
                console.print(f"[bold]Config:[/] {cfg_path}")
                report = run_pipeline(
                    cfg, task_list, resume=resume, limit=limit,
                    redo_tasks=redo, force=force, lock_timeout=wait_lock,
                    unload_engines=unload_between,
                )
                _report(report)
                if report.failed:
                    failed_any = True
            except typer.Exit:
                raise
            except KeyboardInterrupt:
                console.print("[yellow]Interrupted - manifest saved, rerun with --resume to continue.[/]")
                raise typer.Exit(code=130) from None
            except ManifestLockedError as e:
                err_console.print(f"{cfg_path}: {e}")
                failed_any = True
            except Exception as e:
                err_console.print(f"{cfg_path}: Pipeline error: {e}")
                failed_any = True
    finally:
        unload_all_engines()
    if failed_any:
        raise typer.Exit(code=1)


@app.command("merge-shards", help="Merge sharded outputs (run --shard-index) into the root out_dir.")
def merge_shards_cmd(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    wait_lock: float = typer.Option(
        0.0, "--wait-lock",
        help="Seconds to wait for another process to release the root manifest lock.",
    ),
    cleanup: bool = typer.Option(
        False, "--cleanup",
        help="Remove shard directories after a successful merge.",
    ),
    force: bool = typer.Option(
        False, "--force",
        help="Skip the merge free-disk-space precheck.",
    ),
):
    """Merge <out_dir>/shards/shard_* into the root manifest/annotations/depth."""
    from .runner import merge_shards

    cfg = _load_cfg(config)
    try:
        stats = merge_shards(
            cfg, lock_timeout=wait_lock, cleanup=cleanup, force=force
        )
    except Exception as e:
        err_console.print(f"Merge failed: {e}")
        raise typer.Exit(code=1) from e
    console.print(
        f"Merged [cyan]{stats['shards']}[/] shard(s) -> {cfg.dataset.out_dir}\n"
        f"  manifest records: {stats['manifest_images']} | detect images: "
        f"{stats['detect_images']} | depth PNGs: {stats['depth_pngs']}"
    )
    if stats["skipped_stale_fragments"]:
        console.print(
            f"[yellow]Skipped {stats['skipped_stale_fragments']} fragment(s) from a "
            f"different detect.classes ontology; rerun the affected shards with --redo-detect.[/]"
        )


@models_app.command("prune")
def models_prune(
    key: str = typer.Argument(None, help="Model key to prune (default: all registered models)."),
    keep: int = typer.Option(2, "--keep", min=1, help="Keep newest N snapshots per repo."),
    delete: bool = typer.Option(
        False, "--delete", help="Actually delete old snapshots (default: dry run).",
    ),
):
    """List/delete old cached model snapshots beyond the newest N."""
    from . import hub
    from .core.registry import ModelRegistry

    registry = ModelRegistry.load()
    specs = [registry.get(key)] if key else [
        s for s in registry.all() if not s.provider.startswith("mock")
    ]
    rows: list[tuple[str, str, str]] = []
    for spec in specs:
        hf_id = spec.hf_id
        ms_id = spec.ms_id or hf_id
        if not hf_id:
            continue
        for src, repo in (
            (hub.SOURCE_MODELSCOPE, ms_id), (hub.SOURCE_HF, hf_id),
        ):
            for path in hub.prune_cached_snapshots(
                src, repo, keep=keep, dry_run=not delete
            ):
                rows.append((spec.key, src, path))
    if not rows:
        console.print(f"No cached snapshots beyond keep={keep} to prune.")
        return
    table = Table(title=(
        "Cached snapshots selected for removal"
        if delete else "Cached snapshots that would be removed (dry run)"
    ))
    table.add_column("model")
    table.add_column("source")
    table.add_column("snapshot")
    for key_name, src, path in rows:
        table.add_row(key_name, src, path)
    console.print(table)
    if not delete:
        console.print("[yellow]Dry run: rerun with --delete to remove these snapshots.[/]")
    else:
        console.print(f"Removed [cyan]{len(rows)}[/] old snapshot(s).")


@app.command(help="Run reproducible performance benchmarks and regression gate")
def bench(
    quick: bool = typer.Option(False, "--quick", help="Use smaller inputs for a faster run."),
    json_out: str = typer.Option(None, "--json", help="Write machine-readable results JSON."),
    baseline: str = typer.Option(None, "--baseline", help="Compare against baseline JSON."),
    update_baseline: bool = typer.Option(
        False, "--update-baseline", help="Store current results as --baseline.",
    ),
    tolerance: float = typer.Option(
        0.25, "--tolerance", help="Allowed regression fraction vs baseline.",
    ),
):
    """Run reproducible performance micro-benchmarks (CPU/GPU auto-detected)."""
    from .bench import main as bench_main

    argv: list[str] = []
    if quick:
        argv.append("--quick")
    if json_out:
        argv.extend(["--json", json_out])
    if baseline:
        argv.extend(["--baseline", baseline])
    if update_baseline:
        argv.append("--update-baseline")
    argv.extend(["--tolerance", str(tolerance)])
    raise typer.Exit(code=bench_main(argv))


@app.command(help="Per-task progress (done/failed/pending/ETA), read-only")
def status(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    tasks: str = typer.Option(None, "--tasks", help="Comma list of tasks to report (default: config tasks)."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
):
    """Show per-task progress (done / failed / pending / ETA) without running anything."""
    from .core.pipeline import Manifest
    from .io.dataset import out_paths, scan_images

    cfg = _load_cfg(config)
    images = scan_images(
        cfg.dataset.image_dir, cfg.dataset.patterns,
        exclude_dir=cfg.dataset.out_dir,
    )
    manifest = open_read_store(cfg.dataset.out_dir)
    if manifest is None:
        manifest = Manifest(out_paths(cfg.dataset.out_dir, "x")["manifest"])
    elif getattr(cfg, "storage", "sqlite") == "jsonl":
        manifest.release()
        manifest = Manifest(out_paths(cfg.dataset.out_dir, "x")["manifest"])
    task_list = _parse_task_list(tasks, cfg.tasks)
    current = {str(im) for im in images}
    warnings: list[str] = []

    shard_dirs = _unmerged_shard_dirs(cfg)
    if shard_dirs:
        warnings.append(
            f"{len(shard_dirs)} unmerged shard(s) found under "
            f"{Path(cfg.dataset.out_dir) / 'shards'}; run "
            f"'assistlabel merge-shards -c {config}' to combine them."
        )
    if detect_config_changed(cfg, manifest):
        warnings.append(
            "detect.classes or detect parameters changed since these labels were "
            "produced. Re-run with --redo-detect to refresh all detect labels."
        )
    from .core.params import depth_params_mismatch_count
    from .core.phase_stats import load_phase_wall_seconds
    from .core.sharding import _shard_buckets

    if depth_params_mismatch_count(cfg, manifest):
        warnings.append(
            "depth model/process_res/half changed since these depth maps were "
            "produced. Re-run with --redo-depth to refresh all depth maps."
        )
    if not as_json:
        for w in warnings:
            console.print(f"[yellow]{w}[/]")

    wall_by_task = load_phase_wall_seconds(cfg.dataset.out_dir)
    rows = []
    failures: list[dict] = []
    agg = {
        task: {"done": 0, "failed": 0, "sec_sum": 0.0, "sec_n": 0}
        for task in task_list
    }
    if hasattr(manifest, "iter_task_rows"):
        # Single streaming SQL pass over task rows (no full record dicts).
        for key, task, status, seconds, error, _extras in manifest.iter_task_rows(
            task_list, include_extras=False
        ):
            if key not in current:
                continue
            bucket = agg.get(task)
            if bucket is None:
                continue
            if status == "done":
                bucket["done"] += 1
                if seconds is not None:
                    bucket["sec_sum"] += float(seconds)
                    bucket["sec_n"] += 1
            elif status == "failed":
                bucket["failed"] += 1
                if len(failures) < 50:
                    failures.append({
                        "image": key, "task": task, "error": error,
                    })
    else:
        for rec in manifest.records.values():
            if rec.get("image") not in current:
                continue
            entries = rec.get("tasks", {})
            for task in task_list:
                entry = entries.get(task, {})
                bucket = agg[task]
                if entry.get("status") == "done":
                    bucket["done"] += 1
                    if entry.get("seconds") is not None:
                        bucket["sec_sum"] += float(entry["seconds"])
                        bucket["sec_n"] += 1
                elif entry.get("status") == "failed":
                    bucket["failed"] += 1
                    if len(failures) < 50:
                        failures.append({
                            "image": rec.get("image"),
                            "task": task,
                            "error": entry.get("error"),
                        })
    for task in task_list:
        bucket = agg[task]
        done = bucket["done"]
        failed = bucket["failed"]
        pending = max(len(images) - done - failed, 0)
        avg = bucket["sec_sum"] / bucket["sec_n"] if bucket["sec_n"] else None
        wall = wall_by_task.get(task)
        eta_rate = wall if wall is not None else avg
        eta = (
            _fmt_eta(eta_rate * pending)
            if (eta_rate is not None and pending) else "-"
        )
        rows.append({
            "task": task,
            "done": done,
            "failed": failed,
            "pending": pending,
            "avg_seconds": round(avg, 3) if avg is not None else None,
            "wall_seconds": round(wall, 3) if wall is not None else None,
            "eta": eta,
        })

    def _shard_idx(sd: Path) -> int | None:
        try:
            return int(sd.name.split("_", 1)[1])
        except (IndexError, ValueError):
            return None

    shard_rows = []
    sorted_shards = sorted(shard_dirs)
    n_shards = len(sorted_shards)
    indices = [_shard_idx(sd) for sd in sorted_shards]
    contiguous = sorted(i for i in indices if i is not None) == list(range(n_shards))
    assigned_sets: list[set[str]] | None = None
    if contiguous and n_shards:
        try:
            assigned_sets = [
                {str(p) for p in bucket}
                for bucket in _shard_buckets(images, n_shards)
            ]
        except Exception:  # noqa: BLE001
            assigned_sets = None
    for sd, s_idx in zip(sorted_shards, indices):
        sm = open_read_store(sd)
        if sm is None:
            sm = Manifest(sd / "manifest.jsonl")
        meta_assigned: int | None = None
        meta_path = sd / "shard_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                val = meta.get("assigned")
                if isinstance(val, int) and val >= 0:
                    meta_assigned = val
            except (OSError, json.JSONDecodeError, AttributeError):
                meta_assigned = None
        assigned = (
            assigned_sets[s_idx]
            if meta_assigned is None and assigned_sets is not None
            and s_idx is not None else None
        )
        wall_map = load_phase_wall_seconds(sd)
        counts = {}
        for task in task_list:
            done = failed = 0
            seconds = []
            for img_key, rec in sm.records.items():
                if assigned is not None and img_key not in assigned:
                    continue
                entry = rec.get("tasks", {}).get(task, {})
                st = entry.get("status")
                if st == "done":
                    done += 1
                    if entry.get("seconds") is not None:
                        seconds.append(float(entry["seconds"]))
                elif st == "failed":
                    failed += 1
            if meta_assigned is not None:
                pending = max(meta_assigned - done - failed, 0)
            elif assigned is not None:
                pending = max(len(assigned) - done - failed, 0)
            else:
                pending = 0
            avg = sum(seconds) / len(seconds) if seconds else None
            wall = wall_map.get(task)
            eta_rate = wall if wall is not None else avg
            eta = (
                _fmt_eta(eta_rate * pending)
                if (eta_rate is not None and pending) else "-"
            )
            counts[task] = {
                "done": done,
                "failed": failed,
                "pending": pending,
                "avg_seconds": round(avg, 3) if avg is not None else None,
                "wall_seconds": round(wall, 3) if wall is not None else None,
                "eta": eta,
            }
        shard_rows.append({
            "shard": sd.name,
            "images": len(sm.records),
            "assigned": (
                meta_assigned if meta_assigned is not None
                else (len(assigned) if assigned is not None else None)
            ),
            "tasks": counts,
        })
        if hasattr(sm, "release"):
            sm.release()

    if hasattr(manifest, "release"):
        manifest.release()
    if as_json:
        typer.echo(json.dumps({
            "images": len(images),
            "tasks": rows,
            "warnings": warnings,
            "failures": failures,
            "shards": shard_rows,
        }, ensure_ascii=False))
        return

    table = Table(title=f"Progress ({len(images)} images discovered)")
    for col in ("task", "done", "failed", "pending", "avg s/img", "wall s/img", "eta"):
        table.add_column(col)
    for row in rows:
        avg = row["avg_seconds"]
        wall = row["wall_seconds"]
        table.add_row(
            row["task"], str(row["done"]),
            str(row["failed"]) if row["failed"] else "0",
            str(row["pending"]),
            f"{avg:.2f}" if avg is not None else "-",
            f"{wall:.2f}" if wall is not None else "-",
            row["eta"],
        )
    console.print(table)

    if shard_rows:
        stable = Table(title=f"Unmerged shards ({len(shard_rows)})")
        stable.add_column("shard")
        stable.add_column("images", justify="right")
        for task in task_list:
            stable.add_column(f"{task} d/f/p (eta)", justify="right")
        for sr in shard_rows:
            stable.add_row(
                sr["shard"], str(sr["images"]),
                *[
                    f"{sr['tasks'][t]['done']}/{sr['tasks'][t]['failed']}/"
                    f"{sr['tasks'][t]['pending']} ({sr['tasks'][t]['eta']})"
                    for t in task_list
                ],
            )
        console.print(stable)


def _auto_workers(workers: int) -> int:
    """Explicit worker count wins; 0 = auto from available CPUs."""
    if workers > 0:
        return int(workers)
    cpu = available_cpu_count()
    return max(2, min(max_auto_workers(cpu), cpu // 2))


def _fmt_eta(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}min"
    return f"{seconds / 3600:.1f}h"


def _unmerged_shard_dirs(cfg: "RunConfig") -> list[Path]:
    shards = Path(cfg.dataset.out_dir) / "shards"
    if not shards.is_dir():
        return []
    return [p for p in shards.iterdir() if p.is_dir() and p.name.startswith("shard_")]


def detect_config_changed(cfg: "RunConfig", manifest: "Manifest") -> bool:
    """True when classes or label-affecting detect params differ from labels."""
    from .core.params import (
        _detect_geometry_hash,
        _detect_params_hash,
        _ontology_hash,
        _ontology_order_hash,
        _task_extras_dict,
    )

    current_ont = _ontology_hash(cfg)
    current_order = _ontology_order_hash(cfg)
    current_params = _detect_params_hash(cfg)
    current_geometry = _detect_geometry_hash(cfg)
    fast = getattr(manifest, "task_extras_mismatch_count", None)
    if fast is not None:
        return int(fast("detect", {
            "ontology_hash": current_ont,
            "ontology_order_hash": current_order,
            "detect_params_hash": current_params,
            "detect_geometry_hash": current_geometry,
        })) > 0
    if hasattr(manifest, "iter_task_rows"):
        rows = manifest.iter_task_rows(["detect"])
        for _key, _task, status, _sec, _err, extras_json in rows:
            if status != "done":
                continue
            entry = _task_extras_dict(extras_json)
            if entry.get("ontology_hash") not in (None, current_ont):
                return True
            if entry.get("ontology_order_hash") not in (None, current_order):
                return True
            if entry.get("detect_params_hash") not in (None, current_params):
                return True
            if entry.get("detect_geometry_hash") not in (None, current_geometry):
                return True
        return False
    for rec in manifest.records.values():
        entry = rec.get("tasks", {}).get("detect", {})
        if entry.get("status") != "done":
            continue
        if entry.get("ontology_hash") not in (None, current_ont):
            return True
        if entry.get("ontology_order_hash") not in (None, current_order):
            return True
        if entry.get("detect_params_hash") not in (None, current_params):
            return True
        if entry.get("detect_geometry_hash") not in (None, current_geometry):
            return True
    return False




@app.command(help="Export labels: coco=COCO JSON, yolo=boxes, yolo-seg=polygons, labelme=X-AnyLabeling")
def export(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    fmt: str = typer.Option("yolo", "--format", help="yolo (boxes) | yolo-seg (polygons)"),
    split: float = typer.Option(0.75, "--split", help="Train fraction (<1.0 writes a val split too)."),
    seed: int = typer.Option(0, "--seed", help="Random seed for train/val split."),
    simplify: float = typer.Option(
        0.0, "--simplify",
        help="Polygon simplification epsilon ratio for yolo-seg (0=off, e.g. 0.002).",
    ),
    workers: int = typer.Option(
        0, "--workers",
        help="Parallel worker threads for exporting (0 = auto from CPU cores).",
    ),
    output: Path = typer.Option(
        None, "--output",
        help="Output path for --format coco (default: <out_dir>/annotations.json).",
    ),
):
    """从 SQLite 标注导出 COCO/ultralytics/labelme（COCO 仅在请求时生成）。

    detect/annotations.json 本身就是标准 COCO，可直接用 pycocotools 读取；
    yolo / yolo-seg 布局按需从此派生。
    """
    from .io.annotations import export_ultralytics

    cfg = _load_cfg(config)
    if fmt not in ("coco", "yolo", "yolo-seg", "labelme"):
        err_console.print(
            f"Unknown format: {fmt} (valid: coco, yolo, yolo-seg, labelme)"
        )
        raise typer.Exit(code=2)
    if simplify < 0 or simplify > 0.5:
        err_console.print(f"--simplify must be between 0 and 0.5, got {simplify}")
        raise typer.Exit(code=2)
    if workers < 0:
        err_console.print(f"--workers must be >= 0 (0 = auto), got {workers}")
        raise typer.Exit(code=2)
    n_workers = _auto_workers(workers)

    root_out = Path(cfg.dataset.out_dir)
    store = open_read_store(root_out)
    categories = [
        {"id": i + 1, "name": name, "supercategory": ""}
        for i, name in enumerate(cfg.detect.classes)
    ]
    if fmt == "coco":
        target = Path(output) if output is not None else (
            root_out / "annotations.json"
        )
        if store is not None:
            try:
                store.export_coco(target, categories)
            finally:
                store.release()
        elif (root_out / "annotations.json").exists():
            if target.resolve() != (root_out / "annotations.json").resolve():
                target.write_bytes((root_out / "annotations.json").read_bytes())
        else:
            err_console.print(
                "No SQLite store or annotations.json found - run the detect task first"
            )
            raise typer.Exit(code=1)
        console.print(f"COCO -> [cyan]{target}[/]")
        return

    import tempfile

    temp_ctx = None
    if store is not None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="assistlabel_export_")
        coco_json = Path(temp_ctx.name) / "annotations.json"
        try:
            store.export_coco(coco_json, categories)
        except Exception as exc:  # noqa: BLE001
            temp_ctx.cleanup()
            err_console.print(f"COCO export failed: {exc}")
            raise typer.Exit(code=1) from exc
        finally:
            store.release()
    else:
        coco_json = root_out / "annotations.json"
        if not coco_json.exists():
            shard_dirs = _unmerged_shard_dirs(cfg)
            if shard_dirs:
                err_console.print(
                    f"{coco_json} not found; {len(shard_dirs)} unmerged shard(s) exist - "
                    f"run 'assistlabel merge-shards -c {config}' first"
                )
            else:
                err_console.print(f"{coco_json} not found - run the detect task first")
            raise typer.Exit(code=1)
    try:
        if fmt == "labelme":
            from .io.annotations import export_labelme

            out_dir = root_out / "labelme"
            stats = export_labelme(
                coco_json, out_dir, image_dir=cfg.dataset.image_dir,
                workers=n_workers,
            )
            console.print(
                f"LabelMe -> [cyan]{out_dir}[/]: images={stats['images']} "
                f"shapes={stats['shapes']}"
            )
            return
        out_dir = root_out / "ultralytics"
        stats = export_ultralytics(
            coco_json, out_dir, image_dir=cfg.dataset.image_dir, split=split,
            seed=seed, segmentation=(fmt == "yolo-seg"), simplify=simplify,
            workers=n_workers,
        )
        console.print(
            f"{fmt.upper()} -> [cyan]{out_dir}[/]: train={stats['train']} val={stats['val']} "
            "(images/ labels/ data.yaml)"
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


@app.command("viz", help="Generate/refresh viz (depth_viz/detect_viz/semantic_viz) from existing labels, no re-inference.")
def viz_cmd(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    kind: str = typer.Option("depth,detect,semantic", "--kind",
                             help="comma list: depth,detect,semantic"),
    limit: int = typer.Option(None, "--limit", help="Only render the first N images per kind."),
    workers: int = typer.Option(
        0, "--workers",
        help="Parallel worker threads for rendering (0 = auto from CPU cores).",
    ),
    skip_empty: bool = typer.Option(
        False, "--skip-empty",
        help="Skip semantic/detect rendering for images with zero annotations.",
    ),
    max_side: int = typer.Option(
        0, "--max-side",
        help="Downscale preview images so their longest edge is <= N (0 = original).",
    ),
):
    """从已有标注产物生成/刷新可视化（depth_viz/detect_viz/semantic_viz），不重新推理。"""
    from .runner import build_viz

    cfg = _load_cfg(config)
    if limit is not None and limit < 1:
        err_console.print(f"--limit must be >= 1, got {limit}")
        raise typer.Exit(code=2)
    if workers < 0:
        err_console.print(f"--workers must be >= 0 (0 = auto), got {workers}")
        raise typer.Exit(code=2)
    if max_side < 0:
        err_console.print(f"--max-side must be >= 0 (0 = original), got {max_side}")
        raise typer.Exit(code=2)
    counts = build_viz(
        cfg, [k.strip() for k in kind.split(",")], limit=limit,
        workers=_auto_workers(workers), skip_empty=skip_empty,
        max_side=max_side,
    )
    console.print(
        f"Generated: depth_viz={counts['depth']}, detect_viz={counts['detect']}, "
        f"semantic_viz={counts['semantic']}"
    )


@app.command(help="QA: class distribution / score hist / depth validity report + review list")
def validate(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    report_path: Path = typer.Option(None, "--report", help="HTML report output path."),
    sample: int = typer.Option(50, "--sample", help="Size of the stratified review list (0 disables)."),
    seed: int = typer.Option(0, "--seed", help="Random seed for within-stratum review sampling."),
):
    """QA statistics, HTML report, and a lowest-confidence review list."""
    from .qa import collect_stats_and_review, write_report

    cfg = _load_cfg(config)
    out_dir = Path(cfg.dataset.out_dir)
    has_store = store_path(out_dir).exists() and getattr(cfg, "storage", "sqlite") == "sqlite"
    if _unmerged_shard_dirs(cfg) and not has_store and not (out_dir / "annotations.json").exists():
        console.print(
            f"[yellow]Unmerged shard outputs found under {out_dir / 'shards'}; "
            f"run 'assistlabel merge-shards -c {config}' before validate.[/]"
        )
    coco_path = out_dir / "annotations.json"
    try:
        stats, review = collect_stats_and_review(out_dir, n=max(0, sample), seed=seed)
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"{coco_path} unreadable: {exc}")
        raise typer.Exit(code=1) from exc
    report_path = report_path or (out_dir / "report.html")
    write_report(stats, report_path)
    console.print(f"Report -> [cyan]{report_path}[/]")

    table = Table(title="Class distribution")
    table.add_column("class"); table.add_column("count", justify="right")
    for k, v in stats["class_counts"].items():
        table.add_row(k, str(v))
    console.print(table)
    if stats["depth_valid_ratio_mean"] is not None:
        console.print(f"Depth valid-pixel ratio (mean): {stats['depth_valid_ratio_mean']}")
    if stats["errors"]:
        console.print(
            f"[yellow]{len(stats['errors'])} failed record(s) in manifest "
            f"(see report.html)[/]"
        )

    if sample > 0:
        list_path = Path(cfg.dataset.out_dir) / "review_list.txt"
        list_path.write_text("\n".join(review), encoding="utf-8")
        console.print(f"Review list ({len(review)} images, stratified) -> [cyan]{list_path}[/]")


@app.command(help="Output integrity check: torn writes / source changes; --repair resets bad entries")
def verify(
    config: Path = typer.Option(Path("run.yaml"), "--config", "-c"),
    repair: bool = typer.Option(False, "--repair", help="Reset broken manifest entries for reprocessing."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    deep: bool = typer.Option(False, "--deep", help="Also check SQLite integrity, payload/task consistency and source dimensions."),
    quick: bool = typer.Option(
        False, "--quick",
        help="Skip per-annotation geometry/structure checks (faster on large COCO files).",
    ),
    workers: int = typer.Option(
        0, "--workers",
        help="Parallel worker threads for PNG/source checks (0 = auto from CPU cores).",
    ),
):
    """Check every 'done' record's files are intact (crash / torn-write detection)."""
    from .verify import Issue, repair as do_repair, verify_outputs

    cfg = _load_cfg(config)
    if workers < 0:
        err_console.print(f"--workers must be >= 0 (0 = auto), got {workers}")
        raise typer.Exit(code=2)
    shard_dirs = _unmerged_shard_dirs(cfg)
    warning = None
    if shard_dirs:
        warning = (
            f"{len(shard_dirs)} unmerged shard(s) under "
            f"{Path(cfg.dataset.out_dir) / 'shards'} are not checked; run "
            f"'assistlabel merge-shards -c {config}' first."
        )
        if not as_json:
            console.print(f"[yellow]Note: {warning}[/]")
    issues = verify_outputs(
        cfg, deep=deep, workers=_auto_workers(workers), quick=quick
    )
    if as_json:
        payload = {
            "issues": [
                {"image": i.image, "task": i.task, "kind": i.kind, "detail": i.detail}
                for i in issues
            ],
        }
        if warning:
            payload["warnings"] = [warning]
        if repair and issues:
            payload["repaired"] = do_repair(cfg, issues)
        typer.echo(json.dumps(payload, ensure_ascii=False))
        return
    if not issues:
        console.print("[green]All outputs intact.[/]")
        return
    table = Table(title=f"{len(issues)} integrity issue(s)")
    for col in ("image", "task", "kind", "detail"):
        table.add_column(col)
    for issue in issues[:30]:
        table.add_row(Path(issue.image).name, issue.task, issue.kind, issue.detail)
    console.print(table)
    if len(issues) > 30:
        console.print(f"  ... and {len(issues) - 30} more")
    if repair:
        n = do_repair(cfg, issues)
        console.print(f"[yellow]Reset {n} manifest entries.[/] Re-run with --resume to reprocess them.")
    else:
        console.print("Run again with --repair to reset these entries for reprocessing.")


@app.command("help")
def help_cmd(
    command: list[str] = typer.Argument(
        None, help="command name to query, multi-level: run / models / models download"
    ),
):
    """Show command usage (same as --help), supports multi-level subcommands."""
    import typer.main

    root = typer.main.get_command(app)
    ctx = typer.Context(root, info_name="assistlabel")
    target = root
    for part in command or []:
        # 鸭子类型判断 Group（部分环境下 isinstance 检查不可靠）
        if not hasattr(target, "get_command"):
            err_console.print(f"'{' '.join(command)}' has no subcommand '{part}'")
            raise typer.Exit(code=2)
        sub = target.get_command(ctx, part)
        if sub is None:
            err_console.print(f"Unknown command '{part}' (see assistlabel --help)")
            raise typer.Exit(code=2)
        ctx = typer.Context(sub, parent=ctx, info_name=part)
        target = sub
    help_text = target.get_help(ctx)
    if help_text:  # newer Typer/Rich prints directly and returns ""
        console.print(help_text)


# ---------------------------------------------------------------------------
@models_app.command("list")
def models_list(
    kind: str = typer.Option(None, "--kind", help="filter by kind: depth | detect_segment"),
):
    """Browse all registered models (with notes) before downloading."""
    registry = ModelRegistry.load()
    models = [m for m in registry.all()
              if kind is None or m.kind == kind or m.provider == kind]
    table = Table(title="Model registry - run 'assistlabel models download <key>' to fetch")
    for col, w in (("key", None), ("kind", None), ("domain", None), ("repo", None), ("notes", 46)):
        table.add_column(col, overflow="fold" if w else None, max_width=w)
    for spec in models:
        table.add_row(
            f"[bold]{spec.key}[/]", spec.kind, spec.domain or "-", spec.hf_id or "-",
            (spec.notes or "-")[:56],
        )
    console.print(table)
    console.print("Download: assistlabel models download <key>   Details: assistlabel models info <key>")


@models_app.command("info")
def models_info(key: str = typer.Argument(..., help="model key, see models list")):
    """Show full spec of one model."""
    registry = ModelRegistry.load()
    try:
        spec = registry.get(key)
    except KeyError as e:
        err_console.print(str(e))
        raise typer.Exit(code=2) from e
    console.print_json(json.dumps(spec.to_dict(), ensure_ascii=False))


@models_app.command("download")
def models_download(
    key: str = typer.Argument(..., help="model key, see models list"),
    source: str = typer.Option("auto", "--source", help="auto | modelscope | huggingface"),
):
    """预下载模型权重（默认 ModelScope 优先，国内直连）。"""
    from . import hub
    from .core.registry import KIND_DEPTH, ModelRegistry

    if source not in hub.VALID_SOURCES:
        err_console.print(f"Unknown source '{source}'. Valid: {', '.join(hub.VALID_SOURCES)}")
        raise typer.Exit(code=2)
    try:
        spec = ModelRegistry.load().get(key)
    except KeyError as e:
        err_console.print(str(e))
        raise typer.Exit(code=2) from e
    if spec.provider.startswith("mock"):
        err_console.print(f"'{key}' is a mock model - nothing to download.")
        raise typer.Exit(code=2)

    with console.status(f"[bold]Downloading {key} (source={source}) ...") as status:
        last_update: dict[str, float] = {}

        def _progress(name: str) -> None:
            status.update(f"[bold]Downloading {key} (source={source})[/]: {name}")

        def _byte_progress(name: str, done: int, total: int) -> None:
            now = time.monotonic()
            if total > 0 and done < total and now - last_update.get(name, 0.0) < 0.15:
                return
            last_update[name] = now
            if total > 0:
                pct = min(100.0, 100.0 * done / total)
                status.update(
                    f"[bold]Downloading {key} (source={source})[/]: {name} "
                    f"{done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.0f}%)"
                )
            else:
                status.update(
                    f"[bold]Downloading {key} (source={source})[/]: {name} "
                    f"{done / 1e6:.1f} MB"
                )

        if spec.provider in _FILE_BASED_PROVIDERS:
            import importlib

            mod = importlib.import_module(_FILE_BASED_PROVIDERS[spec.provider])
            path = hub.resolve_model_dir_files(
                spec.hf_id, spec.ms_id, mod.REQUIRED_FILES,
                source=source, revision=spec.revision, progress=_progress,
                byte_progress=_byte_progress,
            )
            if path is None:
                err_console.print(
                    f"Could not fetch {key}: install 'modelscope' or 'huggingface_hub' "
                    "and check network / token access."
                )
                raise typer.Exit(code=1)
            console.print(f"Weights ready -> [cyan]{path}[/]")
        else:
            # snapshot-based providers (depth engines)
            path = hub.resolve_model_dir(
                spec.hf_id, spec.ms_id, source=source, revision=spec.revision
            )
            console.print(f"Model ready -> [cyan]{path}[/]")


@models_app.command("verify")
def models_verify(
    key: str = typer.Argument(None, help="Model key to verify (default: all registered models)."),
    compute_hash: bool = typer.Option(
        False, "--hash", help="Also compute SHA-256 for cached files (slow for large weights).",
    ),
):
    """Verify cached model files are complete (and optionally print SHA-256)."""
    import importlib

    from . import hub
    from .core.registry import ModelRegistry

    registry = ModelRegistry.load()
    specs = [registry.get(key)] if key else [
        s for s in registry.all() if not s.provider.startswith("mock")
    ]
    rows = []
    bad = 0
    for spec in specs:
        if spec.provider.startswith("mock"):
            rows.append((spec.key, "mock", "nothing to verify"))
            continue
        try:
            if spec.provider in _FILE_BASED_PROVIDERS:
                mod = importlib.import_module(_FILE_BASED_PROVIDERS[spec.provider])
                files = list(mod.REQUIRED_FILES)
            else:
                files = ["config.json"]
            path = hub.cached_model_dir(spec.hf_id, spec.ms_id, files)
        except Exception as exc:  # noqa: BLE001
            rows.append((spec.key, "error", str(exc)))
            bad += 1
            continue
        if not path:
            rows.append((spec.key, "missing", "not in local cache"))
            bad += 1
            continue
        result = hub.check_cached_files(path, files, compute_hash=compute_hash)
        if result["issues"]:
            rows.append((spec.key, "broken", "; ".join(result["issues"])))
            bad += 1
        else:
            detail = path if not compute_hash else (
                "; ".join(f"{n}: {h[:16]}..." for n, h in result["hashes"].items())
            )
            rows.append((spec.key, "ok", detail))
    table = Table(title="Model cache verification")
    table.add_column("model")
    table.add_column("status")
    table.add_column("detail")
    for model_key, status, detail in rows:
        style = {"ok": "green", "broken": "red", "missing": "yellow",
                 "error": "red", "mock": "dim"}.get(status, "")
        table.add_row(model_key, f"[{style}]{status}[/]", detail)
    console.print(table)
    if bad:
        raise typer.Exit(code=1)


@models_app.command("check")
def models_check():
    """环境体检：torch/CUDA、transformers、modelscope、下载源逐项检查。"""
    import importlib.util
    import os

    rows: list[tuple[str, str, str]] = []

    def check(name: str, module: str, hint: str = ""):
        found = importlib.util.find_spec(module) is not None
        detail = "installed" if found else f"missing  {hint}"
        rows.append((name, "ok" if found else "fail", detail))

    torch_ok = importlib.util.find_spec("torch") is not None
    if torch_ok:
        import torch

        rows.append(("torch", "ok", f"v{torch.__version__}, cuda={torch.cuda.is_available()}"))
    else:
        rows.append(("torch", "fail", "missing  pip install torch --index-url https://download.pytorch.org/whl/cu128"))
    check("transformers", "transformers", "pip install 'transformers>=5'  # SAM3 support")
    check("depth_anything_3 (DA3)", "depth_anything_3",
          'pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3"')
    check("modelscope (download source)", "modelscope",
          "pip install modelscope  # ModelScope 优先下载源, 国内直连")
    check("pycocotools (RLE)", "pycocotools", "pip install pycocotools  # COCO RLE export")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    rows.append(("HF_TOKEN", "ok" if token else "warn",
                 "set (HF fallback source)" if token else
                 "not set - only needed when falling back to huggingface.co"))
    rows.append(("Download source", "ok",
                 "run.yaml download.source=auto -> ModelScope 优先, HF 兜底"))

    # Which registered weights are already present in local caches?
    try:
        import importlib

        from . import hub

        registry = ModelRegistry.load()
        cached_models: list[str] = []
        missing_models: list[str] = []
        cached_paths: dict[str, str] = {}
        for spec in registry.all():
            if spec.provider.startswith("mock"):
                continue
            try:
                if spec.provider in _FILE_BASED_PROVIDERS:
                    mod = importlib.import_module(_FILE_BASED_PROVIDERS[spec.provider])
                    files = list(mod.REQUIRED_FILES)
                else:
                    files = ["config.json"]
                path = hub.cached_model_dir(spec.hf_id, spec.ms_id, files)
            except Exception:  # noqa: BLE001 - optional deps/providers
                path = None
            if path:
                cached_models.append(spec.key)
                cached_paths[spec.key] = path
            else:
                missing_models.append(spec.key)
        status = "warn" if missing_models else "ok"
        detail = f"cached: {', '.join(cached_models) or '-'}"
        if missing_models:
            detail += f" | missing: {', '.join(missing_models)}"
        rows.append(("Weights cache", status, detail))

        default_notes = []
        all_defaults = True
        for kind, prefs in (("depth", _DEPTH_PREFERENCE),
                            ("detect", _DETECT_PREFERENCE)):
            pick = _pick_default(registry, kind, prefs)
            if not pick:
                continue
            path = cached_paths.get(pick)
            if path is None:
                all_defaults = False
                default_notes.append(f"{kind}={pick} missing")
            else:
                short = path if len(path) <= 80 else "..." + path[-77:]
                default_notes.append(f"{kind}={pick} ok ({short})")
        if default_notes:
            rows.append((
                "Default models",
                "ok" if all_defaults else "warn",
                " | ".join(default_notes),
            ))
    except Exception as exc:  # noqa: BLE001
        rows.append(("Weights cache", "warn", f"check failed: {exc}"))

    table = Table(title="Environment preflight")
    table.add_column("component")
    table.add_column("status")
    table.add_column("detail")
    for name, status, detail in rows:
        style = {"ok": "green", "warn": "yellow", "fail": "red"}.get(status, "")
        table.add_row(name, f"[{style}]{status}[/]", detail)
    console.print(table)


def _version_callback(value: bool):
    if value:
        console.print(f"assistlabel {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(False, "--version", "-V", callback=_version_callback, is_eager=True),
):
    pass


if __name__ == "__main__":
    app()

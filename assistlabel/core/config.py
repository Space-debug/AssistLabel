"""Run configuration: pydantic models + YAML loading.

Every tunable lives in the run config — nothing dataset-specific is hardcoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

VALID_TASKS = ("depth", "detect")


class UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of silently
    keeping the last one (a duplicated class name is almost always a typo)."""

    source_desc = "YAML"


def _no_duplicate_keys(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate key in {loader.source_desc}: '{key}'")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys
)


def _normalize_compile_option(value):
    """Accept bool, None or 'auto' (auto resolves from pending image count)."""
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw == "auto":
            return "auto"
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        if raw == "":
            return None
        raise ValueError("compile must be true/false/auto or null")
    return value


def load_yaml_unique(stream, source_desc: str):
    """``yaml.safe_load`` with duplicate-key rejection for ``source_desc``."""

    class _Loader(UniqueKeyLoader):
        pass

    _Loader.source_desc = source_desc
    return yaml.load(stream, Loader=_Loader)


class DatasetCfg(BaseModel):
    image_dir: Path
    out_dir: Path
    patterns: list[str] = Field(default_factory=lambda: ["*.jpg", "*.jpeg", "*.png", "*.bmp"])


class DepthCfg(BaseModel):
    model: str = "da3-metric-L"
    device: str = "cuda"
    half: bool = Field(
        default=True,
        description="bf16 model weights on CUDA (see engines; fp16 is not used; "
        "DA3 always keeps fp32 weights and uses autocast/tf32 for compute)",
    )
    autocast: bool = Field(
        default=False,
        description="Use bf16 autocast for DA3 backbone compute (upstream "
        "default, faster but cm-level depth differences). Default false keeps "
        "fp32 compute (with TF32 enabled by default).",
    )
    tf32: bool = Field(
        default=True,
        description="Allow TF32 matmul/cuDNN ops for fp32 DA3 layers. Default "
        "true is the balanced setting: ~4x faster with only mm-level depth "
        "differences (MAE ~1.6mm, p99 ~1.4cm, abs_rel 0.017%). Set false for "
        "strict full-fp32 math.",
    )
    fusion: bool = Field(
        default=False,
        description="Optional ImageNet-Pseudo style dual-model fusion: metric "
        "depth model supplies per-image robust affine scale/shift, mono model "
        "supplies detailed relative depth (label = a * mono + b). Default "
        "false keeps single-model output.",
    )
    mono_model: str = Field(
        default="da3-mono-L",
        description="Registry key of the relative-depth mono model used when "
        "depth.fusion is enabled.",
    )
    batch_size: int = Field(default=4, ge=1, description="Images per GPU batch")
    process_res: int = Field(
        default=504, ge=64, le=4096,
        description="DA3 processing resolution (longest edge; 504 default, "
        "raise for finer depth at the cost of speed/memory)",
    )
    prefetch: int = Field(default=4, ge=1, description="Decoded images kept ahead of the GPU")
    prefetch_workers: int = Field(
        default=2, ge=1,
        description="Parallel decode threads feeding the prefetch queue",
    )
    write_workers: int = Field(default=4, ge=1, description="Threads writing PNGs while GPU infers")
    png_compression: int = Field(
        default=1, ge=0, le=9,
        description="PNG compression (0 fastest/largest, 1 balanced default, 9 smallest/slowest)",
    )
    png_strategy: str = Field(
        default="auto",
        description="PNG zlib strategy: auto (smoothness-adaptive), default, "
        "filtered, rle, huffman, or fixed",
    )

    @field_validator("png_strategy")
    @classmethod
    def _check_png_strategy(cls, v: str) -> str:
        valid = ("auto", "default", "filtered", "rle", "huffman", "fixed")
        s = str(v).strip().lower()
        if s not in valid:
            raise ValueError(f"depth.png_strategy must be one of: {', '.join(valid)}")
        return s
    jpeg_decode_scale: int | Literal["auto"] = Field(
        default=1,
        description="Depth-only JPEG reduced decode scale: 1 (full quality "
        "default), 2/4/8 (OpenCV reduced decode; faster but depth changes "
        "~1-1.6%), or 'auto' (largest reduction still >= process_res long "
        "side). Disabled in parallel shared-decode mode/non-preprocessed engines.",
    )

    @field_validator("jpeg_decode_scale", mode="before")
    @classmethod
    def _check_jpeg_decode_scale(cls, v):
        if isinstance(v, str):
            s = v.strip().lower()
            if s == "auto":
                return "auto"
            try:
                v = int(s)
            except ValueError:
                raise ValueError("jpeg_decode_scale must be 1, 2, 4, 8, or 'auto'")
        if isinstance(v, bool) or v not in (1, 2, 4, 8):
            raise ValueError("jpeg_decode_scale must be 1, 2, 4, 8, or 'auto'")
        return int(v)

    compile: bool | Literal["auto"] | None = Field(
        default=False,
        description="torch.compile the DA3 inner network. Default false: "
        "measured no steady-state speedup for DA3 (fp32 46.55 vs 46.64ms/img, "
        "fp32+tf32 11.30 vs 11.18ms/img) while first-batch compile adds "
        "~16-18s; set true/'auto' only to opt in.",
    )
    compile_mode: str | None = Field(
        default=None,
        description="torch.compile mode (None = ASSISTLABEL_COMPILE_MODE env or "
        "'default'; e.g. 'reduce-overhead' / 'max-autotune')",
    )


    @field_validator("compile", mode="before")
    @classmethod
    def _check_depth_compile(cls, v):
        return _normalize_compile_option(v)


class DetectClassSpec(BaseModel):
    """Per-class detect spec: SAM3 prompt + optional conf_thres override."""

    prompt: str
    conf_thres: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("prompt")
    @classmethod
    def _check_prompt(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("detect class prompt must not be empty")
        return v


class DetectCfg(BaseModel):
    model: str = "sam3"
    device: str = "cuda"
    half: bool = Field(
        default=False,
        description="bf16 model weights on CUDA (compute already uses bf16 autocast)",
    )
    conf_thres: float = Field(default=0.5, ge=0.0, le=1.0)
    max_objects_per_prompt: int = Field(default=50, ge=1)
    nms_iou: float = Field(default=0.7, gt=0.0, le=1.0)
    prompt_batch: int | None = Field(
        default=None,
        ge=1,
        description="Prompts decoded per forward; None = VRAM-aware default "
        "(up to 22 on >=40GB, 16 on >=24GB, engine default 8 below). "
        "Lower on <16GB GPUs; OOM automatically falls back to halved batches",
    )
    image_batch: int | None = Field(
        default=None,
        ge=1,
        description="Images vision-encoded together per detect batch. None = "
        "auto from GPU memory (>=40GB: 8, >=20GB: 4, >=12GB: 2, else 1); "
        "set an explicit int to override.",
    )
    decode_batch: int | None = Field(
        default=None,
        ge=1,
        description="Combined decoder batch (images * prompts per forward); "
        "None = memory-safe 16. Raising (32/64) gives ~4% speedup at +8GB "
        "VRAM on 80GB-class cards.",
    )
    stream_overlap: bool | None = Field(
        default=None,
        description="Overlap decoder groups with postprocess/mask D2H on a second "
        "CUDA stream. None = auto (enabled when free VRAM is ample AND the "
        "batch has multiple decoder groups), False disables, True forces. "
        "ASSISTLABEL_STREAM_OVERLAP env overrides auto.",
    )
    seg_format: str = Field(
        default="polygon", description="COCO segmentation format: polygon | rle"
    )
    polygon_simplify: float = Field(
        default=0.0, ge=0.0, le=0.5,
        description="Douglas-Peucker epsilon ratio for polygon segmentation "
        "(0 = exact ultralytics-compatible contours, e.g. 0.002 to shrink JSON)",
    )
    fuse_depth: bool = Field(
        default=False,
        description="When depth/<stem>.png exists, attach mask depth statistics "
        "(depth_median_m/min/max/valid_ratio) to each COCO annotation",
    )
    fast_preprocess: bool = Field(
        default=False,
        description="Use a cv2-based SAM3 image preprocessing path (~7x faster "
        "on 4K images) instead of the transformers processor. Check detection "
        "IoU on your data before enabling.",
    )
    input_size: int | None = Field(
        default=None,
        ge=224,
        le=4096,
        description="Optional SAM3 square input resolution (multiple of the "
        "model patch size, e.g. 896/784). None keeps the native 1008 "
        "(precision-preserving default); lower values trade accuracy for "
        "faster vision encoding.",
    )
    compile: bool | Literal["auto"] | None = Field(
        default="auto",
        description="torch.compile the SAM3 vision encoder and model. Default "
        "'auto' enables when there are enough pending images and the persisted "
        "compile cache is warm (cache warm >=650 images, cold >=2800); true "
        "always enables for maximum steady-state throughput; false disables for "
        "strict bitwise reproducibility. First shape compiles ~10-85s, cache "
        "persists under ~/.cache/assistlabel/torchinductor. Same precision "
        "settings as eager (fp32 weights, bf16 autocast, native 1008 input).",
    )
    compile_mode: str | None = Field(
        default=None,
        description="torch.compile mode (None = ASSISTLABEL_COMPILE_MODE env or "
        "'default'; e.g. 'reduce-overhead' / 'max-autotune')",
    )
    prefetch: int = Field(default=2, ge=1, description="Decoded images kept ahead of the GPU")
    prefetch_workers: int = Field(
        default=2, ge=1,
        description="Parallel decode threads feeding the prefetch queue",
    )
    write_workers: int = Field(default=2, ge=1, description="Threads encoding COCO fragments while GPU infers")
    classes: dict[str, str | DetectClassSpec] = Field(
        default_factory=dict,
        description=(
            "类别名 -> SAM3 提示词。值为字符串时用全局 conf_thres；"
            "值为 {prompt, conf_thres} 时对该类单独设阈值"
        ),
    )

    @field_validator("compile", mode="before")
    @classmethod
    def _check_detect_compile(cls, v):
        return _normalize_compile_option(v)

    @field_validator("seg_format")
    @classmethod
    def _check_seg_format(cls, v: str) -> str:
        if v not in ("polygon", "rle"):
            raise ValueError("detect.seg_format must be 'polygon' or 'rle'")
        return v

    @model_validator(mode="after")
    def _validate_class_prompts(self) -> "DetectCfg":
        seen: dict[str, str] = {}
        for name, prompt in self.class_prompts.items():
            if not str(name).strip():
                raise ValueError("detect class name must not be empty")
            if not prompt:
                raise ValueError(f"detect class '{name}' has an empty prompt")
            if prompt in seen:
                raise ValueError(
                    f"detect classes '{seen[prompt]}' and '{name}' share the same prompt "
                    f"'{prompt}'; duplicate prompts collapse labels — use distinct prompts"
                )
            seen[prompt] = name
        return self

    @property
    def class_prompts(self) -> dict[str, str]:
        """类别名 -> SAM3 提示词（两种写法归一化）。"""
        return {
            name: (v if isinstance(v, str) else v.prompt).strip()
            for name, v in self.classes.items()
        }

    @property
    def class_conf_overrides(self) -> dict[str, float]:
        """带单独阈值的类别 -> conf_thres（仅包含显式覆盖的类）。"""
        return {
            name: v.conf_thres
            for name, v in self.classes.items()
            if not isinstance(v, str) and v.conf_thres is not None
        }


class DownloadCfg(BaseModel):
    """Weight download source policy. auto = ModelScope first, HF fallback."""

    source: str = "auto"

    @field_validator("source")
    @classmethod
    def _check_source(cls, v: str) -> str:
        from ..hub import VALID_SOURCES

        if v not in VALID_SOURCES:
            raise ValueError(f"download.source must be one of: {', '.join(VALID_SOURCES)}")
        return v


class RunConfig(BaseModel):
    dataset: DatasetCfg
    storage: str = Field(
        default="sqlite",
        description="State/annotation store: sqlite (v2 default, WAL DB "
        "state.sqlite3 with legacy JSON/COCO compatibility exports) or jsonl "
        "(v1 manifest.jsonl + annotations.jsonl + annotations.json)",
    )
    compat_exports: bool = Field(
        default=False,
        description="Also write legacy manifest.jsonl / annotations.jsonl / "
        "annotations.json files after/in the run (v1 compatibility). Default "
        "false: state.sqlite3 is the sole default store; use "
        "'assistlabel export --format coco' or export_manifest to materialize "
        "legacy files on demand.",
    )
    png_backend: str = Field(
        default="auto",
        description="PNG backend for depth encode/source decode: auto "
        "(imagecodecs when installed, else opencv), opencv, or imagecodecs "
        "(optional extra: pip install imagecodecs)",
    )
    tasks: list[str] = Field(default_factory=lambda: ["depth", "detect"])

    @field_validator("storage")
    @classmethod
    def _check_storage(cls, v: str) -> str:
        name = str(v).strip().lower()
        if name not in ("sqlite", "jsonl"):
            raise ValueError("storage must be sqlite or jsonl")
        return name

    @field_validator("png_backend")
    @classmethod
    def _check_png_backend(cls, v: str) -> str:
        name = str(v).strip().lower()
        if name not in ("auto", "opencv", "imagecodecs"):
            raise ValueError("png_backend must be auto, opencv, or imagecodecs")
        return name
    pipeline: str = Field(
        default="auto",
        description="Single-process execution pipeline: auto (CUDA depth+detect "
        "with both models fitting VRAM uses the v3 image-centric fused "
        "pipeline; otherwise phased), phased (existing phase pipeline), or "
        "fused (force image-centric fused; requires storage: sqlite and no "
        "manual sharding).",
    )

    @field_validator("pipeline")
    @classmethod
    def _check_pipeline(cls, v: str) -> str:
        name = str(v).strip().lower()
        if name not in ("auto", "phased", "fused"):
            raise ValueError("pipeline must be auto, phased, or fused")
        return name

    parallel_tasks: bool | Literal["auto"] = Field(
        default="auto",
        description="Run depth and detect phases concurrently when both tasks "
        "are enabled and detect.fuse_depth is false (depth CPU/write overlaps "
        "detect GPU; both models stay resident). 'auto' enables it only when "
        "CUDA devices have enough free VRAM for both models.",
    )
    @field_validator("parallel_tasks", mode="before")
    @classmethod
    def _check_parallel_tasks(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            s = v.strip().lower()
            if s == "auto":
                return "auto"
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("0", "false", "no", "off"):
                return False
        raise ValueError("parallel_tasks must be true, false, or 'auto'")
    download: DownloadCfg = Field(default_factory=DownloadCfg)
    depth: DepthCfg = Field(default_factory=DepthCfg)
    detect: DetectCfg = Field(default_factory=DetectCfg)

    @field_validator("tasks")
    @classmethod
    def _check_tasks(cls, v: list[str]) -> list[str]:
        for t in v:
            if t not in VALID_TASKS:
                raise ValueError(f"Unknown task '{t}'. Valid: {', '.join(VALID_TASKS)}")
        return v


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Run config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = load_yaml_unique(f, "run config") or {}
    cfg = RunConfig.model_validate(data)
    # resolve relative paths against the config file location
    base = path.resolve().parent
    if not cfg.dataset.image_dir.is_absolute():
        cfg.dataset.image_dir = base / cfg.dataset.image_dir
    if not cfg.dataset.out_dir.is_absolute():
        cfg.dataset.out_dir = base / cfg.dataset.out_dir
    return cfg

"""Depth Anything 3 engine (ByteDance-Seed/Depth-Anything-3).

Single transformer for any-view depth (+ pose). For our single-image batch
ground truth the Apache-2.0 variants are used:

- ``DA3METRIC-LARGE``: metric scale (via the model's estimated focal);
- ``DA3MONO-LARGE``: relative depth, predicted directly (not disparity).

Requires the DA3 package installed from source (not on PyPI)::

    pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3"
    pip install einops omegaconf imageio huggingface_hub

Weights (config.json + model.safetensors, PyTorchModelHubMixin layout) are
resolved ModelScope-first like every other engine.
"""

from __future__ import annotations

import math
import os
import types
from typing import Any

import numpy as np

from ..core.engine import (
    BaseEngine, DepthResult, EngineError, compile_mode_setting,
    compile_setting, configure_compile_cache,
)

INSTALL_HINT = (
    "DA3 engine needs the official package:\n"
    '  pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3"\n'
    "  pip install einops omegaconf imageio"
)

REQUIRED_FILES = ["config.json", "model.safetensors"]

# DA3's InputProcessor defaults (api.inference: process_res=504,
# process_res_method="upper_bound_resize"); used to predict the processed
# batch shape before inference.
PROCESS_RES = 504
PATCH_SIZE = 14


def _compile_enabled() -> bool:
    """Opt-in torch.compile acceleration (``ASSISTLABEL_COMPILE=1``)."""
    value = os.environ.get("ASSISTLABEL_COMPILE", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _cudnn_benchmark_enabled() -> bool:
    """Opt-in cuDNN autotuning (default off).

    Heavy benchmarks showed cuDNN benchmark on DA3's first forward of each
    batch shape costs ~4.5-5s and transiently allocates ~37GB (cuDNN algorithm
    search), which OOMs 24GB/40GB cards; steady-state gain was only ~7%.
    """
    value = os.environ.get("ASSISTLABEL_CUDNN_BENCHMARK", "").strip().lower()
    return value in ("1", "true", "yes", "on")


def _robust_affine_fit(x: Any, y: Any, torch: Any) -> tuple[float, float] | None:
    """Fit ``y ≈ a*x + b`` with deterministic Tukey-biweight IRLS.

    Used by ImageNet-Pseudo style mono+metric fusion: metric supplies the
    real scale/shift, mono keeps its per-pixel detail. Returns ``None`` when
    the fit is degenerate (too few/constant pixels).
    """
    n = int(x.numel())
    if n < 16:
        return None
    eps = 1e-12
    w = torch.ones_like(x)
    a_t = b_t = None
    for _ in range(3):
        sw = w.sum()
        if not bool(torch.isfinite(sw)) or float(sw) <= eps:
            return None
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        dx = x - mx
        dy = y - my
        var = (w * dx * dx).sum()
        cov = (w * dx * dy).sum()
        if not bool(torch.isfinite(var)) or float(var) <= eps:
            return None
        a_t = cov / var
        b_t = my - a_t * mx
        if not (
            bool(torch.isfinite(a_t)) and bool(torch.isfinite(b_t))
        ):
            return None
        resid = y - (a_t * x + b_t)
        med = torch.median(resid)
        mad = torch.median(torch.abs(resid - med))
        scale = mad * 1.4826
        if not bool(torch.isfinite(scale)) or float(scale) <= 1e-9:
            break
        # Tukey biweight (c=4.685) converges in ~2 iterations even with a
        # sizeable outlier fraction (sky/far pixels etc.).
        u = torch.abs(resid - med) / (4.685 * scale)
        w = torch.where(
            u < 1.0, (1.0 - u * u) ** 2, torch.zeros_like(u)
        )
    if a_t is None or b_t is None:
        return None
    a, b = float(a_t), float(b_t)
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0:
        return None
    return a, b


def _fuse_metric_mono_depth(
    metric: Any, mono: Any, torch: Any, *, max_samples: int = 16384
) -> Any:
    """ImageNet-Pseudo style per-image robust affine mono→metric fusion.

    Batched GPU implementation: all images are fitted in parallel with a
    vectorized Tukey-biweight IRLS (deterministic strided sampling, up to
    ``max_samples`` pixels/image, masked invalid pixels). ``label = a * mono
    + b`` keeps mono detail while ``(a, b)`` come from metric depth per image.
    Pixels invalid in either source (or producing <=0) become 0.
    """
    if tuple(metric.shape) != tuple(mono.shape):
        raise EngineError(
            "depth fusion expects matching metric/mono shapes, got "
            f"{tuple(metric.shape)} vs {tuple(mono.shape)}"
        )
    n_img = int(metric.shape[0])
    if n_img == 0:
        return torch.zeros_like(metric, dtype=torch.float32)
    m = metric.reshape(n_img, -1).float()
    u = mono.reshape(n_img, -1).float()
    valid = torch.isfinite(m) & (m > 0) & torch.isfinite(u) & (u > 0)
    n_pix = int(m.shape[1])
    if n_pix > max_samples:
        stride = (n_pix + max_samples - 1) // max_samples
        idx = torch.arange(0, n_pix, stride, device=m.device)
    else:
        idx = torch.arange(n_pix, device=m.device)
    xs = u[:, idx]
    ys = m[:, idx]
    vs = valid[:, idx]
    w = vs.to(torch.float32)
    valid_count = w.sum(dim=1)
    x = xs
    y = ys
    nan_value = torch.tensor(float("nan"), device=m.device, dtype=m.dtype)
    a = torch.ones(n_img, device=m.device, dtype=m.dtype)
    b = torch.zeros(n_img, device=m.device, dtype=m.dtype)
    var = torch.zeros(n_img, device=m.device, dtype=m.dtype)
    eps = 1e-12
    for _ in range(3):
        sw = w.sum(dim=1)
        sw_safe = torch.where(sw > 0, sw, torch.ones_like(sw))
        mx = (w * x).sum(dim=1) / sw_safe
        my = (w * y).sum(dim=1) / sw_safe
        dx = x - mx[:, None]
        dy = y - my[:, None]
        var = (w * dx * dx).sum(dim=1)
        cov = (w * dx * dy).sum(dim=1)
        good_var = torch.isfinite(var) & (var > eps)
        a_new = cov / torch.where(good_var, var, torch.ones_like(var))
        a_new = torch.where(good_var, a_new, torch.ones_like(a_new))
        b_new = my - a_new * mx
        b_new = torch.where(good_var, b_new, torch.zeros_like(b_new))
        a, b = a_new, b_new
        resid = y - (a[:, None] * x + b[:, None])
        resid_m = torch.where(vs, resid, nan_value)
        med = torch.nanmedian(resid_m, dim=1).values
        med_safe = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
        mad = torch.nanmedian(
            torch.where(vs, torch.abs(resid - med_safe[:, None]), nan_value),
            dim=1,
        ).values
        mad_safe = torch.where(torch.isfinite(mad), mad, torch.zeros_like(mad))
        scale = mad_safe * 1.4826
        scale_ok = torch.isfinite(scale) & (scale > 1e-9)
        denom = 4.685 * torch.where(scale_ok, scale, torch.ones_like(scale))
        u_norm = torch.abs(resid - med_safe[:, None]) / denom[:, None]
        new_w = torch.where(
            vs & (u_norm < 1.0),
            (1.0 - u_norm * u_norm) ** 2,
            torch.zeros_like(u_norm),
        )
        w = torch.where(scale_ok[:, None], new_w, w)
    fit_ok = (
        (valid_count >= 16)
        & torch.isfinite(var)
        & (var > eps)
        & torch.isfinite(a)
        & torch.isfinite(b)
        & (a > 0)
    )
    fused = a[:, None] * u + b[:, None]
    fused_ok = valid & torch.isfinite(fused) & (fused > 0)
    out = torch.where(
        fit_ok[:, None],
        torch.where(fused_ok, fused, torch.zeros_like(fused)),
        torch.where(valid, m, torch.zeros_like(m)),
    )
    return out.reshape_as(metric).to(dtype=torch.float32)


def _nearest_multiple(x: int, p: int = PATCH_SIZE) -> int:
    down = (x // p) * p
    up = down + p
    return up if abs(up - x) <= abs(x - down) else down


def _process_mono_sky_per_view(output):
    """Apply DA3's mono-sky depth fill independently for each image/view.

    The upstream implementation computes one ``sky < 0.3`` mask and one 0.99
    quantile over the whole ``(B, N, H, W)`` tensor, then draws a random
    100k-pixel sample.  For our single-image batching (independent images
    packed along N), that couples unrelated images: a sky-heavy frame changes
    the max depth written for other frames and repeated runs are
    nondeterministic.  This helper preserves the same per-image semantics as
    running each image alone, using deterministic evenly-spaced sampling for
    large masks so batch order does not affect results.
    """
    import torch

    sky = getattr(output, "sky", None)
    depth = getattr(output, "depth", None)
    if not (torch.is_tensor(sky) and torch.is_tensor(depth)):
        return output
    if sky.shape != depth.shape or sky.dim() < 3:
        return output
    lead = sky.shape[:-2]
    n_views = 1
    for dim in lead:
        n_views *= int(dim)
    hw = int(sky.shape[-2]) * int(sky.shape[-1])
    if n_views <= 0 or hw <= 0:
        return output
    sky_2d = sky.reshape(n_views, hw)
    depth_2d = depth.reshape(n_views, hw)
    non_sky = sky_2d < 0.3
    counts = non_sky.sum(dim=1).detach().cpu().tolist()
    valid = [int(c) > 10 and (hw - int(c)) > 10 for c in counts]
    if not any(valid):
        return output

    max_depths = torch.zeros(n_views, dtype=depth.dtype, device=depth.device)
    max_samples = 100000
    counts_int = [int(c) for c in counts]
    offsets: list[int] = []
    total = 0
    for count in counts_int:
        offsets.append(total)
        total += count
    # One boolean-mask extraction for the whole batch keeps per-view sky fill
    # cheap (~1ms for 32 views): segments are concatenated in view order.
    all_values = depth_2d[non_sky]
    big_indices: list[int] = []
    exact_views: list[tuple[int, object]] = []
    for view_idx, ok in enumerate(valid):
        if not ok:
            continue
        count = counts_int[view_idx]
        if count > max_samples:
            big_indices.append(view_idx)
        else:
            start = offsets[view_idx]
            exact_views.append((
                view_idx, all_values[start:start + count],
            ))
    if big_indices:
        big_idx_t = torch.tensor(
            big_indices, device=depth.device, dtype=torch.long
        )
        big_counts = torch.tensor(
            [counts_int[i] for i in big_indices],
            device=depth.device, dtype=torch.float32,
        )
        big_offsets = torch.tensor(
            [offsets[i] for i in big_indices],
            device=depth.device, dtype=torch.long,
        )
        positions = torch.linspace(
            0.0, 1.0, steps=max_samples,
            device=depth.device, dtype=torch.float32,
        )
        sample_idx = (
            positions[None, :] * (big_counts[:, None] - 1.0)
        ).round().long() + big_offsets[:, None]
        sampled = all_values[sample_idx]
        quantiles = torch.quantile(sampled, 0.99, dim=1)
        max_depths[big_idx_t] = quantiles.to(depth.dtype)
    for view_idx, values in exact_views:
        max_depths[view_idx] = torch.quantile(values, 0.99).to(depth.dtype)

    valid_mask = torch.tensor(valid, dtype=torch.bool, device=depth.device)
    apply = (~non_sky) & valid_mask[:, None]
    out_depth = torch.where(
        apply, max_depths[:, None].to(depth.dtype), depth_2d
    )
    output.depth = out_depth.reshape(depth.shape)
    return output


def _resize_to_processed(
    im: np.ndarray, process_res: int, method: str = "upper_bound_resize"
) -> np.ndarray:
    """Reproduce DA3 InputProcessor resize/divisibility math for one image."""
    import cv2

    h, w = im.shape[:2]
    ref = max(w, h) if method == "upper_bound_resize" else min(w, h)
    arr = im
    if ref != process_res:
        scale = process_res / float(ref)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        arr = cv2.resize(arr, (nw, nh), interpolation=interp)
        h, w = arr.shape[:2]
    nw = max(1, _nearest_multiple(w))
    nh = max(1, _nearest_multiple(h))
    if nw != w or nh != h:
        upscale = (nw > w) or (nh > h)
        arr = cv2.resize(
            arr, (nw, nh),
            interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA,
        )
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


class _ShapeBucketCompiledForward:
    """Compile only the first-seen DA3 forward batch shape (opt-in).

    Mirrors ``sam3._ShapeBucketCompiledModel``: compiling only the dominant
    full-batch shape avoids 20-30s recompiles on partial tail batches while
    keeping the speedup for almost all work; any failure stays eager.
    """

    def __init__(self, fn, compile_fn, mode: str = "default"):
        self._fn = fn
        self._compile_fn = compile_fn
        self._mode = mode
        self._compiled = None
        self._compiled_shape = None
        self._disabled = False

    @staticmethod
    def _shape(args, kwargs):
        parts = []
        for value in args:
            if hasattr(value, "shape"):
                parts.append(tuple(value.shape))
            elif isinstance(value, (list, tuple)):
                parts.append(tuple(
                    tuple(x.shape) if hasattr(x, "shape") else x for x in value
                ))
            elif isinstance(value, (bool, int, float, str, type(None))):
                parts.append(value)
            else:
                parts.append(repr(value))
        for key in sorted(kwargs):
            value = kwargs[key]
            if hasattr(value, "shape"):
                parts.append((key, tuple(value.shape)))
            elif isinstance(value, (bool, int, float, str, type(None))):
                parts.append((key, value))
            else:
                parts.append((key, repr(value)))
        return tuple(parts)

    def __call__(self, *args, **kwargs):
        shape = self._shape(args, kwargs)
        if not self._disabled:
            if self._compiled is not None and shape == self._compiled_shape:
                try:
                    return self._compiled(*args, **kwargs)
                except Exception:  # noqa: BLE001 - runtime failure -> eager fallback
                    self._disabled = True
                    self._compiled = None
                    self._compiled_shape = None
            if not self._disabled and self._compiled is None:
                try:
                    compiled = self._compile_fn(
                        self._fn, dynamic=False, mode=self._mode
                    )
                    result = compiled(*args, **kwargs)
                    self._compiled = compiled
                    self._compiled_shape = shape
                    return result
                except Exception:  # noqa: BLE001 - optional acceleration
                    self._disabled = True
        return self._fn(*args, **kwargs)


class _CompiledDa3Forward:
    """Compile DA3's inner network while keeping upstream autocast outside.

    Compiling ``DepthAnything3.forward`` directly hits a Dynamo graph-break bug
    on ``torch.cuda.is_bf16_supported()`` inside its Python wrapper (silently
    falling back eager). Compiling the inner ``self.model`` network and wrapping
    the call in the same autocast/no_grad context gives a working compile path.
    """

    def __init__(
        self, api_model: Any, compile_fn: Any, mode: str = "default",
        autocast: bool = True,
    ):
        self._api_model = api_model
        self._autocast = bool(autocast)
        self._inner = _ShapeBucketCompiledForward(
            api_model.model, compile_fn, mode=mode
        )

    def __call__(
        self,
        image,
        extrinsics=None,
        intrinsics=None,
        export_feat_layers=None,
        infer_gs: bool = False,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "saddle_balanced",
    ):
        import torch

        layers = export_feat_layers if export_feat_layers is not None else []
        if self._autocast:
            autocast_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            autocast_ctx = torch.autocast(
                device_type=image.device.type, dtype=autocast_dtype
            )
        else:
            autocast_ctx = torch.autocast(
                device_type=image.device.type, enabled=False
            )
        with torch.no_grad(), autocast_ctx:
            return self._inner(
                image, extrinsics, intrinsics, layers, infer_gs,
                use_ray_pose, ref_view_strategy,
            )


class DepthAnything3Engine(BaseEngine):
    name = "depth_anything3"

    def __init__(self, hf_id: str, params: dict | None = None):
        self.hf_id = hf_id
        self.params = params or {}
        self.device = "cpu"
        self.resolved_dir: str | None = None
        self._model = None
        self._forward = None
        self._torch = None
        self._inline_ready = False
        # reusable pinned host buffer for fast depth D2H transfers
        self._pinned_depth_buf = None
        # cached on-device ImageNet normalization tensors (mean, std, ndim)
        self._norm_affine: tuple[object, object, int] | None = None
        self._autocast = False
        self._tf32 = False
        self._fusion = False
        self._mono_model = None
        self._mono_forward = None
        self._mono_hf_id: str | None = None

    def _build_forward(self, api_model: Any) -> Any:
        """Build the forward callable for one DA3 API model.

        Preserves the configured compute precision (full fp32 by default,
        optional bf16 autocast) and wraps torch.compile when enabled.
        """
        torch = self._torch
        if self._autocast:
            forward = api_model.forward
        else:
            def _fp32_forward(
                image, extrinsics=None, intrinsics=None,
                export_feat_layers=None, infer_gs=False,
                use_ray_pose=False, ref_view_strategy="saddle_balanced",
            ):
                layers = (
                    export_feat_layers if export_feat_layers is not None else []
                )
                with torch.no_grad(), torch.autocast(
                    device_type=image.device.type, enabled=False
                ):
                    return api_model.model(
                        image, extrinsics, intrinsics, layers, infer_gs,
                        use_ray_pose, ref_view_strategy,
                    )

            forward = _fp32_forward
        if compile_setting(self.params, _compile_enabled()):
            configure_compile_cache()
            compiler = getattr(torch, "compile", None)
            if compiler is not None:
                forward = _CompiledDa3Forward(
                    api_model, compiler,
                    mode=compile_mode_setting(self.params),
                    autocast=self._autocast,
                )
        return forward

    def load(self, device: str = "cuda", half: bool = False, source: str = "auto") -> None:
        try:
            import torch
            from depth_anything_3.api import DepthAnything3
        except ImportError as e:
            raise EngineError(INSTALL_HINT) from e

        self._torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._autocast = bool(self.params.get("autocast", False))
        self._tf32 = bool(self.params.get("tf32", False))
        self._fusion = bool(self.params.get("fusion", False))
        if self.device == "cuda":
            # cuDNN autotuning is opt-in: its first-call algorithm search on
            # this model is very slow / memory hungry (see helper docstring).
            torch.backends.cudnn.benchmark = _cudnn_benchmark_enabled()
            # Default to full fp32 math (precision-preserving); TF32 is an
            # explicit opt-in acceleration for the fp32 layers.
            torch.backends.cuda.matmul.allow_tf32 = self._tf32
            torch.backends.cudnn.allow_tf32 = self._tf32

        from .. import hub

        self.resolved_dir = hub.resolve_model_dir_files(
            self.hf_id, self.params.get("ms_id", ""), REQUIRED_FILES,
            source=source, revision=self.params.get("revision", ""),
        )
        load_from = self.resolved_dir or self.hf_id
        offline = self.resolved_dir is not None

        # Weights stay fp32 on purpose: DA3's depth/pose heads run inside
        # ``torch.autocast(enabled=False)`` while feeding fp32 inputs, so bf16
        # weights would raise dtype mismatches. ``half`` has no extra effect.
        # Full-fp32 compute is the default; autocast/tf32 are explicit opt-ins.
        self._model = DepthAnything3.from_pretrained(
            load_from, local_files_only=offline
        )
        self._model = self._model.to(self.device)
        self._model.eval()
        self._norm_affine = None
        self._use_inline_preprocess()
        self._install_per_view_sky()
        self._forward = self._build_forward(self._model)
        needed = (
            "input_processor", "_prepare_model_inputs", "_normalize_extrinsics",
            "_convert_to_prediction", "_align_to_input_extrinsics_intrinsics",
            "forward",
        )
        self._inline_ready = all(hasattr(self._model, name) for name in needed)
        self._mono_model = None
        self._mono_forward = None
        self._mono_hf_id = None
        if self._fusion:
            mono_key = str(self.params.get("mono_model") or "da3-mono-L")
            from ..core.registry import ModelRegistry

            try:
                mspec = ModelRegistry.load().get(mono_key)
            except KeyError as exc:
                raise EngineError(
                    f"{self.name}: depth.fusion mono_model '{mono_key}' is not "
                    "in the model registry"
                ) from exc
            if mspec.provider != "depth_anything3":
                raise EngineError(
                    f"{self.name}: depth.fusion mono_model '{mono_key}' must be "
                    "a DA3 model"
                )
            if mspec.hf_id == self.hf_id:
                raise EngineError(
                    f"{self.name}: depth.fusion requires mono_model different "
                    f"from depth.model ({self.hf_id})"
                )
            mono_resolved = hub.resolve_model_dir_files(
                mspec.hf_id, mspec.ms_id, REQUIRED_FILES,
                source=source, revision=mspec.revision,
            )
            mono_from = mono_resolved or mspec.hf_id
            self._mono_model = DepthAnything3.from_pretrained(
                mono_from,
                local_files_only=mono_resolved is not None,
            ).to(self.device).eval()
            self._install_per_view_sky(self._mono_model)
            self._mono_hf_id = mspec.hf_id
            self._mono_forward = self._build_forward(self._mono_model)

    def _install_per_view_sky(self, api_model: Any = None) -> None:
        """Make DA3's mono-sky fill independent per image in a batch."""
        api_model = self._model if api_model is None else api_model
        try:
            inner = api_model.model
            original = inner._process_mono_sky_estimation
        except AttributeError:
            return
        if getattr(inner, "_assistlabel_per_view_sky", False):
            return

        def _process(output):
            sky = getattr(output, "sky", None)
            depth = getattr(output, "depth", None)
            if (
                self._torch is not None
                and self._torch.is_tensor(sky)
                and self._torch.is_tensor(depth)
                and sky.shape == depth.shape
                and sky.dim() >= 3
            ):
                return _process_mono_sky_per_view(output)
            return original(output)

        inner._process_mono_sky_estimation = _process
        inner._assistlabel_per_view_sky = True

    def _use_inline_preprocess(self) -> None:
        """Preprocess batches inline instead of DA3's per-batch thread pool,
        using cv2/torch directly instead of PIL round-trips + ToTensor.

        This reproduces DA3's InputProcessor resize/divisibility/normalization
        math exactly for RGB uint8 numpy images (the pipeline's only input
        type) and falls back to the upstream processor for anything else.
        """
        try:
            from depth_anything_3.utils.io.input_processor import InputProcessor
        except Exception:  # noqa: BLE001 - optional/private upstream API
            return

        class _FastInputProcessor(InputProcessor):
            def __call__(
                self, image, extrinsics=None, intrinsics=None,
                process_res: int = 504,
                process_res_method: str = "upper_bound_resize",
                *, num_workers: int = 8, print_progress: bool = False,
                sequential=None, desc: str | None = "Preprocess",
            ):
                supported = (
                    extrinsics is None
                    and intrinsics is None
                    and process_res_method in ("upper_bound_resize", "lower_bound_resize")
                )
                is_rgb_u8 = all(
                    isinstance(im, np.ndarray) and im.ndim == 3 and im.shape[2] == 3
                    and im.dtype == np.uint8
                    for im in image
                )
                if not (supported and is_rgb_u8 and len(image) > 0):
                    return super().__call__(
                        image, extrinsics, intrinsics, process_res,
                        process_res_method, num_workers=1,
                        print_progress=False, sequential=True, desc=desc,
                    )
                import torch

                tensors = []
                for im in image:
                    arr = _resize_to_processed(
                        im, process_res, process_res_method
                    )
                    # Keep a uint8 HWC view; convert into one fp32 batch below
                    # instead of allocating per-image fp32 copies + stack +
                    # two full-size normalization temporaries.
                    tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

                sizes = {tuple(t.shape[1:]) for t in tensors}
                if len(sizes) > 1:
                    # mirror InputProcessor._unify_batch_shapes center crop
                    min_h = min(t.shape[1] for t in tensors)
                    min_w = min(t.shape[2] for t in tensors)
                    cropped = []
                    for t in tensors:
                        H, W = t.shape[1:]
                        top = max(0, (H - min_h) // 2)
                        left = max(0, (W - min_w) // 2)
                        cropped.append(t[:, top:top + min_h, left:left + min_w])
                    tensors = cropped

                h0, w0 = tensors[0].shape[1:]
                batch = torch.empty((len(tensors), 3, h0, w0), dtype=torch.float32)
                for i, t in enumerate(tensors):
                    batch[i].copy_(t)
                mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
                batch.div_(255.0).sub_(mean).div_(std)
                return batch, None, None

        self._model.input_processor = _FastInputProcessor()

    @property
    def process_res(self) -> int:
        return int(self.params.get("process_res", PROCESS_RES) or PROCESS_RES)

    def batch_key_size(self, h: int, w: int) -> tuple[int, int]:
        """Processed (H, W) for an image of size (h, w) without decoding it."""
        scale = self.process_res / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        return _nearest_multiple(max(nh, 1)), _nearest_multiple(max(nw, 1))

    def batch_key(self, image_rgb: np.ndarray) -> tuple[int, int]:
        """Processed (H, W) this image will have after DA3's input processor.

        DA3 center-crops a batch to the smallest member when processed sizes
        differ (``InputProcessor._unify_batch_shapes``), so only images with the
        same processed shape may share a batch — otherwise large images lose
        their borders and the depth is stretched back over the wrong geometry.
        """
        h, w = image_rgb.shape[:2]
        return self.batch_key_size(int(h), int(w))

    def preprocess_image(self, image_rgb: np.ndarray) -> tuple[object, tuple[int, int]]:
        """CPU-only preprocessing for one RGB image (safe in decode threads).

        Returns ``(uint8 CHW tensor at processed resolution, original (h, w))``
        so the decode producer can overlap resize/normalize with GPU inference
        and queued images shrink from full-res RGB to small processed buffers.
        """
        if not self._inline_ready:
            raise EngineError("DA3 preprocessed path unavailable")
        if not (
            isinstance(image_rgb, np.ndarray) and image_rgb.ndim == 3
            and image_rgb.shape[2] == 3 and image_rgb.dtype == np.uint8
        ):
            raise TypeError("preprocess_image expects RGB uint8 HWC ndarray")
        arr = _resize_to_processed(
            image_rgb, self.process_res, "upper_bound_resize"
        )
        t = self._torch.from_numpy(arr).permute(2, 0, 1)
        return t, (int(image_rgb.shape[0]), int(image_rgb.shape[1]))

    def _format_results(
        self, prediction, sizes, *, resize: bool = True
    ) -> list[DepthResult]:
        outs: list[DepthResult] = []
        for (h, w), depth in zip(sizes, prediction.depth):
            d = np.asarray(depth, dtype=np.float32)
            if resize and d.shape != (h, w):
                # DA3 returns depth at the processing resolution (process_res,
                # default 504); our pipeline contract is full original size
                # (detections and depth must share one coordinate frame).
                import cv2

                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            meta = {
                "model": self.hf_id,
                "dtype": (
                    "fp32-weights/bf16-autocast"
                    if self._autocast else "fp32"
                ) + ("+tf32" if self._tf32 else ""),
            }
            if self._fusion:
                meta["fusion"] = "mono-metric-robust-affine"
                meta["mono_model"] = self._mono_hf_id
            out: DepthResult = {
                "depth_m": d,
                "meta": meta,
            }
            if not resize:
                # Caller upsamples in its write workers (keeps the full-res
                # resize off the GPU critical path).
                out["original_size"] = (int(h), int(w))
            outs.append(out)
        return outs

    def _depth_to_cpu_arrays(self, depth_t) -> list[np.ndarray]:
        """Copy a (N, H, W) GPU depth tensor to independent numpy arrays.

        Uses a reusable pinned buffer (~20GB/s) instead of pageable ``.cpu()``
        (~2GB/s); each output copies out so the buffer can be reused.
        """
        torch = self._torch
        if self.device == "cuda" and torch is not None:
            try:
                arr = depth_t.float() if depth_t.dtype != torch.float32 else depth_t
                shape = tuple(int(v) for v in arr.shape)
                buf = self._pinned_depth_buf
                if buf is None or tuple(buf.shape) != shape:
                    buf = torch.empty(shape, dtype=torch.float32, pin_memory=True)
                    self._pinned_depth_buf = buf
                buf.copy_(arr)
                host = buf.numpy()
                return [
                    np.array(host[i], dtype=np.float32, copy=True)
                    for i in range(host.shape[0])
                ]
            except Exception:  # noqa: BLE001 - fall back to pageable transfer
                pass
        arr = depth_t.float() if depth_t.dtype != torch.float32 else depth_t
        host = arr.cpu().numpy()
        return [
            np.array(host[i], dtype=np.float32, copy=True)
            for i in range(host.shape[0])
        ]

    def _normalize_inputs(self, imgs):
        """In-place ImageNet normalization for on-device fp32 model inputs."""
        torch = self._torch
        if torch is None or imgs.numel() == 0:
            return imgs
        ndim = int(imgs.dim())
        cached = self._norm_affine
        if cached is None or cached[0].device != imgs.device or cached[2] != ndim:
            shape = [1] * ndim
            if ndim >= 3:
                shape[-3] = 3
            mean = torch.tensor(
                [0.485, 0.456, 0.406], dtype=torch.float32, device=imgs.device
            ).view(*shape)
            std = torch.tensor(
                [0.229, 0.224, 0.225], dtype=torch.float32, device=imgs.device
            ).view(*shape)
            cached = (mean, std, ndim)
            self._norm_affine = cached
        mean, std, _ndim = cached
        imgs.div_(255.0).sub_(mean).div_(std)
        return imgs

    def _extract_depth_tensor(self, raw: Any, n_images: int) -> Any:
        """Extract a GPU float32 ``(N, H, W)`` depth tensor from DA3 raw output."""
        torch = self._torch
        depth = (
            raw.get("depth") if hasattr(raw, "get")
            else getattr(raw, "depth", None)
        )
        if torch is None or not torch.is_tensor(depth):
            return None
        d = depth
        if d.dim() == 5 and int(d.shape[0]) == 1:
            d = d.squeeze(0)
        if d.dim() == 4:
            if int(d.shape[0]) == 1:
                d = d.squeeze(0)
            elif int(d.shape[-1]) == 1:
                d = d.squeeze(-1)
        if d.dim() == 4 and int(d.shape[-1]) == 1:
            d = d.squeeze(-1)
        if d.dim() != 3 or int(d.shape[0]) != int(n_images):
            return None
        return d.float()

    def _run_fusion_batch(
        self, imgs, ex_t_norm, in_t, sizes, *, resize: bool = True
    ) -> list[DepthResult]:
        """Run metric + mono DA3 models on shared preprocessed input and fuse.

        The two models share one CPU preprocess, one H2D/normalization pass,
        and one pinned D2H transfer; fusion (robust affine ``a*mono + b``) runs
        on GPU so GPU stays busy without intermediate host round-trips.
        """
        torch = self._torch
        if self._mono_model is None or self._mono_forward is None:
            raise EngineError(
                f"{self.name}: depth.fusion mono model is not loaded"
            )
        primary = self._forward or self._model.forward
        raw_metric = primary(
            imgs, ex_t_norm, in_t, [], False, False, "saddle_balanced"
        )
        metric = self._extract_depth_tensor(raw_metric, len(sizes))
        del raw_metric
        raw_mono = self._mono_forward(
            imgs, ex_t_norm, in_t, [], False, False, "saddle_balanced"
        )
        mono = self._extract_depth_tensor(raw_mono, len(sizes))
        del raw_mono
        if metric is None or mono is None:
            raise EngineError(
                f"{self.name}: depth fusion expected raw (1,N,H,W) tensors"
            )
        fused = _fuse_metric_mono_depth(metric, mono, torch)
        del metric, mono
        arrays = self._depth_to_cpu_arrays(fused)
        del fused
        pred = types.SimpleNamespace(depth=arrays)
        return self._format_results(pred, sizes, resize=resize)

    def _run_model_batch(
        self, batch, extrinsics, intrinsics, sizes, *, resize: bool = True
    ) -> list[DepthResult]:
        model = self._model
        # Preprocessed batches arrive as raw uint8 CHW tensors: transfer them
        # 4x smaller and normalize in-place on the device instead of building a
        # full fp32 batch on the CPU. Direct infer_batch() inputs come from
        # InputProcessor already normalized as fp32.
        raw_uint8 = (
            self._torch is not None
            and hasattr(batch, "dtype")
            and batch.dtype == self._torch.uint8
        )
        imgs, ex_t, in_t = model._prepare_model_inputs(
            batch, extrinsics, intrinsics
        )
        del batch
        if raw_uint8:
            self._normalize_inputs(imgs)
        ex_t_norm = model._normalize_extrinsics(
            ex_t.clone() if ex_t is not None else None
        )
        if self._fusion:
            return self._run_fusion_batch(
                imgs, ex_t_norm, in_t, sizes, resize=resize
            )
        forward = self._forward or model.forward
        raw = forward(
            imgs, ex_t_norm, in_t, [], False, False, "saddle_balanced"
        )
        del imgs
        # Fast path: we only consume depth and no input extrinsics/intrinsics
        # exist, so skip upstream OutputProcessor's conversions of the unused
        # sky/conf/extrinsics arrays (the sky map alone costs ~10ms/batch of
        # pageable D2H at B=32) and transfer depth through pinned memory.
        if extrinsics is None and intrinsics is None and self._torch is not None:
            try:
                raw_depth = raw.get("depth") if hasattr(raw, "get") else None
                if self._torch.is_tensor(raw_depth):
                    depth_t = raw_depth.squeeze(0).squeeze(-1)
                    if (
                        depth_t.dim() == 3
                        and int(depth_t.shape[0]) == len(sizes)
                    ):
                        pred = types.SimpleNamespace(
                            depth=self._depth_to_cpu_arrays(depth_t)
                        )
                        return self._format_results(pred, sizes, resize=resize)
            except Exception:  # noqa: BLE001 - fall back to upstream path
                pass
        prediction = model._convert_to_prediction(raw)
        prediction = model._align_to_input_extrinsics_intrinsics(
            extrinsics, intrinsics, prediction, True
        )
        return self._format_results(prediction, sizes, resize=resize)

    def _assemble_preprocessed_batch(self, items: list):
        """Stack prepared uint8 CHW tensors into one uint8 batch tensor.

        Normalization is deferred until after H2D (``_run_model_batch``):
        transferring uint8 is 4x smaller than fp32 and avoids allocating a
        full fp32 batch on the CPU.
        """
        import torch

        tensors = [item[0] for item in items]
        sizes = [item[1] for item in items]
        min_h = min(int(t.shape[1]) for t in tensors)
        min_w = min(int(t.shape[2]) for t in tensors)
        dtype = getattr(tensors[0], "dtype", torch.uint8)
        batch = torch.empty((len(tensors), 3, min_h, min_w), dtype=dtype)
        for i, t in enumerate(tensors):
            H, W = int(t.shape[1]), int(t.shape[2])
            top = max(0, (H - min_h) // 2)
            left = max(0, (W - min_w) // 2)
            batch[i].copy_(t[:, top:top + min_h, left:left + min_w])
        return batch, sizes

    def infer_batch_preprocessed(self, items: list) -> list[DepthResult]:
        """Infer a batch produced by :meth:`preprocess_image`."""
        if self._model is None:
            raise EngineError(f"{self.name}: call load() before infer()")
        if not items:
            return []
        if not self._inline_ready:
            raise EngineError("DA3 preprocessed path unavailable")
        batch, sizes = self._assemble_preprocessed_batch(items)
        return self._run_model_batch(batch, None, None, sizes)

    def infer_batch_preprocessed_raw(self, items: list) -> list[DepthResult]:
        """Like :meth:`infer_batch_preprocessed` but keeps process resolution.

        Returns each depth map at the model's processing resolution together
        with ``original_size`` so the caller's write workers can upsample off
        the GPU critical path.
        """
        if self._model is None:
            raise EngineError(f"{self.name}: call load() before infer()")
        if not items:
            return []
        if not self._inline_ready:
            raise EngineError("DA3 preprocessed path unavailable")
        batch, sizes = self._assemble_preprocessed_batch(items)
        return self._run_model_batch(batch, None, None, sizes, resize=False)

    def infer(self, image_rgb: np.ndarray, **params) -> DepthResult:
        return self.infer_batch([image_rgb], **params)[0]

    def infer_batch(self, images_rgb: list[np.ndarray], **params) -> list[DepthResult]:
        """True batched inference: DA3's native API accepts an image list."""
        if self._model is None:
            raise EngineError(f"{self.name}: call load() before infer()")
        if not images_rgb:
            return []
        model = self._model
        sizes = [(int(im.shape[0]), int(im.shape[1])) for im in images_rgb]
        # Call the inference steps directly to skip DA3's export/colmap checks
        # and the unused _add_processed_images denormalization copy (~25-75ms/img).
        if self._inline_ready:
            imgs_cpu, extrinsics, intrinsics = model.input_processor(
                list(images_rgb), None, None, self.process_res, "upper_bound_resize"
            )
            return self._run_model_batch(
                imgs_cpu, extrinsics, intrinsics, sizes
            )
        prediction = model.inference(
            list(images_rgb), process_res=self.process_res
        )
        return self._format_results(prediction, sizes)

    def unload(self) -> None:
        self._model = None
        self._forward = None
        self._inline_ready = False
        self._pinned_depth_buf = None
        self._norm_affine = None
        self._autocast = False
        self._tf32 = False
        self._fusion = False
        self._mono_model = None
        self._mono_forward = None
        self._mono_hf_id = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

"""SAM3 engine via HuggingFace transformers — pure pip, no repo clone.

transformers >= 5.x ships ``Sam3Model`` / ``Sam3Processor``. Weights are the
HF-format ``model.safetensors`` (``detector_model.*`` keys) on the ModelScope
mirror of ``facebook/sam3``. (Meta's native ``sam3.pt`` uses ``detector.*``
keys and is a different, incompatible format — this tool does not use it.)

ModelScope's mirror lacks ``preprocessor_config.json``, so the processor is
assembled from class defaults (``Sam3Processor(Sam3ImageProcessor(), tokenizer)``);
if the file is present (full HF cache) ``from_pretrained`` is preferred.
"""

from __future__ import annotations

import gc
import math
import os
import threading
import types
from typing import Any

import numpy as np

from ..core.engine import (
    BaseEngine, Detection, EngineError, compile_mode_setting, compile_setting,
    configure_compile_cache, mark_compile_ready, weight_dtype,
)
from ..core.geometry import nms_boxes

MASK_CHUNK = 8  # survivors upsampled/transferred per batch (bounds GPU peak)
MASK_UPSAMPLE_BYTES = 96 * 1024 * 1024  # full-res fp32 upsample buffer budget
# Upper bound for combined decoder batch (images * prompts). Cross-image
# prompt batching memory grows quickly (4 images x 8 prompts ~22GB peak);
# groups larger than this are split into multiple decoder forwards.
MAX_DECODE_BATCH = 16

INSTALL_HINT = (
    "sam3 engine needs transformers>=5 with SAM3 support"
    " (pip install 'transformers>=5') and torchvision."
)

# Files required for offline transformers loading of facebook/sam3
REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "special_tokens_map.json",
]


def _clear_sam3_transformers_caches() -> None:
    """Clear transformers SAM3's module-level lru caches.

    ``Sam3SinePositionEmbedding.build_sine_position_embedding`` and
    ``Sam3DetrDecoder._get_coords`` cache device tensors (hundreds of MB of
    GPU memory after a few batch shapes) globally; they survive
    ``model = None`` and keep the memory allocated across engine unloads.
    """
    try:
        from transformers.models.sam3 import modeling_sam3 as m
    except Exception:  # noqa: BLE001 - optional/older transformers
        return
    for name in dir(m):
        obj = getattr(m, name)
        if not isinstance(obj, type) or getattr(obj, "__module__", "") != m.__name__:
            continue
        for val in list(getattr(obj, "__dict__", {}).values()):
            candidate = val.__func__ if isinstance(val, (staticmethod, classmethod)) else val
            for cell in getattr(candidate, "__closure__", ()) or ():
                try:
                    content = cell.cell_contents
                except ValueError:
                    continue
                clear = getattr(content, "cache_clear", None)
                if callable(clear):
                    clear()


def _compile_enabled() -> bool:
    """Opt-in torch.compile acceleration (``ASSISTLABEL_COMPILE=1``)."""
    value = os.environ.get("ASSISTLABEL_COMPILE", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _stream_overlap_enabled() -> bool:
    """Opt-in CUDA-stream overlap of decoder groups and postprocess.

    Keeps next-group GPU decode running while the current group's CPU NMS and
    mask D2H happen on a second stream. Measured ~3-5% faster for many prompt
    groups (e.g. 22 prompts), ~0% for small prompt counts, at the cost of one
    extra group's decoder outputs (~1-2GB). Default off unless enabled by the
    pipeline's VRAM-aware auto policy (``detect.stream_overlap``).
    """
    value = os.environ.get("ASSISTLABEL_STREAM_OVERLAP", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _stream_overlap_env_setting() -> bool | None:
    """Explicit env override: True/False, or None when unset/empty."""
    raw = os.environ.get("ASSISTLABEL_STREAM_OVERLAP")
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in ("1", "true", "yes", "on")


class _ShapeBucketCompiledModel:
    """Compile the first-seen static input shape; other shapes run eagerly.

    A plain static ``torch.compile`` triggers a 20-30s recompile for every new
    batch shape (partial final image batch / prompt chunk). Compiling only the
    dominant first shape keeps the speedup for almost all work while avoiding
    surprising recompilation stalls on tail batches.
    """

    def __init__(self, model: Any, compile_fn: Any, mode: str = "default"):
        self._model = model
        self._compile_fn = compile_fn
        self._mode = mode
        self._compiled = None
        self._compiled_shape = None
        self._disabled = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    @staticmethod
    def _shape(vision_embeds, text_embeds, attention_mask):
        shapes = [tuple(t.shape) for t in vision_embeds.fpn_hidden_states]
        shapes += [tuple(t.shape) for t in vision_embeds.fpn_position_encoding]
        pooler = getattr(text_embeds, "pooler_output", text_embeds)
        shapes.append(tuple(pooler.shape))
        if attention_mask is not None:
            shapes.append(tuple(attention_mask.shape))
        return tuple(shapes)

    def __call__(
        self, vision_embeds=None, text_embeds=None, attention_mask=None, **kwargs,
    ):
        shape = self._shape(vision_embeds, text_embeds, attention_mask)
        call_kwargs = dict(
            vision_embeds=vision_embeds, text_embeds=text_embeds,
            attention_mask=attention_mask, **kwargs,
        )
        if not self._disabled and self._compiled_shape == shape:
            try:
                return self._compiled(**call_kwargs)
            except Exception:  # noqa: BLE001 - runtime failure -> eager fallback
                self._disabled = True
                self._compiled = None
                self._compiled_shape = None
        if not self._disabled and self._compiled_shape is None:
            try:
                compiled = self._compile_fn(
                    self._model, dynamic=False, mode=self._mode
                )
                result = compiled(**call_kwargs)
                self._compiled = compiled
                self._compiled_shape = shape
                return result
            except Exception:  # noqa: BLE001 - optional acceleration must not break runs
                self._disabled = True
        return self._model(**call_kwargs)


class _ShapeBucketCompiledCall:
    """Compile the first-seen input shape of a callable; other shapes eager.

    Used to compile SAM3's vision encoder (``get_vision_features``) under
    ``ASSISTLABEL_COMPILE=1``: heavy benchmarks showed ~32% faster vision
    encoding (410ms -> 280ms for 8 images), with failures falling back eager.
    """

    def __init__(self, fn: Any, compile_fn: Any, mode: str = "default"):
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
            parts.append(tuple(value.shape) if hasattr(value, "shape") else repr(value))
        for key in sorted(kwargs):
            value = kwargs[key]
            parts.append(
                (key, tuple(value.shape)) if hasattr(value, "shape")
                else (key, repr(value))
            )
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


def _crop_mask_rows(
    host: np.ndarray,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Crop each (H, W) bool mask in ``host`` to its tight foreground ROI."""
    out: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for i in range(int(host.shape[0])):
        mask = host[i]
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size == 0:
            out.append((np.zeros((0, 0), dtype=bool), (0, 0, 0, 0)))
            continue
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        cols = np.flatnonzero(mask[y0:y1].any(axis=0))
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        out.append((
            np.array(mask[y0:y1, x0:x1], dtype=bool, copy=True),
            (x0, y0, x1, y1),
        ))
    return out


class _LazyMaskEmbeddings:
    """Deferred instance-mask logits: compute only for surviving queries.

    The stock mask decoder materializes ``pred_masks`` for all 200 queries
    (B*Q*H*W), then post-processing keeps just a handful of NMS survivors.
    Holding the two small factors lets us dot-product only surviving queries.
    """

    __slots__ = ("mask_embeddings", "instance_embeds")

    def __init__(self, mask_embeddings: Any, instance_embeds: Any):
        self.mask_embeddings = mask_embeddings
        self.instance_embeds = instance_embeds


def _install_fast_cross_mask(torch: Any, module: Any) -> Any:
    """Install a sync-free ``create_bidirectional_mask`` fast path on SAM3.

    The transformers helper calls ``padding_mask.all()`` on the GPU just to
    decide whether it can return ``None`` for an unpadded bidirectional mask.
    That host-visible check synchronizes CUDA on every DETR encoder, decoder
    and mask-decoder call. For 2D SDPA padding masks the resulting 4D mask is
    simply the key mask broadcast across queries, so build that view directly
    without any device-to-host read. All other configurations fall back to the
    original function unchanged.
    """
    orig = getattr(module, "create_bidirectional_mask", None)
    if orig is None or getattr(orig, "_assistlabel_fast_cross_mask", False):
        return orig

    def _fast_create_bidirectional_mask(
        config, inputs_embeds, attention_mask,
        encoder_hidden_states=None, past_key_values=None,
        or_mask_function=None, and_mask_function=None, **kwargs,
    ):
        if (
            attention_mask is not None
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and past_key_values is None
            and or_mask_function is None
            and and_mask_function is None
            and not kwargs
            and getattr(config, "_attn_implementation", None) == "sdpa"
        ):
            batch_size = (
                encoder_hidden_states.shape[0]
                if encoder_hidden_states is not None
                else inputs_embeds.shape[0]
            )
            q_length = int(inputs_embeds.shape[1])
            if attention_mask.shape[0] == batch_size and (
                encoder_hidden_states is None
                or attention_mask.shape[-1] == encoder_hidden_states.shape[1]
            ):
                # On CPU the original helper's ``.all()`` check is free; keep
                # its exact ``None`` result for fully valid masks. On CUDA
                # masks carry tokenizer padding, and the expanded all-True
                # mask (if ever passed) is numerically equivalent.
                if (
                    attention_mask.device.type == "cpu"
                    and bool(attention_mask.all())
                ):
                    return orig(
                        config, inputs_embeds, attention_mask,
                        encoder_hidden_states=encoder_hidden_states,
                        past_key_values=past_key_values,
                        or_mask_function=or_mask_function,
                        and_mask_function=and_mask_function, **kwargs,
                    )
                mask = attention_mask.to(
                    device=inputs_embeds.device, dtype=torch.bool
                )
                return mask[:, None, None, :].expand(
                    batch_size, 1, q_length, mask.shape[-1]
                )
        return orig(
            config, inputs_embeds, attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            or_mask_function=or_mask_function,
            and_mask_function=and_mask_function, **kwargs,
        )

    _fast_create_bidirectional_mask._assistlabel_fast_cross_mask = True
    module.create_bidirectional_mask = _fast_create_bidirectional_mask
    return _fast_create_bidirectional_mask


def _flatten_detr_features(
    torch: Any, encoder: Any, vision_features: list, vision_pos_embeds: list,
) -> tuple[Any, Any, Any]:
    """Flatten multi-level vision features and cache ``spatial_shapes``.

    ``Sam3DetrEncoder._prepare_multilevel_features`` builds the tiny
    ``spatial_shapes`` tensor with ``torch.tensor(..., device='cuda')`` on
    every forward; that pageable H2D copy synchronizes the stream and stalls
    the decode pipeline. Shapes are constant for a given input size, so cache
    the device tensor on the encoder instance. With a single level the
    upstream ``torch.cat([x])`` copy is skipped as well.
    """
    feat_parts = []
    pos_parts = []
    shape_key = []
    for feat, pos_embed in zip(vision_features, vision_pos_embeds):
        feat_parts.append(feat.flatten(2).transpose(1, 2))
        pos_parts.append(pos_embed.flatten(2).transpose(1, 2))
        shape_key.append((int(feat.shape[-2]), int(feat.shape[-1])))
    features_flat = (
        feat_parts[0] if len(feat_parts) == 1
        else torch.cat(feat_parts, dim=1)
    )
    pos_flat = (
        pos_parts[0] if len(pos_parts) == 1
        else torch.cat(pos_parts, dim=1)
    )
    cache = encoder.__dict__.setdefault("_assistlabel_spatial_shapes", {})
    cache_key = (tuple(shape_key), str(features_flat.device))
    spatial_shapes = cache.get(cache_key)
    if spatial_shapes is None:
        spatial_shapes = torch.tensor(
            shape_key, dtype=torch.long, device=features_flat.device
        )
        cache[cache_key] = spatial_shapes
    return features_flat, pos_flat, spatial_shapes


def _fast_apply_rotary_pos_emb_2d(
    q: Any, k: Any, cos: Any, sin: Any,
) -> tuple[Any, Any]:
    """Bitwise-identical 2D RoPE with fewer elementwise kernel launches.

    transformers' implementation builds a rotated copy (neg + stack copy),
    then does four full-size multiplies/adds. SAM3's rotary frequencies repeat
    each value across adjacent pairs, so computing the two output components
    with ``addcmul`` avoids the intermediate rotated tensor while preserving
    fp32 arithmetic and output values exactly.
    """
    import torch

    batch, heads, seq, dim = q.shape
    half = dim // 2
    qf = q.float()
    kf = k.float()
    if not q.is_cuda:
        # CPU addcmul uses FMA while the stock separate mul/add path rounds
        # differently by 1 ULP in fp32; keep the exact stock math off-CUDA.
        def _rot(x):
            xv = x.view(batch, heads, seq, half, 2)
            x1, x2 = xv.unbind(dim=-1)
            return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)

        qo = qf * cos + _rot(qf) * sin
        ko = kf * cos + _rot(kf) * sin
        return qo.type_as(q), ko.type_as(k)
    qv = qf.view(batch, heads, seq, half, 2)
    kv = kf.view(batch, heads, seq, half, 2)
    c = cos[..., ::2]
    s = sin[..., ::2]
    if c.dim() == 2:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    neg_s = -s
    q1 = qv[..., 0]
    q2 = qv[..., 1]
    k1 = kv[..., 0]
    k2 = kv[..., 1]
    qo = torch.empty_like(qf)
    ko = torch.empty_like(kf)
    qov = qo.view(batch, heads, seq, half, 2)
    kov = ko.view(batch, heads, seq, half, 2)
    qov[..., 0] = torch.addcmul(q1 * c, q2, neg_s)
    qov[..., 1] = torch.addcmul(q2 * c, q1, s)
    kov[..., 0] = torch.addcmul(k1 * c, k2, neg_s)
    kov[..., 1] = torch.addcmul(k2 * c, k1, s)
    return qo.type_as(q), ko.type_as(k)


def _fast_rpb_matrix(
    torch: Any, decoder: Any, reference_boxes: Any, spatial_shape: tuple,
    box_cxcywh_to_xyxy: Any,
) -> Any:
    """Build the padded DETR box-relative-position bias in final layout.

    The stock implementation computes an intermediate ``[B,Q,H,W,heads]``
    tensor, permutes + copies it to ``[B,heads,Q,HW]``, then ``F.pad`` copies
    the whole tensor again to add the presence-token row. Writing the final
    ``[B,heads,Q+1,H*W]`` broadcast directly is bitwise identical and avoids
    two full-size temporaries per decoder layer (~400MB vs 132MB at the
    default 72x72 vision feature map for an 8-row decode group).
    """
    height, width = spatial_shape
    boxes_xyxy = box_cxcywh_to_xyxy(reference_boxes)
    batch_size, num_queries, _ = boxes_xyxy.shape
    coords_h, coords_w = decoder._get_coords(
        height, width, dtype=reference_boxes.dtype,
        device=reference_boxes.device,
    )
    deltas_y = (
        coords_h.view(1, -1, 1)
        - boxes_xyxy.reshape(-1, 1, 4)[:, :, 1:4:2]
    )
    deltas_y = deltas_y.view(batch_size, num_queries, -1, 2)
    deltas_x = (
        coords_w.view(1, -1, 1)
        - boxes_xyxy.reshape(-1, 1, 4)[:, :, 0:3:2]
    )
    deltas_x = deltas_x.view(batch_size, num_queries, -1, 2)
    scale = 8.0
    log_base = math.log2(8)
    dx = deltas_x * scale
    dx = torch.sign(dx) * torch.log2(torch.abs(dx) + 1.0) / log_base
    dy = deltas_y * scale
    dy = torch.sign(dy) * torch.log2(torch.abs(dy) + 1.0) / log_base
    emb_x = decoder.box_rpb_embed_x(dx)  # [B,Q,W,heads]
    emb_y = decoder.box_rpb_embed_y(dy)  # [B,Q,H,heads]
    num_heads = emb_x.shape[-1]
    emb_x = emb_x.permute(0, 3, 1, 2)  # [B,heads,Q,W]
    emb_y = emb_y.permute(0, 3, 1, 2)  # [B,heads,Q,H]
    feat_h = emb_y.shape[-1]
    feat_w = emb_x.shape[-1]
    pad_x = emb_x.new_zeros(
        (batch_size, num_heads, num_queries + 1, feat_w)
    )
    pad_y = emb_y.new_zeros(
        (batch_size, num_heads, num_queries + 1, feat_h)
    )
    pad_x[:, :, 1:, :] = emb_x
    pad_y[:, :, 1:, :] = emb_y
    # Output layout is directly [B, heads, Q+1, H*W] (contiguous).
    return (
        pad_y.unsqueeze(-1) + pad_x.unsqueeze(-2)
    ).view(batch_size, num_heads, num_queries + 1, feat_h * feat_w)


def _install_cached_coords(torch: Any, detr_decoder: Any) -> bool:
    """Cache ``Sam3DetrDecoder._get_coords`` across layers/groups.

    The stock lru_cache is keyed by the 0-d tensor views passed in; every
    decoder forward indexes fresh views out of ``spatial_shapes`` so the
    cache misses on all 6 layers and re-creates arange/division tensors on
    the GPU each time. Key by data_ptr instead: coordinates are constant for
    a spatial shape and are reused across layers and decode groups.
    """
    if (
        detr_decoder is None
        or not hasattr(detr_decoder, "_get_coords")
        or not hasattr(detr_decoder, "_get_rpb_matrix")
        or getattr(detr_decoder, "_assistlabel_coords_cached", False)
    ):
        return False
    orig = detr_decoder._get_coords

    def _cached_get_coords(self, height, width, dtype, device):
        try:
            key = (
                int(height.data_ptr()), int(width.data_ptr()),
                dtype, str(device),
            )
        except Exception:  # noqa: BLE001 - ints or unusual callers
            return orig(height, width, dtype, device)
        cache = self.__dict__.setdefault("_assistlabel_coords_cache", {})
        coords = cache.get(key)
        if coords is None:
            coords_h = (
                torch.arange(0, height, device=device, dtype=dtype) / height
            )
            coords_w = (
                torch.arange(0, width, device=device, dtype=dtype) / width
            )
            coords = (coords_h, coords_w)
            cache[key] = coords
        return coords

    detr_decoder._get_coords = types.MethodType(
        _cached_get_coords, detr_decoder
    )
    detr_decoder._assistlabel_coords_cached = True
    return True


class Sam3Engine(BaseEngine):
    name = "sam3"

    def __init__(self, hf_id: str = "facebook/sam3", params: dict | None = None):
        self.hf_id = hf_id
        self.params = params or {}
        self.device = "cpu"
        self.resolved_dir: str | None = None
        self._model = None
        self._processor = None
        self._torch = None
        self._vision_features = None
        # prompt -> (text encoder output, attention mask); prompts are fixed for
        # a run, so the text encoder is paid once per class, not per image
        self._text_cache: dict[str, tuple] = {}
        # tuple(prompts) -> stacked (text_embeds, attention_mask) chunk cache
        self._text_batch_cache: dict[tuple[str, ...], tuple] = {}
        # fast label-free repeat/broadcast path (see _install_fast_mask_decoder)
        self._fast_vision_repeat = False
        # processor may be called by a prefetch thread while inference runs
        self._processor_lock = threading.Lock()
        # cached (compute, post) CUDA streams for optional stream overlap
        self._streams: dict[str, tuple[Any, Any]] = {}
        # reusable pinned host buffer for fast bool-mask D2H transfers
        self._pinned_mask_buf = None
        # lazily derived params for the optional cv2 fast preprocessing path
        self._fast_pre_cfg = None
        # CUDA-graph compile modes reuse graph output buffers across calls;
        # vision outputs must be cloned before a second compiled graph consumes
        # them (otherwise reduce-overhead raises "tensor output overwritten").
        self._compile_cudagraphs = False
        self._compile_requested = False
        self._compile_marked = False

    def _get_overlap_streams(self, device: str) -> tuple[Any, Any]:
        key = str(device)
        pair = self._streams.get(key)
        if pair is None:
            torch = self._torch
            pair = (
                torch.cuda.Stream(device=device),
                torch.cuda.Stream(device=device),
            )
            self._streams[key] = pair
        return pair

    def load(self, device: str = "cuda", half: bool = False, source: str = "auto") -> None:
        try:
            import torch
            from transformers import (  # noqa: F401
                AutoTokenizer,
                Sam3ImageProcessor,
                Sam3Model,
                Sam3Processor,
            )
        except ImportError as e:
            raise EngineError(INSTALL_HINT) from e

        self._torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"

        from .. import hub

        # targeted multi-file download (snapshot_download would also pull the
        # duplicate 3.4GB native sam3.pt from the mirror)
        self.resolved_dir = hub.resolve_model_dir_files(
            self.hf_id, self.params.get("ms_id", ""), REQUIRED_FILES,
            source=source, revision=self.params.get("revision", ""),
        )
        load_from = self.resolved_dir or self.hf_id  # None -> let transformers try HF hub

        # Build the (lightweight) processor/tokenizer first so invalid prompts
        # fail in <1s instead of after loading ~3.4GB of weights.
        try:
            processor = Sam3Processor.from_pretrained(
                load_from, local_files_only=self.resolved_dir is not None
            )
        except OSError:
            # mirror lacks preprocessor_config.json -> class defaults
            tokenizer = AutoTokenizer.from_pretrained(
                load_from, local_files_only=self.resolved_dir is not None
            )
            processor = Sam3Processor(Sam3ImageProcessor(), tokenizer)
        self._processor = processor
        self._fast_pre_cfg = None
        self._text_cache.clear()
        self._text_batch_cache.clear()
        validate = self.params.get("validate_prompts")
        if validate:
            self.validate_prompts(list(validate))

        dtype = weight_dtype(torch, self.device, half)
        self._model = Sam3Model.from_pretrained(
            load_from,
            dtype=dtype,
            local_files_only=self.resolved_dir is not None,
        ).to(self.device).eval()
        self._configure_input_size(self.params.get("input_size"))
        self._fast_vision_repeat = self._install_fast_mask_decoder()
        raw_vision_fn = self._model.get_vision_features
        self._vision_features = raw_vision_fn
        if compile_setting(self.params, _compile_enabled()):
            configure_compile_cache()
            compiler = getattr(torch, "compile", None)
            if compiler is not None:
                self._compile_requested = True
                mode = compile_mode_setting(self.params)
                self._compile_cudagraphs = mode in (
                    "reduce-overhead", "max-autotune",
                )
                self._vision_features = _ShapeBucketCompiledCall(
                    raw_vision_fn, compiler, mode=mode
                )
                self._model = _ShapeBucketCompiledModel(
                    self._model, compiler, mode=mode
                )

    def _mark_compile_ready_if_compiled(self) -> None:
        """Record a warm compiled-cache marker after both graphs compile."""
        if not self._compile_requested or self._compile_marked:
            return
        vision = self._vision_features
        model = self._model
        if isinstance(vision, _ShapeBucketCompiledCall):
            if vision._compiled is None or vision._disabled:
                return
        if isinstance(model, _ShapeBucketCompiledModel):
            if model._compiled is None or model._disabled:
                return
        mark_compile_ready("detect")
        self._compile_marked = True

    def _configure_input_size(self, size: Any) -> None:
        """Apply an optional square input resolution (precision-lowering opt-in).

        Default ``None`` leaves the model/processor at their native 1008x1008.
        Lower resolutions reduce ViT tokens (faster vision encoding) but change
        detection scores/boxes; callers must validate IoU before enabling.
        """
        if size is None:
            return
        try:
            size = int(size)
        except (TypeError, ValueError) as exc:
            raise EngineError(f"{self.name}: invalid input_size {size!r}") from exc
        ip = getattr(self._processor, "image_processor", self._processor)
        cur = getattr(ip, "size", None)
        if isinstance(cur, dict):
            native = int(cur.get("height") or 0), int(cur.get("width") or 0)
        else:
            native = (
                int(getattr(cur, "height", 0) or 0),
                int(getattr(cur, "width", 0) or 0),
            )
        if native == (size, size):
            return
        backbone = getattr(
            getattr(self._model, "vision_encoder", None), "backbone", None
        )
        cfg = getattr(backbone, "config", None)
        patch_size = getattr(cfg, "patch_size", None)
        if isinstance(patch_size, (list, tuple)):
            patch_size = patch_size[0]
        patch = int(patch_size or 14)
        if size <= 0 or size % patch != 0:
            raise EngineError(
                f"{self.name}: input_size must be a positive multiple of the "
                f"patch size {patch} (got {size})"
            )
        ip.size = {"height": size, "width": size}
        self._fast_pre_cfg = None
        # Global-attention layers precompute absolute position ids for the
        # native grid at construction; recompute for the configured grid using
        # the same coordinate scaling as the model's own precompute.
        if cfg is not None and backbone is not None:
            grid = size // patch
            window = int(getattr(cfg, "window_size", 0) or 0)
            hpos, wpos = self._torch.meshgrid(
                self._torch.arange(grid, dtype=self._torch.long),
                self._torch.arange(grid, dtype=self._torch.long),
                indexing="ij",
            )
            position_ids = self._torch.stack(
                [wpos.flatten(), hpos.flatten()], dim=-1
            )
            if window > 0 and grid > 0:
                position_ids = position_ids * (window / grid)
            for layer in getattr(backbone, "layers", ()):
                if getattr(layer, "window_size", 0) == 0:
                    buf = getattr(layer, "position_ids", None)
                    dev = buf.device if buf is not None else self.device
                    layer.position_ids = position_ids.to(device=dev)

    def _install_fast_mask_decoder(self) -> bool:
        """Replace ``Sam3MaskDecoder._embed_pixels`` with a broadcast version.

        The stock implementation clones every backbone feature map and expects
        them repeated once per prompt. Prompt batching repeats identical image
        tensors (288x288/144x144 levels) N times just to feed the mask decoder,
        although ``_embed_pixels`` only needs the finest level's shape and
        replaces its values with encoder output. Keeping skip levels at image
        batch size and broadcast-adding them inside the FPN decoder is
        numerically identical and cuts peak memory/copy traffic substantially.
        Falls back to the upstream implementation if the model layout differs.
        """
        model = self._model
        torch = self._torch
        mask_decoder = getattr(model, "mask_decoder", None)
        pixel_decoder = getattr(mask_decoder, "pixel_decoder", None)
        if (
            torch is None or mask_decoder is None or pixel_decoder is None
            or not hasattr(pixel_decoder, "conv_layers")
            or not hasattr(pixel_decoder, "norms")
            or not hasattr(mask_decoder, "_embed_pixels")
        ):
            return False
        functional = torch.nn.functional

        def _embed_pixels(self, backbone_features, encoder_hidden_states):
            last = backbone_features[-1]
            height, width = last.shape[-2:]
            spatial_dim = height * width
            encoder_visual = encoder_hidden_states[:, :spatial_dim, :]
            batch_size, _, hidden_size = encoder_visual.shape
            prev = encoder_visual.transpose(1, 2).reshape(
                batch_size, hidden_size, height, width
            )
            for layer_idx, feat in enumerate(reversed(backbone_features[:-1])):
                prev = functional.interpolate(
                    prev, size=feat.shape[-2:], mode="nearest"
                )
                if feat.shape[0] == batch_size:
                    prev.add_(feat)
                elif feat.shape[0] > 0 and batch_size % feat.shape[0] == 0:
                    # image-major layout: each image's vision features were
                    # repeated for its prompt chunk consecutively. Add in place
                    # on the view to avoid materializing two extra copies.
                    n_img = feat.shape[0]
                    m = batch_size // n_img
                    view = prev.view(n_img, m, *prev.shape[1:])
                    view.add_(feat.unsqueeze(1))
                    prev = view.reshape(batch_size, *prev.shape[1:])
                else:
                    prev = prev + feat  # let PyTorch report shape mismatch
                prev = pixel_decoder.conv_layers[layer_idx](prev)
                prev = pixel_decoder.norms[layer_idx](prev)
                prev = functional.relu(prev)
            return prev

        mask_decoder._embed_pixels = types.MethodType(_embed_pixels, mask_decoder)

        # Defer mask logits until NMS survivors are known. Skip the unused
        # semantic head as well. Fall back to the stock forward if helper APIs
        # differ in another transformers version.
        import sys
        module = sys.modules.get(type(mask_decoder).__module__)
        create_bidirectional_mask = _install_fast_cross_mask(torch, module)

        if create_bidirectional_mask is not None and hasattr(mask_decoder, "prompt_cross_attn"):
            def _mask_decoder_forward(
                self, decoder_queries, backbone_features, encoder_hidden_states,
                prompt_features=None, prompt_mask=None, **kwargs,
            ):
                if prompt_features is not None:
                    residual = encoder_hidden_states
                    normed = mask_decoder.prompt_cross_attn_norm(encoder_hidden_states)
                    cross_mask = None
                    if prompt_mask is not None:
                        cross_mask = create_bidirectional_mask(
                            config=mask_decoder.config,
                            inputs_embeds=normed,
                            encoder_hidden_states=prompt_features,
                            attention_mask=prompt_mask,
                        )
                    attn_output, _ = mask_decoder.prompt_cross_attn(
                        query=normed, key=prompt_features, value=prompt_features,
                        attention_mask=cross_mask, **kwargs,
                    )
                    encoder_hidden_states = (
                        residual + mask_decoder.prompt_cross_attn_dropout(attn_output)
                    )
                pixel_embed = mask_decoder._embed_pixels(
                    backbone_features, encoder_hidden_states
                )
                instance_embeds = mask_decoder.instance_projection(pixel_embed)
                mask_embeddings = mask_decoder.mask_embedder(decoder_queries)
                return types.SimpleNamespace(
                    pred_masks=_LazyMaskEmbeddings(mask_embeddings, instance_embeds),
                    semantic_seg=None,
                    attentions=None,
                )

            mask_decoder.forward = types.MethodType(_mask_decoder_forward, mask_decoder)

        # Share layer-0 DETR encoder vision self-attention across repeated
        # prompt copies of the same image (it does not depend on the prompt).
        detr_encoder = getattr(model, "detr_encoder", None)
        if (
            create_bidirectional_mask is not None
            and detr_encoder is not None
            and hasattr(detr_encoder, "_prepare_multilevel_features")
            and getattr(detr_encoder, "layers", None)
        ):
            def _detr_encoder_forward(
                self, vision_features, text_features, vision_pos_embeds=None,
                text_mask=None, spatial_sizes=None, **kwargs,
            ):
                batch_size = (
                    vision_features[0].shape[0]
                    if vision_features[0].dim() == 4
                    else vision_features[0].shape[1]
                )
                if spatial_sizes is not None:
                    for i, (height, width) in enumerate(spatial_sizes):
                        vision_features[i] = vision_features[i].reshape(
                            height, width, batch_size, -1
                        ).permute(2, 3, 0, 1)
                        vision_pos_embeds[i] = vision_pos_embeds[i].reshape(
                            height, width, batch_size, -1
                        ).permute(2, 3, 0, 1)
                features_flat, pos_flat, spatial_shapes = (
                    _flatten_detr_features(
                        torch, self, vision_features, vision_pos_embeds
                    )
                )
                prompt_mask = None
                if text_mask is not None:
                    prompt_mask = create_bidirectional_mask(
                        config=self.config,
                        inputs_embeds=features_flat,
                        attention_mask=text_mask,
                        encoder_hidden_states=text_features,
                    )
                repeat = int(getattr(self, "_prompt_repeat", 1) or 1)
                layers = self.layers
                layer0 = layers[0]
                hidden = features_flat
                share = (
                    repeat > 1
                    and hidden.shape[0] % repeat == 0
                    and getattr(self, "_share_first_self_attn", True)
                )
                if share:
                    # image-major repeated prompt copies: take one representative
                    reps = hidden[::repeat]
                    pos_reps = pos_flat[::repeat]
                    normed = layer0.layer_norm1(reps)
                    normed_pos = normed + pos_reps
                    attn, _ = layer0.self_attn(
                        query=normed_pos, key=normed_pos, value=normed, **kwargs
                    )
                    after_self = layer0.dropout(attn) + reps
                    after_self = after_self.repeat_interleave(repeat, dim=0)
                else:
                    normed = layer0.layer_norm1(hidden)
                    normed_pos = normed + pos_flat
                    attn, _ = layer0.self_attn(
                        query=normed_pos, key=normed_pos, value=normed, **kwargs
                    )
                    after_self = layer0.dropout(attn) + hidden
                residual = after_self
                hidden2 = layer0.layer_norm2(after_self)
                hidden2, _ = layer0.cross_attn(
                    query=hidden2, key=text_features, value=text_features,
                    attention_mask=prompt_mask, **kwargs,
                )
                hidden2 = layer0.dropout(hidden2) + residual
                residual = hidden2
                hidden2 = layer0.layer_norm3(hidden2)
                hidden2 = layer0.mlp(hidden2)
                hidden = layer0.dropout(hidden2) + residual
                for layer in layers[1:]:
                    hidden = layer(
                        hidden,
                        prompt_feats=text_features,
                        vision_pos_encoding=pos_flat,
                        prompt_cross_attn_mask=prompt_mask,
                        **kwargs,
                    )
                return types.SimpleNamespace(
                    last_hidden_state=hidden,
                    pos_embeds_flattened=pos_flat,
                    text_features=text_features,
                    spatial_shapes=spatial_shapes,
                    hidden_states=None,
                    attentions=None,
                )

            detr_encoder.forward = types.MethodType(_detr_encoder_forward, detr_encoder)

        _install_cached_coords(torch, getattr(model, "detr_decoder", None))

        # Faster bitwise-identical 2D RoPE for the ViT vision encoder.
        orig_rope = getattr(module, "apply_rotary_pos_emb_2d", None)
        if callable(orig_rope) and not getattr(
            orig_rope, "_assistlabel_fast_rope", False
        ):
            _fast_apply_rotary_pos_emb_2d._assistlabel_fast_rope = True
            module.apply_rotary_pos_emb_2d = _fast_apply_rotary_pos_emb_2d

        # Custom DETR decoder: direct-layout padded RPB (exact), single
        # output_layer_norm per layer, and only the final layer's boxes/
        # presence/hidden states are materialized for Sam3Model's heads.
        detr_decoder = getattr(model, "detr_decoder", None)
        inverse_sigmoid = getattr(module, "inverse_sigmoid", None)
        box_cxcywh_to_xyxy = getattr(module, "box_cxcywh_to_xyxy", None)
        if (
            detr_decoder is not None
            and callable(inverse_sigmoid)
            and callable(box_cxcywh_to_xyxy)
            and hasattr(detr_decoder, "layers")
            and hasattr(detr_decoder, "query_embed")
            and hasattr(detr_decoder, "reference_points")
            and hasattr(detr_decoder, "presence_token")
            and not getattr(detr_decoder, "_assistlabel_fast_decoder", False)
        ):
            def _detr_decoder_forward(
                self, vision_features, text_features, vision_pos_encoding=None,
                text_mask=None, spatial_shapes=None, **kwargs,
            ):
                batch_size = vision_features.shape[0]
                query_embeds = (
                    self.query_embed.weight.unsqueeze(0)
                    .expand(batch_size, -1, -1)
                )
                reference_boxes = (
                    self.reference_points.weight.unsqueeze(0)
                    .expand(batch_size, -1, -1).sigmoid()
                )
                presence_token = (
                    self.presence_token.weight.unsqueeze(0)
                    .expand(batch_size, -1, -1)
                )
                hidden_states = torch.cat(
                    [presence_token, query_embeds], dim=1
                )
                text_cross_attn_mask = None
                if text_mask is not None:
                    text_cross_attn_mask = create_bidirectional_mask(
                        config=self.config,
                        inputs_embeds=hidden_states,
                        attention_mask=text_mask,
                        encoder_hidden_states=text_features,
                    )
                spatial_shape = None
                if spatial_shapes is not None and spatial_shapes.shape[0] == 1:
                    spatial_shape = (
                        spatial_shapes[0, 0], spatial_shapes[0, 1]
                    )
                layers = self.layers
                last_normed = None
                last_presence = None
                ref_before_final = reference_boxes
                n_layers = len(layers)
                for idx, layer in enumerate(layers):
                    query_sine_embed = self.position_encoding.encode_boxes(
                        reference_boxes.unsqueeze(2)[:, :, 0, :]
                    )
                    query_pos = self.ref_point_head(query_sine_embed)
                    vision_cross_attn_mask = None
                    if spatial_shape is not None:
                        vision_cross_attn_mask = _fast_rpb_matrix(
                            torch, self, reference_boxes, spatial_shape,
                            box_cxcywh_to_xyxy,
                        )
                    hidden_states = layer(
                        hidden_states,
                        query_pos=query_pos,
                        text_features=text_features,
                        vision_features=vision_features,
                        vision_pos_encoding=vision_pos_encoding,
                        text_cross_attn_mask=text_cross_attn_mask,
                        vision_cross_attn_mask=vision_cross_attn_mask,
                        **kwargs,
                    )
                    query_hidden_states = hidden_states[:, 1:]
                    normed = self.output_layer_norm(query_hidden_states)
                    if idx == n_layers - 1:
                        ref_before_final = reference_boxes
                        last_normed = normed
                        presence_hidden = hidden_states[:, :1]
                        presence_logits = (
                            self.presence_head(
                                self.presence_layer_norm(presence_hidden)
                            ).squeeze(-1)
                        )
                        last_presence = presence_logits.clamp(
                            min=-self.clamp_presence_logit_max_val,
                            max=self.clamp_presence_logit_max_val,
                        )
                    else:
                        reference_boxes_before_sigmoid = inverse_sigmoid(
                            reference_boxes
                        )
                        delta_boxes = self.box_head(normed)
                        reference_boxes = (
                            delta_boxes + reference_boxes_before_sigmoid
                        ).sigmoid().detach()
                return types.SimpleNamespace(
                    intermediate_hidden_states=last_normed.unsqueeze(0),
                    reference_boxes=ref_before_final.unsqueeze(0),
                    presence_logits=last_presence.unsqueeze(0),
                    hidden_states=None,
                    attentions=None,
                )

            detr_decoder.forward = types.MethodType(
                _detr_decoder_forward, detr_decoder
            )
            detr_decoder._assistlabel_fast_decoder = True
        return True

    def _call_model(
        self, vision_embeds: Any, text_embeds: Any, attention_mask: Any,
        prompt_repeat: int,
    ) -> Any:
        encoder = getattr(self._model, "detr_encoder", None)
        if encoder is not None:
            encoder._prompt_repeat = int(prompt_repeat)
        return self._model(
            vision_embeds=vision_embeds,
            text_embeds=text_embeds,
            attention_mask=attention_mask,
        )

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._vision_features = None
        self._fast_vision_repeat = False
        self._text_cache.clear()
        self._text_batch_cache.clear()
        self._streams.clear()
        self._pinned_mask_buf = None
        self._fast_pre_cfg = None
        self._compile_cudagraphs = False
        self._compile_requested = False
        self._compile_marked = False
        _clear_sam3_transformers_caches()
        # The monkeypatched bound methods (and optionally torch.compile)
        # form reference cycles; collect them before returning GPU memory to
        # the driver so a subsequent model load sees the freed VRAM.
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    # -- validation / fallback ---------------------------------------------
    def validate_prompts(self, prompts: list[str]) -> None:
        """Fail loudly before processing any image if a prompt exceeds the
        text encoder's max length (CLIP/SAM3 text encoder caps at 32 tokens;
        Sam3Processor pads to 32 but does not truncate, so an overlong prompt
        raises a cryptic per-image ValueError later)."""
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None or not prompts:
            return
        text_cfg = getattr(getattr(self._model, "text_encoder", None), "config", None)
        max_len = int(getattr(text_cfg, "max_position_embeddings", 32) or 32)
        bad: list[tuple[str, int]] = []
        for prompt in prompts:
            try:
                n_tokens = len(tokenizer.encode(prompt, add_special_tokens=True))
            except Exception:  # noqa: BLE001 - let the real encode path report it
                continue
            if n_tokens > max_len:
                bad.append((prompt, n_tokens))
        if bad:
            detail = "; ".join(f"{p!r} ({n} tokens)" for p, n in bad)
            raise EngineError(
                f"SAM3 prompt(s) exceed the {max_len}-token text encoder limit: "
                f"{detail}. Shorten them in run.yaml detect.classes."
            )

    def infer_fallback(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> tuple[list[Detection], list[str]]:
        """Decode prompts one by one while sharing one vision encoding.

        Used when batched decoding fails (e.g. OOM with large prompt_batch):
        unlike calling ``infer`` per prompt this runs the expensive vision
        encoder only once. Returns ``(detections, errors)``.
        """
        if self._model is None or self._processor is None:
            raise EngineError(f"{self.name}: call load() before infer()")
        torch = self._torch
        out: list[Detection] = []
        errors: list[str] = []
        target = (image_rgb.shape[0], image_rgb.shape[1])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            try:
                vision = self._vision_embedding(image_rgb)
            except Exception as exc:  # noqa: BLE001 - e.g. vision encoder OOM
                return out, [str(exc)]
            for prompt in prompts:
                try:
                    dets = self._decode_one(
                        vision, prompt, target,
                        conf_thres, max_objects_per_prompt, nms_iou,
                    )
                    for det in dets:
                        det.label = prompt
                    out.extend(dets)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{prompt}: {exc}")
        return out, errors

    # -- inference ----------------------------------------------------------
    def infer(
        self,
        image_rgb: np.ndarray,
        prompts: list[str] | None = None,
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> list[Detection]:
        if not prompts:
            return []
        flat = self.infer_pairs(
            [image_rgb] * len(prompts), list(prompts),
            conf_thres=conf_thres, max_objects_per_prompt=max_objects_per_prompt,
            nms_iou=nms_iou, **params,
        )
        return [d for dets in flat for d in dets]

    def _fast_preprocess_config(self):
        """Derive resize/normalization constants from the loaded processor."""
        if self._fast_pre_cfg is not None:
            return self._fast_pre_cfg
        if self._torch is None:
            raise RuntimeError("fast preprocessing needs torch")
        import torch

        ip = getattr(self._processor, "image_processor", self._processor)
        size = getattr(ip, "size", None)
        if isinstance(size, dict):
            height, width = size.get("height"), size.get("width")
        else:
            height = getattr(size, "height", None)
            width = getattr(size, "width", None)
        height, width = int(height or 0), int(width or 0)
        if height <= 0 or width <= 0:
            raise ValueError("unsupported SAM3 image processor size config")
        if not getattr(ip, "do_rescale", True) or not getattr(ip, "do_normalize", True):
            raise ValueError("fast preprocessing expects rescale+normalize enabled")
        mean = getattr(ip, "image_mean", None) or (0.5, 0.5, 0.5)
        std = getattr(ip, "image_std", None) or (0.5, 0.5, 0.5)
        rescale = float(getattr(ip, "rescale_factor", 1.0 / 255.0) or (1.0 / 255.0))
        scale = 1.0 / rescale
        # TorchvisionBackend fuses rescale+normalize as
        # (x - mean / rescale_factor) / (std / rescale_factor).
        mean_s = torch.tensor(
            [float(v) * scale for v in mean], dtype=torch.float32
        ).view(1, 3, 1, 1)
        std_s = torch.tensor(
            [float(v) * scale for v in std], dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._fast_pre_cfg = (height, width, mean_s, std_s)
        return self._fast_pre_cfg

    def _prepare_images_fast(self, images_rgb: list[np.ndarray]) -> dict[str, Any]:
        """cv2-based image preprocessing matching SAM3's processor semantics.

        Optional opt-in path (``detect.fast_preprocess``): avoids the PIL /
        torchvision processor round-trip (notably a full-resolution contiguous
        torch copy per image and repeated resize/normalize grouping). Geometry
        matches Sam3ImageProcessor (direct resize to its configured HxW), but
        cv2's resampling differs slightly from torchvision antialiased
        bilinear, so validate detection quality before enabling on a new
        dataset.
        """
        import cv2
        import torch

        height, width, mean_s, std_s = self._fast_preprocess_config()
        if not images_rgb:
            return {"pixel_values": torch.empty((0, 3, height, width)),
                    "original_sizes": []}
        for rgb in images_rgb:
            if not (
                isinstance(rgb, np.ndarray) and rgb.ndim == 3
                and rgb.shape[2] == 3 and rgb.dtype == np.uint8
            ):
                raise TypeError("fast preprocessing expects RGB uint8 HWC arrays")
        out_bf16 = (
            self.device == "cuda" and self._torch is not None
            and hasattr(self._torch, "bfloat16")
        )
        pv = torch.empty(
            (len(images_rgb), 3, height, width),
            dtype=torch.bfloat16 if out_bf16 else torch.float32,
            pin_memory=bool(out_bf16),
        )
        mean3 = mean_s.view(3, 1, 1)
        std3 = std_s.view(3, 1, 1)
        for i, rgb in enumerate(images_rgb):
            rh, rw = int(rgb.shape[0]), int(rgb.shape[1])
            interp = (
                cv2.INTER_AREA if (rh > height or rw > width)
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(rgb, (width, height), interpolation=interp)
            # Normalize per image in fp32 and cast into the destination tensor
            # (bf16 on CUDA) so no full fp32 batch stays resident.
            x = torch.from_numpy(resized).permute(2, 0, 1).float()
            x.sub_(mean3).div_(std3)
            pv[i].copy_(x)
        original_sizes = torch.tensor(
            [(int(rgb.shape[0]), int(rgb.shape[1])) for rgb in images_rgb],
            dtype=torch.long,
        )
        return {"pixel_values": pv, "original_sizes": original_sizes}

    def prepare_images(self, images_rgb: list[np.ndarray]) -> Any:
        """CPU-only image preprocessing, safe to run in a prefetch thread.

        On CUDA, cast ``pixel_values`` to bf16 here (in the background thread):
        the vision encoder already runs under bf16 autocast, so casting early
        is numerically identical (verified max diff 0.0) while halving the
        CPU buffer (97MB -> 49MB for 8 images) and H2D transfer time
        (10ms -> 5ms).
        """
        prepared = None
        if self.params.get("fast_preprocess"):
            try:
                prepared = self._prepare_images_fast(list(images_rgb))
            except Exception:  # noqa: BLE001 - fall back to the upstream processor
                prepared = None
        if prepared is None:
            with self._processor_lock:
                prepared = self._processor(images=list(images_rgb), return_tensors="pt")
        if self.device == "cuda" and self._torch is not None:
            try:
                pv = prepared["pixel_values"]
                if pv.dtype != self._torch.bfloat16:
                    pv = pv.to(self._torch.bfloat16)
                if hasattr(pv, "is_pinned") and not pv.is_pinned():
                    pv = pv.pin_memory()
                prepared["pixel_values"] = pv
            except Exception:  # noqa: BLE001 - keep float32/pageable fallback
                pass
        return prepared

    def prewarm_prompts(self, prompts: list[str]) -> None:
        """Encode all prompts once before the prefetch thread starts.

        Avoids holding the processor lock and paying the text-encoder cost on
        the first inference batch (the caches are then reused for every image).
        """
        if self._model is None or not prompts:
            return
        chunk_size = max(1, self._prompt_batch)
        with self._torch.inference_mode():
            for start in range(0, len(prompts), chunk_size):
                self._text_batch(prompts[start:start + chunk_size])

    def infer_many(
        self,
        images_rgb: list[np.ndarray],
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> list[list[Detection]]:
        """Run all prompts on each image, batching the vision encoder over
        ``images_rgb`` in one forward pass.

        The image processor resizes every image to the same 1008x1008 tensor,
        so vision encoding is batchable regardless of original aspect ratio.
        Decoding still runs per image with ``prompt_batch`` chunks; text
        embeddings come from the shared cache.
        """
        if self._model is None or self._processor is None:
            raise EngineError(f"{self.name}: call load() before infer_many()")
        if len(images_rgb) == 0:
            return []
        if not prompts:
            return [[] for _ in images_rgb]
        return self.infer_many_prepared(
            self.prepare_images(images_rgb), prompts,
            conf_thres=conf_thres,
            max_objects_per_prompt=max_objects_per_prompt,
            nms_iou=nms_iou, **params,
        )

    def infer_many_prepared(
        self,
        prepared: Any,
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> list[list[Detection]]:
        """Like :meth:`infer_many` but consumes a CPU-side ``prepare_images``
        result (lets the pipeline overlap preprocessing with the previous
        batch's GPU work)."""
        if self._model is None or self._processor is None:
            raise EngineError(f"{self.name}: call load() before infer_many()")
        if self.device == "cuda" and self._stream_overlap_requested():
            out = self._infer_many_prepared_pipelined(
                prepared, prompts,
                conf_thres=conf_thres,
                max_objects_per_prompt=max_objects_per_prompt,
                nms_iou=nms_iou,
            )
            self._mark_compile_ready_if_compiled()
            return out
        torch = self._torch
        pv_cpu = prepared["pixel_values"]
        pixel_values = pv_cpu.to(
            self.device,
            non_blocking=bool(
                getattr(pv_cpu, "is_pinned", lambda: False)()
            ),
        )
        n_img = int(pixel_values.shape[0])
        if n_img == 0:
            return []
        if not prompts:
            return [[] for _ in range(n_img)]
        orig_sizes = prepared.get("original_sizes")
        if orig_sizes is None:
            raise EngineError("prepared batch is missing original_sizes")
        if hasattr(orig_sizes, "tolist"):
            orig_sizes = orig_sizes.tolist()
        targets = [(int(row[0]), int(row[1])) for row in orig_sizes]
        out: list[list[Detection]] = [[] for _ in range(n_img)]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            vision_fn = self._vision_features or self._model.get_vision_features
            vision = self._freeze_vision(vision_fn(pixel_values=pixel_values))
            # pixel_values is no longer needed; release the (up to ~100MB for
            # an 8-image fp32 batch) GPU buffer before the decode loop runs.
            del pixel_values
            chunk_size = self._prompt_batch
            slices = None
            for start in range(0, len(prompts), chunk_size):
                chunk = prompts[start:start + chunk_size]
                text_embeds, text_mask = self._text_batch(chunk)
                if text_mask is None:
                    if slices is None:
                        slices = [self._slice_vision(vision, i) for i in range(n_img)]
                    for idx, (image_vision, target) in enumerate(zip(slices, targets)):
                        dets_per_prompt = self._decode_chunk(
                            image_vision, chunk, target, conf_thres,
                            max_objects_per_prompt, nms_iou,
                        )
                        self._extend_labeled(out[idx], chunk, dets_per_prompt)
                    continue
                # Batch this prompt chunk across images in groups bounded by
                # MAX_DECODE_BATCH (image-major layout: each image repeated for
                # every prompt in the chunk).
                m_prompt = len(chunk)
                decode_batch = max(
                    1, int(self.params.get("decode_batch", MAX_DECODE_BATCH) or MAX_DECODE_BATCH)
                )
                max_images = max(1, decode_batch // m_prompt)
                for g_start in range(0, n_img, max_images):
                    g_end = min(g_start + max_images, n_img)
                    group = range(g_start, g_end)
                    n_group = g_end - g_start
                    combined_vision = self._group_vision(
                        vision, g_start, g_end, m_prompt
                    )
                    pooled = text_embeds.pooler_output.repeat(
                        (n_group,) + (1,) * (text_embeds.pooler_output.dim() - 1)
                    )
                    mask_rep = text_mask.repeat(
                        (n_group,) + (1,) * (text_mask.dim() - 1)
                    )
                    with torch.inference_mode():
                        outputs = self._call_model(
                            combined_vision,
                            types.SimpleNamespace(pooler_output=pooled),
                            mask_rep, m_prompt,
                        )
                    target_sizes = [
                        targets[idx] for idx in group for _ in range(m_prompt)
                    ]
                    dets_flat = self._postprocess(
                        outputs, target_sizes, conf_thres,
                        max_objects_per_prompt, nms_iou,
                    )
                    for pos, idx in enumerate(group):
                        sl = dets_flat[pos * m_prompt:(pos + 1) * m_prompt]
                        self._extend_labeled(out[idx], chunk, sl)
        self._mark_compile_ready_if_compiled()
        return out

    def start_many_prepared(
        self,
        prepared: Any,
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> dict[str, Any] | None:
        """Launch one batch's GPU work without waiting for postprocess.

        Supports the common single-prompt-chunk/single-decoder-group layout
        (e.g. 5 prompts x 8 images <= decode_batch 64): vision encoder and
        decoder are queued on ``compute_stream`` and an event is returned so
        the caller can launch the next batch's GPU work before running this
        batch's CPU NMS/mask postprocess on ``post_stream`` (keeps the GPU
        continuously fed, hiding postprocess idle gaps). Returns ``None`` when
        the layout is not eligible; callers fall back to
        :meth:`infer_many_prepared`.
        """
        if self._model is None or self._processor is None:
            raise EngineError(f"{self.name}: call load() before infer_many()")
        torch = self._torch
        if self.device != "cuda" or torch is None:
            return None
        n_img = int(prepared["pixel_values"].shape[0])
        if n_img == 0 or not prompts:
            return None
        orig_sizes = prepared.get("original_sizes")
        if orig_sizes is None:
            raise EngineError("prepared batch is missing original_sizes")
        if hasattr(orig_sizes, "tolist"):
            orig_sizes = orig_sizes.tolist()
        targets = [(int(row[0]), int(row[1])) for row in orig_sizes]
        if len(targets) != n_img:
            return None
        chunk_size = max(1, self._prompt_batch)
        if len(prompts) > chunk_size:
            return None
        decode_batch = max(
            1,
            int(self.params.get("decode_batch", MAX_DECODE_BATCH) or MAX_DECODE_BATCH),
        )
        m_prompt = len(prompts)
        max_images = max(1, decode_batch // m_prompt)
        if n_img > max_images:
            return None
        # Text embeddings are cached from prewarm_prompts; resolve before
        # touching CUDA streams so a mask-less fallback leaves no queued work.
        text_embeds, text_mask = self._text_batch(prompts)
        if text_mask is None:
            return None

        device = self.device
        compute_stream, post_stream = self._get_overlap_streams(device)
        default_stream = torch.cuda.current_stream(device)
        start_event = torch.cuda.Event()
        start_event.record(default_stream)
        compute_stream.wait_event(start_event)
        try:
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=True
            ):
                with torch.cuda.stream(compute_stream):
                    begin_event = torch.cuda.Event(enable_timing=True)
                    begin_event.record(compute_stream)
                    pv_cpu = prepared["pixel_values"]
                    pixel_values = pv_cpu.to(
                        device,
                        non_blocking=bool(
                            getattr(pv_cpu, "is_pinned", lambda: False)()
                        ),
                    )
                    vision_fn = self._vision_features or self._model.get_vision_features
                    vision = self._freeze_vision(
                        vision_fn(pixel_values=pixel_values)
                    )
                    del pixel_values
                    combined_vision = self._group_vision(
                        vision, 0, n_img, m_prompt
                    )
                    pooled = text_embeds.pooler_output.repeat(
                        (n_img,) + (1,) * (text_embeds.pooler_output.dim() - 1)
                    )
                    mask_rep = text_mask.repeat(
                        (n_img,) + (1,) * (text_mask.dim() - 1)
                    )
                    outputs = self._call_model(
                        combined_vision,
                        types.SimpleNamespace(pooler_output=pooled),
                        mask_rep, m_prompt,
                    )
                    end_event = torch.cuda.Event(enable_timing=True)
                    end_event.record(compute_stream)
            self._record_output_stream(outputs, post_stream)
        except Exception:
            # Do not leave partially queued work racing a synchronous retry.
            try:
                compute_stream.synchronize()
            except Exception:  # noqa: BLE001 - preserve original error
                pass
            raise
        self._mark_compile_ready_if_compiled()
        return {
            "outputs": outputs,
            "event": end_event,
            "begin_event": begin_event,
            "targets": [targets[i] for i in range(n_img) for _ in range(m_prompt)],
            "prompts": list(prompts),
            "n_img": n_img,
            "m_prompt": m_prompt,
            "conf_thres": conf_thres,
            "max_objects": max_objects_per_prompt,
            "nms_iou": nms_iou,
        }

    def finish_many_prepared(
        self, job: dict[str, Any]
    ) -> tuple[list[list[Detection]], float | None]:
        """Postprocess a job returned by :meth:`start_many_prepared`.

        Runs on ``post_stream`` so it can overlap the next batch's vision/
        decoder work on ``compute_stream``. Returns ``(detections_per_image,
        gpu_batch_ms)`` where ``gpu_batch_ms`` is the vision+decoder kernel
        span measured with CUDA events (useful for per-image timing stats).
        """
        torch = self._torch
        if torch is None:
            raise EngineError(f"{self.name}: engine is not loaded")
        device = self.device
        compute_stream, post_stream = self._get_overlap_streams(device)
        outputs = job["outputs"]
        event = job["event"]
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=True
        ):
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(event)
                dets_flat = self._postprocess(
                    outputs,
                    job["targets"],
                    job["conf_thres"],
                    job["max_objects"],
                    job["nms_iou"],
                )
            post_stream.synchronize()
        gpu_ms = None
        try:
            gpu_ms = float(
                job["begin_event"].elapsed_time(event)
            )
        except Exception:  # noqa: BLE001 - events may be unavailable
            gpu_ms = None
        n_img = int(job["n_img"])
        m_prompt = int(job["m_prompt"])
        prompts = job["prompts"]
        out: list[list[Detection]] = [[] for _ in range(n_img)]
        for idx in range(n_img):
            sl = dets_flat[idx * m_prompt:(idx + 1) * m_prompt]
            self._extend_labeled(out[idx], prompts, sl)
        return out, gpu_ms

    def synchronize_streams(self) -> None:
        """Wait for internal overlap streams (best-effort cleanup helper)."""
        torch = self._torch
        if torch is None:
            return
        for pair in list(self._streams.values()):
            for stream in pair:
                try:
                    stream.synchronize()
                except Exception:  # noqa: BLE001
                    pass

    def _group_vision(
        self, vision: Any, start: int, end: int, prompt_repeat: int
    ) -> Any:
        """Build an image-major batched vision view for ``vision[start:end]``.

        Avoids per-image ``repeat_interleave`` followed by ``torch.cat`` for
        every FPN level: with the fast mask decoder only the DETR-consumed
        level needs repeating; skip levels stay as batch slices and are
        broadcast-added inside ``_embed_pixels``. Non-repeated levels are
        zero-copy views into the original vision batch.
        """
        hidden = list(vision.fpn_hidden_states)
        pos = list(vision.fpn_position_encoding)
        levels = len(hidden)
        fast = (
            self._fast_vision_repeat
            and levels >= 2
            and len(pos) == levels
        )
        repeat_idx = levels - 2 if fast else None
        out_h = []
        out_p = []
        for l in range(levels):
            h = hidden[l][start:end]
            p = pos[l][start:end]
            if prompt_repeat > 1 and (repeat_idx is None or l == repeat_idx):
                h = h.repeat_interleave(prompt_repeat, dim=0)
                p = p.repeat_interleave(prompt_repeat, dim=0)
            out_h.append(h)
            out_p.append(p)
        return types.SimpleNamespace(
            fpn_hidden_states=out_h,
            fpn_position_encoding=out_p,
            hidden_states=None,
            attentions=None,
        )

    def _record_output_stream(self, outputs: Any, stream: Any) -> None:
        torch = self._torch
        masks = getattr(outputs, "pred_masks", None)
        if isinstance(masks, _LazyMaskEmbeddings):
            masks.mask_embeddings.record_stream(stream)
            masks.instance_embeds.record_stream(stream)
        elif torch.is_tensor(masks):
            masks.record_stream(stream)
        for attr in ("pred_logits", "pred_boxes", "presence_logits"):
            value = getattr(outputs, attr, None)
            if torch.is_tensor(value):
                value.record_stream(stream)

    def _infer_many_prepared_pipelined(
        self,
        prepared: Any,
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
    ) -> list[list[Detection]]:
        """Decoder groups on one stream, postprocess/mask D2H on another.

        The next decoder forward is enqueued on the compute stream before the
        current group's postprocess runs on the post stream, so GPU decode
        overlaps CPU NMS / mask transfer while preserving exact result order.
        """
        torch = self._torch
        device = self.device
        n_img = int(prepared["pixel_values"].shape[0])
        if n_img == 0:
            return []
        if not prompts:
            return [[] for _ in range(n_img)]
        orig_sizes = prepared.get("original_sizes")
        if orig_sizes is None:
            raise EngineError("prepared batch is missing original_sizes")
        if hasattr(orig_sizes, "tolist"):
            orig_sizes = orig_sizes.tolist()
        targets = [(int(row[0]), int(row[1])) for row in orig_sizes]
        out: list[list[Detection]] = [[] for _ in range(n_img)]

        default_stream = torch.cuda.current_stream(device)
        compute_stream, post_stream = self._get_overlap_streams(device)
        start_event = torch.cuda.Event()
        start_event.record(default_stream)
        compute_stream.wait_event(start_event)

        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=True
        ):
            with torch.cuda.stream(compute_stream):
                pv_cpu = prepared["pixel_values"]
                pixel_values = pv_cpu.to(
                    device,
                    non_blocking=bool(
                        getattr(pv_cpu, "is_pinned", lambda: False)()
                    ),
                )
                vision_fn = self._vision_features or self._model.get_vision_features
                vision = self._freeze_vision(vision_fn(pixel_values=pixel_values))
                del pixel_values

            chunk_size = self._prompt_batch
            for start in range(0, len(prompts), chunk_size):
                chunk = prompts[start:start + chunk_size]
                with torch.cuda.stream(compute_stream):
                    text_embeds, text_mask = self._text_batch(chunk)
                if text_mask is None:
                    for idx, target in enumerate(targets):
                        image_vision = self._slice_vision(vision, idx)
                        with torch.cuda.stream(compute_stream):
                            dets_per_prompt = self._decode_chunk(
                                image_vision, chunk, target, conf_thres,
                                max_objects_per_prompt, nms_iou,
                            )
                        self._extend_labeled(out[idx], chunk, dets_per_prompt)
                    continue
                m_prompt = len(chunk)
                decode_batch = max(
                    1, int(
                        self.params.get("decode_batch", MAX_DECODE_BATCH)
                        or MAX_DECODE_BATCH
                    )
                )
                max_images = max(1, decode_batch // m_prompt)
                groups = [
                    (gs, min(gs + max_images, n_img))
                    for gs in range(0, n_img, max_images)
                ]

                def launch(gs: int, ge: int, te=text_embeds, tm=text_mask):
                    n_group = ge - gs
                    with torch.cuda.stream(compute_stream):
                        combined_vision = self._group_vision(
                            vision, gs, ge, m_prompt
                        )
                        pooled = te.pooler_output.repeat(
                            (n_group,) + (1,) * (te.pooler_output.dim() - 1)
                        )
                        mask_rep = tm.repeat(
                            (n_group,) + (1,) * (tm.dim() - 1)
                        )
                        with torch.inference_mode():
                            outputs = self._call_model(
                                combined_vision,
                                types.SimpleNamespace(pooler_output=pooled),
                                mask_rep, m_prompt,
                            )
                        event = torch.cuda.Event()
                        event.record(compute_stream)
                    group_targets = [
                        targets[idx] for idx in range(gs, ge)
                        for _ in range(m_prompt)
                    ]
                    return outputs, event, group_targets, gs, ge

                next_job = launch(*groups[0]) if groups else None
                for gi in range(len(groups)):
                    current = next_job
                    if gi + 1 < len(groups):
                        next_job = launch(*groups[gi + 1])
                    outputs, event, group_targets, gs, ge = current
                    self._record_output_stream(outputs, post_stream)
                    with torch.cuda.stream(post_stream):
                        post_stream.wait_event(event)
                        dets_flat = self._postprocess(
                            outputs, group_targets, conf_thres,
                            max_objects_per_prompt, nms_iou,
                        )
                    for pos, idx in enumerate(range(gs, ge)):
                        sl = dets_flat[pos * m_prompt:(pos + 1) * m_prompt]
                        self._extend_labeled(out[idx], chunk, sl)
            compute_stream.synchronize()
        return out

    @staticmethod
    def _extend_labeled(dst: list[Detection], chunk: list[str],
                        dets_per_prompt: list[list[Detection]]) -> None:
        for prompt, prompt_dets in zip(chunk, dets_per_prompt):
            for det in prompt_dets:
                det.label = prompt
            dst.extend(prompt_dets)

    def _concat_vision(self, parts: list[Any]) -> Any:
        """Concatenate per-image vision embeddings along the batch dim."""
        if len(parts) == 1:
            return parts[0]
        return types.SimpleNamespace(
            fpn_hidden_states=[
                self._torch.cat([p.fpn_hidden_states[l] for p in parts], dim=0)
                for l in range(len(parts[0].fpn_hidden_states))
            ],
            fpn_position_encoding=[
                self._torch.cat([p.fpn_position_encoding[l] for p in parts], dim=0)
                for l in range(len(parts[0].fpn_position_encoding))
            ],
            hidden_states=None,
            attentions=None,
        )

    def infer_pairs(
        self,
        images_rgb: list[np.ndarray],
        prompts: list[str],
        conf_thres: float = 0.5,
        max_objects_per_prompt: int = 50,
        nms_iou: float = 0.7,
        **params,
    ) -> list[list[Detection]]:
        """(image, prompt) pairs -> one Detection list per pair.

        Consecutive pairs on the same image array share one vision encoding;
        the (static) text encoding is cached per prompt. For each image the
        prompts are decoded in chunks of ``prompt_batch``: the vision embeds are
        repeated across the chunk so one decoder pass serves several prompts
        (same math per batch item, better GPU utilisation).
        """
        if self._model is None or self._processor is None:
            raise EngineError(f"{self.name}: call load() before infer()")
        if not prompts or len(prompts) != len(images_rgb):
            raise EngineError("infer_pairs needs prompts aligned with images")
        if len(images_rgb) == 0:
            return []

        torch = self._torch
        out: list[list[Detection]] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            i = 0
            while i < len(images_rgb):
                # consecutive pairs on the same array share one vision encoding
                j = i + 1
                while j < len(images_rgb) and images_rgb[j] is images_rgb[i]:
                    j += 1
                image = images_rgb[i]
                target = (image.shape[0], image.shape[1])
                vision = self._vision_embedding(image)
                chunk_size = self._prompt_batch
                for start in range(i, j, chunk_size):
                    chunk = prompts[start:start + chunk_size]
                    dets_per_prompt = self._decode_chunk(
                        vision, chunk, target, conf_thres,
                        max_objects_per_prompt, nms_iou,
                    )
                    for prompt, dets in zip(chunk, dets_per_prompt):
                        for det in dets:
                            det.label = prompt
                        out.append(dets)
                i = j
        return out

    def _decode_chunk(
        self, vision: Any, chunk: list[str], target: tuple[int, int],
        conf_thres: float, max_objects: int, nms_iou: float,
    ) -> list[list[Detection]]:
        """Decode one prompt chunk against one image's vision embedding."""
        text_embeds, text_mask = self._text_batch(chunk)
        if text_mask is None:  # no padding mask -> per-prompt fallback
            return [
                self._decode_one(vision, p, target, conf_thres, max_objects, nms_iou)
                for p in chunk
            ]
        with self._torch.inference_mode():
            outputs = self._call_model(
                self._repeat_vision(vision, len(chunk)),
                text_embeds, text_mask, len(chunk),
            )
        return self._postprocess(
            outputs, [target] * len(chunk), conf_thres, max_objects, nms_iou,
        )

    def _stream_overlap_requested(self) -> bool:
        """Whether dual-stream decode/postprocess overlap should run.

        CUDA-graph compile modes reuse output buffers between graph calls, so
        overlapping the next decode group with consumption of the previous
        outputs would overwrite still-needed tensors; disable overlap there.
        """
        if self._compile_cudagraphs:
            return False
        overlap = self.params.get("stream_overlap")
        if overlap is None:
            overlap = _stream_overlap_enabled()
        return bool(overlap)

    def _freeze_vision(self, vision: Any) -> Any:
        """Copy cudagraph-backed vision outputs before another compiled call.

        With ``reduce-overhead``/``max-autotune`` each compiled call returns
        tensors from a CUDA graph memory pool; a subsequent compiled call can
        overwrite them while the decode graph still reads them. Cloning the
        small FPN outputs breaks that aliasing at negligible cost.
        """
        if not getattr(self, "_compile_cudagraphs", False):
            return vision
        return types.SimpleNamespace(
            fpn_hidden_states=[t.clone() for t in vision.fpn_hidden_states],
            fpn_position_encoding=[
                t.clone() for t in vision.fpn_position_encoding
            ],
            hidden_states=None,
            attentions=None,
        )

    def _slice_vision(self, vision: Any, idx: int) -> Any:
        """Pick image ``idx`` out of a batched vision-encoder output."""
        return types.SimpleNamespace(
            fpn_hidden_states=[
                t[idx:idx + 1] for t in vision.fpn_hidden_states
            ],
            fpn_position_encoding=[
                t[idx:idx + 1] for t in vision.fpn_position_encoding
            ],
            hidden_states=None,
            attentions=None,
        )

    def _vision_embedding(self, image_rgb: np.ndarray) -> Any:
        """Run the vision encoder once for one image (the expensive part)."""
        with self._processor_lock:
            inputs = self._processor(images=[image_rgb], return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            vision_fn = self._vision_features or self._model.get_vision_features
            return self._freeze_vision(
                vision_fn(pixel_values=inputs["pixel_values"])
            )

    def _text_embedding(self, prompt: str) -> tuple:
        """Cached text encoding for one prompt (static for the whole run)."""
        cached = self._text_cache.get(prompt)
        if cached is None:
            with self._processor_lock:
                inputs = self._processor(text=[prompt], return_tensors="pt").to(self.device)
            try:
                with self._torch.inference_mode():
                    embeds = self._model.get_text_features(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                    )
            except Exception as exc:  # noqa: BLE001
                raise EngineError(f"SAM3 text encoding failed for prompt {prompt!r}: {exc}") from exc
            cached = (embeds, inputs.get("attention_mask"))
            self._text_cache[prompt] = cached
        return cached

    @property
    def _prompt_batch(self) -> int:
        """Prompts decoded together; bounds the decoder's batch memory."""
        return max(1, int(self.params.get("prompt_batch", 4)))

    def _text_batch(self, prompts: list[str]) -> tuple[Any, Any]:
        """Stack cached per-prompt text embeddings into one batch.

        Returns ``(text_embeds, attention_mask)`` or ``(None, None)`` when any
        prompt lacks a padding mask (then the caller falls back to a per-prompt
        forward, matching the model's own expectation). Chunk results are
        cached because prompt chunks repeat for every image.
        """
        key = tuple(prompts)
        hit = self._text_batch_cache.get(key)
        if hit is not None:
            return hit
        cached = [self._text_embedding(p) for p in prompts]
        if any(mask is None for _e, mask in cached):
            self._text_batch_cache[key] = (None, None)
            return None, None
        pooled = self._torch.cat([e.pooler_output for e, _m in cached], dim=0)
        mask = self._torch.cat([m for _e, m in cached], dim=0)
        result = (types.SimpleNamespace(pooler_output=pooled), mask)
        self._text_batch_cache[key] = result
        return result

    def _repeat_vision(self, vision: Any, count: int) -> Any:
        """Repeat one image's vision embeds across ``count`` prompts.

        ``Sam3Model.forward`` only reads ``fpn_hidden_states`` and
        ``fpn_position_encoding`` from ``vision_embeds``; every batch item is an
        independent copy, so this is mathematically identical to separate
        forwards — it just uses the GPU better.

        With the fast mask decoder installed, only the level consumed by the
        DETR encoder (``fpn_*[:-1][-1]``) is repeated; finer skip levels stay at
        image batch size and are broadcast-added inside ``_embed_pixels``.
        """
        if count == 1:
            return vision
        hidden_levels = list(vision.fpn_hidden_states)
        pos_levels = list(vision.fpn_position_encoding)
        if (
            self._fast_vision_repeat
            and len(hidden_levels) >= 2
            and len(pos_levels) == len(hidden_levels)
        ):
            idx = len(hidden_levels) - 2
            hidden_levels[idx] = hidden_levels[idx].repeat_interleave(count, dim=0)
            pos_levels[idx] = pos_levels[idx].repeat_interleave(count, dim=0)
        else:
            hidden_levels = [
                t.repeat_interleave(count, dim=0) for t in hidden_levels
            ]
            pos_levels = [
                t.repeat_interleave(count, dim=0) for t in pos_levels
            ]
        return types.SimpleNamespace(
            fpn_hidden_states=hidden_levels,
            fpn_position_encoding=pos_levels,
            # only forwarded into the output object, never read in the pipeline
            hidden_states=None,
            attentions=None,
        )

    def _decode_one(
        self, vision: Any, prompt: str, target: tuple[int, int],
        conf_thres: float, max_objects: int, nms_iou: float,
    ) -> list[Detection]:
        text_embeds, text_mask = self._text_embedding(prompt)
        with self._torch.inference_mode():
            outputs = self._call_model(vision, text_embeds, text_mask, 1)
        return self._postprocess(outputs, [target], conf_thres, max_objects, nms_iou)[0]

    def _low_res_bboxes(
        self, low: Any, h: int, w: int
    ) -> list[tuple[int, int, int, int] | None]:
        """Full-res ROI bboxes guaranteed to contain full-res positives.

        Bilinear upsampling is a convex combination of neighboring low-res
        probabilities, so any full-res pixel >0.5 has at least one low-res
        neighbor >0.5. Expand the low-res positive bbox by the scale margin
        (plus pixels) and clamp to the image.
        """
        torch = self._torch
        m, lh, lw = (int(v) for v in low.shape)
        if m == 0:
            return []
        rows = low.any(dim=2)
        cols = low.any(dim=1)
        has = rows.any(dim=1) & cols.any(dim=1)
        yy = torch.arange(lh, device=low.device)
        xx = torch.arange(lw, device=low.device)
        ly0 = torch.where(rows, yy, lh).amin(dim=1)
        ly1 = torch.where(rows, yy, -1).amax(dim=1) + 1
        lx0 = torch.where(cols, xx, lw).amin(dim=1)
        lx1 = torch.where(cols, xx, -1).amax(dim=1) + 1
        bboxes = torch.stack(
            [lx0, ly0, lx1, ly1, has.to(torch.int64)], dim=1
        ).cpu().tolist()
        sx = float(w) / max(lw, 1)
        sy = float(h) / max(lh, 1)
        out: list[tuple[int, int, int, int] | None] = []
        for lx0v, ly0v, lx1v, ly1v, has_v in bboxes:
            if not has_v:
                out.append(None)
                continue
            x0 = max(0, int((int(lx0v) - 1.5) * sx) - 1)
            y0 = max(0, int((int(ly0v) - 1.5) * sy) - 1)
            x1 = min(w, int((int(lx1v) + 1.5) * sx) + 2)
            y1 = min(h, int((int(ly1v) + 1.5) * sy) + 2)
            out.append((x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None)
        return out

    def _cropped_gpu_masks_to_cpu(
        self, entries: list[tuple[Any, tuple[int, int, int, int]]]
    ) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Copy GPU ROI mask slices to independent numpy arrays via pinned memory."""
        torch = self._torch
        shapes: list[tuple[int, int]] = []
        total = 0
        normalized: list[tuple[Any, tuple[int, int, int, int]]] = []
        for tensor, bbox in entries:
            x0, y0, x1, y1 = bbox
            th, tw = max(0, y1 - y0), max(0, x1 - x0)
            if tensor is None or th == 0 or tw == 0:
                shapes.append((0, 0))
                normalized.append((None, bbox))
                continue
            # ROI slices are strided views; copy_ below handles arbitrary
            # strides directly, so no extra ``.contiguous()`` GPU copy is needed.
            shapes.append((th, tw))
            total += th * tw
            normalized.append((tensor, bbox))
        if total == 0:
            return [
                (np.zeros((0, 0), dtype=bool), bbox)
                for _t, bbox in normalized
            ]
        if self.device == "cuda" and torch is not None:
            try:
                buf = self._pinned_mask_buf
                if buf is None or int(buf.numel()) < total:
                    buf = torch.empty(total, dtype=torch.bool, pin_memory=True)
                    self._pinned_mask_buf = buf
                flat = buf[:total]
                off = 0
                for (tensor, _bbox), (th, tw) in zip(normalized, shapes):
                    if th == 0 or tw == 0:
                        continue
                    nbytes = th * tw
                    flat[off:off + nbytes].view(th, tw).copy_(
                        tensor, non_blocking=True
                    )
                    off += nbytes
                torch.cuda.current_stream(self.device).synchronize()
                host = flat.numpy()
                out: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
                off = 0
                for (tensor, bbox), (th, tw) in zip(normalized, shapes):
                    if th == 0 or tw == 0:
                        out.append((np.zeros((0, 0), dtype=bool), bbox))
                        continue
                    nbytes = th * tw
                    out.append((
                        np.array(
                            host[off:off + nbytes].reshape(th, tw),
                            dtype=bool, copy=True,
                        ),
                        bbox,
                    ))
                    off += nbytes
                return out
            except Exception:  # noqa: BLE001 - fall back to pageable transfer
                pass
        out = []
        for (tensor, bbox), (th, tw) in zip(normalized, shapes):
            if th == 0 or tw == 0:
                out.append((np.zeros((0, 0), dtype=bool), bbox))
            else:
                out.append((
                    np.array(tensor.cpu().numpy(), dtype=bool, copy=True),
                    bbox,
                ))
        return out

    def _masks_to_cpu(
        self, masks: list[Any], crop: bool = False
    ) -> list[Any]:
        """Copy GPU bool masks to independent numpy arrays via pinned memory.

        Pageable ``.cpu()`` runs at ~2GB/s; a reusable pinned host buffer
        reaches ~20GB/s (measured 8x4K masks 36ms -> ~3ms), and skipping the
        GPU ``torch.cat`` avoids an extra full-size device allocation.
        With ``crop=True`` returns ``(roi_mask, (x0, y0, x1, y1))`` tuples
        directly so full-resolution host copies are never materialized.
        """
        torch = self._torch
        if not masks:
            return []
        h = int(masks[0].shape[-2])
        w = int(masks[0].shape[-1])
        total = sum(int(t.shape[0]) for t in masks)
        if self.device == "cuda" and torch is not None:
            try:
                need = total * h * w
                buf = self._pinned_mask_buf
                if buf is None or int(buf.numel()) < need:
                    buf = torch.empty(need, dtype=torch.bool, pin_memory=True)
                    self._pinned_mask_buf = buf
                flat = buf[:need].view(total, h, w)
                off = 0
                for t in masks:
                    k = int(t.shape[0])
                    flat[off:off + k].copy_(t)
                    off += k
                host = flat.numpy()
                if crop:
                    return _crop_mask_rows(host)
                return [
                    np.array(host[i], dtype=bool, copy=True)
                    for i in range(total)
                ]
            except Exception:  # noqa: BLE001 - fall back to pageable D2H
                pass
        flat_np = (
            torch.cat(masks, dim=0).cpu().numpy()
            if len(masks) > 1 else masks[0].cpu().numpy()
        )
        if crop:
            return _crop_mask_rows(flat_np)
        return [np.array(flat_np[i], dtype=bool, copy=True) for i in range(total)]

    @staticmethod
    def _upsample_chunk_size(h: int, w: int) -> int:
        """Bound full-res interpolate temporaries (4K: 3 masks, 1080p: 8)."""
        try:
            bytes_per_mask = max(1, int(h) * int(w) * 4)
            budget = MASK_UPSAMPLE_BYTES
            return max(1, min(MASK_CHUNK, max(1, budget // bytes_per_mask)))
        except (TypeError, ValueError):
            return 1

    def _roi_bilinear(
        self, src: Any, out_h: int, out_w: int,
        y0: int, y1: int, x0: int, x1: int,
    ) -> Any:
        """Interpolate only ``src[y0:y1, x0:x1]`` of the upsampled result.

        Reproduces PyTorch's bilinear align_corners=False grid math closely
        enough that binarized masks match the full-frame interpolate path
        (float32 scale ratio, double coordinate computation, float weights).
        Used to avoid materializing full-resolution float masks on GPU when
        the ROI occupies a small fraction of the image.
        """
        torch = self._torch
        lh, lw = int(src.shape[-2]), int(src.shape[-1])
        dev = src.device
        ry = (
            torch.tensor(float(lh), dtype=torch.float32, device=dev)
            / torch.tensor(float(out_h), dtype=torch.float32, device=dev)
        )
        rx = (
            torch.tensor(float(lw), dtype=torch.float32, device=dev)
            / torch.tensor(float(out_w), dtype=torch.float32, device=dev)
        )
        ys = torch.arange(y0, y1, device=dev, dtype=torch.float64)
        xs = torch.arange(x0, x1, device=dev, dtype=torch.float64)
        sy = ((ys + 0.5) * ry.double() - 0.5).clamp_min(0.0).float()
        sx = ((xs + 0.5) * rx.double() - 0.5).clamp_min(0.0).float()
        y0i = sy.floor().long().clamp(max=lh - 1)
        x0i = sx.floor().long().clamp(max=lw - 1)
        y1i = (y0i + 1).clamp(max=lh - 1)
        x1i = (x0i + 1).clamp(max=lw - 1)
        wy = (sy - y0i.float()).view(-1, 1)
        wx = (sx - x0i.float()).view(1, -1)
        v00 = src[y0i][:, x0i]
        v01 = src[y0i][:, x1i]
        v10 = src[y1i][:, x0i]
        v11 = src[y1i][:, x1i]
        top = v00 * (1 - wx) + v01 * wx
        bot = v10 * (1 - wx) + v11 * wx
        return top * (1 - wy) + bot * wy

    def _roi_mask_tiled(
        self, probs_j: Any, h: int, w: int,
        bbox: tuple[int, int, int, int],
    ) -> Any:
        """Thresholded ROI bool mask via tiled ROI-only interpolation (<1024² tiles)."""
        x0, y0, x1, y1 = bbox
        rh, rw = max(0, y1 - y0), max(0, x1 - x0)
        if rh == 0 or rw == 0:
            return self._torch.zeros((0, 0), dtype=self._torch.bool,
                                     device=probs_j.device)
        tile = 1024
        if rh <= tile and rw <= tile:
            return self._roi_bilinear(probs_j, h, w, y0, y1, x0, x1) > 0.5
        out = self._torch.empty(
            (rh, rw), dtype=self._torch.bool, device=probs_j.device
        )
        for ty in range(y0, y1, tile):
            ey = min(ty + tile, y1)
            for tx in range(x0, x1, tile):
                ex = min(tx + tile, x1)
                out[ty - y0:ey - y0, tx - x0:ex - x0] = (
                    self._roi_bilinear(
                        probs_j, h, w, ty, ey, tx, ex
                    ) > 0.5
                )
        return out

    def _mask_rois_from_probs(
        self, probs: Any, h: int, w: int,
        bboxes: list[tuple[int, int, int, int] | None],
    ) -> list[tuple[Any, tuple[int, int, int, int]]]:
        """Build cropped bool masks by batched full-frame interpolation + crop.

        ``probs`` is already chunked by callers to the 96MB upsample budget, so
        interpolating the whole chunk in one fused ``F.interpolate`` call is
        far faster than per-pixel ROI gather (measured ~15-30x for 1080p/4K)
        while peak memory stays bounded to the same chunk budget. Only valid
        ROI entries are interpolated; a rare OOM/shape failure falls back to
        the memory-frugal tiled ROI path.
        """
        m = int(probs.shape[0])
        results: list[tuple[Any, tuple[int, int, int, int]]] = [
            (None, (0, 0, 0, 0)) for _ in range(m)
        ]
        valid: list[tuple[int, tuple[int, int, int, int]]] = []
        for j, bbox in enumerate(bboxes):
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            if x1 <= x0 or y1 <= y0:
                continue
            valid.append((j, (x0, y0, x1, y1)))
        if not valid:
            return results
        try:
            indices = [j for j, _b in valid]
            selected = probs[indices] if len(indices) != m else probs
            ups = self._torch.nn.functional.interpolate(
                selected[:, None], size=(h, w),
                mode="bilinear", align_corners=False,
            )[:, 0]
            for k, (j, bbox) in enumerate(valid):
                x0, y0, x1, y1 = bbox
                results[j] = (ups[k, y0:y1, x0:x1] > 0.5, bbox)
            del ups
        except Exception:  # noqa: BLE001 - OOM/unsupported: use tiled fallback
            for j, bbox in valid:
                results[j] = (
                    self._roi_mask_tiled(probs[j], h, w, bbox), bbox
                )
        return results

    def _postprocess(
        self,
        outputs: Any,
        target_sizes: list[tuple[int, int]],
        conf_thres: float,
        max_objects: int,
        nms_iou: float,
    ) -> list[list[Detection]]:
        """Raw SAM3 outputs -> detections with minimal CPU/GPU synchronization.

        Unlike ``processor.post_process_instance_segmentation`` this never
        materializes full-resolution masks for every candidate: scores/boxes
        are copied to host once per decoder batch, threshold + NMS run in
        numpy, and only surviving query masks are gathered/upscaled on GPU in
        small chunks (grouped by target size).
        """
        torch = self._torch
        crop_masks = bool(self.params.get("crop_masks"))
        scores_all = outputs.pred_logits.sigmoid()
        if getattr(outputs, "presence_logits", None) is not None:
            scores_all = scores_all * outputs.presence_logits.sigmoid()
        boxes_all = outputs.pred_boxes
        masks_all = outputs.pred_masks
        lazy_masks = masks_all if isinstance(masks_all, _LazyMaskEmbeddings) else None
        if lazy_masks is not None:
            masks_all = None

        # One batch-wide sync for scores/boxes instead of several per prompt.
        scores_cpu = scores_all.detach().float().cpu().numpy()
        boxes_cpu = boxes_all.detach().float().cpu().numpy()

        results: list[list[Detection]] = [[] for _ in target_sizes]
        # (target_h, target_w) -> [(batch_idx, pos_in_prompt, query_idx)]
        groups: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

        for idx, (h, w) in enumerate(target_sizes):
            scores_np = scores_cpu[idx]
            kept_idx = np.flatnonzero(scores_np > conf_thres)
            if kept_idx.size == 0:
                continue
            scale = np.array([float(w), float(h), float(w), float(h)], dtype=np.float32)
            boxes = boxes_cpu[idx][kept_idx] * scale
            kept_scores = scores_np[kept_idx]
            order = nms_boxes(
                boxes.astype(np.float64), kept_scores, iou_thres=nms_iou
            )[:max_objects]
            if not order:
                continue
            order_arr = np.asarray(order, dtype=np.int64)
            sel_queries = kept_idx[order_arr]
            dets: list[Detection] = []
            for pos, (query, box, score) in enumerate(
                zip(sel_queries, boxes[order_arr], kept_scores[order_arr])
            ):
                dets.append(Detection(
                    label="",  # filled by the caller
                    score=float(score),
                    box=tuple(float(v) for v in box),
                    mask=None,
                ))
                if masks_all is not None or lazy_masks is not None:
                    groups.setdefault((h, w), []).append((idx, pos, int(query)))
            results[idx] = dets

        if lazy_masks is not None and groups:
            # Bound the combined GPU bool buffer by bytes rather than mask
            # count: a 4K bool mask is 8.3MB, and a fixed 256-mask cap used to
            # allow >2GB of GPU/CPU buffers while every row view kept the
            # whole concatenated numpy array alive.
            max_transfer_bytes = 64 * 1024 * 1024
            for (h, w), entries in groups.items():
                # Group survivors by batch item so the instance feature map is
                # read once per (image, prompt), and batch GPU upsampling/D2H
                # across prompts until the byte budget is reached.
                by_batch: dict[int, list[tuple[int, int, int]]] = {}
                for idx, pos, query in entries:
                    by_batch.setdefault(idx, []).append((idx, pos, query))
                device = lazy_masks.mask_embeddings.device
                mask_bytes = max(1, int(h) * int(w))
                max_entries = max(1, max_transfer_bytes // mask_bytes)
                gpu_crop = (
                    crop_masks and self.device == "cuda" and self._torch is not None
                )
                batch_entries: list[tuple[int, int, int]] = []
                batch_masks: list[Any] = []
                batch_cropped: list[tuple[Any, tuple[int, int, int, int]]] = []

                def transfer() -> None:
                    if not batch_entries:
                        return
                    if gpu_crop:
                        packed = self._cropped_gpu_masks_to_cpu(batch_cropped)
                        for (idx, pos, _query), (mask, bbox) in zip(
                            batch_entries, packed
                        ):
                            det = results[idx][pos]
                            det.mask = mask
                            det.mask_bbox = bbox
                    elif crop_masks:
                        arrays = self._masks_to_cpu(batch_masks, crop=True)
                        for (idx, pos, _query), (mask, bbox) in zip(
                            batch_entries, arrays
                        ):
                            det = results[idx][pos]
                            det.mask = mask
                            det.mask_bbox = bbox
                    else:
                        arrays = self._masks_to_cpu(batch_masks)
                        for (idx, pos, _query), mask in zip(batch_entries, arrays):
                            results[idx][pos].mask = mask
                    batch_entries.clear()
                    batch_masks.clear()
                    batch_cropped.clear()

                chunk_size = self._upsample_chunk_size(h, w)
                if gpu_crop:
                    # Batch low-res ROI bbox extraction across chunks/rows in
                    # this target-size group: one host sync instead of one per
                    # chunk, while full-resolution upsampling stays bounded by
                    # the same byte budget below.
                    lh, lw = (
                        int(v) for v in lazy_masks.instance_embeds.shape[-2:]
                    )
                    max_lowres_queries = max(
                        1,
                        (32 * 1024 * 1024) // max(1, lh * lw * 4),
                    )
                    pending: list[tuple[list[tuple[int, int, int]], Any]] = []
                    pending_queries = 0

                    def flush_pending() -> None:
                        nonlocal pending_queries
                        if not pending:
                            return
                        if len(pending) == 1:
                            all_probs = pending[0][1]
                        else:
                            all_probs = torch.cat(
                                [p for _items, p in pending], dim=0
                            )
                        bboxes_all = self._low_res_bboxes(
                            all_probs > 0.5, h, w
                        )
                        off = 0
                        for chunk_items, probs in pending:
                            m = int(probs.shape[0])
                            bboxes = bboxes_all[off:off + m]
                            off += m
                            batch_cropped.extend(
                                self._mask_rois_from_probs(
                                    probs, h, w, bboxes
                                )
                            )
                            batch_entries.extend(chunk_items)
                            if len(batch_entries) >= max_entries:
                                transfer()
                        pending.clear()
                        pending_queries = 0

                    for idx, items in by_batch.items():
                        instance = lazy_masks.instance_embeds[idx]
                        queries_all = torch.tensor(
                            [q for _idx, _pos, q in items],
                            dtype=torch.long, device=device,
                        )
                        for start in range(0, len(items), chunk_size):
                            chunk_items = items[start:start + chunk_size]
                            queries = queries_all[start:start + len(chunk_items)]
                            embeddings = lazy_masks.mask_embeddings[idx, queries]
                            logits = torch.einsum(
                                "mc,chw->mhw", embeddings, instance
                            ).float()
                            probs = torch.sigmoid(logits)
                            pending.append((chunk_items, probs))
                            pending_queries += len(chunk_items)
                            if pending_queries >= max_lowres_queries:
                                flush_pending()
                    flush_pending()
                else:
                    for idx, items in by_batch.items():
                        instance = lazy_masks.instance_embeds[idx]
                        for start in range(0, len(items), chunk_size):
                            chunk_items = items[start:start + chunk_size]
                            queries = torch.tensor(
                                [q for _idx, _pos, q in chunk_items],
                                dtype=torch.long, device=device,
                            )
                            embeddings = lazy_masks.mask_embeddings[idx, queries]
                            logits = torch.einsum(
                                "mc,chw->mhw", embeddings, instance
                            ).float()
                            probs = torch.sigmoid(logits)
                            ups = torch.nn.functional.interpolate(
                                probs[:, None], size=(h, w),
                                mode="bilinear", align_corners=False,
                            )[:, 0]
                            batch_masks.append(ups > 0.5)
                            batch_entries.extend(chunk_items)
                            if len(batch_entries) >= max_entries:
                                transfer()
                transfer()
        elif masks_all is not None and groups:
            for (h, w), entries in groups.items():
                chunk_size = self._upsample_chunk_size(h, w)
                for start in range(0, len(entries), chunk_size):
                    chunk = entries[start:start + chunk_size]
                    b_idx = torch.tensor(
                        [e[0] for e in chunk], dtype=torch.long,
                        device=masks_all.device,
                    )
                    q_idx = torch.tensor(
                        [e[2] for e in chunk], dtype=torch.long,
                        device=masks_all.device,
                    )
                    logits = masks_all[b_idx, q_idx].float()
                    # sigmoid *before* upsampling: interpolating logits and
                    # thresholding at 0 would shrink every mask at the boundary
                    probs = torch.sigmoid(logits)
                    gpu_crop = (
                        crop_masks and self.device == "cuda"
                        and self._torch is not None
                    )
                    if gpu_crop:
                        bboxes = self._low_res_bboxes(probs > 0.5, h, w)
                        entries_crop = self._mask_rois_from_probs(
                            probs, h, w, bboxes
                        )
                        masks_np = self._cropped_gpu_masks_to_cpu(entries_crop)
                    else:
                        ups = torch.nn.functional.interpolate(
                            probs[:, None], size=(h, w),
                            mode="bilinear", align_corners=False,
                        )[:, 0]
                        full_mask = ups > 0.5
                        masks_np = self._masks_to_cpu(
                            [full_mask], crop=crop_masks
                        )
                    if crop_masks:
                        for (idx, pos, _query), (mask, bbox) in zip(
                            chunk, masks_np
                        ):
                            det = results[idx][pos]
                            det.mask = mask
                            det.mask_bbox = bbox
                    else:
                        for (idx, pos, _query), mask in zip(chunk, masks_np):
                            results[idx][pos].mask = mask
        return results

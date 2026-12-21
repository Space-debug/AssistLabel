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

import types
from typing import Any

import numpy as np

from ..core.engine import BaseEngine, Detection, EngineError, weight_dtype
from ..core.geometry import nms_boxes

MASK_CHUNK = 8  # survivors upsampled/transferred per batch (bounds GPU peak)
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
        # prompt -> (text encoder output, attention mask); prompts are fixed for
        # a run, so the text encoder is paid once per class, not per image
        self._text_cache: dict[str, tuple] = {}
        # tuple(prompts) -> stacked (text_embeds, attention_mask) chunk cache
        self._text_batch_cache: dict[tuple[str, ...], tuple] = {}
        # fast label-free repeat/broadcast path (see _install_fast_mask_decoder)
        self._fast_vision_repeat = False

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
            self.hf_id, self.params.get("ms_id", ""), REQUIRED_FILES, source=source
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
        self._fast_vision_repeat = self._install_fast_mask_decoder()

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
                    prev = prev + feat
                elif feat.shape[0] > 0 and batch_size % feat.shape[0] == 0:
                    # image-major layout: each image's vision features were
                    # repeated for its prompt chunk consecutively
                    n_img = feat.shape[0]
                    m = batch_size // n_img
                    prev = (
                        prev.view(n_img, m, *prev.shape[1:]) + feat.unsqueeze(1)
                    ).reshape(batch_size, *prev.shape[1:])
                else:
                    prev = prev + feat  # let PyTorch report shape mismatch
                prev = pixel_decoder.conv_layers[layer_idx](prev)
                prev = pixel_decoder.norms[layer_idx](prev)
                prev = functional.relu(prev)
            return prev

        mask_decoder._embed_pixels = types.MethodType(_embed_pixels, mask_decoder)
        return True

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._fast_vision_repeat = False
        self._text_cache.clear()
        self._text_batch_cache.clear()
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

        torch = self._torch
        out: list[list[Detection]] = [[] for _ in images_rgb]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            inputs = self._processor(
                images=list(images_rgb), return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                vision = self._model.get_vision_features(
                    pixel_values=inputs["pixel_values"]
                )
            chunk_size = self._prompt_batch
            slices = [self._slice_vision(vision, i) for i in range(len(images_rgb))]
            targets = [(im.shape[0], im.shape[1]) for im in images_rgb]
            for start in range(0, len(prompts), chunk_size):
                chunk = prompts[start:start + chunk_size]
                text_embeds, text_mask = self._text_batch(chunk)
                if text_mask is None:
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
                n_img = len(images_rgb)
                for g_start in range(0, n_img, max_images):
                    group = list(range(g_start, min(g_start + max_images, n_img)))
                    n_group = len(group)
                    combined_vision = self._concat_vision(
                        [self._repeat_vision(slices[idx], m_prompt) for idx in group]
                    )
                    pooled = text_embeds.pooler_output.repeat(
                        (n_group,) + (1,) * (text_embeds.pooler_output.dim() - 1)
                    )
                    mask_rep = text_mask.repeat(
                        (n_group,) + (1,) * (text_mask.dim() - 1)
                    )
                    with torch.inference_mode():
                        outputs = self._model(
                            vision_embeds=combined_vision,
                            text_embeds=types.SimpleNamespace(pooler_output=pooled),
                            attention_mask=mask_rep,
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
            outputs = self._model(
                vision_embeds=self._repeat_vision(vision, len(chunk)),
                text_embeds=text_embeds,
                attention_mask=text_mask,
            )
        return self._postprocess(
            outputs, [target] * len(chunk), conf_thres, max_objects, nms_iou,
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
        inputs = self._processor(images=[image_rgb], return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            return self._model.get_vision_features(pixel_values=inputs["pixel_values"])

    def _text_embedding(self, prompt: str) -> tuple:
        """Cached text encoding for one prompt (static for the whole run)."""
        cached = self._text_cache.get(prompt)
        if cached is None:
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
            outputs = self._model(
                vision_embeds=vision,
                text_embeds=text_embeds,
                attention_mask=text_mask,
            )
        return self._postprocess(outputs, [target], conf_thres, max_objects, nms_iou)[0]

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
        scores_all = outputs.pred_logits.sigmoid()
        if getattr(outputs, "presence_logits", None) is not None:
            scores_all = scores_all * outputs.presence_logits.sigmoid()
        boxes_all = outputs.pred_boxes
        masks_all = outputs.pred_masks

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
                if masks_all is not None:
                    groups.setdefault((h, w), []).append((idx, pos, int(query)))
            results[idx] = dets

        if masks_all is not None and groups:
            for (h, w), entries in groups.items():
                for start in range(0, len(entries), MASK_CHUNK):
                    chunk = entries[start:start + MASK_CHUNK]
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
                    probs = torch.sigmoid(logits)[:, None]
                    ups = torch.nn.functional.interpolate(
                        probs, size=(h, w), mode="bilinear", align_corners=False,
                    )[:, 0]
                    masks_np = (ups > 0.5).cpu().numpy()
                    for (idx, pos, _query), mask in zip(chunk, masks_np):
                        results[idx][pos].mask = mask
        return results

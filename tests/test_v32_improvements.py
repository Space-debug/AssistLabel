"""Regression tests for v3.2 exact-parity SAM3 inference optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from assistlabel.engines.sam3 import (
    Sam3Engine,
    _LazyMaskEmbeddings,
    _fast_apply_rotary_pos_emb_2d,
    _fast_rpb_matrix,
)


def test_fast_apply_rotary_pos_emb_2d_matches_transformers_exact():
    torch = pytest.importorskip("torch")
    modeling_sam3 = pytest.importorskip(
        "transformers.models.sam3.modeling_sam3"
    )
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        q = torch.randn(2, 4, 16, 8, dtype=dtype)
        k = torch.randn(2, 4, 16, 8, dtype=dtype)
        half = torch.randn(1, 16, 4, dtype=torch.float32)
        cos = half.repeat_interleave(2, dim=-1)
        sin = torch.randn(1, 16, 4, dtype=torch.float32).repeat_interleave(
            2, dim=-1
        )
        expected = modeling_sam3.apply_rotary_pos_emb_2d(q, k, cos, sin)
        got = _fast_apply_rotary_pos_emb_2d(q, k, cos, sin)
        assert torch.equal(got[0], expected[0])
        assert torch.equal(got[1], expected[1])


def test_fast_rpb_matrix_matches_upstream_padded_exact():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        from transformers.models.sam3.modeling_sam3 import (
            box_cxcywh_to_xyxy,
        )
    except ImportError:  # pragma: no cover - transformers version dependent
        pytest.skip("SAM3 modeling not available")
    try:
        from transformers import Sam3Config
    except ImportError:  # pragma: no cover
        pytest.skip("Sam3Config not available")

    class _Decoder:
        def __init__(self):
            torch.manual_seed(1)
            self.box_rpb_embed_x = torch.nn.Sequential(
                torch.nn.Linear(2, 16), torch.nn.ReLU(),
                torch.nn.Linear(16, 4),
            )
            self.box_rpb_embed_y = torch.nn.Sequential(
                torch.nn.Linear(2, 16), torch.nn.ReLU(),
                torch.nn.Linear(16, 4),
            )

        def _get_coords(self, height, width, dtype, device):
            coords_h = (
                torch.arange(0, height, device=device, dtype=dtype) / height
            )
            coords_w = (
                torch.arange(0, width, device=device, dtype=dtype) / width
            )
            return coords_h, coords_w

    decoder = _Decoder()
    batch, queries, height, width = 2, 5, 3, 4
    ref = torch.rand(batch, queries, 4, dtype=torch.float32)
    # Independent reference implementation mirroring the stock method.
    boxes_xyxy = box_cxcywh_to_xyxy(ref)
    coords_h, coords_w = decoder._get_coords(
        torch.tensor(height), torch.tensor(width),
        dtype=ref.dtype, device=ref.device,
    )
    deltas_y = (
        coords_h.view(1, -1, 1)
        - boxes_xyxy.reshape(-1, 1, 4)[:, :, 1:4:2]
    ).view(batch, queries, -1, 2)
    deltas_x = (
        coords_w.view(1, -1, 1)
        - boxes_xyxy.reshape(-1, 1, 4)[:, :, 0:3:2]
    ).view(batch, queries, -1, 2)
    import math
    dx = deltas_x * 8
    dx = torch.sign(dx) * torch.log2(torch.abs(dx) + 1.0) / math.log2(8)
    dy = deltas_y * 8
    dy = torch.sign(dy) * torch.log2(torch.abs(dy) + 1.0) / math.log2(8)
    ex = decoder.box_rpb_embed_x(dx)
    ey = decoder.box_rpb_embed_y(dy)
    rpb = (ey.unsqueeze(3) + ex.unsqueeze(2)).flatten(2, 3)
    rpb = rpb.permute(0, 3, 1, 2).contiguous()
    expected = torch.nn.functional.pad(rpb, (0, 0, 1, 0))

    got = _fast_rpb_matrix(
        torch, decoder, ref, (torch.tensor(height), torch.tensor(width)),
        box_cxcywh_to_xyxy,
    )
    assert got.shape == (batch, 4, queries + 1, height * width)
    assert torch.equal(got, expected)


def test_postprocess_batched_lowres_bbox_crop_matches_full_masks():
    torch = pytest.importorskip("torch")
    torch.manual_seed(3)
    engine = Sam3Engine("x")
    engine._torch = torch
    engine.device = "cuda"  # simulated GPU crop path (tensors stay on CPU)

    B, Q = 2, 12
    low_h, low_w = 6, 8
    h, w = 32, 40
    # Distinct boxes/scores so many queries survive per batch row (triggers
    # multiple upsample chunks and the batched low-res bbox path).
    boxes = torch.zeros(B, Q, 4)
    scores = torch.full((B, Q), 8.0)
    for b in range(B):
        for q in range(Q):
            cx = (q % 4 + 0.5) / 4.0
            cy = (q // 4 + 0.5) / 3.0
            boxes[b, q] = torch.tensor([cx, cy, 0.18, 0.22])
    mask_logits = torch.randn(B, Q, low_h, low_w)
    outputs = SimpleNamespace(
        pred_logits=scores,
        pred_boxes=boxes,
        pred_masks=mask_logits,
        presence_logits=None,
    )
    targets = [(h, w), (h, w)]

    engine.params["crop_masks"] = False
    full = engine._postprocess(outputs, targets, 0.1, 50, 0.7)
    ref_masks = [
        [det.mask.copy() for det in per] for per in full
    ]
    assert all(len(per) >= 8 for per in ref_masks)

    def fake_gpu_crop(_self, entries):
        out = []
        for t, bbox in entries:
            if t is None:
                out.append((np.zeros((0, 0), bool), bbox))
            else:
                out.append((t.detach().bool().cpu().numpy().copy(), bbox))
        return out

    engine._cropped_gpu_masks_to_cpu = fake_gpu_crop.__get__(
        engine, Sam3Engine
    )
    engine.params["crop_masks"] = True
    cropped = engine._postprocess(outputs, targets, 0.1, 50, 0.7)
    for b, per in enumerate(cropped):
        assert len(per) == len(ref_masks[b])
        for det, ref in zip(per, ref_masks[b]):
            assert det.mask_bbox is not None
            x0, y0, x1, y1 = det.mask_bbox
            rebuilt = np.zeros((h, w), bool)
            rebuilt[y0:y1, x0:x1] = det.mask
            assert np.array_equal(rebuilt, ref)

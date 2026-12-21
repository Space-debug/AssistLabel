"""Regression tests for the v2.5 SAM3 GPU-sync elimination helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from assistlabel.engines.sam3 import (
    Sam3Engine,
    _flatten_detr_features,
    _install_cached_coords,
    _install_fast_cross_mask,
)


def test_sam3_fast_cross_mask_matches_transformers():
    torch = pytest.importorskip("torch")
    modeling_sam3 = pytest.importorskip(
        "transformers.models.sam3.modeling_sam3"
    )
    try:
        from transformers import Sam3Config
    except ImportError:  # pragma: no cover - transformers version dependent
        pytest.skip("transformers doesn't expose Sam3Config")

    config = Sam3Config()
    config._attn_implementation = "sdpa"
    orig = modeling_sam3.create_bidirectional_mask
    module = SimpleNamespace(create_bidirectional_mask=orig)
    fast = _install_fast_cross_mask(torch, module)
    assert fast is not orig and module.create_bidirectional_mask is fast
    assert _install_fast_cross_mask(torch, module) is fast

    batch, q_len, kv_len, hidden = 3, 7, 5, 8
    mask_int = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ], dtype=torch.long)
    embeds = torch.randn(batch, q_len, hidden)
    encoded = torch.randn(batch, kv_len, hidden)

    expected = orig(
        config=config, inputs_embeds=embeds, attention_mask=mask_int,
        encoder_hidden_states=encoded,
    )
    got = fast(
        config=config, inputs_embeds=embeds, attention_mask=mask_int,
        encoder_hidden_states=encoded,
    )
    assert torch.equal(got, expected)
    assert got.shape == (batch, 1, q_len, kv_len)
    assert got.dtype == torch.bool

    # Self-attention form (no encoder_hidden_states) with a bool mask.
    mask_bool = mask_int.bool()
    embeds_kv = torch.randn(batch, kv_len, hidden)
    expected_self = orig(
        config=config, inputs_embeds=embeds_kv, attention_mask=mask_bool
    )
    got_self = fast(
        config=config, inputs_embeds=embeds_kv, attention_mask=mask_bool
    )
    assert torch.equal(got_self, expected_self)

    # All-valid CPU masks keep upstream's None (no mask needed) result.
    all_valid = torch.ones(batch, kv_len, dtype=torch.long)
    assert orig(
        config=config, inputs_embeds=embeds, attention_mask=all_valid,
        encoder_hidden_states=encoded,
    ) is None
    assert fast(
        config=config, inputs_embeds=embeds, attention_mask=all_valid,
        encoder_hidden_states=encoded,
    ) is None

    # Already-4D masks and non-SDPA configs fall back to the original helper.
    mask_4d = torch.ones(batch, 1, q_len, kv_len, dtype=torch.bool)
    got_4d = fast(
        config=config, inputs_embeds=embeds, attention_mask=mask_4d,
        encoder_hidden_states=encoded,
    )
    assert got_4d is mask_4d

    eager_cfg = Sam3Config()
    eager_cfg._attn_implementation = "eager"
    got_eager = fast(
        config=eager_cfg, inputs_embeds=embeds, attention_mask=mask_int,
        encoder_hidden_states=encoded,
    )
    expected_eager = orig(
        config=eager_cfg, inputs_embeds=embeds, attention_mask=mask_int,
        encoder_hidden_states=encoded,
    )
    assert torch.equal(got_eager, expected_eager)

    # A missing module function is handled gracefully (falls back upstream).
    assert _install_fast_cross_mask(torch, SimpleNamespace()) is None


def test_sam3_flatten_detr_features_caches_spatial_shapes():
    torch = pytest.importorskip("torch")
    encoder = SimpleNamespace()
    feats = [torch.randn(2, 4, 3, 5), torch.randn(2, 4, 2, 2)]
    pos = [torch.randn(2, 4, 3, 5), torch.randn(2, 4, 2, 2)]

    flat, pos_flat, shapes = _flatten_detr_features(
        torch, encoder, feats, pos
    )
    assert torch.equal(
        flat, torch.cat([f.flatten(2).transpose(1, 2) for f in feats], dim=1)
    )
    assert torch.equal(
        pos_flat, torch.cat([p.flatten(2).transpose(1, 2) for p in pos], dim=1)
    )
    assert shapes.tolist() == [[3, 5], [2, 2]]
    assert shapes.dtype == torch.long

    flat2, _pos2, shapes2 = _flatten_detr_features(
        torch, encoder, feats, pos
    )
    assert torch.equal(flat2, flat)
    assert shapes2 is shapes  # cached device tensor, no repeated H2D copy

    # Single-level input avoids the upstream single-item torch.cat copy and
    # uses its own cached shape tensor.
    flat3, _pos3, shapes3 = _flatten_detr_features(
        torch, encoder, [feats[1]], [pos[1]]
    )
    assert torch.equal(flat3, feats[1].flatten(2).transpose(1, 2))
    assert shapes3 is not shapes
    assert shapes3.tolist() == [[2, 2]]
    assert len(encoder._assistlabel_spatial_shapes) == 2


def test_sam3_cached_coords_reuses_views_and_falls_back():
    torch = pytest.importorskip("torch")

    class _Decoder:
        def __init__(self):
            self.calls = 0

        def _get_coords(self, height, width, dtype, device):
            self.calls += 1
            coords_h = torch.arange(0, height, device=device, dtype=dtype) / height
            coords_w = torch.arange(0, width, device=device, dtype=dtype) / width
            return coords_h, coords_w

        def _get_rpb_matrix(self, boxes, spatial_shape):
            return None

    decoder = _Decoder()
    assert _install_cached_coords(torch, decoder) is True
    assert _install_cached_coords(torch, decoder) is False

    base = torch.tensor([[4, 5]], dtype=torch.long)
    first = decoder._get_coords(
        base[0, 0], base[0, 1], torch.float32, "cpu"
    )
    second = decoder._get_coords(
        base[0, 0], base[0, 1], torch.float32, "cpu"
    )
    assert decoder.calls == 0  # computed directly, cached across view objects
    assert first[0] is second[0] and first[1] is second[1]
    assert first[0].tolist() == pytest.approx([0.0, 0.25, 0.5, 0.75])
    assert first[1].tolist() == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])

    other = torch.tensor([[3, 6]], dtype=torch.long)
    third = decoder._get_coords(
        other[0, 0], other[0, 1], torch.float32, "cpu"
    )
    assert decoder.calls == 0
    assert third[0].shape == (3,) and third[1].shape == (6,)

    # Python-int callers (not 0-d tensors) fall back to the original method.
    fallback = decoder._get_coords(2, 3, torch.float32, "cpu")
    assert decoder.calls == 1
    assert fallback[0].shape == (2,) and fallback[1].shape == (3,)

    assert _install_cached_coords(torch, None) is False
    assert _install_cached_coords(torch, SimpleNamespace()) is False
    assert Sam3Engine("x")._install_fast_mask_decoder() is False

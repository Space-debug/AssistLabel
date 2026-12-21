"""Runtime environment defaults applied before torch initializes CUDA."""

import os
import types

from assistlabel.core.engine import weight_dtype
from assistlabel.runner import quiet_progress


def test_quiet_progress_enables_expandable_segments(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    quiet_progress()
    if os.name == "nt":
        # the Windows CUDA allocator does not support it; don't provoke a warning
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    else:
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_quiet_progress_respects_user_override(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    quiet_progress()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"


def test_weight_dtype_uses_bf16_on_cuda_only():
    fake_torch = types.SimpleNamespace(bfloat16="bf16", float32="fp32")
    assert weight_dtype(fake_torch, "cuda", True) == "bf16"
    assert weight_dtype(fake_torch, "cuda", False) == "fp32"
    assert weight_dtype(fake_torch, "cpu", True) == "fp32"


def test_sam3_repeat_vision_only_repeats_encoder_level():
    import types

    from assistlabel.engines.sam3 import Sam3Engine

    class _FakeLevel:
        def __init__(self, n):
            self.n = n

        def repeat_interleave(self, count, dim=0):
            return _FakeLevel(self.n * count)

    engine = Sam3Engine()
    vision = types.SimpleNamespace(
        fpn_hidden_states=[_FakeLevel(1) for _ in range(4)],
        fpn_position_encoding=[_FakeLevel(1) for _ in range(4)],
    )
    engine._fast_vision_repeat = True
    out = engine._repeat_vision(vision, 5)
    assert [x.n for x in out.fpn_hidden_states] == [1, 1, 5, 1]
    assert [x.n for x in out.fpn_position_encoding] == [1, 1, 5, 1]
    engine._fast_vision_repeat = False
    out2 = engine._repeat_vision(vision, 5)
    assert [x.n for x in out2.fpn_hidden_states] == [5, 5, 5, 5]


def test_sam3_fast_install_falls_back_on_unexpected_model():
    import types

    from assistlabel.engines.sam3 import Sam3Engine

    engine = Sam3Engine()
    engine._model = types.SimpleNamespace()
    engine._torch = None
    assert engine._install_fast_mask_decoder() is False


def test_compile_env_flag(monkeypatch):
    from assistlabel.engines.sam3 import _compile_enabled

    monkeypatch.delenv("ASSISTLABEL_COMPILE", raising=False)
    assert _compile_enabled() is False
    for value in ("1", "true", "yes", "on"):
        monkeypatch.setenv("ASSISTLABEL_COMPILE", value)
        assert _compile_enabled() is True
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv("ASSISTLABEL_COMPILE", value)
        assert _compile_enabled() is False


def test_stream_overlap_env_flag(monkeypatch):
    from assistlabel.engines.sam3 import _stream_overlap_enabled

    monkeypatch.delenv("ASSISTLABEL_STREAM_OVERLAP", raising=False)
    assert _stream_overlap_enabled() is False
    for value in ("1", "true", "yes", "on"):
        monkeypatch.setenv("ASSISTLABEL_STREAM_OVERLAP", value)
        assert _stream_overlap_enabled() is True
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv("ASSISTLABEL_STREAM_OVERLAP", value)
        assert _stream_overlap_enabled() is False


def test_da3_cudnn_benchmark_opt_in(monkeypatch):
    from assistlabel.engines.depth_anything3 import (
        _compile_enabled,
        _cudnn_benchmark_enabled,
    )

    monkeypatch.delenv("ASSISTLABEL_CUDNN_BENCHMARK", raising=False)
    assert _cudnn_benchmark_enabled() is False
    for value in ("1", "true", "yes", "on"):
        monkeypatch.setenv("ASSISTLABEL_CUDNN_BENCHMARK", value)
        assert _cudnn_benchmark_enabled() is True
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv("ASSISTLABEL_CUDNN_BENCHMARK", value)
        assert _cudnn_benchmark_enabled() is False
    monkeypatch.setenv("ASSISTLABEL_COMPILE", "1")
    assert _compile_enabled() is True


def test_shape_bucket_compile_only_compiles_first_shape():
    import types

    from assistlabel.engines.sam3 import _ShapeBucketCompiledModel

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    class _FakeModel:
        def __init__(self):
            self.calls = []
            self.detr_encoder = "encoder-attr"

        def __call__(self, **kwargs):
            self.calls.append(kwargs["attention_mask"].shape)
            return "eager"

    compiled_calls = []

    def compile_fn(model, dynamic=False, mode="default"):
        assert dynamic is False

        def compiled(**kwargs):
            compiled_calls.append(kwargs["attention_mask"].shape)
            return "compiled"
        return compiled

    model = _FakeModel()
    wrapper = _ShapeBucketCompiledModel(model, compile_fn)
    assert wrapper.detr_encoder == "encoder-attr"

    def make_embeds(n):
        return types.SimpleNamespace(
            fpn_hidden_states=[_FakeTensor((n, 1))],
            fpn_position_encoding=[_FakeTensor((n, 1))],
        )

    text = types.SimpleNamespace(pooler_output=_FakeTensor((7, 2)))
    mask_a = _FakeTensor((7, 3))
    mask_b = _FakeTensor((5, 3))
    assert wrapper(vision_embeds=make_embeds(7), text_embeds=text, attention_mask=mask_a) == "compiled"
    assert wrapper(vision_embeds=make_embeds(7), text_embeds=text, attention_mask=mask_a) == "compiled"
    assert len(compiled_calls) == 2 and model.calls == []
    # different shape goes to eager without triggering another compile
    assert wrapper(vision_embeds=make_embeds(5), text_embeds=text, attention_mask=mask_b) == "eager"
    assert len(compiled_calls) == 2 and len(model.calls) == 1

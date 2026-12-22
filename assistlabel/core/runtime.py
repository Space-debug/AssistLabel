"""Process-wide runtime environment setup (kept dependency-light for CLI)."""

from __future__ import annotations

import os


def quiet_progress() -> None:
    """Silence third-party noise (tqdm/hub bars, info-level chatter) so the
    run output only shows AssistLabel's own progress."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")  # DA3 官方包自身的 INFO 噪音
    # reduce allocator fragmentation from the large per-image mask tensors; must
    # be set before torch initializes CUDA (quiet_progress runs from the CLI
    # callback). Not supported by the Windows allocator (torch warns), so only
    # enable it where it works. Users can override via their own env var.
    if os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()  # 压掉 transformers 弃用/信息级提示
    except Exception:  # noqa: BLE001 — transformers optional in some paths
        pass

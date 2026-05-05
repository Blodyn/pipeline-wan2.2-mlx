"""Self-contained Wan2.2 pipeline (MLX, Apple Silicon).

This package bundles every component needed to run Wan2.1 / Wan2.2 video
generation on Apple Silicon via MLX. It is the result of extracting the
``mlx_video.models.wan_2`` module from the original mlx-video repo and
inlining its few external dependencies (``BaseModelConfig`` from ltx_2,
the generic VAE tiling utilities, and the ``mlx_video.lora`` package).

The intended public entry point of the wider pipeline is the top-level
``orchestrator.py`` module sitting next to this package — it exposes
``run_generate``, ``run_convert``, ``run_quantize`` and friends.
"""

from .config import WanModelConfig
from .wan_2 import WanModel

__all__ = [
    "WanModel",
    "WanModelConfig",
]

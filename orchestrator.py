"""Wan2.2 pipeline orchestrator.

Single public entry point of the Wan2.2 pipeline. Replaces the original
mlx-video CLIs (``mlx_video.models.wan_2.generate`` and
``mlx_video.models.wan_2.convert``) with a clean Python API that other
projects can simply import.

Every functional capability is exposed as a ``run_*`` function::

    from orchestrator import run_generate, run_convert, run_quantize

    # Text-to-video
    run_generate(
        model_dir="./Wan2.2-T2V-A14B-MLX",
        prompt="a cat surfing on a wave",
        output_path="cat.mp4",
    )

    # Image-to-video (same function, just pass `image=`)
    run_generate(
        model_dir="./Wan2.2-I2V-A14B-MLX",
        prompt="the man starts walking forward",
        image="./portrait.png",
        output_path="walking.mp4",
    )

    # Checkpoint conversion (PyTorch → MLX)
    run_convert(
        checkpoint_dir="./Wan2.2-T2V-A14B",
        output_dir="./Wan2.2-T2V-A14B-MLX",
    )

    # Quantization of an already-converted MLX model
    run_quantize(
        checkpoint_dir="./Wan2.2-T2V-A14B-MLX",
        output_dir="./Wan2.2-T2V-A14B-MLX-Q4",
        bits=4,
    )

The module also exposes a few convenience wrappers (``run_t2v``,
``run_i2v``) and re-exports the lower-level building blocks
(``WanModel``, ``WanModelConfig``, ``run_load_*`` weight loaders) for
projects that need to assemble the pipeline themselves.

Drop ``orchestrator.py`` and the ``wan2_2/`` folder side-by-side anywhere
in your project; the imports below resolve in two ways so it works whether
``orchestrator`` is imported as a top-level module or from inside a
package.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Dual-mode imports: try relative (when this file lives inside a package)
# first, then fall back to absolute (when it sits at the project root and
# ``wan2_2`` is importable as a top-level package).
# ---------------------------------------------------------------------------
try:
    from .wan2_2.config import BaseModelConfig, WanModelConfig
    from .wan2_2.wan_2 import WanModel
    from .wan2_2 import convert as _convert_mod
    from .wan2_2 import generate as _generate_mod
    from .wan2_2 import utils as _utils_mod
    from .wan2_2 import postprocess as _postprocess_mod
    from .wan2_2 import i2v_utils as _i2v_utils_mod
except ImportError:  # not running as a package — use absolute imports
    from wan2_2.config import BaseModelConfig, WanModelConfig
    from wan2_2.wan_2 import WanModel
    from wan2_2 import convert as _convert_mod
    from wan2_2 import generate as _generate_mod
    from wan2_2 import utils as _utils_mod
    from wan2_2 import postprocess as _postprocess_mod
    from wan2_2 import i2v_utils as _i2v_utils_mod


__all__ = [
    # Core run_* functionalities
    "run_generate",
    "run_t2v",
    "run_i2v",
    "run_convert",
    "run_quantize",
    # Building-block run_* helpers
    "run_load_t5_encoder",
    "run_load_vae_decoder",
    "run_load_vae_encoder",
    "run_load_wan_model",
    "run_encode_text",
    "run_save_video",
    "run_preprocess_image",
    # Config helpers
    "run_default_config",
    "run_config_t2v_14b",
    "run_config_i2v_14b",
    "run_config_ti2v_5b",
    "run_config_wan21_t2v_14b",
    "run_config_wan21_t2v_1_3b",
    # Re-exported classes
    "WanModel",
    "WanModelConfig",
    "BaseModelConfig",
]


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

LoraSpec = List[Tuple[str, float]]
"""A list of ``(lora_path, strength)`` pairs."""


# ===========================================================================
# Core run_* functionalities
# ===========================================================================


def run_generate(
    model_dir: Union[str, Path],
    prompt: str,
    *,
    negative_prompt: Optional[str] = None,
    image: Optional[Union[str, Path]] = None,
    width: int = 1280,
    height: int = 704,
    num_frames: int = 81,
    steps: Optional[int] = None,
    guide_scale: Union[float, str, Tuple[float, float], None] = None,
    shift: Optional[float] = None,
    seed: int = -1,
    output_path: Union[str, Path] = "output.mp4",
    scheduler: str = "unipc",
    loras: Optional[LoraSpec] = None,
    loras_high: Optional[LoraSpec] = None,
    loras_low: Optional[LoraSpec] = None,
    tiling: str = "auto",
    no_compile: bool = False,
    trim_first_frames: int = 0,
    debug_latents: bool = False,
) -> str:
    """Run end-to-end Wan video generation (T2V or I2V).

    This is the main entry point of the pipeline. Pass ``image=None`` for
    text-to-video, or a path to an image for image-to-video. The function
    handles dual-model (Wan2.2 14B) and single-model (Wan2.1 / Wan2.2 5B)
    pipelines automatically based on the model directory contents.

    Args:
        model_dir: Path to the converted MLX model directory (the output
            of ``run_convert``). May contain either ``model.safetensors``
            (single-model) or ``low_noise_model.safetensors`` +
            ``high_noise_model.safetensors`` (Wan2.2 dual-model).
        prompt: Positive text prompt.
        negative_prompt: Negative prompt for CFG. ``None`` (default) uses
            the model config's default Chinese negative prompt; pass
            an empty string to disable.
        image: Optional path to an input image for I2V mode. ``None``
            (default) means T2V.
        width: Video width in pixels (must be divisible by patch×stride).
        height: Video height in pixels (must be divisible by patch×stride).
        num_frames: Number of frames to generate. Must satisfy ``(N-1) % 4 == 0``.
        steps: Number of diffusion steps. ``None`` uses the config default.
        guide_scale: Classifier-free-guidance scale. Either a single float,
            a ``(low, high)`` tuple for dual-model, or ``"low,high"`` string.
            ``None`` uses the config default.
        shift: Noise schedule shift. ``None`` uses the config default.
        seed: Random seed; ``-1`` picks a random one.
        output_path: Where to save the generated MP4.
        scheduler: Diffusion solver — ``"euler"``, ``"dpm++"``, or ``"unipc"``
            (default).
        loras: Optional list of ``(path, strength)`` tuples applied to all
            transformer models.
        loras_high: Optional LoRAs applied only to the high-noise model
            (dual-model only).
        loras_low: Optional LoRAs applied only to the low-noise model
            (dual-model only).
        tiling: VAE tiling mode — one of ``"auto"`` (default), ``"none"``,
            ``"default"``, ``"aggressive"``, ``"conservative"``,
            ``"spatial"``, ``"temporal"``.
        no_compile: If ``True``, disables ``mx.compile`` on the transformer
            (useful for debugging).
        trim_first_frames: Number of extra temporal latent positions to
            generate and discard from the start. Each unit = 4 pixel frames.
            Use ``1`` to fix first-frame artifacts on 14B models.
        debug_latents: If ``True``, prints per-temporal-position latent
            statistics after denoising (diagnostic).

    Returns:
        The output_path of the generated video as a string.
    """
    _generate_mod.generate_video(
        model_dir=str(model_dir),
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=str(image) if image is not None else None,
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        guide_scale=guide_scale,
        shift=shift,
        seed=seed,
        output_path=str(output_path),
        scheduler=scheduler,
        loras=loras,
        loras_high=loras_high,
        loras_low=loras_low,
        tiling=tiling,
        no_compile=no_compile,
        trim_first_frames=trim_first_frames,
        debug_latents=debug_latents,
    )
    return str(output_path)


def run_t2v(
    model_dir: Union[str, Path],
    prompt: str,
    *,
    output_path: Union[str, Path] = "output.mp4",
    **kwargs,
) -> str:
    """Convenience wrapper: text-to-video generation.

    Equivalent to ``run_generate(..., image=None)``. Any other keyword
    argument accepted by :func:`run_generate` may be passed through.
    """
    if "image" in kwargs:
        raise TypeError(
            "run_t2v does not accept `image`; use run_i2v or run_generate instead."
        )
    return run_generate(
        model_dir=model_dir,
        prompt=prompt,
        image=None,
        output_path=output_path,
        **kwargs,
    )


def run_i2v(
    model_dir: Union[str, Path],
    prompt: str,
    image: Union[str, Path],
    *,
    output_path: Union[str, Path] = "output.mp4",
    **kwargs,
) -> str:
    """Convenience wrapper: image-to-video generation.

    Equivalent to ``run_generate(..., image=<image>)``. Any other keyword
    argument accepted by :func:`run_generate` may be passed through.
    """
    if "image" in kwargs:
        raise TypeError("`image` is already a positional argument of run_i2v.")
    return run_generate(
        model_dir=model_dir,
        prompt=prompt,
        image=image,
        output_path=output_path,
        **kwargs,
    )


def run_convert(
    checkpoint_dir: Union[str, Path],
    output_dir: Union[str, Path] = "wan_mlx_model",
    *,
    dtype: str = "bfloat16",
    model_version: str = "auto",
    quantize: bool = False,
    bits: int = 4,
    group_size: int = 64,
) -> str:
    """Convert a Wan2.1 / Wan2.2 PyTorch checkpoint into MLX format.

    Auto-detects whether the source is a single-model (Wan2.1 / Wan2.2 5B)
    or dual-model (Wan2.2 14B) checkpoint based on its directory layout.

    Args:
        checkpoint_dir: Path to the source PyTorch checkpoint directory.
        output_dir: Where to write the converted MLX model.
        dtype: Target dtype — ``"float16"``, ``"float32"``, or
            ``"bfloat16"`` (default).
        model_version: ``"2.1"``, ``"2.2"``, or ``"auto"`` (default).
        quantize: If ``True``, also quantize the transformer weights after
            conversion.
        bits: Quantization bits (4 or 8). Only used when ``quantize=True``.
        group_size: Quantization group size (32, 64, or 128).

    Returns:
        The output directory path as a string.
    """
    _convert_mod.convert_wan_checkpoint(
        str(checkpoint_dir),
        str(output_dir),
        dtype,
        model_version,
        quantize=quantize,
        bits=bits,
        group_size=group_size,
    )
    return str(output_dir)


def run_quantize(
    checkpoint_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    bits: int = 4,
    group_size: int = 64,
) -> str:
    """Quantize an already-converted MLX checkpoint.

    Skips the PyTorch-to-MLX conversion step and only re-encodes the
    transformer weights at the requested precision.

    Args:
        checkpoint_dir: Path to a Wan MLX checkpoint (the output of a
            previous :func:`run_convert` call).
        output_dir: Where to write the quantized model.
        bits: Quantization bits (4 or 8).
        group_size: Quantization group size (32, 64, or 128).

    Returns:
        The output directory path as a string.
    """
    _convert_mod.quantize_mlx_model(
        str(checkpoint_dir),
        str(output_dir),
        bits=bits,
        group_size=group_size,
    )
    return str(output_dir)


# ===========================================================================
# Building-block run_* helpers (lower-level pieces of the pipeline)
# ===========================================================================


def run_load_wan_model(
    model_path: Union[str, Path],
    config: WanModelConfig,
    *,
    quantization: Optional[dict] = None,
    loras: Optional[LoraSpec] = None,
):
    """Load a single Wan transformer weight file into a ``WanModel``.

    Useful when you want to compose the pipeline yourself rather than going
    through :func:`run_generate`.

    Args:
        model_path: Path to the safetensors file.
        config: WanModelConfig describing the architecture.
        quantization: Optional dict ``{"bits": int, "group_size": int}``.
        loras: Optional list of ``(path, strength)`` tuples to apply.

    Returns:
        A loaded :class:`WanModel` ready for inference.
    """
    return _utils_mod.load_wan_model(
        Path(model_path),
        config,
        quantization=quantization,
        loras=loras,
    )


def run_load_t5_encoder(model_path: Union[str, Path], config: WanModelConfig):
    """Load the T5 (umT5-XXL) text encoder used by Wan.

    Args:
        model_path: Path to ``t5_encoder.safetensors``.
        config: WanModelConfig (used to size the encoder).

    Returns:
        A loaded T5Encoder ready for tokenisation + encoding.
    """
    return _utils_mod.load_t5_encoder(Path(model_path), config)


def run_load_vae_decoder(
    model_path: Union[str, Path],
    config: Optional[WanModelConfig] = None,
):
    """Load the Wan VAE decoder.

    Picks the Wan2.2 VAE (z=48) when ``config.vae_z_dim == 48``, otherwise
    the Wan2.1 VAE (z=16). Encoder weights are skipped via ``strict=False``.
    """
    return _utils_mod.load_vae_decoder(Path(model_path), config)


def run_load_vae_encoder(
    model_path: Union[str, Path],
    config: Optional[WanModelConfig] = None,
):
    """Load the Wan VAE encoder (used by I2V to encode the input image)."""
    return _utils_mod.load_vae_encoder(Path(model_path), config)


def run_encode_text(encoder, tokenizer, prompt: str, text_len: int = 512):
    """Encode a text prompt with a Wan T5 encoder.

    Args:
        encoder: T5Encoder instance returned by :func:`run_load_t5_encoder`.
        tokenizer: HuggingFace tokenizer (typically
            ``AutoTokenizer.from_pretrained("google/umt5-xxl")``).
        prompt: Text prompt.
        text_len: Maximum number of tokens (default 512).

    Returns:
        Embedding tensor of shape ``(L, dim)`` (padding stripped).
    """
    return _utils_mod.encode_text(encoder, tokenizer, prompt, text_len)


def run_save_video(frames, output_path: Union[str, Path], fps: int = 16) -> str:
    """Save a stack of RGB frames to an MP4 file.

    Args:
        frames: ``numpy.ndarray`` of shape ``(T, H, W, 3)``, dtype ``uint8``.
        output_path: Destination ``.mp4`` path.
        fps: Frames per second.

    Returns:
        The output_path as a string.
    """
    _postprocess_mod.save_video(frames, str(output_path), fps=fps)
    return str(output_path)


def run_preprocess_image(image_path: Union[str, Path], width: int, height: int):
    """Preprocess an image for I2V conditioning.

    Resizes (covering), center-crops, and normalises to ``[-1, 1]``.
    Returns an MLX array of shape ``[1, 1, H, W, 3]`` (channels-last).
    """
    return _i2v_utils_mod.preprocess_image(str(image_path), width, height)


# ===========================================================================
# Config factory helpers
# ===========================================================================


def run_default_config() -> WanModelConfig:
    """Return the default :class:`WanModelConfig` (Wan2.2 T2V 14B)."""
    return WanModelConfig()


def run_config_t2v_14b() -> WanModelConfig:
    """Wan2.2 T2V 14B config (dual model)."""
    return WanModelConfig.wan22_t2v_14b()


def run_config_i2v_14b() -> WanModelConfig:
    """Wan2.2 I2V 14B config (dual model, image-to-video)."""
    return WanModelConfig.wan22_i2v_14b()


def run_config_ti2v_5b() -> WanModelConfig:
    """Wan2.2 TI2V 5B config (single model, text+image-to-video)."""
    return WanModelConfig.wan22_ti2v_5b()


def run_config_wan21_t2v_14b() -> WanModelConfig:
    """Wan2.1 T2V 14B config (single model)."""
    return WanModelConfig.wan21_t2v_14b()


def run_config_wan21_t2v_1_3b() -> WanModelConfig:
    """Wan2.1 T2V 1.3B config (single model, smaller)."""
    return WanModelConfig.wan21_t2v_1_3b()

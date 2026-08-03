"""Image-generation backend adapters.

Sparsify's memory story for diffusion models is different from the LLM
expert pager: dense DiTs fire every weight on every denoising step, so
per-step weight paging can only thrash. The wins here are (1) 4-bit
quantization at load and (2) stage residency — text encoder, DiT and VAE
never run concurrently, so peak memory is the largest stage, not the sum.

Engines:
  mflux        — FLUX family on MLX (Apple Silicon). Wired end-to-end.
  diffusers    — Wan / SDXL / Qwen-Image / HunyuanVideo / LTX. Cataloged,
                 not wired yet (see docs/community_issues.md).
  diffusionkit — SD 3.5 on MLX. Cataloged, not wired yet.
  transformers — autoregressive image gen (Janus). Cataloged, not wired yet.

Honesty note: engines that are not wired raise a clear error saying so —
never a partially-working fallback.
"""
from __future__ import annotations

import io
import platform
import time
from pathlib import Path
from typing import Any

from sparsify.backends.base import ImageGenerationResult


class ImageEngineNotWired(RuntimeError):
    """Model is cataloged but its generation engine isn't implemented yet."""


class MFluxImageBackend:
    """FLUX image generation on Apple Silicon via mflux (MLX).

    Loads with 4-bit quantization by default so FLUX.1-schnell (33.7 GB
    bf16 on disk) generates in roughly 9 GB of unified memory. The model
    stays resident between calls; unload_model() frees it.
    """

    def __init__(self) -> None:
        self._flux: Any = None
        self._model_tag: str = ""
        self._quantize: int = 4

    @property
    def name(self) -> str:
        return "mflux"

    def is_available(self) -> bool:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return False
        try:
            import mlx.core as mx  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _import_mflux():
        try:
            from mflux import Config, Flux1, ModelConfig
            return Config, Flux1, ModelConfig
        except ImportError as exc:
            raise RuntimeError(
                "Image generation needs mflux, which isn't installed.\n"
                "  Install it with:  pip install 'sparsify[image]'  "
                "(or: pip install mflux)"
            ) from exc

    def load_model(self, model_tag: str, local_path: Path | None = None,
                   quantize: int = 4) -> None:
        """Load a FLUX variant ('flux:schnell' or 'flux:dev').

        Uses the Sparsify-pulled weights at *local_path* when present;
        otherwise mflux fetches from HuggingFace (FLUX repos are gated —
        the error from HF names the license page to visit).
        """
        if self._flux is not None and self._model_tag == model_tag \
                and self._quantize == quantize:
            return
        Config, Flux1, ModelConfig = self._import_mflux()

        variant = "dev" if "dev" in model_tag.lower() else "schnell"
        model_config = (ModelConfig.dev() if variant == "dev"
                        else ModelConfig.schnell())
        kwargs: dict[str, Any] = {"model_config": model_config,
                                  "quantize": quantize}
        if local_path is not None and Path(local_path).exists():
            kwargs["local_path"] = str(local_path)
        self.unload_model()
        self._flux = Flux1(**kwargs)
        self._model_tag = model_tag
        self._quantize = quantize

    def generate_image(self, prompt: str, width: int = 1024,
                       height: int = 1024, steps: int | None = None,
                       seed: int = 42, **kwargs: Any) -> ImageGenerationResult:
        if self._flux is None:
            raise RuntimeError("No image model loaded — call load_model() first.")
        Config, _, _ = self._import_mflux()
        import mlx.core as mx

        # schnell is distilled for 2-4 steps; dev needs the full schedule
        if steps is None:
            steps = 4 if "schnell" in self._model_tag else 25

        mx.reset_peak_memory()
        start = time.perf_counter()
        generated = self._flux.generate_image(
            seed=seed,
            prompt=prompt,
            config=Config(num_inference_steps=steps, height=height,
                          width=width),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        peak = int(mx.get_peak_memory())

        buf = io.BytesIO()
        generated.image.save(buf, format="PNG")
        return ImageGenerationResult(
            image_bytes=buf.getvalue(),
            format="png",
            width=width,
            height=height,
            steps=steps,
            seed=seed,
            total_duration_ms=elapsed_ms,
            peak_memory_bytes=peak,
            metadata={"model": self._model_tag, "quantize": self._quantize},
        )

    def get_memory_usage(self) -> dict[str, int]:
        try:
            import mlx.core as mx
            return {"active": int(mx.get_active_memory()),
                    "peak": int(mx.get_peak_memory()),
                    "cache": int(mx.get_cache_memory())}
        except ImportError:
            return {}

    def unload_model(self) -> None:
        if self._flux is None:
            return
        self._flux = None
        self._model_tag = ""
        try:
            import mlx.core as mx
            mx.clear_cache()
        except ImportError:
            pass


# One resident image engine per process — image models are multi-GB, so
# keeping more than one loaded would defeat the memory story.
_current: MFluxImageBackend | None = None


def get_image_backend(engine: str) -> MFluxImageBackend:
    """Backend instance for *engine*, or a clear not-wired-yet error."""
    global _current
    if engine == "mflux":
        if _current is None:
            _current = MFluxImageBackend()
        return _current
    raise ImageEngineNotWired(
        f"The '{engine}' engine is cataloged but not wired into Sparsify yet. "
        f"FLUX models (engine 'mflux') work today: sparsify pull flux:schnell. "
        f"Contributions welcome — see docs/community_issues.md."
    )

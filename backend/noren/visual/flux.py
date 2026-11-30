"""
Local FLUX.1-schnell image generation (GGUF-quantized + CPU offload) for 16 GB GPUs.

FLUX.1-schnell is Apache-2.0 (commercial-friendly), 4-step, guidance-distilled
(no CFG / negative prompt). The transformer is loaded from a Q5 GGUF (~8 GB) and
the big T5 text-encoder is streamed from CPU via enable_model_cpu_offload().
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

GGUF_REPO = "city96/FLUX.1-schnell-gguf"
GGUF_FILE = "flux1-schnell-Q5_K_S.gguf"      # 8.26 GB, good balance for 16 GB VRAM
FLUX_REPO = "black-forest-labs/FLUX.1-schnell"  # ungated (Apache); provides T5/CLIP/VAE

_PIPE = None


def _get_pipe():
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    import torch
    from huggingface_hub import hf_hub_download
    from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig

    gguf_path = hf_hub_download(GGUF_REPO, GGUF_FILE)
    transformer = FluxTransformer2DModel.from_single_file(
        gguf_path,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
    )
    pipe = FluxPipeline.from_pretrained(FLUX_REPO, transformer=transformer, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()   # fits 16 GB: T5 streamed from CPU, transformer on GPU
    _PIPE = pipe
    return pipe


def unload() -> None:
    global _PIPE
    _PIPE = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def generate_image(prompt: str, width: int = 1024, height: int = 1024,
                   steps: int = 4, seed: int = -1, out_path: Optional[str] = None):
    import torch
    pipe = _get_pipe()
    gen = None if seed < 0 else torch.Generator("cpu").manual_seed(int(seed))
    img = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
               width=width, height=height, generator=gen).images[0]
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img

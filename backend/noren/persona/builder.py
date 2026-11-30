"""Turn a Persona + a per-song brief into an engine GenerationRequest."""

from __future__ import annotations

import random
from typing import Optional

from ..engines.base import GenerationRequest
from .models import Persona


def persona_to_request(
    persona: Persona,
    lyrics: str = "",
    title: str = "",
    duration_s: float = -1.0,
    bpm: Optional[int] = None,
    extra_style: str = "",
    emotion: str = "",
    seed: int = -1,
    num_variants: int = 1,
    instrumental: bool = False,
) -> GenerationRequest:
    g = persona.generation
    if bpm is None:
        bpm = random.randint(g.bpm_min, g.bpm_max) if g.bpm_max >= g.bpm_min else None
    caption = persona.base_caption(extra_style=extra_style, emotion=emotion or g.emotion)
    return GenerationRequest(
        caption=caption,
        lyrics=lyrics,
        instrumental=instrumental,
        vocal_language=g.language,
        bpm=bpm,
        duration_s=duration_s,
        inference_steps=g.inference_steps,
        guidance_scale=g.guidance_scale,
        seed=seed,
        num_variants=num_variants,
        extra={"persona_id": persona.id, "title": title, "sampler_mode": g.sampler,
               "dit_model": g.dit_model},
    )

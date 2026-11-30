"""Seed the preconfigured NØREN persona (spec §5, §16)."""

from __future__ import annotations

from .models import GenerationDefaults, Persona
from .store import PersonaStore

NOREN_VOICE_PROMPT = (
    "Original French male melodic rap singer, deep warm baritone voice, dark velvet "
    "timbre, rich chest resonance, slightly husky and breathy texture, intimate "
    "close-mic vocal presence, natural French pronunciation, emotionally vulnerable "
    "singing, gentle conversational rap, melancholic romantic delivery, subtle vocal "
    "imperfections, soft consonants, restrained vibrato, bittersweet melodic hooks, "
    "organic human performance, atmospheric piano, delicate guitar, minimal hip-hop "
    "percussion, late-night alternative R&B atmosphere"
)
NOREN_NEGATIVE = "No high-pitched vocals, no aggressive delivery, no robotic autotune."


def build_noren() -> Persona:
    return Persona(
        id="noren",
        name="NØREN",
        voice_description=NOREN_VOICE_PROMPT,
        style="French melodic rap, sad love songs, alternative R&B, nocturnal and cinematic",
        vocal_range="baritone (approx. E2–E4)",
        timbre="deep, warm, dark velvet, slightly raspy, intimate",
        negative_prompt=NOREN_NEGATIVE,
        interpretation_presets={
            "rap_intime": "gentle conversational rap, spoken-word feel on the verses",
            "refrain_melodique": "melodic sung chorus, bittersweet hooks, light head voice",
            "chant_profond": "deep sustained baritone singing, emotional and restrained",
        },
        generation=GenerationDefaults(
            # max-quality profile proven best on the RTX 5070 Ti: SFT > turbo on
            # NØREN voice-identity (0.967 vs 0.885), cleaner/more dynamic vocals.
            dit_model="acestep-v15-sft",
            lm_model="acestep-5Hz-lm-1.7B",
            language="fr",
            bpm_min=72,
            bpm_max=82,
            inference_steps=60,
            guidance_scale=7.0,
            sampler="heun",
            emotion="melancholic, vulnerable, intimate",
        ),
    )


def ensure_noren(store: PersonaStore | None = None) -> Persona:
    store = store or PersonaStore()
    if store.exists("noren"):
        return store.get("noren")
    return store.save(build_noren())

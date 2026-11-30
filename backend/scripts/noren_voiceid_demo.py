#!/usr/bin/env python3
"""
Prove the voice-identity consistency metric is DISCRIMINATIVE:
generate a contrasting (female, bright) voice, then show WavLM-on-isolated-vocals
separates NØREN from it, where the old MFCC-on-mix metric saturates.
"""

import glob
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.engines.base import GenerationRequest
from noren.lyrics.providers import OllamaProvider
from noren.persona import (
    persona_drift, timbre_similarity, voice_profile, voice_similarity,
)
from noren.persona.voice_embedding import unload as voiceid_unload


def main() -> None:
    settings.ensure_dirs()
    noren_dir = settings.tracks_dir / "persona_noren"
    noren_wavs = sorted(p for p in glob.glob(str(noren_dir / "*.wav")) if ".vocals." not in p)
    if len(noren_wavs) < 2:
        print("Need the persona demo outputs first (noren_persona_demo.py).")
        raise SystemExit(2)
    noren_a, noren_b = noren_wavs[0], noren_wavs[1]

    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()

    # 1. Generate a clearly DIFFERENT voice (female, bright pop) as a negative control
    contrast_dir = settings.tracks_dir / "contrast"
    engine = ACEStepEngine()
    req = GenerationRequest(
        caption="Bright energetic female pop vocal, high-pitched clear soprano, upbeat "
                "major-key synth pop, punchy drums, no rap. Joyful and shiny.",
        lyrics="[Verse]\nLe soleil se lève sur la ville\n[Chorus]\nOn danse jusqu'au matin\n",
        vocal_language="fr", bpm=124, duration_s=16.0, inference_steps=8,
        guidance_scale=1.0, seed=11,
    )
    req.extra["save_dir"] = str(contrast_dir)
    print("Generating contrasting (female/bright) control clip...")
    out = engine.generate(req)
    if not out.success:
        print("ERROR generating control:", out.error)
        raise SystemExit(4)
    contrast = out.audios[0].path
    print(f"  control: {contrast}")
    engine.unload()  # free VRAM for Demucs + WavLM

    print("\nIsolating vocals + computing WavLM x-vectors (this loads Demucs + WavLM)...")
    same = voice_similarity(noren_a, noren_b)
    diff = voice_similarity(noren_a, contrast)

    old_same = timbre_similarity(noren_a, noren_b)
    old_diff = timbre_similarity(noren_a, contrast)

    print("\n================ RESULTS ================")
    print(f"{'pair':<34}{'NEW voice-id (cos)':>20}{'OLD mfcc (0-1)':>18}")
    print(f"{'NØREN v1 vs NØREN v2 (same)':<34}{same['cosine']:>20}{old_same['score']:>18}")
    print(f"{'NØREN v1 vs female control (diff)':<34}{diff['cosine']:>20}{old_diff['score']:>18}")
    print("")
    print(f"same-identity verdict : {same['verdict']}")
    print(f"different verdict     : {diff['verdict']}")
    print(f"method: {same['method']}")

    # persona voice profile + drift of the control
    prof = voice_profile(noren_wavs)
    if prof is not None:
        d_noren = persona_drift(prof, noren_a)
        d_ctrl = persona_drift(prof, contrast)
        print("\nPersona voice profile (avg of NØREN tracks):")
        print(f"  NØREN track vs profile  : cos={d_noren['cosine']} within_identity={d_noren['within_identity']}")
        print(f"  control  vs profile     : cos={d_ctrl['cosine']} within_identity={d_ctrl['within_identity']}")

    delta_new = same["cosine"] - diff["cosine"]
    delta_old = old_same["score"] - old_diff["score"]
    print(f"\nDiscrimination gap (same - diff): NEW={delta_new:.3f}  vs  OLD={delta_old:.3f}")
    print("=> the new metric separates identities; the old one barely does." if delta_new > delta_old + 0.1
          else "=> inconclusive")
    voiceid_unload()


if __name__ == "__main__":
    main()

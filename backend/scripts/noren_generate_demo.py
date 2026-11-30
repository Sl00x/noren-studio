#!/usr/bin/env python3
"""
Phase 1 proof: drive a real generation THROUGH the NØREN engine layer
(ACEStepEngine), not the raw ACE-Step API. Short clip on purpose.
"""

import math
import os
import sys

import numpy as np
import soundfile as sf

# ACE-Step status strings contain emoji (✅); Windows consoles default to cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.engines.base import GenerationRequest


def qc(path: str) -> str:
    x, sr = sf.read(path, always_2d=True)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x**2)))
    dbfs = 20 * math.log10(rms) if rms > 0 else -999
    mono = x.mean(axis=1)
    silent = float(np.mean(np.abs(mono) < 10 ** (-60 / 20)))
    verdict = "REAL AUDIO" if (rms > 0.01 and silent < 0.9) else "SUSPECT/SILENT"
    return (
        f"{x.shape[0]/sr:.1f}s | {sr}Hz | {x.shape[1]}ch | "
        f"peak={peak:.3f} rms_dBFS={dbfs:.1f} silence={silent*100:.1f}% | {verdict}"
    )


def main() -> None:
    settings.ensure_dirs()
    engine = ACEStepEngine()

    caps = engine.capabilities()
    print("ENGINE:", engine.name, engine.model_version)
    print("CAPABILITIES:", {k: v for k, v in caps.as_dict().items() if k != "languages"})
    print("LANGS:", len(caps.languages), "| fr supported:", "fr" in caps.languages)
    print("LM backend:", engine.lm_backend, "| device:", engine.device)

    req = GenerationRequest(
        caption=(
            "French melancholic melodic rap, slow nocturnal ballad ~76 BPM. Deep warm "
            "baritone male voice, intimate, slightly raspy, half-rapped half-sung. Dark "
            "piano, atmospheric guitar, soft sub-bass, minimalist hip-hop drums. "
            "Cinematic, nostalgic, late-night Parisian, sad love song."
        ),
        lyrics=(
            "[Couplet]\n"
            "Il est trois heures, la ville a baissé la voix\n"
            "Je marche seul sur les quais, je parle encore à toi\n"
            "[Refrain]\n"
            "Même la nuit, même la nuit\n"
            "Je cherche ta lumière dans la pluie\n"
        ),
        vocal_language="fr",
        bpm=76,
        duration_s=24.0,  # short proof
        inference_steps=8,
        guidance_scale=1.0,
        seed=7,
    )

    print("\nGenerating via NØREN engine layer...")
    out = engine.generate(req)
    print("success:", out.success, "| status:", out.status_message)
    if not out.success:
        print("ERROR:", out.error)
        raise SystemExit(4)

    print("wall_s:", round(out.time_costs.get("wall_s", 0), 1))
    print("LM metadata:", out.lm_metadata)
    for a in out.audios:
        exists = os.path.exists(a.path)
        print(f"  -> {a.path}")
        print(f"     seed={a.seed} exists={exists}")
        if exists:
            print("     QC:", qc(a.path))


if __name__ == "__main__":
    main()

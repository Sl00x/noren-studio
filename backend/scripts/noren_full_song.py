#!/usr/bin/env python3
"""
End-to-end: take the generated French lyrics -> free the LLM's VRAM ->
generate the full "Même la nuit" song through the NØREN ACE-Step engine.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.engines.base import GenerationRequest
from noren.lyrics.providers import OllamaProvider

CAPTION = (
    "French melancholic melodic rap, slow nocturnal ballad at 76 BPM. Deep warm "
    "baritone male voice, intimate and slightly raspy, half-rapped on the verses and "
    "melodic sung chorus. Dark emotional piano, atmospheric electric guitar, soft deep "
    "sub-bass, minimalist hip-hop drums. Cinematic, nostalgic, late-night Parisian, "
    "reverb-drenched, sad love song."
)


def qc(path: str) -> str:
    x, sr = sf.read(path, always_2d=True)
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    dbfs = 20 * math.log10(rms) if rms > 0 else -999
    silent = float(np.mean(np.abs(x.mean(1)) < 10 ** (-60 / 20)))
    verdict = "REAL AUDIO" if (rms > 0.01 and silent < 0.9) else "SUSPECT"
    return f"{x.shape[0]/sr:.1f}s | {sr}Hz | {x.shape[1]}ch | peak={peak:.3f} rms_dBFS={dbfs:.1f} silence={silent*100:.1f}% | {verdict}"


def main() -> None:
    settings.ensure_dirs()
    lyr_path = settings.data_dir / "lyrics_meme_la_nuit.txt"
    if not lyr_path.exists():
        print("Run noren_lyrics_demo.py first to produce the lyrics.")
        raise SystemExit(2)
    lyrics = lyr_path.read_text(encoding="utf-8")
    print(f"Loaded lyrics ({len(lyrics.splitlines())} lines).")

    # Free the LLM's VRAM before loading the music model (single-GPU box)
    print("Releasing LLM VRAM (ollama keep_alive=0)...")
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()
    time.sleep(2)

    engine = ACEStepEngine()
    req = GenerationRequest(
        caption=CAPTION,
        lyrics=lyrics,
        vocal_language="fr",
        bpm=76,
        duration_s=180.0,
        inference_steps=8,
        guidance_scale=1.0,
        seed=76,
        audio_format="wav",
    )
    print("Generating full song via NØREN engine (duration 180s)...")
    t0 = time.time()
    out = engine.generate(req)
    print(f"wall: {time.time()-t0:.1f}s | success: {out.success}")
    if not out.success:
        print("ERROR:", out.error)
        raise SystemExit(4)
    print("LM metadata:", out.lm_metadata)
    for a in out.audios:
        dest = settings.tracks_dir / "Meme_la_nuit_full.wav"
        Path(a.path).replace(dest)
        print(f"  -> {dest}")
        print("     QC:", qc(str(dest)))


if __name__ == "__main__":
    main()

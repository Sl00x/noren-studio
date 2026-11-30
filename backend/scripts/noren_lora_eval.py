#!/usr/bin/env python3
"""LoRA step 3: evaluate the NØREN adapter — voice identity/consistency ON vs OFF."""

import glob
import sys
import time
from itertools import combinations
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.lyrics.providers import OllamaProvider
from noren.persona import ensure_noren, persona_to_request

ADAPTER = settings.data_dir / "lora" / "noren_adapter" / "final"
LYRICS = ("[Verse]\nIl est trois heures, la ville a baissé la voix\n"
          "Je marche seul sur les quais, je parle encore à toi\n"
          "[Chorus]\nMême la nuit, tu restes près de moi\n")
SEEDS = [101, 202, 303]


def gen_set(engine, persona, out_dir, tag):
    paths = []
    for s in SEEDS:
        req = persona_to_request(persona, lyrics=LYRICS, duration_s=24.0, bpm=76, seed=s)
        req.inference_steps = persona.generation.inference_steps
        req.guidance_scale = persona.generation.guidance_scale
        req.extra["sampler_mode"] = persona.generation.sampler
        req.extra["save_dir"] = str(out_dir)
        out = engine.generate(req)
        if out.success and out.audios:
            paths.append(out.audios[0].path)
            print(f"  [{tag}] seed {s} -> {Path(out.audios[0].path).name}")
    return paths


def main():
    if not (ADAPTER / "adapter_model.safetensors").exists():
        print("Adapter not found — run noren_lora_train.py first.")
        raise SystemExit(2)
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()
    persona = ensure_noren()

    engine = ACEStepEngine(dit_model=persona.generation.dit_model)
    print("Generating 3 takes WITHOUT LoRA...")
    off = gen_set(engine, persona, settings.tracks_dir / "lora_eval_off", "off")

    print(f"Loading LoRA adapter: {ADAPTER}")
    print("  ", engine.load_lora(str(ADAPTER), scale=1.0))
    print("LoRA active:", engine.lora_active())
    print("Generating 3 takes WITH LoRA...")
    on = gen_set(engine, persona, settings.tracks_dir / "lora_eval_on", "on")
    engine.unload()

    # ---- voice-identity scoring ----
    from noren.persona import voice_profile
    from noren.persona.voice_embedding import unload as vu, voice_embedding

    prof_tracks = []
    for d in ["persona_noren", "quality_sft"]:
        prof_tracks += [p for p in glob.glob(str(settings.tracks_dir / d / "*.wav")) if ".vocals." not in p]
    mem = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if mem.exists():
        prof_tracks.append(str(mem))
    profile = voice_profile(prof_tracks)

    def embs(paths):
        return [voice_embedding(p) for p in paths]

    def to_profile(es):
        return [float(np.dot(profile, e)) for e in es] if profile is not None else []

    def intra(es):
        return [float(np.dot(a, b)) for a, b in combinations(es, 2)]

    e_off, e_on = embs(off), embs(on)
    vu()

    p_off, p_on = to_profile(e_off), to_profile(e_on)
    i_off, i_on = intra(e_off), intra(e_on)

    def stat(x):
        return (round(float(np.mean(x)), 4), round(float(np.min(x)), 4), round(float(np.std(x)), 4)) if x else (0, 0, 0)

    print("\n==================== LoRA EVALUATION ====================")
    print(f"{'metric':<34}{'OFF':>20}{'ON':>20}")
    mo, lo, so = stat(p_off); mn, ln, sn = stat(p_on)
    print(f"{'voice-id vs NØREN profile mean':<34}{mo:>20}{mn:>20}")
    print(f"{'voice-id vs profile MIN (floor)':<34}{lo:>20}{ln:>20}")
    print(f"{'voice-id vs profile std':<34}{so:>20}{sn:>20}")
    print(f"{'intra-set self-consistency mean':<34}{round(np.mean(i_off),4) if i_off else 0:>20}"
          f"{round(np.mean(i_on),4) if i_on else 0:>20}")
    print("\nInterpretation:")
    print("  Higher floor + lower std + higher self-consistency with LoRA ON")
    print("  => the adapter stabilizes the NØREN identity across generations.")
    print("  (profile overlaps the LoRA's training family, so self-consistency is the")
    print("   less-circular signal.)")


if __name__ == "__main__":
    main()

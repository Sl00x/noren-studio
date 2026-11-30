#!/usr/bin/env python3
"""LoRA v2 eval: compare OFF vs v1 vs v2 adapters (5 takes each) on voice identity."""

import glob
import sys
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

V1 = settings.data_dir / "lora" / "noren_adapter" / "final"
V2 = settings.data_dir / "lora" / "noren_adapter_v2" / "final"
LYRICS = ("[Verse]\nIl est trois heures, la ville a baissé la voix\n"
          "Je marche seul sur les quais, je parle encore à toi\n"
          "[Chorus]\nMême la nuit, tu restes près de moi\n")
SEEDS = [11, 22, 33, 44, 55]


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
    print(f"  [{tag}] {len(paths)} takes")
    return paths


def main():
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()
    persona = ensure_noren()
    engine = ACEStepEngine(dit_model=persona.generation.dit_model)

    print("OFF...")
    off = gen_set(engine, persona, settings.tracks_dir / "lora2_off", "off")
    print(f"v1 load: {engine.load_lora(str(V1))}")
    v1 = gen_set(engine, persona, settings.tracks_dir / "lora2_v1", "v1")
    engine.unload_lora()
    print(f"v2 load: {engine.load_lora(str(V2))}")
    v2 = gen_set(engine, persona, settings.tracks_dir / "lora2_v2", "v2")
    engine.unload()

    from noren.persona import voice_profile
    from noren.persona.voice_embedding import unload as vu, voice_embedding

    # anchor profile INDEPENDENT of LoRA training data (persona + Meme la nuit)
    anchor = [p for p in glob.glob(str(settings.tracks_dir / "persona_noren" / "*.wav")) if ".vocals." not in p]
    mem = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if mem.exists():
        anchor.append(str(mem))
    profile = voice_profile(anchor)

    def score(paths):
        es = [voice_embedding(p) for p in paths]
        prof = [float(np.dot(profile, e)) for e in es] if profile is not None else []
        intra = [float(np.dot(a, b)) for a, b in combinations(es, 2)]
        return prof, intra

    p_off, i_off = score(off)
    p_v1, i_v1 = score(v1)
    p_v2, i_v2 = score(v2)
    vu()

    def row(name, prof, intra):
        m = f"{np.mean(prof):.4f}" if prof else "-"
        lo = f"{np.min(prof):.4f}" if prof else "-"
        sd = f"{np.std(prof):.4f}" if prof else "-"
        sc = f"{np.mean(intra):.4f}" if intra else "-"
        print(f"{name:<8}{m:>12}{lo:>12}{sd:>12}{sc:>16}")

    print("\n============== LoRA v1 vs v2 vs OFF (5 takes, anchor = persona+MèmeLaNuit) ==============")
    print(f"{'cond':<8}{'vid.mean':>12}{'vid.floor':>12}{'vid.std':>12}{'self-consist':>16}")
    row("OFF", p_off, i_off)
    row("v1", p_v1, i_v1)
    row("v2", p_v2, i_v2)
    print("\nBest identity-to-anchor (mean): ",
          max([("OFF", np.mean(p_off) if p_off else 0), ("v1", np.mean(p_v1) if p_v1 else 0),
               ("v2", np.mean(p_v2) if p_v2 else 0)], key=lambda t: t[1])[0])
    print("Highest floor (worst-take): ",
          max([("OFF", np.min(p_off) if p_off else 0), ("v1", np.min(p_v1) if p_v1 else 0),
               ("v2", np.min(p_v2) if p_v2 else 0)], key=lambda t: t[1])[0])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Maximize NØREN voice quality: compare turbo vs SFT vs XL-SFT, generate best-of-N
per model, and auto-select the take with the best voice-identity match to the
NØREN voice profile (Demucs + WavLM). Then master the winner.

VRAM-safe ordering: run ALL ACE-Step generations first, unload, THEN load the
voice-ID models once to score every candidate.
"""

import glob
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.audio import MasteringChain, MasteringConfig, analyze, export_all, write_report
from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.lyrics.providers import OllamaProvider
from noren.persona import ensure_noren, persona_to_request

LYRICS = (
    "[Verse]\n"
    "Il est trois heures, la ville a baissé la voix\n"
    "Je marche seul sur les quais, je parle encore à toi\n"
    "Y a ton écharpe oubliée au fond de mon tiroir\n"
    "Et chaque taxi qui passe me rappelle un au revoir\n"
    "[Chorus]\n"
    "Même la nuit, je te cherche dans l'ombre\n"
    "Même la nuit, tu restes près de moi\n"
)

DURATION = 24.0
BPM = 76
SEEDS = [101, 202, 303]

MODELS = [
    {"name": "turbo",  "dit": "acestep-v15-turbo",  "steps": 8,  "guidance": 1.0, "sampler": "euler", "offload": False, "n": 1},
    {"name": "sft",    "dit": "acestep-v15-sft",    "steps": 60, "guidance": 7.0, "sampler": "heun",  "offload": False, "n": 3},
    {"name": "xl-sft", "dit": "acestep-v15-xl-sft", "steps": 48, "guidance": 7.0, "sampler": "heun",  "offload": True,  "n": 2},
]


def model_available(dit: str) -> bool:
    return (settings.checkpoint_dir / dit).exists()


def generate_candidates():
    persona = ensure_noren()
    results = {}
    for m in MODELS:
        if not model_available(m["dit"]):
            print(f"[{m['name']}] model not downloaded, skipping.")
            continue
        out_dir = settings.tracks_dir / f"quality_{m['name']}"
        print(f"\n=== [{m['name']}] {m['dit']} steps={m['steps']} guidance={m['guidance']} "
              f"sampler={m['sampler']} offload={m['offload']} n={m['n']} ===")
        try:
            engine = ACEStepEngine(dit_model=m["dit"], offload_to_cpu=m["offload"])
            paths = []
            for i in range(m["n"]):
                req = persona_to_request(persona, lyrics=LYRICS, duration_s=DURATION,
                                         bpm=BPM, seed=SEEDS[i % len(SEEDS)])
                req.inference_steps = m["steps"]
                req.guidance_scale = m["guidance"]
                req.extra["sampler_mode"] = m["sampler"]
                req.extra["save_dir"] = str(out_dir)
                t0 = time.time()
                out = engine.generate(req)
                dt = time.time() - t0
                if out.success and out.audios:
                    p = out.audios[0].path
                    paths.append(p)
                    print(f"  take {i+1}/{m['n']} seed={req.seed} {dt:.1f}s -> {Path(p).name}")
                else:
                    print(f"  take {i+1} FAILED: {out.error or out.status_message}")
            engine.unload()
            results[m["name"]] = paths
        except Exception as e:
            print(f"[{m['name']}] ERROR: {e!r}")
            try:
                engine.unload()
            except Exception:
                pass
    return results


def score_all(results):
    from noren.persona import voice_profile
    from noren.persona.voice_embedding import unload as voiceid_unload, voice_embedding
    import numpy as np

    # NØREN voice profile from pre-existing male NØREN tracks
    prof_tracks = [p for p in glob.glob(str(settings.tracks_dir / "persona_noren" / "*.wav"))
                   if ".vocals." not in p]
    mem = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if mem.exists():
        prof_tracks.append(str(mem))
    print(f"\nBuilding NØREN voice profile from {len(prof_tracks)} tracks...")
    profile = voice_profile(prof_tracks)

    scored = {}
    for name, paths in results.items():
        rows = []
        for p in paths:
            try:
                a = analyze(p)
                emb = voice_embedding(p)
                vid = float(np.dot(profile, emb)) if profile is not None else float("nan")
                rows.append({"path": p, "voiceid": round(vid, 4), "lufs": a.lufs_integrated,
                             "crest": round(a.crest_db, 1), "clip": a.is_clipping,
                             "tp": a.true_peak_dbtp})
            except Exception as e:
                print(f"  score failed for {Path(p).name}: {e!r}")
        # best = highest voice-id among non-clipping (fallback: any)
        clean = [r for r in rows if not r["clip"]] or rows
        rows.sort(key=lambda r: r["voiceid"], reverse=True)
        clean.sort(key=lambda r: r["voiceid"], reverse=True)
        scored[name] = {"rows": rows, "best": (clean[0] if clean else None)}
    voiceid_unload()
    return scored


def main():
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()
    results = generate_candidates()
    if not results:
        print("No models available to generate with.")
        raise SystemExit(2)
    scored = score_all(results)

    print("\n==================== VOICE-QUALITY COMPARISON ====================")
    print(f"{'model':<8}{'take':<42}{'voiceID':>9}{'LUFS':>8}{'crest':>7}{'clip':>6}")
    best_overall = None
    for name, data in scored.items():
        for r in data["rows"]:
            mark = " *" if (data["best"] and r["path"] == data["best"]["path"]) else "  "
            print(f"{name:<8}{Path(r['path']).name[:40]:<42}{r['voiceid']:>9}"
                  f"{str(r['lufs']):>8}{r['crest']:>7}{str(r['clip']):>6}{mark}")
        b = data["best"]
        if b and (best_overall is None or b["voiceid"] > best_overall[1]["voiceid"]):
            best_overall = (name, b)

    if best_overall:
        name, b = best_overall
        print(f"\n>>> BEST overall: model={name} voiceID={b['voiceid']} -> {b['path']}")
        print("Mastering the winner...")
        chain = MasteringChain(MasteringConfig(target_lufs=-12.0, ceiling_dbtp=-1.0, air_gain_db=1.5))
        y, sr, report = chain.master(b["path"])
        out_dir = settings.data_dir / "masters"
        paths = export_all(y, sr, str(out_dir), f"NOREN_voice_best_{name}")
        pre = analyze(b["path"])
        write_report(report.to_dict(), pre.to_dict(), str(out_dir), f"NOREN_voice_best_{name}")
        print("Exports:")
        for k, v in paths.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

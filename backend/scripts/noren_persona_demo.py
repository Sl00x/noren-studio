#!/usr/bin/env python3
"""Phase: prove the NØREN persona system (identity -> variants -> consistency)."""

import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.lyrics.providers import OllamaProvider
from noren.persona import PersonaStore, ensure_noren, persona_to_request, timbre_similarity
from noren.persona.models import SongHistoryEntry

LYRICS = (
    "[Verse]\n"
    "Il est trois heures, la ville a baissé la voix\n"
    "Je marche seul sur les quais, je parle encore à toi\n"
    "[Chorus]\n"
    "Même la nuit, je te cherche dans l'ombre\n"
    "Même la nuit, tu restes près de moi\n"
)


def main() -> None:
    settings.ensure_dirs()
    store = PersonaStore()
    persona = ensure_noren(store)
    print(f"Persona: {persona.name} (id={persona.id})")
    print(f"  vocal range : {persona.vocal_range}")
    print(f"  presets     : {list(persona.interpretation_presets)}")
    print(f"  consistency : {persona.consistency_strategy}")
    print(f"  caption head: {persona.base_caption()[:110]}...")

    # free any resident LLM VRAM before music
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()

    out_dir = settings.tracks_dir / "persona_noren"
    engine = ACEStepEngine()

    req = persona_to_request(persona, lyrics=LYRICS, title="NOREN-ident-test",
                             duration_s=24.0, num_variants=2)
    req.extra["save_dir"] = str(out_dir)
    print(f"\nbpm chosen for this song: {req.bpm} (persona range "
          f"{persona.generation.bpm_min}-{persona.generation.bpm_max})")

    print("Generating 2 variants from the persona...")
    t0 = time.time()
    out = engine.create_variation(req)
    print(f"  success={out.success} wall={time.time()-t0:.1f}s variants={len(out.audios)}")
    if not out.success:
        print("ERROR:", out.error)
        raise SystemExit(4)

    paths = []
    for i, a in enumerate(out.audios):
        print(f"  variant {i+1}: {a.path} (seed={a.seed}, {a.duration_s:.0f}s)")
        paths.append(a.path)
        store.add_history(persona.id, SongHistoryEntry(
            track_path=a.path, title=f"ident-test v{i+1}", seed=a.seed, kind="variation"))

    if len(paths) >= 2:
        sim = timbre_similarity(paths[0], paths[1])
        print(f"\nTimbre consistency (variant1 vs variant2): {sim['score']} ({sim['verdict']})")
        print(f"  centroids {sim['centroid_hz']} Hz | {sim['note']}")

    # --- bonus: reference-audio generation (cover) using variant 1 as reference ---
    print("\nTrying reference-audio generation (cover) from variant 1...")
    try:
        ref_req = persona_to_request(persona, lyrics=LYRICS, title="NOREN-from-ref", duration_s=24.0)
        ref_req.extra["save_dir"] = str(out_dir)
        rout = engine.generate_from_reference(ref_req, reference_path=paths[0], cover_noise_strength=0.5)
        if rout.success and rout.audios:
            rp = rout.audios[0].path
            print(f"  reference-gen OK: {rp}")
            sim2 = timbre_similarity(paths[0], rp)
            print(f"  similarity(reference, reference-gen): {sim2['score']} ({sim2['verdict']})")
            store.add_history(persona.id, SongHistoryEntry(
                track_path=rp, title="from-reference", seed=rout.audios[0].seed, kind="reference"))
        else:
            print(f"  reference-gen returned no audio: {rout.error or rout.status_message}")
    except Exception as e:
        print(f"  reference-gen not usable in this build: {e!r}")

    print(f"\nPersona saved with {len(store.get(persona.id).song_history)} history entries.")
    print(f"Persona file: {store._path(persona.id)}")


if __name__ == "__main__":
    main()

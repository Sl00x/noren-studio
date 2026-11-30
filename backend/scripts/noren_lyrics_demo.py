#!/usr/bin/env python3
"""Phase 1b proof: generate real French NØREN lyrics via the local LLM (Ollama)."""

import json
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.lyrics import LyricsEngine, LyricsRequest, build_provider


def main() -> None:
    settings.ensure_dirs()
    provider = build_provider()
    print(f"Provider: {provider.name} | model: {provider.model_id()} | available: {provider.available()}")
    if not provider.available():
        print("LLM provider not available — is Ollama running and the model pulled?")
        raise SystemExit(2)

    req = LyricsRequest(
        title="Même la nuit",
        theme="amour perdu, nostalgie, nuit parisienne",
        story=(
            "Il erre seul dans Paris à 3h du matin après une rupture. Des détails "
            "concrets : une écharpe oubliée, les quais de Seine, un taxi, un café fermé. "
            "Il parle encore à elle comme si elle était là."
        ),
        point_of_view="je",
        emotion="mélancolie douce, manque",
        tone="intime, nocturne, cinématographique",
        structure=["Intro", "Verse 1", "Pre-Chorus", "Chorus", "Verse 2", "Bridge", "Chorus", "Outro"],
        lines_per_verse=4,
        lines_per_chorus=4,
        extra_instructions=(
            "Métaphore centrale : la nuit/la lumière. Rap mélodique intime sur les couplets, "
            "refrain chanté et mémorable répétant 'Même la nuit'."
        ),
    )

    t0 = time.time()
    lyrics = engine_write(req)
    print(f"\nGenerated in {time.time()-t0:.1f}s — {len(lyrics.sections)} sections\n")

    print("=" * 60)
    print(lyrics.to_acestep_text())
    print("=" * 60)

    # Per-section rewrite proof (the Bridge)
    if lyrics.section_index("Bridge") is not None:
        print("\n--- Rewriting [Bridge] (more concrete, one precise memory) ---")
        t0 = time.time()
        LyricsEngine(provider).rewrite_section(
            lyrics, "Bridge",
            instruction="Rends le pont plus concret : un seul souvenir précis, pas d'abstraction.",
        )
        print(f"(rewritten in {time.time()-t0:.1f}s)")
        bi = lyrics.section_index("Bridge")
        print("[Bridge]\n" + "\n".join(lyrics.sections[bi].lines))

    out = settings.data_dir / "lyrics_meme_la_nuit.json"
    out.write_text(json.dumps(lyrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (settings.data_dir / "lyrics_meme_la_nuit.txt").write_text(lyrics.to_acestep_text(), encoding="utf-8")
    print(f"\nSaved: {out}")


# small indirection so the rewrite proof reuses one provider/session
_engine = None


def engine_write(req):
    global _engine
    _engine = LyricsEngine()
    return _engine.write(req)


if __name__ == "__main__":
    main()

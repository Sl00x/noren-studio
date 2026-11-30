"""
Build a LoRA training dataset for the NØREN persona by self-distillation:
generate varied-lyric NØREN clips (SFT quality), curate by voice-identity to the
persona profile, and write the ACE-Step dataset layout:

    dataset/song_i.wav
    dataset/song_i.lyrics.txt
    dataset/song_i.json   {caption, bpm, keyscale, timesignature, language}

NØREN is fictional, so there are no real recordings to clone — the LoRA reinforces
the curated AI identity (legitimate; avoids cloning a real person's voice).
Annotations are EXACT (we know the lyrics/caption/bpm/key we generated with).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..engines.acestep_engine import ACEStepEngine
from ..engines.base import GenerationRequest
from ..persona import Persona, persona_to_request


@dataclass
class DatasetSpec:
    """One song to generate for the dataset."""
    title: str
    lyrics: str
    bpm: Optional[int] = None
    emotion: str = ""
    extra_style: str = ""


@dataclass
class Candidate:
    path: str
    lyrics: str
    caption: str
    bpm: Optional[int]
    keyscale: str
    timesignature: str
    language: str
    voiceid: float = 0.0


def generate_candidates(
    engine: ACEStepEngine,
    persona: Persona,
    specs: List[DatasetSpec],
    work_dir: Path,
    duration_s: float = 24.0,
) -> List[Candidate]:
    """Generate one clip per spec (engine must be an SFT/quality engine)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cands: List[Candidate] = []
    for i, spec in enumerate(specs):
        req = persona_to_request(
            persona, lyrics=spec.lyrics, title=spec.title, duration_s=duration_s,
            bpm=spec.bpm, emotion=spec.emotion, extra_style=spec.extra_style,
            seed=1000 + i,
        )
        req.inference_steps = persona.generation.inference_steps
        req.guidance_scale = persona.generation.guidance_scale
        req.extra["sampler_mode"] = persona.generation.sampler
        req.extra["save_dir"] = str(work_dir)
        out = engine.generate(req)
        if not out.success or not out.audios:
            print(f"[dataset] spec {i} '{spec.title}' failed: {out.error or out.status_message}")
            continue
        a = out.audios[0]
        md = out.lm_metadata or {}
        cands.append(Candidate(
            path=a.path,
            lyrics=spec.lyrics,
            caption=md.get("caption") or persona.base_caption(emotion=spec.emotion),
            bpm=md.get("bpm") or req.bpm,
            keyscale=md.get("keyscale", "") or "",
            timesignature=str(md.get("timesignature", "") or ""),
            language=md.get("language") or persona.generation.language,
        ))
        print(f"[dataset] {i+1}/{len(specs)} '{spec.title}' -> {Path(a.path).name}")
    return cands


def curate_and_write(
    candidates: List[Candidate],
    dataset_dir: Path,
    profile_tracks: List[str],
    keep_top: int = 12,
    min_score: float = 0.80,
) -> Dict[str, Any]:
    """Score candidates by voice-identity vs the NØREN profile, keep the best,
    and write the ACE-Step dataset layout. Loads Demucs+WavLM (call AFTER
    unloading the music engine)."""
    from ..persona import voice_profile
    from ..persona.voice_embedding import unload as voiceid_unload, voice_embedding
    import numpy as np

    profile = voice_profile(profile_tracks) if profile_tracks else None
    for c in candidates:
        if profile is not None:
            try:
                c.voiceid = float(np.dot(profile, voice_embedding(c.path)))
            except Exception:
                c.voiceid = 0.0
    voiceid_unload()

    ranked = sorted(candidates, key=lambda c: c.voiceid, reverse=True)
    kept = [c for c in ranked if c.voiceid >= min_score][:keep_top] or ranked[:keep_top]

    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    samples = []  # ACE-Step training dataset JSON schema (consumed by train.py --dataset-json)
    for i, c in enumerate(kept):
        stem = f"noren_{i:02d}"
        shutil.copyfile(c.path, dataset_dir / f"{stem}.wav")
        # sidecars (used by the Gradio scanner; harmless for the CLI)
        (dataset_dir / f"{stem}.lyrics.txt").write_text(c.lyrics.strip() + "\n", encoding="utf-8")
        meta = {"caption": c.caption, "bpm": c.bpm, "keyscale": c.keyscale,
                "timesignature": c.timesignature, "language": c.language}
        (dataset_dir / f"{stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        samples.append({
            "filename": f"{stem}.wav",
            "audio_path": f"{stem}.wav",
            "caption": c.caption,
            "lyrics": c.lyrics.strip(),
            "bpm": c.bpm,
            "keyscale": c.keyscale,
            "timesignature": c.timesignature,
            "language": c.language,
            "is_instrumental": False,
        })
        manifest.append({"stem": stem, "voiceid": round(c.voiceid, 4), **meta})

    # The authoritative file for CLI preprocessing (sidecars are NOT read by the CLI):
    dataset_json = dataset_dir / "dataset.json"
    dataset_json.write_text(json.dumps(
        {"metadata": {"tag_position": "prepend", "genre_ratio": 0, "custom_tag": ""},
         "samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dataset_dir": str(dataset_dir), "dataset_json": str(dataset_json),
            "kept": len(kept), "total": len(candidates), "manifest": manifest}

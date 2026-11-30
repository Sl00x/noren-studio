"""
Synchronous generation pipeline used by the job worker (runs in a worker thread).

Reuses the proven engines: lyrics (Ollama) -> free VRAM -> ACE-Step (persona SFT
+ optional LoRA) -> analysis -> mastering/export. A single engine per DiT model is
cached and reused across jobs (one GPU => one job at a time).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..config import settings
from ..engines.acestep_engine import ACEStepEngine
from ..engines.base import GenerationOutcome
from ..lyrics import LyricsEngine, LyricsRequest
from ..lyrics.providers import OllamaProvider
from ..persona import Persona, PersonaStore, ensure_noren, persona_to_request

_ENGINES: Dict[str, ACEStepEngine] = {}


def get_persona(persona_id: str) -> Persona:
    store = PersonaStore()
    if persona_id and store.exists(persona_id):
        return store.get(persona_id)
    return ensure_noren(store)


def get_engine(dit_model: str) -> ACEStepEngine:
    eng = _ENGINES.get(dit_model)
    if eng is None:
        # XL-SFT 4B barely fits a 16 GB card: its weights alone leave almost no VRAM,
        # so a full-song duration (e.g. 200 s) OOMs on the latents. Offload the XL
        # weights to CPU RAM to free headroom (slower, but it generates full songs).
        offload = True if "xl" in dit_model else None
        eng = ACEStepEngine(dit_model=dit_model, offload_to_cpu=offload)
        _ENGINES[dit_model] = eng
    return eng


def free_all_engines() -> None:
    """Unload all audio engines (free VRAM, e.g. before FLUX image generation)."""
    for eng in list(_ENGINES.values()):
        try:
            eng.unload()
        except Exception:
            pass


def _free_image_models() -> None:
    """Unload FLUX if it is resident (free VRAM before audio generation)."""
    try:
        from ..visual.flux import unload as flux_unload
        flux_unload()
    except Exception:
        pass


def prepare_lyrics(params: Dict[str, Any], persona: Persona) -> str:
    if params.get("lyrics"):
        return params["lyrics"]
    brief = params.get("lyrics_brief")
    if not brief:
        return ""  # instrumental or caption-only
    req = LyricsRequest(
        title=params.get("title", ""),
        theme=brief.get("theme", ""),
        story=brief.get("story", ""),
        emotion=brief.get("emotion", persona.generation.emotion),
        structure=brief.get("structure") or LyricsRequest().structure,
        extra_instructions=brief.get("extra_instructions", ""),
    )
    lyrics = LyricsEngine().write(req)
    return lyrics.to_acestep_text()


def free_llm() -> None:
    try:
        OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()
    except Exception:
        pass


def ensure_engine_ready(persona: Persona, use_lora: bool,
                        dit_model: Optional[str] = None,
                        lora_scale: Optional[float] = None) -> ACEStepEngine:
    model = dit_model or persona.generation.dit_model
    # free VRAM: FLUX + every OTHER audio model, so only ONE model sits in 16GB at a time
    _free_image_models()
    for mk, other in list(_ENGINES.items()):
        if mk != model:
            try:
                other.unload()
            except Exception:
                pass
    eng = get_engine(model)
    eng.load()
    scale = persona.generation.lora_scale if lora_scale is None else float(lora_scale)
    # pick the adapter trained for THIS base model (adapters are base-specific)
    adapter = (persona.lora_by_model or {}).get(model)
    if not adapter and ("sft" in model) and ("xl" not in model) and persona.lora_adapters:
        adapter = persona.lora_adapters[0]   # legacy: SFT-2B v2 adapter
    want_lora = use_lora and bool(adapter)
    if want_lora:
        if not eng.lora_active():
            eng.load_lora(adapter, scale=scale)
        else:
            eng.set_lora_scale(scale)
    elif eng.lora_active():
        eng.unload_lora()
    return eng


def generate_audio(eng: ACEStepEngine, persona: Persona, lyrics: str, params: Dict[str, Any]) -> GenerationOutcome:
    req = persona_to_request(
        persona,
        lyrics=lyrics,
        title=params.get("title", ""),
        duration_s=float(params.get("duration_s", -1.0)),
        bpm=params.get("bpm"),
        emotion=params.get("emotion", ""),
        # user-promptable MUSIC style / rhythm / instrumentation (voice stays NØREN)
        extra_style=params.get("style", "") or params.get("extra_style", ""),
        seed=int(params.get("seed", -1)),
        num_variants=int(params.get("num_variants", 1)),
        instrumental=bool(params.get("instrumental", False)),
    )
    req.inference_steps = int(params.get("inference_steps", persona.generation.inference_steps))
    req.guidance_scale = float(params.get("guidance_scale", persona.generation.guidance_scale))
    req.extra["sampler_mode"] = params.get("sampler", persona.generation.sampler)
    # naturalness knobs (reduce the "robotic / metallic word-tail" artifact)
    if params.get("infer_method"):
        req.extra["infer_method"] = params["infer_method"]        # "sde" = more organic
    ci = params.get("cfg_interval")
    if ci and len(ci) == 2:
        req.extra["cfg_interval_start"] = float(ci[0])
        req.extra["cfg_interval_end"] = float(ci[1])              # <1.0 relaxes word-tail CFG
    if params.get("use_adg") is not None:
        req.extra["use_adg"] = bool(params["use_adg"])
    req.extra["save_dir"] = params["save_dir"]
    if req.num_variants > 1:
        return eng.create_variation(req)
    return eng.generate(req)


def analyze_path(path: str) -> Dict[str, Any]:
    from ..audio import analyze
    return analyze(path).to_dict()


def diagnose_track(wav_path: str, lyrics: str = "") -> Dict[str, Any]:
    """Locate artificial-sounding passages (metallic/sibilance/stretched/abrupt) on the
    isolated vocal. Frees audio engines + FLUX first (Demucs needs the GPU)."""
    free_all_engines()
    _free_image_models()
    from ..audio.vocal_diagnostics import diagnose_file
    return diagnose_file(wav_path, lyrics=lyrics, use_separation=True)


def score_candidates(paths: list, ref_path: str) -> Dict[str, Any]:
    """Rank candidate takes by voice similarity to the canonical NØREN voice.
    Frees audio engines first (Demucs+WavLM need the GPU). Pure selection — the
    point is to KEEP the take closest to the locked voice, not to process it."""
    free_all_engines()
    _free_image_models()
    from ..persona.voice_embedding import voice_similarity
    scores = []
    for p in paths:
        try:
            scores.append(round(float(voice_similarity(ref_path, p)["cosine"]), 4))
        except Exception:
            scores.append(-1.0)
    best = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
    return {"scores": scores, "best_index": best,
            "best_score": scores[best] if scores else 0.0}


def repaint_audio(eng: ACEStepEngine, persona: Persona, params: Dict[str, Any]) -> GenerationOutcome:
    """Regenerate only a region of an existing take (real ACE-Step repaint), matching
    the original caption/lyrics/duration so only the bad passage changes."""
    rp = params["repaint"]
    req = persona_to_request(
        persona,
        lyrics=params.get("lyrics", ""),
        title=params.get("title", ""),
        duration_s=float(params.get("duration_s", -1.0)),
        bpm=params.get("bpm"),
        emotion=params.get("emotion", ""),
        extra_style=params.get("style", "") or params.get("extra_style", ""),
        seed=int(params.get("seed", -1)),
        instrumental=bool(params.get("instrumental", False)),
    )
    if params.get("caption"):          # reuse the ORIGINAL take's exact caption
        req.caption = params["caption"]
    if params.get("keyscale"):
        req.keyscale = params["keyscale"]
    req.inference_steps = int(params.get("inference_steps", persona.generation.inference_steps))
    req.guidance_scale = float(params.get("guidance_scale", persona.generation.guidance_scale))
    req.extra["sampler_mode"] = params.get("sampler", persona.generation.sampler)
    if params.get("infer_method"):
        req.extra["infer_method"] = params["infer_method"]
    req.extra["save_dir"] = params["save_dir"]
    return eng.repaint(req, rp["src_audio"], float(rp["start_s"]), float(rp["end_s"]),
                       mode=rp.get("mode", "balanced"), strength=float(rp.get("strength", 0.5)),
                       crossfade_s=float(rp.get("crossfade_s", 0.15)))


def master_and_export(path: str, out_dir: str, basename: str,
                      target_lufs: float = -14.0, instrumental: bool = False,
                      vocal_aware: bool = True, style: str = "naturel",
                      declick: bool = False) -> Dict[str, Any]:
    from ..audio import analyze, export_all, write_report
    from ..audio.natural_master import master_natural
    pre = analyze(path)
    # "naturel" (default) = transparent, vocal-safe master (no Demucs/saturation →
    # no autotune-like warble). "vocal" = the vocal-aware chain. declick = de-fizz
    # (tame HF crackle/grésillement). See natural_master.py.
    y, sr, report = master_natural(path, instrumental=instrumental, vocal_aware=vocal_aware,
                                   target_lufs=target_lufs, ceiling_dbtp=-1.0, style=style,
                                   declick=declick)
    exports = export_all(y, sr, out_dir, basename)
    reps = write_report(report, pre.to_dict(), out_dir, basename)
    exports.update(reps)
    return {"exports": exports, "analysis": pre.to_dict(), "mastering": report}


def generate_track_cover(title: str, caption: str, out_dir: str, basename: str,
                         seed: int = -1, with_face: bool = True) -> Dict[str, Any]:
    """Generate a single cover (FLUX art + typography). Frees audio VRAM first."""
    free_all_engines()
    free_llm()
    from ..visual import cover_prompt, finish_photo, generate_image, make_cover
    prompt = cover_prompt(mood=(caption or "")[:130], with_face=with_face)
    art = str(Path(out_dir) / f"{basename}_art.png")
    img = generate_image(prompt, width=1024, height=1024, steps=4, seed=seed)
    finish_photo(img, out_path=art)
    res = make_cover(art, title=title or "NØREN", artist="NØREN",
                     out_path=str(Path(out_dir) / f"{basename}_cover.png"), also_story=True)
    res["art"] = art
    return res

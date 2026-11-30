"""
ACE-Step 1.5 engine adapter for NØREN STUDIO.

Wraps the OFFICIAL ACE-Step Python API (verified in Phase 0):
    acestep.handler.AceStepHandler        -> DiT (turbo) model
    acestep.llm_inference.LLMHandler      -> 5Hz planning LM
    acestep.inference.generate_music(...) -> text2music generation

Models are loaded once and reused across calls (expensive load, cheap reuse).
Only the operations actually implemented here are reported as supported by
`capabilities()` — no fake buttons.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import settings
from .base import (
    EngineCapabilities,
    GeneratedAudio,
    GenerationOutcome,
    GenerationRequest,
    MusicGenerationEngine,
)


class ACEStepEngine(MusicGenerationEngine):
    name = "ace-step"
    model_version = "1.5-turbo"

    def __init__(
        self,
        repo_dir: Optional[Path] = None,
        checkpoint_dir: Optional[Path] = None,
        dit_model: Optional[str] = None,
        lm_model: Optional[str] = None,
        device: Optional[str] = None,
        offload_to_cpu: Optional[bool] = None,
        lm_backend: Optional[str] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.repo_dir = Path(repo_dir or settings.engine_repo)
        self.checkpoint_dir = Path(checkpoint_dir or settings.checkpoint_dir)
        self.dit_model = dit_model or settings.dit_model
        self.lm_model = lm_model or settings.lm_model
        self.device = device or settings.device
        self.offload_to_cpu = settings.offload_to_cpu if offload_to_cpu is None else offload_to_cpu
        self.lm_backend = lm_backend or settings.lm_backend
        self.output_dir = Path(output_dir or settings.tracks_dir)

        self.model_version = f"1.5-{self.dit_model.replace('acestep-v15-', '')}"
        self._dit = None
        self._llm = None
        self._loaded = False

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        if self._loaded:
            return

        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        dit = AceStepHandler()
        status, ok = dit.initialize_service(
            project_root=str(self.repo_dir),
            config_path=self.dit_model,
            device=self.device,
            offload_to_cpu=self.offload_to_cpu,
        )
        if not ok:
            raise RuntimeError(f"ACE-Step DiT init failed: {status}")

        llm = LLMHandler()
        status, ok = llm.initialize(
            checkpoint_dir=str(self.checkpoint_dir),
            lm_model_path=self.lm_model,
            backend=self.lm_backend,
            device=self.device,
            offload_to_cpu=self.offload_to_cpu,
            dtype=None,
        )
        if not ok:
            raise RuntimeError(f"ACE-Step LM init failed: {status}")

        self._dit, self._llm, self._loaded = dit, llm, True

    def unload(self) -> None:
        import gc

        self._dit = self._llm = None
        self._loaded = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # LoRA persona adapter (spec §5)
    # ------------------------------------------------------------------ #
    def load_lora(self, lora_path: str, scale: float = 1.0) -> str:
        """Load a trained LoRA adapter and activate it."""
        self.load()
        msg = self._dit.load_lora(str(lora_path))
        try:
            self._dit.set_use_lora(True)
            self._dit.set_lora_scale(scale)
        except Exception:
            pass
        return msg

    def unload_lora(self) -> None:
        if self._dit is not None:
            try:
                self._dit.unload_lora()
            except Exception:
                pass

    def set_lora_scale(self, scale: float) -> None:
        if self._dit is not None:
            try:
                self._dit.set_lora_scale(float(scale))
            except Exception:
                pass

    def lora_active(self) -> bool:
        return bool(getattr(self._dit, "use_lora", False)) if self._dit else False

    # ------------------------------------------------------------------ #
    # capabilities — only what is really implemented in this build
    # ------------------------------------------------------------------ #
    def capabilities(self) -> EngineCapabilities:
        try:
            from acestep.constants import VALID_LANGUAGES

            langs = list(VALID_LANGUAGES)
        except Exception:
            langs = ["fr", "en"]
        return EngineCapabilities(
            text_to_music=True,
            lyrics_to_song=True,
            instrumental=True,
            variations=True,
            extend=False,          # turbo: "complete" is base-model only (not yet wired)
            repaint=False,         # planned (needs source audio + region mapping)
            reference_audio=True,   # cover task with src/reference audio
            analyze=False,         # planned (understand_music)
            lora_persona=True,     # load_lora / unload_lora implemented
            max_duration_s=480.0,  # observed GPU-tier limit for this card
            languages=langs,
        )

    # ------------------------------------------------------------------ #
    # operations
    # ------------------------------------------------------------------ #
    def generate(self, request: GenerationRequest) -> GenerationOutcome:
        return self._run(request, task_type="text2music")

    def generate_instrumental(self, request: GenerationRequest) -> GenerationOutcome:
        request.instrumental = True
        return self._run(request, task_type="text2music")

    def create_variation(self, request: GenerationRequest) -> GenerationOutcome:
        # distinct random seeds; ensure at least 2 variants
        request.seed = -1
        if request.num_variants < 2:
            request.num_variants = 2
        return self._run(request, task_type="text2music")

    def generate_from_reference(
        self,
        request: GenerationRequest,
        reference_path: str,
        cover_noise_strength: float = 0.5,
        audio_cover_strength: float = 1.0,
    ) -> GenerationOutcome:
        """Generate guided by an AUTHORIZED reference recording (ACE-Step 'cover').

        Guides timbre/style; does NOT guarantee an identical singer (use a LoRA
        for a truly stable identity).
        """
        request.extra["src_audio"] = reference_path
        request.extra["reference_audio"] = reference_path
        request.extra["cover_noise_strength"] = cover_noise_strength
        request.extra["audio_cover_strength"] = audio_cover_strength
        return self._run(request, task_type="cover")

    def repaint(self, request: GenerationRequest, source_path: str,
                start_s: float, end_s: float, mode: str = "balanced",
                strength: float = 0.5, crossfade_s: float = 0.15) -> GenerationOutcome:
        """Regenerate only [start_s, end_s] of an existing take, preserving the rest
        (real ACE-Step 'repaint'). The request must carry the SAME caption/lyrics/
        duration as the source so the model sings the right thing in the region."""
        request.extra["src_audio"] = source_path
        request.extra["repainting_start"] = float(start_s)
        request.extra["repainting_end"] = float(end_s)
        request.extra["repaint_mode"] = mode
        request.extra["repaint_strength"] = float(strength)
        request.extra["repaint_wav_crossfade_sec"] = float(crossfade_s)
        return self._run(request, task_type="repaint")

    # ------------------------------------------------------------------ #
    def _run(self, request: GenerationRequest, task_type: str) -> GenerationOutcome:
        self.load()
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        save_dir = Path(request.extra.get("save_dir", self.output_dir))
        save_dir.mkdir(parents=True, exist_ok=True)

        params = GenerationParams(
            task_type=task_type,
            thinking=request.thinking,
            caption=request.caption,
            lyrics="" if request.instrumental else request.lyrics,
            instrumental=request.instrumental,
            vocal_language=request.vocal_language or "unknown",
            bpm=request.bpm,
            keyscale=request.keyscale or "",
            timesignature=request.timesignature or "",
            duration=float(request.duration_s),
            inference_steps=request.inference_steps,
            guidance_scale=request.guidance_scale,
            shift=request.shift,
            seed=request.seed,
        )
        # reference / cover conditioning (when provided)
        if request.extra.get("reference_audio"):
            params.reference_audio = request.extra["reference_audio"]
        if task_type == "cover":
            params.src_audio = request.extra.get("src_audio")
            params.audio_cover_strength = float(request.extra.get("audio_cover_strength", 1.0))
            params.cover_noise_strength = float(request.extra.get("cover_noise_strength", 0.5))
        if task_type == "repaint":
            # regenerate ONLY a region of an existing take (real ACE-Step repaint)
            params.src_audio = request.extra.get("src_audio")
            params.repainting_start = float(request.extra.get("repainting_start", 0.0))
            params.repainting_end = float(request.extra.get("repainting_end", -1))
            params.repaint_mode = request.extra.get("repaint_mode", "balanced")
            params.repaint_strength = float(request.extra.get("repaint_strength", 0.5))
            if request.extra.get("repaint_wav_crossfade_sec") is not None:
                params.repaint_wav_crossfade_sec = float(request.extra["repaint_wav_crossfade_sec"])

        # advanced quality knobs (non-turbo / high-quality sampling)
        ex = request.extra
        if "sampler_mode" in ex:
            params.sampler_mode = ex["sampler_mode"]          # "euler" | "heun"
        if "infer_method" in ex:
            params.infer_method = ex["infer_method"]          # "ode" | "sde"
        if "use_adg" in ex:
            params.use_adg = bool(ex["use_adg"])
        if "cfg_interval_start" in ex:
            params.cfg_interval_start = float(ex["cfg_interval_start"])
        if "cfg_interval_end" in ex:
            params.cfg_interval_end = float(ex["cfg_interval_end"])
        if "velocity_norm_threshold" in ex:
            params.velocity_norm_threshold = float(ex["velocity_norm_threshold"])
        if "velocity_ema_factor" in ex:
            params.velocity_ema_factor = float(ex["velocity_ema_factor"])

        # ACE-Step's GenerationConfig defaults use_random_seed=True, which makes
        # prepare_seeds() DRAW A RANDOM SEED and ignore params.seed entirely. When the
        # caller pins a seed (>=0), disable that so the voice is reproducible.
        seed_locked = request.seed is not None and int(request.seed) >= 0
        config = GenerationConfig(
            batch_size=max(1, request.num_variants),
            audio_format=request.audio_format,
            use_random_seed=not seed_locked,
        )

        t0 = time.time()
        result = generate_music(
            self._dit, self._llm, params=params, config=config, save_dir=str(save_dir)
        )
        elapsed = time.time() - t0

        if not result.success:
            return GenerationOutcome(
                success=False,
                engine=self.name,
                model_version=self.model_version,
                status_message=result.status_message,
                error=result.error or result.status_message,
                time_costs={"wall_s": elapsed},
            )

        audios = []
        for a in result.audios:
            tensor = a.get("tensor")
            sr = int(a.get("sample_rate", 48000))
            dur = None
            try:
                if tensor is not None:
                    dur = float(tensor.shape[-1]) / sr
            except Exception:
                dur = None
            audios.append(
                GeneratedAudio(
                    path=a.get("path", ""),
                    key=a.get("key", ""),
                    seed=(a.get("params") or {}).get("seed"),
                    sample_rate=sr,
                    duration_s=dur,
                )
            )

        extra = result.extra_outputs or {}
        time_costs: Dict[str, Any] = dict(extra.get("time_costs", {}) or {})
        time_costs["wall_s"] = elapsed

        return GenerationOutcome(
            success=True,
            audios=audios,
            engine=self.name,
            model_version=self.model_version,
            lm_metadata=extra.get("lm_metadata", {}) or {},
            time_costs=time_costs,
            status_message=result.status_message,
        )

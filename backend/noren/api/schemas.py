"""Pydantic request/response schemas for the NØREN API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str
    description: str = ""


class LyricsBrief(BaseModel):
    theme: str = ""
    story: str = ""
    emotion: str = ""
    structure: Optional[List[str]] = None
    extra_instructions: str = ""


class LyricsGenerateRequest(BaseModel):
    persona_id: str = "noren"
    title: str = ""
    brief: LyricsBrief = Field(default_factory=LyricsBrief)


class MusicGenerateRequest(BaseModel):
    project_id: int
    persona_id: str = "noren"            # voice is locked to NØREN in the UI
    title: str = ""
    style: Optional[str] = None          # user-promptable MUSIC style / rhythm / instrumentation
    lyrics: Optional[str] = None
    lyrics_brief: Optional[LyricsBrief] = None
    duration_s: float = -1.0
    bpm: Optional[int] = None
    num_variants: int = 1
    instrumental: bool = False
    use_lora: bool = True
    lora_scale: Optional[float] = None   # <1.0 = more natural / less locked voice
    dit_model: Optional[str] = None      # e.g. acestep-v15-sft (voice LoRA) or acestep-v15-xl-sft (clearer voice)
    master: bool = True
    master_style: Optional[str] = None       # "naturel" (transparent, default) | "vocal"
    consistency_n: Optional[int] = None      # >1 = generate N takes, keep the one closest to NØREN's canonical voice
    inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    sampler: Optional[str] = None            # "euler" | "heun"
    infer_method: Optional[str] = None       # "ode" | "sde" (sde = more organic/natural voice)
    cfg_interval: Optional[List[float]] = None  # [start, end] fraction; end<1 relaxes word-tail "robot" artifact
    use_adg: Optional[bool] = None           # adaptive guidance
    seed: int = -1
    target_lufs: float = -14.0

    def to_job_params(self) -> Dict[str, Any]:
        p: Dict[str, Any] = {
            "persona_id": self.persona_id, "title": self.title,
            "duration_s": self.duration_s, "bpm": self.bpm,
            "num_variants": self.num_variants, "instrumental": self.instrumental,
            "use_lora": self.use_lora, "master": self.master, "seed": self.seed,
            "target_lufs": self.target_lufs,
            "master_style": self.master_style or "naturel",
        }
        if self.consistency_n and self.consistency_n > 1:
            p["consistency_n"] = int(self.consistency_n)
        if self.style:
            p["style"] = self.style
        if self.lyrics:
            p["lyrics"] = self.lyrics
        if self.lyrics_brief:
            p["lyrics_brief"] = self.lyrics_brief.model_dump()
        if self.inference_steps is not None:
            p["inference_steps"] = self.inference_steps
        if self.guidance_scale is not None:
            p["guidance_scale"] = self.guidance_scale
        if self.sampler:
            p["sampler"] = self.sampler
        if self.infer_method:
            p["infer_method"] = self.infer_method
        if self.cfg_interval and len(self.cfg_interval) == 2:
            p["cfg_interval"] = [float(self.cfg_interval[0]), float(self.cfg_interval[1])]
        if self.use_adg is not None:
            p["use_adg"] = self.use_adg
        if self.lora_scale is not None:
            p["lora_scale"] = self.lora_scale
        if self.dit_model:
            p["dit_model"] = self.dit_model
        return p

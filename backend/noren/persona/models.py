"""
Persona model for NØREN STUDIO (spec §5): a persistent vocal/artistic identity.

A persona carries a permanent vocal prompt, musical defaults, authorized
reference audio, a generation config, optional LoRA adapters, and a song history.
Honesty note (spec §5): a text description + reference audio GUIDE the timbre but
do NOT guarantee an identical singer across songs — stable identity ultimately
needs a trained LoRA. This is reflected in `consistency_strategy`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationDefaults:
    engine: str = "ace-step"
    dit_model: str = "acestep-v15-turbo"   # "acestep-v15-sft" = higher quality (50 steps), optional download
    lm_model: str = "acestep-5Hz-lm-1.7B"
    language: str = "fr"
    bpm_min: int = 72
    bpm_max: int = 82
    inference_steps: int = 8
    guidance_scale: float = 1.0
    sampler: str = "euler"          # "euler" (fast) | "heun" (higher quality)
    lora_scale: float = 0.8         # <1.0 softens the self-distilled LoRA (more natural voice)
    emotion: str = "melancholic, vulnerable, intimate"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SongHistoryEntry:
    track_path: str
    title: str = ""
    seed: Optional[int] = None
    created_at: str = ""
    kind: str = "generate"  # generate | variation | reference | master

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Persona:
    id: str
    name: str                                   # artist display name
    voice_description: str = ""                 # the PERMANENT vocal prompt (caption base)
    style: str = ""                             # musical style keywords
    vocal_range: str = ""                       # e.g. "baritone, E2–E4"
    timbre: str = ""                            # timbre keywords
    negative_prompt: str = ""                   # what to avoid in the voice
    interpretation_presets: Dict[str, str] = field(default_factory=dict)
    reference_audio: List[str] = field(default_factory=list)   # AUTHORIZED references only
    generation: GenerationDefaults = field(default_factory=GenerationDefaults)
    lora_adapters: List[str] = field(default_factory=list)     # trained adapters (sft default)
    lora_by_model: Dict[str, str] = field(default_factory=dict)  # {dit_model: adapter_path}
    consistency_strategy: str = (
        "stable caption + authorized reference audio (style/timbre guidance only); "
        "train a LoRA on 8–20 songs for a truly stable identity"
    )
    song_history: List[SongHistoryEntry] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    # ------------------------------------------------------------------ #
    def base_caption(self, extra_style: str = "", emotion: str = "") -> str:
        """Compose the caption sent to the engine from the persona identity."""
        parts: List[str] = []
        if self.voice_description:
            parts.append(self.voice_description.strip())
        if self.style and self.style not in self.voice_description:
            parts.append(self.style.strip())
        if extra_style:
            parts.append(extra_style.strip())
        if emotion:
            parts.append(emotion.strip())
        caption = " ".join(p.rstrip(".") + "." for p in parts if p)
        if self.negative_prompt:
            caption = f"{caption} {self.negative_prompt.strip()}"
        return caption.strip()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Persona":
        gen = d.get("generation") or {}
        hist = d.get("song_history") or []
        persona = cls(
            id=d["id"],
            name=d.get("name", d["id"]),
            voice_description=d.get("voice_description", ""),
            style=d.get("style", ""),
            vocal_range=d.get("vocal_range", ""),
            timbre=d.get("timbre", ""),
            negative_prompt=d.get("negative_prompt", ""),
            interpretation_presets=d.get("interpretation_presets", {}) or {},
            reference_audio=d.get("reference_audio", []) or [],
            generation=GenerationDefaults(**gen) if gen else GenerationDefaults(),
            lora_adapters=d.get("lora_adapters", []) or [],
            lora_by_model=d.get("lora_by_model", {}) or {},
            consistency_strategy=d.get("consistency_strategy", ""),
            song_history=[SongHistoryEntry(**h) for h in hist],
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
        )
        return persona

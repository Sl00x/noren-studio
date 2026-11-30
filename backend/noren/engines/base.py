"""
Abstract music-generation engine interface for NØREN STUDIO (spec §4).

Every concrete engine (ACE-Step, DiffRhythm, ...) declares its REAL capabilities
via `capabilities()`. Operations a model does not support must raise
`UnsupportedCapability` rather than silently faking a result.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class UnsupportedCapability(RuntimeError):
    """Raised when an engine is asked for an operation it does not support."""


@dataclass(frozen=True)
class EngineCapabilities:
    """What a concrete engine can actually do. Reported truthfully to the UI/API."""

    text_to_music: bool = False
    lyrics_to_song: bool = False
    instrumental: bool = False
    variations: bool = False
    extend: bool = False
    repaint: bool = False          # edit a time region
    reference_audio: bool = False  # cover / audio-conditioned generation
    analyze: bool = False          # extract musical metadata from audio
    lora_persona: bool = False     # per-persona LoRA adapters
    max_duration_s: float = 0.0
    languages: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "text_to_music": self.text_to_music,
            "lyrics_to_song": self.lyrics_to_song,
            "instrumental": self.instrumental,
            "variations": self.variations,
            "extend": self.extend,
            "repaint": self.repaint,
            "reference_audio": self.reference_audio,
            "analyze": self.analyze,
            "lora_persona": self.lora_persona,
            "max_duration_s": self.max_duration_s,
            "languages": self.languages,
        }


@dataclass
class GenerationRequest:
    """Engine-level generation request (framework-agnostic).

    The API layer validates user input with Pydantic, then hands a plain
    GenerationRequest to the engine.
    """

    caption: str = ""                 # musical style description (main prompt)
    lyrics: str = ""                  # structured lyrics; "" or instrumental=True -> no vocals
    instrumental: bool = False
    vocal_language: str = "fr"
    bpm: Optional[int] = None
    keyscale: str = ""                # "" = auto
    timesignature: str = ""           # "", "4", ...
    duration_s: float = -1.0          # <=0 -> model chooses
    # inference controls
    inference_steps: int = 8          # turbo default
    guidance_scale: float = 1.0       # turbo ignores CFG
    shift: float = 1.0
    seed: int = -1                    # -1 -> random
    thinking: bool = True             # use the 5Hz LM planner
    num_variants: int = 1
    audio_format: str = "wav"
    # free-form extras for engine-specific knobs
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedAudio:
    path: str
    key: str
    seed: Optional[int]
    sample_rate: int
    duration_s: Optional[float] = None


@dataclass
class GenerationOutcome:
    success: bool
    audios: List[GeneratedAudio] = field(default_factory=list)
    engine: str = ""
    model_version: str = ""
    lm_metadata: Dict[str, Any] = field(default_factory=dict)  # LM-chosen bpm/key/caption...
    time_costs: Dict[str, Any] = field(default_factory=dict)
    status_message: str = ""
    error: Optional[str] = None


class MusicGenerationEngine(abc.ABC):
    """Abstract engine. Concrete engines override what they support."""

    name: str = "abstract"
    model_version: str = "unknown"

    # ---- lifecycle ----
    @abc.abstractmethod
    def load(self) -> None:
        """Load models into memory (idempotent)."""

    def unload(self) -> None:
        """Free GPU/CPU memory. Default no-op."""

    @abc.abstractmethod
    def capabilities(self) -> EngineCapabilities:
        ...

    # ---- operations (spec §4) ----
    @abc.abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationOutcome:
        ...

    def create_variation(self, request: GenerationRequest) -> GenerationOutcome:
        raise UnsupportedCapability(f"{self.name} does not support variations")

    def extend(self, request: GenerationRequest) -> GenerationOutcome:
        raise UnsupportedCapability(f"{self.name} does not support extend")

    def edit_region(self, request: GenerationRequest) -> GenerationOutcome:
        raise UnsupportedCapability(f"{self.name} does not support region editing")

    def generate_instrumental(self, request: GenerationRequest) -> GenerationOutcome:
        raise UnsupportedCapability(f"{self.name} does not support instrumental mode")

    def analyze(self, audio_path: str) -> Dict[str, Any]:
        raise UnsupportedCapability(f"{self.name} does not support analysis")

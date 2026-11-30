"""NØREN persona system (spec §5)."""

from .builder import persona_to_request
from .consistency import timbre_features, timbre_similarity
from .models import GenerationDefaults, Persona, SongHistoryEntry
from .seed import build_noren, ensure_noren
from .store import PersonaStore
from .voice_embedding import (
    persona_drift,
    separate_vocals,
    voice_embedding,
    voice_profile,
    voice_similarity,
)

__all__ = [
    "Persona",
    "GenerationDefaults",
    "SongHistoryEntry",
    "PersonaStore",
    "persona_to_request",
    "build_noren",
    "ensure_noren",
    "timbre_features",
    "timbre_similarity",
    "separate_vocals",
    "voice_embedding",
    "voice_similarity",
    "voice_profile",
    "persona_drift",
]

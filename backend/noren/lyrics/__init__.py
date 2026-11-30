"""NØREN French lyrics engine."""

from .base import Lyrics, LyricsProvider, LyricsRequest, LyricsSection
from .engine import LyricsEngine, build_provider, parse_tagged_lyrics

__all__ = [
    "Lyrics",
    "LyricsProvider",
    "LyricsRequest",
    "LyricsSection",
    "LyricsEngine",
    "build_provider",
    "parse_tagged_lyrics",
]

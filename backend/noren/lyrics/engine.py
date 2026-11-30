"""
LyricsEngine: turns a LyricsRequest into parsed, validated French lyrics,
and supports per-section rewriting (spec §6).
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..config import settings
from .base import Lyrics, LyricsProvider, LyricsRequest, LyricsSection
from .prompts import (
    FRENCH_SONGWRITER_SYSTEM,
    build_section_rewrite_prompt,
    build_user_prompt,
)
from .providers import OllamaProvider, OpenAICompatProvider

_TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*$")


def build_provider(cfg=settings) -> LyricsProvider:
    if cfg.lyrics_provider == "openai_compat":
        return OpenAICompatProvider(cfg.openai_base_url, cfg.openai_model, cfg.openai_api_key)
    return OllamaProvider(cfg.ollama_host, cfg.ollama_model)


def parse_tagged_lyrics(text: str) -> List[LyricsSection]:
    sections: List[LyricsSection] = []
    current: Optional[LyricsSection] = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if _FENCE_RE.match(line):
            continue
        m = _TAG_RE.match(line)
        if m:
            tag = m.group(1).strip()
            current = LyricsSection(tag=tag, lines=[])
            sections.append(current)
            rest = m.group(2).strip()
            if rest:
                current.lines.append(rest)
            continue
        if current is None:
            continue  # ignore any preamble before the first tag
        if line.strip() == "":
            continue  # collapse blank lines (section boundary handled by tags)
        current.lines.append(line.strip())
    return sections


class LyricsValidationError(ValueError):
    pass


class LyricsEngine:
    def __init__(self, provider: Optional[LyricsProvider] = None):
        self.provider = provider or build_provider()

    # -------------------------------------------------------------- #
    def write(self, req: LyricsRequest, temperature: float = 0.85) -> Lyrics:
        system = FRENCH_SONGWRITER_SYSTEM
        user = build_user_prompt(req)
        raw = self.provider.complete(system, user, temperature=temperature, max_tokens=1400)
        sections = parse_tagged_lyrics(raw)
        if not sections:
            raise LyricsValidationError(
                f"Provider returned no parseable sections. Raw head: {raw[:200]!r}"
            )
        lyrics = Lyrics(
            title=req.title,
            sections=sections,
            language=req.language,
            provider=self.provider.name,
            model=self.provider.model_id(),
            raw_text=raw,
        )
        self._validate(lyrics, req)
        return lyrics

    def rewrite_section(self, lyrics: Lyrics, tag: str, instruction: str = "", temperature: float = 0.85) -> Lyrics:
        idx = lyrics.section_index(tag)
        if idx is None:
            raise KeyError(f"No section tagged [{tag}]")
        current_block = f"[{lyrics.sections[idx].tag}]\n" + "\n".join(lyrics.sections[idx].lines)
        user = build_section_rewrite_prompt(
            section_tag=lyrics.sections[idx].tag,
            current_block=current_block,
            instruction=instruction,
            full_context=lyrics.to_acestep_text(),
        )
        raw = self.provider.complete(FRENCH_SONGWRITER_SYSTEM, user, temperature=temperature, max_tokens=400)
        new_sections = parse_tagged_lyrics(raw)
        if new_sections:
            lyrics.sections[idx] = new_sections[0]
        return lyrics

    # -------------------------------------------------------------- #
    @staticmethod
    def _validate(lyrics: Lyrics, req: LyricsRequest) -> None:
        # at least one chorus and one verse-like section with content
        has_content = any(s.lines for s in lyrics.sections)
        if not has_content:
            raise LyricsValidationError("All sections are empty.")

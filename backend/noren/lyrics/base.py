"""
Lyrics domain types for NØREN STUDIO (spec §6).

Provider-agnostic: a LyricsProvider turns (system, user) prompts into text;
the LyricsEngine turns a LyricsRequest into a parsed, validated `Lyrics` object
formatted the way ACE-Step expects.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LyricsRequest:
    theme: str = ""                       # e.g. "amour perdu, nuit parisienne"
    story: str = ""                       # concrete narrative / situation
    point_of_view: str = "je"             # je / tu / il-elle / nous
    emotion: str = "mélancolie"           # dominant emotion
    tone: str = "intime et nostalgique"
    vocabulary_style: str = "français courant, imagé, sans anglicismes"
    # structure: ordered English section tags (ACE-Step understands these)
    structure: List[str] = field(
        default_factory=lambda: [
            "Intro", "Verse 1", "Pre-Chorus", "Chorus",
            "Verse 2", "Bridge", "Chorus", "Outro",
        ]
    )
    lines_per_verse: int = 4
    lines_per_chorus: int = 4
    rhyme_scheme: str = "AABB ou ABAB, rimes discrètes"
    syllables_per_line: str = "8-10"       # per songwriting guide
    poetic_complexity: str = "simple mais évocateur"
    language: str = "fr"
    title: str = ""
    extra_instructions: str = ""           # free-form artistic direction


@dataclass
class LyricsSection:
    tag: str                               # e.g. "Verse 1", "Chorus"
    lines: List[str] = field(default_factory=list)

    def is_instrumental(self) -> bool:
        t = self.tag.lower()
        return any(k in t for k in ("instrumental", "solo", "interlude", "intro", "outro")) and not self.lines


@dataclass
class Lyrics:
    title: str = ""
    sections: List[LyricsSection] = field(default_factory=list)
    language: str = "fr"
    provider: str = ""
    model: str = ""
    raw_text: str = ""

    def to_acestep_text(self) -> str:
        """Render as the tagged, blank-line-separated block ACE-Step expects."""
        blocks: List[str] = []
        for s in self.sections:
            header = f"[{s.tag}]"
            if s.lines:
                blocks.append(header + "\n" + "\n".join(s.lines))
            else:
                blocks.append(header)
        return "\n\n".join(blocks).strip()

    def section_index(self, tag: str) -> Optional[int]:
        for i, s in enumerate(self.sections):
            if s.tag.lower() == tag.lower():
                return i
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "language": self.language,
            "provider": self.provider,
            "model": self.model,
            "sections": [{"tag": s.tag, "lines": s.lines} for s in self.sections],
        }


class LyricsProvider(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    def available(self) -> bool:
        ...

    @abc.abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_tokens: int = 1200,
    ) -> str:
        ...

    def model_id(self) -> str:
        return "unknown"

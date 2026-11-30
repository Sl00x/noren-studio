"""JSON-backed persona store (no DB required yet)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from ..config import settings
from .models import Persona, SongHistoryEntry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PersonaStore:
    def __init__(self, directory: Optional[Path] = None):
        self.dir = Path(directory or (settings.data_dir / "personas"))
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, persona_id: str) -> Path:
        return self.dir / f"{persona_id}.json"

    def exists(self, persona_id: str) -> bool:
        return self._path(persona_id).exists()

    def list(self) -> List[Persona]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(Persona.from_dict(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return out

    def get(self, persona_id: str) -> Persona:
        path = self._path(persona_id)
        if not path.exists():
            raise KeyError(f"Persona '{persona_id}' not found")
        return Persona.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, persona: Persona) -> Persona:
        if not persona.created_at:
            persona.created_at = _now()
        persona.updated_at = _now()
        self._path(persona.id).write_text(
            json.dumps(persona.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return persona

    def add_history(self, persona_id: str, entry: SongHistoryEntry) -> Persona:
        persona = self.get(persona_id)
        if not entry.created_at:
            entry.created_at = _now()
        persona.song_history.append(entry)
        return self.save(persona)

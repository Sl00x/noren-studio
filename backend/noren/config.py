"""
Central configuration for NØREN STUDIO.

Paths are resolved relative to the project root so the app is portable.
All values can be overridden via environment variables (NOREN_*).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> Path:
    # backend/noren/config.py -> project root is two parents up from backend/
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path = field(default_factory=_project_root)

    # --- ACE-Step engine location ---
    engine_repo: Path = field(
        default_factory=lambda: _project_root() / "engines" / "ACE-Step-1.5"
    )

    # --- Model selection (16GB VRAM tier: turbo DiT + 1.7B LM) ---
    dit_model: str = os.environ.get("NOREN_DIT_MODEL", "acestep-v15-turbo")
    lm_model: str = os.environ.get("NOREN_LM_MODEL", "acestep-5Hz-lm-1.7B")

    # --- Runtime ---
    device: str = os.environ.get("NOREN_DEVICE", "auto")
    offload_to_cpu: bool = os.environ.get("NOREN_OFFLOAD", "0") == "1"
    # On Windows nano-vllm/Triton are unavailable -> use the PyTorch LM backend
    # directly to skip a failing vllm probe. Elsewhere default to vllm.
    lm_backend: str = os.environ.get(
        "NOREN_LM_BACKEND", "pt" if sys.platform == "win32" else "vllm"
    )

    # --- Lyrics LLM (local, configurable; no mandatory provider) ---
    lyrics_provider: str = os.environ.get("NOREN_LYRICS_PROVIDER", "ollama")  # ollama | openai_compat
    ollama_host: str = os.environ.get("NOREN_OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_model: str = os.environ.get("NOREN_OLLAMA_MODEL", "mistral-small:latest")
    # OpenAI-compatible endpoint (LM Studio, llama.cpp server, vLLM, OpenRouter...)
    openai_base_url: str = os.environ.get("NOREN_OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
    openai_api_key: str = os.environ.get("NOREN_OPENAI_API_KEY", "")
    openai_model: str = os.environ.get("NOREN_OPENAI_MODEL", "local-model")

    # --- Data layout (NØREN-owned, separate from the engine's own output/) ---
    data_dir: Path = field(default_factory=lambda: _project_root() / "data")

    @property
    def checkpoint_dir(self) -> Path:
        return self.engine_repo / "checkpoints"

    @property
    def tracks_dir(self) -> Path:
        return self.data_dir / "tracks"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "noren.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.tracks_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()

"""
Ollama provider (local, default). Talks to the Ollama HTTP server with the
stdlib only (no extra dependencies).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..base import LyricsProvider


class OllamaProvider(LyricsProvider):
    name = "ollama"

    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "mistral-small:latest"):
        self.host = host.rstrip("/")
        self.model = model

    def model_id(self) -> str:
        return self.model

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=4) as r:
                data = json.loads(r.read().decode("utf-8"))
            names = {m.get("name") for m in data.get("models", [])}
            return self.model in names or not self.model
        except Exception:
            return False

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_tokens: int = 1200,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
            },
        }
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama request failed: {e}") from e
        return (data.get("message") or {}).get("content", "").strip()

    def stream(self, system: str, user: str, temperature: float = 0.85,
               top_p: float = 0.9, max_tokens: int = 1400):
        """Yield text chunks as Ollama generates (NDJSON stream)."""
        payload = {
            "model": self.model, "stream": True,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "options": {"temperature": temperature, "top_p": top_p, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                chunk = (obj.get("message") or {}).get("content", "")
                if chunk:
                    yield chunk
                if obj.get("done"):
                    break

    def stop_model(self) -> None:
        """Ask Ollama to unload the model now (frees VRAM before music gen)."""
        payload = {"model": self.model, "keep_alive": 0, "messages": []}
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30):
                pass
        except Exception:
            pass

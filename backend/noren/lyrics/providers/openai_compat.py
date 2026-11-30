"""
OpenAI-compatible provider (LM Studio, llama.cpp server, vLLM, OpenRouter...).
Configurable base_url + optional api key. Stdlib only.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..base import LyricsProvider


class OpenAICompatProvider(LyricsProvider):
    name = "openai_compat"

    def __init__(self, base_url: str, model: str = "local-model", api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def model_id(self) -> str:
        return self.model

    def available(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url + "/models", method="GET")
            if self.api_key:
                req.add_header("Authorization", f"Bearer {self.api_key}")
            with urllib.request.urlopen(req, timeout=4):
                return True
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
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"OpenAI-compatible request failed: {e}") from e
        return data["choices"][0]["message"]["content"].strip()

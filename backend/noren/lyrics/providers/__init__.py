"""Pluggable local-LLM providers for the lyrics engine."""

from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

__all__ = ["OllamaProvider", "OpenAICompatProvider"]

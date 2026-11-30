# NØREN STUDIO

Local, offline-first AI music generation studio built around **[ACE-Step 1.5](https://github.com/ace-step/ACE-Step)**. NØREN wraps the ACE-Step engine with a persona system, lyrics generation, voice-identity consistency, LoRA training, audio mastering, and cover-art generation — all running on local models (tuned for a 16 GB VRAM tier).

> This repository contains **the NØREN source code only**. The ACE-Step engine, model checkpoints, trained LoRA adapters, and generated audio/visual outputs are large binary artifacts and are **not** tracked here (see [Setup](#setup)).

## Features

- 🎵 **Music generation** — orchestrates the ACE-Step turbo DiT + 1.7B LM pipeline.
- 🧑‍🎤 **Persona system** — build and persist an artist persona with a consistent voice identity (`noren/persona/`).
- ✍️ **Lyrics** — local LLM lyrics via Ollama or any OpenAI-compatible endpoint (`noren/lyrics/`).
- 🎚️ **Audio** — analysis, loudness-normalized mastering, vocal diagnostics, stems handoff (`noren/audio/`).
- 🎛️ **LoRA** — dataset builder, training and evaluation for voice adapters (`noren/lora/`, `scripts/`).
- 🖼️ **Visual** — cover art and portrait generation (`noren/visual/`).
- 🌐 **API + desktop** — FastAPI backend (`noren/api/`) with a `pywebview` desktop shell (`noren/desktop.py`).

## Project layout

```
noren-studio/
├── backend/
│   ├── pyproject.toml        # the installable `noren` package
│   ├── noren/
│   │   ├── api/              # FastAPI app + static UI
│   │   ├── audio/            # analysis, mastering, diagnostics, handoff
│   │   ├── db/               # SQLAlchemy async models + session
│   │   ├── engines/          # ACE-Step engine adapter
│   │   ├── jobs/             # generation pipeline + worker
│   │   ├── lora/             # dataset + training
│   │   ├── lyrics/           # LLM lyrics providers
│   │   ├── persona/          # persona builder + voice embedding
│   │   ├── visual/           # cover / portrait generation
│   │   └── config.py         # NOREN_* environment configuration
│   └── scripts/              # CLI demos & LoRA build/eval tools
├── data/                     # (ignored) tracks, LoRA adapters, personas, outputs
└── engines/ACE-Step-1.5/     # (ignored) the ACE-Step engine + checkpoints
```

## Setup

NØREN is installed **into the shared ACE-Step `uv` environment**: the heavy ML dependencies
(torch, acestep, soundfile, fastapi, uvicorn, …) come from that environment, and only the
NØREN-specific extras are declared in `backend/pyproject.toml`.

1. **Clone ACE-Step 1.5** and download its checkpoints into `engines/ACE-Step-1.5/` (see the
   [ACE-Step repo](https://github.com/ace-step/ACE-Step)).
2. **Install NØREN** into that environment:
   ```bash
   cd backend
   uv pip install -e .
   ```
3. **Configure** — copy `.env.example` to `.env` and adjust as needed:
   ```bash
   cp .env.example .env
   ```
   All settings are `NOREN_*` environment variables (see `backend/noren/config.py`).

## Running

```bash
# API server
python -m noren.server

# Desktop shell (pywebview)
python -m noren.desktop
```

The `backend/scripts/` directory contains standalone demos (`noren_full_song.py`,
`noren_lyrics_demo.py`, `noren_persona_demo.py`, `noren_lora_train.py`, …).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `NOREN_DIT_MODEL` | `acestep-v15-turbo` | Diffusion transformer checkpoint |
| `NOREN_LM_MODEL` | `acestep-5Hz-lm-1.7B` | Language model checkpoint |
| `NOREN_DEVICE` | `auto` | Compute device |
| `NOREN_OFFLOAD` | `0` | Offload to CPU (`1` to enable) |
| `NOREN_LM_BACKEND` | `pt` (Win) / `vllm` | LM backend |
| `NOREN_LYRICS_PROVIDER` | `ollama` | `ollama` or `openai_compat` |
| `NOREN_OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `NOREN_OLLAMA_MODEL` | `mistral-small:latest` | Ollama model |
| `NOREN_OPENAI_BASE_URL` | `http://127.0.0.1:1234/v1` | OpenAI-compatible endpoint |
| `NOREN_OPENAI_API_KEY` | _(empty)_ | API key for the above (keep in `.env`) |
| `NOREN_OPENAI_MODEL` | `local-model` | OpenAI-compatible model name |

## License

ACE-Step and its model weights are governed by their own upstream licenses. NØREN source in
this repository is provided as-is; add a `LICENSE` file to formalize terms.

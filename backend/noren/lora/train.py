"""
Wrappers around the official Side-Step CLI (`engines/ACE-Step-1.5/train.py`) for
preprocessing a dataset into tensors and training a LoRA adapter.

We shell out to the repo's train.py (same venv, repo cwd) so we use the OFFICIAL
training path rather than reimplementing it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from ..config import settings

_TRAIN = settings.engine_repo / "train.py"


def _run(cmd: List[str]) -> int:
    # Run from the PROJECT ROOT so the trainer's safe-path sandbox (rooted at
    # cwd) accepts both the engine checkpoints and our data/ paths.
    print("[lora] $", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(settings.project_root))
    return proc.returncode


def run_preprocess(
    dataset_json: str,
    tensor_dir: str,
    variant: str = "sft",
    max_duration: float = 60.0,
) -> bool:
    """Preprocess a dataset JSON into .pt tensors. `--preprocess` lives under the
    `fixed` subcommand, which also requires --dataset-dir/--output-dir at parse
    time (ignored for preprocessing) — so we pass tensor_dir as placeholders."""
    Path(tensor_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(_TRAIN), "--plain", "--yes", "fixed", "--preprocess",
        "--dataset-json", dataset_json,
        "--tensor-output", tensor_dir,
        "--checkpoint-dir", str(settings.checkpoint_dir),
        "--model-variant", variant,
        "--max-duration", str(max_duration),
        "--dataset-dir", tensor_dir,   # placeholder (required by parser)
        "--output-dir", tensor_dir,    # placeholder (required by parser)
    ]
    return _run(cmd) == 0


def run_training(
    tensor_dir: str,
    output_dir: str,
    variant: str = "sft",
    adapter_type: str = "lora",
    epochs: int = 120,
    rank: int = 32,
    alpha: int = 64,
    learning_rate: float = 1e-4,
    shift: float = 1.0,            # base/sft = 1.0, turbo = 3.0
    num_inference_steps: int = 50,  # sft = 50
    save_every: int = 20,
    gradient_checkpointing: bool = True,
    offload_encoder: bool = True,
    extra_args: Optional[List[str]] = None,
) -> bool:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(_TRAIN), "--plain", "--yes", "fixed",
        "--checkpoint-dir", str(settings.checkpoint_dir),
        "--model-variant", variant,
        "--dataset-dir", tensor_dir,
        "--output-dir", output_dir,
        "--adapter-type", adapter_type,
        "--epochs", str(epochs),
        "--rank", str(rank),
        "--alpha", str(alpha),
        "--lr", str(learning_rate),
        "--shift", str(shift),
        "--num-inference-steps", str(num_inference_steps),
        "--save-every", str(save_every),
        "--seed", "42",
    ]
    cmd += ["--gradient-checkpointing"] if gradient_checkpointing else ["--no-gradient-checkpointing"]
    if offload_encoder:
        cmd += ["--offload-encoder"]
    if extra_args:
        cmd += extra_args
    code = _run(cmd)
    # train.py can return 0 even when training aborts, so verify an adapter was saved
    out = Path(output_dir)
    artifacts = list(out.rglob("*.safetensors")) + list(out.rglob("*.bin")) + list(out.rglob("adapter_*"))
    if code != 0:
        print(f"[lora] training exited with code {code}")
        return False
    if not artifacts:
        print(f"[lora] training produced NO adapter artifacts under {out} — treating as failure")
        return False
    return True

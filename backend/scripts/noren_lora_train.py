#!/usr/bin/env python3
"""LoRA step 2: preprocess the NØREN dataset into tensors, then train the adapter."""

import os
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.lora import run_preprocess, run_training

_L = settings.data_dir / "lora"
DATASET_JSON = Path(os.environ.get("NOREN_LORA_DATASET", _L / "noren_dataset" / "dataset.json"))
TENSOR_DIR = Path(os.environ.get("NOREN_LORA_TENSORS", _L / "noren_tensors"))
OUTPUT_DIR = Path(os.environ.get("NOREN_LORA_OUT", _L / "noren_adapter"))
EPOCHS = int(os.environ.get("NOREN_LORA_EPOCHS", "300"))
RANK = int(os.environ.get("NOREN_LORA_RANK", "32"))
ALPHA = int(os.environ.get("NOREN_LORA_ALPHA", "64"))
SAVE_EVERY = int(os.environ.get("NOREN_LORA_SAVE_EVERY", "75"))
MAX_DUR = float(os.environ.get("NOREN_LORA_MAXDUR", "30.0"))
VARIANT = os.environ.get("NOREN_LORA_VARIANT", "sft")
BASE = os.environ.get("NOREN_LORA_BASE", "")  # e.g. xl_sft when VARIANT is the folder name


def main() -> None:
    if not DATASET_JSON.exists():
        print("Run noren_lora_build.py first.")
        raise SystemExit(2)

    existing = list(Path(TENSOR_DIR).glob("*.pt"))
    if existing:
        print(f"=== Reusing {len(existing)} existing tensor files (skip preprocess) ===")
    else:
        print("=== Preprocessing dataset -> tensors ===")
        t0 = time.time()
        ok = run_preprocess(str(DATASET_JSON), str(TENSOR_DIR), variant=VARIANT, max_duration=MAX_DUR)
        print(f"preprocess {'OK' if ok else 'FAILED'} in {time.time()-t0:.1f}s")
        if not ok:
            raise SystemExit(3)
        existing = list(Path(TENSOR_DIR).glob("*.pt"))
        print(f"tensor files: {len(existing)}")
    if not existing:
        print("No .pt tensors produced — aborting.")
        raise SystemExit(4)

    print("\n=== Training LoRA (sft, fixed) ===")
    t0 = time.time()
    print(f"variant={VARIANT} epochs={EPOCHS} rank={RANK} alpha={ALPHA} out={OUTPUT_DIR}")
    ok = run_training(
        tensor_dir=str(TENSOR_DIR),
        output_dir=str(OUTPUT_DIR),
        variant=VARIANT,
        adapter_type="lora",
        epochs=EPOCHS,
        rank=RANK,
        alpha=ALPHA,
        learning_rate=1e-4,
        shift=1.0,
        num_inference_steps=50,
        save_every=SAVE_EVERY,
        gradient_checkpointing=True,
        offload_encoder=True,
        extra_args=(["--base-model", BASE] if BASE else None),
    )
    print(f"\ntraining {'OK' if ok else 'FAILED'} in {time.time()-t0:.1f}s")
    if ok:
        outs = sorted(str(p) for p in Path(OUTPUT_DIR).rglob("*") if p.is_file())
        print(f"adapter artifacts under {OUTPUT_DIR}:")
        for o in outs[:40]:
            print("  ", o)


if __name__ == "__main__":
    main()

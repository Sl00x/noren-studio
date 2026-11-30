#!/usr/bin/env python3
"""NØREN visual: character portraits (studio + hooded street), realism-finished."""

import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.visual import finish_photo, generate_image, street_hooded, studio_portrait

OUT = settings.data_dir / "visual" / "portraits_v2"

SHOTS = [
    ("studio_a", studio_portrait(), 896, 1152, 11),
    ("studio_b", studio_portrait("warm tungsten light, color"), 896, 1152, 23),
    ("street_a", street_hooded(), 1024, 1024, 5),
    ("street_b", street_hooded("seen from the side, profile, breath visible in cold air"), 1024, 1024, 42),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading FLUX…", flush=True)
    for name, prompt, w, h, seed in SHOTS:
        t0 = time.time()
        out = OUT / f"noren_{name}.png"
        try:
            img = generate_image(prompt, width=w, height=h, steps=4, seed=seed)
            finish_photo(img, out_path=str(out))   # grain + micro-sharpen -> less "AI"
            print(f"[OK] {name} (seed {seed}) in {time.time()-t0:.1f}s -> {out}", flush=True)
        except Exception as e:
            print(f"[FAIL] {name}: {e!r}", flush=True)
    print("Done:", OUT)


if __name__ == "__main__":
    main()

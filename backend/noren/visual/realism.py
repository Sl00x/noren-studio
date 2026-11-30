"""
Photographic 'finish' pass to fight the FLUX AI-smooth look: micro-sharpening,
fine luminance film grain, and a touch of contrast. Pure Pillow + numpy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def finish_photo(image: Union[str, Image.Image], out_path: Optional[str] = None,
                 grain: float = 0.028, sharpen_percent: int = 130,
                 sharpen_radius: float = 1.6, contrast: float = 1.05) -> Image.Image:
    img = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    # micro-detail (counteracts the airbrushed look)
    img = img.filter(ImageFilter.UnsharpMask(radius=sharpen_radius, percent=sharpen_percent, threshold=2))
    # fine luminance film grain
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0.0, grain * 255.0, arr.shape[:2])[:, :, None]
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img

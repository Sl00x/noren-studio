"""
Single-cover compositor: take a generated artwork + title/artist and lay down
clean, hit-single-style typography (bold, minimal, high-contrast) with a legibility
gradient. Pure Pillow (no model). Outputs a square master + optional 9:16 story.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageFilter

_FONTS_BOLD = [
    r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\Impact.ttf",
]
_FONTS_REG = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    for c in (_FONTS_BOLD if bold else _FONTS_REG):
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _square(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return img.resize((size, size), Image.LANCZOS)


def _tracked(draw, xy, text, font, fill, tracking=0):
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + tracking


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_cover(base_image: str, title: str, artist: str = "NØREN",
               out_path: Optional[str] = None, size: int = 1600,
               also_story: bool = False) -> dict:
    img = _square(Image.open(base_image), size)

    # bottom legibility gradient
    grad = Image.new("L", (1, size), 0)
    for y in range(size):
        t = max(0.0, (y - size * 0.45) / (size * 0.55))
        grad.putpixel((0, y), int(225 * (t ** 1.5)))
    grad = grad.resize((size, size))
    black = Image.new("RGB", (size, size), (0, 0, 0))
    img = Image.composite(black, img, grad)

    d = ImageDraw.Draw(img)
    m = int(size * 0.07)
    # artist (top, uppercase, tracked)
    af = _font(int(size * 0.045), bold=True)
    _tracked(d, (m, m), artist.upper(), af, (255, 255, 255), tracking=int(size * 0.012))
    # title (bottom, big bold, wrapped)
    tf = _font(int(size * 0.11), bold=True)
    lines = _wrap(d, title.upper(), tf, size - 2 * m)
    lh = int(size * 0.12)
    y = size - m - lh * len(lines)
    for ln in lines:
        d.text((m, y), ln, font=tf, fill=(255, 255, 255))
        y += lh

    out_path = out_path or str(Path(base_image).with_name(Path(base_image).stem + "_cover.png"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    result = {"cover": out_path}

    if also_story:  # 9:16 for reels/stories
        sh = int(size * 16 / 9)
        story = Image.new("RGB", (size, sh), (8, 9, 12))
        story.paste(img, (0, (sh - size) // 2))
        sp = str(Path(out_path).with_name(Path(out_path).stem + "_story.png"))
        story.save(sp)
        result["story"] = sp
    return result

"""
NØREN visual identity + prompt builders (single covers, character portrait).

NØREN is an ORIGINAL FICTIONAL artist, designed from mood/look references (long
dark hair, mustache + goatee, neck tattoos incl. "27", hoop earring; nocturnal
hooded-masked Paris styling). We use the genre's visual CODES — NOT any real
artist's likeness or existing artwork.

Realism note: FLUX-schnell tends to over-smooth skin. We fight the "AI look" with
raw-photo prompting (pores, grain, sharp eyes, no airbrush) and a neutral, SHARP
framing (little/no heavy bokeh). A grain+sharpen post-pass finishes it.
"""

from __future__ import annotations

# --- NØREN character, based on the look references (original fictional person) ---
NOREN_FACE = (
    "NOREN, original fictional French male rapper, mid-20s: straight dark-brown "
    "shoulder-length hair parted in the middle and tucked behind the ears, thin "
    "mustache with a small soul-patch goatee, light stubble, small silver hoop "
    "earring, fine dark neck tattoos including an old-english number '27', fair "
    "skin with real texture and pores, sharp cheekbones, heavy-lidded melancholic "
    "brooding stare, slightly furrowed brow"
)

# keep this SHORT and at the front-adjacent of prompts so CLIP (77 tok) keeps it
REAL = (
    "raw unretouched 35mm film photograph, Kodak Portra, visible skin pores and "
    "texture, natural imperfections, fine film grain, tack-sharp eyes, candid "
    "photojournalism, no airbrush, no smoothing, not a 3d render"
)


def studio_portrait(extra: str = "") -> str:
    """Sharp studio portrait, like a press/cover headshot (ref 1)."""
    return (f"{NOREN_FACE}. Chest-up studio portrait on a plain charcoal-grey seamless "
            f"backdrop, soft even key light, deep shadows, black-and-white or desaturated, "
            f"everything in sharp focus, {REAL}. {extra}").strip()


def street_hooded(extra: str = "") -> str:
    """Anonymous nocturnal-Paris hooded+masked look (ref 2) — social/brand image."""
    return (f"{NOREN_FACE}. Wearing a black hood up and a black face mask with a small "
            f"star emblem, crossbody bag strap, leaning on a stone bridge parapet at night "
            f"in Paris, wet pavement reflections, Seine and distant Eiffel Tower lights "
            f"softly blurred, cold moody color, sharp on the subject, {REAL}. {extra}").strip()


def cover_prompt(mood: str = "", scene: str = "", with_face: bool = True) -> str:
    """Single-cover artwork with clean negative space for a title (typography added later)."""
    base = scene or ("a lone hooded figure under a streetlight on a rainy Paris boulevard "
                     "at night, reflections on wet asphalt")
    subject = (f"{NOREN_FACE}. " if with_face else "")
    return (f"{subject}{base}, {mood or 'melancholic, nocturnal, cinematic, intimate'}, "
            f"strong composition with clean negative space at the top for a title, "
            f"single cover art, square, {REAL}").strip()

"""
Production handoff for NØREN (user: generative prod isn't commercial — deliver a
clean vocal + a map so a REAL beat can be built in a DAW / from loops).

Bundles, from a validated take:
  - noren_vocal.wav           : isolated NØREN vocal (24-bit) — the topline to produce around
  - noren_instrumental_ref.wav: reference instrumental (separation-derived, NOT a studio stem)
  - chords.mid                : estimated chord progression (block triads) to start from
  - handoff.json              : tempo, key, structure sections, chord list, honest caveats
  - README.txt                : how to use it

Chord estimation is an ESTIMATE (beat-synchronous chroma → triad templates); verify by ear.
Nothing here is presented as a perfect/studio stem.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# --------------------------------------------------------------------------- #
# chord estimation
# --------------------------------------------------------------------------- #
def estimate_chords(y: np.ndarray, sr: int, bpm: float,
                    beats_per_chord: int = 2) -> List[Dict[str, Any]]:
    """Beat-synchronous chord estimate: correlate each chord-window's mean chroma
    against the 24 major/minor triad templates. ESTIMATE — verify by ear."""
    import librosa

    if y.ndim > 1:
        y = y.mean(axis=0)
    y = np.ascontiguousarray(y.astype(np.float32))
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    _, beat_frames = librosa.beat.beat_track(y=y, sr=sr, bpm=bpm if bpm else None)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if len(beat_times) < 2:  # fallback: fixed grid from bpm
        spb = 60.0 / (bpm or 90)
        beat_times = np.arange(0, len(y) / sr, spb)

    # triad templates (root, third, fifth), normalised
    templates = {}
    for r in range(12):
        maj = np.zeros(12); maj[[r, (r + 4) % 12, (r + 7) % 12]] = 1.0
        mino = np.zeros(12); mino[[r, (r + 3) % 12, (r + 7) % 12]] = 1.0
        templates[(r, "maj")] = maj / np.linalg.norm(maj)
        templates[(r, "min")] = mino / np.linalg.norm(mino)

    frames_time = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr)
    out: List[Dict[str, Any]] = []
    for i in range(0, len(beat_times) - 1, beats_per_chord):
        a = beat_times[i]
        b = beat_times[min(i + beats_per_chord, len(beat_times) - 1)]
        if b - a < 0.05:
            continue
        sel = (frames_time >= a) & (frames_time < b)
        if not sel.any():
            continue
        v = chroma[:, sel].mean(axis=1)
        n = np.linalg.norm(v)
        if n < 1e-6:
            continue
        v = v / n
        (root, qual), score = max(((k, float(np.dot(v, t))) for k, t in templates.items()),
                                  key=lambda kv: kv[1])
        name = f"{_NOTE_NAMES[root]}{'m' if qual == 'min' else ''}"
        out.append({"start_s": round(float(a), 2), "end_s": round(float(b), 2),
                    "root": root, "quality": qual, "name": name, "confidence": round(score, 2)})
    # merge consecutive identical chords
    merged: List[Dict[str, Any]] = []
    for c in out:
        if merged and merged[-1]["name"] == c["name"]:
            merged[-1]["end_s"] = c["end_s"]
        else:
            merged.append(dict(c))
    return merged


# --------------------------------------------------------------------------- #
# minimal Standard MIDI File writer (no dependency)
# --------------------------------------------------------------------------- #
def _vlq(n: int) -> bytes:
    if n == 0:
        return b"\x00"
    buf = []
    while n:
        buf.append(n & 0x7F)
        n >>= 7
    buf.reverse()
    return bytes([b | 0x80 for b in buf[:-1]] + [buf[-1]])


def write_chords_midi(chords: List[Dict[str, Any]], bpm: float, path: str,
                      base_octave: int = 4) -> str:
    """Write block-triad chords as a type-0 SMF. base_octave 4 => roots around C4=60."""
    tpq = 480
    events = bytearray()
    # tempo meta
    mpq = int(60_000_000 / (bpm or 90))
    events += _vlq(0) + b"\xFF\x51\x03" + struct.pack(">I", mpq)[1:]
    spb = 60.0 / (bpm or 90)
    prev_end_ticks = 0
    for c in chords:
        root = 12 * base_octave + c["root"]          # e.g. octave 4 -> 60 = C4
        third = root + (4 if c["quality"] == "maj" else 3)
        notes = [root, third, root + 7]
        start_t = int(round(c["start_s"] / spb * tpq))
        dur_t = max(tpq // 2, int(round((c["end_s"] - c["start_s"]) / spb * tpq)))
        delta_on = max(0, start_t - prev_end_ticks)
        for j, nt in enumerate(notes):                 # note-ons (chord stacked at same time)
            events += _vlq(delta_on if j == 0 else 0) + bytes([0x90, nt, 70])
        for j, nt in enumerate(notes):                 # note-offs
            events += _vlq(dur_t if j == 0 else 0) + bytes([0x80, nt, 0])
        prev_end_ticks = start_t + dur_t
    events += _vlq(0) + b"\xFF\x2F\x00"                 # end of track
    track = b"MTrk" + struct.pack(">I", len(events)) + bytes(events)
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    Path(path).write_bytes(header + track)
    return path


# --------------------------------------------------------------------------- #
def write_wav24(y: np.ndarray, sr: int, path: str) -> str:
    data = y.T if (y.ndim > 1 and y.shape[0] < y.shape[1]) else y
    sf.write(path, data, sr, subtype="PCM_24")
    return path


def build_handoff(vocal: np.ndarray, instrumental: np.ndarray, sr: int,
                  analysis: Dict[str, Any], lyrics: str, out_dir: str,
                  basename: str = "noren") -> Dict[str, Any]:
    """Assemble the handoff bundle. `analysis` is an AnalysisReport.to_dict()."""
    from .vocal_diagnostics import _section_map

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    bpm = analysis.get("bpm") or 90
    key = analysis.get("key", "")
    dur = analysis.get("duration_s") or (vocal.shape[-1] / sr)

    v_path = write_wav24(vocal, sr, str(out / f"{basename}_vocal.wav"))
    i_path = write_wav24(instrumental, sr, str(out / f"{basename}_instrumental_ref.wav"))
    chords = estimate_chords(vocal if vocal.ndim == 1 else vocal.mean(0), sr, bpm)
    # chords from the FULL mix are more reliable than from the lead vocal alone:
    mix = (vocal + instrumental) if vocal.shape == instrumental.shape else vocal
    chords = estimate_chords(mix if mix.ndim == 1 else mix.mean(0), sr, bpm)
    mid_path = write_chords_midi(chords, bpm, str(out / f"{basename}_chords.mid"))
    sections = _section_map(lyrics, float(dur), [])

    report = {
        "tempo_bpm": bpm, "key": key, "duration_s": round(float(dur), 1),
        "sections": sections, "chords": chords,
        "files": {"vocal": v_path, "instrumental_ref": i_path, "chords_midi": mid_path},
        "caveats": [
            "La voix isolée est issue d'une séparation/extraction — proche de l'original "
            "mais PAS une piste studio d'origine.",
            "Les accords sont ESTIMÉS (chroma→triades) — à vérifier/ajuster à l'oreille.",
            "L'instrumentale de référence est indicative ; l'objectif est d'en produire une nouvelle.",
        ],
    }
    (out / f"{basename}_handoff.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = _readme(basename, bpm, key, dur, chords, sections)
    (out / "README.txt").write_text(readme, encoding="utf-8")
    report["files"]["report"] = str(out / f"{basename}_handoff.json")
    report["files"]["readme"] = str(out / "README.txt")
    return report


def _readme(basename, bpm, key, dur, chords, sections) -> str:
    prog = "  ".join(c["name"] for c in chords[:16]) + (" ..." if len(chords) > 16 else "")
    lines = [
        "NØREN — PRODUCTION HANDOFF",
        "=" * 40, "",
        f"Tempo    : {bpm} BPM",
        f"Tonalité : {key}",
        f"Durée    : {dur:.0f} s", "",
        "Fichiers :",
        f"  {basename}_vocal.wav            — voix NØREN isolée (24-bit) : produis AUTOUR",
        f"  {basename}_instrumental_ref.wav — instru de référence (séparation, indicative)",
        f"  {basename}_chords.mid           — progression d'accords estimée (point de départ)",
        f"  {basename}_handoff.json         — toutes les données (sections, accords, tempo)", "",
        f"Progression (estimée) : {prog}", "",
        "Structure (fenêtres proportionnelles aux blocs de paroles) :",
    ]
    for s in sections:
        lines.append(f"  {s['name']:<14} {s['start_s']:>6.1f}s → {s['end_s']:.1f}s")
    lines += ["",
              "Méthode conseillée : importe le vocal dans ton DAW au tempo ci-dessus,",
              "charge chords.mid comme guide, puis construis une prod (loops/VSTi) calée",
              "au tempo et à la tonalité. La voix est la topline ; garde-la devant au mix.",
              "",
              "NB : accords estimés + voix séparée = points de départ, pas des vérités. Juge à l'oreille."]
    return "\n".join(lines)

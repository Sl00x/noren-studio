"""
Export mastered audio to delivery formats (spec §7 "Export") + technical report.

- WAV  : 24-bit PCM, high quality
- FLAC : lossless
- MP3  : 320 kb/s (via FFmpeg)
Plus a machine-readable (.json) and human-readable (.txt) mastering report.

NOTE: ACE-Step outputs a stereo MIX only. True multitrack stems are NOT produced
here; optional vocal/instrumental SEPARATION (Demucs) can be added later and will
be labelled as separation-derived, never as original stems.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf


def _to_samples_first(y: np.ndarray) -> np.ndarray:
    # internal format is (channels, samples); soundfile wants (samples, channels)
    return y.T if y.ndim == 2 else y


def write_wav(y: np.ndarray, sr: int, path: str, subtype: str = "PCM_24") -> str:
    sf.write(path, _to_samples_first(y), sr, subtype=subtype)
    return path


def write_flac(y: np.ndarray, sr: int, path: str) -> str:
    sf.write(path, _to_samples_first(y), sr, format="FLAC", subtype="PCM_24")
    return path


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("FFmpeg not found on PATH — cannot export MP3.")
    return exe


def write_mp3_320(y: np.ndarray, sr: int, path: str) -> str:
    with tempfile.TemporaryDirectory() as td:
        tmp = str(Path(td) / "tmp.wav")
        sf.write(tmp, _to_samples_first(y), sr, subtype="PCM_24")
        cmd = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
               "-i", tmp, "-c:a", "libmp3lame", "-b:a", "320k", path]
        subprocess.run(cmd, check=True)
    return path


def export_all(y: np.ndarray, sr: int, out_dir: str, basename: str) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "wav": write_wav(y, sr, str(out / f"{basename}.wav")),
        "flac": write_flac(y, sr, str(out / f"{basename}.flac")),
    }
    try:
        paths["mp3"] = write_mp3_320(y, sr, str(out / f"{basename}.mp3"))
    except Exception as e:  # MP3 is optional if ffmpeg missing
        paths["mp3_error"] = str(e)
    return paths


def _fmt(v: Any) -> str:
    return "n/a" if v is None else str(v)


def write_report(report: Dict[str, Any], analysis: Dict[str, Any], out_dir: str, basename: str) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"analysis": analysis, "mastering": report}
    json_path = out / f"{basename}.report.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    b, a = report.get("before", {}), report.get("after", {})
    lines: List[str] = []
    lines.append(f"NØREN STUDIO — Rapport de mastering : {basename}")
    lines.append("=" * 56)
    lines.append(f"Source        : {report.get('source_path', '')}")
    lines.append(f"Cible loudness : {report.get('target_lufs')} LUFS | plafond {report.get('ceiling_dbtp')} dBTP")
    lines.append("")
    lines.append("Analyse source :")
    lines.append(f"  durée {_fmt(analysis.get('duration_s'))}s | {_fmt(analysis.get('sample_rate'))} Hz "
                 f"| {_fmt(analysis.get('channels'))} ch")
    lines.append(f"  BPM ~{_fmt(analysis.get('bpm'))} | tonalité {_fmt(analysis.get('key'))} "
                 f"(conf {_fmt(round(analysis.get('key_confidence', 0), 2))})")
    lines.append(f"  centroïde {_fmt(round(analysis.get('spectral_centroid_hz', 0)))} Hz")
    if analysis.get("issues"):
        lines.append("  signalements : " + "; ".join(analysis["issues"]))
    lines.append("")
    lines.append(f"{'Mesure':<18}{'AVANT':>12}{'APRÈS':>12}")
    for key, label in [("lufs_integrated", "LUFS"), ("true_peak_dbtp", "True peak dBTP"),
                       ("peak_dbfs", "Peak dBFS"), ("rms_dbfs", "RMS dBFS"), ("crest_db", "Crest dB")]:
        lines.append(f"{label:<18}{_fmt(b.get(key)):>12}{_fmt(a.get(key)):>12}")
    lines.append("")
    lines.append("Chaîne appliquée :")
    for s in report.get("chain", []):
        if isinstance(s, dict):   # legacy MasteringChain stage dicts
            params = ", ".join(f"{k}={v}" for k, v in s.items() if k != "stage")
            lines.append(f"  - {s.get('stage')}: {params}" if params else f"  - {s.get('stage')}")
        else:                     # natural_master emits plain-string stage labels
            lines.append(f"  - {s}")
    if report.get("notes"):
        lines.append("")
        lines.append("Notes :")
        for n in report["notes"]:
            lines.append(f"  * {n}")
    txt_path = out / f"{basename}.report.txt"
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "txt": str(txt_path)}

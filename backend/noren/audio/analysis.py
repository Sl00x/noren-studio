"""
Audio analysis (spec §7 "Analyse", §11 QC).

Loads audio, measures level/loudness/true-peak/clipping/silence, estimates BPM
and musical key, and flags dynamics issues. All estimates are reported as
INDICATORS — they are not a judgement of artistic quality.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .report import AnalysisReport

# Krumhansl-Schmuckler key profiles
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _dbfs(x: float) -> float:
    return 20 * math.log10(x) if x > 1e-9 else -999.0


def _load(path: str) -> Tuple[np.ndarray, int]:
    """Return (channels, samples) float32 and sample rate."""
    data, sr = sf.read(path, always_2d=True, dtype="float32")  # (samples, channels)
    return data.T.copy(), sr


def _true_peak_dbtp(y: np.ndarray, sr: int) -> float:
    # 4x oversample per channel, measure inter-sample peaks
    try:
        up = resample_poly(y, 4, 1, axis=-1)
        tp = float(np.max(np.abs(up)))
    except Exception:
        tp = float(np.max(np.abs(y)))
    return _dbfs(tp)


def _silence(mono: np.ndarray, sr: int, thr_db: float = -60.0) -> Tuple[float, float, float]:
    thr = 10 ** (thr_db / 20)
    quiet = np.abs(mono) < thr
    silence_pct = float(np.mean(quiet)) * 100.0
    # leading / trailing silence
    nz = np.where(~quiet)[0]
    if len(nz) == 0:
        return silence_pct, len(mono) / sr, len(mono) / sr
    lead = nz[0] / sr
    tail = (len(mono) - 1 - nz[-1]) / sr
    return silence_pct, float(lead), float(tail)


def _estimate_key(mono: np.ndarray, sr: int) -> Tuple[str, float]:
    import librosa

    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    prof = chroma.mean(axis=1)
    if prof.sum() <= 0:
        return "", 0.0
    prof = prof / prof.sum()
    best_score, best_key = -2.0, ""
    for i in range(12):
        maj = np.corrcoef(np.roll(_KS_MAJOR, i), prof)[0, 1]
        minr = np.corrcoef(np.roll(_KS_MINOR, i), prof)[0, 1]
        if maj > best_score:
            best_score, best_key = maj, f"{_NOTES[i]} major"
        if minr > best_score:
            best_score, best_key = minr, f"{_NOTES[i]} minor"
    return best_key, float(max(0.0, best_score))


def _estimate_bpm(mono: np.ndarray, sr: int):
    import librosa

    try:
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
        t = float(np.atleast_1d(tempo)[0])
        return round(t, 1) if t > 0 else None
    except Exception:
        return None


def analyze(path: str, target_lufs: float = -12.0, ceiling_dbtp: float = -1.0) -> AnalysisReport:
    y, sr = _load(path)
    channels, n = y.shape
    mono = y.mean(axis=0)

    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y**2)))
    rep = AnalysisReport(
        path=path,
        sample_rate=sr,
        channels=channels,
        duration_s=n / sr,
        peak=peak,
        peak_dbfs=_dbfs(peak),
        true_peak_dbtp=_true_peak_dbtp(y, sr),
        rms=rms,
        rms_dbfs=_dbfs(rms),
        crest_db=_dbfs(peak) - _dbfs(rms) if rms > 0 else 0.0,
    )

    # clipping (>= -0.1 dBFS counts as a clipped sample)
    clip_thr = 10 ** (-0.1 / 20)
    clipped = int(np.sum(np.abs(y) >= clip_thr))
    rep.clipping_samples = clipped
    rep.clipping_pct = 100.0 * clipped / (channels * n)
    rep.is_clipping = rep.true_peak_dbtp > 0.0 or clipped > (channels * n * 0.0001)

    rep.silence_pct, rep.lead_silence_s, rep.tail_silence_s = _silence(mono, sr)

    # LUFS (ITU-R BS.1770 via pyloudnorm)
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        rep.lufs_integrated = float(meter.integrated_loudness(y.T))  # (samples, channels)
    except Exception:
        rep.lufs_integrated = None

    rep.bpm = _estimate_bpm(mono, sr)
    rep.key, rep.key_confidence = _estimate_key(mono, sr)

    try:
        import librosa

        rep.spectral_centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=mono, sr=sr)))
        rep.spectral_rolloff_hz = float(np.mean(librosa.feature.spectral_rolloff(y=mono, sr=sr)))
    except Exception:
        pass

    # --- dynamics / quality flags (indicators only) ---
    if rep.is_clipping:
        rep.issues.append("clipping / inter-sample peaks over 0 dBTP")
    if rep.true_peak_dbtp > ceiling_dbtp:
        rep.issues.append(f"true peak {rep.true_peak_dbtp:.1f} dBTP above ceiling {ceiling_dbtp:.1f}")
    if rep.lufs_integrated is not None and rep.lufs_integrated < target_lufs - 3:
        rep.issues.append(f"quieter than target ({rep.lufs_integrated:.1f} < {target_lufs:.1f} LUFS)")
    if rep.lufs_integrated is not None and rep.lufs_integrated > target_lufs + 3:
        rep.issues.append(f"louder than target ({rep.lufs_integrated:.1f} > {target_lufs:.1f} LUFS)")
    if 0 < rep.crest_db < 6:
        rep.issues.append(f"low crest factor ({rep.crest_db:.1f} dB) — possibly over-compressed")
    if rep.tail_silence_s > 2.0:
        rep.issues.append(f"{rep.tail_silence_s:.1f}s trailing silence")
    return rep

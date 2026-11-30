"""
Vocal diagnostics for NØREN tracks (user brief §2/§4D/§11).

Honest, measurement-only analysis of the ISOLATED vocal (Demucs) to locate the
passages that actually sound artificial, so they can be fixed AT THE SOURCE with
ACE-Step Repaint — NOT masked with DSP. Every finding carries a confidence and a
timestamp; nothing here is a verdict. We never claim a separated vocal is a studio
stem, and we never fabricate a "human realism score".

Detectors (all on the voiced vocal):
  - stretched_vowel : an unnaturally long, pitch-frozen sustain (the classic
                      "AI stretched vowel" — F0 flat within a few cents for too long)
  - abrupt_pitch    : a hard F0 jump between adjacent voiced frames with no glide
                      (robotic note transition)
  - metallic        : high spectral flatness in the vocal highs (codec sizzle)
  - harsh_sibilance : sibilant-band energy well above the track's own norm

Returns per-passage timestamps + a summary. CPU/GPU (Demucs tries CUDA first).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# config (plain starting points — tune by ear, per the brief)
# --------------------------------------------------------------------------- #
@dataclass
class DiagConfig:
    hop_s: float = 0.032              # ~32 ms frames
    fmin: float = 65.0                # NØREN is a low baritone
    fmax: float = 400.0
    # stretched vowel
    stable_cents: float = 18.0        # F0 std below this = "frozen" pitch
    stretch_min_s: float = 0.90       # frozen for longer than this = suspicious
    # abrupt transition
    jump_cents: float = 320.0         # |ΔF0| between adjacent voiced frames
    # metallic / codec sizzle
    flat_hi_band: tuple = (6000.0, 14000.0)
    flat_thresh: float = 0.42         # spectral flatness in the HF band
    # sibilance
    sib_band: tuple = (5000.0, 9000.0)
    sib_z: float = 2.2                # z-score of sibilant energy vs the vocal's own mean


@dataclass
class Finding:
    type: str
    start_s: float
    end_s: float
    confidence: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "start_s": round(self.start_s, 2),
                "end_s": round(self.end_s, 2), "dur_s": round(self.end_s - self.start_s, 2),
                "confidence": round(self.confidence, 2), "detail": self.detail}


@dataclass
class VocalDiagnostics:
    duration_s: float
    voiced_pct: float
    findings: List[Finding] = field(default_factory=list)
    sections: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        by_type: Dict[str, int] = {}
        for f in self.findings:
            by_type[f.type] = by_type.get(f.type, 0) + 1
        worst = sorted(self.findings, key=lambda f: f.confidence, reverse=True)[:12]
        return {
            "duration_s": round(self.duration_s, 1),
            "voiced_pct": round(self.voiced_pct, 1),
            "counts": by_type,
            "n_findings": len(self.findings),
            "worst": [f.to_dict() for f in worst],
            "sections": self.sections,
            "notes": self.notes,
        }


def _hz_to_cents(f: np.ndarray) -> np.ndarray:
    out = np.full_like(f, np.nan, dtype=float)
    m = f > 0
    out[m] = 1200.0 * np.log2(f[m] / 55.0)   # cents above A1
    return out


def _band_energy(S: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    idx = (freqs >= lo) & (freqs < hi)
    if not idx.any():
        return np.zeros(S.shape[1])
    return S[idx, :].mean(axis=0)


def _spectral_flatness_band(S: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    idx = (freqs >= lo) & (freqs < hi)
    if not idx.any():
        return np.zeros(S.shape[1])
    band = S[idx, :] + 1e-10
    gmean = np.exp(np.log(band).mean(axis=0))
    amean = band.mean(axis=0)
    return gmean / (amean + 1e-10)


def _merge(frames: np.ndarray, times: np.ndarray, hop_s: float, gap_frames: int = 2) -> List[tuple]:
    """Merge True runs (with a small gap tolerance) into (start_s, end_s) spans."""
    spans = []
    i, n = 0, len(frames)
    while i < n:
        if not frames[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j + 1 < n and (frames[j + 1] or gap < gap_frames):
            if frames[j + 1]:
                gap = 0
            else:
                gap += 1
            j += 1
        spans.append((times[i], times[min(j, n - 1)] + hop_s))
        i = j + 1
    return spans


def analyze_vocal(vocal: np.ndarray, sr: int, cfg: Optional[DiagConfig] = None,
                  lyrics: str = "") -> VocalDiagnostics:
    import librosa

    cfg = cfg or DiagConfig()
    if vocal.ndim > 1:
        vocal = vocal.mean(axis=0)
    vocal = np.ascontiguousarray(vocal.astype(np.float32))
    dur = len(vocal) / sr
    hop = max(1, int(cfg.hop_s * sr))

    # F0 + voiced flags (pyin: real probabilistic pitch tracker)
    f0, voiced, vprob = librosa.pyin(vocal, fmin=cfg.fmin, fmax=cfg.fmax, sr=sr,
                                     hop_length=hop, fill_na=0.0)
    f0 = np.nan_to_num(f0, nan=0.0)
    voiced = np.nan_to_num(voiced, nan=0.0).astype(bool)
    times = np.arange(len(f0)) * hop / sr
    cents = _hz_to_cents(f0)

    # magnitude spectrogram for spectral features (shared hop)
    S = np.abs(librosa.stft(vocal, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    # align frame counts
    nf = min(len(f0), S.shape[1])
    f0, voiced, cents, times = f0[:nf], voiced[:nf], cents[:nf], times[:nf]
    S = S[:, :nf]

    diag = VocalDiagnostics(duration_s=dur, voiced_pct=100.0 * float(voiced.mean()))
    findings: List[Finding] = []

    # ---- stretched vowels: long voiced runs with frozen pitch ----
    win = max(3, int(0.25 / cfg.hop_s))   # ~0.25 s local window
    for (a, b) in _merge(voiced, times, cfg.hop_s, gap_frames=1):
        ia = int(a * sr / hop); ib = int(b * sr / hop)
        seg = cents[ia:ib]
        seg = seg[np.isfinite(seg)]
        if len(seg) < win or (b - a) < cfg.stretch_min_s:
            continue
        # rolling std over the run; a frozen sustain has low std for a long stretch
        stds = np.array([seg[k:k + win].std() for k in range(0, len(seg) - win, max(1, win // 2))])
        frozen = stds < cfg.stable_cents
        if frozen.mean() > 0.7:
            conf = float(min(1.0, (b - a) / cfg.stretch_min_s / 2.0) * (1.0 - stds.mean() / cfg.stable_cents))
            findings.append(Finding("stretched_vowel", a, b, max(0.3, conf),
                                    f"pitch gelé ~{(b-a):.1f}s (std {stds.mean():.0f} cents)"))

    # ---- abrupt pitch jumps between adjacent voiced frames ----
    for k in range(1, nf):
        if voiced[k] and voiced[k - 1] and f0[k] > 0 and f0[k - 1] > 0:
            dc = abs(cents[k] - cents[k - 1])
            if dc > cfg.jump_cents:
                conf = float(min(1.0, dc / (cfg.jump_cents * 2)))
                findings.append(Finding("abrupt_pitch", times[k - 1], times[k] + cfg.hop_s, conf,
                                        f"saut {dc:.0f} cents sans glissé"))

    # ---- metallic / codec sizzle: HF spectral flatness while voiced ----
    flat = _spectral_flatness_band(S, freqs, *cfg.flat_hi_band)
    metal = voiced & (flat > cfg.flat_thresh)
    for (a, b) in _merge(metal, times, cfg.hop_s, gap_frames=2):
        if (b - a) < 0.12:
            continue
        seg = flat[int(a * sr / hop):int(b * sr / hop)]
        conf = float(min(1.0, (seg.mean() - cfg.flat_thresh) / (1 - cfg.flat_thresh) + 0.3))
        findings.append(Finding("metallic", a, b, conf, f"aigus métalliques (flatness {seg.mean():.2f})"))

    # ---- harsh sibilance: sibilant-band energy spikes vs the vocal's own norm ----
    sib = _band_energy(S, freqs, *cfg.sib_band)
    v_sib = sib[voiced]
    if len(v_sib) > 10 and v_sib.std() > 0:
        z = (sib - v_sib.mean()) / (v_sib.std() + 1e-9)
        harsh = voiced & (z > cfg.sib_z)
        for (a, b) in _merge(harsh, times, cfg.hop_s, gap_frames=1):
            if (b - a) < 0.06:
                continue
            seg = z[int(a * sr / hop):int(b * sr / hop)]
            conf = float(min(1.0, (seg.max() - cfg.sib_z) / cfg.sib_z + 0.3))
            findings.append(Finding("harsh_sibilance", a, b, conf, f"sifflante (z={seg.max():.1f})"))

    findings.sort(key=lambda f: f.start_s)
    diag.findings = findings

    # ---- coarse section map (time-proportional to the lyric blocks) ----
    diag.sections = _section_map(lyrics, dur, findings)
    diag.notes.append("Diagnostic de mesure, pas un verdict : juge chaque passage à l'oreille (A/B).")
    diag.notes.append("Voix isolée par Demucs (approximative) — ce n'est PAS une piste studio d'origine.")
    return diag


def _section_map(lyrics: str, dur: float, findings: List[Finding]) -> List[Dict[str, Any]]:
    """Map lyric blocks ([Intro]/[Verse]/[Chorus]/...) to coarse time windows by
    proportional length, then attach the findings that fall in each. Honest caveat:
    this is NOT forced alignment — timings are proportional estimates."""
    import re
    blocks = re.findall(r"\[([^\]]+)\]", lyrics or "")
    if not blocks:
        # fall back to fifths of the song
        blocks = ["début", "couplet 1", "milieu", "couplet 2", "fin"]
    parts = lyrics.split("[") if lyrics else []
    # weight by text length of each block (more lines ~ more time)
    weights = []
    if lyrics and len(parts) > 1:
        for seg in parts[1:]:
            body = seg.split("]", 1)[1] if "]" in seg else seg
            weights.append(max(1, len(body.strip())))
    if len(weights) != len(blocks) or not weights:
        weights = [1] * len(blocks)
    total = float(sum(weights))
    out, t = [], 0.0
    for name, w in zip(blocks, weights):
        seg_dur = dur * w / total
        a, b = t, t + seg_dur
        hits = [f.to_dict() for f in findings if a <= f.start_s < b]
        out.append({"name": name, "start_s": round(a, 1), "end_s": round(b, 1),
                    "n_findings": len(hits),
                    "types": sorted({h["type"] for h in hits})})
        t = b
    return out


def diagnose_file(in_path: str, lyrics: str = "", use_separation: bool = True
                  ) -> Dict[str, Any]:
    """Full diagnostic from an audio file. Isolates the vocal (Demucs) when possible,
    else analyses the mix and says so."""
    from .natural_master import _load_cs, separate_stems
    y, sr = _load_cs(in_path)
    src = "vocal (demucs)"
    used = y
    if use_separation:
        try:
            vocals, _instr, sr2 = separate_stems(y, sr)
            used, sr = vocals, sr2
        except Exception as e:
            src = "mix (séparation indisponible)"
    else:
        src = "mix"
    diag = analyze_vocal(used, sr, lyrics=lyrics)
    d = diag.to_dict()
    d["analyzed_source"] = src
    return d

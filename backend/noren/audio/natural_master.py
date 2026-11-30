"""
Vocal-aware "natural" mastering (spec §7, user request: make the voice human, not
robotic, with a pro-grade sound).

Idea of a mastering engineer: the "robotic at the end of words" artifact lives in
the HIGH frequencies of the VOCAL (neural-codec sizzle on decays/sibilants). So we
isolate the voice (Demucs), dynamically tame those harsh highs (de-ess) + a gentle
high-shelf cut, add subtle analog warmth (soft saturation that masks digital grit),
keep the instrumental clean, recombine, then a transparent, true-peak-safe bus
master. This REDUCES — does not eliminate — model artifacts; judge by ear.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

from .mastering import _lufs, _measure, _true_peak_lin


@dataclass
class NaturalConfig:
    # vocal de-harsh / de-ess
    deess_freq: float = 5200.0       # Hz, start of the harsh/sibilant/robotic band
    deess_amount: float = 0.8        # 0..1 how much of the excess high band to remove
    deess_thresh: float = 0.05       # linear envelope threshold
    vocal_highshelf_hz: float = 9000.0
    vocal_highshelf_db: float = -2.5  # gentle tame of metallic highs
    vocal_lowpass_hz: float = 17000.0  # remove ultra-high codec sizzle
    vocal_warmth: float = 0.22       # tanh blend on the voice (analog warmth)
    vocal_hpf_hz: float = 80.0
    # instrumental
    instr_hpf_hz: float = 28.0
    # bus
    bus_warmth: float = 0.10
    comp_threshold_db: float = -20.0
    comp_ratio: float = 1.6
    comp_attack_ms: float = 22.0
    comp_release_ms: float = 260.0
    bus_highshelf_hz: float = 12000.0
    bus_highshelf_db: float = -1.0
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    limiter_release_ms: float = 140.0


def _load_cs(path: str) -> Tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=True, dtype="float32")
    y = data.T.copy()
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    return y, sr


def _tanh_warm(y: np.ndarray, drive: float, mix: float) -> np.ndarray:
    if mix <= 0:
        return y
    sat = np.tanh(y * drive) / math.tanh(drive)
    return (1.0 - mix) * y + mix * sat


def _deess(y: np.ndarray, sr: int, freq: float, amount: float, thresh: float) -> np.ndarray:
    """Dynamically attenuate only the EXCESS high-band energy (sibilance / metallic
    robotic tails). Envelope-smoothed so it doesn't distort."""
    from scipy.signal import butter, sosfilt, lfilter

    sos = butter(2, min(freq, sr / 2 * 0.95), btype="highpass", fs=sr, output="sos")
    hi = sosfilt(sos, y, axis=-1)
    env = np.abs(hi)
    # one-pole release smoothing (~8 ms) so gain changes are gentle
    a = math.exp(-1.0 / (0.008 * sr))
    env_s = lfilter([1 - a], [1, -a], env, axis=-1)
    gr = np.ones_like(env_s)
    over = env_s > thresh
    gr[over] = (thresh + (env_s[over] - thresh) * 0.35) / (env_s[over] + 1e-9)
    gr = np.clip(gr, 0.25, 1.0)
    # remove only the attenuated part of the high band
    return y - (hi - hi * gr) * amount


def _spectral_denoise(y: np.ndarray, sr: int, oversub: float = 2.0, floor: float = 0.14,
                      n_fft: int = 2048, hop: int = 512, block_s: float = 16.0) -> np.ndarray:
    """TIME-ADAPTIVE spectral subtraction. Long generations degrade toward the END
    (noise builds); a GLOBAL profile would over-process the clean start. So we split
    the track into ~block_s windows and estimate EACH block's noise from its own
    quietest frames → the clean intro is barely touched, the noisy tail gets cleaned.
    A high spectral floor (keep `floor`) + no HF cut keeps the top end open (no muffling)."""
    import librosa
    chans = y if y.ndim > 1 else y[None, :]
    bf = max(8, int(block_s * sr / hop))     # frames per block
    out = []
    for ch in chans:
        S = librosa.stft(ch, n_fft=n_fft, hop_length=hop)
        m, p = np.abs(S), np.angle(S)
        clean = m.copy()
        for a in range(0, m.shape[1], bf):
            b = min(a + bf, m.shape[1])
            seg = m[:, a:b]
            fe = seg.sum(0)
            thr = np.quantile(fe, 0.10)
            nf = seg[:, fe <= thr]
            prof = nf.mean(1) if nf.shape[1] else seg.min(1)
            clean[:, a:b] = np.maximum(seg - oversub * prof[:, None], floor * seg)
        out.append(librosa.istft(clean * np.exp(1j * p), hop_length=hop, length=ch.shape[-1]))
    return np.stack(out).astype(np.float32)


def _declick(y: np.ndarray, sr: int, hf: float = 5500.0, k: float = 4.5,
             amount: float = 0.7) -> np.ndarray:
    """Tame transient HF spikes (digital 'grésillement'/crackle) WITHOUT touching the
    music: isolate the highs, find where a fast envelope jumps far above its own slow
    baseline (= a click), and pull just those instants back. Smoothed so it never
    distorts. This is a de-crackle, not a low-pass — sustained highs pass through."""
    from scipy.signal import butter, sosfilt, lfilter
    sos = butter(2, min(hf, sr / 2 * 0.95), btype="highpass", fs=sr, output="sos")
    hi = sosfilt(sos, y, axis=-1)
    env = np.abs(hi)
    a_f = math.exp(-1.0 / (0.0005 * sr))                 # ~0.5 ms fast envelope
    env_f = lfilter([1 - a_f], [1, -a_f], env, axis=-1)
    a_s = math.exp(-1.0 / (0.060 * sr))                  # ~60 ms baseline
    base = lfilter([1 - a_s], [1, -a_s], env, axis=-1) + 1e-6
    ratio = env_f / (base * k)
    gr = np.ones_like(ratio)
    over = ratio > 1.0
    gr[over] = 1.0 / ratio[over]                          # pull spikes back to baseline*k
    gr = np.clip(gr, 0.2, 1.0)
    a_g = math.exp(-1.0 / (0.002 * sr))                  # ~2 ms smoothing (no zipper/distortion)
    gr = lfilter([1 - a_g], [1, -a_g], gr, axis=-1)
    return (y - (hi - hi * gr) * amount).astype(np.float32)


def _board(stages):
    import pedalboard as pb
    return pb.Pedalboard(stages)


def _process_vocal(y: np.ndarray, sr: int, cfg: NaturalConfig) -> np.ndarray:
    import pedalboard as pb
    y = _deess(y, sr, cfg.deess_freq, cfg.deess_amount, cfg.deess_thresh).astype(np.float32)
    board = _board([
        pb.HighpassFilter(cutoff_frequency_hz=cfg.vocal_hpf_hz),
        pb.HighShelfFilter(cutoff_frequency_hz=cfg.vocal_highshelf_hz, gain_db=cfg.vocal_highshelf_db),
        pb.LowpassFilter(cutoff_frequency_hz=cfg.vocal_lowpass_hz),
    ])
    y = board(y, sr)
    return _tanh_warm(y, drive=1.8, mix=cfg.vocal_warmth).astype(np.float32)


def _process_instr(y: np.ndarray, sr: int, cfg: NaturalConfig) -> np.ndarray:
    import pedalboard as pb
    return _board([pb.HighpassFilter(cutoff_frequency_hz=cfg.instr_hpf_hz)])(y, sr).astype(np.float32)


def separate_stems(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return (vocals, instrumental, sr) via Demucs. Tries CUDA, falls back to CPU."""
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    wav = torch.from_numpy(y)
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
        sr = model.samplerate
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)

    for dev in (("cuda" if torch.cuda.is_available() else "cpu"), "cpu"):
        try:
            if dev == "cuda":
                torch.cuda.empty_cache()
            model.to(dev).eval()
            with torch.no_grad():
                est = apply_model(model, wav[None].to(dev), split=True, overlap=0.25,
                                  progress=False, device=dev)[0]
            est = est * ref.std() + ref.mean()
            vi = model.sources.index("vocals")
            vocals = est[vi].cpu().numpy()
            instrumental = (est.sum(0) - est[vi]).cpu().numpy()
            return vocals.astype(np.float32), instrumental.astype(np.float32), sr
        except Exception as e:  # OOM or other -> try CPU
            if dev == "cpu":
                raise
    raise RuntimeError("separation failed")


def _bus(y: np.ndarray, sr: int, cfg: NaturalConfig, notes: list, comp: bool = True) -> np.ndarray:
    import pedalboard as pb
    stages = []
    if abs(cfg.bus_highshelf_db) > 0.01:
        stages.append(pb.HighShelfFilter(cutoff_frequency_hz=cfg.bus_highshelf_hz, gain_db=cfg.bus_highshelf_db))
    if comp:
        stages.append(pb.Compressor(threshold_db=cfg.comp_threshold_db, ratio=cfg.comp_ratio,
                                    attack_ms=cfg.comp_attack_ms, release_ms=cfg.comp_release_ms))
    if stages:
        y = _board(stages)(y, sr)
    y = _tanh_warm(y, drive=1.6, mix=cfg.bus_warmth).astype(np.float32)  # bus_warmth=0 -> no-op

    # loudness → target, iterating through the limiter; then hard true-peak ceiling
    limiter = pb.Pedalboard([pb.Limiter(threshold_db=cfg.ceiling_dbtp, release_ms=cfg.limiter_release_ms)])
    tl = _lufs(y, sr)
    if tl is not None:
        gain_db = cfg.target_lufs - tl
        out = y
        for _ in range(5):
            gain_db = max(-24.0, min(24.0, gain_db))
            out = limiter(y * (10 ** (gain_db / 20)), sr)
            cur = _lufs(out, sr)
            if cur is None:
                break
            err = cfg.target_lufs - cur
            if abs(err) < 0.3:
                break
            gain_db += err
        y = out
    else:
        y = limiter(y, sr)
        notes.append("LUFS unavailable — limiting only")

    tp = _true_peak_lin(y, sr)
    ceil = 10 ** ((cfg.ceiling_dbtp - 0.1) / 20)
    if tp > ceil:
        y = y * (ceil / tp)
    return y.astype(np.float32)


def master_natural(in_path: str, instrumental: bool = False, vocal_aware: bool = True,
                   target_lufs: float = -14.0, ceiling_dbtp: float = -1.0,
                   style: str = "naturel", declick: bool = False
                   ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """style:
      - "naturel" (default): TRANSPARENT master — NO Demucs split, NO vocal
        saturation/de-ess. The Demucs split+recombine + vocal tanh is exactly what
        adds the "autotune / metallic warble" on AI vocals, so we skip it. Just a
        rumble HPF, loudness-to-target and a true-peak limiter. Most natural.
      - "vocal": the vocal-aware chain (Demucs de-ess + warmth). More "produced",
        but can introduce the autotune-like artifact on generated voices.
    """
    cfg = NaturalConfig(target_lufs=target_lufs, ceiling_dbtp=ceiling_dbtp)
    transparent = style != "vocal"
    if transparent:                       # keep the voice untouched
        cfg.bus_warmth = 0.0
        cfg.bus_highshelf_db = 0.0
        vocal_aware = False
    y, sr = _load_cs(in_path)
    report: Dict[str, Any] = {"source_path": in_path, "target_lufs": target_lufs,
                              "ceiling_dbtp": ceiling_dbtp, "mode": "bus-only",
                              "style": style, "before": _measure(y, sr), "notes": [], "chain": []}
    if declick:                       # de-fizz: time-ADAPTIVE spectral de-noise (strong on the
        # degrading tail, light on the clean intro); NO HF cut → keeps the top open (no muffling)
        # gentle settings: a strong de-noise removes the fizz but muffles the music
        # (fizz overlaps the music spectrum) — keep it light to preserve brightness
        y = _spectral_denoise(y, sr, oversub=1.3, floor=0.25, block_s=16.0)
        report["declick"] = True
        report["chain"] = (report.get("chain") or []) + ["de-fizz: gentle time-adaptive de-noise"]

    if vocal_aware and not instrumental:
        try:
            vocals, instr, sr2 = separate_stems(y, sr)
            n = min(vocals.shape[-1], instr.shape[-1])
            v = _process_vocal(vocals[..., :n], sr2, cfg)
            i = _process_instr(instr[..., :n], sr2, cfg)
            m = min(v.shape[-1], i.shape[-1])
            y = (v[..., :m] + i[..., :m]).astype(np.float32)
            sr = sr2
            report["mode"] = "vocal-aware (demucs)"
            report["chain"] = ["demucs split", "vocal: de-ess + high-shelf cut + lowpass + warmth",
                               "instr: hpf", "bus: high-shelf cut + gentle comp + warmth + loudness + limiter + TP ceiling"]
        except Exception as e:
            report["notes"].append(f"vocal separation unavailable ({e}); bus-only master")
            report["chain"] = ["bus: high-shelf cut + gentle comp + warmth + loudness + limiter + TP ceiling"]
    elif transparent:
        # clean, vocal-safe: no compression colour, no saturation, no vocal surgery
        from scipy.signal import butter, sosfilt
        sos = butter(2, 30.0, btype="highpass", fs=sr, output="sos")
        y = sosfilt(sos, y, axis=-1).astype(np.float32)   # just remove sub-rumble
        report["mode"] = "transparent (natural)"
        report["chain"] = ["rumble HPF 30 Hz", "loudness to target", "true-peak limiter (ceiling only)"]
        y = _bus(y, sr, cfg, report["notes"], comp=False)
        report["after"] = _measure(y, sr)
        return y, sr, report
    else:
        report["chain"] = ["bus: high-shelf cut + gentle comp + warmth + loudness + limiter + TP ceiling"]

    y = _bus(y, sr, cfg, report["notes"])
    report["after"] = _measure(y, sr)
    return y, sr, report

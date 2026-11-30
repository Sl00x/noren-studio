"""
Mastering chain (spec §7 "Traitement").

Conservative, transparent chain built on pedalboard + pyloudnorm:
  HPF -> (low-shelf) -> (presence/air EQ) -> gentle compression -> (saturation)
  -> loudness-normalize to target LUFS -> true-peak-aware limiter (ceiling).

Honours the spec rule "never blindly apply a chain that degrades the track":
before/after metrics are measured and returned, and every applied stage is
listed in the report. Nothing is faked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .report import MasteringReport


@dataclass
class MasteringConfig:
    highpass_hz: float = 30.0
    low_shelf_hz: float = 0.0           # 0 = disabled
    low_shelf_gain_db: float = 0.0
    air_hz: float = 12000.0
    air_gain_db: float = 0.0            # 0 = disabled (presence/air)
    comp_enabled: bool = True
    comp_threshold_db: float = -18.0
    comp_ratio: float = 2.0
    comp_attack_ms: float = 12.0
    comp_release_ms: float = 160.0
    saturation_drive_db: float = 0.0    # 0 = disabled
    target_lufs: float = -12.0
    ceiling_dbtp: float = -1.0
    limiter_release_ms: float = 100.0


def _dbfs(x: float) -> float:
    return 20 * math.log10(x) if x > 1e-9 else -999.0


def _measure(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """y is (channels, samples)."""
    from scipy.signal import resample_poly

    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y**2)))
    try:
        tp = float(np.max(np.abs(resample_poly(y, 4, 1, axis=-1))))
    except Exception:
        tp = peak
    lufs: Optional[float]
    try:
        import pyloudnorm as pyln

        lufs = float(pyln.Meter(sr).integrated_loudness(y.T))
    except Exception:
        lufs = None
    return {
        "peak_dbfs": round(_dbfs(peak), 2),
        "true_peak_dbtp": round(_dbfs(tp), 2),
        "rms_dbfs": round(_dbfs(rms), 2),
        "crest_db": round(_dbfs(peak) - _dbfs(rms), 2) if rms > 0 else 0.0,
        "lufs_integrated": round(lufs, 2) if lufs is not None else None,
    }


def _lufs(y: np.ndarray, sr: int) -> Optional[float]:
    try:
        import pyloudnorm as pyln

        return float(pyln.Meter(sr).integrated_loudness(y.T))
    except Exception:
        return None


def _true_peak_lin(y: np.ndarray, sr: int) -> float:
    from scipy.signal import resample_poly

    try:
        return float(np.max(np.abs(resample_poly(y, 4, 1, axis=-1))))
    except Exception:
        return float(np.max(np.abs(y)))


class MasteringChain:
    def __init__(self, config: Optional[MasteringConfig] = None):
        self.cfg = config or MasteringConfig()

    def _build_board(self):
        import pedalboard as pb

        stages = []
        chain: List[Dict[str, Any]] = []
        if self.cfg.highpass_hz > 0:
            stages.append(pb.HighpassFilter(cutoff_frequency_hz=self.cfg.highpass_hz))
            chain.append({"stage": "highpass", "cutoff_hz": self.cfg.highpass_hz})
        if self.cfg.low_shelf_hz > 0 and self.cfg.low_shelf_gain_db != 0:
            stages.append(pb.LowShelfFilter(cutoff_frequency_hz=self.cfg.low_shelf_hz,
                                            gain_db=self.cfg.low_shelf_gain_db))
            chain.append({"stage": "low_shelf", "hz": self.cfg.low_shelf_hz, "gain_db": self.cfg.low_shelf_gain_db})
        if self.cfg.air_gain_db != 0:
            stages.append(pb.HighShelfFilter(cutoff_frequency_hz=self.cfg.air_hz, gain_db=self.cfg.air_gain_db))
            chain.append({"stage": "air_high_shelf", "hz": self.cfg.air_hz, "gain_db": self.cfg.air_gain_db})
        if self.cfg.comp_enabled:
            stages.append(pb.Compressor(threshold_db=self.cfg.comp_threshold_db, ratio=self.cfg.comp_ratio,
                                        attack_ms=self.cfg.comp_attack_ms, release_ms=self.cfg.comp_release_ms))
            chain.append({"stage": "compressor", "threshold_db": self.cfg.comp_threshold_db,
                          "ratio": self.cfg.comp_ratio, "attack_ms": self.cfg.comp_attack_ms,
                          "release_ms": self.cfg.comp_release_ms})
        if self.cfg.saturation_drive_db > 0:
            stages.append(pb.Distortion(drive_db=self.cfg.saturation_drive_db))
            chain.append({"stage": "saturation", "drive_db": self.cfg.saturation_drive_db})
        return pb.Pedalboard(stages), chain

    def master(self, in_path: str) -> Tuple[np.ndarray, int, MasteringReport]:
        import pedalboard as pb
        import soundfile as sf

        data, sr = sf.read(in_path, always_2d=True, dtype="float32")  # (samples, channels)
        y = data.T.copy()  # (channels, samples)
        if y.shape[0] == 1:
            y = np.vstack([y, y])  # mono -> stereo

        report = MasteringReport(
            source_path=in_path,
            target_lufs=self.cfg.target_lufs,
            ceiling_dbtp=self.cfg.ceiling_dbtp,
            before=_measure(y, sr),
        )

        board, chain = self._build_board()
        processed = board(y, sr) if len(board) else y

        # --- loudness + ceiling ---
        # The limiter has its own loudness side-effect, so we iterate the pre-gain
        # until the POST-limiter LUFS converges to target, then hard-enforce the
        # true-peak ceiling (a hard constraint; LUFS is only a target).
        tone_lufs = _lufs(processed, sr)
        limiter = pb.Pedalboard([pb.Limiter(threshold_db=self.cfg.ceiling_dbtp,
                                            release_ms=self.cfg.limiter_release_ms)])
        if tone_lufs is not None:
            gain_db = self.cfg.target_lufs - tone_lufs
            limited = processed
            for _ in range(5):
                gain_db = max(-24.0, min(24.0, gain_db))
                cand = processed * (10 ** (gain_db / 20))
                limited = limiter(cand, sr)
                cur = _lufs(limited, sr)
                if cur is None:
                    break
                err = self.cfg.target_lufs - cur
                if abs(err) < 0.3:
                    break
                gain_db += err
            processed = limited
            chain.append({"stage": "loudness_normalize", "pre_gain_db": round(gain_db, 2),
                          "target_lufs": self.cfg.target_lufs})
            chain.append({"stage": "limiter", "threshold_db": self.cfg.ceiling_dbtp,
                          "release_ms": self.cfg.limiter_release_ms})
        else:
            report.notes.append("LUFS unavailable (clip too short?) — limiting only, no loudness match")
            processed = limiter(processed, sr)
            chain.append({"stage": "limiter", "threshold_db": self.cfg.ceiling_dbtp,
                          "release_ms": self.cfg.limiter_release_ms})

        # Hard-enforce true-peak ceiling (guaranteed, with 0.1 dB safety margin)
        tp_lin = _true_peak_lin(processed, sr)
        ceiling_lin = 10 ** ((self.cfg.ceiling_dbtp - 0.1) / 20)
        if tp_lin > ceiling_lin:
            reduction_db = 20 * math.log10(ceiling_lin / tp_lin)
            processed = processed * (ceiling_lin / tp_lin)
            chain.append({"stage": "true_peak_ceiling", "reduction_db": round(reduction_db, 2),
                          "ceiling_dbtp": self.cfg.ceiling_dbtp})

        report.chain = chain
        report.after = _measure(processed, sr)

        # transparency guards (now these should NOT fire on a good master)
        if report.after.get("true_peak_dbtp", -99) > self.cfg.ceiling_dbtp + 0.1:
            report.notes.append("WARNING: true peak still above ceiling after limiting")
        a_lufs = report.after.get("lufs_integrated")
        if a_lufs is not None and abs(a_lufs - self.cfg.target_lufs) > 1.0:
            report.notes.append(
                f"final LUFS {a_lufs} differs from target {self.cfg.target_lufs} "
                f"(true-peak ceiling took precedence)")
        b_crest = report.before.get("crest_db", 0)
        a_crest = report.after.get("crest_db", 0)
        if b_crest - a_crest > 6:
            report.notes.append(f"dynamics reduced notably (crest {b_crest}->{a_crest} dB)")

        return processed.astype(np.float32), sr, report

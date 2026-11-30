"""Report dataclasses for audio analysis and mastering (spec §7, §11)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AnalysisReport:
    path: str = ""
    sample_rate: int = 0
    channels: int = 0
    duration_s: float = 0.0

    peak: float = 0.0
    peak_dbfs: float = -999.0
    true_peak_dbtp: float = -999.0

    rms: float = 0.0
    rms_dbfs: float = -999.0
    crest_db: float = 0.0

    lufs_integrated: Optional[float] = None

    clipping_samples: int = 0
    clipping_pct: float = 0.0
    is_clipping: bool = False

    silence_pct: float = 0.0
    lead_silence_s: float = 0.0
    tail_silence_s: float = 0.0

    bpm: Optional[float] = None
    key: str = ""
    key_confidence: float = 0.0

    spectral_centroid_hz: float = 0.0
    spectral_rolloff_hz: float = 0.0

    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MasteringReport:
    source_path: str = ""
    target_lufs: float = -12.0
    ceiling_dbtp: float = -1.0
    before: Dict[str, Any] = field(default_factory=dict)
    after: Dict[str, Any] = field(default_factory=dict)
    chain: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

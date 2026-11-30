#!/usr/bin/env python3
"""Phase: prove the analysis + mastering + export chain on the full song."""

import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.audio import MasteringChain, MasteringConfig, analyze, export_all, write_report
from noren.config import settings


def main() -> None:
    src = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if not src.exists():
        print("Generate the full song first (noren_full_song.py).")
        raise SystemExit(2)

    print(f"Analyzing: {src}")
    pre = analyze(str(src))
    print(f"  dur {pre.duration_s:.1f}s | {pre.sample_rate}Hz | {pre.channels}ch")
    print(f"  LUFS {pre.lufs_integrated} | true-peak {pre.true_peak_dbtp} dBTP | "
          f"peak {pre.peak_dbfs} dBFS | crest {pre.crest_db} dB")
    print(f"  BPM ~{pre.bpm} | key {pre.key} (conf {pre.key_confidence:.2f}) | "
          f"centroid {pre.spectral_centroid_hz:.0f} Hz")
    print(f"  clipping={pre.is_clipping} silence={pre.silence_pct:.1f}% "
          f"(lead {pre.lead_silence_s:.1f}s / tail {pre.tail_silence_s:.1f}s)")
    if pre.issues:
        print("  issues:", "; ".join(pre.issues))

    print("\nMastering (target -12 LUFS, ceiling -1 dBTP)...")
    chain = MasteringChain(MasteringConfig(target_lufs=-12.0, ceiling_dbtp=-1.0, air_gain_db=1.5))
    y, sr, report = chain.master(str(src))
    print("  before:", report.before)
    print("  after :", report.after)
    print("  chain :", [s["stage"] for s in report.chain])
    if report.notes:
        print("  notes :", report.notes)

    out_dir = settings.data_dir / "masters"
    paths = export_all(y, sr, str(out_dir), "Meme_la_nuit_master")
    rep_paths = write_report(report.to_dict(), pre.to_dict(), str(out_dir), "Meme_la_nuit_master")
    print("\nExports:")
    for k, v in {**paths, **rep_paths}.items():
        size = Path(v).stat().st_size / 1024 if Path(v).exists() else 0
        print(f"  {k:5}: {v}  ({size:.0f} KB)")


if __name__ == "__main__":
    main()

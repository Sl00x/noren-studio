"""
Timbre-consistency INDICATOR between two tracks (spec §5, §11).

This is a rough timbral-similarity signal (MFCC spectral-envelope shape + a few
spectral descriptors), NOT a voice-identity verification. It is computed on the
full stereo MIX, so instrumentation influences it too; isolating vocals (Demucs)
would make it voice-specific. Use it to FLAG drift, not to certify identity.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import soundfile as sf


def _mono(path: str):
    data, sr = sf.read(path, always_2d=True, dtype="float32")
    return data.mean(axis=1), sr


def timbre_features(path: str) -> Dict[str, Any]:
    import librosa

    y, sr = _mono(path)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    return {
        "sr": sr,
        "mfcc_mean": mfcc.mean(axis=1),  # 20-dim spectral envelope summary
        "centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
        "bandwidth": float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))),
        "rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
        "flatness": float(np.mean(librosa.feature.spectral_flatness(y=y))),
    }


def timbre_similarity(path_a: str, path_b: str) -> Dict[str, Any]:
    fa, fb = timbre_features(path_a), timbre_features(path_b)
    # cosine similarity on MFCC envelope (drop c0 = overall energy)
    a = fa["mfcc_mean"][1:]
    b = fb["mfcc_mean"][1:]
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    cos = float(np.dot(a, b) / denom)
    score = round((cos + 1) / 2, 3)  # map [-1,1] -> [0,1]

    if score >= 0.9:
        verdict = "très proche"
    elif score >= 0.8:
        verdict = "proche"
    elif score >= 0.65:
        verdict = "modérément proche"
    else:
        verdict = "éloigné (dérive probable)"

    return {
        "score": score,
        "verdict": verdict,
        "centroid_hz": (round(fa["centroid"]), round(fb["centroid"])),
        "rolloff_hz": (round(fa["rolloff"]), round(fb["rolloff"])),
        "note": "indicateur timbral sur le mix complet — pas une vérification d'identité vocale",
    }

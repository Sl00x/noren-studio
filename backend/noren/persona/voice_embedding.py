"""
Voice-identity consistency via vocal isolation (Demucs) + speaker embedding
(WavLM x-vector). This is a MEANINGFUL voice-similarity signal (operates on the
isolated vocal, not the full mix), unlike the coarse MFCC indicator in
consistency.py. Still an indicator, not legal-grade speaker verification.

Pipeline: Demucs htdemucs -> vocals stem -> resample 16k mono -> WavLM x-vector
-> cosine similarity. Models are lazily loaded once and cached.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_DEMUCS = None
_WAVLM = None
_WAVLM_FE = None


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_demucs():
    global _DEMUCS
    if _DEMUCS is None:
        from demucs.pretrained import get_model

        _DEMUCS = get_model("htdemucs")
        _DEMUCS.to(_device()).eval()
    return _DEMUCS


def _get_wavlm():
    global _WAVLM, _WAVLM_FE
    if _WAVLM is None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        _WAVLM_FE = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        _WAVLM = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
        _WAVLM.to(_device()).eval()
    return _WAVLM, _WAVLM_FE


def unload() -> None:
    global _DEMUCS, _WAVLM, _WAVLM_FE
    _DEMUCS = _WAVLM = _WAVLM_FE = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def separate_vocals(path: str, out_dir: Optional[str] = None) -> str:
    """Isolate the vocal stem; returns the path to the vocals WAV."""
    import torch
    import torchaudio
    from demucs.apply import apply_model

    model = _get_demucs()
    wav, sr = torchaudio.load(path)  # (channels, samples)
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]

    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        est = apply_model(model, wav[None].to(_device()), split=True, overlap=0.25,
                          progress=False, device=_device())[0]
    est = est * ref.std() + ref.mean()
    vocals = est[model.sources.index("vocals")].cpu()

    out_dir = Path(out_dir or Path(path).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(path).stem + ".vocals.wav")
    torchaudio.save(str(out_path), vocals, model.samplerate)
    return str(out_path)


def voice_embedding(path: str, isolate: bool = True) -> np.ndarray:
    """Return an L2-normalized 512-dim speaker embedding for the vocal in `path`."""
    import torch
    import torchaudio

    src = separate_vocals(path) if isolate else path
    wav, sr = torchaudio.load(src)
    wav = wav.mean(0, keepdim=True)  # mono
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    audio = wav.squeeze(0).numpy().astype(np.float32)

    model, fe = _get_wavlm()
    inp = fe([audio], sampling_rate=16000, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        emb = model(**inp).embeddings.squeeze(0).cpu().numpy()
    norm = np.linalg.norm(emb) or 1e-9
    return emb / norm


def _verdict(cos: float) -> str:
    # WavLM-SV thresholds are tuned on speech; singing is out-of-domain, so these
    # are conservative labels, not guarantees.
    if cos >= 0.86:
        return "même identité probable"
    if cos >= 0.80:
        return "proche (probablement la même voix)"
    if cos >= 0.70:
        return "voisin mais incertain"
    return "voix différente / dérive"


def voice_similarity(path_a: str, path_b: str, isolate: bool = True) -> Dict[str, Any]:
    ea = voice_embedding(path_a, isolate=isolate)
    eb = voice_embedding(path_b, isolate=isolate)
    cos = float(np.dot(ea, eb))
    return {
        "cosine": round(cos, 4),
        "verdict": _verdict(cos),
        "isolated": isolate,
        "method": "demucs(vocals)+wavlm-xvector",
        "note": "indicateur d'identité vocale sur voix isolée — non une vérification légale",
    }


def voice_profile(paths: List[str], isolate: bool = True) -> Optional[np.ndarray]:
    """Average L2-normalized embedding over authorized reference tracks."""
    embs = []
    for p in paths:
        try:
            embs.append(voice_embedding(p, isolate=isolate))
        except Exception:
            continue
    if not embs:
        return None
    mean = np.mean(np.stack(embs), axis=0)
    norm = np.linalg.norm(mean) or 1e-9
    return mean / norm


def persona_drift(profile: np.ndarray, track_path: str, isolate: bool = True) -> Dict[str, Any]:
    e = voice_embedding(track_path, isolate=isolate)
    cos = float(np.dot(profile, e))
    return {"cosine": round(cos, 4), "verdict": _verdict(cos),
            "within_identity": cos >= 0.80}

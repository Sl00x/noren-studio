"""NØREN STUDIO FastAPI application (spec §12)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import settings
from ..db import SessionLocal, init_db
from ..db.models import Job, Project, Track
from ..jobs import worker
from ..persona import PersonaStore, ensure_noren
from .schemas import LyricsGenerateRequest, MusicGenerateRequest, ProjectCreate


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    await init_db()
    ensure_noren(PersonaStore())  # make sure the NØREN persona exists
    worker.start()
    await worker.requeue_pending()
    yield
    await worker.stop()


app = FastAPI(title="NØREN STUDIO API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

from fastapi.staticfiles import StaticFiles  # noqa: E402
_STATIC = Path(__file__).parent / "static"


@app.get("/")
async def index():
    return FileResponse(str(_STATIC / "index.html"))


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


async def get_db() -> AsyncSession:
    async with SessionLocal() as s:
        yield s


def _safe_media(path_str: str) -> FileResponse:
    if not path_str:
        raise HTTPException(404, "no file")
    p = Path(path_str).resolve()
    root = settings.data_dir.resolve()
    try:
        p.relative_to(root)  # path-traversal guard: must live under data/
    except ValueError:
        raise HTTPException(403, "path outside media root")
    if not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(str(p))


# --------------------------------------------------------------------------- #
# Health / models
# --------------------------------------------------------------------------- #
@app.get("/api/health")
async def health():
    return {"status": "ok", "worker_busy": worker._current is not None}


@app.get("/api/models")
async def list_models():
    ck = settings.checkpoint_dir
    dits = sorted(d.name for d in ck.glob("acestep-v15-*") if d.is_dir()) if ck.exists() else []
    return {"dit_models": dits, "default": settings.dit_model, "lm": settings.lm_model,
            "lm_backend": settings.lm_backend}


@app.get("/api/models/capabilities")
async def capabilities():
    from ..engines.acestep_engine import ACEStepEngine
    caps = ACEStepEngine().capabilities().as_dict()
    caps["languages_count"] = len(caps.pop("languages", []))
    return caps


# --------------------------------------------------------------------------- #
# Projects
# --------------------------------------------------------------------------- #
@app.post("/api/projects")
async def create_project(body: ProjectCreate, db: AsyncSession = Depends(get_db)):
    proj = Project(name=body.name, description=body.description)
    db.add(proj)
    await db.commit()
    await db.refresh(proj)
    return {"id": proj.id, "name": proj.name, "description": proj.description,
            "created_at": proj.created_at.isoformat()}


@app.get("/api/projects")
async def list_projects(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(Project).order_by(Project.id.desc()))).scalars().all()
    return [{"id": p.id, "name": p.name, "description": p.description,
             "created_at": p.created_at.isoformat()} for p in rows]


@app.get("/api/projects/{pid}")
async def get_project(pid: int, db: AsyncSession = Depends(get_db)):
    p = await db.get(Project, pid)
    if not p:
        raise HTTPException(404, "project not found")
    tracks = (await db.execute(select(Track).where(Track.project_id == pid))).scalars().all()
    return {"id": p.id, "name": p.name, "description": p.description,
            "created_at": p.created_at.isoformat(), "tracks": [t.to_dict() for t in tracks]}


# --------------------------------------------------------------------------- #
# Personas
# --------------------------------------------------------------------------- #
@app.get("/api/personas")
async def list_personas():
    return [p.to_dict() for p in PersonaStore().list()]


@app.get("/api/personas/{persona_id}")
async def get_persona(persona_id: str):
    store = PersonaStore()
    if not store.exists(persona_id):
        raise HTTPException(404, "persona not found")
    return store.get(persona_id).to_dict()


# --------------------------------------------------------------------------- #
# Lyrics (synchronous; uses local LLM)
# --------------------------------------------------------------------------- #
@app.post("/api/lyrics/generate")
async def generate_lyrics(body: LyricsGenerateRequest):
    from ..lyrics import LyricsEngine, LyricsRequest
    req = LyricsRequest(
        title=body.title, theme=body.brief.theme, story=body.brief.story,
        emotion=body.brief.emotion or "mélancolie",
        structure=body.brief.structure or LyricsRequest().structure,
        extra_instructions=body.brief.extra_instructions,
    )
    try:
        lyrics = await asyncio.to_thread(LyricsEngine().write, req)
    except Exception as e:
        raise HTTPException(503, f"lyrics LLM unavailable: {e}")
    return lyrics.to_dict() | {"acestep_text": lyrics.to_acestep_text()}


@app.post("/api/lyrics/stream")
async def stream_lyrics(body: LyricsGenerateRequest):
    """Stream lyrics token-by-token (plain text) so the UI can reveal them live."""
    from fastapi.responses import StreamingResponse
    from ..lyrics import LyricsRequest
    from ..lyrics.prompts import FRENCH_SONGWRITER_SYSTEM, build_user_prompt
    from ..lyrics.providers import OllamaProvider

    req = LyricsRequest(
        title=body.title, theme=body.brief.theme, story=body.brief.story,
        emotion=body.brief.emotion or "mélancolie",
        structure=body.brief.structure or LyricsRequest().structure,
        extra_instructions=body.brief.extra_instructions,
    )
    system, user = FRENCH_SONGWRITER_SYSTEM, build_user_prompt(req)
    provider = OllamaProvider(settings.ollama_host, settings.ollama_model)

    def gen():
        try:
            for chunk in provider.stream(system, user):
                yield chunk
        except Exception as e:  # surface errors inline
            yield f"\n[erreur LLM: {e}]"

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


# --------------------------------------------------------------------------- #
# Music generation -> job
# --------------------------------------------------------------------------- #
@app.post("/api/music/generate")
async def music_generate(body: MusicGenerateRequest, db: AsyncSession = Depends(get_db)):
    if not await db.get(Project, body.project_id):
        raise HTTPException(404, "project not found")
    job = Job(project_id=body.project_id, type="song", params=body.to_job_params(), status="PENDING")
    db.add(job)
    await db.commit()
    await db.refresh(job)
    worker.enqueue(job.id)
    return job.to_dict()


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
@app.get("/api/jobs/{job_id}")
async def get_job(job_id: int, db: AsyncSession = Depends(get_db)):
    j = await db.get(Job, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return j.to_dict()


@app.get("/api/jobs")
async def list_jobs(project_id: Optional[int] = None, db: AsyncSession = Depends(get_db)):
    q = select(Job).order_by(Job.id.desc())
    if project_id is not None:
        q = q.where(Job.project_id == project_id)
    return [j.to_dict() for j in (await db.execute(q)).scalars().all()]


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: int, db: AsyncSession = Depends(get_db)):
    j = await db.get(Job, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    worker.request_cancel(job_id)
    return {"id": job_id, "cancel_requested": True, "status": j.status}


# --------------------------------------------------------------------------- #
# Tracks
# --------------------------------------------------------------------------- #
@app.get("/api/tracks")
async def list_tracks(project_id: Optional[int] = None, db: AsyncSession = Depends(get_db)):
    q = select(Track).order_by(Track.id.desc())
    if project_id is not None:
        q = q.where(Track.project_id == project_id)
    return [t.to_dict() for t in (await db.execute(q)).scalars().all()]


@app.get("/api/tracks/{track_id}")
async def get_track(track_id: int, db: AsyncSession = Depends(get_db)):
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    return t.to_dict()


@app.get("/api/tracks/{track_id}/audio")
async def track_audio(track_id: int, fmt: str = "wav", db: AsyncSession = Depends(get_db)):
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    exports = t.exports or {}
    if fmt == "raw":                       # the original, unmastered generation
        path = t.wav_path
    elif fmt in ("flac", "mp3"):
        path = exports.get(fmt, t.wav_path)
    else:                                   # "wav"/"master": prefer the MASTERED wav
        path = exports.get("wav", t.wav_path)  # true-peak limited, no clipping
    return _safe_media(path)


@app.post("/api/tracks/{track_id}/master")
async def master_track(track_id: int, target_lufs: float = -14.0, style: str = "naturel",
                       declick: bool = False, db: AsyncSession = Depends(get_db)):
    """Re-master in place. style: 'naturel' (transparent, vocal-safe — no autotune
    artifact) or 'vocal' (vocal-aware Demucs chain). declick=de-fizz (HF crackle)."""
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    from ..jobs import pipeline as P
    res = await asyncio.to_thread(
        P.master_and_export, t.wav_path, str(settings.data_dir / "masters"),
        f"{t.persona_id}_{t.id}_remaster", target_lufs, False,
        style != "vocal", style, declick)
    t.exports = res["exports"]
    t.analysis = res["analysis"]
    await db.commit()
    return t.to_dict()


# --------------------------------------------------------------------------- #
# Visuals (FLUX): covers + character portraits
# --------------------------------------------------------------------------- #
@app.get("/api/visual/image")
async def visual_image(path: str):
    return _safe_media(path)


@app.get("/api/visual/portraits")
async def visual_portraits():
    out = []
    for sub in ("portraits_v2", "portraits"):
        d = settings.data_dir / "visual" / sub
        if d.exists():
            for p in sorted(d.glob("*.png")):
                out.append({"name": p.stem, "set": sub,
                            "url": f"/api/visual/image?path={p.resolve()}"})
    return out


@app.post("/api/tracks/{track_id}/cover")
async def track_cover(track_id: int, seed: int = -1, with_face: bool = True,
                      db: AsyncSession = Depends(get_db)):
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    if worker._current is not None:
        raise HTTPException(409, "a generation job is running — wait for it to finish (shared GPU)")
    from ..jobs import pipeline as P
    out_dir = settings.data_dir / "visual" / "covers"
    res = await asyncio.to_thread(P.generate_track_cover, t.title, t.caption,
                                  str(out_dir), f"{t.persona_id}_{t.id}", int(seed), bool(with_face))
    ex = dict(t.exports or {})
    ex["cover"] = res["cover"]
    ex["cover_story"] = res.get("story", "")
    ex["cover_art"] = res["art"]
    t.exports = ex
    await db.commit()
    return {"track_id": t.id, "cover": res["cover"], "story": res.get("story"),
            "cover_url": f"/api/visual/image?path={res['cover']}"}


@app.post("/api/tracks/{track_id}/diagnose")
async def diagnose_track_ep(track_id: int, db: AsyncSession = Depends(get_db)):
    """Locate artificial-sounding vocal passages (metallic / sibilance / stretched /
    abrupt pitch) with timestamps + confidence — the map of what to Repaint."""
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    if worker._current is not None:
        raise HTTPException(409, "a generation job is running — wait (shared GPU)")
    from ..jobs import pipeline as P
    report = await asyncio.to_thread(P.diagnose_track, t.wav_path, t.lyrics or "")
    ex = dict(t.exports or {})
    ex["diagnostics"] = report
    t.exports = ex
    await db.commit()
    return report


def _dit_from_version(model_version: str) -> str:
    v = (model_version or "").replace("1.5-", "")
    return f"acestep-v15-{v}" if v else settings.dit_model


@app.post("/api/tracks/{track_id}/repaint")
async def repaint_track(track_id: int, start_s: float, end_s: float,
                        mode: str = "balanced", strength: float = 0.5,
                        db: AsyncSession = Depends(get_db)):
    """Regenerate ONLY [start_s, end_s] of a take at the source (real ACE-Step repaint),
    keeping caption/lyrics/duration. Non-destructive: creates a NEW track."""
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    if end_s <= start_s:
        raise HTTPException(400, "end_s must be > start_s")
    if mode not in ("conservative", "balanced", "aggressive"):
        raise HTTPException(400, "mode must be conservative|balanced|aggressive")
    params = {
        "persona_id": t.persona_id or "noren",
        "title": f"{t.title} · repaint {start_s:.0f}-{end_s:.0f}s",
        "lyrics": t.lyrics or "",
        "caption": t.caption or "",
        "duration_s": float(t.duration_s or -1.0),
        "bpm": t.bpm, "keyscale": t.keyscale or "",
        "dit_model": _dit_from_version(t.model_version),
        "use_lora": True, "master": True, "master_style": "naturel",
        "seed": -1,
        "repaint": {"src_audio": t.wav_path, "start_s": float(start_s), "end_s": float(end_s),
                    "mode": mode, "strength": float(strength), "crossfade_s": 0.15},
    }
    job = Job(project_id=t.project_id, type="repaint", params=params, status="PENDING")
    db.add(job)
    await db.commit()
    await db.refresh(job)
    worker.enqueue(job.id)
    return job.to_dict()


@app.post("/api/tracks/{track_id}/variants")
async def make_variants(track_id: int, n: int = 5, db: AsyncSession = Depends(get_db)):
    """Re-roll the SAME song (identical caption/lyrics/style/model/preset) with N
    different seeds, each as its own track — so you keep the best take by ear
    (the biggest real naturalness lever: select, don't over-process)."""
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    if not t.job_id:
        raise HTTPException(400, "track has no source job to clone settings from")
    src = await db.get(Job, t.job_id)
    if not src:
        raise HTTPException(400, "source job not found")
    base = dict(src.params or {})
    base.pop("save_dir", None)
    base["seed"] = -1                       # -1 -> engine draws a fresh random seed each run
    base.setdefault("master_style", "naturel")
    n = max(1, min(int(n), 8))
    base_title = (base.get("title") or t.title or "NØREN").split(" · seed")[0]
    ids = []
    for i in range(n):
        p = dict(base)
        p["title"] = f"{base_title} · seed {i + 1}/{n}"
        job = Job(project_id=t.project_id, type="song", params=p, status="PENDING")
        db.add(job)
        await db.commit()
        await db.refresh(job)
        worker.enqueue(job.id)
        ids.append(job.id)
    return {"variant_jobs": ids, "n": n, "cloned_from_track": track_id}


@app.post("/api/tracks/{track_id}/analyze")
async def analyze_track(track_id: int, db: AsyncSession = Depends(get_db)):
    t = await db.get(Track, track_id)
    if not t:
        raise HTTPException(404, "track not found")
    from ..jobs import pipeline as P
    analysis = await asyncio.to_thread(P.analyze_path, t.wav_path)
    t.analysis = analysis
    await db.commit()
    return analysis

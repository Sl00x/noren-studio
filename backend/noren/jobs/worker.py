"""In-process async job worker (single GPU => one job at a time).

While a job runs, a background sampler task updates live telemetry on the Job row
every second: whole-GPU VRAM usage (%, GB) and a smooth time-based progress bar
with an ETA. The ETA uses a per-model learned estimate (EMA of past run durations,
persisted to data/job_timing.json) so it gets more accurate the more you generate.
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from pathlib import Path
from typing import Optional, Set

from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal
from ..db.models import Job, Track
from . import pipeline as P

_TIMING_PATH = settings.data_dir / "job_timing.json"


# --------------------------------------------------------------------------- #
# VRAM + ETA helpers
# --------------------------------------------------------------------------- #
def _sample_vram() -> tuple[float, float, float]:
    """Return (used_pct, used_GB, total_GB) for the whole GPU. (0,0,0) if no CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()      # device-wide, all processes
            used = total - free
            gib = float(1024 ** 3)
            return round(used / total * 100.0, 1), round(used / gib, 2), round(total / gib, 2)
    except Exception:
        pass
    return 0.0, 0.0, 0.0


def _timing_key(model: str, master: bool) -> str:
    return f"{model}|{'m' if master else 'r'}"


def _load_timing() -> dict:
    try:
        return json.loads(_TIMING_PATH.read_text("utf-8"))
    except Exception:
        return {}


def _save_timing(d: dict) -> None:
    try:
        _TIMING_PATH.parent.mkdir(parents=True, exist_ok=True)
        _TIMING_PATH.write_text(json.dumps(d), "utf-8")
    except Exception:
        pass


def _estimate_total(model: str, steps: int, duration: float, master: bool) -> float:
    """Predict whole-job seconds. Uses the learned EMA if we have one, else a
    model-aware cold default scaled by steps / duration / mastering."""
    d = _load_timing()
    rec = d.get(_timing_key(model, master))
    if rec and rec.get("ema"):
        return float(rec["ema"])
    xl = "xl" in model
    dur = duration if duration and duration > 0 else 30.0
    base = 45.0 if xl else 22.0                                   # model load + LM planning
    gen = (0.65 if xl else 0.42) * max(1, steps) * max(0.3, dur / 16.0)
    post = 22.0 if master else 4.0                                # analyze + Demucs master
    return round(base + gen + post, 1)


def _record_total(model: str, master: bool, actual: float) -> None:
    """Fold the actual wall-time into the per-model EMA for better future ETAs."""
    d = _load_timing()
    k = _timing_key(model, master)
    prev = d.get(k, {}).get("ema")
    ema = actual if prev is None else 0.6 * float(prev) + 0.4 * actual
    d[k] = {"ema": round(ema, 1), "n": d.get(k, {}).get("n", 0) + 1}
    _save_timing(d)


class JobWorker:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[int] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self._cancelled: Set[int] = set()
        self._current: Optional[int] = None
        self._sampler: Optional[asyncio.Task] = None

    # -- lifecycle --
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._consume())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def requeue_pending(self) -> None:
        """On startup, mark jobs left non-terminal by a previous run as CANCELLED.
        We do NOT auto-rerun them: a desktop app should only generate on explicit
        user action (avoids surprise GPU usage / stale params on launch)."""
        async with SessionLocal() as s:
            rows = (await s.execute(select(Job).where(Job.status.in_(["PENDING", "PREPARING",
                    "LOADING_MODEL", "GENERATING", "POST_PROCESSING", "ANALYZING", "MASTERING"])))).scalars().all()
            for j in rows:
                j.status = "CANCELLED"
                j.stage = "interrupted by restart"
            await s.commit()

    def enqueue(self, job_id: int) -> None:
        self.queue.put_nowait(job_id)

    def request_cancel(self, job_id: int) -> None:
        self._cancelled.add(job_id)

    # -- internals --
    async def _update(self, job_id: int, **fields) -> None:
        async with SessionLocal() as s:
            job = await s.get(Job, job_id)
            if not job:
                return
            log = fields.pop("log", None)
            for k, v in fields.items():
                setattr(job, k, v)
            if log:
                job.logs = (job.logs or []) + [log]
            await s.commit()

    def _cancel_requested(self, job_id: int) -> bool:
        return job_id in self._cancelled

    # -- live telemetry sampler --
    async def _sample_loop(self, job_id: int, t0: float, est_total: float) -> None:
        """Every second, push VRAM usage + a time-based progress/ETA to the Job."""
        try:
            while True:
                elapsed = time.time() - t0
                pct, used, tot = await asyncio.to_thread(_sample_vram)
                frac = min(0.99, elapsed / est_total) if est_total > 0 else 0.0
                await self._update(
                    job_id,
                    progress=round(frac, 3),
                    eta_s=round(max(0.0, est_total - elapsed), 1),
                    elapsed_s=round(elapsed, 1),
                    est_total_s=round(est_total, 1),
                    vram_pct=pct, vram_used_gb=used, vram_total_gb=tot,
                )
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            raise

    async def _stop_sampler(self) -> None:
        t = self._sampler
        self._sampler = None
        if t:
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass

    async def _consume(self) -> None:
        while True:
            job_id = await self.queue.get()
            self._current = job_id
            try:
                await self._process(job_id)
            except Exception:
                await self._update(job_id, status="FAILED", error=traceback.format_exc()[-2000:])
            finally:
                await self._stop_sampler()
                self._cancelled.discard(job_id)
                self._current = None
                self.queue.task_done()

    async def _process(self, job_id: int) -> None:
        async with SessionLocal() as s:
            job = await s.get(Job, job_id)
            if not job:
                return
            params = dict(job.params or {})
            project_id = job.project_id

        persona = await asyncio.to_thread(P.get_persona, params.get("persona_id", "noren"))
        use_lora = bool(params.get("use_lora", True))
        params.setdefault("save_dir", str(settings.tracks_dir / f"job_{job_id}"))
        Path(params["save_dir"]).mkdir(parents=True, exist_ok=True)

        dit_model = params.get("dit_model") or persona.generation.dit_model
        lora_scale = params.get("lora_scale")
        steps = int(params.get("inference_steps", persona.generation.inference_steps))
        duration = float(params.get("duration_s", -1.0))
        master = bool(params.get("master", True))

        # start the live VRAM + ETA sampler for the whole run
        t0 = time.time()
        est_total = _estimate_total(dit_model, steps, duration, master)
        self._sampler = asyncio.create_task(self._sample_loop(job_id, t0, est_total))

        async def phase(status, stage, log=None, progress=None):
            # the sampler owns the moving progress bar; phase() sets status/stage/logs
            fields = {"status": status, "stage": stage, "log": log or stage}
            if progress is not None:
                fields["progress"] = progress
            await self._update(job_id, **fields)

        if self._cancel_requested(job_id):
            await self._stop_sampler()
            return await phase("CANCELLED", "cancelled", progress=0.0)

        await phase("PREPARING", "preparing lyrics")
        lyrics = await asyncio.to_thread(P.prepare_lyrics, params, persona)
        await asyncio.to_thread(P.free_llm)

        if self._cancel_requested(job_id):
            await self._stop_sampler()
            return await phase("CANCELLED", "cancelled")

        await phase("LOADING_MODEL", f"loading {dit_model}")
        eng = await asyncio.to_thread(P.ensure_engine_ready, persona, use_lora, dit_model, lora_scale)

        is_repaint = bool(params.get("repaint"))
        n_consist = int(params.get("consistency_n") or 1)
        canon_ref = (persona.reference_audio or [None])[0]
        consistency_meta = None
        if is_repaint:
            await phase("GENERATING", "repainting region")
            outcome = await asyncio.to_thread(P.repaint_audio, eng, persona, params)
        elif n_consist > 1 and canon_ref:
            # VOIX CONSTANTE: generate N takes, keep the one closest to the canonical voice
            cands = []
            for i in range(n_consist):
                await phase("GENERATING", f"voix constante · prise {i + 1}/{n_consist}")
                pi = dict(params); pi["seed"] = -1          # distinct random take each time
                oc = await asyncio.to_thread(P.generate_audio, eng, persona, lyrics, pi)
                if oc.success and oc.audios:
                    cands.append(oc)
            if not cands:
                await self._stop_sampler()
                await self._update(job_id, status="FAILED", stage="generation failed",
                                   progress=0.0, error="aucune prise générée", log="aucune prise générée")
                return
            await phase("POST_PROCESSING", f"sélection de la voix la plus proche (sur {len(cands)} prises)")
            scored = await asyncio.to_thread(P.score_candidates,
                                             [c.audios[0].path for c in cands], canon_ref)
            outcome = cands[scored["best_index"]]
            consistency_meta = {**scored, "n": len(cands)}
            await self._update(job_id, log=(f"voix constante: prise {scored['best_index'] + 1}/{len(cands)} "
                                            f"retenue (similarité {scored['best_score']:.3f} vs voix canonique)"))
        else:
            await phase("GENERATING", "generating audio")
            outcome = await asyncio.to_thread(P.generate_audio, eng, persona, lyrics, params)
        if not outcome.success or not outcome.audios:
            await self._stop_sampler()
            msg = outcome.error or outcome.status_message or "generation failed"
            if "Insufficient free VRAM" in msg:
                if "xl" in dit_model:
                    msg += (" — le modèle XL-SFT 4B est lourd pour 16 Go sur une longue durée. "
                            "Réduis la durée, ou utilise le modèle SFT (conseillé pour les morceaux longs).")
                else:
                    msg += " — réduis la durée ou le nombre de variantes."
            await self._update(job_id, status="FAILED", stage="generation failed",
                               progress=0.0, error=msg, log=msg)
            return
        best = outcome.audios[0]
        wav = best.path

        await phase("ANALYZING", "analyzing")
        analysis = await asyncio.to_thread(P.analyze_path, wav)

        exports, master_analysis = {}, analysis
        if master:
            await phase("MASTERING", "mastering + export")
            basename = f"{persona.id}_{job_id}"
            res = await asyncio.to_thread(
                P.master_and_export, wav, str(settings.data_dir / "masters"), basename,
                float(params.get("target_lufs", -14.0)), bool(params.get("instrumental", False)),
                params.get("master_style", "naturel") != "vocal",   # vocal_aware
                params.get("master_style", "naturel"))               # style
            exports = res["exports"]
            master_analysis = res["analysis"]

        # stop live telemetry before the final commit so it can't overwrite progress=1.0
        await self._stop_sampler()
        actual = time.time() - t0
        _record_total(dit_model, master, actual)   # improve the ETA for next time

        # persist Track + finish job
        async with SessionLocal() as s:
            track = Track(
                project_id=project_id,
                title=params.get("title", "") or (lyrics.splitlines()[0][:60] if lyrics else "NØREN track"),
                persona_id=persona.id,
                caption=(outcome.lm_metadata or {}).get("caption", "") or persona.base_caption(),
                lyrics=lyrics,
                bpm=(outcome.lm_metadata or {}).get("bpm") or params.get("bpm"),
                keyscale=(outcome.lm_metadata or {}).get("keyscale", ""),
                duration_s=best.duration_s,
                language=persona.generation.language,
                seed=best.seed,
                wav_path=wav,
                exports=exports,
                analysis=master_analysis,
                lora=(persona.lora_adapters[0] if (use_lora and persona.lora_adapters) else ""),
                engine=outcome.engine,
                model_version=outcome.model_version,
                job_id=job_id,
            )
            s.add(track)
            await s.flush()
            job = await s.get(Job, job_id)
            job.status = "COMPLETED"
            job.stage = "done"
            job.progress = 1.0
            job.eta_s = 0.0
            job.elapsed_s = round(actual, 1)
            job.seed = best.seed
            job.engine = outcome.engine
            job.model_version = outcome.model_version
            job.track_id = track.id
            job.result = {"track_id": track.id, "wav": wav, "exports": exports,
                          "lm_metadata": outcome.lm_metadata, "time_costs": outcome.time_costs,
                          "consistency": consistency_meta}
            await s.commit()


worker = JobWorker()

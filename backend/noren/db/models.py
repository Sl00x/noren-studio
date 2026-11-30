"""SQLAlchemy models for NØREN STUDIO (projects, tracks, jobs)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    tracks: Mapped[list["Track"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    jobs: Mapped[list["Job"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Track(Base):
    __tablename__ = "tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))
    title: Mapped[str] = mapped_column(String(200), default="")
    persona_id: Mapped[str] = mapped_column(String(80), default="")
    caption: Mapped[str] = mapped_column(Text, default="")
    lyrics: Mapped[str] = mapped_column(Text, default="")
    bpm: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    keyscale: Mapped[str] = mapped_column(String(40), default="")
    duration_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    language: Mapped[str] = mapped_column(String(10), default="fr")
    seed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    wav_path: Mapped[str] = mapped_column(Text, default="")
    exports: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)      # {wav,flac,mp3,report}
    analysis: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    lora: Mapped[str] = mapped_column(String(300), default="")
    engine: Mapped[str] = mapped_column(String(60), default="")
    model_version: Mapped[str] = mapped_column(String(60), default="")
    job_id: Mapped[Optional[int]] = mapped_column(ForeignKey("jobs.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    project: Mapped["Project"] = relationship(back_populates="tracks")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "project_id": self.project_id, "title": self.title,
            "persona_id": self.persona_id, "caption": self.caption, "lyrics": self.lyrics,
            "bpm": self.bpm, "keyscale": self.keyscale, "duration_s": self.duration_s,
            "language": self.language, "seed": self.seed, "wav_path": self.wav_path,
            "exports": self.exports or {}, "analysis": self.analysis or {}, "lora": self.lora,
            "engine": self.engine, "model_version": self.model_version, "job_id": self.job_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))
    type: Mapped[str] = mapped_column(String(40), default="song")   # song | master | variation
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(30), default="PENDING")
    stage: Mapped[str] = mapped_column(String(60), default="")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    logs: Mapped[list[str]] = mapped_column(JSON, default=list)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    engine: Mapped[str] = mapped_column(String(60), default="")
    model_version: Mapped[str] = mapped_column(String(60), default="")
    seed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # live telemetry (updated by the worker's background sampler during a run)
    vram_pct: Mapped[float] = mapped_column(Float, default=0.0)        # whole-GPU VRAM used %
    vram_used_gb: Mapped[float] = mapped_column(Float, default=0.0)
    vram_total_gb: Mapped[float] = mapped_column(Float, default=0.0)
    eta_s: Mapped[float] = mapped_column(Float, default=0.0)           # estimated time remaining
    elapsed_s: Mapped[float] = mapped_column(Float, default=0.0)
    est_total_s: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    project: Mapped["Project"] = relationship(back_populates="jobs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "project_id": self.project_id, "type": self.type,
            "params": self.params or {}, "status": self.status, "stage": self.stage,
            "progress": self.progress, "logs": self.logs or [], "result": self.result or {},
            "error": self.error, "engine": self.engine, "model_version": self.model_version,
            "seed": self.seed, "track_id": self.track_id,
            "vram_pct": self.vram_pct or 0.0, "vram_used_gb": self.vram_used_gb or 0.0,
            "vram_total_gb": self.vram_total_gb or 0.0, "eta_s": self.eta_s or 0.0,
            "elapsed_s": self.elapsed_s or 0.0, "est_total_s": self.est_total_s or 0.0,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# Spec §10 job states
JOB_STATES = [
    "PENDING", "PREPARING", "LOADING_MODEL", "GENERATING",
    "POST_PROCESSING", "ANALYZING", "MASTERING", "COMPLETED", "FAILED", "CANCELLED",
]

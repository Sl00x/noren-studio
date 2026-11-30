"""Async SQLite session management."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from ..config import settings
from .models import Base

settings.ensure_dirs()
_DB_URL = f"sqlite+aiosqlite:///{settings.db_path.as_posix()}"

engine = create_async_engine(_DB_URL, echo=False, future=True)
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# columns added after the initial release — ALTER-ed in on existing DBs
_JOB_MIGRATIONS = {
    "vram_pct": "FLOAT", "vram_used_gb": "FLOAT", "vram_total_gb": "FLOAT",
    "eta_s": "FLOAT", "elapsed_s": "FLOAT", "est_total_s": "FLOAT",
}


def _migrate_jobs(sync_conn) -> None:
    rows = sync_conn.exec_driver_sql("PRAGMA table_info(jobs)").fetchall()
    existing = {r[1] for r in rows}
    for col, typ in _JOB_MIGRATIONS.items():
        if col not in existing:
            sync_conn.exec_driver_sql(f"ALTER TABLE jobs ADD COLUMN {col} {typ} DEFAULT 0")


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_jobs)   # add new telemetry columns to old DBs


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return SessionLocal

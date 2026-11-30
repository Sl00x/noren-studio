"""Run the NØREN STUDIO API server (and later the pywebview desktop window)."""

from __future__ import annotations

import os

HOST = os.environ.get("NOREN_HOST", "127.0.0.1")
PORT = int(os.environ.get("NOREN_PORT", "8010"))


def main() -> None:
    import uvicorn

    uvicorn.run("noren.api.app:app", host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()

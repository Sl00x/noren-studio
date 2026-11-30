"""
NØREN STUDIO desktop launcher: runs the FastAPI server in a background thread and
opens it in a native pywebview window (no browser tab, feels like software).

    uv run --directory engines/ACE-Step-1.5 python -m noren.desktop
"""

from __future__ import annotations

import threading
import time
import urllib.request

from .server import HOST, PORT


def _serve() -> None:
    import uvicorn

    config = uvicorn.Config("noren.api.app:app", host=HOST, port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    # signal handlers can only be installed on the main thread
    server.install_signal_handlers = lambda: None
    server.run()


def _wait_up(timeout_s: int = 90) -> bool:
    url = f"http://{HOST}:{PORT}/api/health"
    for _ in range(timeout_s * 2):
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> None:
    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    print(f"Starting NØREN STUDIO server on http://{HOST}:{PORT} …")
    if not _wait_up():
        print("ERROR: server did not come up.")
        return
    import webview

    webview.create_window(
        "NØREN STUDIO",
        f"http://{HOST}:{PORT}/",
        width=1320, height=860, min_size=(1040, 660),
        background_color="#0a0c0f",
    )
    webview.start()


if __name__ == "__main__":
    main()

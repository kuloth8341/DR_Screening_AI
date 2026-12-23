"""Local entrypoint to run the Explainable AI Diabetic Retinopathy Screening server."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    host = os.environ.get("DR_HOST", "127.0.0.1")
    port = int(os.environ.get("DR_PORT", "8000"))
    reload_enabled = os.environ.get("DR_RELOAD", "false").lower() == "true"
    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        reload=reload_enabled,
    )


if __name__ == "__main__":
    main()

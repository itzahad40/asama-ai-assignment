"""Root ASGI entrypoint (`main:app`) for Vercel zero-config FastAPI deployment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
P1_DIR = ROOT_DIR / "problem1-agent-network"
P2_SRC_DIR = ROOT_DIR / "problem2-linux-hw-assistant" / "src"

for path_entry in (str(P1_DIR), str(P2_SRC_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from app.main import app  # noqa: E402, F401

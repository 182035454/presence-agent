"""Pytest session bootstrap: isolate config and SQLite DATA_DIR BEFORE any test imports app.main."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import sys
import tempfile

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REAL_DATA_DIR = (_BACKEND_DIR / "data").resolve()

# Always isolate direct `pytest` runs from real .env and backend/data/*.db BEFORE test collection imports app.main
os.environ["PRESENCE_SKIP_DOTENV"] = "1"
os.environ.setdefault("PROVIDER_MODE", "replay")
os.environ.setdefault("TTS_PROVIDER", "synthetic")

_PYTEST_ISO_ROOT = tempfile.TemporaryDirectory(prefix="presence-pytest-iso-", ignore_cleanup_errors=True)
atexit.register(_PYTEST_ISO_ROOT.cleanup)

_existing_data_dir = os.environ.get("DATA_DIR", "").strip()
_needs_iso_dir = not _existing_data_dir
if _existing_data_dir:
    try:
        resolved = Path(_existing_data_dir).resolve()
        if resolved == _REAL_DATA_DIR or _REAL_DATA_DIR in resolved.parents:
            _needs_iso_dir = True
    except Exception:
        _needs_iso_dir = True

if _needs_iso_dir:
    os.environ["DATA_DIR"] = str(Path(_PYTEST_ISO_ROOT.name) / "data")


def _close_main_stores_before_cleanup() -> None:
    mod = sys.modules.get("app.main")
    if mod is None:
        return
    for attr in ("private_memory", "public_memory"):
        store = getattr(mod, attr, None)
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


# Registered AFTER _PYTEST_ISO_ROOT.cleanup so atexit LIFO closes SQLite handles before directory removal on Windows
atexit.register(_close_main_stores_before_cleanup)

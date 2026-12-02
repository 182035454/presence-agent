"""Offline local maintenance CLI to clear persisted controller pairing in private.db.

Use this only when the original controller tab was closed and you intentionally want to re-pair
a fresh browser tab on localhost. Never exposed to ordinary browser pages.

Example:
    cd backend
    .\\.venv\\Scripts\\python.exe scripts/reset_controller.py --confirm --data-dir ./data
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.memory import DomainMemoryStore  # noqa: E402


def reset_controller_pairing_offline(data_dir: Path) -> bool:
    """Clear controller_token_hash in private.db. Returns True if a pairing existed and was cleared."""
    priv_db = Path(data_dir) / "private.db"
    if not priv_db.exists():
        return False
    store = DomainMemoryStore(priv_db)
    try:
        existed = store.get_meta("controller_token_hash") is not None
        store.set_meta("controller_token_hash", None)
        return existed
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline reset of Presence Agent controller pairing.")
    parser.add_argument("--confirm", action="store_true", help="Required flag to confirm resetting controller pairing.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BACKEND_DIR / "data",
        help="Path to the data directory containing private.db (default: backend/data).",
    )
    args = parser.parse_args()
    if not args.confirm:
        print("Refusing to reset without --confirm.", file=sys.stderr)
        raise SystemExit(2)
    existed = reset_controller_pairing_offline(args.data_dir)
    if existed:
        print(f"Cleared persisted controller pairing in {args.data_dir / 'private.db'}.")
    else:
        print(f"No persisted controller pairing found in {args.data_dir / 'private.db'}.")


if __name__ == "__main__":
    main()

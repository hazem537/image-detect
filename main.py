"""Entry point for Playing Card Live Detector."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    templates = root / "assets" / "templates" / "ranks"
    if not templates.exists() or not any(templates.glob("*.jpg")):
        from scripts.generate_templates import generate

        print("Generating rank/suit templates...")
        generate()

    from app.ui import run_app

    run_app()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

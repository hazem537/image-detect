"""Generate rank and suit template images for card classification.

Run once after install:
    python scripts/generate_templates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RANKS_DIR = ROOT / "assets" / "templates" / "ranks"
SUITS_DIR = ROOT / "assets" / "templates" / "suits"

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["C", "D", "H", "S"]


def _blank(w: int, h: int) -> np.ndarray:
    return np.zeros((h, w), dtype=np.uint8)


def _draw_text(canvas: np.ndarray, text: str, scale: float = 2.2, thickness: int = 3) -> None:
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, (w - tw) // 2)
    y = max(th, (h + th) // 2 - baseline // 2)
    cv2.putText(canvas, text, (x, y), font, scale, 255, thickness, cv2.LINE_AA)


def _draw_club(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2 + 4
    r = min(w, h) // 6
    for dx, dy in ((0, -r), (-r, r // 2), (r, r // 2)):
        cv2.circle(img, (cx + dx, cy + dy), r, 255, -1, cv2.LINE_AA)
    stem_top = (cx, cy + r // 2)
    pts = np.array(
        [
            [cx - r // 3, h - 8],
            [cx + r // 3, h - 8],
            [cx + r // 5, stem_top[1]],
            [cx - r // 5, stem_top[1]],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], 255)


def _draw_diamond(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    rw, rh = w // 3, h // 3
    pts = np.array(
        [[cx, cy - rh], [cx + rw, cy], [cx, cy + rh], [cx - rw, cy]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], 255)


def _draw_heart(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2 - 4
    r = min(w, h) // 5
    cv2.circle(img, (cx - r, cy), r, 255, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + r, cy), r, 255, -1, cv2.LINE_AA)
    pts = np.array(
        [
            [cx - 2 * r, cy + r // 3],
            [cx + 2 * r, cy + r // 3],
            [cx, cy + 2 * r + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], 255)


def _draw_spade(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    r = min(w, h) // 5
    # Upside-down heart-like top
    pts = np.array(
        [
            [cx, cy - 2 * r],
            [cx + 2 * r, cy + r // 2],
            [cx - 2 * r, cy + r // 2],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], 255)
    cv2.circle(img, (cx - r, cy + r // 3), r, 255, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + r, cy + r // 3), r, 255, -1, cv2.LINE_AA)
    stem = np.array(
        [
            [cx - r // 3, h - 6],
            [cx + r // 3, h - 6],
            [cx + r // 5, cy + r],
            [cx - r // 5, cy + r],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [stem], 255)


SUIT_DRAWERS = {
    "C": _draw_club,
    "D": _draw_diamond,
    "H": _draw_heart,
    "S": _draw_spade,
}


def generate() -> None:
    RANKS_DIR.mkdir(parents=True, exist_ok=True)
    SUITS_DIR.mkdir(parents=True, exist_ok=True)

    for rank in RANKS:
        canvas = _blank(70, 125)
        scale = 1.6 if rank == "10" else 2.4
        thickness = 2 if rank == "10" else 3
        _draw_text(canvas, rank, scale=scale, thickness=thickness)
        # Soften edges slightly like a scanned glyph
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        _, canvas = cv2.threshold(canvas, 40, 255, cv2.THRESH_BINARY)
        cv2.imwrite(str(RANKS_DIR / f"{rank}.jpg"), canvas)

    for suit in SUITS:
        canvas = _blank(70, 100)
        SUIT_DRAWERS[suit](canvas)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        _, canvas = cv2.threshold(canvas, 40, 255, cv2.THRESH_BINARY)
        cv2.imwrite(str(SUITS_DIR / f"{suit}.jpg"), canvas)

    print(f"Wrote {len(RANKS)} rank templates to {RANKS_DIR}")
    print(f"Wrote {len(SUITS)} suit templates to {SUITS_DIR}")


if __name__ == "__main__":
    generate()
    sys.exit(0)

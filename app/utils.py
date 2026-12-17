"""Drawing helpers and card naming utilities."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


RANK_NAMES = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
SUIT_NAMES = ("C", "D", "H", "S")
SUIT_FULL = {"C": "Clubs", "D": "Diamonds", "H": "Hearts", "S": "Spades"}


@dataclass
class DetectedCard:
    """One detected and classified playing card."""

    corners: np.ndarray  # shape (4, 2), float/int in frame coords
    rank: str
    suit: str
    rank_score: float
    suit_score: float
    warped: np.ndarray | None = None
    score: float | None = None  # 0–100 when provided (e.g. YOLO)

    @property
    def name(self) -> str:
        return f"{self.rank}{self.suit}"

    @property
    def display_name(self) -> str:
        return f"{self.rank} of {SUIT_FULL.get(self.suit, self.suit)}"

    @property
    def confidence(self) -> float:
        if self.score is not None:
            return float(self.score)
        # Template matcher: lower difference scores are better.
        rank_conf = max(0.0, 100.0 - self.rank_score)
        suit_conf = max(0.0, 100.0 - self.suit_score)
        return (rank_conf + suit_conf) / 2.0


def parse_card_label(label: str) -> tuple[str, str]:
    """Parse model class names like 'AH', '10c', 'ace of hearts' into (rank, suit)."""
    raw = label.strip()
    lower = raw.lower().replace("_", " ").replace("-", " ")

    suit_map = {
        "c": "C",
        "clubs": "C",
        "club": "C",
        "d": "D",
        "diamonds": "D",
        "diamond": "D",
        "h": "H",
        "hearts": "H",
        "heart": "H",
        "s": "S",
        "spades": "S",
        "spade": "S",
    }
    rank_map = {
        "a": "A",
        "ace": "A",
        "j": "J",
        "jack": "J",
        "q": "Q",
        "queen": "Q",
        "k": "K",
        "king": "K",
        "10": "10",
        "t": "10",
        "1": "A",
    }
    for n in range(2, 10):
        rank_map[str(n)] = str(n)

    # Patterns: "ace of hearts", "king of clubs"
    if " of " in lower:
        left, right = lower.split(" of ", 1)
        rank = rank_map.get(left.strip(), left.strip().upper())
        suit = suit_map.get(right.strip(), "?")
        return rank, suit

    compact = "".join(ch for ch in raw.upper() if ch.isalnum())
    if len(compact) >= 2:
        suit = suit_map.get(compact[-1].lower(), "?")
        rank_part = compact[:-1]
        if rank_part in rank_map:
            return rank_map[rank_part], suit
        if rank_part.lower() in rank_map:
            return rank_map[rank_part.lower()], suit
        return rank_part, suit
    return "?", "?"


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def draw_detections(frame: np.ndarray, cards: list[DetectedCard]) -> np.ndarray:
    """Draw polygons and labels for detected cards onto a BGR frame."""
    out = frame
    for card in cards:
        pts = card.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=True, color=(40, 200, 80), thickness=2)

        tl = card.corners[0].astype(int)
        label = f"{card.name} ({card.confidence:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x, y = int(tl[0]), int(tl[1]) - 8
        y = max(th + 4, y)
        cv2.rectangle(
            out,
            (x - 2, y - th - 4),
            (x + tw + 2, y + baseline),
            (20, 20, 20),
            thickness=-1,
        )
        cv2.putText(
            out,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
    return out


def bgr_to_rgb_preview(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Resize for UI preview and convert BGR→RGB."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

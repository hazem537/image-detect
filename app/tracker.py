"""Temporal smoothing so card labels stay stable across frames."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from app.utils import DetectedCard


class DetectionSmoother:
    """Match detections across recent frames and majority-vote the card name."""

    def __init__(self, history: int = 8, iou_thresh: float = 0.35) -> None:
        self.history: deque[list[DetectedCard]] = deque(maxlen=history)
        self.iou_thresh = iou_thresh

    def reset(self) -> None:
        self.history.clear()

    def update(self, cards: list[DetectedCard]) -> list[DetectedCard]:
        self.history.append(cards)
        if not cards:
            return []

        past = [c for frame in self.history for c in frame]
        smoothed: list[DetectedCard] = []
        for card in cards:
            names: list[str] = []
            confs: list[float] = []
            for other in past:
                if _iou(card.corners, other.corners) >= self.iou_thresh:
                    names.append(other.name)
                    confs.append(other.confidence)
            if names:
                winner, _ = Counter(names).most_common(1)[0]
                if winner != card.name and names.count(winner) >= 2:
                    rank, suit = _split_name(winner)
                    card = DetectedCard(
                        corners=card.corners,
                        rank=rank,
                        suit=suit,
                        rank_score=card.rank_score,
                        suit_score=card.suit_score,
                        warped=card.warped,
                        score=float(np.mean(confs)) if confs else card.confidence,
                    )
            smoothed.append(card)
        return distinct_cards(smoothed)


def distinct_cards(cards: list[DetectedCard], iou_thresh: float = 0.45) -> list[DetectedCard]:
    """Keep one box per physical overlap, then one unique card name (highest confidence)."""
    if not cards:
        return []

    by_conf = sorted(cards, key=lambda c: c.confidence, reverse=True)
    kept: list[DetectedCard] = []
    for card in by_conf:
        if any(_iou(card.corners, other.corners) >= iou_thresh for other in kept):
            continue
        kept.append(card)

    unique: dict[str, DetectedCard] = {}
    for card in kept:
        name = card.name
        if name in ("?", "?") or name.endswith("?"):
            continue
        prev = unique.get(name)
        if prev is None or card.confidence > prev.confidence:
            unique[name] = card
    return list(unique.values())


def _split_name(name: str) -> tuple[str, str]:
    if len(name) >= 2:
        return name[:-1], name[-1]
    return "?", "?"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1 = a.min(axis=0)
    ax2, ay2 = a.max(axis=0)
    bx1, by1 = b.min(axis=0)
    bx2, by2 = b.max(axis=0)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))

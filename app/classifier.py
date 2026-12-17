"""Rank and suit classification via template matching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.utils import DetectedCard, RANK_NAMES, SUIT_NAMES


class CardClassifier:
    """Match warped card corners against rank/suit templates."""

    def __init__(self, templates_dir: str | Path) -> None:
        self.templates_dir = Path(templates_dir)
        self.rank_templates: dict[str, np.ndarray] = {}
        self.suit_templates: dict[str, np.ndarray] = {}
        self.rank_size = (70, 125)  # w, h
        self.suit_size = (70, 100)
        self.load_templates()

    def load_templates(self) -> None:
        ranks_dir = self.templates_dir / "ranks"
        suits_dir = self.templates_dir / "suits"

        self.rank_templates.clear()
        self.suit_templates.clear()

        for name in RANK_NAMES:
            path = ranks_dir / f"{name}.jpg"
            if not path.exists():
                path = ranks_dir / f"{name}.png"
            img = self._load_binary(path, self.rank_size)
            if img is not None:
                self.rank_templates[name] = img

        for name in SUIT_NAMES:
            path = suits_dir / f"{name}.jpg"
            if not path.exists():
                path = suits_dir / f"{name}.png"
            img = self._load_binary(path, self.suit_size)
            if img is not None:
                self.suit_templates[name] = img

        if not self.rank_templates or not self.suit_templates:
            raise FileNotFoundError(
                f"Missing rank/suit templates in {self.templates_dir}. "
                "Run: python scripts/generate_templates.py"
            )

    @staticmethod
    def _load_binary(path: Path, size: tuple[int, int]) -> np.ndarray | None:
        if not path.exists():
            return None
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return binary

    def classify(self, warped_bgr: np.ndarray, corners_full: np.ndarray) -> DetectedCard:
        rank_roi, suit_roi = self._extract_corner_rois(warped_bgr)
        rank, rank_score = self._best_match(rank_roi, self.rank_templates)
        suit, suit_score = self._best_match(suit_roi, self.suit_templates)
        return DetectedCard(
            corners=corners_full,
            rank=rank,
            suit=suit,
            rank_score=rank_score,
            suit_score=suit_score,
            warped=warped_bgr,
        )

    def _extract_corner_rois(self, warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Crop and binarize the top-left rank and suit regions from a warped card."""
        h, w = warped.shape[:2]
        # Typical playing-card corner layout on a 200x300 warp
        corner = warped[0 : int(h * 0.28), 0 : int(w * 0.28)]
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        ch, cw = binary.shape[:2]
        # Rank is upper part of corner, suit is below it
        rank_img = binary[0 : int(ch * 0.55), :]
        suit_img = binary[int(ch * 0.45) : ch, :]

        rank_img = self._trim_and_resize(rank_img, self.rank_size)
        suit_img = self._trim_and_resize(suit_img, self.suit_size)
        return rank_img, suit_img

    @staticmethod
    def _trim_and_resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Crop to content bounding box, then resize to template size."""
        coords = cv2.findNonZero(img)
        if coords is not None:
            x, y, bw, bh = cv2.boundingRect(coords)
            pad = 2
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(img.shape[1], x + bw + pad)
            y1 = min(img.shape[0], y + bh + pad)
            img = img[y0:y1, x0:x1]
        if img.size == 0:
            img = np.zeros((size[1], size[0]), dtype=np.uint8)
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _best_match(roi: np.ndarray, templates: dict[str, np.ndarray]) -> tuple[str, float]:
        """Return (name, difference_score). Lower score is better."""
        best_name = "?"
        best_score = float("inf")
        for name, tmpl in templates.items():
            # Absolute difference average (classic card detector metric)
            if roi.shape != tmpl.shape:
                cmp = cv2.resize(roi, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                cmp = roi
            diff = cv2.absdiff(cmp, tmpl)
            score = float(np.mean(diff))
            if score < best_score:
                best_score = score
                best_name = name
        return best_name, best_score

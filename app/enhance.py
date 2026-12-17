"""Lighting and sharpness helpers for more reliable card reads."""

from __future__ import annotations

import cv2
import numpy as np


def enhance_for_cards(frame_bgr: np.ndarray) -> np.ndarray:
    """CLAHE contrast + mild unsharp mask. Helps under dim or uneven light."""
    if frame_bgr.size == 0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    merged = cv2.merge((l_ch, a_ch, b_ch))
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.05)
    return cv2.addWeighted(out, 1.32, blur, -0.32, 0)

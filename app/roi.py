"""Scan-area (ROI) helpers in normalized 0–1 coordinates."""

from __future__ import annotations

import cv2
import numpy as np

# Default: inner table region
DEFAULT_SCAN = (0.12, 0.10, 0.88, 0.90)


def clamp_rect(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = rect
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    if x2 - x1 < 0.08:
        mid = (x1 + x2) / 2
        x1, x2 = max(0.0, mid - 0.04), min(1.0, mid + 0.04)
    if y2 - y1 < 0.08:
        mid = (y1 + y2) / 2
        y1, y2 = max(0.0, mid - 0.04), min(1.0, mid + 0.04)
    return (x1, y1, x2, y2)


def rect_to_pixels(
    rect: tuple[float, float, float, float], width: int, height: int, pad: float = 0.0
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = clamp_rect(rect)
    if pad:
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        x1, y1, x2, y2 = x1 - pw, y1 - ph, x2 + pw, y2 + ph
        x1, y1, x2, y2 = clamp_rect((x1, y1, x2, y2))
    return (
        int(x1 * width),
        int(y1 * height),
        int(x2 * width),
        int(y2 * height),
    )


def draw_scan_area(frame: np.ndarray, rect: tuple[float, float, float, float]) -> np.ndarray:
    """Dim outside the scan box and draw a labeled rectangle."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = rect_to_pixels(rect, w, h)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return frame

    dim = (frame.astype(np.float32) * 0.38).astype(np.uint8)
    out = dim
    out[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

    cv2.rectangle(out, (x1, y1), (x2, y2), (40, 210, 255), 2)
    for cx, cy in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        cv2.circle(out, (cx, cy), 6, (40, 210, 255), -1)

    label = "SCAN AREA  (drag to resize)"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    tx, ty = x1 + 8, max(y1 - 10, th + 6)
    cv2.rectangle(out, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (10, 40, 50), -1)
    cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 210, 255), 2, cv2.LINE_AA)
    return out

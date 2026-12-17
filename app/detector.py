"""Multi-card contour detection and perspective warp."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.utils import order_corners


@dataclass
class DetectorSettings:
    process_width: int = 960
    blur_ksize: int = 5
    block_size: int = 11
    c_value: int = 5
    min_area_ratio: float = 0.01  # fraction of process frame area
    max_area_ratio: float = 0.45
    min_aspect: float = 1.2  # height/width of upright card (~1.4)
    max_aspect: float = 1.8
    approx_epsilon: float = 0.02
    card_width: int = 200
    card_height: int = 300


@dataclass
class CardCandidate:
    corners_process: np.ndarray  # (4,2) in process-frame coords
    corners_full: np.ndarray  # (4,2) in original-frame coords
    warped: np.ndarray
    area: float


class CardDetector:
    """Find card-like quads and warp them to a fixed rectangle."""

    def __init__(self, settings: DetectorSettings | None = None) -> None:
        self.settings = settings or DetectorSettings()

    def detect(self, frame_bgr: np.ndarray) -> list[CardCandidate]:
        s = self.settings
        full_h, full_w = frame_bgr.shape[:2]

        # Downscale for speed
        scale = 1.0
        if full_w > s.process_width:
            scale = s.process_width / full_w
            proc = cv2.resize(
                frame_bgr,
                (int(full_w * scale), int(full_h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            proc = frame_bgr

        proc_h, proc_w = proc.shape[:2]
        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        k = s.blur_ksize if s.blur_ksize % 2 == 1 else s.blur_ksize + 1
        blur = cv2.GaussianBlur(gray, (k, k), 0)

        block = s.block_size if s.block_size % 2 == 1 else s.block_size + 1
        block = max(3, block)
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            s.c_value,
        )
        # Invert so card edges/ink are white-ish depending on table; also try edges
        thresh_inv = cv2.bitwise_not(thresh)

        # Combine adaptive thresh with Canny for robustness
        edges = cv2.Canny(blur, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        binary = cv2.bitwise_or(thresh_inv, edges)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(proc_w * proc_h)
        min_area = s.min_area_ratio * frame_area
        max_area = s.max_area_ratio * frame_area

        candidates: list[CardCandidate] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, s.approx_epsilon * peri, True)
            if len(approx) != 4:
                continue
            if not cv2.isContourConvex(approx):
                continue

            corners = order_corners(approx.reshape(4, 2))
            # Estimate upright aspect from warped size using side lengths
            w1 = np.linalg.norm(corners[1] - corners[0])
            w2 = np.linalg.norm(corners[2] - corners[3])
            h1 = np.linalg.norm(corners[3] - corners[0])
            h2 = np.linalg.norm(corners[2] - corners[1])
            width = max((w1 + w2) / 2.0, 1.0)
            height = max((h1 + h2) / 2.0, 1.0)

            # Cards may be landscape in image if rotated; normalize aspect
            aspect = max(height, width) / min(height, width)
            if aspect < s.min_aspect or aspect > s.max_aspect:
                continue

            # Ensure warp uses tall orientation (portrait card)
            if width > height:
                # rotate corner order so height becomes the long side
                corners = np.array(
                    [corners[1], corners[2], corners[3], corners[0]],
                    dtype=np.float32,
                )

            warped = self._warp(proc, corners, s.card_width, s.card_height)
            corners_full = corners / scale if scale != 1.0 else corners.copy()

            candidates.append(
                CardCandidate(
                    corners_process=corners,
                    corners_full=corners_full.astype(np.float32),
                    warped=warped,
                    area=float(area),
                )
            )

        # Deduplicate overlapping quads (keep largest area)
        return self._nms(candidates)

    def _warp(
        self, image: np.ndarray, corners: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        dst = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        return cv2.warpPerspective(image, matrix, (width, height))

    def _nms(self, cards: list[CardCandidate], iou_thresh: float = 0.35) -> list[CardCandidate]:
        if not cards:
            return []
        cards = sorted(cards, key=lambda c: c.area, reverse=True)
        kept: list[CardCandidate] = []
        for card in cards:
            if all(self._quad_iou(card.corners_process, k.corners_process) < iou_thresh for k in kept):
                kept.append(card)
        return kept

    @staticmethod
    def _quad_iou(a: np.ndarray, b: np.ndarray) -> float:
        """Approximate IoU using axis-aligned bounding boxes of the quads."""
        ax1, ay1 = a.min(axis=0)
        ax2, ay2 = a.max(axis=0)
        bx1, by1 = b.min(axis=0)
        bx2, by2 = b.max(axis=0)

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        iw = max(0.0, inter_x2 - inter_x1)
        ih = max(0.0, inter_y2 - inter_y1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return float(inter / (area_a + area_b - inter))

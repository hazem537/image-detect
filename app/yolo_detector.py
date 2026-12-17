"""Ready YOLO playing-card models (download from Hugging Face)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from app.enhance import enhance_for_cards
from app.roi import rect_to_pixels
from app.utils import DetectedCard, parse_card_label

# Best available public local weights: YOLOv8l trained on ~24k card images
LARGE_REPO = "koolguy06/playing-cards"
LARGE_FILE = "playing-cards.pt"
LARGE_URL = f"https://huggingface.co/{LARGE_REPO}/resolve/main/{LARGE_FILE}"
LARGE_LOCAL = "playing_cards_yolov8l.pt"

# Faster fallback: YOLOv8n
NANO_REPO = "mustafakemal0146/playing-cards-yolov8"
NANO_FILE = "playing_cards_model_0_playing-cards-colab.pt"
NANO_URL = f"https://huggingface.co/{NANO_REPO}/resolve/main/{NANO_FILE}"
NANO_LOCAL = "playing_cards_yolov8n.pt"

MODELS = {
    "Fast (YOLOv8n)": "nano",
    "Accurate (YOLOv8l)": "large",
}

# One loaded network per variant, shared by all camera seats (saves RAM).
_SHARED_WEIGHTS: dict[str, object] = {}


class YoloCardDetector:
    """Detect and identify multiple cards with a ready internet model."""

    def __init__(
        self,
        models_dir: str | Path,
        conf: float = 0.35,
        iou: float = 0.45,
        variant: str = "nano",
        imgsz: int = 640,
        enhance: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.conf = conf
        self.iou = iou
        self.variant = variant
        self.imgsz = imgsz
        self.enhance = enhance
        self._models: dict[str, object] = {}
        self._active_variant: str | None = None

    @property
    def ready(self) -> bool:
        return self.variant in self._models or bool(self._models)

    def ensure_weights(self, variant: str) -> Path:
        if variant == "large":
            path = self.models_dir / LARGE_LOCAL
            return self._download(path, LARGE_REPO, LARGE_FILE, LARGE_URL, min_size=10_000_000)
        path = self.models_dir / NANO_LOCAL
        return self._download(path, NANO_REPO, NANO_FILE, NANO_URL, min_size=1_000_000)

    def _download(
        self, dest: Path, repo_id: str, filename: str, url: str, min_size: int
    ) -> Path:
        if dest.exists() and dest.stat().st_size > min_size:
            return dest
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
            dest.write_bytes(Path(downloaded).read_bytes())
            return dest
        except Exception:
            print(f"Downloading card model...\n{url}")
            urllib.request.urlretrieve(url, dest)
            return dest

    def load(self, variant: str | None = None) -> None:
        from ultralytics import YOLO

        variant = variant or self.variant
        if variant in _SHARED_WEIGHTS:
            self._models[variant] = _SHARED_WEIGHTS[variant]
            self._active_variant = variant
            self.variant = variant
            return
        path = self.ensure_weights(variant)
        model = YOLO(str(path))
        _SHARED_WEIGHTS[variant] = model
        self._models[variant] = model
        self._active_variant = variant
        self.variant = variant

    def load_preferred(self) -> str:
        """Load the light model first so startup stays fast."""
        self.load("nano")
        return "nano"

    def detect(
        self,
        frame_bgr: np.ndarray,
        scan_rect: tuple[float, float, float, float] | None = None,
        use_enhance: bool | None = None,
    ) -> list[DetectedCard]:
        variant = self.variant
        if variant not in self._models:
            try:
                self.load(variant)
            except Exception:
                if "nano" not in self._models:
                    self.load("nano")
                variant = "nano"
                self.variant = "nano"

        model = self._models[variant]
        imgsz = int(self.imgsz)
        do_enhance = self.enhance if use_enhance is None else use_enhance

        h, w = frame_bgr.shape[:2]
        ox = oy = 0
        work = frame_bgr
        if scan_rect is not None:
            x1, y1, x2, y2 = rect_to_pixels(scan_rect, w, h, pad=0.02)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 32 or y2 - y1 < 32:
                return []
            work = frame_bgr[y1:y2, x1:x2]
            ox, oy = x1, y1

        if do_enhance:
            work = enhance_for_cards(work)

        results = model.predict(
            source=work,
            conf=self.conf,
            iou=self.iou,
            imgsz=imgsz,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        names = result.names or {}
        cards: list[DetectedCard] = []
        if result.boxes is None or len(result.boxes) == 0:
            return cards

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = box.tolist()
            label = str(names.get(int(cls_id), str(cls_id)))
            rank, suit = parse_card_label(label)
            corners = np.array(
                [
                    [x1 + ox, y1 + oy],
                    [x2 + ox, y1 + oy],
                    [x2 + ox, y2 + oy],
                    [x1 + ox, y2 + oy],
                ],
                dtype=np.float32,
            )
            miss = max(0.0, 100.0 - float(conf) * 100.0)
            cards.append(
                DetectedCard(
                    corners=corners,
                    rank=rank,
                    suit=suit,
                    rank_score=miss,
                    suit_score=miss,
                    score=float(conf) * 100.0,
                )
            )
        return cards

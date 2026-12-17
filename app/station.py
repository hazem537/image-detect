"""One live camera instance: preview, scan box, start/stop, card list."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Callable, Optional

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from app.camera import CameraStream
from app.roi import DEFAULT_SCAN, clamp_rect, draw_scan_area
from app.theme import BRASS, BRASS_DARK, CANVAS, GO, INK, MUTED, PANEL, STOP
from app.tracker import DetectionSmoother, distinct_cards
from app.utils import DetectedCard, bgr_to_rgb_preview, draw_detections
from app.yolo_detector import MODELS, YoloCardDetector

SNAPSHOTS_DIR = Path(__file__).resolve().parents[1] / "snapshots"
TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"


class CameraStation(ctk.CTkFrame):
    def __init__(
        self,
        master,
        player_id: str,
        models_dir: str | Path,
        get_cameras: Callable[[], list[tuple[int, str]]],
        busy_indexes: Callable[[], set[int]],
        detect_interval: Callable[[], int],
        scan_only: Callable[[], bool],
        imgsz: Callable[[], int],
        enhance: Callable[[], bool],
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master, fg_color=PANEL, corner_radius=8)
        self.player_id = player_id
        self.title = player_id.upper()
        self._get_cameras = get_cameras
        self._busy_indexes = busy_indexes
        self._detect_interval = detect_interval
        self._scan_only = scan_only
        self._imgsz = imgsz
        self._enhance = enhance
        self._on_status = on_status

        self.yolo = YoloCardDetector(models_dir, variant="nano", imgsz=640, enhance=False)
        self.camera = CameraStream()
        self.smoother = DetectionSmoother()

        self.running = False
        self._frozen = False
        self._frozen_frame: Optional[np.ndarray] = None
        self._photo: ImageTk.PhotoImage | None = None
        self.last_cards: list[DetectedCard] = []
        self._last_bgr: Optional[np.ndarray] = None
        self._fps = 0.0
        self._frame_count = 0
        self._fps_t0 = time.perf_counter()
        self._skip = 0
        self._scan_rect = DEFAULT_SCAN
        self._drag_start: tuple[float, float] | None = None
        self._preview_origin = (0, 0)
        self._preview_size = (1, 1)
        self._canvas_image_id: int | None = None
        self._mirror = ctk.BooleanVar(value=False)
        self._lock_scan = ctk.BooleanVar(value=False)
        self._cam_label = ctk.StringVar(value="No cameras")
        self._model_choice = ctk.StringVar(value="Fast (YOLOv8n)")
        self._source = ctk.StringVar(value="Camera")
        self._loop_video = ctk.BooleanVar(value=True)
        self._video_path: Optional[str] = None

        self._build()

    @property
    def model_label(self) -> str:
        return self._model_choice.get()

    def _build(self) -> None:
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))

        self.title_lbl = ctk.CTkLabel(
            bar, text=self.title, font=ctk.CTkFont(size=15, weight="bold"), text_color=INK
        )
        self.title_lbl.pack(side="left", padx=(0, 10))

        self.source_menu = ctk.CTkOptionMenu(
            bar,
            values=["Camera", "Video"],
            variable=self._source,
            command=self._on_source,
            width=92,
            fg_color=BRASS_DARK,
            button_color=BRASS,
            button_hover_color=BRASS_DARK,
            text_color="#1b1814",
        )
        self.source_menu.pack(side="left", padx=4)

        self.camera_menu = ctk.CTkOptionMenu(
            bar,
            values=["No cameras"],
            variable=self._cam_label,
            width=190,
            fg_color=BRASS_DARK,
            button_color=BRASS,
            button_hover_color=BRASS_DARK,
            text_color="#1b1814",
        )
        self.camera_menu.pack(side="left", padx=4)
        self.video_btn = ctk.CTkButton(
            bar, text="Open video", width=96, fg_color=BRASS_DARK, command=self._pick_video
        )
        self.video_btn.pack(side="left", padx=4)

        self.model_menu = ctk.CTkOptionMenu(
            bar,
            values=list(MODELS.keys()),
            variable=self._model_choice,
            command=self._on_model,
            width=168,
            fg_color=BRASS_DARK,
            button_color=BRASS,
            button_hover_color=BRASS_DARK,
            text_color="#1b1814",
        )
        self.model_menu.pack(side="left", padx=4)

        self.start_btn = ctk.CTkButton(
            bar, text="Start", width=72, fg_color=GO, hover_color="#2f5540",
            command=self.toggle,
        )
        self.start_btn.pack(side="left", padx=4)
        self.freeze_btn = ctk.CTkButton(
            bar, text="Freeze", width=72, state="disabled", fg_color=BRASS_DARK,
            command=self.toggle_freeze,
        )
        self.freeze_btn.pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Snap", width=60, fg_color=BRASS_DARK, command=self.save_snapshot).pack(
            side="left", padx=4
        )
        ctk.CTkCheckBox(
            bar, text="Mirror", variable=self._mirror, width=70, text_color=MUTED,
            fg_color=BRASS, hover_color=BRASS_DARK,
        ).pack(side="left", padx=6)
        ctk.CTkCheckBox(
            bar, text="Lock scan", variable=self._lock_scan, width=90, text_color=MUTED,
            fg_color=BRASS, hover_color=BRASS_DARK,
        ).pack(side="left", padx=4)
        ctk.CTkCheckBox(
            bar, text="Loop video", variable=self._loop_video, width=100, text_color=MUTED,
            fg_color=BRASS, hover_color=BRASS_DARK,
        ).pack(side="left", padx=4)

        self.preview = tk.Canvas(self, bg=CANVAS, highlightthickness=0, cursor="crosshair")
        self.preview.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)
        self.preview.bind("<ButtonPress-1>", self._on_press)
        self.preview.bind("<B1-Motion>", self._on_drag)
        self.preview.bind("<ButtonRelease-1>", self._on_release)
        self.preview.create_text(
            16, 16, anchor="nw", fill=MUTED, font=("Segoe UI", 12),
            text=f"{self.title}: Camera or Video, then drag a scan box. Distinct cards only.",
        )

        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 10))
        self.cards_lbl = ctk.CTkLabel(
            foot, text="No cards", anchor="w", text_color=INK, font=ctk.CTkFont(size=13)
        )
        self.cards_lbl.pack(side="left", fill="x", expand=True)
        self.meta_lbl = ctk.CTkLabel(foot, text="idle", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.meta_lbl.pack(side="right")

    @property
    def camera_index(self) -> Optional[int]:
        return self.camera.index

    def refresh_cameras(self, cameras: list[tuple[int, str]]) -> None:
        busy = self._busy_indexes()
        mine = self.camera.index
        available = [(i, n) for i, n in cameras if i == mine or i not in busy]
        if not available:
            self.camera_menu.configure(values=["No free cameras"])
            self._cam_label.set("No free cameras")
            return
        labels = [n for _, n in available]
        self.camera_menu.configure(values=labels)
        current = self._cam_label.get()
        if current not in labels:
            self._cam_label.set(labels[0])

    def _on_source(self, value: str) -> None:
        if value == "Video" and not self._video_path:
            self._pick_video()

    def _pick_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.winfo_toplevel(),
            title=f"{self.title} — open video",
            filetypes=[
                ("Video", "*.mp4 *.avi *.mkv *.mov *.webm *.m4v *.wmv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self._video_path = path
        self._source.set("Video")
        name = Path(path).name
        self.meta_lbl.configure(text=f"video ready: {name}")
        if self._on_status:
            self._on_status(f"{self.title} video: {name}")

    def _on_model(self, value: str) -> None:
        variant = MODELS.get(value, "nano")
        try:
            self.yolo.load(variant)
            if self._on_status:
                self._on_status(f"{self.title} model: {value}")
        except Exception as exc:
            self._model_choice.set("Fast (YOLOv8n)")
            self.yolo.variant = "nano"
            if self._on_status:
                self._on_status(f"{self.title} could not load {value}: {exc}")

    def _selected_index(self) -> Optional[int]:
        label = self._cam_label.get()
        for idx, name in self._get_cameras():
            if name == label:
                return idx
        # "Camera N (...)" fallback
        if label.startswith("Camera "):
            try:
                return int(label.split()[1])
            except ValueError:
                return None
        return None

    def toggle(self) -> None:
        if self.running:
            self.stop()
            return
        if self._source.get() == "Video":
            if not self._video_path:
                self._pick_video()
            if not self._video_path:
                self.meta_lbl.configure(text="pick a video")
                return
            if not self.camera.open_video(self._video_path, loop=bool(self._loop_video.get())):
                self.meta_lbl.configure(text="failed to open video")
                return
            live_note = f"video {Path(self._video_path).name}"
        else:
            idx = self._selected_index()
            if idx is None:
                self.meta_lbl.configure(text="pick a camera")
                return
            if idx in self._busy_indexes():
                self.meta_lbl.configure(text="camera already in use")
                return
            if not self.camera.open(idx):
                self.meta_lbl.configure(text=f"failed to open {idx}")
                return
            live_note = f"cam {idx} live"
        self.running = True
        self._frozen = False
        self._skip = 0
        self.smoother.reset()
        self.start_btn.configure(text="Stop", fg_color=STOP, hover_color="#6e3128")
        self.freeze_btn.configure(state="normal")
        self.meta_lbl.configure(text=live_note)

    def stop(self) -> None:
        self.running = False
        self._frozen = False
        self._frozen_frame = None
        self.camera.close()
        self.start_btn.configure(text="Start", fg_color=GO, hover_color="#2f5540")
        self.freeze_btn.configure(text="Freeze", state="disabled")
        self.preview.delete("all")
        self._photo = None
        self._canvas_image_id = None
        self.preview.create_text(
            16, 16, anchor="nw", fill=MUTED, font=("Segoe UI", 12),
            text="Camera stopped.",
        )
        self.meta_lbl.configure(text="idle")

    def toggle_freeze(self) -> None:
        if not self.running:
            return
        self._frozen = not self._frozen
        self.freeze_btn.configure(text="Resume" if self._frozen else "Freeze")

    def save_snapshot(self) -> None:
        if self._last_bgr is None:
            self.meta_lbl.configure(text="no frame")
            return
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        name = time.strftime(f"{self.title.replace(' ', '_').lower()}_%Y%m%d_%H%M%S.jpg")
        path = SNAPSHOTS_DIR / name
        cv2.imwrite(str(path), self._last_bgr)
        self.meta_lbl.configure(text=f"saved {path.name}")

    def tick(self) -> None:
        if not self.running or not self.camera.is_open:
            return
        if self._frozen and self._frozen_frame is not None:
            frame = self._frozen_frame.copy()
        else:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                if self.camera.kind == "video" and not self.camera.loop:
                    self.meta_lbl.configure(text="video ended")
                    self._frozen = True
                    self.freeze_btn.configure(text="Resume")
                    return
                self.meta_lbl.configure(text="frame grab failed")
                return
            if self._frozen:
                self._frozen_frame = frame.copy()

        self.camera.loop = bool(self._loop_video.get())
        if self._mirror.get():
            frame = cv2.flip(frame, 1)

        interval = self._detect_interval()
        self._skip += 1
        if self._skip >= interval:
            self._skip = 0
            self.yolo.imgsz = self._imgsz()
            self.yolo.enhance = self._enhance()
            roi = self._scan_rect if self._scan_only() else None
            cards = self.yolo.detect(frame, scan_rect=roi)
            self.last_cards = distinct_cards(self.smoother.update(cards))
        cards = self.last_cards

        display = draw_scan_area(frame.copy(), self._scan_rect)
        display = draw_detections(display, cards)
        self._last_bgr = display
        self._show(display)

        self._frame_count += 1
        now = time.perf_counter()
        if now - self._fps_t0 >= 0.5:
            self._fps = self._frame_count / (now - self._fps_t0)
            self._frame_count = 0
            self._fps_t0 = now

        if cards:
            names = "   ".join(f"{c.name} {c.confidence:.0f}%" for c in cards)
        else:
            names = "No cards"
        self.cards_lbl.configure(text=names)
        self.meta_lbl.configure(text=f"{self.camera.label}  ·  {len(cards)} cards  ·  {self._fps:.0f} FPS")

    def _show(self, display: np.ndarray) -> None:
        rgb = bgr_to_rgb_preview(display, max_width=900)
        image = Image.fromarray(rgb)
        cw = max(self.preview.winfo_width(), 320)
        ch = max(self.preview.winfo_height(), 200)
        image.thumbnail((cw - 6, ch - 6), Image.Resampling.LANCZOS)
        iw, ih = image.size
        ox = max(0, (cw - iw) // 2)
        oy = max(0, (ch - ih) // 2)
        self._preview_origin = (ox, oy)
        self._preview_size = (iw, ih)
        self._photo = ImageTk.PhotoImage(image)
        if self._canvas_image_id is None:
            self.preview.delete("all")
            self._canvas_image_id = self.preview.create_image(ox, oy, anchor="nw", image=self._photo)
        else:
            self.preview.coords(self._canvas_image_id, ox, oy)
            self.preview.itemconfigure(self._canvas_image_id, image=self._photo)

    def _to_norm(self, x: int, y: int) -> tuple[float, float] | None:
        ox, oy = self._preview_origin
        pw, ph = self._preview_size
        if pw <= 1 or ph <= 1:
            return None
        px, py = x - ox, y - oy
        if px < 0 or py < 0 or px > pw or py > ph:
            return None
        return (px / pw, py / ph)

    def _on_press(self, event) -> None:
        if not self.running or self._lock_scan.get():
            return
        pos = self._to_norm(event.x, event.y)
        if pos:
            self._drag_start = pos

    def _on_drag(self, event) -> None:
        if self._drag_start is None:
            return
        pos = self._to_norm(event.x, event.y)
        if not pos:
            return
        x1, y1 = self._drag_start
        self._scan_rect = clamp_rect((x1, y1, pos[0], pos[1]))

    def _on_release(self, event) -> None:
        if self._drag_start is None:
            return
        self._on_drag(event)
        self._drag_start = None
        self.smoother.reset()

    def destroy(self) -> None:
        self.stop()
        super().destroy()

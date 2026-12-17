"""Desktop shell: four player seats (p1–p4), each with its own camera and model."""

from __future__ import annotations

from pathlib import Path

import customtkinter as ctk

from app.camera import list_cameras
from app.hand_log import HandTracker
from app.output import PLAYERS, TableSink
from app.station import CameraStation
from app.theme import BG, BRASS, BRASS_DARK, INK, MUTED, PANEL, STOP
from app.yolo_detector import YoloCardDetector

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "assets" / "models"
OUTPUT_PATH = ROOT / "output" / "table.json"
HANDS_PATH = ROOT / "output" / "hands.json"
LOG_PATH = ROOT / "output" / "hand_log.jsonl"


class CardDetectorApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Card Table — P1 P2 P3 P4")
        self.geometry("1480x860")
        self.minsize(1180, 700)
        self.configure(fg_color=BG)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.sink = TableSink(OUTPUT_PATH)
        self.hands = HandTracker(LOG_PATH, HANDS_PATH)
        self._cameras: list[tuple[int, str]] = []
        self.stations: list[CameraStation] = []

        self._enhance = ctk.BooleanVar(value=False)
        self._scan_only = ctk.BooleanVar(value=True)
        self._log_on = ctk.BooleanVar(value=True)
        self._imgsz_choice = ctk.StringVar(value="640")

        self._build()
        self._refresh_cameras()
        for pid in PLAYERS:
            self._add_player(pid)
        self._layout_stations()
        self.after(150, self._preload_yolo)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(20, self._tick)

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)

        header = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, height=92)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)

        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left", padx=16, pady=12)
        ctk.CTkLabel(
            left, text="Card Table", font=ctk.CTkFont(size=22, weight="bold"), text_color=INK
        ).pack(anchor="w")
        ctk.CTkLabel(
            left,
            text="Four seats · each camera picks its own model · distinct cards → p1–p4",
            text_color=MUTED,
            font=ctk.CTkFont(size=12),
        ).pack(anchor="w")

        shared = ctk.CTkFrame(header, fg_color="transparent")
        shared.pack(side="right", padx=16, pady=8)

        row = ctk.CTkFrame(shared, fg_color="transparent")
        row.pack(anchor="e")
        self.imgsz_menu = ctk.CTkOptionMenu(
            row,
            values=["416", "640", "960"],
            variable=self._imgsz_choice,
            width=90,
            fg_color=BRASS_DARK,
            button_color=BRASS,
            button_hover_color=BRASS_DARK,
            text_color="#1b1814",
        )
        self.imgsz_menu.pack(side="left", padx=4)
        ctk.CTkCheckBox(
            row, text="Lighting", variable=self._enhance,
            text_color=INK, fg_color=BRASS, hover_color=BRASS_DARK, width=90,
        ).pack(side="left", padx=6)
        ctk.CTkCheckBox(
            row, text="Scan box only", variable=self._scan_only,
            text_color=INK, fg_color=BRASS, hover_color=BRASS_DARK, width=120,
        ).pack(side="left", padx=4)
        ctk.CTkCheckBox(
            row, text="Hand log", variable=self._log_on, command=self._on_log_toggle,
            text_color=INK, fg_color=BRASS, hover_color=BRASS_DARK, width=95,
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            row, text="Refresh cams", width=110, fg_color=BRASS_DARK, command=self._refresh_cameras,
        ).pack(side="left", padx=4)

        row2 = ctk.CTkFrame(shared, fg_color="transparent")
        row2.pack(anchor="e", pady=(6, 0))
        self.skip_label = ctk.CTkLabel(row2, text="Detect every 4 frames", text_color=MUTED)
        self.skip_label.pack(side="left", padx=(0, 8))
        self.skip_slider = ctk.CTkSlider(
            row2, from_=1, to=10, number_of_steps=9, width=140,
            progress_color=BRASS, button_color=INK, command=self._on_skip,
        )
        self.skip_slider.set(4)
        self.skip_slider.pack(side="left")

        self.grid_host = ctk.CTkFrame(self, fg_color=BG)
        self.grid_host.grid(row=1, column=0, sticky="nsew", padx=10, pady=(8, 4))

        log_wrap = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        log_wrap.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))
        log_bar = ctk.CTkFrame(log_wrap, fg_color="transparent")
        log_bar.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(
            log_bar, text="Hand log", font=ctk.CTkFont(size=14, weight="bold"), text_color=INK
        ).pack(side="left")
        ctk.CTkLabel(
            log_bar,
            text="drew = added to hand   ·   played = removed from hand",
            text_color=MUTED,
        ).pack(side="left", padx=12)
        ctk.CTkButton(log_bar, text="Clear log", width=90, fg_color=BRASS_DARK, command=self._clear_log).pack(
            side="right", padx=4
        )
        ctk.CTkButton(
            log_bar, text="Reset hands", width=100, fg_color=STOP, hover_color="#6e3128",
            command=self._reset_hands,
        ).pack(side="right", padx=4)
        self.log_box = ctk.CTkTextbox(log_wrap, height=120, activate_scrollbars=True, font=ctk.CTkFont(size=13))
        self.log_box.pack(fill="x", padx=10, pady=(0, 8))
        self.log_box.insert("1.0", "Hand log is on. Cards that stay in view are drawn; cards that leave are played.\n")
        self.log_box.configure(state="disabled")

        footer = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        footer.grid(row=3, column=0, sticky="ew")
        self.table_lbl = ctk.CTkLabel(
            footer,
            text="P1 —  ·  P2 —  ·  P3 —  ·  P4 —",
            text_color=INK,
            anchor="w",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.table_lbl.pack(fill="x", padx=16, pady=(8, 2))
        self.status = ctk.CTkLabel(
            footer,
            text="Loading…",
            text_color=MUTED,
            anchor="w",
            font=ctk.CTkFont(size=12),
        )
        self.status.pack(fill="x", padx=16, pady=(0, 8))

    def _preload_yolo(self) -> None:
        self.status.configure(text="Loading Fast YOLO (shared weights, per-seat settings)…")
        self.update_idletasks()
        try:
            YoloCardDetector(MODELS_DIR).load("nano")
            for station in self.stations:
                station.yolo.load("nano")
            self.status.configure(
                text=f"Ready. Hands → {HANDS_PATH.name}  ·  events → {LOG_PATH.name}"
            )
        except Exception as exc:
            self.status.configure(text=f"YOLO failed to load: {exc}")

    def _on_log_toggle(self) -> None:
        self.hands.enabled = bool(self._log_on.get())
        self.status.configure(text="Hand log on" if self.hands.enabled else "Hand log off")

    def _append_log_lines(self, events: list) -> None:
        if not events:
            return
        self.log_box.configure(state="normal")
        for ev in events:
            self.log_box.insert("end", self.hands.format_event(ev) + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self.hands.events.clear()
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.insert("1.0", "Log cleared. Remaining hands kept.\n")
        self.log_box.configure(state="disabled")

    def _reset_hands(self) -> None:
        self.hands.reset()
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.insert("1.0", "Hands reset. Next stable detections will log as drawn.\n")
        self.log_box.configure(state="disabled")
        self.status.configure(text="Player hands cleared")

    def _on_skip(self, value: float) -> None:
        n = max(1, int(round(value)))
        self.skip_label.configure(text=f"Detect every {n} frame{'s' if n != 1 else ''}")

    def _detect_interval(self) -> int:
        return max(1, int(round(self.skip_slider.get())))

    def _imgsz(self) -> int:
        try:
            return int(self._imgsz_choice.get())
        except ValueError:
            return 640

    def _busy_indexes(self) -> set[int]:
        return {s.camera_index for s in self.stations if s.camera_index is not None and s.running}

    def _all_cameras(self) -> list[tuple[int, str]]:
        return self._cameras

    def _refresh_cameras(self) -> None:
        listed = list_cameras(skip_indexes=self._busy_indexes())
        self._cameras = listed
        for station in self.stations:
            station.refresh_cameras(listed)

    def _add_player(self, player_id: str) -> None:
        station = CameraStation(
            self.grid_host,
            player_id=player_id,
            models_dir=MODELS_DIR,
            get_cameras=self._all_cameras,
            busy_indexes=self._busy_indexes,
            detect_interval=self._detect_interval,
            scan_only=lambda: bool(self._scan_only.get()),
            imgsz=self._imgsz,
            enhance=lambda: bool(self._enhance.get()),
            on_status=lambda msg: self.status.configure(text=msg),
        )
        self.stations.append(station)
        station.refresh_cameras(self._cameras)

    def _layout_stations(self) -> None:
        host = self.grid_host
        for r in range(2):
            host.grid_rowconfigure(r, weight=1)
        for c in range(2):
            host.grid_columnconfigure(c, weight=1)
        for i, station in enumerate(self.stations):
            r, c = divmod(i, 2)
            station.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)

    def _table_line(self) -> str:
        parts = []
        for pid in PLAYERS:
            cards = sorted(self.hands.remaining.get(pid, set()))
            parts.append(f"{pid.upper()} {' '.join(cards) if cards else '—'}")
        return "   ·   ".join(parts)

    def _tick(self) -> None:
        try:
            for station in list(self.stations):
                station.tick()
            payload = self.sink.publish(self.stations, tracker=None)
            new_events = self.hands.update(payload)
            payload = self.sink.merge_hands(payload, self.hands)
            self.sink.last_payload = payload
            if new_events:
                self.sink.write_now(payload)
            self._append_log_lines(new_events)
            self.table_lbl.configure(text=self._table_line())
        except Exception as exc:
            self.status.configure(text=f"Error: {exc}")
        self.after(16, self._tick)

    def _on_close(self) -> None:
        try:
            payload = self.sink.publish(self.stations, min_interval=0, tracker=self.hands)
            self.hands.update(payload)
        except Exception:
            pass
        for station in list(self.stations):
            station.stop()
        self.destroy()


def run_app() -> None:
    app = CardDetectorApp()
    app.mainloop()

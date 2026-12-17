"""Firebase-ready table snapshot: p1–p4 with distinct card lists.

Write locally now (`output/table.json`). Later the same dict can be
pushed to Firebase Realtime Database / Firestore as:
    { p1: {...}, p2: {...}, p3: {...}, p4: {...} }
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLAYERS = ("p1", "p2", "p3", "p4")


def empty_player(player_id: str) -> dict[str, Any]:
    return {
        "player": player_id,
        "cards": [],
        "count": 0,
        "items": [],
        "camera": None,
        "source": None,
        "video": None,
        "model": None,
        "live": False,
    }


def build_table(stations) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_ms": int(time.time() * 1000),
    }
    for pid in PLAYERS:
        payload[pid] = empty_player(pid)

    for station in stations:
        pid = getattr(station, "player_id", None)
        if pid not in payload:
            continue
        cards = list(getattr(station, "last_cards", []) or [])
        names = []
        items = []
        seen = set()
        for card in cards:
            if card.name in seen:
                continue
            seen.add(card.name)
            names.append(card.name)
            items.append(
                {
                    "code": card.name,
                    "name": card.display_name,
                    "conf": round(float(card.confidence), 1),
                }
            )
        payload[pid] = {
            "player": pid,
            "cards": names,
            "count": len(names),
            "items": items,
            "camera": station.camera_index,
            "source": getattr(station.camera, "kind", "camera"),
            "video": getattr(station.camera, "path", None),
            "model": station.model_label,
            "live": bool(station.running),
            "remaining": names,
            "drawn": [],
            "played": [],
        }
    return payload


class TableSink:
    """Throttle-write the p1–p4 snapshot for later Firebase submit."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_write = 0.0
        self.last_payload: dict[str, Any] = build_table([])

    def merge_hands(self, payload: dict[str, Any], tracker) -> dict[str, Any]:
        """Attach remaining / last drawn / last played from the hand tracker."""
        last_by_player: dict[str, list] = {p: [] for p in PLAYERS}
        for ev in reversed(list(tracker.events)):
            last_by_player[ev["player"]].append(ev)
        for pid in PLAYERS:
            remaining = sorted(tracker.remaining.get(pid, set()))
            drawn = [e["card"] for e in last_by_player[pid] if e["action"] == "drawn"][:5]
            played = [e["card"] for e in last_by_player[pid] if e["action"] == "played"][:5]
            if pid in payload:
                payload[pid]["remaining"] = remaining
                payload[pid]["drawn"] = list(reversed(drawn))
                payload[pid]["played"] = list(reversed(played))
        payload["hands"] = tracker.snapshot()
        return payload

    def publish(self, stations, min_interval: float = 0.5, tracker=None) -> dict[str, Any]:
        payload = build_table(stations)
        if tracker is not None:
            payload = self.merge_hands(payload, tracker)
        self.last_payload = payload
        now = time.perf_counter()
        if now - self._last_write < min_interval:
            return payload
        self._last_write = now
        self.write_now(payload)
        return payload

    def write_now(self, payload: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

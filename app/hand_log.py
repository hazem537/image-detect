"""Track each player's hand: drawn, played/removed, remaining."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.output import PLAYERS


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")


class HandTracker:
    """Stabilize detections, then log cards entering/leaving a player's hand."""

    def __init__(
        self,
        log_path: str | Path,
        hands_path: str | Path,
        confirm_seen: int = 3,
        confirm_gone: int = 4,
        max_events: int = 400,
    ) -> None:
        self.log_path = Path(log_path)
        self.hands_path = Path(hands_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.confirm_seen = confirm_seen
        self.confirm_gone = confirm_gone
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.remaining: dict[str, set[str]] = {p: set() for p in PLAYERS}
        self._seen: dict[str, dict[str, int]] = {p: {} for p in PLAYERS}
        self._gone: dict[str, dict[str, int]] = {p: {} for p in PLAYERS}
        self.enabled = True

    def reset(self) -> None:
        self.events.clear()
        for p in PLAYERS:
            self.remaining[p].clear()
            self._seen[p].clear()
            self._gone[p].clear()
        self._write_hands()

    def update(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Compare current detections to confirmed hands. Return new events."""
        if not self.enabled:
            return []
        new_events: list[dict[str, Any]] = []
        for pid in PLAYERS:
            names = list(payload.get(pid, {}).get("cards") or [])
            new_events.extend(self._update_player(pid, names))
        if new_events:
            self._append_log(new_events)
            self._write_hands()
        return new_events

    def _update_player(self, pid: str, visible: list[str]) -> list[dict[str, Any]]:
        visible_set = set(visible)
        seen = self._seen[pid]
        gone = self._gone[pid]
        hand = self.remaining[pid]
        events: list[dict[str, Any]] = []

        for name in list(seen):
            if name not in visible_set:
                seen.pop(name, None)
        for name in visible_set:
            seen[name] = seen.get(name, 0) + 1
            gone.pop(name, None)
            if name not in hand and seen[name] >= self.confirm_seen:
                hand.add(name)
                events.append(self._event(pid, "drawn", name, hand))

        for name in list(hand):
            if name in visible_set:
                gone.pop(name, None)
                continue
            gone[name] = gone.get(name, 0) + 1
            if gone[name] >= self.confirm_gone:
                hand.discard(name)
                gone.pop(name, None)
                events.append(self._event(pid, "played", name, hand))
        return events

    def _event(self, pid: str, action: str, card: str, hand: set[str]) -> dict[str, Any]:
        remaining = sorted(hand, key=_card_sort)
        ev = {
            "time": _now(),
            "player": pid,
            "action": action,  # drawn | played
            "card": card,
            "remaining": remaining,
            "remaining_count": len(remaining),
        }
        self.events.append(ev)
        return ev

    def snapshot(self) -> dict[str, Any]:
        return {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "players": {
                pid: {
                    "remaining": sorted(self.remaining[pid], key=_card_sort),
                    "count": len(self.remaining[pid]),
                }
                for pid in PLAYERS
            },
            "events": list(self.events)[-80:],
        }

    def format_event(self, ev: dict[str, Any]) -> str:
        left = " ".join(ev["remaining"]) if ev["remaining"] else "—"
        verb = "drew" if ev["action"] == "drawn" else "played"
        return f"{ev['time']}  {ev['player'].upper()} {verb} {ev['card']}  →  remaining {left}"

    def _append_log(self, events: list[dict[str, Any]]) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            for ev in events:
                fh.write(json.dumps(ev) + "\n")

    def _write_hands(self) -> None:
        tmp = self.hands_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
        tmp.replace(self.hands_path)


def _card_sort(code: str) -> tuple[str, int]:
    rank = code[:-1] if code else ""
    suit = code[-1] if code else ""
    order = {"A": 1, "J": 11, "Q": 12, "K": 13}
    try:
        n = order.get(rank, int(rank))
    except ValueError:
        n = 99
    return (suit, n)

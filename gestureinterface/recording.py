"""JSONL recorder for gesture events."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from gestureinterface.events import GestureEvent


def new_session_id() -> str:
    """Return a UTC-timestamped session id with a short random suffix."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


class EventRecorder:
    """Write gesture events as one compact JSON object per line."""

    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = path
        self.session_id = session_id or new_session_id()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8", buffering=1)

    def write(self, event: GestureEvent) -> None:
        row = {
            "session_id": self.session_id,
            "label": event.label,
            "phase": event.phase,
            "confidence": float(event.confidence),
            "timestamp_ms": int(event.timestamp_ms),
        }
        self._handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> EventRecorder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

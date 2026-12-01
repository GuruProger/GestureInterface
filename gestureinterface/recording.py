"""JSONL recorder for gesture events."""

from __future__ import annotations

from pathlib import Path

from gestureinterface.contracts import SessionContext, encode_event, new_session_id
from gestureinterface.events import GestureEvent

__all__ = ["EventRecorder", "new_session_id"]


class EventRecorder:
    """Write versioned gesture events as one compact JSON object per line."""

    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = path
        self._context = SessionContext(session_id)
        self.session_id = self._context.session_id
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8", buffering=1)

    def write(self, event: GestureEvent) -> None:
        """Wrap ``event`` in the v1 contract and append one JSONL line."""
        wire = self._context.wrap(event)
        self._handle.write(encode_event(wire) + "\n")

    def close(self) -> None:
        """Close the output file; safe to call more than once."""
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> EventRecorder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

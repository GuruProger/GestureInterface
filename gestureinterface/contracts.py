"""Versioned wire format for gesture events.

``GestureEvent`` is the pipeline's in-process event type.  ``WireEvent`` is the
transport shape described by ``docs/contracts/gesture-event-v1.md`` and the
matching JSON Schema.  Keeping the two types separate lets the pipeline stay
free of session ids, sequence numbers and serialization policy.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from gestureinterface.events import GestureEvent

SCHEMA_VERSION: Final[str] = "1.0"
LEGACY_SCHEMA_VERSION: Final[str] = "0.x"

GESTURE_LABELS: Final[frozenset[str]] = frozenset(
    {
        "fist",
        "palm",
        "pointing_up",
        "thumb_up",
        "thumb_down",
        "victory",
        "iloveyou",
        "swipe_left",
        "swipe_right",
        "swipe_up",
        "swipe_down",
    }
)
EVENT_PHASES: Final[frozenset[str]] = frozenset({"start", "end", "instant"})
_HANDEDNESS_VALUES: Final[frozenset[str]] = frozenset({"left", "right", "unknown"})


def new_session_id() -> str:
    """Return a UTC-timestamped session id with a short random suffix."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string with a ``Z`` suffix."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class WireEvent:
    """A versioned gesture event ready to cross a process or file boundary."""

    schema_version: str
    event_id: str
    session_id: str
    sequence: int
    timestamp_ms: int
    label: str
    phase: str
    confidence: float
    recorded_at: str | None = None
    handedness: str | None = None
    source: Mapping[str, str] | None = None


def _require_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _require_confidence(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a number")
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError("confidence must be between 0 and 1")


def _require_source(value: object) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("source must be an object")
    for key in ("name", "version"):
        item = value.get(key)
        if not isinstance(item, str) or not item:
            raise ValueError(f"source.{key} must be a non-empty string")


def _validate_payload(
    *,
    session_id: object,
    timestamp_ms: object,
    label: object,
    phase: object,
    confidence: object,
    recorded_at: object = None,
    handedness: object = None,
    source: object = None,
) -> None:
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be a non-empty string")
    _require_int("timestamp_ms", timestamp_ms, minimum=0)
    if not isinstance(label, str) or label not in GESTURE_LABELS:
        raise ValueError(f"unknown gesture label: {label!r}")
    if not isinstance(phase, str) or phase not in EVENT_PHASES:
        raise ValueError(f"unknown event phase: {phase!r}")
    _require_confidence(confidence)
    if recorded_at is not None and (not isinstance(recorded_at, str) or not recorded_at):
        raise ValueError("recorded_at must be a non-empty string")
    if handedness is not None and (
        not isinstance(handedness, str) or handedness not in _HANDEDNESS_VALUES
    ):
        raise ValueError("handedness must be 'left', 'right' or 'unknown'")
    _require_source(source)


def validate_wire_event(event: WireEvent) -> None:
    """Raise ``ValueError`` when ``event`` is not a valid v1 wire event."""
    if event.schema_version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    if not isinstance(event.event_id, str) or not event.event_id:
        raise ValueError("event_id must be a non-empty UUID string")
    try:
        uuid.UUID(event.event_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError("event_id must be a UUID") from exc
    _validate_payload(
        session_id=event.session_id,
        timestamp_ms=event.timestamp_ms,
        label=event.label,
        phase=event.phase,
        confidence=event.confidence,
        recorded_at=event.recorded_at,
        handedness=event.handedness,
        source=event.source,
    )
    _require_int("sequence", event.sequence, minimum=1)


def encode_event(event: WireEvent) -> str:
    """Encode one wire event as compact JSON (without a trailing newline)."""
    validate_wire_event(event)
    row: dict[str, object] = {
        "schema_version": event.schema_version,
        "event_id": event.event_id,
        "session_id": event.session_id,
        "sequence": int(event.sequence),
        "timestamp_ms": int(event.timestamp_ms),
        "label": event.label,
        "phase": event.phase,
        "confidence": float(event.confidence),
    }
    if event.recorded_at is not None:
        row["recorded_at"] = event.recorded_at
    if event.handedness is not None:
        row["handedness"] = event.handedness
    if event.source is not None:
        row["source"] = dict(event.source)
    return json.dumps(row, separators=(",", ":"), ensure_ascii=False)


def decode_event(line: str | bytes) -> WireEvent:
    """Decode one JSONL line, accepting legacy ``0.x`` rows for compatibility."""
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("event line must be UTF-8") from exc
    else:
        text = line
    try:
        row = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid event JSON") from exc
    if not isinstance(row, dict):
        raise ValueError("event row must be a JSON object")

    legacy = "schema_version" not in row
    if legacy:
        schema_version = LEGACY_SCHEMA_VERSION
        event_id = row.get("event_id", "")
        sequence = row.get("sequence", 0)
    else:
        schema_version = row["schema_version"]
        if "event_id" not in row:
            raise ValueError("event_id is required")
        if "sequence" not in row:
            raise ValueError("sequence is required")
        event_id = row["event_id"]
        sequence = row["sequence"]

    try:
        session_id = row["session_id"]
        timestamp_ms = row["timestamp_ms"]
        label = row["label"]
    except KeyError as exc:
        raise ValueError(f"missing required event field: {exc.args[0]}") from exc

    if legacy:
        phase = row.get("phase", "instant")
        confidence = row.get("confidence", 0.0)
    else:
        try:
            phase = row["phase"]
            confidence = row["confidence"]
        except KeyError as exc:
            raise ValueError(f"missing required event field: {exc.args[0]}") from exc

    _validate_payload(
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        label=label,
        phase=phase,
        confidence=confidence,
        recorded_at=row.get("recorded_at"),
        handedness=row.get("handedness"),
        source=row.get("source"),
    )

    if not legacy:
        if schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {schema_version!r}")
        _require_int("sequence", sequence, minimum=1)
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("event_id must be a non-empty UUID string")
        try:
            uuid.UUID(event_id)
        except (ValueError, AttributeError) as exc:
            raise ValueError("event_id must be a UUID") from exc

    return WireEvent(
        schema_version=schema_version,
        event_id=event_id,
        session_id=session_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        label=label,
        phase=phase,
        confidence=float(confidence),
        recorded_at=row.get("recorded_at"),
        handedness=row.get("handedness"),
        source=row.get("source"),
    )


class SessionContext:
    """Attach a stable session id, UUID event ids and monotonic sequence numbers."""

    def __init__(
        self,
        session_id: str | None = None,
        *,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.session_id = session_id or new_session_id()
        self.schema_version = schema_version
        self.sequence = 0

    def next_event_id(self) -> str:
        """Return a fresh UUID4 string for one event."""
        return str(uuid.uuid4())

    def wrap(
        self,
        event: GestureEvent,
        *,
        handedness: str | None = None,
        source: Mapping[str, str] | None = None,
    ) -> WireEvent:
        """Convert a pipeline event into a validated v1 wire event."""
        resolved_handedness = handedness if handedness is not None else event.handedness
        if resolved_handedness is not None:
            resolved_handedness = resolved_handedness.lower()
        sequence = self.sequence + 1
        wire = WireEvent(
            schema_version=self.schema_version,
            event_id=self.next_event_id(),
            session_id=self.session_id,
            sequence=sequence,
            timestamp_ms=int(event.timestamp_ms),
            label=event.label,
            phase=event.phase,
            confidence=float(event.confidence),
            recorded_at=_utc_now(),
            handedness=resolved_handedness,
            source=source,
        )
        validate_wire_event(wire)
        self.sequence = sequence
        return wire


__all__ = [
    "EVENT_PHASES",
    "GESTURE_LABELS",
    "LEGACY_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "SessionContext",
    "WireEvent",
    "decode_event",
    "encode_event",
    "new_session_id",
    "validate_wire_event",
]

"""Gesture event data type emitted by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GestureEvent:
    """A single gesture transition: ``start``, ``end`` or ``instant``."""

    label: str
    confidence: float
    timestamp_ms: int
    phase: str
    handedness: str | None = None

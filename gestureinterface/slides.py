"""Generated slide deck and its gesture-driven state machine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from gestureinterface.events import GestureEvent

_BACKGROUND = (32, 32, 32)  # BGR dark grey
_TITLE_COLOR = (245, 245, 245)
_TEXT_COLOR = (210, 210, 210)
_MUTED_COLOR = (150, 150, 150)
_MODE_COLORS = {
    "magnify": (0, 255, 255),  # BGR yellow
    "locked": (0, 255, 0),  # BGR green
}
_MODE_BADGES = {"magnify": "ZOOM", "locked": "LOCKED"}
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BULLET = "- "
_FOOTER_HINT = "swipe L/R  fist=zoom  iloveyou=lock  palm=reset"
_FIST_TO_ILOVEYOU_GRACE_MS = 500


@dataclass(frozen=True, slots=True)
class Slide:
    """One slide: a title plus optional bullet lines."""

    title: str
    lines: tuple[str, ...] = ()


DEFAULT_SLIDES: tuple[Slide, ...] = (
    Slide(
        "GestureInterface",
        ("One hand drives the interface", "MediaPipe plus OpenCV", "Everything runs on-device"),
    ),
    Slide(
        "Pipeline",
        (
            "Mirror the selfie frame",
            "Detect landmarks and gestures",
            "Smooth labels with hysteresis",
            "Derive swipes from the palm",
        ),
    ),
    Slide(
        "Gestures",
        (
            "fist and palm are static",
            "swipes fire as instant events",
            "start/end mark stable poses",
        ),
    ),
    Slide(
        "This demo",
        (
            "swipe left: next slide",
            "swipe right: previous slide",
            "fist zooms, iloveyou locks, palm resets",
        ),
    ),
    Slide(
        "Magnifier mode",
        (
            "A fist zooms 2x and follows the palm",
            "iloveyou freezes the view in place",
            "Palm resets to the full slide",
        ),
    ),
    Slide(
        "Under the hood",
        ("Events print to stdout", "No network transport", "Stage 4 of the project"),
    ),
)


class SlideDeck:
    """Ordered slides with swipe navigation and a fist-driven magnifier."""

    def __init__(self, slides: Sequence[Slide] | None = None, zoom_factor: float = 2.0) -> None:
        selected = DEFAULT_SLIDES if slides is None else tuple(slides)
        if not selected:
            raise ValueError("SlideDeck requires at least one slide")
        self._slides = selected
        self._index = 0
        self._mode = "off"
        self._zoom_center = (0.5, 0.5)
        self._zoom_factor = max(1.0, float(zoom_factor))
        self._grace_deadline_ms: int | None = None

    @property
    def index(self) -> int:
        return self._index

    @property
    def count(self) -> int:
        return len(self._slides)

    @property
    def mode(self) -> str:
        """Current mode: ``off``, ``magnify`` or ``locked``."""
        return self._mode

    @property
    def locked(self) -> bool:
        return self._mode == "locked"

    @property
    def magnifying(self) -> bool:
        return self._mode == "magnify"

    @property
    def zoomed(self) -> bool:
        return self._mode != "off"

    @property
    def zoom_center(self) -> tuple[float, float]:
        return self._zoom_center

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    @property
    def current(self) -> Slide:
        return self._slides[self._index]

    def next(self) -> bool:
        """Advance one slide (wrapping); returns False while zoomed."""
        if self._mode != "off":
            return False
        return self._move(1)

    def previous(self) -> bool:
        """Go back one slide (wrapping); returns False while zoomed."""
        if self._mode != "off":
            return False
        return self._move(-1)

    def magnify(self) -> bool:
        """Enter the moving magnifier; True only on a real mode change."""
        self._grace_deadline_ms = None
        if self._mode == "magnify":
            return False
        self._mode = "magnify"
        return True

    def lock(self) -> bool:
        """Freeze the magnifier at its current center; only from ``magnify``."""
        if self._mode != "magnify":
            return False
        self._mode = "locked"
        self._grace_deadline_ms = None
        return True

    def reset(self) -> bool:
        """Return to the full slide and center the next magnifier."""
        self._grace_deadline_ms = None
        if self._mode == "off":
            return False
        self._mode = "off"
        self._zoom_center = (0.5, 0.5)
        return True

    def end_magnify(self) -> bool:
        """Leave the moving magnifier immediately without centering it."""
        if self._mode != "magnify":
            return False
        self._mode = "off"
        self._grace_deadline_ms = None
        return True

    def tick(self, now_ms: int) -> bool:
        """Expire a pending fist-to-iloveyou grace period; True on a mode change."""
        if self._mode == "magnify":
            if self._grace_deadline_ms is not None and now_ms >= self._grace_deadline_ms:
                self._mode = "off"
                self._grace_deadline_ms = None
                return True
            return False
        # Off or locked: a leftover deadline from a previous magnifier is stale.
        self._grace_deadline_ms = None
        return False

    def update_pointer(self, x: float, y: float) -> None:
        """Move the magnifier center while ``magnify``; clamped to [0, 1]."""
        if self._mode != "magnify":
            return
        self._zoom_center = (
            min(max(float(x), 0.0), 1.0),
            min(max(float(y), 0.0), 1.0),
        )

    def handle_event(self, event: GestureEvent) -> bool:
        """Apply one gesture event; True iff the deck's mode or index changed."""
        if event.phase == "instant":
            if event.label == "swipe_left":
                return self.next()
            if event.label == "swipe_right":
                return self.previous()
            return False
        if event.phase == "start":
            if event.label == "fist":
                return self.magnify()
            if event.label == "iloveyou":
                return self.lock()
            if event.label == "palm":
                return self.reset()
            return False
        if event.phase == "end" and event.label == "fist":
            if self._mode == "magnify":
                self._begin_magnify_grace(event.timestamp_ms)
            return False
        return False

    def handle_events(self, events: Sequence[GestureEvent]) -> bool:
        """Apply a batch in order; True iff any mode or index changed.

        A ``fist (end)`` no longer ends the magnifier directly: while magnifying it
        starts a short grace period, so an ``iloveyou (start)`` arriving in the same
        batch or a few frames later still locks the retained center. If no lock
        arrives, :meth:`tick` ends the magnifier when the grace expires.
        """
        changed = False
        for event in events:
            if self.handle_event(event):
                changed = True
        return changed

    def render(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Return a new BGR canvas showing the current slide (state is untouched)."""
        width = max(1, int(width))
        height = max(1, int(height))
        canvas = _render_content(self.current, width, height)
        if self._mode != "off" and width >= 50 and height >= 50:
            canvas = _crop_zoom(canvas, self._zoom_center, self._zoom_factor)
        _draw_footer(canvas, self._index + 1, self.count)
        if self._mode != "off":
            _draw_badge(canvas, self._mode)
            _draw_border(canvas, self._mode)
        return canvas

    def _begin_magnify_grace(self, timestamp_ms: int) -> None:
        """Hold the moving magnifier open for a possible fist-to-iloveyou handoff."""
        if self._mode != "magnify":
            return
        self._grace_deadline_ms = int(timestamp_ms) + _FIST_TO_ILOVEYOU_GRACE_MS

    def _move(self, step: int) -> bool:
        target = (self._index + step) % self.count
        if target == self._index:
            return False
        self._index = target
        return True


def _text_width(text: str, scale: float, thickness: int) -> int:
    (width, _), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    return width


def _wrap_line(text: str, max_width: int, scale: float, thickness: int) -> list[str]:
    """Wrap text to ``max_width`` using only OpenCV's text metrics."""
    if max_width <= 0 or _text_width(text, scale, thickness) <= max_width:
        return [text]

    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and _text_width(candidate, scale, thickness) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)

    wrapped: list[str] = []
    for line in lines:
        if _text_width(line, scale, thickness) <= max_width:
            wrapped.append(line)
            continue
        # A single word can still be wider than the canvas: split it by character.
        chunk = ""
        for character in line:
            candidate = chunk + character
            if chunk and _text_width(candidate, scale, thickness) > max_width:
                wrapped.append(chunk)
                chunk = character
            else:
                chunk = candidate
        if chunk:
            wrapped.append(chunk)
    return wrapped or [text]


def _render_content(slide: Slide, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    if width < 8 or height < 8:
        return canvas

    margin = max(6, min(width, height) // 14)
    scale = max(0.4, min(width / 640.0, height / 480.0))
    title_scale = scale * 1.1
    body_scale = scale * 0.75
    title_thickness = max(1, int(round(scale * 2)))
    body_thickness = max(1, int(round(scale)))
    line_gap = max(6, int(round(28 * scale)))

    y = margin + int(round(34 * scale))
    cv2.putText(
        canvas,
        slide.title,
        (margin, y),
        _FONT,
        title_scale,
        _TITLE_COLOR,
        title_thickness,
        cv2.LINE_AA,
    )
    y += line_gap

    bullet_width = _text_width(_BULLET, body_scale, body_thickness)
    max_text_width = max(1, width - 2 * margin - bullet_width)
    for line in slide.lines:
        for wrapped in _wrap_line(line, max_text_width, body_scale, body_thickness):
            y += line_gap
            if y > height - margin:
                return canvas
            cv2.putText(
                canvas,
                _BULLET + wrapped,
                (margin, y),
                _FONT,
                body_scale,
                _TEXT_COLOR,
                body_thickness,
                cv2.LINE_AA,
            )
    return canvas


def _draw_footer(canvas: np.ndarray, index: int, count: int) -> None:
    height, width = canvas.shape[:2]
    if width < 8 or height < 8:
        return
    scale = max(0.35, min(width / 640.0, height / 480.0) * 0.6)
    thickness = max(1, int(round(scale * 1.5)))
    margin = max(4, min(width, height) // 16)
    baseline = height - max(4, margin // 2)
    cv2.putText(
        canvas,
        f"slide {index}/{count}",
        (margin, baseline),
        _FONT,
        scale,
        _MUTED_COLOR,
        thickness,
        cv2.LINE_AA,
    )
    hint_width = _text_width(_FOOTER_HINT, scale, thickness)
    x = width - margin - hint_width
    if x > margin:
        cv2.putText(
            canvas,
            _FOOTER_HINT,
            (x, baseline),
            _FONT,
            scale,
            _MUTED_COLOR,
            thickness,
            cv2.LINE_AA,
        )


def _crop_zoom(image: np.ndarray, center: tuple[float, float], zoom: float) -> np.ndarray:
    """Crop around a normalized center and resize back to the original canvas size."""
    height, width = image.shape[:2]
    zoom = max(1.0, float(zoom))
    crop_width = max(1, min(width, int(round(width / zoom))))
    crop_height = max(1, min(height, int(round(height / zoom))))

    center_x = min(max(float(center[0]), 0.0), 1.0) * width
    center_y = min(max(float(center[1]), 0.0), 1.0) * height
    x = int(round(center_x - crop_width / 2.0))
    y = int(round(center_y - crop_height / 2.0))
    x = min(max(x, 0), width - crop_width)
    y = min(max(y, 0), height - crop_height)

    cropped = image[y : y + crop_height, x : x + crop_width]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)


def _draw_border(canvas: np.ndarray, mode: str) -> None:
    height, width = canvas.shape[:2]
    if width < 2 or height < 2:
        return
    thickness = max(2, min(width, height) // 60)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), _MODE_COLORS[mode], thickness)


def _draw_badge(canvas: np.ndarray, mode: str) -> None:
    height, width = canvas.shape[:2]
    if width < 40 or height < 20:
        return
    color = _MODE_COLORS[mode]
    scale = max(0.4, min(width / 640.0, height / 480.0) * 0.7)
    thickness = max(1, int(round(scale * 1.5)))
    text = _MODE_BADGES[mode]
    (text_width, text_height), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    pad = max(4, int(round(8 * scale)))
    x0 = width - text_width - 3 * pad
    # Sit above the footer so the badge does not cover the magnified title.
    footer_clearance = max(30, int(round(48 * scale)))
    y0 = height - (text_height + 2 * pad) - footer_clearance
    if x0 < pad or y0 < pad or y0 + text_height + 2 * pad >= height:
        return
    cv2.rectangle(
        canvas,
        (x0, y0),
        (x0 + text_width + 2 * pad, y0 + text_height + 2 * pad),
        color,
        -1,
    )
    cv2.putText(
        canvas,
        text,
        (x0 + pad, y0 + pad + text_height),
        _FONT,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )

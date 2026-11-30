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
_GRAB_COLOR = (0, 165, 255)  # BGR orange
_GRAB_ZOOM = 1.08
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BULLET = "- "
_FOOTER_HINT = "swipe L/R  fist grab  palm release"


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
            "fist grabs, palm releases",
        ),
    ),
    Slide(
        "Grab mode",
        (
            "A fist locks navigation",
            "Orange border marks the grab",
            "Palm or fist end releases",
        ),
    ),
    Slide(
        "Under the hood",
        ("Events print to stdout", "No network transport", "Stage 4 of the project"),
    ),
)


class SlideDeck:
    """Ordered slides with swipe navigation and a grab lock."""

    def __init__(self, slides: Sequence[Slide] | None = None) -> None:
        selected = DEFAULT_SLIDES if slides is None else tuple(slides)
        if not selected:
            raise ValueError("SlideDeck requires at least one slide")
        self._slides = selected
        self._index = 0
        self._grabbed = False

    @property
    def index(self) -> int:
        return self._index

    @property
    def count(self) -> int:
        return len(self._slides)

    @property
    def grabbed(self) -> bool:
        return self._grabbed

    @property
    def current(self) -> Slide:
        return self._slides[self._index]

    def next(self) -> bool:
        """Advance one slide (wrapping); returns False while grabbed."""
        if self._grabbed:
            return False
        return self._move(1)

    def previous(self) -> bool:
        """Go back one slide (wrapping); returns False while grabbed."""
        if self._grabbed:
            return False
        return self._move(-1)

    def grab(self) -> bool:
        """Lock navigation; True only on the transition into the grabbed state."""
        if self._grabbed:
            return False
        self._grabbed = True
        return True

    def release(self) -> bool:
        """Unlock navigation; True only on the transition out of the grabbed state."""
        if not self._grabbed:
            return False
        self._grabbed = False
        return True

    def handle_event(self, event: GestureEvent) -> bool:
        """Apply one gesture event; True iff the deck's index or grab state changed."""
        if event.phase == "instant":
            if event.label == "swipe_left":
                return self.next()
            if event.label == "swipe_right":
                return self.previous()
            return False
        if event.phase == "start":
            if event.label == "fist":
                return self.grab()
            if event.label == "palm":
                return self.release()
            return False
        if event.phase == "end" and event.label == "fist":
            return self.release()
        return False

    def render(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Return a new BGR canvas showing the current slide (state is untouched)."""
        width = max(1, int(width))
        height = max(1, int(height))
        canvas = _render_content(self.current, width, height)
        if self._grabbed and width >= 50 and height >= 50:
            canvas = _zoom_center(canvas, _GRAB_ZOOM)
        _draw_footer(canvas, self._index + 1, self.count)
        if self._grabbed:
            _draw_badge(canvas)
            _draw_border(canvas)
        return canvas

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


def _zoom_center(image: np.ndarray, zoom: float) -> np.ndarray:
    height, width = image.shape[:2]
    new_width = max(1, int(round(width * zoom)))
    new_height = max(1, int(round(height * zoom)))
    scaled = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    x = (new_width - width) // 2
    y = (new_height - height) // 2
    return scaled[y : y + height, x : x + width].copy()


def _draw_border(canvas: np.ndarray) -> None:
    height, width = canvas.shape[:2]
    if width < 2 or height < 2:
        return
    thickness = max(2, min(width, height) // 60)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), _GRAB_COLOR, thickness)


def _draw_badge(canvas: np.ndarray) -> None:
    height, width = canvas.shape[:2]
    if width < 40 or height < 20:
        return
    scale = max(0.4, min(width / 640.0, height / 480.0) * 0.7)
    thickness = max(1, int(round(scale * 1.5)))
    text = "GRABBED"
    (text_width, text_height), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    pad = max(4, int(round(8 * scale)))
    x0 = width - text_width - 3 * pad
    y0 = pad
    if x0 < pad or y0 + text_height + 2 * pad >= height:
        return
    cv2.rectangle(
        canvas,
        (x0, y0),
        (x0 + text_width + 2 * pad, y0 + text_height + 2 * pad),
        _GRAB_COLOR,
        -1,
    )
    cv2.putText(
        canvas,
        text,
        (x0 + pad, y0 + pad + text_height),
        _FONT,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

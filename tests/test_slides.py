import numpy as np
import pytest

from gestureinterface.events import GestureEvent
from gestureinterface.slides import DEFAULT_SLIDES, Slide, SlideDeck


def _event(label: str, phase: str = "instant", confidence: float = 1.0) -> GestureEvent:
    return GestureEvent(label, confidence, 0, phase)


def test_default_deck_starts_at_first_slide():
    deck = SlideDeck()

    assert deck.index == 0
    assert deck.grabbed is False
    assert deck.count >= 4
    assert deck.count == len(DEFAULT_SLIDES)
    assert isinstance(deck.current, Slide)
    assert deck.current.title


def test_next_and_previous_wrap_in_both_directions():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])

    assert deck.next() is True
    assert deck.index == 1
    assert deck.previous() is True
    assert deck.index == 0
    assert deck.previous() is True
    assert deck.index == 2
    assert deck.next() is True
    assert deck.index == 0


def test_swipe_left_advances_and_swipe_right_goes_back():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])

    assert deck.handle_event(_event("swipe_left")) is True
    assert deck.index == 1
    assert deck.handle_event(_event("swipe_right")) is True
    assert deck.index == 0


def test_other_swipes_and_end_phase_swipes_are_ignored():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])

    assert deck.handle_event(_event("swipe_up")) is False
    assert deck.handle_event(_event("swipe_down")) is False
    assert deck.handle_event(_event("swipe_left", phase="end")) is False
    assert deck.handle_event(_event("swipe_right", phase="start")) is False
    assert deck.index == 0


def test_fist_start_grabs_and_locks_navigation():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.grabbed is True
    assert deck.next() is False
    assert deck.previous() is False
    assert deck.handle_event(_event("swipe_left")) is False
    assert deck.handle_event(_event("swipe_right")) is False
    assert deck.index == 0


def test_palm_start_and_fist_end_release_the_grab():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])
    deck.grab()

    assert deck.handle_event(_event("palm", phase="start")) is True
    assert deck.grabbed is False

    deck.grab()
    assert deck.handle_event(_event("fist", phase="end")) is True
    assert deck.grabbed is False


def test_palm_end_and_unknown_events_are_no_ops():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("palm", phase="end")) is False
    assert deck.handle_event(_event("victory", phase="start")) is False
    assert deck.handle_event(_event("fist", phase="instant")) is False
    assert deck.grabbed is False
    assert deck.index == 0


def test_handle_event_returns_true_only_on_real_changes():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.handle_event(_event("fist", phase="start")) is False
    assert deck.handle_event(_event("palm", phase="start")) is True
    assert deck.handle_event(_event("palm", phase="start")) is False


def test_grab_and_release_are_idempotent():
    deck = SlideDeck()

    assert deck.grab() is True
    assert deck.grab() is False
    assert deck.release() is True
    assert deck.release() is False


def test_render_returns_requested_uint8_bgr_canvas():
    deck = SlideDeck()

    canvas = deck.render(320, 240)

    assert isinstance(canvas, np.ndarray)
    assert canvas.dtype == np.uint8
    assert canvas.shape == (240, 320, 3)


def test_grabbed_render_differs_from_ungrabbed():
    deck = SlideDeck()

    ungrabbed = deck.render(320, 240)
    deck.grab()
    grabbed = deck.render(320, 240)

    assert not np.array_equal(ungrabbed, grabbed)


def test_render_does_not_mutate_state():
    deck = SlideDeck()

    first = deck.render(160, 120)
    second = deck.render(160, 120)

    assert deck.index == 0
    assert deck.grabbed is False
    assert np.array_equal(first, second)


@pytest.mark.parametrize(("width", "height"), [(4, 4), (1, 1)])
def test_render_handles_tiny_canvases(width: int, height: int):
    deck = SlideDeck()

    canvas = deck.render(width, height)

    assert canvas.shape == (height, width, 3)


def test_empty_slide_sequence_raises():
    with pytest.raises(ValueError):
        SlideDeck([])


def test_custom_slides_are_used():
    slides = (Slide("Intro", ("one", "two")), Slide("Outro", ("three",)))

    deck = SlideDeck(slides)

    assert deck.count == 2
    assert deck.current == slides[0]
    assert deck.next() is True
    assert deck.current == slides[1]

import numpy as np
import pytest

from gestureinterface.events import GestureEvent
from gestureinterface.slides import DEFAULT_SLIDES, Slide, SlideDeck


def _event(
    label: str,
    phase: str = "instant",
    confidence: float = 1.0,
    timestamp_ms: int = 0,
) -> GestureEvent:
    return GestureEvent(label, confidence, timestamp_ms, phase)


def test_default_deck_starts_off_at_first_slide():
    deck = SlideDeck()

    assert deck.index == 0
    assert deck.mode == "off"
    assert deck.locked is False
    assert deck.magnifying is False
    assert deck.zoomed is False
    assert deck.zoom_center == (0.5, 0.5)
    assert deck.zoom_factor == 2.0
    assert deck.count >= 4
    assert deck.count == len(DEFAULT_SLIDES)
    assert isinstance(deck.current, Slide)
    assert deck.current.title


def test_zoom_factor_is_clamped_to_at_least_one():
    assert SlideDeck(zoom_factor=0.5).zoom_factor == 1.0
    assert SlideDeck(zoom_factor=3.5).zoom_factor == 3.5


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


def test_fist_start_magnifies_and_blocks_navigation():
    deck = SlideDeck([Slide("A"), Slide("B"), Slide("C")])

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.mode == "magnify"
    assert deck.magnifying is True
    assert deck.locked is False
    assert deck.zoomed is True
    assert deck.next() is False
    assert deck.previous() is False
    assert deck.handle_event(_event("swipe_left")) is False
    assert deck.handle_event(_event("swipe_right")) is False
    assert deck.index == 0


def test_fist_start_while_magnifying_is_a_no_op():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.handle_event(_event("fist", phase="start")) is False
    assert deck.mode == "magnify"


def test_fist_end_starts_grace_then_tick_expires_it():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.handle_event(_event("fist", phase="end", timestamp_ms=1000)) is False
    assert deck.mode == "magnify"
    assert deck.zoomed is True

    assert deck.tick(1200) is False
    assert deck.mode == "magnify"

    assert deck.tick(1500) is True
    assert deck.mode == "off"
    assert deck.zoomed is False


def test_end_magnify_stops_immediately():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()

    assert deck.end_magnify() is True
    assert deck.mode == "off"


def test_fist_end_while_off_is_a_no_op():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("fist", phase="end")) is False
    assert deck.mode == "off"


def test_iloveyou_start_alone_does_not_lock():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("iloveyou", phase="start")) is False
    assert deck.mode == "off"


def test_iloveyou_start_while_magnifying_locks():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.handle_event(_event("fist", phase="start"))

    assert deck.handle_event(_event("iloveyou", phase="start")) is True
    assert deck.mode == "locked"
    assert deck.locked is True
    assert deck.magnifying is False
    assert deck.zoomed is True


def test_iloveyou_start_while_locked_is_a_no_op():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.lock()

    assert deck.handle_event(_event("iloveyou", phase="start")) is False
    assert deck.mode == "locked"


def test_fist_end_while_locked_stays_locked():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.lock()

    assert deck.handle_event(_event("fist", phase="end")) is False
    assert deck.mode == "locked"


def test_iloveyou_end_while_locked_stays_locked():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.lock()

    assert deck.handle_event(_event("iloveyou", phase="end")) is False
    assert deck.mode == "locked"


def test_fist_end_then_iloveyou_start_in_one_batch_locks():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.handle_event(_event("fist", phase="start"))

    changed = deck.handle_events(
        [
            _event("fist", phase="end", timestamp_ms=1000),
            _event("iloveyou", phase="start", timestamp_ms=1000),
        ]
    )

    assert changed is True
    assert deck.mode == "locked"
    assert deck.zoomed is True


def test_iloveyou_start_within_grace_after_fist_end_locks():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.handle_event(_event("fist", phase="start"))

    assert deck.handle_event(_event("fist", phase="end", timestamp_ms=1000)) is False
    assert deck.mode == "magnify"
    assert deck.handle_event(_event("iloveyou", phase="start", timestamp_ms=1200)) is True
    assert deck.mode == "locked"

    assert deck.tick(5000) is False
    assert deck.mode == "locked"


def test_iloveyou_start_after_grace_expires_does_not_lock():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.handle_event(_event("fist", phase="start"))
    deck.handle_event(_event("fist", phase="end", timestamp_ms=1000))

    assert deck.tick(1501) is True
    assert deck.mode == "off"

    assert deck.handle_event(_event("iloveyou", phase="start", timestamp_ms=1501)) is False
    assert deck.mode == "off"


def test_palm_start_during_grace_resets_immediately():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.update_pointer(0.8, 0.2)
    deck.handle_event(_event("fist", phase="end", timestamp_ms=1000))
    assert deck.mode == "magnify"

    assert deck.handle_event(_event("palm", phase="start", timestamp_ms=1100)) is True
    assert deck.mode == "off"
    assert deck.zoom_center == (0.5, 0.5)
    assert deck.tick(2000) is False


@pytest.mark.parametrize("start_mode", ["off", "locked"])
def test_tick_ignores_off_and_locked_modes(start_mode: str):
    deck = SlideDeck([Slide("A"), Slide("B")])
    if start_mode == "locked":
        deck.magnify()
        deck.lock()

    assert deck.tick(10_000) is False
    assert deck.mode == start_mode


def test_handle_events_ends_the_magnifier_for_a_lone_fist_end():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.handle_event(_event("fist", phase="start"))

    assert deck.handle_events([_event("fist", phase="end", timestamp_ms=1000)]) is False
    assert deck.mode == "magnify"

    assert deck.tick(1500) is True
    assert deck.mode == "off"


def test_handle_events_returns_false_for_ignored_events():
    deck = SlideDeck([Slide("A"), Slide("B")])
    events = [_event("iloveyou", phase="start"), _event("victory", phase="start")]

    assert deck.handle_events(events) is False
    assert deck.mode == "off"


def test_fist_start_while_locked_reengages_the_magnifier_and_keeps_center():
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.update_pointer(0.2, 0.3)
    deck.lock()

    assert deck.handle_event(_event("fist", phase="start")) is True
    assert deck.mode == "magnify"
    assert deck.zoom_center == pytest.approx((0.2, 0.3))


@pytest.mark.parametrize("start_mode", ["magnify", "locked"])
def test_palm_start_resets_to_off_and_centers(start_mode: str):
    deck = SlideDeck([Slide("A"), Slide("B")])
    deck.magnify()
    deck.update_pointer(0.9, 0.1)
    if start_mode == "locked":
        deck.lock()

    assert deck.handle_event(_event("palm", phase="start")) is True
    assert deck.mode == "off"
    assert deck.zoom_center == (0.5, 0.5)


def test_palm_start_while_off_is_a_no_op():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("palm", phase="start")) is False
    assert deck.mode == "off"


def test_pointer_updates_only_while_magnifying_and_clamps():
    deck = SlideDeck([Slide("A"), Slide("B")])

    deck.update_pointer(0.9, 0.9)
    assert deck.zoom_center == (0.5, 0.5)

    deck.magnify()
    deck.update_pointer(-1.0, 2.0)
    assert deck.zoom_center == (0.0, 1.0)

    deck.lock()
    deck.update_pointer(0.25, 0.75)
    assert deck.zoom_center == (0.0, 1.0)


def test_mode_helpers_report_real_changes_only():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.magnify() is True
    assert deck.magnify() is False
    assert deck.lock() is True
    assert deck.lock() is False
    assert deck.reset() is True
    assert deck.reset() is False
    assert deck.end_magnify() is False

    assert deck.magnify() is True
    assert deck.end_magnify() is True
    assert deck.end_magnify() is False


def test_palm_end_and_unknown_events_are_no_ops():
    deck = SlideDeck([Slide("A"), Slide("B")])

    assert deck.handle_event(_event("palm", phase="end")) is False
    assert deck.handle_event(_event("victory", phase="start")) is False
    assert deck.handle_event(_event("fist", phase="instant")) is False
    assert deck.mode == "off"
    assert deck.index == 0


def test_render_returns_requested_uint8_bgr_canvas():
    deck = SlideDeck()

    canvas = deck.render(320, 240)

    assert isinstance(canvas, np.ndarray)
    assert canvas.dtype == np.uint8
    assert canvas.shape == (240, 320, 3)


def test_magnified_render_differs_from_full_slide():
    deck = SlideDeck()

    full = deck.render(320, 240)
    deck.magnify()
    magnified = deck.render(320, 240)

    assert not np.array_equal(full, magnified)


def test_magnified_border_is_yellow():
    deck = SlideDeck()
    deck.magnify()

    canvas = deck.render(320, 240)

    assert tuple(canvas[0, 0]) == (0, 255, 255)


def test_locked_border_is_green():
    deck = SlideDeck()
    deck.magnify()
    deck.lock()

    canvas = deck.render(320, 240)

    assert tuple(canvas[0, 0]) == (0, 255, 0)


def test_different_zoom_centers_produce_different_renders():
    deck = SlideDeck()

    deck.magnify()
    deck.update_pointer(0.1, 0.5)
    left = deck.render(320, 240)

    deck.update_pointer(0.9, 0.5)
    right = deck.render(320, 240)

    assert not np.array_equal(left, right)


def test_locked_render_is_frozen_even_if_pointer_moves():
    deck = SlideDeck()
    deck.magnify()
    deck.update_pointer(0.3, 0.3)
    deck.lock()

    first = deck.render(320, 240)
    deck.update_pointer(0.8, 0.8)
    second = deck.render(320, 240)

    assert np.array_equal(first, second)


def test_render_does_not_mutate_state():
    deck = SlideDeck()

    first = deck.render(160, 120)
    second = deck.render(160, 120)

    assert deck.index == 0
    assert deck.mode == "off"
    assert np.array_equal(first, second)


@pytest.mark.parametrize(("width", "height"), [(4, 4), (1, 1)])
@pytest.mark.parametrize("mode", ["off", "magnify", "locked"])
def test_render_handles_tiny_canvases(width: int, height: int, mode: str):
    deck = SlideDeck()
    if mode == "magnify":
        deck.magnify()
    elif mode == "locked":
        deck.magnify()
        deck.lock()

    canvas = deck.render(width, height)

    assert canvas.shape == (height, width, 3)


def test_render_handles_center_at_image_corners():
    deck = SlideDeck()
    deck.magnify()

    for center in ((0.0, 0.0), (1.0, 1.0)):
        deck.update_pointer(*center)
        canvas = deck.render(320, 240)
        assert canvas.shape == (240, 320, 3)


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

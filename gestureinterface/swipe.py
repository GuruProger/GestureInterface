"""Rule-based swipe detection over the recent palm trajectory."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from gestureinterface.events import GestureEvent

Sample = tuple[int, float, float]

_MIN_AXIS_RATIO = 1.5
_NEUTRAL_POSES = frozenset({"unknown", None})


@dataclass(frozen=True, slots=True)
class SwipeDiagnostics:
    """Snapshot of the last evaluated swipe window, for empirical threshold tuning."""

    samples: int
    span_ms: int
    distance: float
    path_length: float
    straightness: float
    dx: float
    dy: float
    speed: float  # net displacement per second over the whole window
    tail_speed: float  # net displacement per second over the last three samples
    start: tuple[float, float]
    end: tuple[float, float]
    label: str | None  # emitted direction, or None when the window was rejected
    # samples|span|distance|straightness|axis|entry|cooldown|postroll|exit|None
    rejected: str | None
    pose: str | None  # raw static-gesture label seen in this frame
    # Excluded from equality so a stable window is not reprinted every frame.
    timestamp_ms: int = field(compare=False)


@dataclass(frozen=True, slots=True)
class _PendingSwipe:
    """Window that passed every gate and awaits its post-roll confirmation."""

    label: str
    confidence: float
    qualified_ms: int
    snapshot: SwipeDiagnostics


class SwipeDetector:
    """Emit one ``instant`` event once a swipe window is confirmed by the hand staying."""

    def __init__(
        self,
        min_distance: float = 0.10,
        max_window_ms: int = 400,
        min_span_ms: int = 80,
        min_samples: int = 4,
        cooldown_ms: int = 600,
        min_straightness: float = 0.85,
        max_jump: float = 0.12,
        max_jump_speed: float = 4.0,
        warmup_samples: int = 4,
        settle_frames: int = 2,
        settle_epsilon: float = 0.015,
        confirm_ms: int = 250,
        confirm_grace_ms: int = 150,
        edge_margin: float = 0.18,
    ) -> None:
        self._min_distance = min_distance
        self._max_window_ms = max_window_ms
        self._min_span_ms = min_span_ms
        self._min_samples = min_samples
        self._cooldown_ms = cooldown_ms
        self._min_straightness = min_straightness
        self._max_jump = max_jump
        self._max_jump_speed = max_jump_speed
        self._warmup_samples = warmup_samples
        self._settle_frames = settle_frames
        self._settle_epsilon = settle_epsilon
        self._confirm_ms = confirm_ms
        self._confirm_grace_ms = confirm_grace_ms
        self._edge_margin = edge_margin
        self._samples: list[Sample] = []
        self._anchor: Sample | None = None
        self._track_samples = 0
        self._last_timestamp_ms: int | None = None
        self._last_fire_ms: int | None = None
        self._last_pose: str | None = None
        self._buffer_pose: str | None = None
        self._still_frames = 0
        self._last_point: tuple[float, float] | None = None
        self._hand_present = False
        self._pending: _PendingSwipe | None = None
        self.last_diagnostics: SwipeDiagnostics | None = None

    @property
    def hand_present(self) -> bool:
        """Whether the last :meth:`update` call carried a palm position."""
        return self._hand_present

    def clone(self) -> SwipeDetector:
        """Return a fresh detector with the same tuning and empty trajectory."""
        return SwipeDetector(
            min_distance=self._min_distance,
            max_window_ms=self._max_window_ms,
            min_span_ms=self._min_span_ms,
            min_samples=self._min_samples,
            cooldown_ms=self._cooldown_ms,
            min_straightness=self._min_straightness,
            max_jump=self._max_jump,
            max_jump_speed=self._max_jump_speed,
            warmup_samples=self._warmup_samples,
            settle_frames=self._settle_frames,
            settle_epsilon=self._settle_epsilon,
            confirm_ms=self._confirm_ms,
            confirm_grace_ms=self._confirm_grace_ms,
            edge_margin=self._edge_margin,
        )

    def reset(self) -> None:
        """Clear the trajectory buffer, tracking history, cooldown and diagnostics."""
        self._clear_trajectory()
        self._anchor = None
        self._track_samples = 0
        self._last_timestamp_ms = None
        self._last_fire_ms = None
        self._last_pose = None
        self._still_frames = 0
        self._last_point = None
        self._hand_present = False
        self._pending = None
        self.last_diagnostics = None

    def update(
        self,
        palm: tuple[float, float] | None,
        timestamp_ms: int,
        pose: str | None = None,
    ) -> GestureEvent | None:
        """Feed a normalized palm position and return a swipe event when one completes."""
        if palm is None:
            self._clear_trajectory()
            self._anchor = None
            self._track_samples = 0
            self._last_pose = None
            self._still_frames = 0
            self._last_point = None
            self._hand_present = False
            if self._pending is None:
                # Do not keep reporting the last window: with no hand in frame the
                # debug stream would otherwise repeat a stale "fired" line for seconds.
                self.last_diagnostics = None
                return None
            # A candidate may still confirm during the grace period after the hand
            # disappears; otherwise it expires below.
            return self._resolve_pending(None, timestamp_ms, pose)

        self._hand_present = True

        if self._last_timestamp_ms is not None and timestamp_ms < self._last_timestamp_ms:
            self._pending = None
            self._clear_trajectory()
            self._track_samples = 0
            self._still_frames = 0
            self._last_point = None
            self.last_diagnostics = None
        self._last_timestamp_ms = timestamp_ms

        if self._pending is not None:
            # Confirmation runs before a new trajectory: samples gathered while the
            # candidate is unresolved must not feed the next window.
            return self._resolve_pending(palm, timestamp_ms, pose)

        if self._last_fire_ms is not None and timestamp_ms - self._last_fire_ms < self._cooldown_ms:
            self._clear_trajectory()
            self._still_frames = 0
            self._last_point = None
            # Keep reporting the current palm position during the cooldown: after a
            # candidate fire this shows whether the hand stays in frame or is leaving.
            self.last_diagnostics = SwipeDiagnostics(
                samples=0,
                span_ms=0,
                distance=0.0,
                path_length=0.0,
                straightness=0.0,
                dx=0.0,
                dy=0.0,
                speed=0.0,
                tail_speed=0.0,
                start=(palm[0], palm[1]),
                end=(palm[0], palm[1]),
                label=None,
                rejected="cooldown",
                pose=pose,
                timestamp_ms=timestamp_ms,
            )
            return None

        if self._anchor is not None:
            _, anchor_x, anchor_y = self._anchor
            elapsed_s = max(0.0, (timestamp_ms - self._anchor[0]) / 1000.0)
            # Tolerance grows with elapsed time: position uncertainty accumulates
            # between samples, so a slow stream must permit larger steps. Using an
            # additive term keeps a fixed absolute jump catch without capping how
            # fast a genuine swipe may be.
            tolerance = self._max_jump + self._max_jump_speed * elapsed_s
            if math.hypot(palm[0] - anchor_x, palm[1] - anchor_y) > tolerance:
                # A detection discontinuity must never become a swipe anchor.
                self._clear_trajectory()
                self._track_samples = 0
                self._still_frames = 0
                self._last_point = None
                self.last_diagnostics = None

        previous_point = self._last_point
        was_settled = self._still_frames >= self._settle_frames

        self._track_samples += 1
        self._anchor = (timestamp_ms, palm[0], palm[1])

        # A trajectory may only start once the palm has held nearly still; otherwise a
        # limb entering the frame reads as a long, straight, fast swipe.
        step = (
            math.hypot(palm[0] - previous_point[0], palm[1] - previous_point[1])
            if previous_point is not None
            else None
        )
        if step is not None and step < self._settle_epsilon:
            self._still_frames += 1
        else:
            self._still_frames = 0
        self._last_point = palm

        if self._track_samples <= self._warmup_samples:
            # Suppress hand-entry artifacts while the track settles.
            self.last_diagnostics = None
            return None

        if not self._samples and not was_settled:
            self.last_diagnostics = None
            return None

        if pose not in _NEUTRAL_POSES:
            self._last_pose = pose
        current_pose = self._last_pose
        if self._samples:
            if self._buffer_pose is None:
                self._buffer_pose = current_pose
            elif current_pose is not None and current_pose != self._buffer_pose:
                # The static gesture changed mid-trajectory: reject the swipe.
                self._clear_trajectory()
                self.last_diagnostics = None
                return None

        self._samples.append((timestamp_ms, palm[0], palm[1]))
        cutoff = timestamp_ms - self._max_window_ms
        self._samples = [sample for sample in self._samples if sample[0] >= cutoff]
        if self._buffer_pose is None:
            self._buffer_pose = current_pose

        first_time, first_x, first_y = self._samples[0]
        span_ms = timestamp_ms - first_time
        dx = palm[0] - first_x
        dy = palm[1] - first_y
        distance = math.hypot(dx, dy)
        path_length = 0.0
        for previous, current in zip(self._samples, self._samples[1:], strict=False):
            path_length += math.hypot(current[1] - previous[1], current[2] - previous[2])
        straightness = distance / path_length if path_length > 0.0 else 0.0
        speed = distance / (span_ms / 1000.0) if span_ms > 0 else 0.0
        tail = self._samples[-3:]
        tail_span_ms = tail[-1][0] - tail[0][0]
        tail_distance = math.hypot(tail[-1][1] - tail[0][1], tail[-1][2] - tail[0][2])
        tail_speed = tail_distance / (tail_span_ms / 1000.0) if tail_span_ms > 0 else 0.0

        label: str | None = None
        rejected: str | None = None
        if len(self._samples) < self._min_samples:
            rejected = "samples"
        elif span_ms < self._min_span_ms:
            rejected = "span"
        elif distance <= self._min_distance:
            rejected = "distance"
        elif straightness < self._min_straightness:
            rejected = "straightness"
        else:
            label = self._direction_label(dx, dy)
            if label is None:
                rejected = "axis"
            elif self._starts_at_edge(label, first_x, first_y):
                # A limb entering the frame drags the palm centre with it, and while it
                # is only partly visible that centre is unstable: the motion away from
                # the border then reads as a swipe. Real gestures start inside the frame.
                label = None
                rejected = "entry"

        snapshot = SwipeDiagnostics(
            samples=len(self._samples),
            span_ms=span_ms,
            distance=distance,
            path_length=path_length,
            straightness=straightness,
            dx=dx,
            dy=dy,
            speed=speed,
            tail_speed=tail_speed,
            start=(first_x, first_y),
            end=(palm[0], palm[1]),
            label=label,
            rejected=rejected,
            pose=pose,
            timestamp_ms=timestamp_ms,
        )
        self.last_diagnostics = snapshot
        if label is None:
            return None

        self._clear_trajectory()
        self._pending = _PendingSwipe(
            label=label,
            confidence=min(1.0, distance / (2 * self._min_distance)),
            qualified_ms=timestamp_ms,
            snapshot=snapshot,
        )
        # Resolves immediately when confirm_ms is zero, otherwise on a later frame.
        return self._resolve_pending(palm, timestamp_ms, pose)

    def _resolve_pending(
        self,
        palm: tuple[float, float] | None,
        timestamp_ms: int,
        pose: str | None,
    ) -> GestureEvent | None:
        """Emit a candidate only if the hand is still visible afterwards.

        A hand that leaves the frame right after the motion is the classic
        remove-your-hand artifact: its exit reads as a straight, fast swipe. Real
        swipes keep the palm visible for a moment at the end of the movement, so a
        short post-roll separates the two without geometry or speed thresholds. The
        hand is allowed to keep moving during the post-roll: the window fires as soon
        as the distance threshold is crossed, often well before the swipe ends.
        """
        pending = self._pending
        if pending is None:
            return None
        elapsed = timestamp_ms - pending.qualified_ms
        if elapsed < self._confirm_ms:
            return self._wait_for_pending(pending, pose, timestamp_ms)
        if palm is None:
            if elapsed < self._confirm_ms + self._confirm_grace_ms:
                # A single dropped frame must not lose a real swipe; wait it out.
                return self._wait_for_pending(pending, pose, timestamp_ms)
            return self._discard_pending(pending, pose, timestamp_ms)
        self._pending = None
        self._last_fire_ms = timestamp_ms
        self.last_diagnostics = pending.snapshot
        return GestureEvent(pending.label, pending.confidence, pending.qualified_ms, "instant")

    def _wait_for_pending(
        self,
        pending: _PendingSwipe,
        pose: str | None,
        timestamp_ms: int,
    ) -> None:
        self.last_diagnostics = replace(
            pending.snapshot,
            pose=pose,
            rejected="postroll",
            timestamp_ms=timestamp_ms,
        )
        return None

    def _discard_pending(
        self,
        pending: _PendingSwipe,
        pose: str | None,
        timestamp_ms: int,
    ) -> None:
        self._pending = None
        self.last_diagnostics = replace(
            pending.snapshot,
            label=None,
            pose=pose,
            rejected="exit",
            timestamp_ms=timestamp_ms,
        )
        return None

    def _clear_trajectory(self) -> None:
        self._samples.clear()
        self._buffer_pose = None

    def _starts_at_edge(self, label: str, start_x: float, start_y: float) -> bool:
        """Whether the window begins in the border band the motion is moving away from."""
        margin = self._edge_margin
        if margin <= 0.0:
            return False
        if label == "swipe_up":
            return start_y > 1.0 - margin
        if label == "swipe_down":
            return start_y < margin
        if label == "swipe_right":
            return start_x < margin
        return start_x > 1.0 - margin

    @staticmethod
    def _direction_label(dx: float, dy: float) -> str | None:
        abs_x, abs_y = abs(dx), abs(dy)
        if abs_x >= abs_y:
            if abs_y > 0 and abs_x / abs_y < _MIN_AXIS_RATIO:
                return None
            return "swipe_right" if dx > 0 else "swipe_left"
        if abs_x > 0 and abs_y / abs_x < _MIN_AXIS_RATIO:
            return None
        return "swipe_down" if dy > 0 else "swipe_up"

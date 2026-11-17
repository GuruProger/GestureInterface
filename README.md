# GestureInterface

Stage 2: a live webcam pipeline that turns one hand into stable **gesture events**.
MediaPipe Gesture Recognizer returns landmarks and a canned gesture in a single inference;
`GestureEngine` smooths static labels with confirmation/release hysteresis and `SwipeDetector`
adds rule-based swipe events. `GesturePipeline` composes detection, event generation and
overlay drawing. Frames never leave the process — there is no network transport in this stage.

The window is a **selfie view**: frames are mirrored horizontally before detection and
display. MediaPipe assumes mirrored (front-camera) input for handedness, so the reported
`Left`/`Right` label should match the user looking at the screen. The mirroring decision is
made once, in `GesturePipeline.process`; nothing else flips the frame.

## Gestures and labels

Static labels are normalized to snake_case:

| Raw MediaPipe category | Stable label |
| --- | --- |
| `Closed_Fist` | `fist` |
| `Open_Palm` | `palm` |
| `Pointing_Up` | `pointing_up` |
| `Thumb_Up` | `thumb_up` |
| `Thumb_Down` | `thumb_down` |
| `Victory` | `victory` |
| `ILoveYou` | `iloveyou` |

An absent hand, a low-confidence canned result or an unrecognized category becomes
`unknown`. Static gestures are confirmed for 5 consecutive frames at confidence >= 0.60
and released after 5 missing frames; the recognizer's own score threshold is 0.60.

Swipe labels are `swipe_left`, `swipe_right`, `swipe_up` and `swipe_down`. They are derived
from the palm trajectory (landmark 9) with these defaults:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `min_distance` | `0.18` | normalized displacement from the buffer start |
| `max_window_ms` | `400` | samples older than this are dropped |
| `min_span_ms` | `80` | minimum time between first and last sample |
| `min_samples` | `3` | minimum buffered samples before a swipe can fire |
| `cooldown_ms` | `600` | suppression window after a fired swipe |

A swipe fires once when the dominant axis is at least 1.5x the other axis; its confidence is
`min(1.0, distance / (2 * min_distance))`. Losing the hand or a timestamp regression clears
the trajectory buffer.

## Events

Events are frozen dataclasses `{label, confidence, timestamp_ms, phase}` with three phases:

- `start` — a static label became stable (after the confirmation run).
- `end` — the active static label was released (after the missing-frame run) or replaced by
  another confirmed label; in the latter case `end` and the new `start` arrive in one update.
- `instant` — a swipe was detected (no start/end pair).

Repeated identical labels emit nothing, and no hand present for any length of time produces
no `end` unless a `start` happened first.

## Requirements

- Python >= 3.14, [uv](https://docs.astral.sh/uv/)
- A webcam (OpenCV camera index 0 by default)

## Quickstart

```bash
uv sync
uv run python -m gestureinterface.model_download   # downloads models/gesture_recognizer.task (~8 MB)
uv run python -m gestureinterface                  # press q or ESC to quit
```

Headless smoke test (no window):

```bash
uv run python -m gestureinterface --no-display --max-frames 120
```

The CLI is unchanged from Stage 1: `--camera-index`, `--model`, `--max-frames` and
`--no-display`. In headless mode each event is printed as
`event: <label> (<phase>, <confidence>)` followed by the frame/FPS summary.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Layout

- `gestureinterface/types.py` — `Landmark`, `HandResult`, gesture normalization and result conversion
- `gestureinterface/model_download.py` — atomic download of `gesture_recognizer.task`
- `gestureinterface/frame_source.py` — `CameraSource`, `StaticImageSource`
- `gestureinterface/detector.py` — `MPGestureDetector` (MediaPipe Tasks, VIDEO mode)
- `gestureinterface/events.py` — `GestureEvent` dataclass
- `gestureinterface/gesture_engine.py` — static-label confirmation, hysteresis and `start`/`end`
- `gestureinterface/swipe.py` — rule-based swipe events
- `gestureinterface/pipeline.py` — mirroring, detection, event generation and overlay wiring
- `gestureinterface/overlay.py` — landmark skeleton and gesture/event text drawing
- `gestureinterface/demo.py` — FPS meter, frame loop, headless event printing and CLI

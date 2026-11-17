# GestureInterface

Stage 2: a live webcam pipeline that turns one hand into stable **gesture events**.
MediaPipe Gesture Recognizer returns landmarks and a canned gesture in a single inference;
`GestureEngine` smooths static labels with confirmation/release hysteresis and `SwipeDetector`
adds rule-based swipe events. `GesturePipeline` composes detection, event generation and
overlay drawing. Frames never leave the process — there is no network transport in this stage.

The window is a **selfie view**: frames are mirrored horizontally before detection and
display. The mirroring decision is made once, in `GesturePipeline.process`; nothing else
flips the frame. MediaPipe's documentation is contradictory about whether mirrored input
already matches the subject's handedness or must be inverted, so the code does **not** flip
the reported `Left`/`Right` label. This assumption is pending the physical mirroring test
(plan Task 0, Step 2); if that test shows inverted labels, swap them in one place.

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

## Evaluation

Two offline tools support acceptance measurement:

```bash
uv run python scripts/evaluate_events.py --labels labels.jsonl --events events.jsonl --report report.md
uv run python scripts/benchmark_pipeline.py --max-frames 300 --camera-index 0
```

`evaluate_events.py` reads JSONL rows of `{session_id, label, timestamp_ms, phase}`, matches
predictions to ground truth one-to-one by label and session within ±500 ms (predicted `end`
events are ignored), and writes overall accuracy with a 95% Wilson interval, per-class
support/precision/recall and false-positive/false-negative counts to `report.md`.
`benchmark_pipeline.py` times capture, `GesturePipeline.process` and total frame time with
`perf_counter_ns` and prints p50/p95/p99 plus FPS.

Acceptance protocol (from `docs/research/2026-11-17-gesture-recognition-literature-review.md`):
12 classes (7 static, `unknown`, 4 swipes); split by session/subject, never by frame, so
sessions stay disjoint across train/validation/test; fix thresholds on validation and never
tune them on the held-out test. Record at least 300 held-out events (about 25 per class) and
require an event-level accuracy point estimate >= 80% (85% target so the Wilson interval's
lower bound also clears 80%). Report per-class precision/recall, false activations per minute
and latency p50/p95 alongside the raw JSONL log. Per-class conclusions at 200-250 events per
class require a larger, separate test set.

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
- `gestureinterface/metrics.py` — event matching, accuracy, Wilson CI and latency percentiles
- `scripts/evaluate_events.py` — JSONL ground truth vs predictions → Markdown report
- `scripts/benchmark_pipeline.py` — capture/process/total latency benchmark

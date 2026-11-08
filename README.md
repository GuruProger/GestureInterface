# GestureInterface

Stage 1: a live webcam pipeline that detects one hand with **MediaPipe Hand Landmarker**
and draws its 21 landmarks, handedness and FPS in an OpenCV window. Later stages add canned
static gestures, swipe rules with an event engine, a localhost WebSocket service and an SDK.

The window is a **selfie view**: frames are mirrored horizontally before detection and display.
MediaPipe assumes mirrored (front-camera) input for handedness, so `Left`/`Right` labels are
correct for the user looking at the screen.

## Requirements

- Python >= 3.14, [uv](https://docs.astral.sh/uv/)
- A webcam (OpenCV camera index 0 by default)

## Quickstart

```bash
uv sync
uv run python -m gestureinterface.model_download   # downloads models/hand_landmarker.task (~7.5 MB)
uv run python -m gestureinterface                  # press q or ESC to quit
```

Headless smoke test (no window):

```bash
uv run python -m gestureinterface --no-display --max-frames 300
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Layout

- `gestureinterface/types.py` — `Landmark`, `HandResult`, MediaPipe result conversion
- `gestureinterface/frame_source.py` — `CameraSource`, `StaticImageSource`
- `gestureinterface/detector.py` — `MPPipelineDetector` (MediaPipe Tasks, VIDEO mode)
- `gestureinterface/overlay.py` — landmark skeleton drawing
- `gestureinterface/demo.py` — FPS meter, frame loop, CLI

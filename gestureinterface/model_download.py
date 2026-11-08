"""Download the MediaPipe Hand Landmarker model asset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")


def download_hand_landmarker_model(destination: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the model file exists, downloading it when missing or empty."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(destination))
    return destination


if __name__ == "__main__":
    model_path = download_hand_landmarker_model()
    print(f"Model ready: {model_path}")

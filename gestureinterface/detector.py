"""Gesture detector backed by the MediaPipe Gesture Recognizer task."""

from __future__ import annotations

import time
from contextlib import suppress
from pathlib import Path
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.processors.classifier_options import ClassifierOptions

from gestureinterface.model_download import DEFAULT_GESTURE_MODEL_PATH, MIN_MODEL_SIZE_BYTES
from gestureinterface.types import HandResult, hands_from_mediapipe


class HandDetector(Protocol):
    """Detects hand landmarks in BGR frames."""

    def detect(self, image: np.ndarray) -> list[HandResult]: ...

    def close(self) -> None: ...


def _next_timestamp(previous_ms: int) -> int:
    """Return a strictly increasing timestamp in milliseconds (VIDEO mode requirement)."""
    now_ms = int(time.perf_counter_ns() // 1_000_000)
    return max(now_ms, previous_ms + 1)


class MPGestureDetector:
    """MediaPipe Gesture Recognizer wrapper running in VIDEO mode."""

    def __init__(
        self,
        model_path: Path = DEFAULT_GESTURE_MODEL_PATH,
        num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        score_threshold: float = 0.60,
    ) -> None:
        if not model_path.is_file() or model_path.stat().st_size < MIN_MODEL_SIZE_BYTES:
            raise RuntimeError(
                f"Model file missing or incomplete: {model_path}. Download it with "
                "`uv run python -m gestureinterface.model_download`."
            )

        self._options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            canned_gesture_classifier_options=ClassifierOptions(score_threshold=score_threshold),
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(self._options)
        self._last_timestamp_ms = -1

    def _recover_from_packet_ownership_error(self) -> None:
        """Replace the broken MediaPipe graph; its close may report the same failure."""
        recognizer = self._recognizer
        with suppress(RuntimeError):
            # The graph is already in a failed state, but MediaPipe still releases its handle.
            recognizer.close()
        self._recognizer = vision.GestureRecognizer.create_from_options(self._options)

    def detect(self, image: np.ndarray) -> list[HandResult]:
        timestamp_ms = _next_timestamp(self._last_timestamp_ms)
        self._last_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        try:
            result = self._recognizer.recognize_for_video(mp_image, timestamp_ms)
        except RuntimeError as error:
            if "Packet isn't the sole owner of the holder" not in str(error):
                raise
            self._recover_from_packet_ownership_error()
            return []
        return hands_from_mediapipe(result, timestamp_ms)

    def close(self) -> None:
        self._recognizer.close()


# Temporary compatibility alias until the demo is rewired to the recognizer.
MPPipelineDetector = MPGestureDetector

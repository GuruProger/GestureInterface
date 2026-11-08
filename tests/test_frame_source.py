import numpy as np
import pytest

from gestureinterface import frame_source
from gestureinterface.frame_source import CameraSource, StaticImageSource


class _FakeCapture:
    def __init__(self, opened: bool, read_result: tuple[bool, np.ndarray | None] = (False, None)):
        self.opened = opened
        self.read_result = read_result
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.read_result

    def release(self) -> None:
        self.released = True


def test_static_image_source_yields_frames_then_none():
    frames = [np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4, 3), dtype=np.uint8)]
    source = StaticImageSource(frames)

    assert source.read() is frames[0]
    assert source.read() is frames[1]
    assert source.read() is None


def test_camera_source_raises_when_device_unavailable(monkeypatch):
    fake = _FakeCapture(opened=False)
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    with pytest.raises(RuntimeError, match="camera 3"):
        CameraSource(camera_index=3)

    assert fake.released


def test_camera_source_read_returns_frame(monkeypatch):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    fake = _FakeCapture(opened=True, read_result=(True, frame))
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    assert CameraSource().read() is frame


def test_camera_source_read_returns_none_on_failed_read(monkeypatch):
    fake = _FakeCapture(opened=True, read_result=(False, None))
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    assert CameraSource().read() is None


def test_camera_source_close_releases_capture(monkeypatch):
    fake = _FakeCapture(opened=True)
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    CameraSource().close()

    assert fake.released

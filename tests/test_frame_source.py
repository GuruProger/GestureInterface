import numpy as np
import pytest

from gestureinterface import frame_source
from gestureinterface.frame_source import CameraSource, StaticImageSource


class _FakeCapture:
    def __init__(
        self,
        opened: bool,
        read_result: tuple[bool, np.ndarray | None] = (False, None),
        backend_name: str = "V4L2",
    ):
        self.opened = opened
        self.read_result = read_result
        self.backend_name = backend_name
        self.released = False
        self.sets: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.read_result

    def release(self) -> None:
        self.released = True

    def set(self, prop: int, value: float) -> bool:
        self.sets.append((prop, value))
        return True

    def getBackendName(self) -> str:
        return self.backend_name


class _CaptureWithoutBackendName(_FakeCapture):
    """Old or fake captures do not implement ``getBackendName``."""

    getBackendName = None


class _FakeVideoCaptureFactory:
    """Stand-in for ``cv2.VideoCapture`` that records constructor arguments."""

    def __init__(self, captures: list[_FakeCapture]) -> None:
        self._captures = captures
        self.calls: list[tuple[object, ...]] = []

    def __call__(self, *args: object) -> _FakeCapture:
        self.calls.append(args)
        return self._captures[len(self.calls) - 1]


def _expected_settings(width: int, height: int, fps: int) -> list[tuple[int, float]]:
    return [
        (frame_source.cv2.CAP_PROP_FOURCC, frame_source.cv2.VideoWriter_fourcc(*"MJPG")),
        (frame_source.cv2.CAP_PROP_FRAME_WIDTH, width),
        (frame_source.cv2.CAP_PROP_FRAME_HEIGHT, height),
        (frame_source.cv2.CAP_PROP_FPS, fps),
    ]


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


def test_open_capture_requests_v4l2_and_configures_mjpg(monkeypatch):
    capture = _FakeCapture(opened=True)
    factory = _FakeVideoCaptureFactory([capture])
    monkeypatch.setattr(frame_source.cv2, "VideoCapture", factory)

    result = frame_source._open_capture(0, 1280, 720, 60)

    assert result is capture
    assert factory.calls == [(0, frame_source.cv2.CAP_V4L2)]
    assert capture.sets == _expected_settings(1280, 720, 60)


def test_open_capture_does_not_shrink_driver_buffer(monkeypatch):
    """A one-frame buffer halves the frame rate on the V4L2 stack we target."""
    capture = _FakeCapture(opened=True)
    monkeypatch.setattr(frame_source.cv2, "VideoCapture", _FakeVideoCaptureFactory([capture]))

    frame_source._open_capture(0, 640, 480, 30)

    assert all(prop != frame_source.cv2.CAP_PROP_BUFFERSIZE for prop, _ in capture.sets)


def test_open_capture_falls_back_when_v4l2_is_unavailable(monkeypatch):
    v4l2_attempt = _FakeCapture(opened=False)
    fallback = _FakeCapture(opened=True)
    factory = _FakeVideoCaptureFactory([v4l2_attempt, fallback])
    monkeypatch.setattr(frame_source.cv2, "VideoCapture", factory)

    result = frame_source._open_capture(1, 320, 240, 15)

    assert result is fallback
    assert factory.calls == [(1, frame_source.cv2.CAP_V4L2), (1,)]
    assert v4l2_attempt.released
    assert fallback.sets == _expected_settings(320, 240, 15)


def test_camera_source_exposes_backend_name(monkeypatch):
    fake = _FakeCapture(opened=True, backend_name="V4L2")
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    assert CameraSource().backend_name == "V4L2"


def test_camera_source_backend_name_degrades_to_unknown(monkeypatch):
    fake = _CaptureWithoutBackendName(opened=True)
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    assert CameraSource().backend_name == "unknown"


def test_camera_source_forwards_custom_fps(monkeypatch):
    fake = _FakeCapture(opened=True)
    calls: list[tuple[int, int, int, int]] = []

    def fake_open(camera_index: int, width: int, height: int, fps: int) -> _FakeCapture:
        calls.append((camera_index, width, height, fps))
        return fake

    monkeypatch.setattr(frame_source, "_open_capture", fake_open)

    CameraSource(camera_index=2, width=1280, height=720, fps=60).close()

    assert calls == [(2, 1280, 720, 60)]


class _FormatCapture(_FakeCapture):
    """Capture that reports negotiated properties via ``get``."""

    def __init__(self, opened: bool, props: dict[int, float], **kwargs: object) -> None:
        super().__init__(opened, **kwargs)
        self.props = props

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)


def test_camera_source_reads_back_negotiated_format(monkeypatch):
    fake = _FormatCapture(
        opened=True,
        props={
            frame_source.cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
            frame_source.cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
            frame_source.cv2.CAP_PROP_FPS: 15.0,
        },
    )
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    source = CameraSource()

    assert (source.width, source.height, source.fps) == (1280, 720, 15)


def test_camera_source_format_falls_back_when_backend_refuses_to_report(monkeypatch):
    fake = _FakeCapture(opened=True)  # no ``get`` at all
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    source = CameraSource(width=800, height=600, fps=25)

    assert (source.width, source.height, source.fps) == (800, 600, 25)


def test_camera_source_format_falls_back_on_zero(monkeypatch):
    fake = _FormatCapture(
        opened=True,
        props={
            frame_source.cv2.CAP_PROP_FRAME_WIDTH: 0.0,
            frame_source.cv2.CAP_PROP_FRAME_HEIGHT: 0.0,
            frame_source.cv2.CAP_PROP_FPS: 0.0,
        },
    )
    monkeypatch.setattr(frame_source, "_open_capture", lambda *_, **__: fake)

    source = CameraSource(width=640, height=480, fps=30)

    assert (source.width, source.height, source.fps) == (640, 480, 30)

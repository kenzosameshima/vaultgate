"""Phase 1: frames from files, directories and cameras, or a typed AcquisitionError."""

from datetime import UTC
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from vaultgate.errors import AcquisitionError
from vaultgate.pipeline.acquisition import (
    BUFFERED_FRAMES,
    DirectorySource,
    ImageFileSource,
    WebcamSource,
)


def synthetic_image(seed: int = 0) -> np.ndarray:
    """A random colour pattern; tests never use photos of people."""
    return np.random.default_rng(seed).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)


def save_png(path: Path, image: np.ndarray) -> Path:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def test_image_file_source_returns_the_decoded_frame(tmp_path: Path) -> None:
    image = synthetic_image()
    source = ImageFileSource(save_png(tmp_path / "sample.png", image))
    frame = source.read()
    assert np.array_equal(frame.image, image)
    assert frame.source == "file:sample.png"
    assert frame.captured_at.tzinfo is UTC
    assert frame.frame_id != source.read().frame_id


def test_image_file_source_handles_non_ascii_paths(tmp_path: Path) -> None:
    image = synthetic_image(1)
    frame = ImageFileSource(save_png(tmp_path / "ação-日本.png", image)).read()
    assert np.array_equal(frame.image, image)


def test_missing_image_file_is_an_acquisition_error(tmp_path: Path) -> None:
    with pytest.raises(AcquisitionError, match=r"absent\.png"):
        ImageFileSource(tmp_path / "absent.png").read()


def test_corrupt_image_file_is_an_acquisition_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not an image at all")
    with pytest.raises(AcquisitionError, match="decode"):
        ImageFileSource(path).read()


def test_directory_source_reads_images_in_sorted_order(tmp_path: Path) -> None:
    images = {name: synthetic_image(i) for i, name in enumerate(["b.png", "a.png", "c.png"])}
    for name, image in images.items():
        save_png(tmp_path / name, image)
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    source = DirectorySource(tmp_path)
    for name in ["a.png", "b.png", "c.png"]:
        assert np.array_equal(source.read().image, images[name])
    with pytest.raises(AcquisitionError, match="no more images"):
        source.read()


def test_directory_source_can_loop(tmp_path: Path) -> None:
    first = save_png(tmp_path / "only.png", synthetic_image())
    source = DirectorySource(tmp_path, loop=True)
    assert source.read().source == source.read().source == f"file:{first.name}"


@pytest.mark.parametrize("make_dir", [True, False])
def test_directory_without_images_is_an_acquisition_error(tmp_path: Path, make_dir: bool) -> None:
    target = tmp_path / "frames"
    if make_dir:
        target.mkdir()
    with pytest.raises(AcquisitionError):
        DirectorySource(target).read()


class FakeCapture:
    def __init__(self, *, opened: bool = True, frames: list[Any] | None = None) -> None:
        self.opened = opened
        self.frames = list(frames or [])
        self.properties: dict[int, float] = {}
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return self.opened

    def read(self) -> tuple[bool, Any]:
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def set(self, prop_id: int, value: float) -> bool:
        self.properties[prop_id] = value
        return True

    def release(self) -> None:
        self.released = True


def test_webcam_source_returns_frames_from_the_capture() -> None:
    capture = FakeCapture(frames=[synthetic_image()])
    source = WebcamSource(2, width=640, height=480, capture_factory=lambda index, api: capture)
    frame = source.read()
    assert frame.source == "webcam:2"
    assert capture.properties[cv2.CAP_PROP_FRAME_WIDTH] == 640
    source.close()
    assert capture.released


def test_camera_that_does_not_open_is_an_acquisition_error() -> None:
    source = WebcamSource(5, capture_factory=lambda index, api: FakeCapture(opened=False))
    with pytest.raises(AcquisitionError, match="camera 5"):
        source.read()


def test_camera_that_returns_no_frame_is_an_acquisition_error() -> None:
    source = WebcamSource(0, capture_factory=lambda index, api: FakeCapture(frames=[]))
    with pytest.raises(AcquisitionError, match="no frame"):
        source.read()


def test_discarding_the_camera_buffer_leaves_only_later_frames() -> None:
    """With a driver that queues at most BUFFERED_FRAMES frames, the next one is new."""
    stale = [synthetic_image(n) for n in range(BUFFERED_FRAMES)]
    live = synthetic_image(100)
    source = WebcamSource(0, capture_factory=lambda index, api: FakeCapture(frames=[*stale, live]))
    source.discard_buffered()
    assert np.array_equal(source.read().image, live)


def test_a_camera_that_fails_while_discarding_is_an_acquisition_error() -> None:
    source = WebcamSource(0, capture_factory=lambda index, api: FakeCapture(frames=[]))
    with pytest.raises(AcquisitionError, match="no frame"):
        source.discard_buffered()


def test_discarding_does_not_consume_images_of_a_directory(tmp_path: Path) -> None:
    save_png(tmp_path / "a.png", synthetic_image())
    source = DirectorySource(tmp_path)
    source.discard_buffered()
    assert source.read().source == "file:a.png"

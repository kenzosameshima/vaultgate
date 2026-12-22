"""Phase 1 (acquisition): frames from a webcam, an image file or a directory.

Every failure (missing device, unreadable file, empty directory) is raised as
``AcquisitionError``, which the vision service reports as UNAVAILABLE and the
policy turns into a denial.
"""

import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vaultgate.errors import AcquisitionError
from vaultgate.pipeline.types import Frame, Image

IMAGE_EXTENSIONS = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")

CAPTURE_BACKENDS = {
    "auto": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}


# Frames a camera driver may have queued before a request (V4L2 queues 4 through OpenCV).
# An assumption about the driver: a deeper queue would leave old frames behind.
BUFFERED_FRAMES = 5


class FrameSource(Protocol):
    """Produces frames; raises ``AcquisitionError`` when it cannot."""

    def read(self) -> Frame: ...

    def discard_buffered(self) -> None:
        """Drop frames captured before this call that ``read`` would still return."""
        ...

    def close(self) -> None: ...


def new_frame(image: Image, source: str) -> Frame:
    return Frame(
        image=image, frame_id=uuid.uuid4().hex, captured_at=datetime.now(UTC), source=source
    )


def decode_image_file(path: Path) -> Image:
    """Decode an image file; works with non-ASCII paths on Windows, unlike ``cv2.imread``."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise AcquisitionError(f"cannot read {path}: {exc.strerror or exc}") from exc
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise AcquisitionError(f"cannot decode {path} as an image")
    return np.asarray(image, dtype=np.uint8)


class ImageFileSource:
    """Returns the same image file on every read."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self) -> Frame:
        return new_frame(decode_image_file(self._path), f"file:{self._path.name}")

    def discard_buffered(self) -> None:
        """Files are read on demand; nothing is buffered."""

    def close(self) -> None:
        """Nothing to release."""


class DirectorySource:
    """Returns the images of a directory in name order, optionally looping."""

    def __init__(self, path: Path, *, loop: bool = False) -> None:
        self._path = path
        self._loop = loop
        self._files: Sequence[Path] | None = None
        self._next = 0

    def _list(self) -> Sequence[Path]:
        if self._files is None:
            if not self._path.is_dir():
                raise AcquisitionError(f"{self._path} is not a directory")
            self._files = sorted(
                p for p in self._path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self._files:
                raise AcquisitionError(f"{self._path} contains no images")
        return self._files

    def read(self) -> Frame:
        files = self._list()
        if self._next >= len(files):
            if not self._loop:
                raise AcquisitionError(f"no more images in {self._path}")
            self._next = 0
        path = files[self._next]
        self._next += 1
        return new_frame(decode_image_file(path), f"file:{path.name}")

    def discard_buffered(self) -> None:
        """Files are read on demand; nothing is buffered."""

    def close(self) -> None:
        """Nothing to release."""


class VideoCaptureLike(Protocol):
    """The subset of ``cv2.VideoCapture`` the webcam source uses."""

    def isOpened(self) -> bool: ...  # noqa: N802 - OpenCV's name

    def read(self) -> tuple[bool, Any]: ...

    def set(self, prop_id: int, value: float) -> bool: ...

    def release(self) -> None: ...


type CaptureFactory = Callable[[int, int], VideoCaptureLike]


class WebcamSource:
    """Grabs frames from a local camera, opened on first use."""

    def __init__(
        self,
        index: int = 0,
        *,
        backend: str = "auto",
        width: int | None = None,
        height: int | None = None,
        capture_factory: CaptureFactory = cv2.VideoCapture,
    ) -> None:
        self._index = index
        self._api = CAPTURE_BACKENDS[backend]
        self._size = (width, height)
        self._factory = capture_factory
        self._capture: VideoCaptureLike | None = None

    def _open(self) -> VideoCaptureLike:
        if self._capture is None:
            capture = self._factory(self._index, self._api)
            if not capture.isOpened():
                capture.release()
                raise AcquisitionError(f"camera {self._index} could not be opened")
            width, height = self._size
            if width:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._capture = capture
        return self._capture

    def read(self) -> Frame:
        ok, image = self._open().read()
        if not ok or image is None:
            raise AcquisitionError(f"camera {self._index} returned no frame")
        return new_frame(np.asarray(image, dtype=np.uint8), f"webcam:{self._index}")

    def discard_buffered(self) -> None:
        """Read past the driver's queue, assumed to hold at most ``BUFFERED_FRAMES``.

        OpenCV cannot tell how old a frame is, so the queue is emptied by count.
        """
        for _ in range(BUFFERED_FRAMES):
            self.read()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

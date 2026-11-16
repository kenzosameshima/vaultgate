"""Phase 2 (preprocessing): photometric and geometric normalization.

Photometric steps (gamma, denoising, CLAHE) run on the whole frame before
detection and, separately configured, on the face crop before the embedder.

Geometric normalization (alignment) needs the landmarks found by segmentation,
so it runs right after phase 3: a similarity transform maps the five detected
landmarks onto a fixed template, producing an upright face of fixed size.
"""

from collections.abc import Sequence
from typing import Literal, Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt

from vaultgate.pipeline.types import Detection, FaceCrop, Image

# Five-point template for a 112x112 face (eyes, nose tip, mouth corners), in
# the subject's right-to-left order. It is the template SFace was trained with.
ALIGNMENT_TEMPLATE_112: npt.NDArray[np.float32] = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
TEMPLATE_SIZE = 112


class Preprocessor(Protocol):
    """A photometric step: image in, image of the same shape out."""

    def apply(self, image: Image) -> Image: ...


class GammaCorrection:
    """Power-law intensity mapping; ``gamma > 1`` brightens, ``gamma < 1`` darkens."""

    def __init__(self, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        levels = np.arange(256, dtype=np.float64) / 255.0
        self._table = np.clip(np.round(255.0 * levels ** (1.0 / gamma)), 0, 255).astype(np.uint8)

    def apply(self, image: Image) -> Image:
        return np.asarray(cv2.LUT(image, self._table), dtype=np.uint8)


class Denoise:
    """Edge-preserving noise reduction (bilateral filter or non-local means)."""

    def __init__(self, method: Literal["bilateral", "nl_means"] | str, strength: float) -> None:
        if method not in {"bilateral", "nl_means"}:
            raise ValueError(f"unknown denoising method {method!r}")
        self._method = method
        self._strength = strength

    def apply(self, image: Image) -> Image:
        if self._method == "bilateral":
            sigma = self._strength * 10
            return np.asarray(cv2.bilateralFilter(image, 5, sigma, sigma), dtype=np.uint8)
        if image.ndim == 3:  # noqa: PLR2004
            out = cv2.fastNlMeansDenoisingColored(image, None, self._strength, self._strength)
        else:
            out = cv2.fastNlMeansDenoising(image, None, self._strength)
        return np.asarray(out, dtype=np.uint8)


class Clahe:
    """Contrast-limited adaptive histogram equalization on the luminance only."""

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))

    def apply(self, image: Image) -> Image:
        if image.ndim == 2:  # noqa: PLR2004
            return np.asarray(self._clahe.apply(image), dtype=np.uint8)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        return np.asarray(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), dtype=np.uint8)


class PreprocessingChain:
    """Applies photometric steps in order; an empty chain returns its input."""

    def __init__(self, steps: Sequence[Preprocessor]) -> None:
        self._steps = tuple(steps)

    def apply(self, image: Image) -> Image:
        for step in self._steps:
            image = step.apply(image)
        return image


class FaceAligner:
    """Turns a detection into a square face crop of ``output_size`` pixels.

    With landmarks, a similarity transform (rotation, uniform scale,
    translation) maps them onto the template. Without landmarks (Haar), or if
    they are degenerate, the box is expanded by ``margin``, made square,
    clipped to the image and resized; the crop is then marked as not aligned.
    """

    def __init__(self, output_size: int = TEMPLATE_SIZE, margin: float = 0.2) -> None:
        self._size = output_size
        self._margin = margin
        self._template = ALIGNMENT_TEMPLATE_112 * (output_size / TEMPLATE_SIZE)

    def align(self, image: Image, detection: Detection) -> FaceCrop:
        if detection.landmarks is not None:
            estimated, _ = cv2.estimateAffinePartial2D(
                detection.landmarks.as_array(), self._template, method=cv2.LMEDS
            )
            # OpenCV returns None for degenerate input, which its type stubs omit.
            transform = cast("npt.NDArray[np.float64] | None", estimated)
            if transform is not None and np.all(np.isfinite(transform)):
                warped = cv2.warpAffine(
                    image, transform, (self._size, self._size), borderMode=cv2.BORDER_REPLICATE
                )
                return FaceCrop(np.asarray(warped, dtype=np.uint8), aligned=True)
        return FaceCrop(self._crop(image, detection), aligned=False)

    def _crop(self, image: Image, detection: Detection) -> Image:
        box = detection.box
        side = max(box.width, box.height) * (1 + 2 * self._margin)
        cx, cy = box.x + box.width / 2, box.y + box.height / 2
        height, width = image.shape[:2]
        x0 = int(np.clip(round(cx - side / 2), 0, width - 1))
        y0 = int(np.clip(round(cy - side / 2), 0, height - 1))
        x1 = int(np.clip(round(cx + side / 2), x0 + 1, width))
        y1 = int(np.clip(round(cy + side / 2), y0 + 1, height))
        region = image[y0:y1, x0:x1]
        resized = cv2.resize(region, (self._size, self._size), interpolation=cv2.INTER_AREA)
        return np.asarray(resized, dtype=np.uint8)

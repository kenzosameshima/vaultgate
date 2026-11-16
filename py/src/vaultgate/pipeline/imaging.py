"""Small colour-space helpers shared by the phases."""

import cv2
import numpy as np

from vaultgate.pipeline.types import Image

GRAY_DIMENSIONS = 2


def to_gray(image: Image) -> Image:
    if image.ndim == GRAY_DIMENSIONS:
        return image
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def to_bgr(image: Image) -> Image:
    if image.ndim == GRAY_DIMENSIONS:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    return image

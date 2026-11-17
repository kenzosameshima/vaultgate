"""Synthetic stress conditions applied to probe images: blur, low light, occlusion, rotation.

The stress set is part of the benchmark definition, so it is fixed here and
versioned with the code; reports name every condition and level they used.
Occlusion assumes a face centred in the image (as in LFW): it blacks out a band
over the mouth and chin, like a scarf or a mask.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from vaultgate.pipeline.types import Image

type Perturbation = Callable[[Image], Image]


@dataclass(frozen=True)
class Condition:
    kind: str
    level: str
    apply: Perturbation


def blur(sigma: float) -> Perturbation:
    """Gaussian blur, as from defocus or motion; ``sigma`` in pixels."""

    def apply(image: Image) -> Image:
        return np.asarray(cv2.GaussianBlur(image, (0, 0), sigma), dtype=np.uint8)

    return apply


def low_light(factor: float) -> Perturbation:
    """Underexposure: every intensity scaled by ``factor``."""

    def apply(image: Image) -> Image:
        return np.asarray(np.clip(image.astype(np.float32) * factor, 0, 255), dtype=np.uint8)

    return apply


def occlusion(fraction: float) -> Perturbation:
    """A black band ``fraction`` of the image high, from 55% of the height, over the middle half."""

    def apply(image: Image) -> Image:
        height, width = image.shape[:2]
        covered = image.copy()
        top = round(0.55 * height)
        covered[top : top + round(fraction * height), round(0.25 * width) : round(0.75 * width)] = 0
        return covered

    return apply


def rotation(degrees: float) -> Perturbation:
    """In-plane rotation about the centre, counter-clockwise; borders are replicated."""

    def apply(image: Image) -> Image:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), degrees, 1.0)
        turned = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(turned, dtype=np.uint8)

    return apply


STRESS_SET: tuple[Condition, ...] = (
    Condition("clean", "none", lambda image: image),
    *(Condition("blur", f"sigma {s} px", blur(s)) for s in (1.5, 3.0, 6.0)),
    *(Condition("low_light", f"x{f}", low_light(f)) for f in (0.5, 0.25, 0.1)),
    *(Condition("occlusion", f"{round(f * 100)}% band", occlusion(f)) for f in (0.1, 0.2, 0.3)),
    *(Condition("rotation", f"{d} deg", rotation(d)) for d in (15, 30, 45)),
)

"""Faces drawn from ellipses, real enough for YuNet and SFace; no photo is ever committed.

The two people were picked by a random search over the drawing parameters: both pass
the shipped quality gate, and SFace scores them between 0.13 and 0.24 against each
other, depending on the noise, while the policy's threshold is 0.363. They only wire
real models together in tests; accuracy is measured on LFW (docs/metrics.md).
"""

from dataclasses import dataclass

import cv2
import numpy as np

type Colour = tuple[int, int, int]  # BGR

SIZE = 480
CENTRE = SIZE // 2
EYE_Y = 215


@dataclass(frozen=True)
class Person:
    skin: Colour
    hair: Colour
    width: int
    height: int
    eye_offset: int
    nose: int
    mouth: int
    brow: int


ANA = Person((96, 99, 109), (196, 204, 9), 100, 141, 32, 21, 21, 12)
STRANGER = Person((149, 144, 189), (41, 122, 141), 90, 116, 45, 41, 21, 6)


def _shade(colour: Colour, factor: float) -> Colour:
    b, g, r = (int(channel * factor) for channel in colour)
    return b, g, r


def draw(person: Person, seed: int = 0) -> np.ndarray:
    """One frontal face in the middle of the frame; ``seed`` varies the sensor noise."""
    p = person
    image = np.full((SIZE, SIZE, 3), (150, 140, 130), np.uint8)
    cv2.ellipse(image, (CENTRE, 500), (190, 130), 0, 0, 360, (90, 60, 50), -1)
    cv2.rectangle(image, (205, 330), (275, 410), _shade(p.skin, 0.85), -1)
    cv2.ellipse(image, (CENTRE, EYE_Y), (p.width + 18, p.height + 18), 0, 0, 360, p.hair, -1)
    cv2.ellipse(image, (CENTRE, CENTRE), (p.width, p.height), 0, 0, 360, p.skin, -1)
    for side in (-1, 1):
        x = CENTRE + side * p.eye_offset
        cv2.ellipse(image, (x, EYE_Y), (19, 10), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(image, (x, EYE_Y), 9, (60, 50, 40), -1)
        cv2.circle(image, (x, EYE_Y), 4, (5, 5, 5), -1)
        cv2.ellipse(image, (x, EYE_Y - 3), (21, 12), 0, 180, 360, (40, 50, 70), 3)
        cv2.ellipse(image, (x, EYE_Y - 18), (25, 9), 0, 190, 350, p.hair, p.brow)
        nostril = (CENTRE + side * 8, EYE_Y + p.nose + 22)
        cv2.circle(image, nostril, 4, _shade(p.skin, 0.5), -1)
    cv2.line(image, (233, 220), (228, EYE_Y + p.nose + 15), _shade(p.skin, 0.8), 4)
    nose_tip = (CENTRE, EYE_Y + p.nose + 18)
    cv2.ellipse(image, nose_tip, (17, 10), 0, 0, 180, _shade(p.skin, 0.75), 3)
    cv2.ellipse(image, (CENTRE, 310), (p.mouth, 11), 0, 0, 360, (90, 80, 180), -1)
    cv2.line(image, (CENTRE - p.mouth, 310), (CENTRE + p.mouth, 310), (50, 40, 110), 2)

    # Uneven light and noise, so the picture is not made of flat regions.
    y, x_grid = np.mgrid[:SIZE, :SIZE]
    light = np.clip(1.08 - 0.35 * ((x_grid - 215) ** 2 + (y - 215) ** 2) / 200**2, 0.5, 1.1)
    noise = np.random.default_rng(seed).normal(0, 5, image.shape)
    lit = cv2.GaussianBlur(image, (0, 0), 1.6).astype(np.float32) * light[..., None] + noise
    frame: np.ndarray = np.clip(lit, 0, 255).astype(np.uint8)
    return frame

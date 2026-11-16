"""Pipeline configuration (``config/pipeline.yaml``).

Each phase is chosen by ``kind`` and validated strictly, so swapping the Haar
detector for YuNet, or LBPH for SFace, is a configuration change.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from vaultgate.configfile import StrictModel, load_model

# --- phase 1: acquisition ---------------------------------------------------------


class WebcamConfig(StrictModel):
    kind: Literal["webcam"]
    index: int = Field(default=0, ge=0)
    backend: Literal["auto", "dshow", "msmf", "v4l2", "avfoundation"] = "auto"
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


class ImageFileConfig(StrictModel):
    kind: Literal["file"]
    path: Path


class DirectoryConfig(StrictModel):
    kind: Literal["directory"]
    path: Path
    loop: bool = False


type AcquisitionConfig = Annotated[
    WebcamConfig | ImageFileConfig | DirectoryConfig, Field(discriminator="kind")
]

# --- phase 2: preprocessing -------------------------------------------------------


class GammaStep(StrictModel):
    kind: Literal["gamma"]
    # > 1 brightens, < 1 darkens.
    gamma: float = Field(gt=0, le=5)


class DenoiseStep(StrictModel):
    kind: Literal["denoise"]
    method: Literal["bilateral", "nl_means"] = "bilateral"
    strength: float = Field(default=5.0, gt=0, le=50)


class ClaheStep(StrictModel):
    kind: Literal["clahe"]
    clip_limit: float = Field(default=2.0, gt=0, le=40)
    tile_grid: int = Field(default=8, ge=1, le=32)


type PreprocessingStep = Annotated[GammaStep | DenoiseStep | ClaheStep, Field(discriminator="kind")]


class PreprocessingConfig(StrictModel):
    # Photometric steps on the whole frame, before detection.
    frame: list[PreprocessingStep] = Field(default_factory=list)
    # Photometric steps on the aligned face, before the embedder.
    face: list[PreprocessingStep] = Field(default_factory=list)


class AlignmentConfig(StrictModel):
    # Side of the square face crop handed to the embedder.
    output_size: int = Field(default=112, ge=32, le=512)
    # Extra context around the box when no landmarks are available (Haar).
    margin: float = Field(default=0.2, ge=0, le=1)


# --- phase 3: segmentation --------------------------------------------------------


class HaarConfig(StrictModel):
    kind: Literal["haar"]
    scale_factor: float = Field(default=1.1, gt=1.0, le=2.0)
    min_neighbors: int = Field(default=5, ge=1, le=20)
    min_face_px: int = Field(default=60, ge=16)


class YuNetConfig(StrictModel):
    kind: Literal["yunet"]
    model: str = "yunet_2023mar"
    score_threshold: float = Field(default=0.8, gt=0, lt=1)
    nms_threshold: float = Field(default=0.3, gt=0, lt=1)
    top_k: int = Field(default=50, ge=1, le=5000)


type DetectorConfig = Annotated[HaarConfig | YuNetConfig, Field(discriminator="kind")]

# --- phase 4: features ------------------------------------------------------------


class LbphConfig(StrictModel):
    kind: Literal["lbph"]
    grid: int = Field(default=8, ge=1, le=16)
    input_size: int = Field(default=96, ge=32, le=256)


class EigenfacesConfig(StrictModel):
    kind: Literal["eigenfaces"]
    # Fitted basis (.npz) produced by the evaluation harness, under data/models/.
    basis: Path


class SFaceConfig(StrictModel):
    kind: Literal["sface"]
    model: str = "sface_2021dec"


type EmbedderConfig = Annotated[
    LbphConfig | EigenfacesConfig | SFaceConfig, Field(discriminator="kind")
]

SFACE_INPUT_SIZE = 112


class PipelineConfig(StrictModel):
    schema_version: Literal[1]
    acquisition: AcquisitionConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    detector: DetectorConfig
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    embedder: EmbedderConfig

    @model_validator(mode="after")
    def _check_embedder_input(self) -> Self:
        if isinstance(self.embedder, SFaceConfig) and (
            self.alignment.output_size != SFACE_INPUT_SIZE
        ):
            raise ValueError(
                f"SFace needs alignment.output_size {SFACE_INPUT_SIZE}, "
                f"got {self.alignment.output_size}"
            )
        return self


def load_pipeline_config(path: Path) -> PipelineConfig:
    return load_model(path, PipelineConfig)

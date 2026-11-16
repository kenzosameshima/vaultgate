"""Builds pipeline components from validated configuration."""

from collections.abc import Sequence

from vaultgate.errors import ModelUnavailableError
from vaultgate.model_store import ModelStore
from vaultgate.pipeline.acquisition import (
    DirectorySource,
    FrameSource,
    ImageFileSource,
    WebcamSource,
)
from vaultgate.pipeline.config import (
    AcquisitionConfig,
    ClaheStep,
    DenoiseStep,
    DetectorConfig,
    EigenfacesConfig,
    EmbedderConfig,
    GammaStep,
    HaarConfig,
    ImageFileConfig,
    LbphConfig,
    PipelineConfig,
    PreprocessingStep,
    SFaceConfig,
    WebcamConfig,
    YuNetConfig,
)
from vaultgate.pipeline.features import (
    EigenBasis,
    EigenfacesEmbedder,
    Embedder,
    LbphEmbedder,
    SFaceEmbedder,
)
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.preprocessing import (
    Clahe,
    Denoise,
    FaceAligner,
    GammaCorrection,
    PreprocessingChain,
    Preprocessor,
)
from vaultgate.pipeline.segmentation import Detector, HaarDetector, YuNetDetector
from vaultgate.pipeline.thresholds import TechniqueCalibration, ThresholdsConfig


def _require(models: ModelStore | None, what: str) -> ModelStore:
    if models is None:
        raise ModelUnavailableError(f"{what} needs downloaded model weights, but no model store")
    return models


def build_preprocessing(steps: Sequence[PreprocessingStep]) -> PreprocessingChain:
    built: list[Preprocessor] = []
    for step in steps:
        if isinstance(step, GammaStep):
            built.append(GammaCorrection(step.gamma))
        elif isinstance(step, DenoiseStep):
            built.append(Denoise(step.method, step.strength))
        elif isinstance(step, ClaheStep):
            built.append(Clahe(step.clip_limit, step.tile_grid))
    return PreprocessingChain(built)


def build_detector(config: DetectorConfig, models: ModelStore | None) -> Detector:
    if isinstance(config, HaarConfig):
        return HaarDetector(
            scale_factor=config.scale_factor,
            min_neighbors=config.min_neighbors,
            min_face_px=config.min_face_px,
        )
    if isinstance(config, YuNetConfig):
        store = _require(models, "YuNet")
        return YuNetDetector(
            store.path(config.model),
            config.model,
            score_threshold=config.score_threshold,
            nms_threshold=config.nms_threshold,
            top_k=config.top_k,
        )
    raise AssertionError(f"unhandled detector config {config!r}")  # pragma: no cover


def build_embedder(config: EmbedderConfig, models: ModelStore | None) -> Embedder:
    if isinstance(config, LbphConfig):
        return LbphEmbedder(grid=config.grid, input_size=config.input_size)
    if isinstance(config, EigenfacesConfig):
        return EigenfacesEmbedder(EigenBasis.load(config.basis))
    if isinstance(config, SFaceConfig):
        store = _require(models, "SFace")
        path = store.path(config.model)
        return SFaceEmbedder(path, config.model, store.spec(config.model).sha256[:12])
    raise AssertionError(f"unhandled embedder config {config!r}")  # pragma: no cover


def build_pipeline(config: PipelineConfig, models: ModelStore | None) -> FacePipeline:
    return FacePipeline(
        detector=build_detector(config.detector, models),
        embedder=build_embedder(config.embedder, models),
        aligner=FaceAligner(config.alignment.output_size, config.alignment.margin),
        frame_steps=build_preprocessing(config.preprocessing.frame),
        face_steps=build_preprocessing(config.preprocessing.face),
    )


def build_frame_source(config: AcquisitionConfig) -> FrameSource:
    if isinstance(config, WebcamConfig):
        return WebcamSource(
            config.index, backend=config.backend, width=config.width, height=config.height
        )
    if isinstance(config, ImageFileConfig):
        return ImageFileSource(config.path)
    return DirectorySource(config.path, loop=config.loop)


def check_calibration(pipeline: FacePipeline, thresholds: ThresholdsConfig) -> TechniqueCalibration:
    """Find the calibration of this exact technique and check that its metric matches."""
    technique = thresholds.technique(pipeline.model_id, pipeline.detector_id)
    technique.require_metric(pipeline.embedder.metric)
    return technique

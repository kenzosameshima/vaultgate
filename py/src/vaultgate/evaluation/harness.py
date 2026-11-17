"""Evaluates one technique (detector + embedder) on verification pairs, clean and under stress.

    images ─► embed the central face ─► score every pair ─► EER, k-fold accuracy, ROC
           ─► operating points: fixed thresholds and thresholds calibrated per target FAR
           ─► stress: degrade the probes of one fold and replay them through the
              quality gate and the matcher at one operating point

Pairs with an image where no face is found are skipped and counted. Under
stress, a probe without a face or failing the quality gate is a rejection at
the door; the matcher's own errors are reported separately so that capture
problems and recognition errors are not confused.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vaultgate.errors import CalibrationError
from vaultgate.evaluation.datasets import Pair
from vaultgate.evaluation.metrics import (
    Confusion,
    Roc,
    confusion,
    equal_error_rate,
    kfold_accuracy,
    roc,
)
from vaultgate.evaluation.stress import Condition
from vaultgate.pipeline.acquisition import decode_image_file
from vaultgate.pipeline.calibration import calibrate_threshold, wilson_upper_bound
from vaultgate.pipeline.classification import MATCHERS, Metric, Threshold
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.quality import measure_quality
from vaultgate.pipeline.types import Embedding
from vaultgate.policy.config import QualityPolicy
from vaultgate.policy.engine import quality_problem
from vaultgate.v1 import evidence_pb2

log = logging.getLogger(__name__)
PROGRESS_EVERY = 1000


@dataclass(frozen=True)
class PairScores:
    scores: npt.NDArray[np.float64]
    genuine: npt.NDArray[np.bool_]
    folds: npt.NDArray[np.int64]
    # Pairs left out because no face was found in one of their images.
    skipped: int

    def of(self, *, genuine: bool) -> npt.NDArray[np.float64]:
        return np.asarray(self.scores[self.genuine == genuine], dtype=np.float64)


@dataclass(frozen=True)
class OperatingPointResult:
    name: str
    threshold: float
    far_upper_95: float
    confusion: Confusion


@dataclass(frozen=True)
class StressResult:
    kind: str
    level: str
    genuine: int
    impostor: int
    no_face: int
    gate_rejected: int
    # Probes with a face, scored whatever the gate said.
    matcher: Confusion
    # What the door does: no face or a failed gate is a rejection.
    door: Confusion


@dataclass(frozen=True)
class TechniqueReport:
    model_id: str
    detector_id: str
    metric: Metric
    images: int
    images_without_face: int
    pairs: PairScores
    eer: float
    eer_threshold: float
    accuracy: float
    accuracy_std: float
    roc: Roc
    operating_points: tuple[OperatingPointResult, ...]
    # FAR targets the sample cannot support (rule of three), with the reason.
    unsupported: tuple[str, ...]
    stress_point: str
    stress: tuple[StressResult, ...]


def point_name(far_target: float) -> str:
    """``1e-3`` -> ``far_1e-3``, the operating point names used in the thresholds file."""
    return "far_" + f"{far_target:.0e}".replace("e-0", "e-")


def evaluate_technique(
    pipeline: FacePipeline,
    root: Path,
    pairs: Sequence[Pair],
    *,
    far_targets: Sequence[float],
    fixed_points: Mapping[str, float],
    gate: QualityPolicy,
    stress: Sequence[Condition],
    stress_point: str,
    stress_fold: int = 0,
) -> TechniqueReport:
    metric = pipeline.embedder.metric
    embeddings = _embed_all(
        pipeline, root, sorted({p.left for p in pairs} | {p.right for p in pairs})
    )
    scored = _score(pairs, embeddings, metric)
    genuine, impostor = scored.of(genuine=True), scored.of(genuine=False)
    eer, eer_threshold = equal_error_rate(genuine, impostor, metric)
    accuracy, accuracy_std = kfold_accuracy(scored.scores, scored.genuine, scored.folds, metric)

    points = [
        _point(name, Threshold(value, metric), genuine, impostor)
        for name, value in fixed_points.items()
    ]
    unsupported = []
    for target in far_targets:
        try:
            result = calibrate_threshold(
                impostor.tolist(), far_target=target, metric=metric, genuine=genuine.tolist()
            )
        except CalibrationError as exc:
            unsupported.append(str(exc))
            continue
        points.append(_point(point_name(target), result.threshold, genuine, impostor))

    by_name = {point.name: point for point in points}
    stress_results: tuple[StressResult, ...] = ()
    if stress_point in by_name:
        threshold = Threshold(by_name[stress_point].threshold, metric)
        fold = [p for p in pairs if p.fold == stress_fold and embeddings[p.left] is not None]
        stress_results = _stress(
            pipeline,
            root,
            fold,
            embeddings=embeddings,
            threshold=threshold,
            gate=gate,
            conditions=stress,
        )
    else:
        unsupported.append(f"no operating point {stress_point!r}: stress test skipped")

    return TechniqueReport(
        model_id=pipeline.model_id,
        detector_id=pipeline.detector_id,
        metric=metric,
        images=len(embeddings),
        images_without_face=sum(e is None for e in embeddings.values()),
        pairs=scored,
        eer=eer,
        eer_threshold=eer_threshold,
        accuracy=accuracy,
        accuracy_std=accuracy_std,
        roc=roc(genuine, impostor, metric),
        operating_points=tuple(points),
        unsupported=tuple(unsupported),
        stress_point=stress_point,
        stress=stress_results,
    )


def _embed_all(
    pipeline: FacePipeline, root: Path, images: Sequence[str]
) -> dict[str, Embedding | None]:
    embeddings: dict[str, Embedding | None] = {}
    for n, image in enumerate(images, start=1):
        found = pipeline.embed_subject(decode_image_file(root / image))
        embeddings[image] = None if found is None else found[0]
        if n % PROGRESS_EVERY == 0:
            log.info("embedded %d of %d images with %s", n, len(images), pipeline.model_id)
    return embeddings


def _score(
    pairs: Sequence[Pair], embeddings: Mapping[str, Embedding | None], metric: Metric
) -> PairScores:
    matcher = MATCHERS[metric]
    scores, labels, folds = [], [], []
    for pair in pairs:
        left, right = embeddings[pair.left], embeddings[pair.right]
        if left is None or right is None:
            continue
        scores.append(matcher.compare(left, right).value)
        labels.append(pair.genuine)
        folds.append(pair.fold)
    return PairScores(
        scores=np.array(scores, dtype=np.float64),
        genuine=np.array(labels, dtype=bool),
        folds=np.array(folds, dtype=np.int64),
        skipped=len(pairs) - len(scores),
    )


def _point(
    name: str,
    threshold: Threshold,
    genuine: npt.NDArray[np.float64],
    impostor: npt.NDArray[np.float64],
) -> OperatingPointResult:
    counts = confusion(genuine, impostor, threshold)
    return OperatingPointResult(
        name=name,
        threshold=threshold.value,
        far_upper_95=wilson_upper_bound(counts.impostor_accepted, max(len(impostor), 1)),
        confusion=counts,
    )


@dataclass
class _Tally:
    no_face: int = 0
    gate_rejected: int = 0
    # Indexed by label: [impostor, genuine].
    scored: list[int] = field(default_factory=lambda: [0, 0])
    matched: list[int] = field(default_factory=lambda: [0, 0])
    admitted: list[int] = field(default_factory=lambda: [0, 0])


def _counts(accepted: list[int], genuine: int, impostor: int) -> Confusion:
    return Confusion(accepted[1], genuine - accepted[1], accepted[0], impostor - accepted[0])


def _stress(
    pipeline: FacePipeline,
    root: Path,
    pairs: Sequence[Pair],
    *,
    embeddings: Mapping[str, Embedding | None],
    threshold: Threshold,
    gate: QualityPolicy,
    conditions: Sequence[Condition],
) -> tuple[StressResult, ...]:
    matcher = MATCHERS[threshold.metric]
    tallies = [_Tally() for _ in conditions]
    for pair in pairs:
        reference = embeddings[pair.left]
        if reference is None:
            continue
        probe = decode_image_file(root / pair.right)
        for condition, tally in zip(conditions, tallies, strict=True):
            image = condition.apply(probe)
            found = pipeline.embed_subject(image)
            if found is None:
                tally.no_face += 1
                continue
            embedding, face = found
            quality = evidence_pb2.QualityMetrics(**asdict(measure_quality(image, face)))
            passes_gate = quality_problem(quality, gate) is None
            match = threshold.accepts(matcher.compare(reference, embedding))
            label = int(pair.genuine)
            tally.gate_rejected += not passes_gate
            tally.scored[label] += 1
            tally.matched[label] += match
            tally.admitted[label] += match and passes_gate
    genuine = sum(p.genuine for p in pairs)
    impostor = len(pairs) - genuine
    return tuple(
        StressResult(
            kind=condition.kind,
            level=condition.level,
            genuine=genuine,
            impostor=impostor,
            no_face=tally.no_face,
            gate_rejected=tally.gate_rejected,
            matcher=_counts(tally.matched, tally.scored[1], tally.scored[0]),
            door=_counts(tally.admitted, genuine, impostor),
        )
        for condition, tally in zip(conditions, tallies, strict=True)
    )

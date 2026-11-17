"""Verification metrics from genuine and impostor scores: confusion, ROC, EER, k-fold accuracy.

Scores keep their metric's direction. Internally they are oriented so that
higher always means more similar, and a score is accepted when it reaches the
threshold, exactly like ``Threshold.accepts``: the boundary value is accepted
and unusable (non-finite) scores never are.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from vaultgate.pipeline.classification import Direction, Metric, Threshold

type Scores = Sequence[float] | npt.NDArray[np.float64]


@dataclass(frozen=True)
class Confusion:
    """Outcomes of verification attempts at one threshold."""

    genuine_accepted: int
    genuine_rejected: int
    impostor_accepted: int
    impostor_rejected: int

    @property
    def far(self) -> float:
        return self.impostor_accepted / max(self.impostor_accepted + self.impostor_rejected, 1)

    @property
    def frr(self) -> float:
        return self.genuine_rejected / max(self.genuine_accepted + self.genuine_rejected, 1)


@dataclass(frozen=True)
class Roc:
    """Error rates at every distinct score, from the strictest threshold to the loosest.

    The first point accepts nothing (threshold beyond every score).
    """

    thresholds: npt.NDArray[np.float64]
    far: npt.NDArray[np.float64]
    frr: npt.NDArray[np.float64]


def _sign(metric: Metric) -> float:
    return 1.0 if metric.direction is Direction.HIGHER_IS_MORE_SIMILAR else -1.0


def _oriented(scores: Scores, metric: Metric) -> npt.NDArray[np.float64]:
    """Scores with higher meaning more similar; unusable ones become -inf (never accepted)."""
    values = np.asarray(scores, dtype=np.float64) * _sign(metric)
    return np.where(np.isfinite(values), values, -np.inf)


def confusion(genuine: Scores, impostor: Scores, threshold: Threshold) -> Confusion:
    t = threshold.value * _sign(threshold.metric)
    accepted_genuine = int(np.sum(_oriented(genuine, threshold.metric) >= t))
    accepted_impostor = int(np.sum(_oriented(impostor, threshold.metric) >= t))
    return Confusion(
        genuine_accepted=accepted_genuine,
        genuine_rejected=len(genuine) - accepted_genuine,
        impostor_accepted=accepted_impostor,
        impostor_rejected=len(impostor) - accepted_impostor,
    )


def roc(genuine: Scores, impostor: Scores, metric: Metric) -> Roc:
    g = np.sort(_oriented(genuine, metric))
    i = np.sort(_oriented(impostor, metric))
    finite = np.concatenate([g, i])
    candidates = np.unique(finite[np.isfinite(finite)])[::-1]
    oriented = np.concatenate([[math.inf], candidates])
    # Accepted: score >= t. Counting with sorted arrays keeps this O(n log n).
    far = (len(i) - np.searchsorted(i, oriented, side="left")) / max(len(i), 1)
    frr = np.searchsorted(g, oriented, side="left") / max(len(g), 1)
    return Roc(thresholds=oriented * _sign(metric), far=far, frr=frr)


def equal_error_rate(genuine: Scores, impostor: Scores, metric: Metric) -> tuple[float, float]:
    """The error rate where FAR and FRR are closest, and the threshold that gives it."""
    curve = roc(genuine, impostor, metric)
    at = int(np.argmin(np.abs(curve.far - curve.frr)))
    return float((curve.far[at] + curve.frr[at]) / 2), float(curve.thresholds[at])


def kfold_accuracy(
    scores: npt.ArrayLike, genuine: npt.ArrayLike, folds: npt.ArrayLike, metric: Metric
) -> tuple[float, float]:
    """Mean and standard deviation of the accuracy over folds (the LFW protocol).

    Each fold is tested at the threshold that maximizes accuracy on the other
    folds. Accuracy is constant between two adjacent training scores, so the
    threshold is the midpoint of the best interval rather than a score itself,
    which would sit on the tightest genuine pair.
    """
    oriented = _oriented(np.asarray(scores, dtype=np.float64), metric)
    is_genuine = np.asarray(genuine, dtype=bool)
    fold_ids = np.asarray(folds)
    accuracies = []
    for fold in np.unique(fold_ids):
        train, test = fold_ids != fold, fold_ids == fold
        t = _best_threshold(oriented[train], is_genuine[train])
        correct = (oriented[test] >= t) == is_genuine[test]
        accuracies.append(float(np.mean(correct)))
    return float(np.mean(accuracies)), float(np.std(accuracies))


def _best_threshold(oriented: npt.NDArray[np.float64], genuine: npt.NDArray[np.bool_]) -> float:
    g, i = np.sort(oriented[genuine]), np.sort(oriented[~genuine])
    candidates = np.unique(oriented[np.isfinite(oriented)])
    if candidates.size == 0:
        return math.inf
    accepted_genuine = len(g) - np.searchsorted(g, candidates, side="left")
    rejected_impostor = np.searchsorted(i, candidates, side="left")
    best = int(np.argmax(accepted_genuine + rejected_impostor))
    if best == 0:
        return float(candidates[0])
    return float((candidates[best - 1] + candidates[best]) / 2)

"""Phase 5 (classification): scores, matchers, ranking (1:N) and verification (1:1).

Every score carries its metric, and every metric declares its direction:
similarities are better when higher, distances when lower. A threshold only
accepts scores of its own metric, so a distance can never be compared with a
similarity threshold by mistake. Turning scores into an access decision
(interpretation) is the policy's job.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from vaultgate.errors import ScoreMismatchError
from vaultgate.pipeline.types import Embedding


class Direction(StrEnum):
    """Which way a metric improves."""

    HIGHER_IS_MORE_SIMILAR = "higher_is_more_similar"
    LOWER_IS_MORE_SIMILAR = "lower_is_more_similar"


class Metric(StrEnum):
    """Supported comparison metrics."""

    COSINE_SIMILARITY = "cosine_similarity"
    CHI_SQUARE_DISTANCE = "chi_square_distance"
    EUCLIDEAN_DISTANCE = "euclidean_distance"

    @property
    def direction(self) -> Direction:
        if self is Metric.COSINE_SIMILARITY:
            return Direction.HIGHER_IS_MORE_SIMILAR
        return Direction.LOWER_IS_MORE_SIMILAR

    @property
    def valid_range(self) -> tuple[float, float]:
        """Inclusive range of meaningful scores (and thresholds) for this metric."""
        if self is Metric.COSINE_SIMILARITY:
            return (-1.0, 1.0)
        return (0.0, math.inf)


@dataclass(frozen=True)
class Score:
    """A comparison result tagged with the metric that produced it."""

    value: float
    metric: Metric

    @property
    def direction(self) -> Direction:
        return self.metric.direction

    def is_better_than(self, other: "Score") -> bool:
        """True if this score indicates more similarity; non-finite scores lose."""
        _require_same_metric(self.metric, other.metric)
        if not math.isfinite(self.value):
            return False
        if not math.isfinite(other.value):
            return True
        if self.direction is Direction.HIGHER_IS_MORE_SIMILAR:
            return self.value > other.value
        return self.value < other.value


@dataclass(frozen=True)
class Threshold:
    """Acceptance boundary for one metric; the boundary value itself is accepted."""

    value: float
    metric: Metric

    def accepts(self, score: Score) -> bool:
        _require_same_metric(self.metric, score.metric)
        if not math.isfinite(score.value):
            return False
        if self.metric.direction is Direction.HIGHER_IS_MORE_SIMILAR:
            return score.value >= self.value
        return score.value <= self.value


def _require_same_metric(expected: Metric, actual: Metric) -> None:
    if expected is not actual:
        raise ScoreMismatchError(f"cannot compare {actual} with {expected}")


class Matcher(Protocol):
    """Compares two embeddings and returns a score in its declared metric."""

    @property
    def metric(self) -> Metric: ...

    def compare(self, probe: Embedding, reference: Embedding) -> Score: ...


def _as_pair(probe: Embedding, reference: Embedding) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(probe, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ScoreMismatchError(f"embeddings of length {a.size} and {b.size} are not comparable")
    return a, b


class CosineSimilarity:
    """Cosine of the angle between embeddings, in [-1, 1]; NaN for a zero vector."""

    metric = Metric.COSINE_SIMILARITY

    def compare(self, probe: Embedding, reference: Embedding) -> Score:
        a, b = _as_pair(probe, reference)
        norms = float(np.linalg.norm(a) * np.linalg.norm(b))
        value = float(np.dot(a, b) / norms) if norms > 0 else math.nan
        return Score(max(-1.0, min(1.0, value)) if math.isfinite(value) else value, self.metric)


class ChiSquareDistance:
    """Symmetric chi-square distance between histograms: 0.5 * sum((a-b)^2 / (a+b))."""

    metric = Metric.CHI_SQUARE_DISTANCE

    def compare(self, probe: Embedding, reference: Embedding) -> Score:
        a, b = _as_pair(probe, reference)
        total = a + b
        mask = total > 0
        value = 0.5 * float(np.sum((a[mask] - b[mask]) ** 2 / total[mask]))
        return Score(value, self.metric)


class EuclideanDistance:
    """L2 distance between embeddings."""

    metric = Metric.EUCLIDEAN_DISTANCE

    def compare(self, probe: Embedding, reference: Embedding) -> Score:
        a, b = _as_pair(probe, reference)
        return Score(float(np.linalg.norm(a - b)), self.metric)


MATCHERS: Mapping[Metric, Matcher] = {
    Metric.COSINE_SIMILARITY: CosineSimilarity(),
    Metric.CHI_SQUARE_DISTANCE: ChiSquareDistance(),
    Metric.EUCLIDEAN_DISTANCE: EuclideanDistance(),
}


@dataclass(frozen=True)
class Candidate:
    """One enrolled identity and its best score against the probe."""

    user_id: str
    score: Score


def verify(matcher: Matcher, probe: Embedding, references: Sequence[Embedding]) -> Score:
    """1:1 verification: the best score of the probe against one user's templates."""
    if not references:
        raise ValueError("no reference templates to verify against")
    best = matcher.compare(probe, references[0])
    for reference in references[1:]:
        score = matcher.compare(probe, reference)
        if score.is_better_than(best):
            best = score
    return best


def rank(
    matcher: Matcher, probe: Embedding, gallery: Mapping[str, Sequence[Embedding]]
) -> list[Candidate]:
    """1:N identification: every user with templates, best match first.

    The policy reads the first two candidates to apply its threshold and its
    top-1/top-2 margin. Users without templates are skipped.
    """
    candidates = [
        Candidate(user_id, verify(matcher, probe, templates))
        for user_id, templates in gallery.items()
        if templates
    ]
    ascending = matcher.metric.direction is Direction.LOWER_IS_MORE_SIMILAR

    def sort_key(candidate: Candidate) -> tuple[bool, float]:
        value = candidate.score.value
        if not math.isfinite(value):
            return (True, 0.0)
        return (False, value if ascending else -value)

    return sorted(candidates, key=sort_key)

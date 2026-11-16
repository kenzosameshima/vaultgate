"""Phase 5: scores declare their direction; thresholds refuse foreign metrics."""

import math

import numpy as np
import pytest

from vaultgate.errors import ScoreMismatchError
from vaultgate.pipeline.classification import (
    ChiSquareDistance,
    CosineSimilarity,
    Direction,
    EuclideanDistance,
    Metric,
    Score,
    Threshold,
    rank,
    verify,
)


def vec(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


@pytest.mark.parametrize(
    ("metric", "direction"),
    [
        (Metric.COSINE_SIMILARITY, Direction.HIGHER_IS_MORE_SIMILAR),
        (Metric.CHI_SQUARE_DISTANCE, Direction.LOWER_IS_MORE_SIMILAR),
        (Metric.EUCLIDEAN_DISTANCE, Direction.LOWER_IS_MORE_SIMILAR),
    ],
)
def test_every_metric_declares_its_direction(metric: Metric, direction: Direction) -> None:
    assert metric.direction is direction


def test_cosine_similarity_of_known_vectors() -> None:
    matcher = CosineSimilarity()
    assert matcher.compare(vec(1, 0), vec(2, 0)).value == pytest.approx(1.0)
    assert matcher.compare(vec(1, 0), vec(0, 3)).value == pytest.approx(0.0)
    assert matcher.compare(vec(1, 1), vec(-1, -1)).value == pytest.approx(-1.0)


def test_cosine_similarity_of_a_zero_vector_is_not_a_number() -> None:
    assert math.isnan(CosineSimilarity().compare(vec(0, 0), vec(1, 0)).value)


def test_chi_square_distance_worked_example() -> None:
    # 0.5 * ((0.5-0.25)^2/0.75 + (0.5-0.75)^2/1.25 + 0) = 0.5 * (0.0833.. + 0.05) = 0.0666..
    distance = ChiSquareDistance().compare(vec(0.5, 0.5, 0), vec(0.25, 0.75, 0)).value
    assert distance == pytest.approx(0.5 * (0.0625 / 0.75 + 0.0625 / 1.25))
    assert ChiSquareDistance().compare(vec(0.2, 0.8), vec(0.2, 0.8)).value == 0.0


def test_euclidean_distance_worked_example() -> None:
    assert EuclideanDistance().compare(vec(0, 0), vec(3, 4)).value == pytest.approx(5.0)


def test_embeddings_of_different_lengths_cannot_be_compared() -> None:
    with pytest.raises(ScoreMismatchError):
        CosineSimilarity().compare(vec(1, 0, 0), vec(1, 0))


def test_similarity_threshold_accepts_scores_at_or_above_it() -> None:
    threshold = Threshold(0.4, Metric.COSINE_SIMILARITY)
    assert threshold.accepts(Score(0.4, Metric.COSINE_SIMILARITY))
    assert threshold.accepts(Score(0.9, Metric.COSINE_SIMILARITY))
    assert not threshold.accepts(Score(0.39, Metric.COSINE_SIMILARITY))


def test_distance_threshold_accepts_scores_at_or_below_it() -> None:
    threshold = Threshold(1.2, Metric.EUCLIDEAN_DISTANCE)
    assert threshold.accepts(Score(1.2, Metric.EUCLIDEAN_DISTANCE))
    assert threshold.accepts(Score(0.3, Metric.EUCLIDEAN_DISTANCE))
    assert not threshold.accepts(Score(1.21, Metric.EUCLIDEAN_DISTANCE))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_scores_are_never_accepted(value: float) -> None:
    assert not Threshold(0.0, Metric.COSINE_SIMILARITY).accepts(
        Score(value, Metric.COSINE_SIMILARITY)
    )
    assert not Threshold(9.0, Metric.EUCLIDEAN_DISTANCE).accepts(
        Score(value, Metric.EUCLIDEAN_DISTANCE)
    )


def test_a_threshold_refuses_a_score_of_another_metric() -> None:
    with pytest.raises(ScoreMismatchError):
        Threshold(0.4, Metric.COSINE_SIMILARITY).accepts(Score(0.1, Metric.CHI_SQUARE_DISTANCE))


def test_score_comparison_follows_the_metric_direction() -> None:
    assert Score(0.9, Metric.COSINE_SIMILARITY).is_better_than(Score(0.5, Metric.COSINE_SIMILARITY))
    assert Score(0.1, Metric.CHI_SQUARE_DISTANCE).is_better_than(
        Score(0.5, Metric.CHI_SQUARE_DISTANCE)
    )
    assert Score(0.5, Metric.CHI_SQUARE_DISTANCE).is_better_than(
        Score(math.nan, Metric.CHI_SQUARE_DISTANCE)
    )


def test_rank_orders_users_best_first_using_each_users_best_template() -> None:
    gallery = {
        "ana": [vec(1, 0), vec(0.6, 0.8)],
        "bruno": [vec(0, 1)],
        "carla": [vec(0.8, 0.6)],
    }
    candidates = rank(CosineSimilarity(), vec(1, 0), gallery)
    assert [c.user_id for c in candidates] == ["ana", "carla", "bruno"]
    assert candidates[0].score.value == pytest.approx(1.0)


def test_rank_orders_distances_ascending() -> None:
    gallery = {"near": [vec(1, 1)], "far": [vec(9, 9)], "mid": [vec(3, 3)]}
    candidates = rank(EuclideanDistance(), vec(0, 0), gallery)
    assert [c.user_id for c in candidates] == ["near", "mid", "far"]


def test_rank_puts_not_a_number_scores_last() -> None:
    gallery = {"zero": [vec(0, 0)], "ok": [vec(1, 0)]}
    assert [c.user_id for c in rank(CosineSimilarity(), vec(1, 0), gallery)] == ["ok", "zero"]


def test_verify_returns_the_best_score_over_the_users_templates() -> None:
    score = verify(EuclideanDistance(), vec(0, 0), [vec(3, 4), vec(1, 0)])
    assert score.value == pytest.approx(1.0)
    assert score.metric is Metric.EUCLIDEAN_DISTANCE


def test_verify_without_templates_is_an_error() -> None:
    with pytest.raises(ValueError, match="no reference"):
        verify(CosineSimilarity(), vec(1, 0), [])

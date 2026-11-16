"""Thresholds derived from impostor scores, honest about sample size."""

import math

import pytest

from vaultgate.errors import CalibrationError
from vaultgate.pipeline.calibration import calibrate_threshold, wilson_upper_bound
from vaultgate.pipeline.classification import Metric, Score


def test_similarity_threshold_meets_the_far_target() -> None:
    impostors = [i / 100 for i in range(100)]  # 0.00 .. 0.99
    result = calibrate_threshold(impostors, far_target=0.05, metric=Metric.COSINE_SIMILARITY)
    accepted = [
        s for s in impostors if result.threshold.accepts(Score(s, Metric.COSINE_SIMILARITY))
    ]
    assert accepted == [0.95, 0.96, 0.97, 0.98, 0.99]
    assert result.far == pytest.approx(0.05)
    assert result.impostor_pairs == 100


def test_distance_threshold_meets_the_far_target() -> None:
    impostors = [i / 100 for i in range(100)]
    result = calibrate_threshold(impostors, far_target=0.05, metric=Metric.EUCLIDEAN_DISTANCE)
    accepted = [
        s for s in impostors if result.threshold.accepts(Score(s, Metric.EUCLIDEAN_DISTANCE))
    ]
    assert accepted == [0.0, 0.01, 0.02, 0.03, 0.04]
    assert result.far == pytest.approx(0.05)


def test_ties_at_the_boundary_are_rejected_so_far_never_exceeds_the_target() -> None:
    result = calibrate_threshold([0.5] * 200, far_target=0.1, metric=Metric.COSINE_SIMILARITY)
    assert result.far == 0.0
    assert not result.threshold.accepts(Score(0.5, Metric.COSINE_SIMILARITY))


def test_frr_is_reported_when_genuine_scores_are_given() -> None:
    impostors = [i / 100 for i in range(100)]
    genuine = [0.2, 0.96, 0.99, 0.97]
    result = calibrate_threshold(
        impostors, far_target=0.05, metric=Metric.COSINE_SIMILARITY, genuine=genuine
    )
    assert result.frr == pytest.approx(0.25)
    assert result.genuine_pairs == 4


def test_too_few_impostors_for_the_target_is_refused() -> None:
    with pytest.raises(CalibrationError, match="3000"):
        calibrate_threshold([0.1] * 100, far_target=1e-3, metric=Metric.COSINE_SIMILARITY)


def test_non_finite_impostor_scores_count_as_rejected_trials() -> None:
    impostors = [math.nan] * 50 + [i / 50 for i in range(50)]
    result = calibrate_threshold(impostors, far_target=0.1, metric=Metric.COSINE_SIMILARITY)
    assert result.impostor_pairs == 100
    assert result.far <= 0.1


def test_wilson_upper_bound_matches_known_values() -> None:
    # Zero errors in 3000 trials: z^2 / (n + z^2) with z = 1.96.
    assert wilson_upper_bound(0, 3000) == pytest.approx(3.8415 / 3003.8415, rel=1e-3)
    assert wilson_upper_bound(5, 100) == pytest.approx(0.1118, abs=1e-3)

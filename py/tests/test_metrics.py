"""Verification metrics against small examples worked out by hand."""

import math

import numpy as np
import pytest

from vaultgate.evaluation.metrics import confusion, equal_error_rate, kfold_accuracy, roc
from vaultgate.pipeline.classification import Metric, Threshold

COSINE = Metric.COSINE_SIMILARITY
DISTANCE = Metric.EUCLIDEAN_DISTANCE
# Similarities: genuine pairs mostly high, impostor pairs mostly low, one overlap each way.
GENUINE = [0.9, 0.8, 0.6, 0.3]
IMPOSTOR = [0.1, 0.2, 0.4, 0.7]
# The same example as distances (lower is more similar).
GENUINE_D = [0.1, 0.2, 0.4, 0.7]
IMPOSTOR_D = [0.9, 0.8, 0.6, 0.3]


def test_confusion_at_a_similarity_threshold() -> None:
    result = confusion(GENUINE, IMPOSTOR, Threshold(0.5, COSINE))
    assert (result.genuine_accepted, result.genuine_rejected) == (3, 1)
    assert (result.impostor_accepted, result.impostor_rejected) == (1, 3)
    assert (result.far, result.frr) == (0.25, 0.25)


def test_confusion_accepts_the_boundary_like_the_policy() -> None:
    result = confusion([0.6], [0.6], Threshold(0.6, COSINE))
    assert (result.genuine_accepted, result.impostor_accepted) == (1, 1)


def test_confusion_at_a_distance_threshold() -> None:
    result = confusion(GENUINE_D, IMPOSTOR_D, Threshold(0.5, DISTANCE))
    assert (result.far, result.frr) == (0.25, 0.25)


def test_unusable_scores_are_never_accepted() -> None:
    result = confusion([math.nan, 0.9], [math.nan], Threshold(0.5, COSINE))
    assert (result.genuine_rejected, result.impostor_rejected) == (1, 1)


def test_equal_error_rate_of_a_similarity() -> None:
    assert equal_error_rate(GENUINE, IMPOSTOR, COSINE) == (0.25, 0.6)


def test_equal_error_rate_of_a_distance() -> None:
    assert equal_error_rate(GENUINE_D, IMPOSTOR_D, DISTANCE) == (0.25, 0.4)


def test_roc_runs_from_strictest_to_loosest() -> None:
    curve = roc(GENUINE, IMPOSTOR, COSINE)
    assert (curve.far[0], curve.frr[0]) == (0.0, 1.0)
    assert (curve.far[-1], curve.frr[-1]) == (1.0, 0.0)
    assert np.all(np.diff(curve.far) >= 0)
    assert np.all(np.diff(curve.frr) <= 0)
    # At the 0.6 threshold: 0.7 is the only accepted impostor, 0.3 the only rejected genuine.
    at = list(curve.thresholds).index(0.6)
    assert (curve.far[at], curve.frr[at]) == (0.25, 0.25)


def test_roc_of_a_distance_reports_thresholds_in_distance_units() -> None:
    curve = roc(GENUINE_D, IMPOSTOR_D, DISTANCE)
    assert curve.thresholds[1] == 0.1
    assert curve.thresholds[-1] == 0.9


def test_kfold_accuracy_of_separable_scores() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.95, 0.7, 0.3, 0.0])
    genuine = np.array([True, True, False, False] * 2)
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert kfold_accuracy(scores, genuine, folds, COSINE) == (1.0, 0.0)


def test_kfold_accuracy_tests_each_fold_on_a_threshold_from_the_others() -> None:
    # Training on fold 0 picks 0.6 (between 0.5 and 0.7), which separates fold 1: 4/4.
    # Training on fold 1 picks 0.45 (between 0.3 and 0.6), which accepts fold 0's
    # impostor 0.5: 3/4.
    scores = np.array([0.7, 0.9, 0.5, 0.1, 0.6, 0.8, 0.3, 0.2])
    genuine = np.array([True, True, False, False, True, True, False, False])
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    mean, std = kfold_accuracy(scores, genuine, folds, COSINE)
    assert mean == pytest.approx(0.875)
    assert std == pytest.approx(0.125)

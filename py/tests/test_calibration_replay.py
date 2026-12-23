"""A stored capture has no embedding, and the shipped scorer still says of it what it said live."""

import json

import numpy as np
import pytest

from calibration_fixtures import SHIPPED, performed
from vaultgate.evaluation.calibration.replay import (
    LIMITS,
    measuring,
    quantity,
    reduce_evidence,
    replayed_problem,
)
from vaultgate.evaluation.calibration.store import Trace
from vaultgate.evaluation.liveness import simulation
from vaultgate.evaluation.liveness.simulation import EPOCH, LEFT, RIGHT
from vaultgate.policy.config import CheckStatus, LivenessPolicy

GATE = measuring(SHIPPED.liveness)
ASKED = simulation.challenge([LEFT, RIGHT, LEFT], GATE.max_duration_ms)
STAMP = 1_000_000


def test_only_the_copy_in_memory_is_switched_on() -> None:
    assert GATE.status is CheckStatus.CALIBRATED
    assert SHIPPED.liveness.status is CheckStatus.UNCALIBRATED
    assert GATE.model_dump(exclude={"status"}) == SHIPPED.liveness.model_dump(exclude={"status"})


@pytest.mark.parametrize(
    ("scenario", "level"),
    [("angle_deg", 30), ("angle_deg", 12), ("noise", 0.05), ("fps", 4), ("distance_mm", 1800),
     ("print turned", 0), ("print bent", 0), ("hard cut", 0), ("scrubbed video", 0),
     ("video, same challenge", 0), ("video, other challenge", 0), ("face swap", 0)],
)  # fmt: skip
def test_the_stored_capture_gets_the_verdict_of_the_live_one(scenario: str, level: float) -> None:
    for seed in range(6):
        evidence = performed(scenario, ASKED, seed, level)
        stored = reduce_evidence(evidence, EPOCH).model_dump_json()
        replayed = replayed_problem(Trace.model_validate_json(stored), GATE, 1.0)
        assert replayed == simulation.verdict(evidence, ASKED, GATE), seed


def turned(similarity: float) -> Trace:
    """A clean performance whose key frames resemble the last one by ``similarity``."""
    evidence = performed("angle_deg", ASKED, 3, 30)
    last = np.zeros(128)
    last[0] = 1
    other = np.zeros(128)
    other[:2] = similarity, np.sqrt(1 - similarity**2)
    frames = evidence.liveness_trace.frames
    for frame in frames:
        if frame.embedding:
            frame.embedding[:] = (last if frame is frames[-1] else other).tolist()
    evidence.embedding[:] = last.tolist()
    return reduce_evidence(evidence, EPOCH)


def test_the_identity_check_is_replayed_from_similarities() -> None:
    different = "the key frames do not show one person"
    assert replayed_problem(turned(0.40), GATE, 1.0) is None
    assert replayed_problem(turned(0.30), GATE, 1.0) == different
    stored = turned(0.40)
    keys = [frame.similarity for frame in stored.frames if frame.key_frame]
    assert keys[:-1] == pytest.approx([0.40] * (len(keys) - 1), abs=1e-6)
    assert keys[-1] == pytest.approx(1)
    # No list as long as an embedding, whatever its name.
    assert longest_list_of_numbers(json.loads(stored.model_dump_json())) <= 4


def longest_list_of_numbers(value: object) -> int:
    if isinstance(value, dict):
        return max((longest_list_of_numbers(v) for v in value.values()), default=0)
    if isinstance(value, list):
        if value and all(isinstance(v, int | float) for v in value):
            return len(value)
        return max((longest_list_of_numbers(v) for v in value), default=0)
    return 0


def test_an_unusable_embedding_stays_unusable_and_a_missing_one_missing() -> None:
    evidence = performed("angle_deg", ASKED, 3, 30)
    keys = [frame for frame in evidence.liveness_trace.frames if frame.embedding]
    keys[1].embedding[:] = [0.0, 0.0]
    assert replayed_problem(reduce_evidence(evidence, EPOCH), GATE, 1.0) == (
        "the key frames do not show one person"
    )
    del keys[1].embedding[:]
    assert replayed_problem(reduce_evidence(evidence, EPOCH), GATE, 1.0) == (
        "a key frame has no embedding"
    )
    evidence = performed("angle_deg", ASKED, 3, 30)
    evidence.embedding[:] = [0.6, 0.8]
    assert replayed_problem(reduce_evidence(evidence, EPOCH), GATE, 1.0) == (
        "the trace does not end in the matched capture"
    )


# --- the quantity behind each limit -----------------------------------------------------


def test_quantities_are_what_was_performed() -> None:
    stored = turned(0.40)
    offsets = [frame.offset_ms for frame in stored.frames]
    found = {name: quantity(stored, name, GATE, 1.0) for name in LIMITS}
    assert found["max_duration_ms"] == offsets[-1]
    assert found["max_frame_gap_ms"] == max(np.diff(offsets))
    assert found["min_key_frame_similarity"] == pytest.approx(0.40, abs=2e-3)
    # 30 degrees, give or take the style of the trial, on the mean head: about 0.3.
    assert found["min_turn_shift"] == pytest.approx(0.30, abs=0.1)


@pytest.mark.parametrize("name", LIMITS)
def test_a_quantity_is_the_strictest_limit_the_shipped_scorer_accepts(name: str) -> None:
    stored = turned(0.40)
    found = quantity(stored, name, GATE, 1.0)
    assert found is not None
    step = 1 if LIMITS[name].whole else 0.003 * max(1.0, found)
    stricter = found - step if LIMITS[name].upper else found + step

    def accepted(value: float) -> bool:
        gate: LivenessPolicy = GATE.model_copy(update={name: value})
        return replayed_problem(stored, gate, 1.0) is None

    assert accepted(found)
    if stricter >= 0:
        assert not accepted(stricter)


def test_a_weak_turn_is_measured_and_a_missing_one_is_not() -> None:
    weak = reduce_evidence(performed("angle_deg", ASKED, 5, 13), EPOCH)
    assert replayed_problem(weak, GATE, 1.0) is not None
    found = quantity(weak, "min_turn_shift", GATE, 1.0)
    assert found is not None
    assert GATE.max_return_shift < found < GATE.min_turn_shift
    still = reduce_evidence(performed("print still", ASKED, 5), EPOCH)
    assert quantity(still, "min_turn_shift", GATE, 1.0) is None
    assert quantity(still, "max_step_share", GATE, 1.0) is None
    assert quantity(still, "max_frame_gap_ms", GATE, 1.0) is not None

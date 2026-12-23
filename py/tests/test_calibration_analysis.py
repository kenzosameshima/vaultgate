"""The analysis of simulated captures: who counts where, and what a report may say."""

import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from calibration_fixtures import SETUP, SHIPPED, START, TIMING, join, performed, store_at
from vaultgate.evaluation.calibration.analysis import (
    MIN_GENUINE,
    MIN_PARTICIPANTS,
    Rate,
    analyse,
    propose,
)
from vaultgate.evaluation.calibration.replay import LIMITS, reduce_evidence
from vaultgate.evaluation.calibration.report import render
from vaultgate.evaluation.calibration.store import Capture, Kind, Participant, Store, StoreError
from vaultgate.evaluation.liveness import simulation
from vaultgate.evaluation.liveness.simulation import EPOCH, LEFT, RIGHT

ASKED = simulation.challenge([LEFT, RIGHT, LEFT], SHIPPED.liveness.max_duration_ms)


def add(  # noqa: PLR0917
    store: Store,
    person: Participant,
    scenario: str = "angle_deg",
    level: float = 30,
    seeds: Sequence[int] = (1,),
    kind: Kind = Kind.GENUINE,
    **labels: str,
) -> None:
    for seed in seeds:
        store.add_capture(
            Capture.model_validate(
                {
                    "kind": kind,
                    "participant": person.code,
                    "distance": "normal",
                    "light": "even",
                    "glasses": "none",
                    "setup": SETUP,
                    "policy_version": SHIPPED.version,
                    "trace": reduce_evidence(performed(scenario, ASKED, seed, level), EPOCH),
                    "quality": None,
                }
                | labels
            )
        )


def collection(root: Path) -> Store:
    """Two people whose captures pass and two who turn too little, in different groups."""
    store = store_at(root)
    store.save_check(TIMING)
    for group, angle in (("limits", 30), ("evaluation", 12), ("limits", 30), ("evaluation", 30)):
        person = join(store, photos=True, group=group)
        add(store, person, level=angle, seeds=range(1, 5))
        add(store, person, "print turned", 0, range(3), Kind.FLAT_PRINT)
        add(store, person, "scrubbed video", 0, range(3), Kind.SCRUBBED_VIDEO)
    return store


def test_rates_reasons_and_people(tmp_path: Path) -> None:
    report = analyse(collection(tmp_path), SHIPPED)
    genuine = report.shipped[Kind.GENUINE]
    assert (genuine.accepted, genuine.trials, genuine.participants) == (12, 16, 4)
    # By person, worst first, and nothing says who is who.
    assert genuine.by_person == ((0, 4), (4, 4), (4, 4), (4, 4))
    assert genuine.reasons == {"the turns are not the ones of the challenge": 4}
    printed = report.shipped[Kind.FLAT_PRINT]
    assert (printed.accepted, printed.trials) == (0, 12)
    # z**2 / (n + z**2) for none of 12, with z = 1.96.
    assert printed.interval[1] == pytest.approx(0.2425, abs=1e-3)
    assert report.shipped[Kind.SCRUBBED_VIDEO].accepted == 12
    assert Kind.HARD_CUT not in report.shipped


def test_limits_come_from_one_group_and_are_judged_on_the_other(tmp_path: Path) -> None:
    store = collection(tmp_path)
    report = analyse(store, SHIPPED)
    assert report.proposal is not None
    # The person who turns 12 degrees is in the evaluation group, so nothing was adapted to them.
    assert report.proposal.min_turn_shift > 0.15
    assert report.evaluated[Kind.GENUINE].trials == 8
    assert report.evaluated[Kind.GENUINE].by_person == ((0, 4), (4, 4))
    assert report.evaluated_shipped[Kind.GENUINE].trials == 8

    changed = store_at(tmp_path / "changed")
    changed.save_check(TIMING)
    add(changed, join(changed, group="limits"), seeds=range(1, 5))
    add(changed, join(changed, group="evaluation"), seeds=range(1, 5))
    alone = analyse(changed, SHIPPED).proposal
    add(changed, join(changed, group="evaluation"), "noise", 0.08, range(5))
    assert analyse(changed, SHIPPED).proposal == alone


def test_attacks_do_not_change_the_proposal(tmp_path: Path) -> None:
    store = collection(tmp_path)
    before = analyse(store, SHIPPED).proposal
    person = next(p for p in store.participants() if p.group == "limits")
    add(store, person, "print bent", 0, range(4), Kind.BENT_PRINT)
    assert analyse(store, SHIPPED).proposal == before


def test_the_proposed_limits_let_the_captures_they_came_from_through() -> None:
    values = {name: [0.5, 0.52, 0.55] for name in LIMITS}
    values |= {
        "max_duration_ms": [6100, 7012],
        "max_frame_gap_ms": [71, 88],
        "max_return_shift": [0.011, 0.0512],
        "min_turn_shift": [0.2099, 0.3],
        "min_landmark_span_px": [47.3, 60],
        "peak_tolerance": [0.0],
    }
    proposed = propose(values, SHIPPED.liveness)
    assert proposed is not None
    assert proposed.max_duration_ms == 7100
    assert proposed.max_frame_gap_ms == 88
    assert proposed.max_return_shift == 0.052
    assert proposed.min_turn_shift == 0.20
    assert proposed.min_landmark_span_px == 47
    assert proposed.peak_tolerance == SHIPPED.liveness.peak_tolerance
    assert proposed.status == SHIPPED.liveness.status == "uncalibrated"
    assert propose(values | {"max_return_shift": [0.4]}, SHIPPED.liveness) is None
    assert propose(values | {"max_movement": []}, SHIPPED.liveness) is None


def test_the_quantity_of_each_limit_is_described(tmp_path: Path) -> None:
    report = analyse(collection(tmp_path), SHIPPED)
    assert set(report.limits) == set(LIMITS)
    assert report.limits["max_duration_ms"].measured == 16
    turns = report.limits["min_turn_shift"]
    assert turns.beyond >= 1  # who turns 12 degrees, where it could be measured
    assert turns.measured + turns.unmeasured == 16


def test_conditions_are_apart_and_a_single_person_is_not_shown(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_check(TIMING)
    people = [join(store) for _ in range(4)]
    for person in people:
        add(store, person)
    add(store, people[0], glasses="tinted")
    report = analyse(store, SHIPPED)
    rows = report.conditions[Kind.GENUINE]
    assert rows["glasses", "none"].trials == 4
    assert rows["glasses", "tinted"].trials == 1
    shown = render(report)
    assert re.search(r"\| glasses: tinted \| fewer than 3 people", shown)


def test_a_report_has_no_code_no_trace_and_says_it_is_simulated(tmp_path: Path) -> None:
    store = collection(tmp_path)
    store.discard(1, "interrupted")
    shown = render(analyse(store, SHIPPED))
    for person in store.participants():
        assert person.code not in shown
    assert shown.count("SIMULATED") >= 2
    assert "Nothing here is calibrated" in shown
    assert "too few" in shown
    assert "Do not publish" in shown
    assert "interrupted" in shown
    assert START.strftime("%Y-%m-%d") not in shown
    assert "offset_ms" not in shown


def test_simulated_captures_are_never_enough(tmp_path: Path) -> None:
    found = analyse(collection(tmp_path), SHIPPED)
    many = Rate(dict.fromkeys(range(MIN_PARTICIPANTS), (MIN_GENUINE, MIN_GENUINE)), {})
    simulated = replace(found, shipped={Kind.GENUINE: many}, conditions={})
    assert "| yes |" not in render(simulated)
    assert "| yes |" in render(replace(simulated, simulated=False))


def test_too_few_is_judged_by_people_and_by_captures() -> None:
    each = MIN_GENUINE // MIN_PARTICIPANTS
    enough = Rate(dict.fromkeys(range(MIN_PARTICIPANTS), (each, each)), {})
    assert enough.conclusive(MIN_GENUINE)
    assert not Rate({0: (MIN_GENUINE, MIN_GENUINE)}, {}).conclusive(MIN_GENUINE)
    assert not Rate(dict.fromkeys(range(MIN_PARTICIPANTS), (1, 1)), {}).conclusive(MIN_GENUINE)


def test_captures_of_two_setups_are_not_mixed(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_check(TIMING)
    person = join(store)
    add(store, person)
    other = SETUP.model_copy(update={"camera": "another camera"})
    add(store, person, setup=other)  # type: ignore[arg-type]
    with pytest.raises(StoreError, match="another camera"):
        analyse(store, SHIPPED)
    assert analyse(store, SHIPPED, camera="another camera").setup == other


def test_nothing_to_analyse(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="no capture"):
        analyse(store_at(tmp_path), SHIPPED)

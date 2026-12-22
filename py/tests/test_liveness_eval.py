"""The synthetic liveness evaluation: its geometry, its attacks and its report."""

import json
from pathlib import Path

import numpy as np
import pytest

import liveness_fixtures as reference
from vaultgate.evaluation.liveness import experiments, simulation
from vaultgate.evaluation.liveness.__main__ import SEED, TRIALS, main
from vaultgate.evaluation.liveness.experiments import (
    Outcome,
    Task,
    captures,
    evaluate,
    wilson_interval,
)
from vaultgate.evaluation.liveness.simulation import LEFT, RIGHT, Style
from vaultgate.pipeline.challenge import nose_parallax
from vaultgate.pipeline.types import Landmarks
from vaultgate.policy.config import CheckStatus, LivenessPolicy, load_policy

REPO = Path(__file__).resolve().parents[2]
SHIPPED = load_policy(REPO / "config" / "policy.yaml").liveness
GATE = simulation.simulation_only_gate(SHIPPED)
# No landmark noise, and the head comes back to where it started.
EXACT = Style(noise=0, pixel_noise=0, return_sd_deg=0)


def rng(seed: int = 1) -> np.random.Generator:
    return np.random.default_rng(seed)


def held(yaw: float, pitch: float = 0, roll: float = 0) -> simulation.Pose:
    return simulation.Pose(np.array([yaw]), np.array([pitch]), np.array([roll]), np.zeros((1, 3)))


def parallax(pixels: np.ndarray) -> float:
    value = nose_parallax(Landmarks(*((float(x), float(y)) for x, y in pixels)))
    assert value is not None
    return value


# --- geometry -------------------------------------------------------------------------


@pytest.mark.parametrize("pose", [(0, 0, 0), (30, 0, 0), (-20, 10, 5), (45, -15, 30)])
def test_the_projection_agrees_with_the_one_the_policy_tests_use(
    pose: tuple[float, float, float],
) -> None:
    ours = simulation.project(
        simulation.MEAN_HEAD, held(*pose), simulation.NECK, reference.DISTANCE_MM
    )[0]
    theirs = reference.project(reference.HEAD, reference.rotation(*pose))
    centre = [320.0, 240.0]
    scale = simulation.FOCAL_PX / reference.FOCAL_PX
    assert ours == pytest.approx((theirs - centre) * scale + centre)


def test_a_left_turn_of_the_mean_head_raises_the_parallax() -> None:
    def at(yaw: float) -> float:
        return parallax(
            simulation.project(simulation.MEAN_HEAD, held(yaw), simulation.NECK, 600)[0]
        )

    # The figures documented with the evaluator for this head.
    assert at(0) == pytest.approx(0)
    assert at(10) == pytest.approx(0.09, abs=0.002)
    assert at(30) == pytest.approx(0.297, abs=0.002)
    assert at(-30) == pytest.approx(-at(30))


def test_a_distant_flat_picture_keeps_its_parallax_in_any_pose() -> None:
    picture = simulation.picture_subject(simulation.MEAN_HEAD)
    for pose in [(60, 0, 0), (0, 50, 0), (0, 0, 80), (40, 30, 20)]:
        pixels = simulation.project(picture.points, held(*pose), picture.pivot, 1e6)[0]
        assert parallax(pixels) == pytest.approx(0, abs=1e-3)


def test_bending_keeps_lengths_along_the_paper_and_brings_the_middle_forward() -> None:
    # Half a turn over 140 mm: a point at the edge of the face ends a radius deep.
    edge = simulation.bend(np.array([[70.0, 5.0, 0.0], [0.0, 5.0, 0.0]]), 180)
    radius = 140 / np.pi
    assert edge[0] == pytest.approx([radius, 5, radius])
    assert edge[1] == pytest.approx([0, 5, 0])


def test_turns_follow_the_challenge_and_end_near_the_start() -> None:
    asked = simulation.challenge([LEFT, RIGHT], 10_000)
    movement = simulation.perform(asked, EXACT, rng())
    start = movement.yaw_deg[0]
    first, second = (movement.yaw_deg[movement.phase == n] - start for n in (1, 2))
    assert first.max() == pytest.approx(30, abs=10)
    assert first.min() >= -1e-9
    assert second.min() == pytest.approx(-30, abs=10)
    assert movement.yaw_deg[-1] == pytest.approx(start)
    assert movement.times_ms[-1] > asked.max_duration_ms


# --- verdicts -------------------------------------------------------------------------


def test_the_shipped_status_is_untouched_and_only_the_simulation_switches_it_on() -> None:
    assert SHIPPED.status is CheckStatus.UNCALIBRATED
    assert GATE.status is CheckStatus.CALIBRATED
    assert GATE.model_dump(exclude={"status"}) == SHIPPED.model_dump(exclude={"status"})


def judge(scene: simulation.Scene, turns: list[int]) -> str | None:
    asked = simulation.challenge(turns, SHIPPED.max_duration_ms)
    return simulation.verdict(simulation.record(scene, asked), asked, GATE)


def test_a_clean_performance_passes_and_the_opposite_one_does_not() -> None:
    asked = simulation.challenge([LEFT, RIGHT], SHIPPED.max_duration_ms)
    scene = simulation.genuine(simulation.perform(asked, EXACT, rng()), EXACT, rng())
    assert judge(scene, [LEFT, RIGHT]) is None
    assert judge(scene, [RIGHT, LEFT]) == "the turns are not the ones of the challenge"


def test_only_the_identity_check_refuses_a_face_swapped_for_the_turns() -> None:
    different = evaluate(Task("face swap"), GATE, 20, 7)
    assert different.accepted == 0
    assert different.reasons["the key frames do not show one person"] > 0
    alike = evaluate(Task("face swap, alike"), GATE, 20, 7)
    assert alike.accepted > 15


def test_a_video_passes_only_when_it_shows_the_sequence_asked() -> None:
    assert evaluate(Task("video, other challenge"), GATE, 20, 7).accepted == 0
    assert evaluate(Task("video, same challenge"), GATE, 20, 7).accepted > 15


def test_a_hard_cut_is_refused_for_its_steps() -> None:
    outcome = evaluate(Task("hard cut"), GATE, 20, 7)
    assert outcome.accepted <= 1
    assert outcome.reasons["a turn is not gradual"] > 15


def test_a_scrubbed_video_passes() -> None:
    """Pins a weakness of the design, not a wish: a screen can answer any challenge."""
    assert evaluate(Task("scrubbed video"), GATE, 20, 7).accepted > 15


def test_the_step_limit_costs_fast_turns_at_low_frame_rates() -> None:
    slow, fast = (experiments.step_cost(pace, GATE, 20, 7) for pace in ((60, 30), (240, 5)))
    assert slow.accepted == slow.accepted_without > 15
    assert fast.accepted < 5
    assert fast.accepted_without > 15


def test_a_flat_print_never_shows_a_turn() -> None:
    for name in ("print still", "print moved", "print tilted", "print rotated", "print turned"):
        assert evaluate(Task(name), GATE, 10, 7).accepted == 0, name


def test_fabricated_measurements_always_pass() -> None:
    outcome = experiments.fabricated(GATE, 20, 7)
    assert outcome.accepted == outcome.trials == 20


def test_trials_are_reproducible_and_depend_on_the_seed() -> None:
    def run(seed: int) -> Outcome:
        return evaluate(Task("noise", 0.05), GATE, 30, seed)

    assert run(1) == run(1)
    assert run(1) != run(2)


# --- statistics and report ---------------------------------------------------------------


def test_the_wilson_interval_matches_published_values() -> None:
    # Newcombe (1998), table I: 81 of 263 and 0 of 20.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert wilson_interval(0, 20) == pytest.approx((0, 0.1611), abs=5e-5)
    assert wilson_interval(20, 20) == pytest.approx((0.8389, 1), abs=5e-5)


def test_limits_are_judged_by_the_stated_rule() -> None:
    values = np.arange(1.0, 101.0)
    assert experiments.judge_limit(values, 90, upper=True).assessment == "looks tight"
    assert experiments.judge_limit(values, 1000, upper=True).assessment == "looks loose"
    assert experiments.judge_limit(values, 110, upper=True).assessment == "no sign"
    assert experiments.judge_limit(values, 50, upper=False).assessment == "looks tight"
    assert experiments.judge_limit(values, 0.5, upper=False).assessment == "looks loose"


def test_the_command_writes_a_reproducible_page_that_starts_with_its_warning(
    tmp_path: Path,
) -> None:
    pages = []
    for run in ("a", "b"):
        out = tmp_path / run
        files = {"--markdown": "page.md", "--figure": "page.svg", "--report": "r.json"}
        arguments = ["--trials", "2", "--seed", "5"]
        for option, name in files.items():
            arguments += [option, str(out / name)]
        # The first run in this process, the second in others.
        arguments += ["--workers", "1" if run == "a" else "2"]
        assert main(arguments) == 0
        pages.append([(out / name).read_text(encoding="utf-8") for name in ("page.svg", "r.json")])
    assert pages[0] == pages[1]
    page = (tmp_path / "a" / "page.md").read_text(encoding="utf-8")
    head = page[: page.index("## ")]
    assert "simulated geometry" in head
    assert "cannot justify" in head
    assert "Embedding similarity on turned faces is not simulated" in head
    assert "--trials 2 --seed 5" in page
    assert json.loads(pages[0][1])["seed"] == 5


def nudged(sign: int) -> LivenessPolicy:
    """Every limit looser (+1) or stricter (-1) by far less than any real change to it."""
    values = GATE.model_dump()
    for name, value in values.items():
        if isinstance(value, float):
            values[name] = value * (1 + (sign if name.startswith("max_") else -sign) * NUDGE)
    return LivenessPolicy.model_validate(values)


# Relative; above the rounding of a landmark to 32 bits, which a platform may tip over.
NUDGE = 1e-5


@pytest.mark.parametrize(
    ("section", "row", "task"),
    [
        ("### Turn angle", "30", Task("angle_deg", 30)),
        ("## Attacks", "print bent", Task("print bent")),
        ("## Attacks", "hard cut", Task("hard cut")),
    ],
)
def test_the_committed_page_comes_from_the_current_code_and_limits(
    section: str, row: str, task: Task
) -> None:
    """Repeats three conditions of the page; the whole of it takes about a minute.

    The counts must be equal, except for captures that sit on a limit: another platform may
    round those to the other side of it. They are counted, not assumed.
    """
    page = (REPO / "docs" / "liveness-evaluation.md").read_text(encoding="utf-8")
    assert f"version {load_policy(REPO / 'config' / 'policy.yaml').version}, status" in page
    assert f"--trials {TRIALS} --seed {SEED}" in page
    lines = page[page.index(f"{section}\n") :].splitlines()
    cells = next(line for line in lines if line.startswith(f"| {row} |")).strip("| ").split(" | ")
    published = next(cell for cell in cells if cell.endswith(f" of {TRIALS}"))

    answers = list(captures(task, GATE.max_duration_ms, TRIALS, SEED))
    outcome = experiments.judge(task.level, answers, GATE)
    on_a_limit = 0
    for asked, evidence in answers:
        verdicts = {simulation.verdict(evidence, asked, nudged(sign)) for sign in (1, -1)}
        on_a_limit += len(verdicts) > 1
    assert abs(int(published.split()[0]) - outcome.accepted) <= on_a_limit <= 2
    if section == "## Attacks":  # the page gives the largest shift, to three decimals
        assert outcome.shift_p99 == pytest.approx(float(cells[-2]), abs=0.0005 + NUDGE)


def test_the_simulation_asks_as_many_turns_as_the_policy() -> None:
    assert GATE.challenge_turns == experiments.TURNS

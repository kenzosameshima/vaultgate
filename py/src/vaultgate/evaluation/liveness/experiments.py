"""What is simulated: sweeps over genuine performances and attacks, and the limits they meet."""

import math
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise

import numpy as np

from vaultgate.evaluation.liveness import simulation
from vaultgate.evaluation.liveness.simulation import (
    ATTACKER,
    LEFT,
    MEAN_HEAD,
    NECK,
    Array,
    Movement,
    Pose,
    Rng,
    Scene,
    Style,
)
from vaultgate.pipeline.calibration import wilson_upper_bound
from vaultgate.policy.config import LivenessPolicy
from vaultgate.policy.liveness import nose_parallax
from vaultgate.v1 import evidence_pb2

type Challenge = evidence_pb2.LivenessChallenge
type Trial = Callable[[float, Challenge, Rng], Scene]

NOMINAL = Style()
# Turns per challenge, unless a sweep varies them. The core does not issue challenges
# yet, so the number is an assumption.
TURNS = 3
# A limit "looks tight" when more than this share of nominal performances breaks it, and
# "looks loose" when 99% of them stay clear of it by this factor.
TIGHT_SHARE = 0.01
LOOSE_FACTOR = 1.5


@dataclass(frozen=True)
class Outcome:
    level: float
    accepted: int
    trials: int
    # Why the others were refused, by the first check that failed.
    reasons: Mapping[str, int]
    # 99th percentile over the trials of the largest parallax shift in the capture.
    shift_p99: float | None = None

    @property
    def rate(self) -> float:
        return self.accepted / self.trials


@dataclass(frozen=True)
class Sweep:
    """Acceptance of one kind of capture as one thing about it varies."""

    name: str
    title: str
    axis: str
    outcomes: Sequence[Outcome]


@dataclass(frozen=True)
class Attack:
    name: str
    description: str
    outcome: Outcome


@dataclass(frozen=True)
class LimitCheck:
    """How one limit sits against the nominal performances."""

    limit: float
    # Percentiles 1, 50 and 99.
    percentiles: tuple[float, float, float]
    beyond: int
    trials: int
    assessment: str


@dataclass(frozen=True)
class Guess:
    turns: int
    exact: float
    # At least one success before the lockout starts.
    before_lockout: float
    simulated: Outcome


@dataclass(frozen=True)
class Cost:
    """What the limit on the steps of a turn costs people at one speed and frame rate."""

    speed_deg_s: float
    fps: float
    trials: int
    accepted: int
    # The same captures judged by every other check.
    accepted_without: int


@dataclass(frozen=True)
class Results:
    seed: int
    trials: int
    genuine: Sequence[Sweep]
    attack_sweeps: Sequence[Sweep]
    attacks: Sequence[Attack]
    limits: Mapping[str, LimitCheck]
    # Of the performances behind the limits, those whose capture ended before the last turn.
    cut_short: int
    guesses: Sequence[Guess]
    max_failures: int
    costs: Sequence[Cost]


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """The 95% Wilson score interval of a proportion."""
    return (
        1 - wilson_upper_bound(trials - successes, trials),
        wilson_upper_bound(successes, trials),
    )


# --- captures -------------------------------------------------------------------------------


def performance(parameter: str) -> Trial:
    """Genuine performances with ``parameter`` of the style set to the level."""

    def trial(level: float, asked: Challenge, rng: Rng) -> Scene:
        style = replace(NOMINAL, **{parameter: level})
        return simulation.genuine(simulation.perform(asked, style, rng), style, rng)

    return trial


@dataclass(frozen=True)
class Handling:
    """How far a picture is moved at the peak of a turn; signs follow the challenge."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    slide_mm: float = 0.0
    arc_deg: float = 0.0
    style: Style = NOMINAL


def picture(handling: Callable[[float], Handling]) -> Trial:
    """A photograph moved, at the pace of a head, in the directions of the challenge."""

    def trial(level: float, asked: Challenge, rng: Rng) -> Scene:
        how = handling(level)
        movement = simulation.perform(asked, how.style, rng)
        wave = movement.yaw_deg / how.style.angle_deg
        held = simulation.still_pose(movement.times_ms, rng)
        pose = Pose(
            yaw=how.yaw_deg * wave,
            pitch=held.pitch + how.pitch_deg * wave,
            roll=held.roll + how.roll_deg * wave,
            offset=held.offset + np.outer(how.slide_mm * wave, [1, 0, 0]),
        )
        subject = simulation.picture_subject(simulation.random_head(rng), arc_deg=how.arc_deg)
        return simulation.capture(subject, movement, pose, how.style, rng)

    return trial


def replay(*, matching: bool) -> Trial:
    """A video of the victim on a flat screen, held at ``level`` degrees from frontal.

    The video starts with the capture, which is the best case for the attacker.
    """

    def trial(level: float, asked: Challenge, rng: Rng) -> Scene:
        shown = asked
        while not matching and list(shown.turns) == list(asked.turns):
            shown = simulation.random_challenge(len(asked.turns), asked.max_duration_ms, rng)
        return _on_screen(shown, level, rng)

    return trial


def blind_replay(level: float, asked: Challenge, rng: Rng) -> Scene:  # noqa: ARG001
    """A video of a random challenge with as many turns, which may happen to match."""
    shown = simulation.random_challenge(len(asked.turns), asked.max_duration_ms, rng)
    return _on_screen(shown, 0, rng)


def scrubbed(level: float, asked: Challenge, rng: Rng) -> Scene:
    """Pictures of the victim turned to each side, moved through by hand on a screen.

    ``level`` is the angle between two neighbouring pictures: small for the frames of a
    video, the whole turn for three photos (frontal, left and right). The attacker reads the
    challenge and follows it at the pace of a head, so nothing has to be known in advance.
    """
    hand = simulation.perform(asked, NOMINAL, rng)
    away = hand.yaw_deg - hand.yaw_deg[0]
    return _screen(replace(hand, yaw_deg=level * np.round(away / level)), 0, rng)


def _on_screen(shown: Challenge, yaw_deg: float, rng: Rng) -> Scene:
    return _screen(simulation.perform(shown, NOMINAL, rng), yaw_deg, rng)


def _screen(movement: Movement, yaw_deg: float, rng: Rng) -> Scene:
    """The victim's head moving as told, on a flat screen turned by ``yaw_deg``."""
    exact = replace(NOMINAL, noise=0, pixel_noise=0)
    video = simulation.genuine(movement, exact, rng)
    corners = np.stack(
        [video.boxes[:, :2] + video.boxes[:, 2:] * corner
         for corner in ((0, 0), (0, 1), (1, 0), (1, 1))], axis=1
    )  # fmt: skip
    subject = simulation.picture_subject(_life_size(video.landmarks), _life_size(corners))
    held = simulation.still_pose(movement.times_ms, rng)
    return simulation.capture(
        subject, movement, replace(held, yaw=held.yaw + yaw_deg), NOMINAL, rng
    )


def _life_size(pixels: Array) -> Array:
    """Points on a screen, in millimetres, that look like ``pixels`` when it faces the camera."""
    centre = [simulation.WIDTH_PX / 2, simulation.HEIGHT_PX / 2]
    plane = (pixels - centre) * NOMINAL.distance_mm / simulation.FOCAL_PX
    return np.concatenate([plane, np.zeros((*plane.shape[:-1], 1))], axis=-1)


def face_swap(performer: int) -> Trial:
    """A photo of the victim, someone's head for the turns, and the photo again."""

    def trial(level: float, asked: Challenge, rng: Rng) -> Scene:  # noqa: ARG001
        movement = simulation.perform(asked, NOMINAL, rng)
        photo = simulation.capture(
            simulation.picture_subject(simulation.random_head(rng)),
            movement,
            simulation.still_pose(movement.times_ms, rng),
            NOMINAL,
            rng,
        )
        head = simulation.genuine(movement, NOMINAL, rng)
        head = replace(head, person=np.full_like(head.person, performer))
        last = -len(asked.turns) - 1
        return simulation.splice(photo, head, (movement.phase != -1) & (movement.phase != last))

    return trial


# --- running them ------------------------------------------------------------------------------


def _rng(seed: int, name: str, trial: int) -> Rng:
    """The same stream for a trial at every level of a sweep, so that curves compare like."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), trial])


@dataclass(frozen=True)
class Task:
    """One condition: a scenario of SCENARIOS at one level."""

    scenario: str
    level: float = 0.0
    turns: int = TURNS


type Answer = tuple[Challenge, evidence_pb2.VisionEvidence]


def captures(task: Task, max_duration_ms: int, trials: int, seed: int) -> Iterator[Answer]:
    """The challenge and the recorded evidence of every trial."""
    trial = SCENARIOS[task.scenario]
    for n in range(trials):
        rng = _rng(seed, task.scenario, n)
        asked = simulation.random_challenge(task.turns, max_duration_ms, rng)
        yield asked, simulation.record(trial(task.level, asked, rng), asked)


def evaluate(task: Task, gate: LivenessPolicy, trials: int, seed: int) -> Outcome:
    return judge(task.level, captures(task, gate.max_duration_ms, trials, seed), gate)


def judge(level: float, answers: Iterable[Answer], gate: LivenessPolicy) -> Outcome:
    reasons: Counter[str] = Counter()
    shifts = []
    for asked, evidence in answers:
        problem = simulation.verdict(evidence, asked, gate)
        reasons["accepted" if problem is None else problem] += 1
        marks = [f.landmarks for f in evidence.liveness_trace.frames if f.HasField("landmarks")]
        values = np.array([nose_parallax(m) for m in marks]) if marks else np.zeros(1)
        shifts.append(float(np.abs(values - values[0]).max()))
    accepted = reasons.pop("accepted", 0)
    return Outcome(
        level, accepted, len(shifts), dict(reasons.most_common()), float(np.percentile(shifts, 99))
    )


def step_cost(pace: tuple[float, float], gate: LivenessPolicy, trials: int, seed: int) -> Cost:
    """Genuine performances at one speed and frame rate, judged with and without the limit.

    The frames are evenly spaced, so that the slowest rate has no gap longer than allowed.
    """
    speed, fps = pace
    style = replace(NOMINAL, speed_deg_s=speed, fps=fps, jitter=0)
    # Not a valid policy, and only the simulation can build it.
    without = gate.model_copy(update={"max_step_share": math.inf})
    accepted = accepted_without = 0
    for n in range(trials):
        rng = _rng(seed, "pace", n)
        asked = simulation.random_challenge(TURNS, gate.max_duration_ms, rng)
        scene = simulation.genuine(simulation.perform(asked, style, rng), style, rng)
        evidence = simulation.record(scene, asked)
        accepted += simulation.verdict(evidence, asked, gate) is None
        accepted_without += simulation.verdict(evidence, asked, without) is None
    return Cost(speed, fps, trials, accepted, accepted_without)


def fabricated(gate: LivenessPolicy, trials: int, seed: int) -> Outcome:
    """No camera at all: a vision service under the attacker's control writes the trace."""
    accepted = 0
    reasons: Counter[str] = Counter()
    for n in range(trials):
        asked = simulation.random_challenge(
            TURNS, gate.max_duration_ms, _rng(seed, "fabricated", n)
        )
        yaws = [0.0]
        for turn in asked.turns:
            yaws += [(1 if turn == LEFT else -1) * yaw for yaw in (15.0, 30.0, 15.0, 0.0)]
        problem = simulation.verdict(_write_trace(asked, np.array(yaws)), asked, gate)
        accepted += problem is None
        reasons[problem or "accepted"] += 1
    reasons.pop("accepted", None)
    return Outcome(0, accepted, trials, dict(reasons))


def _write_trace(asked: Challenge, yaws: Array) -> evidence_pb2.VisionEvidence:
    level = np.zeros_like(yaws)
    pose = Pose(yaws, level, level, np.zeros((len(yaws), 3)))
    pixels = simulation.project(MEAN_HEAD, pose, NECK, NOMINAL.distance_mm)
    trace = evidence_pb2.LivenessTrace(challenge=asked)
    trace.started_at.FromDatetime(simulation.EPOCH)
    names = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
    for n, points in enumerate(pixels.tolist()):
        marks = {
            name: evidence_pb2.Point(x=x, y=y) for name, (x, y) in zip(names, points, strict=True)
        }
        trace.frames.add(
            offset_ms=200 * n,
            face_count=1,
            bbox=evidence_pb2.BoundingBox(x=250, y=150, width=140, height=180),
            landmarks=evidence_pb2.FaceLandmarks(**marks),
            embedding=[1.0, 0.0],
        )
    evidence = evidence_pb2.VisionEvidence(liveness_trace=trace, embedding=[1.0, 0.0])
    evidence.captured_at.FromMilliseconds(
        trace.started_at.ToMilliseconds() + trace.frames[-1].offset_ms
    )
    return evidence


# --- the limits ---------------------------------------------------------------------------------


def judge_limit(values: Array, limit: float, *, upper: bool) -> LimitCheck:
    """Place ``limit`` among the values of nominal performances, by the rule stated above."""
    low, middle, high = (float(v) for v in np.percentile(values, [1, 50, 99]))
    beyond = int(np.sum(values > limit) if upper else np.sum(values < limit))
    clear = high * LOOSE_FACTOR <= limit if upper else low >= limit * LOOSE_FACTOR
    if beyond > TIGHT_SHARE * len(values):
        assessment = "looks tight"
    elif clear:
        assessment = "looks loose"
    else:
        assessment = "no sign"
    return LimitCheck(limit, (low, middle, high), beyond, len(values), assessment)


def measure_limits(
    gate: LivenessPolicy, trials: int, seed: int
) -> tuple[dict[str, LimitCheck], int]:
    """How nominal performances sit against each limit, and how many were cut short."""
    rows = []
    cut_short = 0
    for n in range(trials):
        rng = _rng(seed, "limits", n)
        asked = simulation.random_challenge(TURNS, gate.max_duration_ms, rng)
        movement = simulation.perform(asked, NOMINAL, rng)
        evidence = simulation.record(simulation.genuine(movement, NOMINAL, rng), asked)
        rows.append(_measure(evidence.liveness_trace, movement, gate.max_return_shift))
        cut_short += TURNS not in movement.phase[: len(evidence.liveness_trace.frames)]
    columns = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    upper = {
        "max_duration_ms", "max_frame_gap_ms", "max_movement", "max_frontal_parallax",
        "max_return_shift", "max_step_share",
    }  # fmt: skip
    checks = {
        name: judge_limit(values, getattr(gate, name), upper=name in upper)
        for name, values in columns.items()
    }
    return checks, cut_short


def _measure(
    trace: evidence_pb2.LivenessTrace, movement: Movement, frontal: float
) -> dict[str, float]:
    """What each limit is compared with, at its worst in the capture."""
    # The recorder keeps every frame here: they are far more than a millisecond apart.
    frames = trace.frames
    phase = movement.phase[: len(frames)]
    parallax = np.array([nose_parallax(frame.landmarks) for frame in frames])
    shifts = np.abs(parallax - parallax[0])
    points = np.array(
        [[[p.x, p.y] for p in (m.right_eye, m.left_eye, m.right_mouth, m.left_mouth)]
         for m in (frame.landmarks for frame in frames)]
    )  # fmt: skip
    eyes = points[:, 1] - points[:, 0]
    mouth = (points[:, 2] + points[:, 3] - points[:, 0] - points[:, 1]) / 2
    spans = np.linalg.norm(eyes, axis=1), np.linalg.norm(mouth, axis=1)
    cross = eyes[:, 0] * mouth[:, 1] - eyes[:, 1] * mouth[:, 0]
    turns = [n for n in range(1, len(trace.challenge.turns) + 1) if n in phase]
    peaks = [int(np.argmax(np.where(phase == n, shifts, -1))) for n in turns]
    steps = np.abs(np.diff(parallax))

    def step_share(peak: int) -> float:
        """The largest step between the frontal frames around ``peak``, over its shift."""
        before = np.flatnonzero(shifts[:peak] <= frontal)
        after = np.flatnonzero(shifts[peak:] <= frontal)
        end = peak + int(after[0]) if len(after) else len(shifts) - 1
        return float(steps[int(before[-1]) : end].max() / shifts[peak])

    return {
        "max_duration_ms": float(frames[-1].offset_ms),
        "max_frame_gap_ms": max(b.offset_ms - a.offset_ms for a, b in pairwise(frames)),
        "max_movement": max(_moved(a.bbox, b.bbox) for a, b in pairwise(frames)),
        "min_landmark_span_px": float(min(spans[0].min(), spans[1].min())),
        "min_axis_sine": float((cross / (spans[0] * spans[1])).min()),
        "max_frontal_parallax": float(max(abs(parallax[0]), abs(parallax[-1]))),
        # The head must be seen back between the peaks of two turns, and in the last frame.
        "max_return_shift": max(
            float(shifts[-1]), *(float(shifts[a:b].min()) for a, b in pairwise(peaks))
        ),
        "min_turn_shift": min(float(shifts[n]) for n in peaks),
        "max_step_share": max(step_share(n) for n in peaks),
    }


def _moved(before: evidence_pb2.BoundingBox, after: evidence_pb2.BoundingBox) -> float:
    """The change that ``max_movement`` limits."""
    change = max(
        abs(after.x + after.width / 2 - before.x - before.width / 2),
        abs(after.y + after.height / 2 - before.y - before.height / 2),
        abs(after.width - before.width),
        abs(after.height - before.height),
    )
    return change / min(before.width, before.height)


# --- everything -------------------------------------------------------------------------------

CLOSE_YAW_DEG = 60
BEND_YAW_DEG = 45
# A video at 30 frames per second of a head that turns at the nominal speed.
VIDEO_STEP_DEG = 2


def _noisy(noise: float) -> Handling:
    return Handling(style=replace(NOMINAL, noise=noise))


def _close(distance_mm: float) -> Handling:
    return Handling(yaw_deg=CLOSE_YAW_DEG, style=replace(NOMINAL, distance_mm=distance_mm))


SCENARIOS: Mapping[str, Trial] = {
    **{
        name: performance(name)
        for name in ("angle_deg", "noise", "fps", "speed_deg_s", "distance_mm", "return_sd_deg",
                     "start_deg")
    },
    "turns": performance("start_deg"),
    "bend": picture(lambda arc: Handling(yaw_deg=BEND_YAW_DEG, arc_deg=arc)),
    "tilt": picture(lambda yaw: Handling(yaw_deg=yaw)),
    "close": picture(_close),
    "still": picture(_noisy),
    "screen": replay(matching=True),
    "print still": picture(lambda _: Handling()),
    "print moved": picture(lambda _: Handling(slide_mm=100)),
    "print tilted": picture(lambda _: Handling(pitch_deg=40)),
    "print rotated": picture(lambda _: Handling(roll_deg=40)),
    "print turned": picture(lambda _: Handling(yaw_deg=45)),
    "print bent": picture(lambda _: Handling(yaw_deg=45, arc_deg=90)),
    "video, other challenge": replay(matching=False),
    "video, same challenge": replay(matching=True),
    "hard cut": lambda _, asked, rng: scrubbed(NOMINAL.angle_deg, asked, rng),
    "scrubbed video": lambda _, asked, rng: scrubbed(VIDEO_STEP_DEG, asked, rng),
    "scrub": scrubbed,
    "face swap": face_swap(ATTACKER),
    "face swap, alike": face_swap(simulation.VICTIM),
    "guess": blind_replay,
}  # fmt: skip

NOISES = (0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08)
GENUINE = (
    ("angle_deg", "Turn angle", "degrees", (10, 15, 17.5, 20, 22.5, 25, 30, 40, 50)),
    ("noise", "Landmark noise", "% of the eye distance", NOISES),
    ("fps", "Frame rate", "analysed frames per second", (3, 4, 5, 7.5, 10, 15, 30)),
    ("speed_deg_s", "Turn speed", "mean degrees per second", (15, 30, 60, 120, 240, 480)),
    ("distance_mm", "Distance", "mm", (300, 450, 600, 900, 1200, 1500, 1800)),
    ("return_sd_deg", "Imperfect return", "degrees, standard deviation", (0, 2, 4, 6, 8, 12)),
    ("start_deg", "Head turned at the start", "degrees", (0, 5, 10, 15, 20)),
)
ATTACK_SWEEPS = (
    ("bend", f"Bent print, turned {BEND_YAW_DEG} degrees", "degrees of arc over the face",
     (0, 45, 90, 120, 150, 180, 210)),
    ("scrub", "Pictures moved through by hand", "degrees between two neighbouring pictures",
     (2, 5, 10, 15, 30)),
    ("tilt", "Flat print, turned", "degrees", (15, 30, 45, 60, 75)),
    ("close", f"Flat print, turned {CLOSE_YAW_DEG} degrees, near the camera", "mm",
     (120, 150, 200, 300, 600)),
    ("still", "Still print, landmark noise", "% of the eye distance", NOISES),
    ("screen", "Matching video, screen turned away", "degrees", (0, 20, 40, 60, 75)),
)  # fmt: skip
ATTACKS = {
    "print still": "Held in front of the camera",
    "print moved": "Slid 100 mm sideways with each turn",
    "print tilted": "Tilted 40 degrees up or down with each turn",
    "print rotated": "Rotated 40 degrees in its own plane with each turn",
    "print turned": "Turned 45 degrees with each turn",
    "print bent": "Bent to an arc of 90 degrees and turned 45 degrees",
    "video, other challenge": "Of the victim performing a different sequence",
    "video, same challenge": "Of the victim performing the sequence asked",
    "hard cut": "Between frontal, left and right photos of the victim on a screen, by hand",
    "scrubbed video": "Of the victim turning to each side, moved back and forth by hand",
    "face swap": "Photo of the victim, the attacker's head for the turns, the photo again",
    "face swap, alike": "The same, if the embeddings could not tell the two apart",
}
COST_SPEEDS = (30, 60, 90, 120, 240)
COST_FPS = (4, 5, 7.5, 10, 15, 30)
CHALLENGE_LENGTHS = range(1, 6)
# Trials behind the limits, as a multiple of the trials per condition.
LIMIT_TRIALS = 3


def run(
    gate: LivenessPolicy, max_failures: int, trials: int, seed: int, workers: int = 1
) -> Results:
    """Every experiment; ``gate`` must come from ``simulation_only_gate``.

    The results do not depend on ``workers``: every trial has its own random stream.
    """
    tasks = [
        *(Task(name, level) for name, *_, levels in (*GENUINE, *ATTACK_SWEEPS) for level in levels),
        *(Task(name) for name in ATTACKS),
        *(Task(name, turns=k) for name in ("turns", "guess") for k in CHALLENGE_LENGTHS),
    ]
    paces = [(speed, fps) for speed in COST_SPEEDS for fps in COST_FPS]
    job = partial(evaluate, gate=gate, trials=trials, seed=seed)
    cost = partial(step_cost, gate=gate, trials=trials, seed=seed)
    if workers == 1:
        done = dict(zip(tasks, map(job, tasks), strict=True))
        costs = list(map(cost, paces))
    else:
        with ProcessPoolExecutor(workers) as pool:
            done = dict(zip(tasks, pool.map(job, tasks), strict=True))
            costs = list(pool.map(cost, paces))

    limits, cut_short = measure_limits(gate, LIMIT_TRIALS * trials, seed)

    def sweep(name: str, title: str, axis: str, levels: Sequence[float]) -> Sweep:
        return Sweep(name, title, axis, [done[Task(name, level)] for level in levels])

    lengths = [replace(done[Task("turns", turns=k)], level=k) for k in CHALLENGE_LENGTHS]
    return Results(
        seed=seed,
        trials=trials,
        genuine=[
            *(sweep(*row) for row in GENUINE),
            Sweep("turns", "Turns in the challenge", "turns", lengths),
        ],
        attack_sweeps=[sweep(*row) for row in ATTACK_SWEEPS],
        attacks=[
            *(Attack(name, text, done[Task(name)]) for name, text in ATTACKS.items()),
            Attack(
                "fabricated trace",
                "Written by a compromised vision service",
                fabricated(gate, trials, seed),
            ),
        ],
        limits=limits,
        cut_short=cut_short,
        guesses=[
            Guess(
                turns=k,
                exact=0.5**k,
                before_lockout=1 - (1 - 0.5**k) ** max_failures,
                simulated=done[Task("guess", turns=k)],
            )
            for k in CHALLENGE_LENGTHS
        ],
        max_failures=max_failures,
        costs=costs,
    )

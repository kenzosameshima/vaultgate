"""The liveness challenge through the policy: only a trace the core scores is liveness."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from liveness_fixtures import HEAD, LEFT, PRINT, RIGHT, Capture, landmarks, path, project, rotation
from policy_fixtures import (
    ANA_FACE,
    BRUNO_FACE,
    GALLERY,
    MINISTER_FACE,
    POLICY,
    SECOND_FACTOR,
    STRANGER_FACE,
    UNCALIBRATED,
    engine,
    evidence,
    request,
)
from test_policy_engine import quality
from vaultgate.policy.config import Level, PolicyConfig
from vaultgate.policy.decision import Decision, Reason
from vaultgate.policy.liveness import nose_parallax
from vaultgate.policy.lockout import ANONYMOUS, LockoutKey, Lockouts
from vaultgate.v1 import auth_pb2, evidence_pb2

NAN, INF = float("nan"), float("inf")
Spoil = Callable[[auth_pb2.AuthRequest], object]


@dataclass(frozen=True)
class Case:
    """One attempt; ``check`` is the part of the detail before a colon, shared with Rust."""

    name: str
    request: auth_pb2.AuthRequest
    reason: Reason
    check: str = ""
    policy: PolicyConfig = POLICY


def bruno(spoil: Spoil | None = None, **capture: object) -> auth_pb2.AuthRequest:
    """Bruno (level 2) answering a challenge at level 2."""
    return Capture(face=BRUNO_FACE, **capture).request(spoil=spoil)  # type: ignore[arg-type]


def trace(req: auth_pb2.AuthRequest) -> evidence_pb2.LivenessTrace:
    return req.evidence.liveness_trace


def frame(req: auth_pb2.AuthRequest, n: int) -> evidence_pb2.LivenessFrame:
    return trace(req).frames[n]


def embed(req: auth_pb2.AuthRequest, n: int, face: np.ndarray | list[float]) -> None:
    del frame(req, n).embedding[:]
    frame(req, n).embedding.extend(float(v) for v in face)


def both(*spoils: Spoil) -> Spoil:
    def spoil(req: auth_pb2.AuthRequest) -> None:
        for each in spoils:
            each(req)

    return spoil


def shift_time(req: auth_pb2.AuthRequest, name: str, **delta: float) -> None:
    stamp = getattr(req if name == "challenge_issued_at" else trace(req), name)
    stamp.FromDatetime(stamp.ToDatetime() + timedelta(**delta))


def late_frames(req: auth_pb2.AuthRequest, first: int, extra_ms: int) -> None:
    """Delay every frame from ``first`` on, keeping the end of the capture in place."""
    for late in trace(req).frames[first:]:
        late.offset_ms += extra_ms
    shift_time(req, "started_at", milliseconds=-extra_ms)
    shift_time(req, "challenge_issued_at", milliseconds=-extra_ms)


def tilted(yaw: float) -> np.ndarray:
    return rotation(yaw, pitch_deg=yaw / 2, roll_deg=yaw / 3)


# Indices in the default capture (left, then right): 0 and 1 frontal, 4 the first
# peak, 7 frontal, 10 the second peak, 13 and 14 frontal.
FIRST_PEAK, BETWEEN, SECOND_PEAK, LAST = 4, 7, 10, 14

NO_CHALLENGE = "no liveness challenge was issued"
INVALID_CHALLENGE = "the issued challenge is not valid"
NO_TRACE = "no liveness trace"
OTHER_CHALLENGE = "the trace answers another challenge"
EARLY = "the trace starts before the challenge was issued"
OFFSETS = "frame offsets do not increase"
GAP = "the capture has a gap"
SLOW = "the capture took too long"
OTHER_CAPTURE = "the trace does not end in the matched capture"
ONE_FACE = "a frame does not show exactly one face with landmarks"
NOT_FINITE = "a measurement is not finite"
DEGENERATE = "the face geometry is degenerate"
JUMP = "the face moved too far between frames"
NOT_FRONTAL = "the capture does not start and end frontal"
WRONG_TURNS = "the turns are not the ones of the challenge"
NOT_GRADUAL = "a turn is not gradual"
KEY_FRAME = "a key frame has no embedding"
OTHER_PERSON = "the key frames do not show one person"

FAILURES: list[tuple[str, auth_pb2.AuthRequest, str]] = [
    # --- the challenge
    ("wrong-order", bruno(asked=(RIGHT, LEFT)), WRONG_TURNS),
    ("wrong-direction", bruno(turns=(LEFT,), asked=(RIGHT,)), WRONG_TURNS),
    ("missing-turn", bruno(turns=(LEFT,), asked=(LEFT, RIGHT)), WRONG_TURNS),
    ("extra-turn", bruno(turns=(LEFT, RIGHT, LEFT), asked=(LEFT, RIGHT)), WRONG_TURNS),
    ("repeated-turn", bruno(turns=(LEFT, LEFT), asked=(LEFT,)), WRONG_TURNS),
    ("no-movement", bruno(yaws=[0.0] * 10), WRONG_TURNS),
    ("half-hearted-turn", bruno(yaws=path((LEFT, RIGHT), peak_deg=10, step_deg=5)), WRONG_TURNS),
    ("no-return-between-equal-turns",
     bruno(turns=(LEFT, LEFT), yaws=[0, 10, 20, 30, 20, 30, 20, 10, 0]), WRONG_TURNS),
    ("no-return-between-opposite-turns",
     bruno(yaws=[0, 10, 20, 30, 22, 12, -12, -22, -30, -20, -10, 0]), WRONG_TURNS),
    ("opposite-swing-without-return",
     bruno(asked=(LEFT,), yaws=[0, 10, 20, 30, 22, 12, -12, -22, -30, -20, -10, 0]), WRONG_TURNS),
    ("empty-challenge", bruno(turns=(), yaws=[0.0] * 5), INVALID_CHALLENGE),
    ("unspecified-turn", bruno(asked=(LEFT, RIGHT, 0)), INVALID_CHALLENGE),
    ("unknown-turn", bruno(asked=(LEFT, RIGHT, 9)), INVALID_CHALLENGE),
    ("no-issue-time", bruno(lambda r: r.ClearField("challenge_issued_at")), INVALID_CHALLENGE),
    ("missing-trace", bruno(lambda r: r.evidence.ClearField("liveness_trace")), NO_TRACE),
    ("missing-echo", bruno(lambda r: trace(r).ClearField("challenge")), OTHER_CHALLENGE),
    ("other-challenge-echoed",
     bruno(lambda r: r.issued_challenge.turns.__setitem__(0, RIGHT)), OTHER_CHALLENGE),
    ("other-limit-echoed",
     bruno(lambda r: setattr(r.issued_challenge, "max_duration_ms", 7000)), OTHER_CHALLENGE),
    # --- time
    ("trace-before-issue",
     bruno(lambda r: shift_time(r, "challenge_issued_at", seconds=1.6)), EARLY),
    ("no-start-time", bruno(lambda r: trace(r).ClearField("started_at")), EARLY),
    ("absurd-start-time",
     bruno(lambda r: setattr(trace(r).started_at, "seconds", 2**62)), EARLY),
    ("no-frames", bruno(lambda r: trace(r).ClearField("frames")), OFFSETS),
    ("repeated-offset",
     bruno(lambda r: setattr(frame(r, 5), "offset_ms", frame(r, 4).offset_ms)), OFFSETS),
    ("offsets-going-back", bruno(lambda r: setattr(frame(r, 5), "offset_ms", 50)), OFFSETS),
    ("gap", bruno(lambda r: late_frames(r, 6, 200)), GAP),
    ("slower-than-the-challenge-allows", bruno(max_duration_ms=1000), SLOW),
    ("slower-than-the-policy-allows",
     bruno(turns=(LEFT, RIGHT, LEFT, RIGHT, LEFT), step_ms=200), SLOW),
    ("trace-of-an-earlier-capture",
     bruno(both(lambda r: shift_time(r, "started_at", seconds=-2),
                lambda r: shift_time(r, "challenge_issued_at", seconds=-2))), OTHER_CAPTURE),
    # --- the face
    ("face-lost", bruno(lambda r: setattr(frame(r, 6), "face_count", 0)), ONE_FACE),
    ("second-face", bruno(lambda r: setattr(frame(r, 6), "face_count", 2)), ONE_FACE),
    ("no-box", bruno(lambda r: frame(r, 6).ClearField("bbox")), ONE_FACE),
    ("no-landmarks", bruno(lambda r: frame(r, 6).ClearField("landmarks")), ONE_FACE),
    ("missing-landmark", bruno(lambda r: frame(r, 6).landmarks.ClearField("nose")), ONE_FACE),
    ("nan-landmark", bruno(lambda r: setattr(frame(r, 6).landmarks.nose, "x", NAN)), NOT_FINITE),
    ("infinite-landmark",
     bruno(lambda r: setattr(frame(r, 6).landmarks.left_eye, "y", INF)), NOT_FINITE),
    ("nan-box", bruno(lambda r: setattr(frame(r, 6).bbox, "x", NAN)), NOT_FINITE),
    ("empty-box", bruno(lambda r: setattr(frame(r, 6).bbox, "width", 0)), DEGENERATE),
    ("eyes-at-one-point",
     bruno(lambda r: frame(r, 6).landmarks.left_eye.CopyFrom(frame(r, 6).landmarks.right_eye)),
     DEGENERATE),
    ("mouth-on-the-eye-line",
     bruno(lambda r: frame(r, 6).landmarks.CopyFrom(landmarks(np.array(
         [[300, 200], [340, 200], [350, 200], [350, 200], [390, 200]])))), DEGENERATE),
    ("mirrored-labels", bruno(points=HEAD[[1, 0, 2, 4, 3]]), DEGENERATE),
    ("face-jumps",
     bruno(lambda r: setattr(frame(r, 6).bbox, "x", frame(r, 6).bbox.x + 100)), JUMP),
    ("face-grows",
     bruno(lambda r: setattr(frame(r, 6).bbox, "height", 2 * frame(r, 6).bbox.height)), JUMP),
    ("starts-turned", bruno(yaws=path((LEFT, RIGHT))[3:]), NOT_FRONTAL),
    ("ends-further-turned-than-it-started",
     bruno(turns=(LEFT,), yaws=[7, 17, 27, 36, 25, 14.5]), NOT_FRONTAL),
    ("ends-turned", bruno(yaws=path((LEFT, RIGHT))[:-3]), NOT_FRONTAL),
    # --- a hard cut between pictures of a head facing each way
    ("hard-cut-between-photos", bruno(yaws=[0, 0, 30, 30, 0, 0, -30, -30, 0, 0]), NOT_GRADUAL),
    ("hard-cut-on-the-way-out", bruno(turns=(LEFT,), yaws=[0, 30, 20, 10, 0]), NOT_GRADUAL),
    ("hard-cut-on-the-way-back", bruno(turns=(LEFT,), yaws=[0, 10, 20, 30, 0]), NOT_GRADUAL),
    ("hard-cut-in-the-second-turn-only",
     bruno(yaws=[0, 15, 30, 15, 0, -30, -15, 0]), NOT_GRADUAL),
    ("hard-cut-after-a-movement-that-is-no-turn",
     bruno(turns=(LEFT,), yaws=[0, 10, 0, 30, 15, 0]), NOT_GRADUAL),
    ("hard-cut-to-a-barely-turned-photo",
     bruno(turns=(LEFT,), yaws=[0, 18, 18, 0]), NOT_GRADUAL),
    ("one-step-just-too-large", bruno(turns=(LEFT,), yaws=[0, 24, 30, 15, 0]), NOT_GRADUAL),
    # --- a flat picture
    ("flat-print-turned", bruno(points=PRINT, yaws=path((LEFT, RIGHT), peak_deg=50)), WRONG_TURNS),
    ("flat-print-tilted",
     bruno(points=PRINT, yaws=path((LEFT, RIGHT), peak_deg=50), pose=tilted), WRONG_TURNS),
    ("flat-print-turned-close-up",
     bruno(points=PRINT, yaws=path((LEFT, RIGHT), peak_deg=40), distance_mm=300), WRONG_TURNS),
    # --- one person
    ("face-swap-during-a-turn", bruno(lambda r: embed(r, SECOND_PEAK, ANA_FACE)), OTHER_PERSON),
    ("face-swap-after-the-first-frame", bruno(lambda r: embed(r, 0, ANA_FACE)), OTHER_PERSON),
    ("face-swap-in-an-extra-key-frame", bruno(lambda r: embed(r, 2, ANA_FACE)), OTHER_PERSON),
    ("last-frame-is-not-the-matched-face",
     bruno(lambda r: embed(r, LAST, ANA_FACE)), OTHER_CAPTURE),
    ("no-embedding-in-the-first-frame", bruno(lambda r: embed(r, 0, [])), KEY_FRAME),
    ("no-embedding-in-the-last-frame", bruno(lambda r: embed(r, LAST, [])), KEY_FRAME),
    ("no-embedding-at-a-peak", bruno(lambda r: embed(r, FIRST_PEAK, [])), KEY_FRAME),
    ("embedding-away-from-the-peak",
     bruno(both(lambda r: embed(r, FIRST_PEAK, []),
                lambda r: embed(r, FIRST_PEAK - 1, BRUNO_FACE))), KEY_FRAME),
    ("key-frame-of-another-length",
     bruno(lambda r: embed(r, FIRST_PEAK, [0, 1, 0])), OTHER_PERSON),
    ("zero-key-frame", bruno(lambda r: embed(r, FIRST_PEAK, [0, 0, 0, 0])), OTHER_PERSON),
    ("nan-key-frame", bruno(lambda r: embed(r, FIRST_PEAK, [0, NAN, 0, 0])), OTHER_PERSON),
    ("infinite-key-frame", bruno(lambda r: embed(r, FIRST_PEAK, [0, INF, 0, 0])), OTHER_PERSON),
]  # fmt: skip


def captured(level: int = Level.DIRECTOR, **overrides: object) -> auth_pb2.AuthRequest:
    return Capture(face=BRUNO_FACE).request(level, **overrides)  # type: ignore[arg-type]


CASES = [
    Case("liveness-one-turn", bruno(turns=(LEFT,)), Reason.GRANTED),
    Case("liveness-two-turns", bruno(), Reason.GRANTED),
    Case("liveness-repeated-turns", bruno(turns=(RIGHT, RIGHT, LEFT)), Reason.GRANTED),
    Case("liveness-one-frame-on-the-way-out-and-back",
         bruno(yaws=[0, 15, 30, 15, 0, -15, -30, -15, 0]), Reason.GRANTED),
    Case("liveness-one-large-step",
         bruno(turns=(LEFT,), yaws=[0, 23, 30, 15, 0]), Reason.GRANTED),
    Case("liveness-small-turn-after-a-large-one",
         bruno(yaws=[0, 20, 40, 20, 0, -10, -20, -10, 0]), Reason.GRANTED),
    Case("liveness-tilted-head",
         bruno(pose=lambda yaw: rotation(yaw, pitch_deg=8, roll_deg=-10)), Reason.GRANTED),
    Case("liveness-start-within-the-clock-skew",
         bruno(lambda r: shift_time(r, "challenge_issued_at", seconds=1.4)), Reason.GRANTED),
    Case("liveness-key-frame-next-to-the-peak",
         bruno(both(lambda r: embed(r, FIRST_PEAK, []),
                    lambda r: embed(r, FIRST_PEAK + 1, BRUNO_FACE)),
               yaws=[0, 10, 20, 30, 29, 29, 20, 10, 0, -10, -20, -30, -20, -10, 0]),
         Reason.GRANTED),
    Case("liveness-at-level-1", captured(Level.GENERAL), Reason.GRANTED),
    Case("liveness-stranger", Capture(face=STRANGER_FACE).request(), Reason.NO_MATCH),
    Case("liveness-insufficient-level", Capture(face=ANA_FACE).request(), Reason.LEVEL_DENIED),
    *(Case(f"liveness-{name}", req, Reason.LIVENESS_FAILED, check)
      for name, req, check in FAILURES),
    Case("liveness-self-reported-blink",
         request(Level.DIRECTOR, evidence(BRUNO_FACE, liveness_score=1.0)),
         Reason.LIVENESS_FAILED, NO_CHALLENGE),
    Case("liveness-self-reported-challenge",
         request(Level.DIRECTOR, evidence(BRUNO_FACE, liveness_score=1.0,
                 liveness_method=evidence_pb2.LIVENESS_METHOD_ACTIVE_CHALLENGE)),
         Reason.LIVENESS_FAILED, NO_CHALLENGE),
    Case("liveness-trace-nobody-asked-for",
         bruno(lambda r: r.ClearField("issued_challenge")), Reason.LIVENESS_FAILED, NO_CHALLENGE),
    Case("liveness-no-face-after-the-challenge",
         captured(face_count=0), Reason.LIVENESS_FAILED, "NO_FACE after the challenge"),
    Case("liveness-several-faces-after-the-challenge",
         captured(face_count=2), Reason.LIVENESS_FAILED, "MULTIPLE_FACES after the challenge"),
    Case("liveness-low-quality-after-the-challenge",
         captured(quality=quality(sharpness=2)),
         Reason.LIVENESS_FAILED, "LOW_QUALITY after the challenge"),
    Case("liveness-bad-trace-at-level-1",
         Capture((LEFT,), asked=(RIGHT,)).request(Level.GENERAL),
         Reason.LIVENESS_FAILED, WRONG_TURNS),
    Case("liveness-stale-after-the-challenge",
         captured(station_id="door-9"), Reason.STALE_EVIDENCE),
    Case("liveness-uncalibrated", bruno(), Reason.LIVENESS_FAILED,
         "the liveness check is not calibrated", UNCALIBRATED),
    Case("liveness-uncalibrated-at-level-1", Capture().request(Level.GENERAL),
         Reason.LIVENESS_FAILED, "the liveness check is not calibrated", UNCALIBRATED),
    Case("liveness-director-with-a-perfect-trace", bruno(), Reason.LIVENESS_FAILED,
         "the level needs a second factor", SECOND_FACTOR),
    Case("liveness-minister-with-a-perfect-trace",
         Capture(face=MINISTER_FACE).request(Level.MINISTER, claim="minister"),
         Reason.LIVENESS_FAILED, "the level needs a second factor", SECOND_FACTOR),
    Case("liveness-verified-at-level-3",
         Capture(face=MINISTER_FACE).request(Level.MINISTER, claim="minister"), Reason.GRANTED),
]  # fmt: skip


def decide(req: auth_pb2.AuthRequest, policy: PolicyConfig = POLICY) -> Decision:
    return engine(policy=policy).decide(req, GALLERY, Lockouts())[0]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_challenge_table(case: Case) -> None:
    decision = decide(case.request, case.policy)
    assert decision.reason is case.reason, decision.detail
    if case.check:
        assert decision.detail.partition(":")[0] == case.check


# --- the turn signal ------------------------------------------------------------------

angles = st.floats(-60, 60)


@given(yaw=st.floats(25, 45), pitch=st.floats(-15, 15), roll=st.floats(-20, 20))
def test_parallax_grows_towards_the_side_the_head_turns_to(
    yaw: float, pitch: float, roll: float
) -> None:
    def parallax(yaw_deg: float) -> float:
        return nose_parallax(landmarks(project(HEAD, rotation(yaw_deg, pitch, roll))))

    assert parallax(yaw) - parallax(0) > POLICY.liveness.min_turn_shift
    assert parallax(-yaw) - parallax(0) < -POLICY.liveness.min_turn_shift


@given(yaw=angles, pitch=angles, roll=st.floats(-180, 180), distance=st.floats(400, 1500))
def test_parallax_of_a_flat_print_barely_changes_under_any_tilt(
    yaw: float, pitch: float, roll: float, distance: float
) -> None:
    flat = nose_parallax(landmarks(project(PRINT, rotation(0), distance)))
    # Tilted about its own centre: a print held in the hand has no neck.
    turned = (PRINT @ rotation(yaw, pitch, roll).T) + [0, 0, distance]
    pixels = 900 * turned[:, :2] / turned[:, 2:]
    assert abs(nose_parallax(landmarks(pixels)) - flat) < POLICY.liveness.max_return_shift


def test_parallax_ignores_any_affine_change_of_the_image() -> None:
    pixels = project(HEAD, rotation(20))
    sheared = pixels @ np.array([[1.3, 0.4], [-0.2, 0.8]]).T + [50, -20]
    assert math.isclose(
        nose_parallax(landmarks(sheared)), nose_parallax(landmarks(pixels)), abs_tol=1e-5
    )


# --- the lockout ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "req",
    [
        captured(claim="bruno", face_count=0),
        captured(claim="bruno", quality=quality(sharpness=2)),
        Capture((LEFT,), asked=(RIGHT,), face=BRUNO_FACE).request(claim="bruno"),
    ],
    ids=["no-face", "low-quality", "wrong-turn"],
)
def test_failures_after_a_challenge_count_towards_the_lockout(req: auth_pb2.AuthRequest) -> None:
    lockouts = Lockouts()
    for _ in range(POLICY.lockout.max_failures):
        _, lockouts = engine().decide(req, GALLERY, lockouts)
    decision, _ = engine().decide(captured(claim="bruno"), GALLERY, lockouts)
    assert decision.reason is Reason.LOCKED_OUT


def test_an_unclaimed_failure_after_a_challenge_counts_for_the_station() -> None:
    _, lockouts = engine().decide(captured(face_count=0), GALLERY, Lockouts())
    assert set(lockouts.entries) == {LockoutKey("door-1", ANONYMOUS)}


@pytest.mark.parametrize("reason", [Reason.NO_FACE, Reason.MULTIPLE_FACES, Reason.LOW_QUALITY])
def test_a_refusal_after_a_challenge_counts_too(reason: Reason) -> None:
    decision, lockouts = engine().refuse(captured(claim="bruno"), Lockouts(), reason, "caller")
    assert decision.reason is Reason.LIVENESS_FAILED
    assert set(lockouts.entries) == {LockoutKey("door-1", "bruno")}


def test_an_unavailable_vision_service_does_not_count_after_a_challenge() -> None:
    unanswered = captured(claim="bruno")
    unanswered.ClearField("evidence")
    decided, after = engine().decide(unanswered, GALLERY, Lockouts())
    assert (decided.reason, after) == (Reason.VISION_UNAVAILABLE, Lockouts())
    refused, after = engine().refuse(unanswered, Lockouts(), Reason.VISION_UNAVAILABLE, "timeout")
    assert (refused.reason, after) == (Reason.VISION_UNAVAILABLE, Lockouts())

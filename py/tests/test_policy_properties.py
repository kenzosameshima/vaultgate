"""Property-based tests of the policy invariants, over generated galleries and requests.

1. Access is never granted above the matched user's clearance (and level 3 only
   to the claimed identity, and only for exactly one face).
2. Any exception raised by a collaborator (clock, gallery, matcher) is a denial
   with reason INTERNAL_ERROR, and leaves the lockout state unchanged.
3. Decisions are deterministic.
4. A level that requires liveness is granted only to a valid trace of the issued
   challenge, and never while the challenge is uncalibrated.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from hypothesis import event, given
from hypothesis import strategies as st

from liveness_fixtures import LEFT, PRINT, RIGHT, Capture, path
from policy_fixtures import (
    GALLERY,
    MINISTER_FACE,
    NOW,
    POLICY,
    TOY,
    UNCALIBRATED,
    engine,
    evidence,
    request,
    unit,
)
from vaultgate.pipeline.classification import MATCHERS, Matcher, Metric, Score
from vaultgate.pipeline.types import Embedding
from vaultgate.policy.config import Level
from vaultgate.policy.decision import Reason
from vaultgate.policy.gallery import EnrolledUser, InMemoryGallery
from vaultgate.policy.liveness import challenge_problem
from vaultgate.policy.lockout import ANONYMOUS, LockoutKey, Lockouts
from vaultgate.v1 import auth_pb2, evidence_pb2

USERS = ["ana", "bruno", "carla", "dora"]
BASES = [
    unit(1, 0, 0, 0),
    unit(0, 1, 0, 0),
    unit(0, 0, 1, 0),
    unit(1, 1, 0, 0),
    unit(1, 0.05, 0, 0),
    unit(0.2, 0.1, 1, 0),
]
LIVENESS = [
    evidence_pb2.LIVENESS_METHOD_UNSPECIFIED,
    evidence_pb2.LIVENESS_METHOD_NONE,
    evidence_pb2.LIVENESS_METHOD_BLINK,
    evidence_pb2.LIVENESS_METHOD_ACTIVE_CHALLENGE,
]
EXCEPTIONS = [RuntimeError, ValueError, KeyError, ZeroDivisionError, OSError, TypeError]

maybe_nan = st.one_of(st.floats(-200, 400, allow_nan=False), st.just(float("nan")))
GOOD_QUALITY = {"sharpness": 120.0, "brightness": 120.0, "contrast": 40.0, "face_size_px": 140.0,
                "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}  # fmt: skip


def mostly[T](good: T, *others: T) -> st.SearchStrategy[T]:
    """Draw ``good`` three times out of four, otherwise one of ``others``."""
    return st.sampled_from([good, good, good, *others]) if others else st.just(good)


@dataclass(frozen=True)
class Scenario:
    users: dict[str, EnrolledUser]
    request: auth_pb2.AuthRequest
    lockouts: Lockouts

    @property
    def gallery(self) -> InMemoryGallery:
        return InMemoryGallery(self.users.values())


FLIP: dict[int, int] = {LEFT: RIGHT, RIGHT: LEFT}


def perform(
    kind: str, turns: Sequence[int], face: np.ndarray, req: auth_pb2.AuthRequest, now: datetime
) -> None:
    """Add to ``req`` an issued challenge and what happened after it."""
    if kind == "not issued":
        return
    asked = [FLIP[turns[0]], *turns[1:]] if kind == "wrong turn" else turns
    shown: dict[str, object] = {}
    if kind == "print":
        shown = {"points": PRINT, "yaws": path(turns, peak_deg=50)}
    elif kind == "hard cut":
        shown = {"yaws": [0, *(yaw for t in turns for yaw in (30 if t == LEFT else -30, 0))]}
    done = Capture(turns, asked=asked, face=face, now=now, **shown).request()  # type: ignore[arg-type]
    req.issued_challenge.CopyFrom(done.issued_challenge)
    req.challenge_issued_at.CopyFrom(done.challenge_issued_at)
    trace = done.evidence.liveness_trace
    if kind == "replay":
        req.challenge_issued_at.FromDatetime(now)
    elif kind == "swap":
        del trace.frames[0].embedding[:]
        trace.frames[0].embedding.extend((-face).tolist())
    if kind != "no trace":
        req.evidence.liveness_trace.CopyFrom(trace)


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    """Mostly valid requests with a few fields perturbed, so every path is reached.

    Drawing every field freely would almost never pass all the gates at once,
    leaving the matching and grant paths untested.
    """
    gallery: dict[str, EnrolledUser] = {}
    for user_id in draw(st.lists(st.sampled_from(USERS), unique=True, min_size=1, max_size=4)):
        picks = draw(
            st.lists(st.integers(0, len(BASES) - 1), min_size=draw(mostly(1, 0)), max_size=3)
        )
        templates = {TOY: tuple(BASES[i] for i in picks)} if picks else {}
        gallery[user_id] = EnrolledUser(user_id, draw(st.sampled_from(list(Level))), templates)

    enrolled = [t for user in gallery.values() for t in user.templates_for(TOY)]
    vector_size = draw(mostly(4, 0, 3, 5))
    random_vector = st.lists(
        st.floats(-1, 1, width=32), min_size=vector_size, max_size=vector_size
    ).map(lambda v: np.array(v, dtype=np.float32))
    if enrolled:
        known = st.sampled_from(enrolled)
        face = draw(st.one_of(known, known, known, random_vector))
    else:
        face = draw(random_vector)

    quality = dict(GOOD_QUALITY)
    for name in draw(st.lists(st.sampled_from(sorted(GOOD_QUALITY)), unique=True, max_size=2)):
        quality[name] = draw(maybe_nan)

    station = draw(mostly("door-1", "door-2", "not a station"))
    ev = evidence(
        face,
        face_count=draw(mostly(1, 0, 2, 3)),
        station_id=draw(mostly(station, "door-3")),
        model_id=draw(mostly("toy_model", "dist_model", "raw_model", "unknown")),
        liveness_method=draw(mostly(evidence_pb2.LIVENESS_METHOD_BLINK, *LIVENESS)),
        liveness_score=draw(st.one_of(st.floats(0.8, 1), st.floats(0, 1), st.just(float("nan")))),
        quality=evidence_pb2.QualityMetrics(**quality),
    )
    fresh = st.floats(0, 4)
    age = draw(st.one_of(fresh, fresh, fresh, st.floats(-3, 10)))
    ev.captured_at.FromDatetime(NOW - timedelta(seconds=age))
    enrolled_claim = st.sampled_from(sorted(gallery))
    claim = draw(
        st.one_of(st.none(), enrolled_claim, enrolled_claim, st.sampled_from(["ghost", ""]))
    )
    level = draw(st.sampled_from([1, 2, 3, 1, 2, 3, 1, 2, 3, 0, 4, -1]))
    req = request(level, ev, claim=claim, station=station)
    kind = draw(mostly("live", "not issued", "wrong turn", "print", "replay", "swap", "no trace"))
    turns = draw(st.lists(st.sampled_from([LEFT, RIGHT]), min_size=1, max_size=3))
    if face.size == 0:  # nothing to embed in the key frames
        kind = "not issued"
    perform(kind, turns, face, req, NOW - timedelta(seconds=age) + timedelta(seconds=1))

    lockouts = Lockouts()
    keys = st.tuples(st.sampled_from(["door-1", "door-2"]), st.sampled_from([*USERS, ANONYMOUS]))
    for station_id, user_id in draw(st.lists(keys, max_size=8)):
        when = NOW - timedelta(seconds=draw(st.floats(0, 400)))
        lockouts = lockouts.record_failure(LockoutKey(station_id, user_id), when, POLICY.lockout)
    return Scenario(gallery, req, lockouts)


# --- 1. never above clearance --------------------------------------------------------


@given(scenarios())
def test_access_is_never_granted_above_the_users_clearance(scenario: Scenario) -> None:
    decision, _ = engine().decide(scenario.request, scenario.gallery, scenario.lockouts)
    event(f"reason={decision.reason.name}")
    if not decision.granted:
        return
    req = scenario.request
    user = scenario.users[decision.matched_user_id]
    assert user.clearance >= req.requested_level
    assert decision.reason is Reason.GRANTED
    assert req.evidence.face_count == 1
    if req.claimed_user_id:
        assert decision.matched_user_id == req.claimed_user_id
    if int(req.requested_level) == int(Level.MINISTER):
        assert req.claimed_user_id == decision.matched_user_id


# --- 2. any exception is a denial ------------------------------------------------------


class Injector:
    """Raises a chosen exception on the n-th call it observes."""

    def __init__(self, at_call: int, error: type[Exception]) -> None:
        self.at_call = at_call
        self.error = error
        self.calls = 0
        self.fired = False

    def tick(self) -> None:
        if self.calls == self.at_call:
            self.fired = True
            raise self.error("injected fault")
        self.calls += 1


class FaultyGallery:
    def __init__(self, inner: InMemoryGallery, injector: Injector) -> None:
        self._inner = inner
        self._injector = injector

    def find(self, user_id: str) -> EnrolledUser | None:
        self._injector.tick()
        return self._inner.find(user_id)

    def users(self) -> Iterator[EnrolledUser]:
        self._injector.tick()
        for user in self._inner.users():
            self._injector.tick()
            yield user


class FaultyMatcher:
    def __init__(self, inner: Matcher, injector: Injector) -> None:
        self._inner = inner
        self._injector = injector
        self.metric = inner.metric

    def compare(self, probe: Embedding, reference: Embedding) -> Score:
        self._injector.tick()
        return self._inner.compare(probe, reference)


@given(
    scenarios(),
    st.sampled_from(["clock", "gallery", "matcher"]),
    st.integers(0, 4),
    st.sampled_from(EXCEPTIONS),
)
def test_any_exception_from_a_collaborator_is_a_denial(
    scenario: Scenario, target: str, at_call: int, error: type[Exception]
) -> None:
    injector = Injector(at_call, error)
    gallery: InMemoryGallery | FaultyGallery = scenario.gallery
    kwargs: dict[str, object] = {}
    if target == "clock":

        def clock() -> object:
            injector.tick()
            return NOW

        kwargs["clock"] = clock
    elif target == "gallery":
        gallery = FaultyGallery(scenario.gallery, injector)
    else:
        matchers: dict[Metric, Matcher] = {
            metric: FaultyMatcher(matcher, injector) for metric, matcher in MATCHERS.items()
        }
        kwargs["matchers"] = matchers

    decision, after = engine(**kwargs).decide(scenario.request, gallery, scenario.lockouts)  # type: ignore[arg-type]

    if injector.fired:
        assert not decision.granted
        assert decision.reason is Reason.INTERNAL_ERROR
        assert after == scenario.lockouts
    else:
        baseline, _ = engine().decide(scenario.request, scenario.gallery, scenario.lockouts)
        assert decision == baseline


# --- 3. determinism ----------------------------------------------------------------


@given(scenarios())
def test_decisions_are_deterministic(scenario: Scenario) -> None:
    policy_engine = engine()
    first = policy_engine.decide(scenario.request, scenario.gallery, scenario.lockouts)
    second = policy_engine.decide(scenario.request, scenario.gallery, scenario.lockouts)
    assert first == second


# --- 4. liveness ---------------------------------------------------------------------


KINDS = ["live", "not issued", "wrong turn", "print", "hard cut", "replay", "swap", "no trace"]


@st.composite
def liveness_attempts(draw: st.DrawFn) -> tuple[str, auth_pb2.AuthRequest]:
    """The enrolled minister at a level that requires liveness: only that can fail."""
    kind = draw(st.sampled_from(KINDS))
    turns = draw(st.lists(st.sampled_from([LEFT, RIGHT]), min_size=1, max_size=3))
    method = draw(st.sampled_from(LIVENESS))
    score = draw(st.sampled_from([0.0, 1.0, float("nan")]))
    ev = evidence(MINISTER_FACE, liveness_method=method, liveness_score=score)
    req = request(draw(st.sampled_from([2, 3])), ev, claim="minister")
    perform(kind, turns, MINISTER_FACE, req, NOW)
    return kind, req


@given(liveness_attempts())
def test_a_level_that_requires_liveness_opens_only_to_a_valid_trace(
    attempt: tuple[str, auth_pb2.AuthRequest],
) -> None:
    kind, req = attempt
    decision, _ = engine().decide(req, GALLERY, Lockouts())
    assert decision.reason is (Reason.GRANTED if kind == "live" else Reason.LIVENESS_FAILED)


@given(liveness_attempts())
def test_an_uncalibrated_challenge_never_opens_a_level_that_requires_it(
    attempt: tuple[str, auth_pb2.AuthRequest],
) -> None:
    decision, _ = engine(policy=UNCALIBRATED).decide(attempt[1], GALLERY, Lockouts())
    assert decision.reason is Reason.LIVENESS_FAILED


any_float = st.floats(width=32)
timestamps = st.tuples(st.integers(-(2**63), 2**63 - 1), st.integers(-(2**31), 2**31 - 1))


@given(
    n=st.integers(0, 14),
    values=st.lists(any_float, min_size=14, max_size=14),
    embedding=st.lists(any_float, max_size=5),
    started_at=st.none() | timestamps,
)
def test_garbage_in_a_trace_is_a_failed_challenge_not_an_error(
    n: int, values: list[float], embedding: list[float], started_at: tuple[int, int] | None
) -> None:
    req = Capture().request()
    trace = req.evidence.liveness_trace
    if started_at is not None:
        trace.started_at.seconds, trace.started_at.nanos = started_at
    frame, spare = trace.frames[n], iter(values)
    for name in ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth"):
        point = getattr(frame.landmarks, name)
        point.x, point.y = next(spare), next(spare)
    box = frame.bbox
    box.x, box.y, box.width, box.height = spare
    del frame.embedding[:]
    frame.embedding.extend(embedding)
    problem = challenge_problem(req, POLICY.liveness, 1.0)
    assert problem

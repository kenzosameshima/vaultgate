"""The access policy engine: a pure, deterministic function from inputs to a decision.

    decide(request, gallery, lockouts) -> (decision, new lockouts)

No I/O and no hidden state: the clock is injected, the lockout state goes in
and comes out as a value, and the gallery is an in-memory view. The caller
persists state and writes the audit record before acting on a grant.

Fail-closed: the request goes through an ordered list of gates and every gate
that is not positively passed denies. Any exception raised while evaluating a
request becomes an ``INTERNAL_ERROR`` denial that leaves the lockout state
unchanged.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import NoReturn

import numpy as np
import numpy.typing as npt

from vaultgate.canonical import canonical_json, sha256_hex
from vaultgate.errors import ConfigError, UnansweredChallengesError
from vaultgate.identifiers import STATION_ID_RE
from vaultgate.issuing import ChallengeOrder
from vaultgate.pipeline.classification import (
    MATCHERS,
    Direction,
    Matcher,
    Metric,
    Score,
    Threshold,
    rank,
    verify,
)
from vaultgate.pipeline.thresholds import CalibrationStatus, TechniqueCalibration, ThresholdsConfig
from vaultgate.policy.config import (
    CheckStatus,
    Level,
    LevelPolicy,
    LivenessRequirement,
    PolicyConfig,
    QualityPolicy,
    check_level_coherence,
)
from vaultgate.policy.decision import Decision, Reason
from vaultgate.policy.gallery import EnrolledUser, Gallery, TechniqueKey
from vaultgate.policy.liveness import challenge_problem
from vaultgate.policy.lockout import ANONYMOUS, LockoutKey, Lockouts
from vaultgate.v1 import auth_pb2, evidence_pb2

UNKNOWN_TIME = datetime.fromtimestamp(0, UTC)
# Denials that count towards a lockout: attempts against a credential.
COUNTED_FAILURES = frozenset(
    {Reason.NO_MATCH, Reason.LIVENESS_FAILED, Reason.LEVEL_DENIED, Reason.STALE_EVIDENCE}
)
# Capture problems, which do not count, unless a liveness challenge was issued: then
# they are a failure to meet it, or the challenge could be retried freely.
CAPTURE_PROBLEMS = frozenset({Reason.NO_FACE, Reason.MULTIPLE_FACES, Reason.LOW_QUALITY})
# Denials that say nothing about the answer to a challenge, which stays unanswered.
UNANSWERED = frozenset({Reason.VISION_UNAVAILABLE, Reason.INTERNAL_ERROR})
VALID_LEVELS = frozenset(int(level) for level in Level)


@dataclass(frozen=True)
class _Outcome:
    reason: Reason
    detail: str = ""
    matched_user_id: str = ""
    effective_level: Level | None = None
    score: Score | None = None
    threshold: float | None = None


class _Deny(Exception):  # noqa: N818 - internal control flow, not an error
    """Raised by a gate to end the evaluation with a denial."""

    def __init__(self, outcome: _Outcome) -> None:
        super().__init__(outcome.reason.name)
        self.outcome = outcome


def _deny(
    reason: Reason, detail: str = "", *, score: Score | None = None, threshold: float | None = None
) -> NoReturn:
    raise _Deny(_Outcome(reason, detail, score=score, threshold=threshold))


def _below(value: float, minimum: float) -> bool:
    """True when ``value`` is unknown (non-finite) or below ``minimum``."""
    return not math.isfinite(value) or value < minimum


class PolicyEngine:
    def __init__(
        self,
        policy: PolicyConfig,
        thresholds: ThresholdsConfig,
        *,
        clock: Callable[[], datetime],
        matchers: Mapping[Metric, Matcher] = MATCHERS,
    ) -> None:
        check_level_coherence(policy, thresholds)
        self._policy = policy
        self._thresholds = thresholds
        self._clock = clock
        self._matchers = matchers
        self.policy_version = f"policy {policy.version}; thresholds {thresholds.version}"
        self.config_digest = sha256_hex(
            canonical_json(
                {
                    "policy": policy.model_dump(mode="json"),
                    "thresholds": thresholds.model_dump(mode="json"),
                }
            )
        )

    # --- public -----------------------------------------------------------------

    def challenge_due(
        self, request: auth_pb2.AuthRequest, lockouts: Lockouts
    ) -> tuple[ChallengeOrder, Lockouts] | None:
        """The liveness challenge to ask for before capturing, or ``None`` for none.

        The new lockout state counts it as unanswered; commit it before showing the
        challenge. Raises ``UnansweredChallengesError`` when too many already are: the
        attempt is then to be refused as ``LOCKED_OUT``.

        One is due only if the level asks for the challenge alone, the check can pass at
        all and no gate already refuses the attempt: nobody performs it for nothing. The
        gallery is not consulted, or being asked would tell which users exist.
        """
        now = self._clock()
        try:
            level, station, claim = _admitted(request, lockouts, now)
        except _Deny:
            return None
        gate = self._policy.liveness
        if (
            self._policy.levels.for_level(level).liveness is not LivenessRequirement.REQUIRED
            or gate.status is not CheckStatus.CALIBRATED
        ):
            return None
        key = LockoutKey(station, claim or ANONYMOUS)
        limits = self._policy.lockout
        resumes = lockouts.issuing_resumes(key, now, limits)
        if resumes is not None:
            raise UnansweredChallengesError(
                f"{limits.max_unanswered_challenges} challenges unanswered by {key.user_id} "
                f"at {key.station_id}; the next one at {resumes.isoformat()}"
            )
        order = ChallengeOrder(gate.challenge_turns, gate.max_duration_ms, issued_at=now)
        return order, lockouts.record_challenge(key, now, limits)

    def decide(
        self, request: auth_pb2.AuthRequest, gallery: Gallery, lockouts: Lockouts
    ) -> tuple[Decision, Lockouts]:
        return self._conclude(
            request, lockouts, lambda now: self._evaluate(request, gallery, lockouts, now)
        )

    def refuse(
        self, request: auth_pb2.AuthRequest, lockouts: Lockouts, reason: Reason, detail: str
    ) -> tuple[Decision, Lockouts]:
        """Deny ``request`` for a failure the caller found before the policy could run.

        For example an unreachable vision service, or evidence that does not echo
        the request nonce. The denial is built and counted like any other.
        """
        if reason is Reason.GRANTED:
            raise ValueError("refuse cannot grant access")
        return self._conclude(request, lockouts, lambda _: _Outcome(reason, detail))

    def _conclude(
        self,
        request: auth_pb2.AuthRequest,
        lockouts: Lockouts,
        outcome_at: Callable[[datetime], _Outcome],
    ) -> tuple[Decision, Lockouts]:
        try:
            now = self._clock()
        except Exception as exc:  # noqa: BLE001 - fail closed: no time, no decision
            return self._internal_error(request, UNKNOWN_TIME, exc), lockouts
        try:
            try:
                outcome = outcome_at(now)
            except _Deny as denial:
                outcome = denial.outcome
            if request.HasField("issued_challenge") and outcome.reason in CAPTURE_PROBLEMS:
                detail = f"{outcome.reason.name} after the challenge: {outcome.detail}"
                outcome = _Outcome(Reason.LIVENESS_FAILED, detail)
            decision = self._decision(request, now, outcome)
            return decision, self._next_lockouts(request, decision, lockouts, now)
        except Exception as exc:  # noqa: BLE001 - fail closed: any error is a denial
            return self._internal_error(request, now, exc), lockouts

    # --- the gates, in order --------------------------------------------------------

    def _evaluate(
        self, request: auth_pb2.AuthRequest, gallery: Gallery, lockouts: Lockouts, now: datetime
    ) -> _Outcome:
        level, station, claim = _admitted(request, lockouts, now)
        evidence = self._fresh_evidence(request, station, now)
        probe = _single_face_embedding(evidence)
        self._quality_gate(evidence)
        level_policy = self._policy.levels.for_level(level)
        self._liveness_gate(request, level_policy)
        technique, threshold = self._calibration(evidence, level_policy)
        matcher = self._matchers[technique.metric]
        key: TechniqueKey = (evidence.model_id, evidence.detector_id)

        if claim is not None:  # 1:1 verification (mandatory at level 3)
            user, score = _verify_claim(
                gallery, claim, key=key, matcher=matcher, probe=probe, threshold=threshold
            )
        else:  # 1:N identification (levels 1 and 2)
            user, score = _identify(
                gallery, key=key, matcher=matcher, probe=probe, threshold=threshold,
                level=level_policy,
            )  # fmt: skip
            _not_locked(lockouts, LockoutKey(station, user.user_id), now)

        if user.clearance < level:
            detail = f"clearance {user.clearance.key} below {level.key}"
            return _Outcome(Reason.LEVEL_DENIED, detail, user.user_id, user.clearance, score,
                            threshold.value)  # fmt: skip
        return _Outcome(Reason.GRANTED, "", user.user_id, user.clearance, score, threshold.value)

    def _fresh_evidence(
        self, request: auth_pb2.AuthRequest, station: str, now: datetime
    ) -> evidence_pb2.VisionEvidence:
        if not request.HasField("evidence"):
            _deny(Reason.VISION_UNAVAILABLE, "no evidence in the request")
        evidence = request.evidence
        if evidence.station_id != station:
            _deny(Reason.STALE_EVIDENCE, "evidence comes from another station")
        if not evidence.HasField("captured_at"):
            _deny(Reason.STALE_EVIDENCE, "evidence has no capture time")
        age = (now - evidence.captured_at.ToDatetime(tzinfo=UTC)).total_seconds()
        if age > self._policy.evidence.max_age_s:
            _deny(Reason.STALE_EVIDENCE, f"capture is too old ({age:.1f} s)")
        if age < -self._policy.evidence.max_future_skew_s:
            _deny(Reason.STALE_EVIDENCE, f"capture time is in the future ({-age:.1f} s)")
        return evidence

    def _quality_gate(self, evidence: evidence_pb2.VisionEvidence) -> None:
        if not evidence.HasField("quality"):
            _deny(Reason.LOW_QUALITY, "no quality metrics")
        problem = quality_problem(evidence.quality, self._policy.quality)
        if problem is not None:
            _deny(Reason.LOW_QUALITY, problem)

    def _liveness_gate(self, request: auth_pb2.AuthRequest, level: LevelPolicy) -> None:
        """Liveness comes only from a trace scored here, never from a reported score."""
        if request.HasField("issued_challenge"):  # once issued it must be met, at any level
            problem = challenge_problem(
                request, self._policy.liveness, self._policy.evidence.max_future_skew_s
            )
            if problem is not None:
                _deny(Reason.LIVENESS_FAILED, problem)
        elif level.liveness is not LivenessRequirement.OPTIONAL:
            _deny(Reason.LIVENESS_FAILED, "no liveness challenge was issued")
        if level.liveness is LivenessRequirement.REQUIRED_WITH_SECOND_FACTOR:
            _deny(Reason.LIVENESS_FAILED, "the level needs a second factor")

    def _calibration(
        self, evidence: evidence_pb2.VisionEvidence, level: LevelPolicy
    ) -> tuple[TechniqueCalibration, Threshold]:
        try:
            technique = self._thresholds.technique(evidence.model_id, evidence.detector_id)
            if technique.status is CalibrationStatus.UNCALIBRATED:
                _deny(Reason.UNSUPPORTED_MODEL, f"{technique.label} is not calibrated")
            return technique, technique.threshold(level.operating_point)
        except ConfigError as exc:
            _deny(Reason.UNSUPPORTED_MODEL, str(exc))

    # --- results --------------------------------------------------------------------

    def _decision(
        self, request: auth_pb2.AuthRequest, now: datetime, outcome: _Outcome
    ) -> Decision:
        # A non-finite score (zero-norm embedding) is reported as absent: decisions
        # are audited as canonical JSON, which has no NaN.
        score = outcome.score
        score_value = score.value if score is not None and math.isfinite(score.value) else None
        return self._build(
            request,
            now,
            reason=outcome.reason,
            matched_user_id=outcome.matched_user_id,
            effective_level=outcome.effective_level,
            score=score_value,
            threshold=outcome.threshold,
            metric=score.metric if score is not None else None,
            detail=outcome.detail,
        )

    def _internal_error(
        self, request: auth_pb2.AuthRequest, now: datetime, exc: Exception
    ) -> Decision:
        return self._build(
            request,
            now,
            reason=Reason.INTERNAL_ERROR,
            detail=f"internal error: {type(exc).__name__}",
        )

    def _build(
        self,
        request: auth_pb2.AuthRequest,
        now: datetime,
        *,
        reason: Reason,
        detail: str,
        matched_user_id: str = "",
        effective_level: Level | None = None,
        score: float | None = None,
        threshold: float | None = None,
        metric: Metric | None = None,
    ) -> Decision:
        evidence = request.evidence
        return Decision(
            granted=reason is Reason.GRANTED,
            reason=reason,
            request_id=request.request_id,
            station_id=request.station_id,
            requested_level=request.requested_level,
            claimed_user_id=_claim(request),
            matched_user_id=matched_user_id,
            effective_level=effective_level,
            score=score,
            threshold=threshold,
            metric=metric,
            decided_at=now,
            policy_version=self.policy_version,
            config_digest=self.config_digest,
            model_id=evidence.model_id,
            model_version=evidence.model_version,
            detector_id=evidence.detector_id,
            detail=detail,
        )

    def _next_lockouts(
        self, request: auth_pb2.AuthRequest, decision: Decision, lockouts: Lockouts, now: datetime
    ) -> Lockouts:
        station = request.station_id
        issued_at = _issued_at(request)
        if issued_at is not None and decision.reason not in UNANSWERED:
            key = LockoutKey(station, decision.claimed_user_id or ANONYMOUS)
            lockouts = lockouts.answer_challenge(key, issued_at)
        if decision.reason is Reason.GRANTED:
            return lockouts.record_success(LockoutKey(station, decision.matched_user_id))
        if decision.reason not in COUNTED_FAILURES:
            return lockouts
        user = decision.claimed_user_id or (
            decision.matched_user_id if decision.reason is Reason.LEVEL_DENIED else ANONYMOUS
        )
        return lockouts.record_failure(LockoutKey(station, user), now, self._policy.lockout)


# --- stateless gates ------------------------------------------------------------------


def quality_problem(q: evidence_pb2.QualityMetrics, gate: QualityPolicy) -> str | None:
    """The first reason ``q`` fails the quality gate, or ``None`` if it passes.

    Shared by the policy and by enrolment, so templates meet the same bar as probes.
    """
    problems = [
        (_below(q.sharpness, gate.min_sharpness), f"blurred (sharpness {q.sharpness:.1f})"),
        (
            not gate.min_brightness <= q.brightness <= gate.max_brightness,
            f"badly exposed (brightness {q.brightness:.1f})",
        ),
        (_below(q.contrast, gate.min_contrast), f"low contrast ({q.contrast:.1f})"),
        (_below(q.face_size_px, gate.min_face_px), f"face too small ({q.face_size_px:.0f} px)"),
    ]
    for name, angle, limit in (
        ("yaw", q.yaw_deg, gate.max_abs_yaw_deg),
        ("pitch", q.pitch_deg, gate.max_abs_pitch_deg),
        ("roll", q.roll_deg, gate.max_abs_roll_deg),
    ):
        if not math.isfinite(angle):
            problems.append((gate.require_pose, f"{name} unknown"))
        else:
            problems.append((abs(angle) > limit, f"{name} {angle:.1f} deg exceeds {limit}"))
    return next((detail for failed, detail in problems if failed), None)


def _admitted(
    request: auth_pb2.AuthRequest, lockouts: Lockouts, now: datetime
) -> tuple[Level, str, str | None]:
    """The gates that need no evidence: the level, the station and the claim, if any."""
    level = _requested_level(request)
    station = _station(request)
    claim = _claim(request)
    _not_locked(lockouts, LockoutKey(station, claim or ANONYMOUS), now)
    if level is Level.MINISTER and claim is None:
        _deny(Reason.CLAIM_REQUIRED, "level 3 requires a claimed identity")
    return level, station, claim


def _requested_level(request: auth_pb2.AuthRequest) -> Level:
    if request.requested_level not in VALID_LEVELS:
        _deny(Reason.INTERNAL_ERROR, "invalid requested level")
    return Level(request.requested_level)


def _station(request: auth_pb2.AuthRequest) -> str:
    if STATION_ID_RE.fullmatch(request.station_id) is None:
        _deny(Reason.INTERNAL_ERROR, "invalid station id")
    return request.station_id


def _claim(request: auth_pb2.AuthRequest) -> str | None:
    if request.HasField("claimed_user_id") and request.claimed_user_id:
        return request.claimed_user_id
    return None


def _issued_at(request: auth_pb2.AuthRequest) -> datetime | None:
    if not request.HasField("issued_challenge"):
        return None
    try:
        return request.challenge_issued_at.ToDatetime(tzinfo=UTC)
    except (OverflowError, ValueError):  # not a time, so no challenge was issued at it
        return None


def _not_locked(lockouts: Lockouts, key: LockoutKey, now: datetime) -> None:
    until = lockouts.locked_until(key, now)
    if until is not None:
        detail = f"{key.user_id} at {key.station_id} locked until {until.isoformat()}"
        _deny(Reason.LOCKED_OUT, detail)


def _single_face_embedding(evidence: evidence_pb2.VisionEvidence) -> npt.NDArray[np.float32]:
    if evidence.face_count == 0:
        _deny(Reason.NO_FACE)
    if evidence.face_count > 1:
        _deny(Reason.MULTIPLE_FACES, f"{evidence.face_count} faces in the frame")
    probe = np.asarray(evidence.embedding, dtype=np.float32)
    if probe.size == 0 or not np.all(np.isfinite(probe)):
        _deny(Reason.INTERNAL_ERROR, "malformed evidence: unusable embedding")
    return probe


def _verify_claim(
    gallery: Gallery,
    claim: str,
    *,
    key: TechniqueKey,
    matcher: Matcher,
    probe: npt.NDArray[np.float32],
    threshold: Threshold,
) -> tuple[EnrolledUser, Score]:
    user = gallery.find(claim)
    templates = user.templates_for(key) if user is not None else ()
    if user is None or not templates:
        # Same reason as a wrong face, so claims cannot be used to enumerate users.
        _deny(Reason.NO_MATCH, "no templates for the claimed identity")
    score = verify(matcher, probe, templates)
    if not threshold.accepts(score):
        _deny(Reason.NO_MATCH, "below threshold", score=score, threshold=threshold.value)
    return user, score


def _identify(
    gallery: Gallery,
    *,
    key: TechniqueKey,
    matcher: Matcher,
    probe: npt.NDArray[np.float32],
    threshold: Threshold,
    level: LevelPolicy,
) -> tuple[EnrolledUser, Score]:
    enrolled = {user.user_id: user for user in gallery.users()}
    candidates = rank(
        matcher, probe, {uid: user.templates_for(key) for uid, user in enrolled.items()}
    )
    if not candidates or not threshold.accepts(candidates[0].score):
        best = candidates[0].score if candidates else None
        detail = "no identity above threshold"
        _deny(Reason.NO_MATCH, detail, score=best, threshold=threshold.value)
    best = candidates[0].score
    if len(candidates) > 1:
        margin = _margin(best, candidates[1].score)
        if margin < level.min_margin:
            detail = f"ambiguous: top-2 margin {margin:.4f} < {level.min_margin}"
            _deny(Reason.NO_MATCH, detail, score=best, threshold=threshold.value)
    return enrolled[candidates[0].user_id], best


def _margin(best: Score, second: Score) -> float:
    if not math.isfinite(second.value):
        return math.inf
    if best.direction is Direction.HIGHER_IS_MORE_SIMILAR:
        return best.value - second.value
    return second.value - best.value

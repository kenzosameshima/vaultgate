"""Table tests of the access policy: every path ends in an explicit, audited reason."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from liveness_fixtures import Capture
from policy_fixtures import (
    ANA_FACE,
    BRUNO_FACE,
    GALLERY,
    MINISTER_FACE,
    NOW,
    POLICY,
    STRANGER_FACE,
    THRESHOLDS,
    TOY,
    USERS,
    engine,
    evidence,
    request,
    unit,
)
from vaultgate.errors import ConfigError
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.thresholds import ThresholdsConfig
from vaultgate.policy.config import Level, PolicyConfig
from vaultgate.policy.decision import Decision, Reason
from vaultgate.policy.engine import PolicyEngine
from vaultgate.policy.gallery import EnrolledUser, Gallery, InMemoryGallery
from vaultgate.policy.lockout import Lockouts
from vaultgate.v1 import auth_pb2, evidence_pb2


def decide(req: auth_pb2.AuthRequest, gallery: Gallery = GALLERY) -> Decision:
    decision, _ = engine().decide(req, gallery, Lockouts())
    return decision


def quality(**overrides: float) -> evidence_pb2.QualityMetrics:
    values: dict[str, float] = {
        "sharpness": 120,
        "brightness": 120,
        "contrast": 40,
        "face_size_px": 140,
        "yaw_deg": 0,
        "pitch_deg": 0,
        "roll_deg": 0,
    }
    values.update(overrides)
    return evidence_pb2.QualityMetrics(**values)


def captured_at(seconds: int, nanos: int = 0) -> auth_pb2.AuthRequest:
    """An otherwise good request whose evidence carries this raw capture time."""
    ev = evidence()
    ev.captured_at.seconds, ev.captured_at.nanos = seconds, nanos
    return request(ev=ev, claim="ana")


FRESH = int(NOW.timestamp()) - 1
# Not timestamps: outside years 1 to 9999, or with nanoseconds outside [0, 1e9).
ABSURD_TIMES = {
    "seconds-at-the-i64-maximum": (2**63 - 1, 0),
    "seconds-at-the-i64-minimum": (-(2**63), 0),
    # Wraps around to a capture one second old when converted to 64-bit microseconds.
    "seconds-that-wrap-to-now": (FRESH + 2**58, 0),
    "year-10000": (253_402_300_800, 0),
    "year-0": (-62_135_596_801, 0),
    "nanos-negative": (FRESH, -1),
    "nanos-of-a-whole-second": (FRESH, 1_000_000_000),
    "nanos-at-the-i32-maximum": (FRESH, 2**31 - 1),
}

CASES = [
    ("granted-level-1-identification", request(), Reason.GRANTED, "ana"),
    ("no-face", request(ev=evidence(None, face_count=0)), Reason.NO_FACE, ""),
    ("several-faces", request(ev=evidence(None, face_count=2)), Reason.MULTIPLE_FACES, ""),
    ("dark-image", request(ev=evidence(quality=quality(brightness=10))), Reason.LOW_QUALITY, ""),
    ("blurred-image", request(ev=evidence(quality=quality(sharpness=2))), Reason.LOW_QUALITY, ""),
    ("small-face", request(ev=evidence(quality=quality(face_size_px=40))), Reason.LOW_QUALITY, ""),
    ("turned-face", request(ev=evidence(quality=quality(yaw_deg=60))), Reason.LOW_QUALITY, ""),
    ("unknown-pose", request(ev=evidence(quality=quality(yaw_deg=float("nan")))),
     Reason.LOW_QUALITY, ""),
    ("unenrolled-face", request(ev=evidence(STRANGER_FACE)), Reason.NO_MATCH, ""),
    ("insufficient-level", Capture().request(), Reason.LEVEL_DENIED, "ana"),
    ("director-at-level-2", Capture(face=BRUNO_FACE).request(), Reason.GRANTED, "bruno"),
    ("level-3-without-claim", request(Level.MINISTER, evidence(MINISTER_FACE)),
     Reason.CLAIM_REQUIRED, ""),
    ("level-3-empty-claim", request(Level.MINISTER, evidence(MINISTER_FACE), claim=""),
     Reason.CLAIM_REQUIRED, ""),
    ("level-3-verified", Capture(face=MINISTER_FACE).request(Level.MINISTER, claim="minister"),
     Reason.GRANTED, "minister"),
    ("level-3-wrong-face", Capture(face=ANA_FACE).request(Level.MINISTER, claim="minister"),
     Reason.NO_MATCH, ""),
    ("level-3-unknown-claim", Capture(face=MINISTER_FACE).request(Level.MINISTER, claim="ghost"),
     Reason.NO_MATCH, ""),
    ("level-3-no-liveness",
     request(Level.MINISTER, evidence(MINISTER_FACE,
             liveness_method=evidence_pb2.LIVENESS_METHOD_NONE), claim="minister"),
     Reason.LIVENESS_FAILED, ""),
    ("level-2-weak-liveness",
     request(Level.DIRECTOR, evidence(BRUNO_FACE, liveness_score=0.3)), Reason.LIVENESS_FAILED, ""),
    ("level-1-liveness-optional",
     request(ev=evidence(liveness_method=evidence_pb2.LIVENESS_METHOD_NONE)),
     Reason.GRANTED, "ana"),
    ("claim-at-level-1-is-verified", request(claim="ana"), Reason.GRANTED, "ana"),
    ("other-station-evidence", request(ev=evidence(station_id="door-9")),
     Reason.STALE_EVIDENCE, ""),
    ("missing-evidence",
     auth_pb2.AuthRequest(request_id="r", station_id="door-1",
                          requested_level=auth_pb2.ACCESS_LEVEL_GENERAL),
     Reason.VISION_UNAVAILABLE, ""),
    ("unsupported-model", request(ev=evidence(model_id="mystery")), Reason.UNSUPPORTED_MODEL, ""),
    ("uncalibrated-model", request(ev=evidence(model_id="raw_model")),
     Reason.UNSUPPORTED_MODEL, ""),
    ("missing-operating-point", Capture().request(model_id="dist_model"),
     Reason.UNSUPPORTED_MODEL, ""),
    ("unspecified-level", request(0), Reason.INTERNAL_ERROR, ""),
    ("non-finite-embedding",
     request(ev=evidence(np.array([np.nan, 0, 0, 0], dtype=np.float32))),
     Reason.INTERNAL_ERROR, ""),
    *((f"capture-time-{name}", captured_at(*stamp), Reason.INTERNAL_ERROR, "")
      for name, stamp in ABSURD_TIMES.items()),
    ("capture-time-last-valid-second", captured_at(253_402_300_799, 999_999_999),
     Reason.STALE_EVIDENCE, ""),
    ("capture-time-first-valid-second", captured_at(-62_135_596_800), Reason.STALE_EVIDENCE, ""),
    ("embedding-of-another-length", request(ev=evidence(unit(1, 0, 0))), Reason.INTERNAL_ERROR, ""),
]  # fmt: skip


@pytest.mark.parametrize(("name", "req", "reason", "matched"), CASES, ids=[c[0] for c in CASES])
def test_decision_table(name: str, req: auth_pb2.AuthRequest, reason: Reason, matched: str) -> None:
    decision = decide(req)
    assert decision.reason is reason, decision.detail
    assert decision.granted is (reason is Reason.GRANTED)
    assert decision.matched_user_id == matched


def test_grant_reports_score_threshold_and_clearance() -> None:
    decision = decide(Capture(face=BRUNO_FACE).request())
    assert decision.score == pytest.approx(1.0)
    assert decision.threshold == pytest.approx(0.90)
    assert decision.metric is Metric.COSINE_SIMILARITY
    assert decision.effective_level is Level.DIRECTOR
    assert decision.decided_at == NOW
    assert (decision.model_id, decision.detector_id) == TOY


def test_level_denial_reports_the_users_real_clearance() -> None:
    decision = decide(Capture(face=ANA_FACE).request(Level.MINISTER, claim="ana"))
    assert decision.reason is Reason.LEVEL_DENIED
    assert decision.effective_level is Level.GENERAL


def test_ambiguous_identification_is_denied() -> None:
    twin = unit(1, 0.01, 0, 0)
    gallery = InMemoryGallery([*USERS, EnrolledUser("twin", Level.GENERAL, {TOY: (twin,)})])
    decision = decide(request(), gallery)
    assert decision.reason is Reason.NO_MATCH
    assert "ambiguous" in decision.detail


@pytest.mark.parametrize(
    ("offset", "why"), [(timedelta(seconds=-30), "old"), (timedelta(seconds=10), "future")]
)
def test_evidence_outside_the_time_window_is_stale(offset: timedelta, why: str) -> None:
    ev = evidence()
    ev.captured_at.FromDatetime(NOW + offset)
    decision = decide(request(ev=ev))
    assert decision.reason is Reason.STALE_EVIDENCE
    assert why in decision.detail


def test_evidence_without_capture_time_is_stale() -> None:
    ev = evidence()
    ev.ClearField("captured_at")
    assert decide(request(ev=ev)).reason is Reason.STALE_EVIDENCE


def test_distance_techniques_accept_small_distances_only() -> None:
    granted = decide(request(ev=evidence(ANA_FACE, model_id="dist_model")))
    assert granted.reason is Reason.GRANTED
    assert granted.metric is Metric.EUCLIDEAN_DISTANCE
    near_miss = unit(1, 0.6, 0, 0)  # distance to ana ~0.54 > 0.5
    assert decide(request(ev=evidence(near_miss, model_id="dist_model"))).reason is Reason.NO_MATCH


def test_a_non_finite_score_is_reported_as_absent_never_as_nan() -> None:
    decision = decide(request(ev=evidence(np.zeros(4, dtype=np.float32))))
    assert decision.reason is Reason.NO_MATCH
    assert decision.score is None


class BrokenGallery:
    def find(self, user_id: str) -> EnrolledUser | None:
        raise KeyError("row without a clearance column")

    def users(self) -> list[EnrolledUser]:
        raise RuntimeError("database gone")


@pytest.mark.parametrize("claim", ["ana", None])
def test_gallery_failures_deny_as_internal_errors_and_keep_the_lockout_state(
    claim: str | None,
) -> None:
    before = Lockouts()
    decision, after = engine().decide(request(claim=claim), BrokenGallery(), before)
    assert decision.reason is Reason.INTERNAL_ERROR
    assert not decision.granted
    assert ("KeyError" if claim else "RuntimeError") in decision.detail
    assert after == before


def test_a_failing_clock_denies() -> None:
    def broken_clock() -> datetime:
        raise OSError("no time source")

    decision, _ = engine(clock=broken_clock).decide(request(), GALLERY, Lockouts())
    assert decision.reason is Reason.INTERNAL_ERROR
    assert not decision.granted


def test_decision_converts_to_the_contract() -> None:
    decision = decide(Capture(face=BRUNO_FACE).request())
    message = decision.to_proto(audit_id="audit-7")
    assert message.granted
    assert message.reason == auth_pb2.DECISION_REASON_GRANTED
    assert message.matched_user_id == "bruno"
    assert message.effective_level == auth_pb2.ACCESS_LEVEL_DIRECTOR
    assert message.audit_id == "audit-7"
    assert message.request_id == "req-1"
    assert message.policy_version == decision.policy_version


def test_reason_values_mirror_the_contract() -> None:
    for reason in Reason:
        assert auth_pb2.DecisionReason.Value(f"DECISION_REASON_{reason.name}") == reason.value
    assert len(Reason) == len(auth_pb2.DecisionReason.keys()) - 1  # minus UNSPECIFIED


def test_engine_refuses_incoherent_configuration_at_startup() -> None:
    data = THRESHOLDS.model_dump(mode="json")
    data["techniques"][0]["operating_points"]["mid"]["threshold"] = 0.5
    with pytest.raises(ConfigError, match="more permissive"):
        PolicyEngine(POLICY, ThresholdsConfig.model_validate(data), clock=lambda: NOW)


def test_config_digest_changes_with_any_policy_value() -> None:
    data = POLICY.model_dump(mode="json")
    data["liveness"]["max_movement"] = 0.36
    other = PolicyEngine(PolicyConfig.model_validate(data), THRESHOLDS, clock=lambda: NOW)
    assert len(engine().config_digest) == 64
    assert other.config_digest != engine().config_digest


# --- lockout through the engine -------------------------------------------------


def test_three_failed_claims_lock_that_user_at_that_station_only() -> None:
    policy_engine = engine()
    lockouts = Lockouts()
    impostor = Capture(face=ANA_FACE).request(Level.MINISTER, claim="minister")
    for _ in range(3):
        decision, lockouts = policy_engine.decide(impostor, GALLERY, lockouts)
        assert decision.reason is Reason.NO_MATCH
    genuine = Capture(face=MINISTER_FACE).request(Level.MINISTER, claim="minister")
    locked, _ = policy_engine.decide(genuine, GALLERY, lockouts)
    assert locked.reason is Reason.LOCKED_OUT
    genuine.station_id = genuine.evidence.station_id = "door-2"
    assert policy_engine.decide(genuine, GALLERY, lockouts)[0].reason is Reason.GRANTED


def test_lockout_expires_and_success_clears_it() -> None:
    clock_now = [NOW]
    policy_engine = engine(clock=lambda: clock_now[0])
    lockouts = Lockouts()
    wrong = request(Level.GENERAL, evidence(STRANGER_FACE), claim="ana")
    for _ in range(3):
        _, lockouts = policy_engine.decide(wrong, GALLERY, lockouts)
    clock_now[0] = NOW + timedelta(seconds=31)
    ev = evidence(ANA_FACE)
    ev.captured_at.FromDatetime(clock_now[0])
    decision, lockouts = policy_engine.decide(request(ev=ev, claim="ana"), GALLERY, lockouts)
    assert decision.reason is Reason.GRANTED
    assert lockouts == Lockouts()


def test_identification_of_a_user_locked_at_this_station_is_refused() -> None:
    policy_engine = engine()
    lockouts = Lockouts()
    for _ in range(3):
        _, lockouts = policy_engine.decide(
            request(ev=evidence(STRANGER_FACE), claim="ana"), GALLERY, lockouts
        )
    decision, _ = policy_engine.decide(request(), GALLERY, lockouts)
    assert decision.reason is Reason.LOCKED_OUT


def test_capture_problems_do_not_count_towards_a_lockout() -> None:
    policy_engine = engine()
    lockouts = Lockouts()
    for _ in range(10):
        _, lockouts = policy_engine.decide(
            request(ev=evidence(None, face_count=0), claim="ana"), GALLERY, lockouts
        )
    assert lockouts == Lockouts()


def test_refuse_denies_and_counts_like_a_decision() -> None:
    lockouts = Lockouts()
    for _ in range(POLICY.lockout.max_failures):
        decision, lockouts = engine().refuse(
            request(claim="ana"), lockouts, Reason.STALE_EVIDENCE, "nonce not echoed"
        )
        assert not decision.granted
        assert (decision.reason, decision.detail) == (Reason.STALE_EVIDENCE, "nonce not echoed")
        assert decision.claimed_user_id == "ana"

    locked, _ = engine().decide(request(claim="ana"), GALLERY, lockouts)
    assert locked.reason is Reason.LOCKED_OUT


def test_refuse_cannot_grant() -> None:
    with pytest.raises(ValueError, match="cannot grant"):
        engine().refuse(request(), Lockouts(), Reason.GRANTED, "")

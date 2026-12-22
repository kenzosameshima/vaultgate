"""Shared builders for the policy tests: a toy gallery, thresholds, policy and evidence."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import numpy as np

from vaultgate.pipeline.thresholds import ThresholdsConfig
from vaultgate.policy.config import Level, PolicyConfig
from vaultgate.policy.engine import PolicyEngine
from vaultgate.policy.gallery import EnrolledUser, InMemoryGallery
from vaultgate.v1 import auth_pb2, evidence_pb2

# Test-only: a calibrated challenge that opens levels 2 and 3, so that its scoring and
# the gates after it stay testable. The shipped policy does neither.
LIVENESS = {
    "status": "calibrated",
    "challenge_turns": 2,
    "max_duration_ms": 6000,
    "max_frame_gap_ms": 250,
    "max_movement": 0.35,
    "min_landmark_span_px": 10,
    "min_axis_sine": 0.5,
    "max_frontal_parallax": 0.12,
    "max_return_shift": 0.08,
    "min_turn_shift": 0.15,
    "max_step_share": 0.75,
    "peak_tolerance": 0.03,
    "min_key_frame_similarity": 0.363,
}

NOW = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
TOY = ("toy_model", "toy_det")
DIST = ("dist_model", "toy_det")


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


ANA_FACE = unit(1, 0, 0, 0)
BRUNO_FACE = unit(0, 1, 0, 0)
MINISTER_FACE = unit(0, 0, 1, 0)
STRANGER_FACE = unit(0, 0, 0, 1)

USERS = (
    EnrolledUser("ana", Level.GENERAL, {TOY: (ANA_FACE,), DIST: (ANA_FACE,)}),
    EnrolledUser("bruno", Level.DIRECTOR, {TOY: (BRUNO_FACE,)}),
    EnrolledUser("minister", Level.MINISTER, {TOY: (MINISTER_FACE,)}),
)
GALLERY = InMemoryGallery(USERS)

THRESHOLDS = ThresholdsConfig.model_validate(
    {
        "schema_version": 1,
        "version": "t.1",
        "techniques": [
            {
                "model_id": "toy_model",
                "detector_id": "toy_det",
                "metric": "cosine_similarity",
                "direction": "higher_is_more_similar",
                "status": "provisional",
                "source": "test",
                "operating_points": {
                    "low": {"threshold": 0.80},
                    "mid": {"threshold": 0.90},
                    "high": {"threshold": 0.95},
                },
            },
            {
                "model_id": "dist_model",
                "detector_id": "toy_det",
                "metric": "euclidean_distance",
                "direction": "lower_is_more_similar",
                "status": "provisional",
                "source": "test",
                "operating_points": {"low": {"threshold": 0.5}},
            },
            {
                "model_id": "raw_model",
                "detector_id": "toy_det",
                "metric": "cosine_similarity",
                "direction": "higher_is_more_similar",
                "status": "uncalibrated",
                "source": "test",
            },
        ],
    }
)

POLICY = PolicyConfig.model_validate(
    {
        "schema_version": 1,
        "version": "p.1",
        "evidence": {"max_age_s": 5, "max_future_skew_s": 1},
        "quality": {
            "min_sharpness": 30,
            "min_brightness": 40,
            "max_brightness": 220,
            "min_contrast": 10,
            "min_face_px": 80,
            "max_abs_yaw_deg": 30,
            "max_abs_pitch_deg": 25,
            "max_abs_roll_deg": 20,
            "require_pose": True,
        },
        "liveness": LIVENESS,
        "levels": {
            "general": {"operating_point": "low", "min_margin": 0.02, "liveness": "optional"},
            "director": {"operating_point": "mid", "min_margin": 0.05, "liveness": "required"},
            "minister": {"operating_point": "high", "min_margin": 0.05, "liveness": "required"},
        },
        "lockout": {
            "max_failures": 3,
            "window_s": 300,
            "base_lockout_s": 30,
            "backoff_factor": 2,
            "max_lockout_s": 3600,
            "anonymous_max_failures": 5,
            "max_unanswered_challenges": 2,
        },
    }
)

# The toy policy as it ships: nobody has calibrated the challenge.
UNCALIBRATED = PolicyConfig.model_validate(
    {**POLICY.model_dump(mode="json"), "liveness": {**LIVENESS, "status": "uncalibrated"}}
)
_LEVELS = POLICY.model_dump(mode="json")["levels"]
# A calibrated challenge under the shipped requirements: levels 2 and 3 ask for the second
# factor that does not exist.
SECOND_FACTOR = PolicyConfig.model_validate(
    {
        **POLICY.model_dump(mode="json"),
        "levels": {
            **_LEVELS,
            **{
                level: {**_LEVELS[level], "liveness": "required_with_second_factor"}
                for level in ("director", "minister")
            },
        },
    }
)


def evidence(
    face: np.ndarray | None = ANA_FACE, **overrides: object
) -> evidence_pb2.VisionEvidence:
    message = evidence_pb2.VisionEvidence(
        frame_id="frame-1",
        station_id="door-1",
        face_count=1,
        model_id="toy_model",
        model_version="1",
        detector_id="toy_det",
        quality=evidence_pb2.QualityMetrics(
            sharpness=120, brightness=120, contrast=40, face_size_px=140,
            yaw_deg=0, pitch_deg=0, roll_deg=0,
        ),
        # Self-reported: it never establishes liveness, at any level.
        liveness_method=evidence_pb2.LIVENESS_METHOD_BLINK,
        liveness_score=0.95,
    )  # fmt: skip
    message.captured_at.FromDatetime(NOW - timedelta(seconds=1))
    if face is not None:
        message.embedding.extend(face.tolist())
    for name, value in overrides.items():
        if name == "quality":
            message.quality.CopyFrom(value)  # type: ignore[arg-type]
        else:
            setattr(message, name, value)
    return message


def request(
    level: int = Level.GENERAL,
    ev: evidence_pb2.VisionEvidence | None = None,
    *,
    claim: str | None = None,
    station: str = "door-1",
) -> auth_pb2.AuthRequest:
    message = auth_pb2.AuthRequest(
        request_id="req-1",
        station_id=station,
        requested_level=auth_pb2.AccessLevel.ValueType(level),
    )
    message.evidence.CopyFrom(ev if ev is not None else evidence())
    if claim is not None:
        message.claimed_user_id = claim
    return message


def engine(
    clock: Callable[[], datetime] = lambda: NOW, policy: PolicyConfig = POLICY, **kwargs: object
) -> PolicyEngine:
    return PolicyEngine(policy, THRESHOLDS, clock=clock, **kwargs)  # type: ignore[arg-type]

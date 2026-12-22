"""Access control around the pure policy: evidence in, an audited decision out.

    issue a challenge, if one is due ─► acquire evidence
      ─► BEGIN IMMEDIATE ─► load lockouts ─► decide
      ─► append the audit record ─► save lockouts ─► COMMIT ─► decision

A liveness challenge gets an audit record of its own, committed before anyone sees it,
so an attempt given up halfway still shows that it was issued. The same transaction
counts it as unanswered, until its attempt is decided.

The decision, its audit record and the new lockout state are committed as one
transaction before the decision is returned. If anything in that transaction
fails, the attempt is denied (``INTERNAL_ERROR``): a grant without an audit
record is never returned (T17 in docs/threat-model.md).

Enrolment writes the templates and its own audit record in one transaction
too. Audit records never contain templates.
"""

import json
import logging
import sqlite3
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

from vaultgate.audit import AuditLog
from vaultgate.canonical import canonical_json
from vaultgate.database import transaction
from vaultgate.errors import AcquisitionError, UnansweredChallengesError
from vaultgate.issuing import draw
from vaultgate.pipeline.acquisition import FrameSource
from vaultgate.pipeline.pipeline import FaceAnalysis, FacePipeline, to_evidence
from vaultgate.pipeline.types import Embedding
from vaultgate.policy.config import Level, QualityPolicy
from vaultgate.policy.decision import Reason
from vaultgate.policy.engine import PolicyEngine, quality_problem
from vaultgate.policy.gallery import TechniqueKey
from vaultgate.policy.lockout import LockoutEntry, LockoutKey, Lockouts
from vaultgate.v1 import auth_pb2, evidence_pb2
from vaultgate.vault import TemplateVault
from vaultgate.vision_service.errors import StaleEvidenceError, VisionServiceError

log = logging.getLogger(__name__)

# Captures evidence at a station; with a challenge, tells the person and records the answer.
type Acquire = Callable[[str, evidence_pb2.LivenessChallenge | None], evidence_pb2.VisionEvidence]


class AccessController:
    def __init__(self, db: sqlite3.Connection, engine: PolicyEngine, vault: TemplateVault) -> None:
        self.db = db
        self._engine = engine
        self._vault = vault
        self._audit = AuditLog(db)

    def enrol(
        self,
        user_id: str,
        clearance: Level,
        technique: TechniqueKey,
        templates: Sequence[Embedding],
        *,
        now: datetime,
    ) -> int:
        """Store the templates and audit the enrolment; return the audit sequence number."""
        model_id, detector_id = technique
        with transaction(self.db):
            self._vault.enrol(user_id, clearance, technique, templates)
            return self._audit.append(
                {
                    "kind": "enrolment",
                    "user_id": user_id,
                    "clearance": int(clearance),
                    "model_id": model_id,
                    "detector_id": detector_id,
                    "templates": len(templates),
                    "at": now.isoformat(),
                }
            )

    def attempt(
        self, station_id: str, level: Level, claim: str | None, acquire: Acquire
    ) -> auth_pb2.AuthDecision:
        """Run one access attempt at ``station_id``; the result is always audited or denied."""
        request = auth_pb2.AuthRequest(
            request_id=uuid.uuid4().hex,
            station_id=station_id,
            requested_level=auth_pb2.AccessLevel.ValueType(level),
        )
        if claim is not None:
            request.claimed_user_id = claim
        refusal = self._capture(request, acquire)
        try:
            with transaction(self.db):
                lockouts = load_lockouts(self.db)
                if refusal is None:
                    decision, lockouts = self._engine.decide(request, self._vault, lockouts)
                else:
                    decision, lockouts = self._engine.refuse(request, lockouts, *refusal)
                audit_id = self._audit.append({"kind": "decision", **decision.to_record()})
                save_lockouts(self.db, lockouts)
        except Exception:  # T17: without an audit record there is no access
            log.exception("attempt not recorded; denied", extra={"request_id": request.request_id})
            return auth_pb2.AuthDecision(
                granted=False,
                reason=auth_pb2.DECISION_REASON_INTERNAL_ERROR,
                request_id=request.request_id,
            )
        return decision.to_proto(audit_id=str(audit_id))

    def _capture(
        self, request: auth_pb2.AuthRequest, acquire: Acquire
    ) -> tuple[Reason, str] | None:
        """Fill in the challenge, if one is due, and the evidence; or say why there is none."""
        try:
            self._issue_challenge(request)
        except UnansweredChallengesError as exc:
            return Reason.LOCKED_OUT, str(exc)
        except Exception as exc:  # fail closed: a challenge nobody recorded is not shown
            log.exception("challenge not issued", extra={"request_id": request.request_id})
            return Reason.INTERNAL_ERROR, f"challenge not issued: {type(exc).__name__}"
        challenge = request.issued_challenge if request.HasField("issued_challenge") else None
        try:
            request.evidence.CopyFrom(acquire(request.station_id, challenge))
        except StaleEvidenceError as exc:
            return Reason.STALE_EVIDENCE, str(exc)
        except VisionServiceError as exc:
            return Reason.VISION_UNAVAILABLE, str(exc)
        except Exception as exc:  # noqa: BLE001 - fail closed: no evidence, no access
            return Reason.INTERNAL_ERROR, f"capture failed: {type(exc).__name__}"
        return None

    def _issue_challenge(self, request: auth_pb2.AuthRequest) -> None:
        """Draw and audit a challenge, then set it in ``request``, if the policy wants one."""
        with transaction(self.db):
            due = self._engine.challenge_due(request, load_lockouts(self.db))
            if due is None:
                return
            order, lockouts = due
            challenge = draw(order)
            self._audit.append(
                {
                    "kind": "challenge",
                    "request_id": request.request_id,
                    "station_id": request.station_id,
                    "requested_level": request.requested_level,
                    "claimed_user_id": request.claimed_user_id or None,
                    "turns": [
                        evidence_pb2.HeadTurn.Name(turn).removeprefix("HEAD_TURN_")
                        for turn in challenge.turns
                    ],
                    "max_duration_ms": challenge.max_duration_ms,
                    "issued_at": order.issued_at.isoformat(),
                    "policy_version": self._engine.policy_version,
                }
            )
            save_lockouts(self.db, lockouts)
        request.issued_challenge.CopyFrom(challenge)
        request.challenge_issued_at.FromDatetime(order.issued_at)


# --- lockout state at rest ----------------------------------------------------------------


def load_lockouts(db: sqlite3.Connection) -> Lockouts:
    entries: dict[LockoutKey, LockoutEntry] = {}
    for station_id, user_id, state in db.execute("SELECT station_id, user_id, state FROM lockouts"):
        data = json.loads(state)
        until = data["locked_until"]
        entries[LockoutKey(station_id, user_id)] = LockoutEntry(
            failures=tuple(datetime.fromisoformat(t) for t in data["failures"]),
            strikes=int(data["strikes"]),
            locked_until=None if until is None else datetime.fromisoformat(until),
            # Absent in states written before challenges were counted.
            unanswered=tuple(datetime.fromisoformat(t) for t in data.get("unanswered", ())),
        )
    return Lockouts(MappingProxyType(entries))


def save_lockouts(db: sqlite3.Connection, lockouts: Lockouts) -> None:
    db.execute("DELETE FROM lockouts")
    db.executemany(
        "INSERT INTO lockouts (station_id, user_id, state) VALUES (?, ?, ?)",
        [
            (
                key.station_id,
                key.user_id,
                canonical_json(
                    {
                        "failures": [t.isoformat() for t in entry.failures],
                        "strikes": entry.strikes,
                        "locked_until": entry.locked_until and entry.locked_until.isoformat(),
                        "unanswered": [t.isoformat() for t in entry.unanswered],
                    }
                ).decode("utf-8"),
            )
            for key, entry in lockouts.entries.items()
        ],
    )


# --- capturing enrolment templates -------------------------------------------------------


@dataclass(frozen=True)
class Capture:
    templates: tuple[Embedding, ...]
    # Why each unusable frame was skipped, and why capture stopped early.
    rejected: tuple[str, ...]


def capture_templates(
    frames: FrameSource,
    pipeline: FacePipeline,
    gate: QualityPolicy,
    *,
    samples: int,
    max_frames: int,
) -> Capture:
    """Read frames until ``samples`` show exactly one face that passes the quality gate."""
    templates: list[Embedding] = []
    rejected: list[str] = []
    for _ in range(max_frames):
        if len(templates) >= samples:
            break
        try:
            frame = frames.read()
        except AcquisitionError as exc:
            rejected.append(str(exc))
            break
        analysis = pipeline.analyze(frame)
        problem = _enrolment_problem(analysis, gate)
        if problem is not None:
            rejected.append(f"{frame.source}: {problem}")
        elif analysis.embedding is not None:
            templates.append(analysis.embedding)
    return Capture(tuple(templates), tuple(rejected))


def _enrolment_problem(analysis: FaceAnalysis, gate: QualityPolicy) -> str | None:
    if analysis.face_count == 0:
        return "no face"
    if analysis.face_count > 1:
        return f"{analysis.face_count} faces"
    return quality_problem(to_evidence(analysis).quality, gate)

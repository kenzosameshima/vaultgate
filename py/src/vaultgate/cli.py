"""The ``vaultgate`` command line: set up the vault, enrol, authenticate, administer, audit.

    vaultgate init
    vaultgate enrol USER --clearance general [--images DIR] [--samples 3]
    vaultgate authenticate --station door-1 --level general [--claim USER] [--language pt]
    vaultgate remove USER [--yes]
    vaultgate unlock --station door-1 (--claim USER | --anonymous)
    vaultgate audit verify

Enrolment runs the reference pipeline in this process, on a directory of
images or on the camera configured in the pipeline file. Authentication asks
the vision service for evidence over gRPC (start it with
``python -m vaultgate.vision_service``), so the decision never trusts the
perception side. When the policy asks for a liveness challenge, the head turns to make
are printed to standard error before the capture starts; standard output keeps its one
line with the answer.

``remove`` erases a user and every template, after the user id is typed at a
prompt or with ``--yes``. ``unlock`` clears the failures of exactly one key: a
claimed user at a station, or that station's unclaimed attempts. Neither asks
who is running it: access to the database file is the only control.

Exit status: 0 on success (access granted, audit chain intact); 1 when access
is denied, enrolment found too few usable faces, a removal was not confirmed or
the audit chain is broken; 2 on usage or configuration errors, an unknown user
to remove or nothing to unlock.
"""

import argparse
import re
import sqlite3
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from vaultgate.access import AccessController, capture_templates
from vaultgate.admin import remove_user, unlock
from vaultgate.audit import AuditLog
from vaultgate.database import connect
from vaultgate.errors import VaultError, VaultGateError
from vaultgate.identifiers import STATION_ID_RE, USER_ID_RE
from vaultgate.issuing import LANGUAGES, prompt
from vaultgate.log import configure_logging
from vaultgate.model_store import ModelStore, load_manifest
from vaultgate.pipeline.acquisition import DirectorySource
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.factory import build_frame_source, build_pipeline, check_calibration
from vaultgate.pipeline.thresholds import load_thresholds
from vaultgate.policy.config import Level, PolicyConfig, load_policy
from vaultgate.policy.engine import PolicyEngine
from vaultgate.v1 import auth_pb2, evidence_pb2
from vaultgate.vault import TemplateVault, create_key, load_key
from vaultgate.vision_service import LoopbackRequiredError, VisionClient

# Frames read per wanted template before enrolment gives up.
FRAMES_PER_SAMPLE = 10
LEVELS = [level.key for level in Level]


def _matching(pattern: re.Pattern[str], what: str) -> Callable[[str], str]:
    def parse(value: str) -> str:
        if pattern.fullmatch(value) is None:
            raise argparse.ArgumentTypeError(f"invalid {what} {value!r}")
        return value

    return parse


def _open_db(args: argparse.Namespace) -> sqlite3.Connection:
    if not args.db.is_file():
        raise VaultError(f"no database at {args.db}; run `vaultgate init`")
    return connect(args.db)


def _controller(
    args: argparse.Namespace, db: sqlite3.Connection, policy: PolicyConfig
) -> AccessController:
    thresholds = load_thresholds(args.thresholds)
    engine = PolicyEngine(policy, thresholds, clock=lambda: datetime.now(UTC))
    return AccessController(db, engine, TemplateVault(db, load_key(args.key)))


# --- commands -------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    if args.key.exists():
        load_key(args.key)  # refuse a malformed key now rather than at the door
        print(f"kept the existing template key {args.key}")
    else:
        create_key(args.key)
        print(f"created the template key {args.key}; back it up: templates need it")
    connect(args.db).close()
    print(f"database ready at {args.db}")
    return 0


def cmd_enrol(args: argparse.Namespace) -> int:
    clearance = Level[args.clearance.upper()]
    policy = load_policy(args.policy)
    with closing(_open_db(args)) as db:
        access = _controller(args, db, policy)
        config = load_pipeline_config(args.config)
        pipeline = build_pipeline(config, ModelStore(load_manifest(args.models), args.models_dir))
        check_calibration(pipeline, load_thresholds(args.thresholds))
        frames = (
            DirectorySource(args.images) if args.images else build_frame_source(config.acquisition)
        )
        try:
            capture = capture_templates(
                frames,
                pipeline,
                policy.quality,
                samples=args.samples,
                max_frames=args.samples * FRAMES_PER_SAMPLE,
            )
        finally:
            frames.close()
        for reason in capture.rejected:
            print(f"skipped {reason}", file=sys.stderr)
        if len(capture.templates) < args.samples:
            print(
                f"error: {len(capture.templates)} of {args.samples} usable faces; nothing enrolled",
                file=sys.stderr,
            )
            return 1
        technique = (pipeline.model_id, pipeline.detector_id)
        seq = access.enrol(
            args.user, clearance, technique, capture.templates, now=datetime.now(UTC)
        )
    print(
        f"enrolled {args.user} ({clearance.key}) with {len(capture.templates)} templates of "
        f"{pipeline.model_id} with {pipeline.detector_id}; audit record {seq}"
    )
    return 0


def cmd_authenticate(args: argparse.Namespace) -> int:
    level = Level[args.level.upper()]
    with (
        closing(_open_db(args)) as db,
        VisionClient(args.vision, timeout=args.timeout) as client,
    ):

        def acquire(
            station: str, challenge: evidence_pb2.LivenessChallenge | None
        ) -> evidence_pb2.VisionEvidence:
            if challenge is not None:
                print(prompt(challenge, args.language), file=sys.stderr, flush=True)
            return client.acquire(station, challenge)

        access = _controller(args, db, load_policy(args.policy))
        decision = access.attempt(args.station, level, args.claim, acquire)
    audit = f"audit record {decision.audit_id}" if decision.audit_id else "not recorded"
    if decision.granted:
        clearance = Level(decision.effective_level).key
        print(f"GRANTED {decision.matched_user_id} ({clearance}); {audit}")
        return 0
    reason = auth_pb2.DecisionReason.Name(decision.reason).removeprefix("DECISION_REASON_")
    print(f"DENIED {reason}; {audit}")
    return 1


def cmd_remove(args: argparse.Namespace) -> int:
    with closing(_open_db(args)) as db:
        if not args.yes and not _confirmed(args.user):
            print(f"not confirmed; nothing removed for {args.user}", file=sys.stderr)
            return 1
        removal = remove_user(db, args.user, now=datetime.now(UTC))
    print(f"removed {args.user} and {removal.templates} templates; audit record {removal.audit_id}")
    return 0


def _confirmed(user_id: str) -> bool:
    if not sys.stdin.isatty():
        raise VaultGateError("removal needs confirmation: pass --yes when not at a terminal")
    print(f"This erases {user_id} and every template; it cannot be undone.")
    try:
        return input("Type the user id to confirm: ").strip() == user_id
    except EOFError:
        return False


def cmd_unlock(args: argparse.Namespace) -> int:
    with closing(_open_db(args)) as db:
        seq = unlock(db, args.station, args.claim, now=datetime.now(UTC))
    print(f"unlocked {args.claim or 'unclaimed attempts'} at {args.station}; audit record {seq}")
    return 0


def cmd_audit_verify(args: argparse.Namespace) -> int:
    with closing(_open_db(args)) as db:
        result = AuditLog(db).verify()
    if result.intact:
        print(f"audit chain intact: {result.records} records")
        return 0
    print(
        f"audit chain broken at record {result.broken_at}: {result.problem} "
        f"({result.records} earlier records are intact)"
    )
    return 1


# --- command line -----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaultgate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--db", type=Path, default=Path("data/db/vaultgate.db"))
    parser.add_argument("--key", type=Path, default=Path("data/keys/templates.key"))
    parser.add_argument("--policy", type=Path, default=Path("config/policy.yaml"))
    parser.add_argument("--thresholds", type=Path, default=Path("config/thresholds.yaml"))
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    user_id = _matching(USER_ID_RE, "user id")
    station_id = _matching(STATION_ID_RE, "station id")

    init = commands.add_parser("init", help="create the template key and the database")
    init.set_defaults(func=cmd_init)

    enrol = commands.add_parser("enrol", help="capture and store a user's face templates")
    enrol.set_defaults(func=cmd_enrol)
    enrol.add_argument("user", type=user_id)
    enrol.add_argument("--clearance", required=True, choices=LEVELS)
    enrol.add_argument("--images", type=Path, help="folder of images (default: the camera)")
    enrol.add_argument("--samples", type=int, default=3, choices=range(1, 11), metavar="1-10")
    enrol.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    enrol.add_argument("--models", type=Path, default=Path("config/models.yaml"))
    enrol.add_argument("--models-dir", type=Path, default=Path("data/models"))

    auth = commands.add_parser("authenticate", help="run one access attempt at a station")
    auth.set_defaults(func=cmd_authenticate)
    auth.add_argument("--station", required=True, type=station_id)
    auth.add_argument("--level", required=True, choices=LEVELS)
    auth.add_argument("--claim", type=user_id, help="claimed identity (required at minister)")
    auth.add_argument("--vision", default="127.0.0.1:50051", help="vision service address")
    auth.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="vision deadline in seconds; a liveness challenge adds its own duration",
    )
    auth.add_argument(
        "--language",
        choices=LANGUAGES,
        default="en",
        help="language of the liveness instructions",
    )

    remove = commands.add_parser("remove", help="erase a user and all their templates")
    remove.set_defaults(func=cmd_remove)
    remove.add_argument("user", type=user_id)
    remove.add_argument("--yes", action="store_true", help="do not ask for confirmation")

    lift = commands.add_parser("unlock", help="clear one lockout at one station")
    lift.set_defaults(func=cmd_unlock)
    lift.add_argument("--station", required=True, type=station_id)
    key = lift.add_mutually_exclusive_group(required=True)
    key.add_argument("--claim", type=user_id, help="the claimed user to unlock")
    key.add_argument("--anonymous", action="store_true", help="unlock unclaimed attempts")

    audit = commands.add_parser("audit", help="inspect the audit log")
    audit_commands = audit.add_subparsers(dest="audit_command", required=True, metavar="command")
    verify = audit_commands.add_parser("verify", help="check the hash chain")
    verify.set_defaults(func=cmd_audit_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("WARNING", "text")
    try:
        code: int = args.func(args)
    except (VaultGateError, LoopbackRequiredError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())

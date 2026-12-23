"""Record consenting people and attacks on the liveness check, and analyse the captures.

Follow docs/liveness-calibration.md. Run from the repository root with
``uv run python -m vaultgate.evaluation.calibration``, next to a running vision service.
Captures stay under data/calibration/. Images, video and embeddings are never written, and
nothing here changes the policy.
"""

import argparse
import sys
from contextlib import closing
from pathlib import Path
from typing import get_args

from vaultgate.errors import VaultGateError
from vaultgate.evaluation.calibration import camera_check, session, store
from vaultgate.evaluation.calibration.analysis import analyse
from vaultgate.evaluation.calibration.consent import YES
from vaultgate.evaluation.calibration.report import render
from vaultgate.evaluation.calibration.store import Kind, Label, Store, StoreError
from vaultgate.policy.config import load_policy
from vaultgate.vision_service import VisionClient
from vaultgate.vision_service.errors import VisionServiceError

ADDRESS = "127.0.0.1:50051"
# Time for the last frame and the embeddings, on top of the capture.
TIMEOUT_S = 10
LOST_CODE = "Keep the code: without it your captures cannot be found, not even to erase them."


def connect(address: str) -> VisionClient:
    return VisionClient(address, timeout=TIMEOUT_S)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        status: int = args.run(args)
    except (VaultGateError, VisionServiceError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nstopped: the capture under way was not stored", file=sys.stderr)
        return 1
    return status


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="vaultgate.evaluation.calibration", description=__doc__)
    root.add_argument("--store", type=Path, default=Path("data/calibration"))
    root.add_argument("--policy", type=Path, default=Path("config/policy.yaml"))
    commands = root.add_subparsers(required=True, metavar="command")

    check = commands.add_parser("check", help="measure the pace of the camera; nobody in view")
    check.add_argument("--camera", required=True, help="its model, as it will be reported")
    _service(check)
    check.add_argument("--captures", type=_positive, default=3)
    check.add_argument("--seconds", type=_positive, default=5, help="length of each capture")
    check.add_argument(
        "--simulated", action="store_true", help="no camera: label everything as simulated"
    )
    check.set_defaults(run=_check)

    join = commands.add_parser("join", help="show the consent text and file a participant")
    _language(join)
    join.set_defaults(run=_join)

    photos = commands.add_parser("photos", help="ask a participant for photos to attack with")
    photos.add_argument("code")
    _language(photos)
    photos.set_defaults(run=_photos)

    record = commands.add_parser("record", help="record captures of one kind, one at a time")
    record.add_argument("code", help="who performs it, or whom the photo or video shows")
    record.add_argument("kind", choices=[str(kind) for kind in Kind])
    record.add_argument("--performer", help=f"who turns their head, for {Kind.PERSON_AFTER_PHOTO}")
    record.add_argument("--distance", choices=get_args(store.Distance.__value__), required=True)
    record.add_argument("--light", choices=get_args(store.Light.__value__), required=True)
    record.add_argument("--glasses", choices=get_args(store.Glasses.__value__), required=True)
    record.add_argument("--captures", type=_positive, default=1)
    _service(record)
    _language(record)
    record.set_defaults(run=_record)

    discard = commands.add_parser("discard", help="drop what was measured in a failed capture")
    discard.add_argument("number", type=_positive)
    discard.add_argument("reason", choices=get_args(store.DiscardReason.__value__))
    discard.set_defaults(run=_discard)

    erase = commands.add_parser("erase", help="delete everything about a participant")
    who = erase.add_mutually_exclusive_group(required=True)
    who.add_argument("code", nargs="?")
    who.add_argument("--expired", action="store_true", help="who agreed too long ago")
    who.add_argument("--all", action="store_true", help="everybody, once the study is over")
    erase.set_defaults(run=_erase)

    analysis = commands.add_parser("analyse", help="write report.md in the store: totals only")
    analysis.add_argument("--camera")
    analysis.add_argument("--service", choices=get_args(store.Service.__value__))
    analysis.set_defaults(run=_analyse)
    return root


def _service(command: argparse.ArgumentParser) -> None:
    services = get_args(store.Service.__value__)
    command.add_argument(
        "--service", choices=services, required=True, help="which one is listening"
    )
    command.add_argument("--address", default=ADDRESS)


def _language(command: argparse.ArgumentParser) -> None:
    command.add_argument("--language", choices=tuple(YES), default="en")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _check(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    print("Recording without anybody: keep people out of view.")
    with closing(connect(args.address)) as client:
        setup = camera_check.setup_of(client, args.camera, args.service)
        check = camera_check.measure(
            client, policy, setup, captures=args.captures, duration_ms=1000 * args.seconds
        )
    kept = Store.create(args.store, simulated=args.simulated)
    kept.save_check(check)
    print(camera_check.render(kept.checks(), policy.liveness, simulated=kept.simulated))
    return 0


def _join(args: argparse.Namespace) -> int:
    person = session.enrol(Store.open(args.store), args.language, input, print)
    if person is None:
        print("No consent: nothing was stored.")
        return 1
    print(f"\nYour code: {person.code} (group: {person.group})\n{LOST_CODE}")
    return 0


def _photos(args: argparse.Namespace) -> int:
    if not session.request_photos(Store.open(args.store), args.code, args.language, input, print):
        print("No consent: take no photo of this person.")
        return 1
    print("Agreed. Destroy the prints and the files as soon as the attacks are recorded.")
    return 0


def _record(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    kept = Store.open(args.store)
    label = Label(
        kind=args.kind,
        participant=args.code,
        performer=args.performer,
        distance=args.distance,
        light=args.light,
        glasses=args.glasses,
    )
    kept.require_consent(label)
    checked = next((c.setup for c in kept.checks() if c.setup.service == args.service), None)
    if checked is None:
        raise StoreError("run the camera check first, with this camera and this service")
    if kept.simulated:
        print("SIMULATED: this store holds no capture of a person.")
    with closing(connect(args.address)) as client:
        setup = camera_check.setup_of(client, checked.camera, args.service)
        for n in range(1, args.captures + 1):
            input("\n" + session.ready(n, args.captures, args.language))
            session.record(client, kept, policy, label, setup, say=print, language=args.language)
    return 0


def _discard(args: argparse.Namespace) -> int:
    Store.open(args.store).discard(args.number, args.reason)
    print(f"Capture {args.number}: measurements deleted, counted as {args.reason}.")
    return 0


def _erase(args: argparse.Namespace) -> int:
    kept = Store.open(args.store)
    codes = [args.code] if args.code else kept.expired()
    if args.all:
        codes = [person.code for person in kept.participants()]
    captures = sum(kept.erase(code) for code in codes)
    print(f"Erased {len(codes)} participants and {captures} captures, and the last report.")
    print("Destroy the prints, photos and videos that show them, if any is left.")
    return 0


def _analyse(args: argparse.Namespace) -> int:
    kept = Store.open(args.store)
    found = analyse(kept, load_policy(args.policy), camera=args.camera, service=args.service)
    report = render(found)
    kept.report_path.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    print(f"Written to {kept.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

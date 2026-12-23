"""The camera check and the recording of captures, against a scripted service."""

import json
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from google.protobuf.timestamp_pb2 import Timestamp

from calibration_fixtures import SETUP, SHIPPED, START, TIMING, ScriptedClient, join, performed
from calibration_fixtures import store_at as plain_store
from vaultgate.evaluation.calibration.camera_check import measure, render
from vaultgate.evaluation.calibration.consent import PHOTOS, text
from vaultgate.evaluation.calibration.replay import measuring, replayed_problem
from vaultgate.evaluation.calibration.session import enrol, record, request_photos
from vaultgate.evaluation.calibration.store import (
    Check,
    ConsentMissingError,
    Kind,
    Label,
    Store,
    StoreError,
)
from vaultgate.evaluation.liveness.simulation import EPOCH
from vaultgate.issuing import prompt
from vaultgate.v1 import evidence_pb2

Challenge = evidence_pb2.LivenessChallenge
Evidence = evidence_pb2.VisionEvidence


def store_at(root: Path) -> Store:
    store = plain_store(root)
    store.save_check(TIMING)
    return store


def content(store: Store) -> dict[str, bytes]:
    files = (p for p in store.root.rglob("*") if p.is_file())
    return {p.relative_to(store.root).as_posix(): p.read_bytes() for p in files}


def answers(*typed: str) -> Callable[[str], str]:
    left: Iterator[str] = iter(typed)

    def ask(_: str) -> str:
        try:
            return next(left)
        except StopIteration:
            raise EOFError from None

    return ask


def genuine(challenge: Challenge) -> Evidence:
    """A performance, moved to the time of the session, with embeddings as long as real ones."""
    evidence = performed("angle_deg", challenge, 1, 30)
    later = START + timedelta(milliseconds=20) - EPOCH
    for stamp in (evidence.captured_at, evidence.liveness_trace.started_at):
        shift(stamp, later)
    embedding = np.random.default_rng(5).normal(size=128)
    embedding /= np.linalg.norm(embedding)
    for frame in evidence.liveness_trace.frames:
        if frame.embedding:
            frame.embedding[:] = embedding.tolist()
    evidence.embedding[:] = embedding.tolist()
    evidence.model_id, evidence.model_version = SETUP.model_id, SETUP.model_version
    evidence.quality.sharpness = 120
    return evidence


def shift(stamp: Timestamp, by: timedelta) -> None:
    stamp.FromDatetime(stamp.ToDatetime() + by)


def label(participant: str, kind: Kind = Kind.GENUINE) -> Label:
    return Label(kind=kind, participant=participant, distance="normal", light="even",
                 glasses="none")  # fmt: skip


def run(client: ScriptedClient, store: Store, what: Label, said: list[str]) -> int:
    return record(client, store, SHIPPED, what, SETUP, say=said.append, clock=lambda: START)


# --- consent ----------------------------------------------------------------------------


@pytest.mark.parametrize("typed", [(), ("",), ("no",), ("y",), ("sim",), ("yes, but",)])
def test_nothing_is_kept_of_someone_who_does_not_say_yes(
    tmp_path: Path, typed: tuple[str, ...]
) -> None:
    store = store_at(tmp_path)
    before = content(store)
    assert enrol(store, "en", answers(*typed), lambda _: None, clock=lambda: START) is None
    assert content(store) == before


@pytest.mark.parametrize(("language", "typed"), [("en", "yes"), ("pt", " SIM ")])
def test_the_whole_text_is_shown_before_the_question(
    tmp_path: Path, language: str, typed: str
) -> None:
    said: list[str] = []

    def ask(question: str) -> str:
        assert text("captures", language) in said  # type: ignore[arg-type]
        assert question
        return typed

    person = enrol(store_at(tmp_path), language, ask, said.append, clock=lambda: START)  # type: ignore[arg-type]
    assert person is not None
    assert [c.text for c in person.consents] == [f"captures-1-{language}"]


@pytest.mark.parametrize("kind", list(Kind))
def test_without_consent_the_camera_is_not_even_asked(tmp_path: Path, kind: Kind) -> None:
    store = store_at(tmp_path)
    client = ScriptedClient(genuine)
    before = content(store)
    with pytest.raises(ConsentMissingError):
        run(client, store, label("abcdefgh", kind), [])
    assert client.asked == []
    assert content(store) == before


def test_photos_need_a_consent_of_their_own(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store)
    client = ScriptedClient(genuine)
    assert not request_photos(store, person.code, "en", answers("no"), lambda _: None)
    with pytest.raises(ConsentMissingError):
        run(client, store, label(person.code, Kind.FLAT_PRINT), [])
    assert client.asked == []
    said: list[str] = []
    ask = answers("yes")
    assert request_photos(store, person.code, "en", ask, said.append, clock=lambda: START)
    assert text(PHOTOS, "en") in said
    assert run(client, store, label(person.code, Kind.FLAT_PRINT), []) == 1


# --- recording --------------------------------------------------------------------------


def test_a_capture_is_asked_for_as_the_core_does_and_stored(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store)
    client = ScriptedClient(genuine)
    said: list[str] = []
    for _ in range(12):
        run(client, store, label(person.code), said)
    asked = client.asked
    assert all(len(c.turns) == SHIPPED.liveness.challenge_turns for c in asked)
    assert all(c.max_duration_ms == SHIPPED.liveness.max_duration_ms for c in asked)
    assert len({tuple(c.turns) for c in asked}) > 1  # drawn each time
    assert [line for line in said if line in {prompt(c) for c in asked}] == [
        prompt(c) for c in asked
    ]
    captures = store.captures()
    assert len(captures) == 12
    gate = measuring(SHIPPED.liveness)
    for capture in captures:
        assert capture.setup == SETUP
        assert capture.policy_version == SHIPPED.version
        assert capture.quality is not None
        assert capture.quality.sharpness == 120
        assert capture.trace is not None
        assert capture.trace.started_us == 20_000
        assert replayed_problem(capture.trace, gate, 1.0) is None


def test_the_turns_are_shown_in_the_language_of_the_person(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    client = ScriptedClient(genuine)
    said: list[str] = []
    what = label(join(store).code)
    record(client, store, SHIPPED, what, SETUP, say=said.append, clock=lambda: START, language="pt")
    assert said[0] == prompt(client.asked[0], "pt")


def test_no_embedding_reaches_a_file_or_the_screen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    store = store_at(tmp_path)
    client = ScriptedClient(genuine)
    said: list[str] = []
    with caplog.at_level(0):
        run(client, store, label(join(store).code), said)
    printed = "".join([*said, *capsys.readouterr(), caplog.text])
    everything = printed + "".join(data.decode() for data in content(store).values())
    values = genuine(client.asked[0]).embedding
    assert len(values) == 128
    assert not [v for v in values if f"{abs(v):.9f}"[1:] in everything]
    assert all(name.endswith(".json") for name in content(store))


def test_the_operator_is_not_told_the_verdict(tmp_path: Path) -> None:
    """Or captures would be repeated until they pass."""
    store = store_at(tmp_path)
    said: list[str] = []

    def still(challenge: Challenge) -> Evidence:
        evidence = genuine(challenge)
        del evidence.liveness_trace.frames[3:]
        return evidence

    run(ScriptedClient(still), store, label(join(store).code), said)
    assert "3 frames" in said[-1]
    assert "refus" not in said[-1]


def without_trace(evidence: Evidence) -> None:
    evidence.ClearField("liveness_trace")


def other_challenge(evidence: Evidence) -> None:
    evidence.liveness_trace.challenge.max_duration_ms += 1


def other_model(evidence: Evidence) -> None:
    evidence.model_version = "1"


@pytest.mark.parametrize("damage", [without_trace, other_challenge, other_model])
def test_an_answer_that_is_not_to_the_question_is_not_stored(
    tmp_path: Path, damage: Callable[[Evidence], None]
) -> None:
    store = store_at(tmp_path)
    person = join(store)

    def answer(challenge: Challenge) -> Evidence:
        evidence = genuine(challenge)
        damage(evidence)
        return evidence

    before = content(store)
    with pytest.raises(StoreError):
        run(ScriptedClient(answer), store, label(person.code), [])
    assert content(store) == before


def test_the_camera_check_comes_first(tmp_path: Path) -> None:
    store = plain_store(tmp_path)
    client = ScriptedClient(genuine)
    with pytest.raises(StoreError, match="camera check"):
        run(client, store, label(join(store).code), [])
    assert client.asked == []


# --- the camera check -------------------------------------------------------------------


def frames_at(gaps: Sequence[int]) -> Callable[[Challenge], Evidence]:
    def answer(challenge: Challenge) -> Evidence:
        evidence = Evidence()
        trace = evidence.liveness_trace
        trace.challenge.CopyFrom(challenge)
        offset = 0
        for gap in (0, *gaps):
            offset += gap
            trace.frames.add(offset_ms=offset)
        return evidence

    return answer


def checked(gaps: Sequence[int]) -> Check:
    client = ScriptedClient(frames_at(gaps))
    check = measure(client, SHIPPED, SETUP, captures=2, duration_ms=5000)
    assert [c.max_duration_ms for c in client.asked] == [5000, 5000]
    return check


def test_a_steady_camera_is_fast_enough() -> None:
    check = checked([66, 67] * 30)
    assert check.slowest_fps == pytest.approx(15.04, abs=0.01)
    assert (check.gaps, check.gaps_over_limit, check.old_frames) == (120, 0, 0)
    shown = render([check], SHIPPED.liveness, simulated=False)
    assert "reaches" in shown
    assert "SIMULATED" not in shown
    assert "SIMULATED" in render([check], SHIPPED.liveness, simulated=True)


def test_a_slow_camera_is_said_to_be_too_slow() -> None:
    check = checked([150] * 20 + [300])
    assert check.gaps_over_limit == 2
    assert check.longest_gap_ms == 300
    assert "does NOT reach" in render([check], SHIPPED.liveness, simulated=False)


def test_frames_left_in_the_queue_of_the_driver_are_noticed() -> None:
    check = checked([8, 9, 8, *[66] * 30])
    assert check.old_frames == 3
    assert "3 frames" in render([check], SHIPPED.liveness, simulated=False)
    assert checked([*[66] * 10, 8, *[66] * 30]).old_frames == 0


def test_two_services_are_shown_side_by_side() -> None:
    python = checked([66] * 30)
    cpp = python.model_copy(update={"setup": SETUP.model_copy(update={"service": "cpp"})})
    shown = render([cpp, python], SHIPPED.liveness, simulated=False)
    assert "cpp" in shown
    assert "python" in shown


def test_a_camera_check_keeps_only_times(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    saved = json.loads(content(store)["check-python.json"])
    assert set(saved) == {"schema_version", *Check.model_fields}
    with pytest.raises(StoreError, match="too few"):
        checked([66] * 3)

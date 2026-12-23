"""What a calibration session keeps, only after a yes, and how all of it goes away."""

import json
from datetime import timedelta
from pathlib import Path

import pytest

from calibration_fixtures import REPO, SETUP, SHIPPED, START, TIMING, join, performed, store_at
from vaultgate.evaluation.calibration.consent import RETENTION_DAYS
from vaultgate.evaluation.calibration.replay import reduce_evidence
from vaultgate.evaluation.calibration.store import (
    Capture,
    ConsentMissingError,
    Kind,
    Participant,
    Quality,
    Store,
    StoreError,
)
from vaultgate.evaluation.liveness import simulation
from vaultgate.evaluation.liveness.simulation import EPOCH, LEFT

ASKED = simulation.challenge([LEFT], 5000)


def capture_of(
    person: Participant, kind: Kind = Kind.GENUINE, performer: Participant | None = None
) -> Capture:
    return Capture(
        kind=kind,
        participant=person.code,
        performer=None if performer is None else performer.code,
        distance="normal",
        light="even",
        glasses="none",
        setup=SETUP,
        policy_version=SHIPPED.version,
        trace=reduce_evidence(performed("angle_deg", ASKED, 1, 30), EPOCH),
        quality=Quality(sharpness=1, brightness=1, contrast=1, face_size_px=1),
    )


def files(store: Store) -> list[str]:
    found = (p for p in store.root.rglob("*") if p.is_file())
    return sorted(p.relative_to(store.root).as_posix() for p in found)


def test_codes_are_random_and_say_nothing(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    people = [join(store) for _ in range(32)]
    assert len({p.code for p in people}) == 32
    assert all(len(p.code) == 8 and p.code.isalnum() for p in people)
    # Even groups, whatever the order in which people arrive.
    assert [p.group for p in people].count("limits") == 16


def test_only_the_consent_its_time_and_its_text_are_kept_of_a_person(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store)
    saved = json.loads((store.root / "participants" / f"{person.code}.json").read_text("utf-8"))
    assert saved == {
        "schema_version": 1,
        "code": person.code,
        "group": person.group,
        "consents": [{"text": "captures-1-en", "at": "2026-12-23T09:00:00Z"}],
    }


def test_a_capture_without_consent_is_not_stored(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person, photographed = join(store), join(store, photos=True)
    nobody = Participant(code="abcdefgh", group="limits", consents=[])
    before = files(store)
    for refused in (
        capture_of(nobody),
        capture_of(person, Kind.FLAT_PRINT),  # agreed to be captured, not to photos
        capture_of(photographed, Kind.PERSON_AFTER_PHOTO, performer=nobody),
    ):
        with pytest.raises(ConsentMissingError):
            store.add_capture(refused)
    assert files(store) == before


def test_consent_to_another_text_is_not_consent(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store)
    path = store.root / "participants" / f"{person.code}.json"
    path.write_text(path.read_text("utf-8").replace("captures-1-en", "captures-0-en"), "utf-8")
    with pytest.raises(ConsentMissingError, match="another version"):
        store.add_capture(capture_of(person))


def test_erasing_removes_everything_of_a_person_and_nothing_else(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store, photos=True, group="limits")
    other = join(store, photos=True, group="limits")
    store.save_check(TIMING)
    store.add_capture(capture_of(person))
    store.add_capture(capture_of(person, Kind.FLAT_PRINT))
    store.add_capture(capture_of(other, Kind.PERSON_AFTER_PHOTO, performer=person))
    store.add_capture(capture_of(person, Kind.PERSON_AFTER_PHOTO, performer=other))
    dropped = store.add_capture(capture_of(person))
    store.discard(dropped, "interrupted")
    kept = store.add_capture(capture_of(other))
    # Left behind by a crash, and figures computed with this person's captures.
    (store.root / "captures" / "0.json.tmp").write_text(f'{{"participant":"{person.code}"', "utf-8")
    store.report_path.write_text("figures", encoding="utf-8")

    assert store.erase(person.code) == 5
    assert files(store) == sorted(
        [f"captures/{kept}.json", "check-python.json", f"participants/{other.code}.json",
         "store.json"]
    )  # fmt: skip
    everything = b"".join(p.read_bytes() for p in store.root.rglob("*") if p.is_file())
    assert person.code.encode() not in everything
    with pytest.raises(StoreError, match="no participant"):
        store.erase(person.code)


def test_an_interrupted_erasure_can_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_at(tmp_path)
    person = join(store)
    store.add_capture(capture_of(person))
    real = Path.unlink

    def in_use(self: Path, missing_ok: bool = False) -> None:
        if self.parent.name == "captures":
            raise PermissionError(13, "in use")
        real(self, missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", in_use)
        with pytest.raises(PermissionError):
            store.erase(person.code)
    assert store.erase(person.code) == 1
    assert files(store) == ["store.json"]


def test_captures_are_not_used_past_the_time_people_were_told(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    person = join(store)
    store.add_capture(capture_of(person))
    today = Store.open(store.root, clock=lambda: START + timedelta(days=RETENTION_DAYS))
    assert today.expired() == []
    later = Store.open(store.root, clock=lambda: START + timedelta(days=RETENTION_DAYS, seconds=1))
    assert later.expired() == [person.code]
    with pytest.raises(StoreError, match="erase --expired"):
        later.captures()
    with pytest.raises(StoreError, match="erase --expired"):
        later.add_capture(capture_of(person))


def test_a_discarded_capture_leaves_only_that_it_was_discarded(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    number = store.add_capture(capture_of(join(store)))
    store.discard(number, "mislabelled")
    (capture,) = store.captures()
    assert (capture.discarded, capture.trace, capture.quality) == ("mislabelled", None, None)


@pytest.mark.parametrize("key", ["image", "embedding", "video", "name"])
def test_nothing_unforeseen_fits_in_a_stored_capture(tmp_path: Path, key: str) -> None:
    store = store_at(tmp_path)
    number = store.add_capture(capture_of(join(store)))
    path = store.root / "captures" / f"{number}.json"
    saved = json.loads(path.read_text("utf-8"))
    for target in (saved, saved["trace"], saved["trace"]["frames"][0]):
        target[key] = [0.1] * 128
        path.write_text(json.dumps(saved), "utf-8")
        with pytest.raises(StoreError, match=key):
            store.captures()
        del target[key]


def test_a_store_keeps_its_origin(tmp_path: Path) -> None:
    store = store_at(tmp_path, simulated=True)
    assert Store.open(store.root).simulated
    with pytest.raises(StoreError, match="simulated"):
        Store.create(store.root, simulated=False)
    assert not store_at(tmp_path / "other", simulated=False).simulated


def test_a_store_inside_the_repository_must_be_under_data(tmp_path: Path) -> None:
    for outside in (REPO / "docs" / "calibration", REPO / "calibration"):
        with pytest.raises(StoreError, match="data/"):
            Store.create(outside, simulated=True)
        assert not outside.exists()
    (tmp_path / ".git").write_text("gitdir: elsewhere", "utf-8")
    Store.create(tmp_path / "data" / "calibration", simulated=True)


def test_an_attack_and_who_performs_it_stay_in_one_group(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    shown = join(store, photos=True, group="limits")
    performer = join(store, group="evaluation")
    with pytest.raises(StoreError, match="other group"):
        store.add_capture(capture_of(shown, Kind.PERSON_AFTER_PHOTO, performer=performer))
    with pytest.raises(StoreError, match="who turns"):
        store.add_capture(capture_of(shown, Kind.PERSON_AFTER_PHOTO))
    with pytest.raises(StoreError, match="who turns"):
        store.add_capture(capture_of(shown, Kind.FLAT_PRINT, performer=join(store, group="limits")))

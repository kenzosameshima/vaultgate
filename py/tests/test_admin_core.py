"""The Rust binary on a database that Python administered: new audit kinds, one user removed.

Skipped without the ``vaultgate-core`` binary, like the differential test.
"""

import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from policy_fixtures import engine
from test_cli import ANA, DETECTOR, MODEL, STRANGER, FaceAtTheDoor
from test_differential import attempt_args, core_binary, events, options
from vaultgate import cli
from vaultgate.access import AccessController
from vaultgate.database import connect
from vaultgate.policy.config import Level
from vaultgate.vault import TemplateVault, load_key
from vaultgate.vision_service import serve


def test_rust_reads_a_database_that_python_administered(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    binary = core_binary()

    def rust(*args: str) -> tuple[int, str]:
        done = subprocess.run(
            [binary, *options(tmp_path), *args], capture_output=True, text=True, check=False
        )
        return done.returncode, done.stdout

    def python(*args: str) -> None:
        assert cli.main([*options(tmp_path), *args]) == 0

    python("init")
    db = connect(tmp_path / "vaultgate.db")
    try:
        access = AccessController(
            db, engine(), TemplateVault(db, load_key(tmp_path / "templates.key"))
        )
        face = np.array(ANA, dtype=np.float32)
        access.enrol("ana", Level.GENERAL, (MODEL, DETECTOR), [face], now=datetime.now(UTC))
    finally:
        db.close()

    ana_door = serve(FaceAtTheDoor(ANA), host="127.0.0.1", port=0)
    stranger_door = serve(FaceAtTheDoor(STRANGER), host="127.0.0.1", port=0)
    try:
        as_ana = attempt_args("general", "ana", ana_door.address)
        for _ in range(3):
            assert rust(*attempt_args("general", "ana", stranger_door.address))[0] == 1
        assert rust(*as_ana)[1].startswith("DENIED LOCKED_OUT")

        python("unlock", "--station", "door-1", "--claim", "ana")
        assert rust(*as_ana)[0] == 0

        python("remove", "ana", "--yes")
        for claim in ("ana", None):
            code, out = rust(*attempt_args("general", claim, ana_door.address))
            assert (code, out.split(";")[0]) == (1, "DENIED NO_MATCH")
    finally:
        ana_door.stop(grace=0)
        stranger_door.stop(grace=0)

    kinds = [event["kind"] for event in events(tmp_path)]
    administered = ["unlock", "decision", "removal"]
    assert kinds == ["enrolment", *["decision"] * 4, *administered, *["decision"] * 2]
    capsys.readouterr()
    python("audit", "verify")
    assert rust("audit", "verify") == (0, capsys.readouterr().out)

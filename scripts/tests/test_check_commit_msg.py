import os
import subprocess
from pathlib import Path

import pytest

from check_commit_msg import main, validate_message


def test_accepts_a_well_formed_header() -> None:
    assert validate_message("feat(py): add LBPH embedder") == []


def test_rejects_a_header_without_type() -> None:
    assert validate_message("Added the LBPH embedder") != []


@pytest.mark.parametrize(
    "header",
    [
        "fix: handle missing camera",
        "docs(docs): add threat model",
        "build(core,vision): align compiler flags",
        "refactor(proto)!: rename evidence fields",
        "ci: cache vcpkg binaries",
    ],
)
def test_accepts_known_types_and_scopes(header: str) -> None:
    assert validate_message(header) == []


@pytest.mark.parametrize(
    "header",
    [
        "feature(py): add matcher",  # unknown type
        "Feat(py): add matcher",  # uppercase type
        "feat(python): add matcher",  # unknown scope
        "feat(): add matcher",  # empty scope
        "feat(py) add matcher",  # missing colon
    ],
)
def test_rejects_unknown_types_and_scopes(header: str) -> None:
    assert validate_message(header) != []


@pytest.mark.parametrize(
    "header",
    [
        "feat(py): Add matcher",  # sentence case
        "feat(py): add matcher.",  # trailing period
        "feat(py): ",  # empty description
        "feat(py):  add matcher",  # double space
    ],
)
def test_rejects_badly_written_descriptions(header: str) -> None:
    assert validate_message(header) != []


def test_header_may_use_exactly_72_characters() -> None:
    header = "feat(py): " + "a" * 62
    assert len(header) == 72
    assert validate_message(header) == []


def test_rejects_header_longer_than_72_characters() -> None:
    assert validate_message("feat(py): " + "a" * 63) != []


def test_accepts_body_and_footer() -> None:
    message = (
        "feat(py): add cosine matcher\n"
        "\n"
        "Scores are clipped to [-1, 1] before thresholding.\n"
        "\n"
        "Refs: #12\n"
    )
    assert validate_message(message) == []


def test_requires_blank_line_between_header_and_body() -> None:
    assert validate_message("feat(py): add matcher\nbody starts too early") != []


def test_rejects_body_lines_wider_than_100_characters() -> None:
    assert validate_message("feat(py): add matcher\n\n" + "x" * 101) != []


def test_long_urls_in_the_body_are_allowed() -> None:
    url = "https://example.org/" + "a" * 120
    assert validate_message(f"docs: cite dataset\n\nSee {url}") == []


@pytest.mark.parametrize("trailer", ["Co-authored-by: Someone <a@b.c>", "co-authored-by: x"])
def test_rejects_co_author_trailers(trailer: str) -> None:
    assert validate_message(f"feat(py): add matcher\n\n{trailer}") != []


def test_ignores_git_comment_lines_and_scissors_section() -> None:
    message = (
        "fix(py): reject empty frames\n"
        "# Please enter the commit message for your changes.\n"
        "# ------------------------ >8 ------------------------\n"
        "diff --git a/x b/x with a line that is far too long " + "z" * 100 + "\n"
    )
    assert validate_message(message) == []


def test_rejects_message_that_is_only_comments() -> None:
    assert validate_message("# nothing here\n") != []


@pytest.mark.parametrize("prefix", ["fixup! ", "squash! "])
def test_autosquash_commits_are_allowed_locally(prefix: str) -> None:
    assert validate_message(prefix + "feat(py): add matcher") == []


@pytest.mark.parametrize("prefix", ["fixup! ", "squash! "])
def test_autosquash_commits_are_rejected_when_publishing(prefix: str) -> None:
    assert validate_message(prefix + "feat(py): add matcher", allow_autosquash=False) != []


# --- command line -----------------------------------------------------------


def test_cli_accepts_a_valid_message_file(tmp_path: Path) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text("test(py): cover lockout window\n", encoding="utf-8")
    assert main([str(message_file)]) == 0


def test_cli_reports_an_invalid_message_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text("WIP stuff\n", encoding="utf-8")
    assert main([str(message_file)]) == 1
    assert "type(scope): description" in capsys.readouterr().err


TEST_IDENTITY = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(repo: Path, *args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **TEST_IDENTITY},
    )
    return result.stdout.strip()


def _repo_with_history(tmp_path: Path, messages: list[str]) -> Path:
    """Build a history with plumbing commands so no local or global hook interferes."""
    _git(tmp_path, "init", "--quiet")
    tree = _git(tmp_path, "mktree", stdin="")
    parent: str | None = None
    for message in messages:
        parent_args = ["-p", parent] if parent else []
        parent = _git(tmp_path, "commit-tree", tree, *parent_args, "-m", message)
    assert parent is not None
    _git(tmp_path, "update-ref", "HEAD", parent)
    return tmp_path


def test_cli_range_accepts_a_clean_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo_with_history(tmp_path, ["chore: start", "feat(py): add matcher", "fix: x"])
    monkeypatch.chdir(repo)
    assert main(["--range", "HEAD~2..HEAD"]) == 0


def test_cli_range_names_each_offending_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo_with_history(
        tmp_path, ["chore: start", "Update stuff", "fixup! chore: start", "docs: ok"]
    )
    monkeypatch.chdir(repo)
    assert main(["--range", "HEAD~3..HEAD"]) == 1
    err = capsys.readouterr().err
    assert "Update stuff" in err
    assert "fixup!" in err
    assert "docs: ok" not in err


def test_cli_range_fails_closed_on_git_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo_with_history(tmp_path, ["chore: start"])
    monkeypatch.chdir(repo)
    assert main(["--range", "does-not-exist..HEAD"]) == 2

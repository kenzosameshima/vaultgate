"""Validate commit messages against this repository's Conventional Commits rules.

Used as the ``commit-msg`` hook (``check_commit_msg.py <message-file>``) and in CI
to check every commit of a pull request (``check_commit_msg.py --range A..B``).
Standard library only, so it runs on any Python 3.12+ without the project env.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

TYPES = frozenset(
    {"build", "chore", "ci", "docs", "feat", "fix", "perf", "refactor", "revert", "style", "test"}
)
SCOPES = frozenset(
    {"build", "ci", "core", "deps", "docs", "proto", "py", "repo", "scripts", "vision"}
)
MAX_HEADER = 72
MAX_BODY_LINE = 100

HEADER_RE = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]*)\))?(?P<breaking>!)?: (?P<desc>.*)$")
CO_AUTHOR_RE = re.compile(r"^\s*co-authored-by\s*:", re.IGNORECASE)
AUTOSQUASH_RE = re.compile(r"^(fixup!|squash!) ")
SCISSORS = "# ------------------------ >8 ------------------------"


class GitError(RuntimeError):
    """Raised when git cannot list the requested commits."""


def _strip_git_comments(message: str) -> list[str]:
    """Return the meaningful lines of a message, as git itself would keep them."""
    lines: list[str] = []
    for line in message.splitlines():
        if line.startswith(SCISSORS):
            break
        if not line.startswith("#"):
            lines.append(line.rstrip())
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _check_header(header: str) -> list[str]:
    match = HEADER_RE.match(header)
    if match is None:
        return [f"header must look like 'type(scope): description', got {header!r}"]

    errors: list[str] = []
    if len(header) > MAX_HEADER:
        errors.append(f"header is {len(header)} characters; the limit is {MAX_HEADER}")
    if match["type"] not in TYPES:
        errors.append(f"unknown type {match['type']!r}; use one of: {', '.join(sorted(TYPES))}")
    scope = match["scope"]
    if scope is not None:
        unknown = [part for part in scope.split(",") if part not in SCOPES]
        if unknown or not scope:
            errors.append(f"unknown scope {scope!r}; use one of: {', '.join(sorted(SCOPES))}")
    desc = match["desc"]
    if not desc.strip():
        errors.append("description is empty")
    elif desc != desc.strip() or "  " in desc:
        errors.append("description has stray whitespace")
    elif desc[0].isupper():
        errors.append("description must start in lowercase (imperative mood: 'add', 'fix')")
    elif desc.endswith("."):
        errors.append("description must not end with a period")
    return errors


def _check_body(body: list[str]) -> list[str]:
    errors: list[str] = []
    if body and body[0]:
        errors.append("leave a blank line between the header and the body")
    for number, line in enumerate(body, start=2):
        if len(line) > MAX_BODY_LINE and "://" not in line:
            errors.append(f"line {number} is {len(line)} characters; the limit is {MAX_BODY_LINE}")
        if CO_AUTHOR_RE.match(line):
            errors.append(f"line {number}: co-author trailers are not accepted in this repository")
    return errors


def validate_message(message: str, *, allow_autosquash: bool = True) -> list[str]:
    """Return a list of human-readable problems; an empty list means the message is valid.

    ``fixup!``/``squash!`` commits are accepted while working locally (they are
    folded away by ``git rebase --autosquash``) but must not reach a pull request,
    so range checks pass ``allow_autosquash=False``.
    """
    lines = _strip_git_comments(message)
    if not lines:
        return ["commit message is empty"]
    header = lines[0]
    match = AUTOSQUASH_RE.match(header)
    if match is not None:
        if not allow_autosquash:
            return [f"{match[1]!r} commits must be autosquashed before publishing"]
        header = header[match.end() :]
    return _check_header(header) + _check_body(lines[1:])


def _commits_in_range(revision_range: str) -> list[tuple[str, str]]:
    """Return ``(short_sha, message)`` pairs for every commit in ``revision_range``."""
    result = subprocess.run(
        ["git", "log", "--format=%h%x00%B%x1e", revision_range],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        raise GitError(result.stderr.strip() or f"git log exited with {result.returncode}")
    commits: list[tuple[str, str]] = []
    for record in result.stdout.split("\x1e"):
        if record.strip():
            sha, _, message = record.strip("\n").partition("\x00")
            commits.append((sha, message))
    return commits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("message_file", nargs="?", type=Path, help="commit message file (hook)")
    source.add_argument("--range", dest="revision_range", help="validate every commit in A..B")
    args = parser.parse_args(argv)

    if args.revision_range is None:
        message = args.message_file.read_text(encoding="utf-8")
        errors = validate_message(message)
        for error in errors:
            print(f"commit message: {error}", file=sys.stderr)
        if errors:
            print("See CONTRIBUTING.md, 'Commit messages'.", file=sys.stderr)
        return 1 if errors else 0

    try:
        commits = _commits_in_range(args.revision_range)
    except GitError as exc:
        print(f"cannot read commits in {args.revision_range!r}: {exc}", file=sys.stderr)
        return 2
    failed = False
    for sha, message in commits:
        for error in validate_message(message, allow_autosquash=False):
            failed = True
            header = message.splitlines()[0] if message else ""
            print(f"{sha} {header!r}: {error}", file=sys.stderr)
    print(f"checked {len(commits)} commit(s) in {args.revision_range}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

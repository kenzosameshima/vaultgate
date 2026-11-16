# Contributing to VaultGate

## Workflow

- `main` is always green. Work happens on a branch, one branch and one pull
  request per milestone, for example `chore/m1-repo-foundation`.
- Keep commits small and atomic: one logical change per commit, each one
  passing the hooks on its own.
- Pull requests are merged with **rebase** (no squash, no merge commits), so
  every commit message lands on `main` as written. Clean up history with
  `git rebase -i --autosquash` before asking for review.
- Commits are authored by the contributor who wrote them. Do not add co-author
  trailers or tool-generated footers.

## Setup

```bash
uv run tasks.py setup
```

This installs the locked Python environment and the `pre-commit` and
`commit-msg` git hooks. If your machine sets a global `core.hooksPath`, the
hooks are written to `.git/hooks` and run only if your hook manager chains to
them; `uv run tasks.py lint` runs the same checks on demand either way.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/), validated by the
`commit-msg` hook and again in CI for every commit of a pull request
(`scripts/check_commit_msg.py`):

```
type(scope): imperative description in lowercase

Optional body, wrapped at 100 columns, explaining why.

Refs: #12
```

- **Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`,
  `build`, `ci`, `chore`, `revert`.
- **Scopes (optional):** `vision`, `core`, `py`, `proto`, `docs`, `ci`,
  `build`, `scripts`, `deps`, `repo`. Combine with commas: `build(core,vision)`.
- The header has at most 72 characters, the description starts in lowercase
  and has no trailing period. `!` after the type or scope marks a breaking
  change.
- `fixup!` and `squash!` commits are fine locally but are rejected in pull
  requests: autosquash them first.

## Quality gates

| Area   | Gate                                                                  |
| ------ | --------------------------------------------------------------------- |
| All    | pre-commit hygiene hooks, secret scan (gitleaks), image and model-binary guards |
| Python | `ruff check`, `ruff format`, `mypy --strict`, `pytest`                |
| Rust   | `cargo fmt`, `cargo clippy -D warnings` (pedantic), `cargo test`      |
| C++    | `clang-format`, `clang-tidy` (CI, Linux), warnings as errors, GoogleTest |

Run everything locally with `uv run tasks.py ci`. CI runs the same tasks on
Linux and Windows.

## Code standards

- **Python:** strict typing; no bare or blanket `except` that swallows errors;
  structured logging instead of `print` in library code; configuration from
  YAML or environment variables, never constants scattered in code; no secrets
  in code.
- **Rust:** no `unsafe`, no `unwrap`/`expect`/`panic` outside tests; errors are
  typed and mapped to a denied decision.
- **C++:** C++20, RAII, no raw owning pointers; every failure path reports an
  error to the caller instead of guessing.
- **Fail closed everywhere:** when in doubt, deny and audit. A change that can
  turn an error into a granted decision needs a test proving it cannot.

## Privacy

Biometric data is personal data under the LGPD.

- Never commit photos of real people. The `no-images` hook blocks image files
  outside `docs/figures/`, which is reserved for generated charts.
- Never commit model weights or datasets; scripts download them and verify
  their checksums. The `no-model-binaries` hook enforces this.
- Use only public datasets with a documented license, cited in
  `docs/licenses.md`.
- Local enrolments, databases and keys live in `data/`, which git ignores.

## Reporting security issues

Please do not open public issues for vulnerabilities. Contact the maintainer
through the email address on their GitHub profile.

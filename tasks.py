"""Cross-platform task runner for VaultGate (Windows, Linux, macOS; no make or bash).

Run from the repository root:

    uv run tasks.py setup          install the Python environment, models, vault key and git hooks
    uv run tasks.py proto          regenerate the Python bindings of the protobuf contract
    uv run tasks.py fetch-models   download and verify the pinned model weights
    uv run tasks.py eval           evaluate on LFW (downloads ~180 MB once); writes docs/metrics.md
    uv run tasks.py parity         compare the C++ and Python pipelines on LFW (docs/parity.md)
    uv run tasks.py serve          run the C++ vision service (options go to the binary)
    uv run tasks.py lint           every pre-commit hook on all files, plus cargo clippy
    uv run tasks.py fmt            apply all formatters
    uv run tasks.py test           Python, Rust and C++ tests
    uv run tasks.py build-core     build the Rust workspace
    uv run tasks.py build-vision   configure and build the C++ project
    uv run tasks.py ci             what CI runs: lint and test, with missing toolchains as errors

Missing Rust or C++ toolchains are reported and skipped unless ``--strict`` is
given. The script uses only the standard library, so ``python tasks.py`` works
as well as ``uv run tasks.py``.
"""

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "core"
VISION = ROOT / "vision"
PROGRAM_FILES_X86 = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
VSWHERE = PROGRAM_FILES_X86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
CMAKE_PRESET = "windows-msvc" if os.name == "nt" else "linux"
VISION_BINARY = (
    VISION / "build" / CMAKE_PRESET / "Release" / "vaultgate-vision.exe"
    if os.name == "nt"
    else VISION / "build" / CMAKE_PRESET / "vaultgate-vision"
)

Task = Callable[[argparse.Namespace], list[str]]


class TaskError(Exception):
    """A task failed; the message says why."""


# --- process helpers ----------------------------------------------------------


def log(message: str) -> None:
    print(f"==> {message}", flush=True)


def run(
    cmd: Sequence[str | Path],
    *,
    cwd: Path = ROOT,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> int:
    """Run ``cmd`` with inherited stdio; raise ``TaskError`` on failure when ``check``."""
    args = [str(part) for part in cmd]
    print(f"$ {' '.join(args)}", flush=True)
    try:
        result = subprocess.run(
            args, cwd=cwd, env={**os.environ, **env} if env else None, check=False
        )
    except FileNotFoundError as exc:
        raise TaskError(f"executable not found: {args[0]}") from exc
    if check and result.returncode != 0:
        raise TaskError(f"command exited with {result.returncode}: {' '.join(args)}")
    return result.returncode


def capture(cmd: Sequence[str | Path], *, cwd: Path = ROOT) -> str | None:
    """Return the stripped stdout of ``cmd``, or ``None`` if it fails or is missing."""
    try:
        result = subprocess.run(
            [str(part) for part in cmd], cwd=cwd, capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    output = result.stdout.strip()
    return output if result.returncode == 0 and output else None


def uv_run(*args: str) -> list[str]:
    return ["uv", "run", "--locked", *args]


# --- toolchain discovery ----------------------------------------------------------


def visual_studio_path() -> Path | None:
    if not VSWHERE.is_file():
        return None
    found = capture([VSWHERE, "-latest", "-products", "*", "-property", "installationPath"])
    return Path(found) if found else None


def find_cmake() -> tuple[Path, Path] | None:
    """Return ``(cmake, ctest)`` from PATH or from a Visual Studio installation."""
    cmake, ctest = shutil.which("cmake"), shutil.which("ctest")
    if cmake and ctest:
        return Path(cmake), Path(ctest)
    vs = visual_studio_path()
    if vs is not None:
        bundled = vs / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake"
        if (bundled / "bin" / "cmake.exe").is_file():
            return bundled / "bin" / "cmake.exe", bundled / "bin" / "ctest.exe"
    return None


def find_vcpkg_root() -> Path | None:
    """Return a vcpkg root from VCPKG_ROOT, the CI image, or Visual Studio's bundled copy."""
    candidates = [os.environ.get("VCPKG_ROOT"), os.environ.get("VCPKG_INSTALLATION_ROOT")]
    vs = visual_studio_path()
    if vs is not None:
        candidates.append(str(vs / "VC" / "vcpkg"))
    for candidate in candidates:
        if candidate and (Path(candidate) / "scripts" / "buildsystems" / "vcpkg.cmake").is_file():
            return Path(candidate)
    return None


def missing_toolchain(component: str, missing: list[str], *, strict: bool) -> str:
    """Fail under ``--strict``; otherwise return a skip note for the summary."""
    message = f"{component}: missing {', '.join(missing)}"
    if strict:
        raise TaskError(message)
    log(f"skipping {message}")
    return message


# --- building blocks ------------------------------------------------------------


def generate_proto() -> None:
    """Regenerate the Python bindings; cheap, so every Python task runs it first."""
    log("generating Python bindings from proto/")
    run(uv_run("python", "scripts/gen_proto.py"))


def fetch_models() -> None:
    """Download the pinned model weights (skips files that are already valid)."""
    log("fetching pinned model weights into data/models")
    run(uv_run("python", "scripts/fetch_models.py"))


def install_git_hooks() -> None:
    git_dir = capture(["git", "rev-parse", "--git-common-dir"])
    if git_dir is None:
        log("not inside a git checkout; git hooks not installed")
        return
    hook_types = ["--hook-type", "pre-commit", "--hook-type", "commit-msg"]
    hooks_path = capture(["git", "config", "--get", "core.hooksPath"])
    if hooks_path:
        # pre-commit refuses to install while core.hooksPath is set (typically a
        # machine-wide hook manager). Writing the shims into .git/hooks keeps them
        # usable by any hook manager that chains to the repository's own hooks.
        run(uv_run("pre-commit", "init-templatedir", git_dir, *hook_types))
        log(
            f"core.hooksPath is set to {hooks_path!r}; the hooks were written to "
            f"{git_dir}/hooks and run only if that hook manager chains to them"
        )
    else:
        run(uv_run("pre-commit", "install", *hook_types))
    run(uv_run("pre-commit", "install-hooks"))


def report_toolchains() -> None:
    cmake = find_cmake()
    vcpkg = find_vcpkg_root()
    rows = {
        "cargo (Rust core)": shutil.which("cargo"),
        "cmake (C++ vision)": str(cmake[0]) if cmake else None,
        "vcpkg (C++ vision)": str(vcpkg) if vcpkg else None,
    }
    if os.name != "nt":
        rows["ninja (C++ vision)"] = shutil.which("ninja")
    for name, location in rows.items():
        print(f"    {name:<20} {location or 'not found'}")


def cargo(*args: str, strict: bool) -> str | None:
    """Run cargo in core/; return a skip note when cargo is unavailable."""
    executable = shutil.which("cargo")
    if executable is None:
        return missing_toolchain("rust", ["cargo"], strict=strict)
    run([executable, *args], cwd=CORE)
    return None


def build_vision(*, strict: bool, run_tests: bool) -> str | None:
    """Configure, build and optionally test vision/; return a skip note if impossible."""
    cmake_tools, vcpkg_root = find_cmake(), find_vcpkg_root()
    missing = [name for name, tool in (("cmake", cmake_tools), ("vcpkg", vcpkg_root)) if not tool]
    if os.name != "nt" and shutil.which("ninja") is None:
        missing.append("ninja")
    if cmake_tools is None or vcpkg_root is None or missing:
        return missing_toolchain("cpp", missing, strict=strict)

    cmake, ctest = cmake_tools
    env = {"VCPKG_ROOT": str(vcpkg_root)}
    if binary_cache := os.environ.get("VCPKG_DEFAULT_BINARY_CACHE"):
        Path(binary_cache).mkdir(parents=True, exist_ok=True)
    configure: list[str | Path] = [cmake, "--preset", CMAKE_PRESET]
    # Port build trees are only needed while a port builds; dropping them keeps the
    # gRPC and OpenCV builds within a CI runner's disk.
    install_options = ["--clean-after-build"]
    if os.name == "nt":
        # gRPC's generated sources nest deep enough to pass MAX_PATH under the build
        # tree, and cl.exe cannot open them even with long paths enabled: build the
        # vcpkg ports under a short root instead.
        buildtrees = os.environ.get("VAULTGATE_VCPKG_BUILDTREES") or str(
            Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vg-bt"
        )
        install_options.append(f"--x-buildtrees-root={buildtrees}")
    configure.append(f"-DVCPKG_INSTALL_OPTIONS={';'.join(install_options)}")
    if triplet := os.environ.get("VAULTGATE_VCPKG_TRIPLET"):
        # CI builds the ports for Release only (x64-*-release), which halves their
        # build time and disk; the project itself only builds Release-type configs.
        configure += [f"-DVCPKG_TARGET_TRIPLET={triplet}", f"-DVCPKG_HOST_TRIPLET={triplet}"]
    if os.environ.get("VAULTGATE_CLANG_TIDY") == "1":
        configure.append("-DVAULTGATE_ENABLE_CLANG_TIDY=ON")
    run(configure, cwd=VISION, env=env)
    run([cmake, "--build", "--preset", CMAKE_PRESET], cwd=VISION, env=env)
    if run_tests:
        run([ctest, "--preset", CMAKE_PRESET], cwd=VISION, env=env)
    return None


# --- tasks ------------------------------------------------------------------------


def task_setup(_: argparse.Namespace) -> list[str]:
    log("installing the locked Python environment")
    run(["uv", "sync", "--locked"])
    generate_proto()
    fetch_models()
    log("creating the template key and database in data/ (existing ones are kept)")
    run(uv_run("vaultgate", "init"))
    log("installing git hooks")
    install_git_hooks()
    log("optional toolchains")
    report_toolchains()
    return []


def task_lint(args: argparse.Namespace) -> list[str]:
    strict: bool = args.strict
    skipped: list[str] = []
    skip_hooks = [hook for hook in os.environ.get("SKIP", "").split(",") if hook]
    if shutil.which("cargo") is None:
        skipped.append(missing_toolchain("cargo-fmt hook", ["cargo"], strict=strict))
        skip_hooks.append("cargo-fmt")
    env = {"SKIP": ",".join(skip_hooks)} if skip_hooks else None
    generate_proto()
    log("pre-commit hooks on all files")
    run(uv_run("pre-commit", "run", "--all-files", "--show-diff-on-failure"), env=env)
    log("cargo clippy")
    clippy = ["clippy", "--workspace", "--all-targets", "--locked", "--", "-D", "warnings"]
    note = cargo(*clippy, strict=strict)
    return [*skipped, *([note] if note else [])]


def task_proto(_: argparse.Namespace) -> list[str]:
    generate_proto()
    return []


def task_fetch_models(_: argparse.Namespace) -> list[str]:
    fetch_models()
    return []


def task_eval(_: argparse.Namespace) -> list[str]:
    generate_proto()
    fetch_models()
    log("evaluating on LFW; the first run downloads the dataset (about 180 MB)")
    run(uv_run("python", "scripts/evaluate.py"))
    return []


def task_parity(_: argparse.Namespace) -> list[str]:
    generate_proto()
    fetch_models()
    log("comparing the C++ and Python pipelines on LFW; build the C++ project first")
    run(uv_run("python", "scripts/vision_parity.py"))
    return []


def task_fmt(_: argparse.Namespace) -> list[str]:
    run(uv_run("ruff", "check", "--fix"), check=False)
    for hook in ("ruff-format", "clang-format", "end-of-file-fixer", "trailing-whitespace"):
        run(uv_run("pre-commit", "run", hook, "--all-files"), check=False)
    note = cargo("fmt", "--all", strict=False)
    return [note] if note else []


def test_end_to_end(*, strict: bool) -> str | None:
    """Both vision services against both cores, with the real models; needs both binaries."""
    log("end-to-end test: C++ and Python vision against the Rust and Python cores")
    note = cargo("build", "--package", "vaultgate-core", "--locked", strict=strict)
    if note is None:
        required = {"VAULTGATE_REQUIRE_CORE": "1", "VAULTGATE_REQUIRE_VISION": "1"}
        run(
            uv_run("pytest", "py/tests/test_end_to_end.py", "-p", "no:cacheprovider"),
            env=required if strict else None,
        )
    return note


def task_test(args: argparse.Namespace) -> list[str]:
    strict: bool = args.strict
    selected: list[str] = args.only or ["py", "rust", "cpp"]
    notes: list[str | None] = []
    if "py" in selected:
        generate_proto()
        log("Python tests")
        coverage = ["--cov", "--cov-report=term", "--cov-report=xml"] if args.coverage else []
        run(uv_run("pytest", *coverage))
    if "rust" in selected:
        log("Rust tests")
        note = cargo("test", "--workspace", "--locked", strict=strict)
        notes.append(note)
        if note is None:
            # cargo test built the binary; compare it with the Python CLI.
            log("differential test: Python CLI against the Rust binary")
            generate_proto()
            env = {"VAULTGATE_REQUIRE_CORE": "1"} if strict else None
            tests = ["py/tests/test_differential.py", "py/tests/test_admin_core.py"]
            run(uv_run("pytest", *tests, "-p", "no:cacheprovider"), env=env)
    if "cpp" in selected:
        log("C++ build and tests")
        note = build_vision(strict=strict, run_tests=True)
        notes.append(note)
        if note is None:
            # The build produced vaultgate-vision; check it against the Python client.
            log("contract test: the Python client against the C++ vision service")
            generate_proto()
            env = {"VAULTGATE_REQUIRE_VISION": "1"} if strict else None
            run(
                uv_run("pytest", "py/tests/test_vision_service_cpp.py", "-p", "no:cacheprovider"),
                env=env,
            )
            notes.append(test_end_to_end(strict=strict))
    return [note for note in notes if note]


def task_build_core(args: argparse.Namespace) -> list[str]:
    note = cargo("build", "--workspace", "--all-targets", "--locked", strict=args.strict)
    return [note] if note else []


def task_build_vision(args: argparse.Namespace) -> list[str]:
    note = build_vision(strict=args.strict, run_tests=False)
    return [note] if note else []


def task_serve(args: argparse.Namespace) -> list[str]:
    if not VISION_BINARY.is_file():
        # Never fall back to the Python service: which one runs must be explicit.
        raise TaskError(
            f"no vaultgate-vision binary at {VISION_BINARY}; run `uv run tasks.py build-vision`"
        )
    run([VISION_BINARY, *args.options])
    return []


def task_ci(args: argparse.Namespace) -> list[str]:
    strict_args = argparse.Namespace(strict=True, only=None, coverage=args.coverage)
    return task_lint(strict_args) + task_test(strict_args)


# --- command line -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tasks.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, func: Task, text: str, *, add_help: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text, add_help=add_help)
        sub.set_defaults(func=func)
        return sub

    add("setup", task_setup, "install the Python environment and git hooks")
    add("proto", task_proto, "regenerate the Python bindings of the protobuf contract")
    add("fetch-models", task_fetch_models, "download and verify the pinned model weights")
    add("eval", task_eval, "evaluate on LFW and write docs/metrics.md and docs/figures/roc.svg")
    add("parity", task_parity, "compare the C++ and Python pipelines on LFW; writes docs/parity.md")
    add("fmt", task_fmt, "apply all formatters")
    # Options, --help included, go to vaultgate-vision.
    add("serve", task_serve, "run the C++ vision service", add_help=False)
    for sub in (
        add("lint", task_lint, "run every pre-commit hook on all files, plus cargo clippy"),
        add("build-core", task_build_core, "build the Rust workspace"),
        add("build-vision", task_build_vision, "configure and build the C++ project"),
    ):
        sub.add_argument("--strict", action="store_true", help="fail on missing toolchains")
    test = add("test", task_test, "run the Python, Rust and C++ tests")
    test.add_argument("--strict", action="store_true", help="fail on missing toolchains")
    test.add_argument("--only", action="append", choices=["py", "rust", "cpp"])
    test.add_argument("--coverage", action="store_true", help="collect Python coverage")
    ci = add("ci", task_ci, "lint and test with missing toolchains treated as errors")
    ci.add_argument("--coverage", action="store_true", help="collect Python coverage")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, options = parser.parse_known_args(argv)
    if options and args.func is not task_serve:
        parser.error(f"unrecognized arguments: {' '.join(options)}")
    args.options = options
    try:
        skipped: list[str] = args.func(args)
    except TaskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    for note in skipped:
        print(f"SKIPPED {note}")
    log("done" if not skipped else f"done, {len(skipped)} part(s) skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generate the typed Python bindings for the protobuf contract in ``proto/``.

Writes ``*_pb2.py``, ``*_pb2_grpc.py`` and their ``.pyi`` stubs to
``py/src/vaultgate/v1/``, a generated package ignored by git. Run it through
``uv run tasks.py proto``; it needs ``grpcio-tools`` and ``mypy-protobuf`` from
the development environment.
"""

import shutil
import sys
from importlib.resources import files
from pathlib import Path

from grpc_tools import protoc

ROOT = Path(__file__).resolve().parent.parent
PROTO_ROOT = ROOT / "proto"
OUTPUT_ROOT = ROOT / "py" / "src"
PACKAGE_DIR = OUTPUT_ROOT / "vaultgate" / "v1"
PACKAGE_INIT = '"""Generated bindings for the vaultgate.v1 protobuf contract. Do not edit."""\n'


def _plugin(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"{name} not found; run this script with `uv run` (mypy-protobuf)")
    return path


def main() -> int:
    protos = sorted(PROTO_ROOT.glob("vaultgate/v1/*.proto"))
    if not protos:
        print(f"no .proto files under {PROTO_ROOT}", file=sys.stderr)
        return 1
    well_known_types = str(files("grpc_tools") / "_proto")

    # Start from an empty package so bindings of deleted .proto files disappear.
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True)
    (PACKAGE_DIR / "__init__.py").write_text(PACKAGE_INIT, encoding="utf-8")

    args = [
        "grpc_tools.protoc",
        f"--proto_path={PROTO_ROOT}",
        f"--proto_path={well_known_types}",
        f"--plugin=protoc-gen-mypy={_plugin('protoc-gen-mypy')}",
        f"--plugin=protoc-gen-mypy_grpc={_plugin('protoc-gen-mypy_grpc')}",
        f"--python_out={OUTPUT_ROOT}",
        f"--grpc_python_out={OUTPUT_ROOT}",
        f"--mypy_out={OUTPUT_ROOT}",
        f"--mypy_grpc_out={OUTPUT_ROOT}",
        *(str(proto) for proto in protos),
    ]
    status = protoc.main(args)
    if status != 0:
        print(f"protoc failed with exit code {status}", file=sys.stderr)
        return 1
    generated = sorted(
        path.name for path in PACKAGE_DIR.iterdir() if path.suffix in {".py", ".pyi"}
    )
    print(f"generated {len(generated)} files in {PACKAGE_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

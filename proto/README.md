# `proto/`: the contract

The protobuf files here are the single source of truth for every message that
crosses a process boundary in VaultGate. Bindings are generated, never written
by hand:

| Language | Generator                                   | Output                                   |
| -------- | ------------------------------------------- | ---------------------------------------- |
| Python   | `grpcio-tools` + `mypy-protobuf` (typed)    | `py/src/vaultgate/v1/` (generated, ignored by git) |
| Rust     | `tonic-prost-build` + `protox` (no `protoc`) | the `vaultgate-proto` crate, at build time |
| C++      | `protoc` + `grpc_cpp_plugin` (vcpkg), via CMake `protobuf_generate` | `vision/build/<preset>/generated/` at build time |

Regenerate the Python bindings with `uv run tasks.py proto`; `setup`, `lint`
and `test` do it automatically.

## Files

- `vaultgate/v1/evidence.proto`: `VisionEvidence`, what the vision service
  measured (embedding, face count, quality, liveness, model identifiers), and
  the liveness challenge and trace
  ([ADR 0013](../docs/adr/0013-liveness-is-a-head-turn-challenge-scored-by-the-core.md)).
  Both policies score a trace and the Python vision service records one, but
  the C++ service does not yet and no core issues a challenge.
- `vaultgate/v1/auth.proto`: `AuthRequest` and `AuthDecision`, the input and
  output of the access policy, plus `AccessLevel` and `DecisionReason`.
- `vaultgate/v1/vision_service.proto`: the `VisionService` gRPC API.
- `testdata/vectors.json`: wire-format vectors decoded by both the Python and
  the Rust tests, proving the bindings agree byte for byte.
- `testdata/decisions.json`: access decisions of the Python reference policy
  (single requests, liveness captures, lockout sequences and seeded random
  cases) that the Rust core must reproduce, including which liveness check
  failed. The captures are synthetic and use a test-only calibrated policy. A Python test fails when it is stale; regenerate with
  `VAULTGATE_UPDATE_VECTORS=1 uv run pytest py/tests/test_decision_vectors.py`.
- `testdata/liveness_capture.json`: scripted captures (frames, times,
  landmarks and embeddings) with the trace the Python vision service records
  for each, and the challenges a service must refuse. It is meant for the C++
  service too. A Python test fails when it is stale; regenerate with
  `VAULTGATE_UPDATE_VECTORS=1 uv run pytest py/tests/test_liveness_capture.py`.
- `testdata/vault_python.json`, `testdata/vault_rust.json`: the rows of a
  database (encrypted templates, audit chain, lockouts) written by each
  implementation with a test key; each side's tests must read the other's.
  Nonces are random, so they change only when regenerated on purpose with
  `VAULTGATE_UPDATE_VECTORS=1` (pytest for Python, `cargo test` for Rust).

## Rules

1. **Fail closed by construction.** Every enum's zero value is `*_UNSPECIFIED`
   and never grants anything. A default-constructed `AuthDecision` is a denial
   (`granted = false`, reason `UNSPECIFIED`).
2. **Evidence is untrusted.** Nothing in `VisionEvidence` is a decision. The
   core validates the nonce, station, capture time, model and every number.
3. **Additive changes only within `v1`.** Never renumber or reuse a field
   number; mark removed fields `reserved`. Anything incompatible goes into a
   new `vaultgate.v2` package.
4. **Style.** One request and one response message per RPC
   (`AcquireRequest`, `AcquireResponse`), enum values prefixed with the enum
   name, comments on every message, and files formatted by `clang-format`.

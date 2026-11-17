# Polyglot components, validated against a Python reference

Vision runs in C++20 (OpenCV performance, camera access), the trusted decision
core in Rust (memory safety, no `unsafe`, typed errors), and Python holds the
reference implementation of both the pipeline and the policy, plus evaluation
and tooling. Python lands first because it is the fastest way to get the
behaviour right and measured; the C++ and Rust components then replace it and
must agree with it on shared test vectors (`proto/testdata/`, Phases 2 and 3).

**Considered options.** A single Python process would be simpler, but puts the
decision in the same process and runtime as untrusted image parsing. A single
Rust or C++ codebase would make the evaluation harness and the experiments
slower to write. Three languages cost three toolchains in CI; the task runner
and the protobuf contract keep that manageable.

**Consequences.** Every rule of the policy exists twice for a while, so the
Python code is the specification: behaviour changes land there first, with
tests, and the shared vectors carry them to Rust.

# The C++ vision service is the default

`vaultgate-vision` is the vision service the documentation and `uv run tasks.py
serve` start. It earned that on two checks: on LFW it finds the same faces as the
Python pipeline, and every pair falls on the same side of the threshold the policy
uses (`docs/parity.md`); and an end-to-end test runs the same scenario through
every combination of C++ or Python vision with Rust or Python core, comparing
answers, exit status and audit records.

The Python service stays. It is the reference the C++ port is measured against, the
pipeline behind enrolment and the evaluation, the only one with the classic profile
(ADR 0011) and a synthetic source, and the one that needs no C++ toolchain.

**Considered options.** Falling back to the Python service when no C++ binary is
built would be convenient, but the operator could no longer tell which
implementation is guarding the door; `serve` fails with the build command instead.
Real photos would make the end-to-end test more lifelike, but none may be committed,
and downloading a face dataset in CI only to check the wiring is not worth it: the
test draws two faces that the real detector and embedder accept and tell apart.

**Consequences.** Templates enrolled through the Python pipeline are compared with
embeddings computed in C++, so a change to either pipeline must keep the parity
report and the end-to-end test green. The end-to-end test says nothing about
accuracy. The C++ CI job now also needs the Rust toolchain.

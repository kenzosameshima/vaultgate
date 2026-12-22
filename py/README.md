# `vaultgate` (Python)

Reference implementation of the VaultGate pipeline. It serves three roles:

1. **Reference vision service**: acquisition, preprocessing, face detection,
   embedding and quality evidence behind the protobuf contract in `../proto/`.
2. **Oracle** for differential tests of the Rust core and the C++ vision
   service.
3. **Tooling**: evaluation harness, reports and administrative commands.

Install and run everything from the repository root; see the top-level
`README.md`.

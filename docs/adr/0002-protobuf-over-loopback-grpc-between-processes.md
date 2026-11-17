# Protobuf over loopback gRPC between processes, not FFI

The vision service and the decision core are separate processes that talk
through one versioned protobuf contract (`proto/vaultgate/v1`) over gRPC on a
literal loopback address. Bindings are generated for every language; nothing is
hand-written.

**Considered options.** FFI (C ABI, PyO3, cxx) would avoid serialization, but it
puts untrusted image decoding in the address space of the component that opens
the door, and couples the three build systems. Unix sockets with file
permissions would restrict callers better than TCP, but are not portable to
Windows, which CI runs.

**Consequences.** The process boundary is what lets the core treat evidence as
untrusted input. Plaintext loopback means any local user can call the vision
service (T5 in the threat model); mTLS or socket permissions are future work.
The contract only grows additively within `v1`.

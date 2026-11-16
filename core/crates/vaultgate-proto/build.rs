//! Generates the Rust bindings from `proto/` at build time.
//!
//! `protox` parses the `.proto` files in pure Rust, so no `protoc` binary is
//! needed on any platform; `tonic-prost-build` turns the descriptors into
//! message types plus the `VisionService` client and server.

use std::error::Error;
use std::path::PathBuf;

const PROTOS: [&str; 3] = [
    "vaultgate/v1/evidence.proto",
    "vaultgate/v1/auth.proto",
    "vaultgate/v1/vision_service.proto",
];

fn main() -> Result<(), Box<dyn Error>> {
    let proto_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../proto");
    for proto in PROTOS {
        println!(
            "cargo:rerun-if-changed={}",
            proto_root.join(proto).display()
        );
    }
    let descriptors = protox::compile(PROTOS, [&proto_root])?;
    tonic_prost_build::configure().compile_fds(descriptors)?;
    Ok(())
}

#pragma once

// Encodes what the pipeline measured as the messages of the contract
// (proto/vaultgate/v1/evidence.proto), as to_evidence() in pipeline.py does.

#include <chrono>

#include <google/protobuf/timestamp.pb.h>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {

// Encodes an analysis as the contract's VisionEvidence; nonce and station are left unset.
// Box, embedding and quality are set only for exactly one face, as in to_evidence() (Python).
[[nodiscard]] v1::VisionEvidence to_evidence(const FaceAnalysis& analysis);

[[nodiscard]] v1::BoundingBox to_bounding_box(const Box& box);

[[nodiscard]] google::protobuf::Timestamp to_timestamp(std::chrono::system_clock::time_point at);

}  // namespace vaultgate::vision

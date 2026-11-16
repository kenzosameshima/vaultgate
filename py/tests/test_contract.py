"""The generated Python bindings honour the contract rules in proto/README.md."""

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from google.protobuf import json_format
from google.protobuf.message import Message

from vaultgate.v1 import auth_pb2, evidence_pb2, vision_service_pb2

VECTORS_FILE = Path(__file__).resolve().parents[2] / "proto" / "testdata" / "vectors.json"
VECTORS: list[dict[str, Any]] = json.loads(VECTORS_FILE.read_text(encoding="utf-8"))["vectors"]
MESSAGE_TYPES: dict[str, type[Message]] = {
    "vaultgate.v1.VisionEvidence": evidence_pb2.VisionEvidence,
    "vaultgate.v1.AuthRequest": auth_pb2.AuthRequest,
    "vaultgate.v1.AuthDecision": auth_pb2.AuthDecision,
}
CONTRACT_FILES = [evidence_pb2.DESCRIPTOR, auth_pb2.DESCRIPTOR, vision_service_pb2.DESCRIPTOR]


def test_default_decision_is_a_denial() -> None:
    decision = auth_pb2.AuthDecision()
    assert decision.granted is False
    assert decision.reason == auth_pb2.DECISION_REASON_UNSPECIFIED
    assert decision.effective_level == auth_pb2.ACCESS_LEVEL_UNSPECIFIED


def test_every_enum_starts_with_an_unspecified_zero_value() -> None:
    enums = [enum for file in CONTRACT_FILES for enum in file.enum_types_by_name.values()]
    assert enums, "the contract should define enums"
    for enum in enums:
        zero = enum.values_by_number[0].name
        assert zero.endswith("_UNSPECIFIED"), f"{enum.full_name} zero value is {zero}"


def test_claimed_identity_has_explicit_presence() -> None:
    request = auth_pb2.AuthRequest()
    assert not request.HasField("claimed_user_id")
    request.claimed_user_id = ""
    assert request.HasField("claimed_user_id")


@pytest.mark.parametrize("vector", VECTORS, ids=[v["name"] for v in VECTORS])
def test_wire_vector_decodes_to_the_expected_fields(vector: dict[str, Any]) -> None:
    message_type = MESSAGE_TYPES[vector["message"]]
    message = message_type.FromString(base64.b64decode(vector["wire_base64"]))
    decoded = json_format.MessageToDict(message, preserving_proto_field_name=True)
    assert decoded == vector["expected"]


@pytest.mark.parametrize("vector", VECTORS, ids=[v["name"] for v in VECTORS])
def test_wire_vector_encodes_to_the_same_bytes(vector: dict[str, Any]) -> None:
    message = json_format.ParseDict(vector["expected"], MESSAGE_TYPES[vector["message"]]())
    encoded = base64.b64encode(message.SerializeToString(deterministic=True)).decode()
    assert encoded == vector["wire_base64"]

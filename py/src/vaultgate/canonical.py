"""Canonical JSON: one byte sequence per value, for hashing configuration and audit records.

Keys are sorted, separators carry no whitespace, text is UTF-8, and NaN or
infinity are refused (they have no JSON representation and would make two
"equal" records hash differently across languages).
"""

import hashlib
import json


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

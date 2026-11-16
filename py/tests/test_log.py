import json
import logging

from vaultgate.log import JsonFormatter


def _record(message: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("vaultgate.test", logging.WARNING, __file__, 1, message, None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_lines_carry_level_logger_message_and_extra_fields() -> None:
    line = JsonFormatter().format(_record("acquisition failed", station_id="vault-door-1"))
    payload = json.loads(line)
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "vaultgate.test"
    assert payload["msg"] == "acquisition failed"
    assert payload["station_id"] == "vault-door-1"
    assert payload["ts"].endswith("+00:00")


def test_json_lines_include_the_traceback_of_logged_exceptions() -> None:
    try:
        raise ValueError("boom")  # noqa: TRY301
    except ValueError:
        record = _record("failed")
        record.exc_info = __import__("sys").exc_info()
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in payload["exc"]

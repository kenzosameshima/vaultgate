"""The vision service runs as its own process and is reached over loopback TCP."""

import json
import queue
import subprocess
import sys
import threading
from typing import IO

from vaultgate.vision_service import VisionClient

STARTUP_TIMEOUT_S = 30


def _first_line(stream: IO[str]) -> str:
    """Read one line from ``stream`` without hanging the test if the child stalls."""
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: lines.put(stream.readline()), daemon=True).start()
    return lines.get(timeout=STARTUP_TIMEOUT_S)


def _service_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "vaultgate.vision_service", "--source", "synthetic", *args]


def test_service_answers_from_a_separate_process() -> None:
    with subprocess.Popen(
        _service_command("--port", "0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            ready = json.loads(_first_line(process.stdout))
            assert ready["event"] == "listening"
            with VisionClient(ready["address"], timeout=5) as client:
                evidence = client.acquire("vault-door-1")
                info = client.get_info()
        finally:
            process.terminate()
            _, stderr = process.communicate(timeout=10)

    assert evidence.station_id == "vault-door-1"
    assert evidence.model_id == "synthetic"
    assert info.contract_version == "vaultgate.v1"
    assert "synthetic evidence source" in stderr


def test_service_refuses_to_listen_outside_loopback() -> None:
    result = subprocess.run(
        _service_command("--host", "0.0.0.0", "--port", "0"),  # noqa: S104
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "loopback" in result.stderr

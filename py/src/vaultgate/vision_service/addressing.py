"""Loopback-only addressing for the VisionService and its client.

Only literal loopback IP addresses are accepted: no host names (which depend on
name resolution) and no wildcard or external interfaces.
"""

import ipaddress

from vaultgate.vision_service.errors import LoopbackRequiredError

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def require_loopback(host: str) -> IPAddress:
    """Return ``host`` as an IP address, or raise if it is not a literal loopback address."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise LoopbackRequiredError(
            f"{host!r} is not a literal IP address; use 127.0.0.1 or ::1"
        ) from exc
    if not address.is_loopback:
        raise LoopbackRequiredError(f"{host} is not a loopback address; use 127.0.0.1 or ::1")
    return address


def endpoint(address: IPAddress, port: int) -> str:
    """Format ``address:port`` as gRPC expects it, bracketing IPv6 addresses."""
    return f"[{address}]:{port}" if address.version == 6 else f"{address}:{port}"  # noqa: PLR2004


def require_loopback_target(target: str) -> str:
    """Validate a ``host:port`` target and return it in canonical form."""
    if target.startswith("["):
        host, _, rest = target[1:].partition("]")
        port_text = rest.removeprefix(":")
    else:
        host, _, port_text = target.rpartition(":")
    address = require_loopback(host)
    if not port_text.isdigit() or not 0 < int(port_text) < 65536:  # noqa: PLR2004
        raise LoopbackRequiredError(f"{target!r} has no valid port")
    return endpoint(address, int(port_text))

"""Backends behind extras: imported when used, with a clear message when the extra isn't installed."""

from __future__ import annotations

import importlib
from typing import Any


def need(module: str, extra: str) -> Any:
    """`module`, or an ImportError that says which extra brings it."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{module} is not installed: pip install 'llamphouse[{extra}]'") from e


# How the Redis backends connect: a connection idle for a while is checked before it is used, and kept alive
# by TCP - so a dropped one (Redis restarting, a failover) is noticed and made again, never waited on forever.
CONNECTION = {
    "health_check_interval": 30,
    "socket_keepalive": True,
    "socket_connect_timeout": 10,
    "retry_on_timeout": True,
}

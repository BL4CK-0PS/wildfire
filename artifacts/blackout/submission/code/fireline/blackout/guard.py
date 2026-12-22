"""Process-wide guard for blind inference: truth files cannot be opened, the network cannot be used.

Uses a CPython audit hook, which cannot be removed once installed. It covers Python-level file
opens and sockets; it is not a sandbox against hostile native code.
"""

from __future__ import annotations

import os
import sys

FORBIDDEN_NAME = "calibration_truth"
NETWORK_EVENTS = {"socket.connect", "socket.getaddrinfo", "socket.sendto"}


class BlackoutGuardError(RuntimeError):
    pass


def _hook(event: str, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if FORBIDDEN_NAME in os.fsdecode(args[0]):
            raise BlackoutGuardError(f"blind inference tried to open {args[0]!r}")
    elif event in NETWORK_EVENTS:
        raise BlackoutGuardError(f"blind inference tried to use the network ({event})")


def install_guard() -> None:
    sys.addaudithook(_hook)

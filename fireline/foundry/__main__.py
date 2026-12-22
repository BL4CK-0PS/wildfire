"""Allow running Foundry CLI via `python -m fireline.foundry`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())

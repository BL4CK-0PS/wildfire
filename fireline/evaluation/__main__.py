"""CLI entrypoint: python -m fireline.evaluation"""

from __future__ import annotations

import json

from .runner import run_all_kishanth_artifacts


def main() -> None:
    manifest = run_all_kishanth_artifacts("artifacts")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

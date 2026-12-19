"""Adaption AI client adapter (env-configured, timeout-bounded, offline-safe).

Integration notes (see docs/06_ADAPTION_AI.md):
- Reads ADAPTION_API_KEY, ADAPTION_BASE_URL, ADAPTION_MODEL from environment.
- Never hardcodes, logs, or exposes API keys to the frontend or artifacts.
- Detects official `adaption` Python SDK if installed; supports REST chat/responses
  inference via stdlib urllib with strict timeout (no extra required dependencies).
- When offline, unconfigured, timed out, or returning invalid JSON, raises
  AdaptionError so TacticalReasoner / MissionBriefCompiler falls back cleanly.
"""

from __future__ import annotations

import importlib.util
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class AdaptionError(RuntimeError):
    """Raised when hosted Adaption inference is unavailable, times out, or fails."""


def adaption_sdk_available() -> bool:
    return importlib.util.find_spec("adaption") is not None


@dataclass(frozen=True)
class AdaptionConfig:
    api_key: str | None = None
    base_url: str = "https://api.adaptionlabs.ai/v1"
    model: str = "stack:fireline-tactical"
    timeout_s: float = 4.0
    offline_mode: bool = False

    @classmethod
    def from_env(cls, *, offline_mode: bool = False) -> "AdaptionConfig":
        key = os.environ.get("ADAPTION_API_KEY") or None
        base_url = os.environ.get("ADAPTION_BASE_URL", "https://api.adaptionlabs.ai/v1").rstrip("/")
        model = os.environ.get("ADAPTION_MODEL", "stack:fireline-tactical")
        try:
            timeout_s = float(os.environ.get("ADAPTION_TIMEOUT_S", "4.0"))
        except ValueError:
            timeout_s = 4.0
        return cls(
            api_key=key,
            base_url=base_url,
            model=model,
            timeout_s=max(0.2, min(timeout_s, 30.0)),
            offline_mode=offline_mode,
        )

    @property
    def is_hosted_ready(self) -> bool:
        return (not self.offline_mode) and bool(self.api_key) and bool(self.base_url)


class AdaptionClient:
    """Thin client wrapper for hosted Adaption AI inference and dataset workflows."""

    def __init__(self, config: AdaptionConfig | None = None) -> None:
        self.config = config or AdaptionConfig.from_env()

    @property
    def secrets_to_scrub(self) -> list[str]:
        return [self.config.api_key] if self.config.api_key else []

    def complete_json(self, system_prompt: str, user_payload: dict[str, Any]) -> str:
        """Send a bounded JSON-structured inference request to Adaption AI.

        Returns raw text content to be strictly parsed and Pydantic-validated by caller.
        Raises AdaptionError if offline, missing key, timed out, or HTTP/network error.
        """
        if self.config.offline_mode:
            raise AdaptionError("Adaption client running in explicit offline_mode.")
        if not self.config.api_key:
            raise AdaptionError("ADAPTION_API_KEY is not set; using deterministic fallback.")

        url = f"{self.config.base_url}/chat/completions"
        body = json.dumps(
            {
                "model": self.config.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload)},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AdaptionError(f"Adaption request failed: {type(exc).__name__}") from exc

        try:
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                content = json.dumps(content)
            return content
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise AdaptionError(f"Malformed Adaption envelope: {type(exc).__name__}") from exc

    def export_training_dataset_manifest(self, output_path: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Save JSONL dataset ready for optional Adaption SDK dataset optimization.

        Follows official Adaption SDK workflow (adaptionlabs.ai):
            from adaption import Adaption
            client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])
            upload = client.datasets.upload_file(output_path)
            client.datasets.run(upload.dataset_id, ...)
        """
        with open(output_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return {
            "output_path": output_path,
            "row_count": len(rows),
            "adaption_sdk_installed": adaption_sdk_available(),
            "uploaded": False,
            "note": (
                "Install `pip install adaption` and set ADAPTION_API_KEY to upload "
                "and run dataset optimization when credits and connectivity are available."
            ),
        }

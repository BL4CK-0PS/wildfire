"""SHA-256 hashing, secret scrubbing, and provenance manifest helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..adaption.audit import scrub_secrets
from .config import DATASET_SCHEMA_VERSION, FORGE_SCHEMA_VERSION


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(raw)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_dict(obj: Any) -> Any:
    """Recursively scrub secrets from strings inside JSON-serializable payloads."""
    if isinstance(obj, str):
        return scrub_secrets(obj)
    if isinstance(obj, list):
        return [sanitize_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_dict(v) for k, v in obj.items()}
    return obj


def build_manifest(
    *,
    artifact_kind: str,
    record_count: int,
    content_hash: str,
    sources: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": FORGE_SCHEMA_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "artifact_kind": artifact_kind,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": int(record_count),
        "sha256": content_hash,
        "sources": list(sources or []),
        "hosted_ai_dependency": False,
        "secrets_present": False,
        "extra": sanitize_dict(extra or {}),
    }

"""Auditable decision tracing with automatic secret/API-key scrubbing."""

from __future__ import annotations

import re
from typing import Any

from ..contracts import AdaptionTraceRecord, TacticalContext

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\badp_[A-Za-z0-9_\-]{8,}\b"),
]


def scrub_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact API keys, bearer tokens, and known secret strings from logs/traces."""
    if not text:
        return ""
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub(r"\1<REDACTED>" if pat.groups >= 1 else "<REDACTED>", out)
    if extra_secrets:
        for sec in extra_secrets:
            if sec and len(sec) >= 4:
                out = out.replace(sec, "<REDACTED>")
    return out[:1000]


def summarize_context(ctx: TacticalContext) -> dict[str, Any]:
    """Compact summary of TacticalContext for audit logs."""
    return {
        "scenario_id": ctx.scenario_id,
        "tick": ctx.tick,
        "state_version": ctx.state_version,
        "active_cells": ctx.active_cells,
        "burned_cells": ctx.burned_cells,
        "wind_speed": ctx.wind_speed,
        "wind_dir_deg": ctx.wind_dir_deg,
        "fleet_remaining_ratio": ctx.fleet_remaining_ratio,
        "max_asset_threat": max((a.threat_score for a in ctx.assets), default=0.0),
        "priority_assets": ctx.objectives.priority_assets,
        "restricted_kinds": ctx.objectives.restricted_kinds,
    }


class TraceLogger:
    """In-memory bounded trace log of Adaption AI / fallback decisions."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        self.records: list[AdaptionTraceRecord] = []
        self._extra_secrets = list(extra_secrets or [])

    def record(self, entry: AdaptionTraceRecord) -> None:
        entry.raw_response_sanitized = scrub_secrets(
            entry.raw_response_sanitized, self._extra_secrets
        )
        entry.validation_errors = [
            scrub_secrets(e, self._extra_secrets) for e in entry.validation_errors
        ]
        self.records.append(entry)

    def metrics(self) -> dict[str, Any]:
        total = len(self.records)
        if total == 0:
            return {
                "total_decisions": 0,
                "directive_acceptance_rate": 0.0,
                "fallback_rate": 0.0,
                "hosted_calls": 0,
                "rejection_count": 0,
                "strategy_change_count": 0,
                "avg_latency_ms": 0.0,
            }
        accepted = sum(1 for r in self.records if r.accepted)
        fallbacks = sum(1 for r in self.records if r.fallback_used)
        hosted = sum(1 for r in self.records if r.mode == "hosted_adaption")
        rejections = sum(1 for r in self.records if not r.accepted)
        avg_lat = sum(r.latency_ms for r in self.records) / total

        changes = 0
        prev = None
        for r in self.records:
            if r.directive_strategy is not None:
                if prev is not None and r.directive_strategy != prev:
                    changes += 1
                prev = r.directive_strategy

        return {
            "total_decisions": total,
            "directive_acceptance_rate": round(accepted / total, 4),
            "fallback_rate": round(fallbacks / total, 4),
            "hosted_calls": hosted,
            "rejection_count": rejections,
            "strategy_change_count": changes,
            "avg_latency_ms": round(avg_lat, 4),
        }

    def to_list(self) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in self.records]

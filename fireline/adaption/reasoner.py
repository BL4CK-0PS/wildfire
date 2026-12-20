"""TacticalReasoner: Adaption AI structured directive + validated fallback.

Guarantees:
- Never calls hosted AI on physics substeps (only per planning window).
- Validates every output against TacticalDirective schema, enum bounds,
  coordinate bounds, weight sums, and state_version/tick freshness.
- On timeout, outage, malformed JSON, or invalid directive -> falls back cleanly
  to DeterministicTacticalPolicy and records the reason in TraceLogger.
"""

from __future__ import annotations

import json
import time

from pydantic import ValidationError

from ..contracts import (
    AdaptionTraceRecord,
    ObjectiveWeights,
    StrategyMode,
    TacticalContext,
    TacticalDirective,
)
from .audit import TraceLogger, summarize_context
from .client import AdaptionClient, AdaptionError

SYSTEM_PROMPT = (
    "You are THE FIRELINE tactical wildfire advisor. Return ONLY a JSON object matching "
    "the TacticalDirective schema: {based_on_state_version, based_on_tick, strategy "
    "(one of: asset_protection, head_fire, flank_containment, resource_conservation), "
    "weights: {asset_protection, area_containment, resource_conservation}, "
    "priority_sectors (list of S00..S33), priority_assets (list of asset_id), "
    "priority_cells (list of {row, col}), planning_horizon_ticks (1..24), "
    "rationale, source: 'adaption_hosted', confidence (0..1)}. "
    "Never propose arbitrary code or mutate simulator state directly."
)


class DeterministicTacticalPolicy:
    """Context-aware offline fallback tactical directive generator."""

    def propose(self, ctx: TacticalContext) -> TacticalDirective:
        unburned_assets = [a for a in ctx.assets if not a.burned]
        priority_ids = set(ctx.objectives.priority_assets)

        # Find highest-risk sectors
        top_sectors = [
            s.sector_id
            for s in sorted(
                ctx.sectors,
                key=lambda s: (s.risk_score + 0.5 * s.assets_in_sector, s.active_cells),
                reverse=True,
            )[:3]
        ]

        # Prioritize threatened assets (boosted for explicit mission priority assets)
        ranked_assets = sorted(
            unburned_assets,
            key=lambda a: (a.priority * (0.4 + a.threat_score), -a.distance_to_fire_cells),
            reverse=True,
        )
        prio_asset_ids = [a.asset_id for a in ranked_assets[:2]]
        max_threat = max((a.threat_score for a in unburned_assets), default=0.0)
        prio_threat = max(
            (a.threat_score for a in unburned_assets if a.asset_id in priority_ids),
            default=0.0,
        )

        # Dynamic strategy switching based on fire phase, threat, explicit priorities, wind, and fleet reserves
        prio_weight = ctx.objectives.asset_protection_weight
        has_priority_assets = bool(priority_ids)
        if ctx.fleet_remaining_ratio < 0.30:
            strategy = StrategyMode.RESOURCE_CONSERVATION
            weights = ObjectiveWeights(
                asset_protection=0.45, area_containment=0.20, resource_conservation=0.35
            )
            horizon = 3
            rationale = (
                f"Fleet capacity low ({ctx.fleet_remaining_ratio:.0%}); conserving drops "
                f"for high-priority assets and proactive refills."
            )
        elif (
            max_threat >= 0.30
            or prio_threat >= 0.15
            or (has_priority_assets and prio_weight >= 0.60 and prio_threat >= 0.10)
        ):
            strategy = StrategyMode.ASSET_PROTECTION
            weights = ObjectiveWeights(
                asset_protection=0.65, area_containment=0.25, resource_conservation=0.10
            )
            horizon = 2
            rationale = (
                f"Asset threat elevated (max={max_threat:.2f}, priority={prio_threat:.2f}); "
                f"shifting units to defend assets {prio_asset_ids}."
            )
        elif ctx.wind_speed >= 6.0 or ctx.active_cells < 20:
            strategy = StrategyMode.HEAD_FIRE
            weights = ObjectiveWeights(
                asset_protection=0.25, area_containment=0.65, resource_conservation=0.10
            )
            horizon = 2
            rationale = (
                f"Early/wind-driven phase (wind={ctx.wind_speed:.1f}, active={ctx.active_cells}); "
                f"attacking downwind head fire in sectors {top_sectors}."
            )
        else:
            strategy = StrategyMode.FLANK_CONTAINMENT
            weights = ObjectiveWeights(
                asset_protection=0.30, area_containment=0.55, resource_conservation=0.15
            )
            horizon = 3
            rationale = (
                f"Mature fire perimeter ({ctx.perimeter_cells} cells); pinching flanks "
                f"across sectors {top_sectors} to slow lateral growth."
            )

        return TacticalDirective(
            based_on_state_version=ctx.state_version,
            based_on_tick=ctx.tick,
            strategy=strategy,
            weights=weights,
            priority_sectors=top_sectors,
            priority_assets=prio_asset_ids,
            planning_horizon_ticks=horizon,
            rationale=rationale,
            source="deterministic_fallback",
            confidence=0.72,
        )


def parse_and_validate_directive(
    raw_text: str, ctx: TacticalContext
) -> tuple[TacticalDirective | None, list[str]]:
    """Parse raw AI JSON string and enforce schema, bounds, and freshness."""
    errors: list[str] = []
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, [f"Malformed JSON: {exc.msg}"]

    if not isinstance(data, dict):
        return None, ["Directive payload must be a JSON object"]

    # Force hosted provenance tag if missing or unexpected? Better: reject invalid source!
    try:
        directive = TacticalDirective.model_validate(data)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []))
            errors.append(f"{loc}: {err.get('msg', 'invalid')}")
        return None, errors

    if directive.based_on_state_version != ctx.state_version:
        errors.append(
            f"Stale directive state_version={directive.based_on_state_version} != {ctx.state_version}"
        )
    if directive.based_on_tick != ctx.tick:
        errors.append(f"Stale directive tick={directive.based_on_tick} != {ctx.tick}")

    if errors:
        return None, errors
    return directive, []


class TacticalReasoner:
    """Coordinates hosted Adaption AI calls, validation, fallback, and audit tracing."""

    def __init__(
        self,
        client: AdaptionClient | None = None,
        fallback: DeterministicTacticalPolicy | None = None,
        trace_logger: TraceLogger | None = None,
        *,
        fixed_strategy: StrategyMode | None = None,
    ) -> None:
        self.client = client or AdaptionClient()
        self.fallback = fallback or DeterministicTacticalPolicy()
        self.trace_logger = trace_logger or TraceLogger(
            extra_secrets=self.client.secrets_to_scrub
        )
        self.fixed_strategy = fixed_strategy

    def decide(self, ctx: TacticalContext) -> TacticalDirective:
        t0 = time.perf_counter()

        # Optional fixed baseline mode used for matched deterministic comparisons
        if self.fixed_strategy is not None:
            weights_map = {
                StrategyMode.ASSET_PROTECTION: ObjectiveWeights(
                    asset_protection=0.65, area_containment=0.25, resource_conservation=0.10
                ),
                StrategyMode.HEAD_FIRE: ObjectiveWeights(
                    asset_protection=0.25, area_containment=0.65, resource_conservation=0.10
                ),
                StrategyMode.FLANK_CONTAINMENT: ObjectiveWeights(
                    asset_protection=0.35, area_containment=0.50, resource_conservation=0.15
                ),
                StrategyMode.RESOURCE_CONSERVATION: ObjectiveWeights(
                    asset_protection=0.40, area_containment=0.25, resource_conservation=0.35
                ),
            }
            d = TacticalDirective(
                based_on_state_version=ctx.state_version,
                based_on_tick=ctx.tick,
                strategy=self.fixed_strategy,
                weights=weights_map[self.fixed_strategy],
                planning_horizon_ticks=3,
                rationale=f"Fixed deterministic strategy baseline: {self.fixed_strategy.value}.",
                source="deterministic_fallback",
                confidence=0.60,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self.trace_logger.record(
                AdaptionTraceRecord(
                    tick=ctx.tick,
                    state_version=ctx.state_version,
                    mode="offline_fallback",
                    accepted=True,
                    fallback_used=True,
                    latency_ms=round(dt, 4),
                    context_summary=summarize_context(ctx),
                    directive_strategy=d.strategy,
                    directive_source=d.source,
                )
            )
            return d

        # Attempt hosted Adaption AI if configured and online
        raw = ""
        validation_errors: list[str] = []
        if self.client.config.is_hosted_ready:
            try:
                raw = self.client.complete_json(SYSTEM_PROMPT, ctx.model_dump(mode="json"))
                directive, validation_errors = parse_and_validate_directive(raw, ctx)
                if directive is not None:
                    dt = (time.perf_counter() - t0) * 1000.0
                    self.trace_logger.record(
                        AdaptionTraceRecord(
                            tick=ctx.tick,
                            state_version=ctx.state_version,
                            mode="hosted_adaption",
                            accepted=True,
                            fallback_used=False,
                            latency_ms=round(dt, 4),
                            context_summary=summarize_context(ctx),
                            raw_response_sanitized=raw,
                            directive_strategy=directive.strategy,
                            directive_source=directive.source,
                        )
                    )
                    return directive
            except AdaptionError as exc:
                validation_errors = [str(exc)]
        else:
            validation_errors = [
                "offline_mode enabled or ADAPTION_API_KEY absent; deterministic fallback selected."
            ]

        # Guaranteed safe fallback
        fb = self.fallback.propose(ctx)
        dt = (time.perf_counter() - t0) * 1000.0
        self.trace_logger.record(
            AdaptionTraceRecord(
                tick=ctx.tick,
                state_version=ctx.state_version,
                mode="offline_fallback",
                accepted=False if (self.client.config.is_hosted_ready and raw) else True,
                fallback_used=True,
                latency_ms=round(dt, 4),
                context_summary=summarize_context(ctx),
                raw_response_sanitized=raw,
                validation_errors=validation_errors,
                directive_strategy=fb.strategy,
                directive_source=fb.source,
            )
        )
        return fb

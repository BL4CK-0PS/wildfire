"""MissionBriefCompiler: converts secret mission instructions into validated MissionDelta.

Security/reliability invariants:
- No arbitrary code execution, no eval/exec, no direct engine mutation.
- All numeric parameters, asset coordinates, and restricted unit kinds are validated
  through Pydantic MissionDelta / MissionConfig contracts.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import ValidationError

from ..contracts import (
    Coordinate,
    GRID_SIZE,
    MissionConfig,
    MissionDelta,
    MissionObjectives,
)
from .client import AdaptionClient, AdaptionError

MISSION_SYSTEM_PROMPT = (
    "You compile wildfire mission updates into a bounded JSON MissionDelta object: "
    "{wind_speed, wind_dir_deg, moisture, add_assets:[{row,col}], add_asset_ids:[str], "
    "add_ignitions:[{row,col}], objectives:{asset_protection_weight, area_containment_weight, "
    "resource_conservation_weight, priority_assets, restricted_kinds, "
    "max_active_drops_per_tick, notes}, rationale, source:'adaption_hosted'}. "
    "Return ONLY JSON. Reject unsafe instructions."
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def parse_mission_brief_deterministic(
    brief_text: str, base_config: MissionConfig
) -> MissionDelta:
    """Strict regex/keyword parser converting plain-text mission updates into MissionDelta."""
    text = brief_text.strip()
    low = text.lower()

    wind_speed = None
    m_wind = re.search(r"wind(?:\s+speed)?\s*(?:to|=|:)?\s*(\d+(?:\.\d+)?)", low)
    if m_wind:
        wind_speed = _clamp(float(m_wind.group(1)), 0.0, 60.0)

    wind_dir_deg = None
    m_dir = re.search(r"wind\s+(?:dir|direction|heading)\s*(?:to|=|:)?\s*(\d+(?:\.\d+)?)", low)
    if m_dir:
        wind_dir_deg = float(m_dir.group(1)) % 360.0
    elif "east wind" in low or "wind from west" in low:
        wind_dir_deg = 90.0
    elif "west wind" in low or "wind from east" in low:
        wind_dir_deg = 270.0
    elif "north wind" in low or "wind from south" in low:
        wind_dir_deg = 0.0
    elif "south wind" in low or "wind from north" in low:
        wind_dir_deg = 180.0

    moisture = None
    m_moist = re.search(r"moisture\s*(?:to|=|:)?\s*(0?\.\d+|\d+%)", low)
    if m_moist:
        raw = m_moist.group(1)
        val = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
        moisture = _clamp(val, 0.05, 0.80)

    # Extract explicit asset IDs referenced in brief
    prio_assets = [aid for aid in base_config.asset_ids if aid.lower() in low]

    # Check for newly declared asset coordinate e.g. "protect (22, 44)" or "asset A_NEW at (22, 44)"
    add_assets: list[Coordinate] = []
    add_asset_ids: list[str] = []
    for m_new in re.finditer(r"asset\s+([a-z0-9_]+)\s+at\s*\(\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)", low):
        aid = m_new.group(1).upper()
        r, c = int(m_new.group(2)), int(m_new.group(3))
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and aid not in base_config.asset_ids:
            add_assets.append(Coordinate(row=r, col=c))
            add_asset_ids.append(aid)
            prio_assets.append(aid)

    # Unit restrictions (e.g. "ground aerial", "no aerial", "restrict dozer")
    restricted: list[Literal["engine", "dozer", "crew", "aerial"]] = []
    for kind in ("engine", "dozer", "crew", "aerial"):
        if re.search(rf"\b(no|ground|restrict|disable|hold)\s+{kind}\b", low):
            restricted.append(kind)  # type: ignore[arg-type]

    # Adjust objective weights from natural mission intent
    aw = base_config.objectives.asset_protection_weight
    cw = base_config.objectives.area_containment_weight
    rw = base_config.objectives.resource_conservation_weight
    if any(k in low for k in ("priorit", "protect", "defend", "save", "evac")):
        aw, cw, rw = 0.70, 0.20, 0.10
    elif any(k in low for k in ("contain", "stop spread", "perimeter", "suppress")):
        aw, cw, rw = 0.25, 0.65, 0.10
    elif any(k in low for k in ("conserve", "low water", "shortage", "ration")):
        aw, cw, rw = 0.35, 0.20, 0.45

    max_drops = base_config.objectives.max_active_drops_per_tick
    m_cap = re.search(r"max(?:imum)?\s+(\d+)\s+drops?", low)
    if m_cap:
        max_drops = int(max(0, min(50, int(m_cap.group(1)))))

    objectives = MissionObjectives(
        asset_protection_weight=aw,
        area_containment_weight=cw,
        resource_conservation_weight=rw,
        priority_assets=sorted(set(prio_assets)),
        restricted_kinds=restricted,
        max_active_drops_per_tick=max_drops,
        notes=text[:400],
    )

    return MissionDelta(
        wind_speed=wind_speed,
        wind_dir_deg=wind_dir_deg,
        moisture=moisture,
        add_assets=add_assets,
        add_asset_ids=add_asset_ids,
        objectives=objectives,
        rationale=f"Deterministic mission brief compilation from {len(text)} chars.",
        source="deterministic_parser",
    )


def apply_mission_delta(base_config: MissionConfig, delta: MissionDelta) -> MissionConfig:
    """Apply a validated MissionDelta onto a copy of MissionConfig and revalidate."""
    assets = list(base_config.assets) + list(delta.add_assets)
    asset_ids = list(base_config.asset_ids) + list(delta.add_asset_ids)
    ignitions = list(base_config.ignitions) + list(delta.add_ignitions)
    updated = base_config.model_copy(
        update={
            "wind_speed": delta.wind_speed if delta.wind_speed is not None else base_config.wind_speed,
            "wind_dir_deg": delta.wind_dir_deg if delta.wind_dir_deg is not None else base_config.wind_dir_deg,
            "moisture": delta.moisture if delta.moisture is not None else base_config.moisture,
            "assets": assets,
            "asset_ids": asset_ids,
            "ignitions": ignitions,
            "objectives": delta.objectives if delta.objectives is not None else base_config.objectives,
        }
    )
    return MissionConfig.model_validate(updated.model_dump())


class MissionBriefCompiler:
    """Compiles natural-language mission updates via Adaption AI with deterministic fallback."""

    def __init__(self, client: AdaptionClient | None = None) -> None:
        self.client = client or AdaptionClient()

    def compile(
        self, brief_text: str, base_config: MissionConfig
    ) -> tuple[MissionConfig, MissionDelta, list[str]]:
        errors: list[str] = []
        if not brief_text or not brief_text.strip():
            raise ValueError("Mission brief text must not be empty.")

        if self.client.config.is_hosted_ready:
            try:
                raw = self.client.complete_json(
                    MISSION_SYSTEM_PROMPT,
                    {"brief": brief_text[:2000], "base_config": base_config.model_dump(mode="json")},
                )
                delta = MissionDelta.model_validate(json.loads(raw))
                updated = apply_mission_delta(base_config, delta)
                return updated, delta, []
            except (AdaptionError, json.JSONDecodeError, ValidationError, ValueError) as exc:
                errors.append(f"Hosted mission compile fallback: {type(exc).__name__}")

        delta = parse_mission_brief_deterministic(brief_text, base_config)
        updated = apply_mission_delta(base_config, delta)
        return updated, delta, errors

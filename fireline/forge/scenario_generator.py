"""Procedural seeded wildfire scenario generator across all 15 families."""

from __future__ import annotations

import numpy as np

from ..contracts import Coordinate, GRID_SIZE, MissionConfig, MissionObjectives
from .config import DifficultyLevel, SCENARIO_VERSION, ScenarioFamily
from .scenario import (
    FirebreakSegment,
    ForgeScenario,
    ResourceSpec,
    TerrainSpec,
    WindShiftEvent,
    default_resources_from_fleet,
)
from .scenario_validator import validate_scenario

_DIFF_SCALE = {
    DifficultyLevel.EASY: 0.75,
    DifficultyLevel.MEDIUM: 1.0,
    DifficultyLevel.HARD: 1.25,
    DifficultyLevel.EXTREME: 1.45,
}


def _clamp_coord(r: int, c: int) -> Coordinate:
    return Coordinate(row=max(2, min(GRID_SIZE - 3, r)), col=max(2, min(GRID_SIZE - 3, c)))


def _make_vertical_firebreak(
    col: int, r0: int, r1: int, resistance: float, gap: tuple[int, int] | None = None
) -> list[FirebreakSegment]:
    segs: list[FirebreakSegment] = []
    for r in range(max(0, r0), min(GRID_SIZE, r1)):
        if gap is not None and gap[0] <= r < gap[1]:
            continue
        segs.append(FirebreakSegment(row=r, col=max(0, min(GRID_SIZE - 1, col)), resistance=resistance))
    return segs


def _ensure_no_overlap(
    ignitions: list[Coordinate], assets: list[Coordinate]
) -> list[Coordinate]:
    ign_set = {c.as_tuple() for c in ignitions}
    out: list[Coordinate] = []
    for a in assets:
        if a.as_tuple() in ign_set:
            shifted = _clamp_coord(a.row, min(GRID_SIZE - 4, a.col + 12))
            if shifted.as_tuple() in ign_set:
                shifted = _clamp_coord(max(4, a.row - 12), a.col)
            out.append(shifted)
        else:
            out.append(a)
    return out


def generate_scenario(
    *,
    seed: int,
    family: ScenarioFamily = ScenarioFamily.BASELINE,
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM,
    steps: int = 36,
    scenario_id: str | None = None,
) -> ForgeScenario:
    """Generate a single valid, reproducible ForgeScenario for a family & difficulty."""
    rng = np.random.default_rng([int(seed), hash(family.value) & 0xFFFF, list(DifficultyLevel).index(difficulty)])
    d = _DIFF_SCALE[difficulty]

    wind_speed = float(np.clip(rng.uniform(3.0, 7.0) * d, 0.5, 18.0))
    wind_dir = float(rng.uniform(0.0, 359.0))
    moisture = float(np.clip(rng.uniform(0.22, 0.36) / (0.85 + 0.15 * d), 0.08, 0.65))
    fuel_scale = float(np.clip(rng.uniform(0.85, 1.15), 0.5, 1.4))
    fuel_type: str = str(rng.choice(["mixed_forest", "grassland", "shrub_chaparral", "timber"]))
    terrain_profile: str = "rolling"
    slope_e, slope_s = 0.0, 0.0
    ignitions = [_clamp_coord(int(rng.integers(18, 46)), int(rng.integers(12, 26)))]
    assets = [
        _clamp_coord(int(rng.integers(24, 40)), int(rng.integers(44, 56))),
        _clamp_coord(int(rng.integers(8, 22)), int(rng.integers(40, 56))),
        _clamp_coord(int(rng.integers(42, 56)), int(rng.integers(40, 56))),
    ]
    asset_ids = ["A_HUB", "A_NORTH", "A_SOUTH"]
    asset_priorities = {"A_HUB": 2.0, "A_NORTH": 1.0, "A_SOUTH": 1.0}
    objectives = MissionObjectives(
        asset_protection_weight=0.45,
        area_containment_weight=0.35,
        resource_conservation_weight=0.20,
    )
    firebreaks: list[FirebreakSegment] = []
    wind_shifts: list[WindShiftEvent] = []
    resources: list[ResourceSpec] = default_resources_from_fleet()
    enable_spotting = True
    initial_radius = 0
    water_limit = 10_000.0
    uncertainty = float(np.clip(rng.uniform(0.05, 0.2), 0.0, 1.0))
    tags: list[str] = [family.value, difficulty.value]

    # Family-specific structured physics & mission distributions
    if family == ScenarioFamily.BASELINE:
        wind_dir = float(rng.uniform(60.0, 120.0))
        wind_speed = float(np.clip(rng.uniform(3.5, 6.0) * d, 1.0, 12.0))
    elif family == ScenarioFamily.WIND_DRIVEN:
        wind_dir = float(rng.uniform(65.0, 115.0))
        wind_speed = float(np.clip(rng.uniform(7.5, 13.0) * d, 6.0, 18.0))
        tags.append("high_wind")
    elif family == ScenarioFamily.STEEP_TERRAIN:
        terrain_profile = "steep_slope"
        slope_e = float(np.clip(0.18 * d, 0.12, 0.40))
        slope_s = float(rng.uniform(-0.12, 0.12))
        wind_speed = float(np.clip(rng.uniform(2.0, 5.5), 1.0, 9.0))
    elif family == ScenarioFamily.DRY_FUEL:
        moisture = float(np.clip(rng.uniform(0.09, 0.17) / (0.9 + 0.1 * d), 0.06, 0.24))
        fuel_scale = float(np.clip(rng.uniform(1.05, 1.35), 0.9, 1.5))
        fuel_type = "shrub_chaparral"
    elif family == ScenarioFamily.FIREBREAK_DEFENSE:
        wind_dir = 90.0
        col_fb = int(rng.integers(32, 40))
        res = float(np.clip(0.95 - 0.15 * (d - 0.75), 0.45, 0.98))
        gap_mid = int(rng.integers(24, 38))
        firebreaks = _make_vertical_firebreak(col_fb, 14, 50, res, gap=(gap_mid, gap_mid + 3))
        ignitions = [_clamp_coord(gap_mid + 1, col_fb - 12)]
    elif family == ScenarioFamily.RESIDENTIAL_ASSET:
        assets.append(_clamp_coord(int(rng.integers(28, 36)), int(rng.integers(36, 44))))
        asset_ids.append("A_RESIDENTIAL")
        asset_priorities["A_RESIDENTIAL"] = 5.0
        objectives = MissionObjectives(
            asset_protection_weight=0.72,
            area_containment_weight=0.18,
            resource_conservation_weight=0.10,
            priority_assets=["A_RESIDENTIAL"],
        )
    elif family == ScenarioFamily.CRITICAL_INFRASTRUCTURE:
        assets.append(_clamp_coord(int(rng.integers(18, 44)), int(rng.integers(38, 48))))
        asset_ids.append("A_SUBSTATION")
        asset_priorities["A_SUBSTATION"] = 8.0
        objectives = MissionObjectives(
            asset_protection_weight=0.68,
            area_containment_weight=0.22,
            resource_conservation_weight=0.10,
            priority_assets=["A_SUBSTATION", "A_HUB"],
        )
    elif family == ScenarioFamily.MULTI_FRONT:
        ignitions = [
            _clamp_coord(int(rng.integers(12, 24)), int(rng.integers(12, 24))),
            _clamp_coord(int(rng.integers(38, 52)), int(rng.integers(12, 26))),
        ]
        if difficulty in (DifficultyLevel.HARD, DifficultyLevel.EXTREME):
            ignitions.append(_clamp_coord(int(rng.integers(24, 40)), int(rng.integers(28, 34))))
    elif family == ScenarioFamily.LIMITED_RESOURCE:
        resources = [r for r in resources if r.kind in ("engine", "crew")][:2]
        objectives = MissionObjectives(
            asset_protection_weight=0.50,
            area_containment_weight=0.25,
            resource_conservation_weight=0.25,
            max_active_drops_per_tick=2,
        )
    elif family == ScenarioFamily.SPOTTING_EMBERS:
        enable_spotting = True
        wind_dir = float(rng.uniform(70.0, 110.0))
        wind_speed = float(np.clip(rng.uniform(8.0, 14.0) * d, 7.0, 18.0))
        moisture = float(np.clip(rng.uniform(0.10, 0.20), 0.08, 0.24))
        firebreaks = _make_vertical_firebreak(34, 16, 48, 0.90)
        ignitions = [_clamp_coord(32, 20)]
    elif family == ScenarioFamily.WIND_SHIFT:
        t1 = max(4, min(steps - 6, int(steps * rng.uniform(0.28, 0.48))))
        wind_shifts = [
            WindShiftEvent(
                at_tick=t1,
                wind_speed=float(np.clip(wind_speed * rng.uniform(1.1, 1.5), 2.0, 18.0)),
                wind_dir_deg=float((wind_dir + rng.uniform(65.0, 150.0)) % 360.0),
            )
        ]
        if steps >= 28 and difficulty in (DifficultyLevel.HARD, DifficultyLevel.EXTREME):
            t2 = min(steps - 3, t1 + int(steps * 0.25))
            if t2 > t1:
                wind_shifts.append(
                    WindShiftEvent(
                        at_tick=t2,
                        wind_speed=float(np.clip(rng.uniform(5.0, 12.0), 2.0, 18.0)),
                        wind_dir_deg=float((wind_dir - rng.uniform(45.0, 120.0)) % 360.0),
                    )
                )
    elif family == ScenarioFamily.RESOURCE_EXHAUSTION:
        resources = [
            r.model_copy(
                update={
                    "capacity": round(r.capacity * 0.45, 1),
                    "remaining": round(r.capacity * 0.30, 1),
                    "refill_rate": 15.0,
                }
            )
            for r in resources
        ]
        water_limit = float(np.clip(220.0 / d, 80.0, 300.0))
        objectives = MissionObjectives(
            asset_protection_weight=0.45,
            area_containment_weight=0.20,
            resource_conservation_weight=0.35,
            max_active_drops_per_tick=3,
        )
    elif family == ScenarioFamily.CONFLICTING_OBJECTIVES:
        assets = [
            _clamp_coord(12, 48),
            _clamp_coord(52, 48),
            _clamp_coord(32, 54),
        ]
        asset_priorities = {"A_HUB": 6.0, "A_NORTH": 6.0, "A_SOUTH": 2.0}
        objectives = MissionObjectives(
            asset_protection_weight=0.55,
            area_containment_weight=0.30,
            resource_conservation_weight=0.15,
            priority_assets=["A_HUB", "A_NORTH"],
            restricted_kinds=["aerial"] if difficulty != DifficultyLevel.EASY else [],
        )
    elif family == ScenarioFamily.CONTAINMENT_FAILURE:
        initial_radius = 1 if difficulty in (DifficultyLevel.EASY, DifficultyLevel.MEDIUM) else 2
        wind_speed = float(np.clip(rng.uniform(9.0, 14.0) * d, 8.0, 18.0))
        moisture = float(np.clip(rng.uniform(0.08, 0.16), 0.06, 0.22))
        firebreaks = _make_vertical_firebreak(30, 18, 46, 0.35)
    elif family == ScenarioFamily.HIGH_UNCERTAINTY:
        uncertainty = float(np.clip(rng.uniform(0.55, 0.92), 0.5, 1.0))
        wind_shifts = [
            WindShiftEvent(
                at_tick=max(3, steps // 3),
                wind_speed=float(np.clip(rng.uniform(3.0, 13.0), 1.0, 18.0)),
                wind_dir_deg=float(rng.uniform(0.0, 359.0)),
            )
        ]

    assets = _ensure_no_overlap(ignitions, assets)
    # Remove any firebreak sitting directly on ignition cell
    ign_tuples = {c.as_tuple() for c in ignitions}
    firebreaks = [fb for fb in firebreaks if (fb.row, fb.col) not in ign_tuples]

    sid = scenario_id or f"forge_{family.value}_{difficulty.value}_s{seed}"
    mission = MissionConfig(
        scenario_id=sid[:64],
        seed=int(seed),
        steps=int(steps),
        substeps=4,
        wind_speed=round(wind_speed, 3),
        wind_dir_deg=round(wind_dir % 360.0, 3),
        moisture=round(moisture, 4),
        ignitions=ignitions,
        assets=assets,
        asset_ids=asset_ids,
        objectives=objectives,
        provenance="forge_procedural_v0.1",
        physics_version="ca_stabilized_v2",
        policy_version="forge_v0.1",
    )

    scenario = ForgeScenario(
        scenario_version=SCENARIO_VERSION,
        mission=mission,
        family=family,
        difficulty=difficulty,
        terrain=TerrainSpec(
            profile=terrain_profile,  # type: ignore[arg-type]
            slope_bias_east=round(slope_e, 4),
            slope_bias_south=round(slope_s, 4),
            fuel_scale=round(fuel_scale, 4),
            fuel_type=fuel_type,  # type: ignore[arg-type]
            moisture_variance=round(float(rng.uniform(0.03, 0.09)), 4),
        ),
        initial_fire_radius=initial_radius,
        enable_spotting=enable_spotting,
        wind_shifts=wind_shifts,
        firebreaks=firebreaks,
        asset_priorities=asset_priorities,
        resources=resources,
        water_supply_limit=round(water_limit, 1),
        uncertainty_level=round(uncertainty, 3),
        tags=tags,
    )
    validate_scenario(scenario, raise_on_error=True)
    return scenario


def generate_scenario_batch(
    count: int = 1000,
    *,
    base_seed: int = 1000,
    families: list[ScenarioFamily] | None = None,
    difficulties: list[DifficultyLevel] | None = None,
    steps: int = 36,
) -> list[ForgeScenario]:
    """Generate a deterministic, deduplicated batch of valid ForgeScenarios."""
    if count < 1:
        raise ValueError("count must be >= 1")
    fam_pool = families or list(ScenarioFamily)
    diff_pool = difficulties or list(DifficultyLevel)

    seen_hashes: set[str] = set()
    scenarios: list[ForgeScenario] = []
    idx = 0
    while len(scenarios) < count:
        seed = base_seed + idx * 17
        fam = fam_pool[idx % len(fam_pool)]
        diff = diff_pool[(idx // len(fam_pool)) % len(diff_pool)]
        idx += 1
        sc = generate_scenario(
            seed=seed,
            family=fam,
            difficulty=diff,
            steps=steps,
            scenario_id=f"fg_{len(scenarios):05d}_{fam.name.lower()[:8]}_s{seed}",
        )
        h = sc.content_hash()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        scenarios.append(sc)
    return scenarios

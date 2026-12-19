import numpy as np
import pytest

from fireline.agents import (
    UNIT_SPECS,
    compute_move_cost,
    execute_action_plan,
    fleet,
    validate_action_plan,
)
from fireline.eval import run
from fireline.kernel import (
    SimulationKernel,
    StateInvariantError,
    validate_state_invariants,
)
from fireline.models import (
    ActionAssignment,
    ActionPlan,
    BurnState,
    CELL_AREA_HA,
    CELL_SIZE_M,
    N,
    Scenario,
    State,
    TICK_MINUTES,
    TaskType,
    Unit,
    UnitKind,
    wind_components,
)
from fireline.physics import ignite, spread_step


def _flat_kernel(
    *,
    seed: int = 7,
    steps: int = 20,
    wind_speed: float = 0.0,
    wind_dir_deg: float = 90.0,
    moisture: float = 0.15,
    fuel: float = 0.80,
    enable_spotting: bool = False,
    ignition: tuple[int, int] = (32, 32),
    initial_firebreaks: tuple[tuple[int, int], ...] = (),
) -> SimulationKernel:
    sc = Scenario(
        seed=seed,
        steps=steps,
        wind_speed=wind_speed,
        wind_dir_deg=wind_dir_deg,
        moisture=moisture,
        enable_spotting=enable_spotting,
        initial_firebreaks=initial_firebreaks,
    )
    k = SimulationKernel(sc, ignite_initial=False)
    k.state.elevation[:] = 100.0
    k.state.fuel[:] = fuel
    k.state.moisture[:] = moisture
    ignite(k.state, [ignition])
    return k


def test_canonical_grid_and_tick_protocol():
    sc = Scenario(seed=7, steps=6, substeps=4)
    k = SimulationKernel(sc)
    assert sc.grid_size == N == 64
    assert CELL_SIZE_M == 100.0
    assert CELL_AREA_HA == 1.0
    assert TICK_MINUTES == 10.0

    for step_idx in range(1, 7):
        res = k.step(policy="freeburn")
        assert res.tick == step_idx
        assert res.state_version == step_idx
        assert res.metrics.sim_minutes == step_idx * TICK_MINUTES
        assert k.state.substep == step_idx * sc.substeps


def test_state_contract_fields_and_aliases():
    sc = Scenario(seed=3, scenario_id="contract-check")
    s = State.create(sc)
    assert s.scenario_id == "contract-check"
    assert s.burn_progress is s.burn
    assert s.fuel_load is s.fuel
    assert s.fuel_moisture is s.moisture
    assert s.fire_intensity is s.intensity
    assert s.wind_u.shape == (64, 64) and s.wind_u.dtype == np.float32
    assert s.wind_v.shape == (64, 64) and s.wind_v.dtype == np.float32
    assert s.burn_state.shape == (64, 64) and s.burn_state.dtype == np.uint8
    assert s.firebreak_resistance.shape == (64, 64) and s.firebreak_resistance.dtype == np.float32


def test_wind_vector_convention():
    u_e, v_e = wind_components(10.0, 90.0)
    assert u_e == pytest.approx(10.0, abs=1e-6)
    assert v_e == pytest.approx(0.0, abs=1e-6)

    u_n, v_n = wind_components(10.0, 0.0)
    assert u_n == pytest.approx(0.0, abs=1e-6)
    assert v_n == pytest.approx(10.0, abs=1e-6)

    u_w, v_w = wind_components(10.0, 270.0)
    assert u_w == pytest.approx(-10.0, abs=1e-6)
    assert v_w == pytest.approx(0.0, abs=1e-6)


def test_deterministic_fixed_seed_regression():
    sc = Scenario(seed=11, steps=24)
    a = run(sc, "risk_aware")
    b = run(sc, "risk_aware")
    assert a["config_hash"] == b["config_hash"]
    assert a["burned_cells"] == b["burned_cells"]
    assert a["resource_drops"] == b["resource_drops"]
    assert a["firebreaks_built"] == b["firebreaks_built"]
    assert np.array_equal(a["state"].burn, b["state"].burn)
    assert np.array_equal(a["state"].fuel, b["state"].fuel)
    assert np.array_equal(a["state"].burn_state, b["state"].burn_state)
    assert np.array_equal(a["state"].suppression, b["state"].suppression)


def test_snapshot_is_read_only_and_isolated():
    k = SimulationKernel(Scenario(seed=7, steps=4))
    snap = k.snapshot()
    assert not snap.burn_progress.flags.writeable
    assert not snap.fuel_load.flags.writeable
    assert not snap.fire_intensity.flags.writeable
    with pytest.raises(ValueError):
        snap.fuel_load[0, 0] = 0.0
    snap.units[0].row = 0
    assert k.state.units[0].row != 0


def test_wind_speed_and_direction_sensitivity():
    calm = _flat_kernel(seed=7, steps=25, wind_speed=0.0)
    m_calm = calm.run(policy="freeburn")

    east = _flat_kernel(seed=7, steps=25, wind_speed=8.0, wind_dir_deg=90.0)
    m_east = east.run(policy="freeburn")
    _, east_cols = np.where(east.state.burned)

    west = _flat_kernel(seed=7, steps=25, wind_speed=8.0, wind_dir_deg=270.0)
    west.run(policy="freeburn")
    _, west_cols = np.where(west.state.burned)

    assert m_east.burned_cells > m_calm.burned_cells
    assert east_cols.mean() > 32.0
    assert west_cols.mean() < 32.0


def test_uphill_spreads_faster_than_downhill():
    k = _flat_kernel(seed=7, steps=25, wind_speed=0.0, enable_spotting=False)
    xs = np.arange(N, dtype=np.float32)[None, :]
    # Rising linearly East (+25% grade eastward, -25% grade westward).
    k.state.elevation[:] = xs * 25.0
    k.run(policy="freeburn")
    _, cols = np.where(k.state.burned)
    east_reach = int(cols.max() - 32)
    west_reach = int(32 - cols.min())
    assert east_reach > west_reach


def test_moisture_and_fuel_sensitivity():
    dry = _flat_kernel(seed=7, steps=25, moisture=0.10, wind_speed=4.0)
    wet = _flat_kernel(seed=7, steps=25, moisture=0.65, wind_speed=4.0)
    assert dry.run(policy="freeburn").burned_cells > wet.run(policy="freeburn").burned_cells

    high_fuel = _flat_kernel(seed=7, steps=25, fuel=0.95, wind_speed=4.0)
    low_fuel = _flat_kernel(seed=7, steps=25, fuel=0.20, wind_speed=4.0)
    assert high_fuel.run(policy="freeburn").burned_cells > low_fuel.run(policy="freeburn").burned_cells


def test_suppression_directly_reduces_spread_and_unburned_fuel_intact():
    k_sup = _flat_kernel(seed=7, steps=12, wind_speed=3.0)
    # Surround ignition with heavy wetness.
    k_sup.state.suppression[31:34, 31:34] = 0.95
    k_sup.state.suppression[32, 32] = 0.0
    k_free = _flat_kernel(seed=7, steps=12, wind_speed=3.0)

    assert k_sup.run(policy="freeburn").burned_cells < k_free.run(policy="freeburn").burned_cells

    unburned = k_free.state.burn_state == BurnState.UNBURNED
    assert np.allclose(k_free.state.fuel[unburned], 0.80)


def test_firebreak_blocks_low_intensity_and_breaches_under_extreme_fire():
    fb_line = tuple((r, 34) for r in range(20, 44))
    k_lo = _flat_kernel(
        seed=7, steps=20, wind_speed=1.5, moisture=0.30, initial_firebreaks=fb_line
    )
    m_lo = k_lo.run(policy="freeburn")
    assert m_lo.breach_count == 0
    assert int(k_lo.state.burned[:, 35:].sum()) == 0

    k_hi = _flat_kernel(
        seed=7,
        steps=35,
        wind_speed=14.0,
        moisture=0.05,
        fuel=1.0,
        initial_firebreaks=fb_line,
    )
    m_hi = k_hi.run(policy="freeburn")
    assert m_hi.breach_count > 0
    assert int(k_hi.state.burned[:, 35:].sum()) > 0


def test_spotting_triggers_downwind_and_respects_flag():
    fb_line = tuple((r, 35) for r in range(0, N))
    k_on = _flat_kernel(
        seed=7,
        steps=30,
        wind_speed=12.0,
        moisture=0.08,
        fuel=1.0,
        enable_spotting=True,
        initial_firebreaks=fb_line,
    )
    m_on = k_on.run(policy="freeburn")
    assert m_on.spot_ignitions > 0

    k_off = _flat_kernel(
        seed=7,
        steps=30,
        wind_speed=12.0,
        moisture=0.08,
        fuel=1.0,
        enable_spotting=False,
        initial_firebreaks=fb_line,
    )
    m_off = k_off.run(policy="freeburn")
    assert m_off.spot_ignitions == 0


def test_burned_cells_never_revert_and_inactive_have_zero_intensity():
    k = SimulationKernel(Scenario(seed=7, steps=30))
    prev = k.state.burned.copy()
    for _ in range(30):
        k.step(policy="risk_aware")
        assert not np.any(prev & (~k.state.burned))
        prev = k.state.burned.copy()
        inactive = k.state.burn_state != BurnState.BURNING
        assert np.all(k.state.intensity[inactive] == 0.0)


def test_direct_spread_step_backward_compatible():
    sc = Scenario(seed=7)
    s = State.create(sc)
    ignite(s, [(32, 32)])
    spread_step(s, sc)
    assert s.tick == 1
    assert s.substep == 1
    assert s.burn[32, 32] > 0.14


def test_unit_capabilities_and_terrain_cost():
    kinds = {u.kind for u in fleet()}
    assert kinds == {
        UnitKind.CREW.value,
        UnitKind.ENGINE.value,
        UnitKind.DOZER.value,
        UnitKind.AERIAL.value,
    }
    assert UNIT_SPECS["dozer"].can_firebreak
    assert UNIT_SPECS["crew"].can_firebreak
    assert not UNIT_SPECS["engine"].can_firebreak
    assert not UNIT_SPECS["aerial"].can_firebreak

    k = _flat_kernel()
    k.state.elevation[32, 33] = 130.0  # +30% uphill step
    engine_flat = compute_move_cost(k.state, 32, 31, 32, 32, UNIT_SPECS["engine"], CELL_SIZE_M)
    engine_up = compute_move_cost(k.state, 32, 32, 32, 33, UNIT_SPECS["engine"], CELL_SIZE_M)
    aerial_up = compute_move_cost(k.state, 32, 32, 32, 33, UNIT_SPECS["aerial"], CELL_SIZE_M)
    assert engine_up > engine_flat
    assert aerial_up == pytest.approx(1.0)


def test_action_plan_validation_rejects_invalid_and_stale_plans():
    k = _flat_kernel(wind_speed=2.0)
    s = k.state
    sc = k.scenario

    # Stale state_version
    stale = ActionPlan(based_on_state_version=99, valid_until_tick=10, assignments=())
    res = validate_action_plan(stale, s, sc)
    assert not res.valid and res.rejected[0].code == "STALE_PLAN"

    # Expired tick
    expired = ActionPlan(based_on_state_version=s.state_version, valid_until_tick=-1, assignments=())
    res = validate_action_plan(expired, s, sc)
    assert not res.valid and res.rejected[0].code == "EXPIRED_PLAN"

    # Individual assignment checks
    s.burn_state[10, 10] = BurnState.BURNED
    s.burned[10, 10] = True
    s.burn_state[32, 32] = BurnState.BURNING
    s.intensity[32, 32] = 2.5
    s.units = [
        Unit("E1", "engine", 30, 30, 2, 100, 100),
        Unit("E2", "engine", 30, 31, 2, 100, 5),
        Unit("C1", "crew", 30, 32, 1, 70, 70, cooldown=2),
        Unit("D1", "dozer", 20, 20, 1, 140, 140, available=False),
    ]
    bad_plan = ActionPlan(
        based_on_state_version=s.state_version,
        valid_until_tick=s.tick,
        assignments=(
            ActionAssignment("E1", TaskType.FIREBREAK.value, (25, 25)),   # capability mismatch
            ActionAssignment("E1", TaskType.HOLD.value),                  # duplicate unit
            ActionAssignment("E2", TaskType.SUPPRESS.value, (32, 32)),    # insufficient resource
            ActionAssignment("C1", TaskType.SUPPRESS.value, (32, 32)),    # cooldown
            ActionAssignment("D1", TaskType.FIREBREAK.value, (25, 25)),   # unavailable
            ActionAssignment("ZZ", TaskType.HOLD.value),                  # unknown unit
        ),
    )
    res = validate_action_plan(bad_plan, s, sc)
    codes = {issue.code for issue in res.rejected}
    assert codes == {
        "CAPABILITY_MISMATCH",
        "DUPLICATE_UNIT",
        "INSUFFICIENT_RESOURCE",
        "UNIT_COOLDOWN",
        "UNIT_UNAVAILABLE",
        "UNKNOWN_UNIT",
    }

    # Out of bounds, hazardous move, and firebreak on burned cell
    s.units = [Unit("E1", "engine", 31, 31, 2, 100, 100)]
    bad_targets = ActionPlan(
        based_on_state_version=s.state_version,
        valid_until_tick=s.tick,
        assignments=(ActionAssignment("E1", TaskType.MOVE.value, (99, 99)),),
    )
    assert validate_action_plan(bad_targets, s, sc).rejected[0].code == "OUT_OF_BOUNDS"

    haz_move = ActionPlan(
        based_on_state_version=s.state_version,
        valid_until_tick=s.tick,
        assignments=(ActionAssignment("E1", TaskType.MOVE.value, (32, 32)),),
    )
    assert validate_action_plan(haz_move, s, sc).rejected[0].code == "HAZARDOUS_TARGET"

    s.units = [Unit("D1", "dozer", 10, 11, 1, 140, 140)]
    fb_burned = ActionPlan(
        based_on_state_version=s.state_version,
        valid_until_tick=s.tick,
        assignments=(ActionAssignment("D1", TaskType.FIREBREAK.value, (10, 10)),),
    )
    assert validate_action_plan(fb_burned, s, sc).rejected[0].code == "INVALID_TARGET_STATE"


def test_refill_requires_station_proximity():
    sc = Scenario(seed=7, refill_locations=((5, 5),))
    k = SimulationKernel(sc, ignite_initial=False)
    k.state.units = [Unit("E1", "engine", 30, 30, 2, 100.0, 0.0)]
    plan = ActionPlan(
        based_on_state_version=k.state_version,
        valid_until_tick=k.tick,
        assignments=(ActionAssignment("E1", TaskType.REFILL.value, (5, 5)),),
    )
    _, outcomes = execute_action_plan(plan, k.state, sc)
    assert outcomes[0].reason == "moving_to_refill"
    assert k.state.units[0].remaining == 0.0
    assert k.state.units[0].row < 30

    # At station, refill restores capacity incrementally.
    k.state.units[0].row, k.state.units[0].col = 5, 5
    plan2 = ActionPlan(
        based_on_state_version=k.state_version,
        valid_until_tick=k.tick,
        assignments=(ActionAssignment("E1", TaskType.REFILL.value, (5, 5)),),
    )
    _, outcomes2 = execute_action_plan(plan2, k.state, sc)
    assert outcomes2[0].reason == "refilled"
    assert k.state.units[0].remaining == pytest.approx(UNIT_SPECS["engine"].refill_rate)


def test_invariant_validator_catches_corruption():
    sc = Scenario(seed=7)
    k = SimulationKernel(sc)

    k.state.fuel[0, 0] = np.float32(np.nan)
    with pytest.raises(StateInvariantError, match="NaN or Inf"):
        validate_state_invariants(k.state, sc)
    k.state.fuel[0, 0] = np.float32(0.5)

    k.state.moisture[0, 0] = np.float32(1.5)
    with pytest.raises(StateInvariantError, match="moisture"):
        validate_state_invariants(k.state, sc)
    k.state.moisture[0, 0] = np.float32(0.25)

    k.state.firebreak[1, 1] = True
    with pytest.raises(StateInvariantError, match="inconsistent"):
        validate_state_invariants(k.state, sc)
    k.state.firebreak[1, 1] = False

    prev = np.zeros((N, N), dtype=bool)
    prev[2, 2] = True
    with pytest.raises(StateInvariantError, match="reverted"):
        validate_state_invariants(k.state, sc, prev_burned=prev)

    k.state.units[0].remaining = -5.0
    with pytest.raises(StateInvariantError, match="remaining"):
        validate_state_invariants(k.state, sc)


def test_scenario_validation_rejects_bad_configs():
    with pytest.raises(ValueError, match="grid_size"):
        Scenario(grid_size=32).validate()
    with pytest.raises(ValueError, match="moisture"):
        Scenario(moisture=1.5).validate()
    with pytest.raises(ValueError, match="substeps"):
        Scenario(substeps=0).validate()
    with pytest.raises(ValueError, match="out of bounds"):
        Scenario(ignitions=((70, 5),)).validate()


def test_policy_comparison_shows_differentiation():
    free = run(Scenario(seed=7, steps=48), "freeburn")
    greedy = run(Scenario(seed=7, steps=48), "greedy")
    risk_aware = run(Scenario(seed=7, steps=48), "risk_aware")

    assert free["resource_drops"] == 0
    assert greedy["resource_drops"] > 0
    assert risk_aware["resource_drops"] > 0
    assert risk_aware["firebreaks_built"] > 0
    assert risk_aware["burned_cells"] < free["burned_cells"]
    assert greedy["burned_cells"] < free["burned_cells"]

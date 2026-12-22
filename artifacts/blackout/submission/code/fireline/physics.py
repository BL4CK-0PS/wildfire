from __future__ import annotations

import numpy as np
from .models import BURNED_THRESHOLD, BurnState, N, Scenario, State

# 8-connected neighbor offsets: (dr, dc)
NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)

# Physics calibration constants (100 m cells, 10-minute external ticks).
BASE_SPREAD_RATE = 0.22        # hazard per 10-min tick under neutral wind/slope/full dry fuel
WIND_COEFF = 0.16              # directional wind exponent (per m/s aligned)
SLOPE_COEFF = 3.2              # slope rise/run exponent (uphill accelerates spread)
BURN_PROGRESS_RATE = 0.20      # burn progress fraction per 10-min tick
FUEL_CONSUME_RATE = 0.20       # fuel fraction consumed per 10-min tick while burning
WETNESS_DECAY_PER_TICK = 0.97  # evaporation retention per 10-min tick
SUPPRESSION_IGNITION_DAMP = 0.92
FIREBREAK_EROSION_SCALE = 0.55
EXTINGUISH_SUPPRESSION_MIN = 0.70
EXTINGUISH_INTENSITY_MAX = 0.40
SPREAD_READY_BURN = 0.12       # preheat threshold before a burning cell radiates fire to neighbors
SPOT_INTENSITY_MIN = 1.45
SPOT_WIND_MIN = 4.5


def shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift array so out[r, c] = a[r - dr, c - dc] (source neighbor -> target cell)."""
    size = a.shape[0]
    out = np.zeros_like(a)
    r0 = max(0, dr)
    r1 = size + min(0, dr)
    c0 = max(0, dc)
    c1 = size + min(0, dc)
    out[r0:r1, c0:c1] = a[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
    return out


def ignite(s: State, cells: tuple | list) -> int:
    """Ignite valid unburned fueled cells. Returns count of newly ignited cells."""
    size = s.burn.shape[0]
    ignited = 0
    for r, c in cells:
        r_i, c_i = int(r), int(c)
        if 0 <= r_i < size and 0 <= c_i < size:
            if s.burn_state[r_i, c_i] == BurnState.UNBURNED and s.fuel[r_i, c_i] > 0.01:
                s.burn[r_i, c_i] = 0.14
                s.burn_state[r_i, c_i] = BurnState.BURNING
                s.intensity[r_i, c_i] = np.float32(max(1.0, 2.0 * float(s.fuel[r_i, c_i])))
                ignited += 1
    return ignited


def _apply_spotting(
    s: State,
    sc: Scenario,
    dt_frac: float,
    active_mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Simulate downwind ember transport capable of jumping firebreaks."""
    if not sc.enable_spotting:
        return 0
    size = s.burn.shape[0]
    wind_speed = np.hypot(s.wind_u, s.wind_v)
    eligible = active_mask & (s.intensity >= SPOT_INTENSITY_MIN) & (wind_speed >= SPOT_WIND_MIN)
    sources = np.argwhere(eligible)
    if len(sources) == 0:
        return 0

    new_spots = 0
    for r_src, c_src in sources:
        ws = float(wind_speed[r_src, c_src])
        inten = float(s.intensity[r_src, c_src])
        p_spot = float(np.clip(0.004 * dt_frac * (ws - 4.0) * (inten - 1.1), 0.0, 0.06))
        if rng.random() >= p_spot:
            continue

        wu = float(s.wind_u[r_src, c_src]) / ws
        wv = float(s.wind_v[r_src, c_src]) / ws
        # Convert (east, north) direction to (row, col) delta: dr = -north, dc = east.
        dist_cells = float(rng.uniform(3.0, 3.0 + 0.65 * ws))
        lateral = float(rng.normal(0.0, 0.8))
        r_t = int(round(r_src + (-wv) * dist_cells + wu * lateral))
        c_t = int(round(c_src + wu * dist_cells + wv * lateral))
        if not (0 <= r_t < size and 0 <= c_t < size):
            continue
        if s.burn_state[r_t, c_t] != BurnState.UNBURNED or s.fuel[r_t, c_t] <= 0.05:
            continue

        p_ign = float(
            np.clip(
                float(s.fuel[r_t, c_t])
                * (1.0 - float(s.moisture[r_t, c_t]))
                * (1.0 - 0.85 * float(s.suppression[r_t, c_t])),
                0.0,
                0.95,
            )
        )
        if rng.random() < p_ign:
            s.burn[r_t, c_t] = 0.02
            s.burn_state[r_t, c_t] = BurnState.BURNING
            s.intensity[r_t, c_t] = np.float32(max(0.8, 1.4 * p_ign))
            new_spots += 1
    return new_spots


def _sync_legacy_state(s: State, sc: Scenario) -> None:
    """Sync new canonical fields when external/legacy callers construct or mutate 8-field State."""
    # Clone/legacy State(...) leaves burn_state all-zero even when burn has active cells.
    if not np.any(s.burn_state) and np.any(s.burn > 0.0):
        burning = (s.burn > 0.0) & (s.burn < 1.0)
        burned_out = s.burn >= 1.0
        s.burn_state[burning] = BurnState.BURNING
        s.burn_state[burned_out] = BurnState.BURNED

    # External boolean writes to state.firebreak (without setting resistance) get default durability.
    unsynced_fb = s.firebreak & (s.firebreak_resistance <= 0.0)
    if np.any(unsynced_fb):
        s.firebreak_resistance[unsynced_fb] = np.float32(0.85)

    # External knock-down setting burn=0 on an unburned cell should clear BURNING state.
    cleared = (s.burn_state == BurnState.BURNING) & (s.burn <= 0.0)
    if np.any(cleared):
        s.burn_state[cleared] = BurnState.UNBURNED
        s.intensity[cleared] = 0.0

    # Legacy State(...) leaves wind_u/wind_v all-zero even when Scenario specifies wind.
    if sc.wind_speed > 0.0 and not np.any(s.wind_u) and not np.any(s.wind_v):
        wu, wv = sc.resolved_wind()
        s.wind_u.fill(np.float32(wu))
        s.wind_v.fill(np.float32(wv))


def spread_step(
    s: State,
    sc: Scenario,
    *,
    dt_frac: float | None = None,
    advance_tick: bool = True,
) -> None:
    """Advance fire physics by one internal substep.

    When called by SimulationKernel, dt_frac=1/substeps and advance_tick=False so
    external State.tick increments once per 10-minute tick while State.substep
    tracks internal physics substeps. Direct callers get backward-compatible ticking.
    """
    if dt_frac is None:
        dt_frac = 1.0 / max(1, sc.substeps)
    dt_frac = float(dt_frac)

    _sync_legacy_state(s, sc)

    size = s.burn.shape[0]
    active = s.burn_state == BurnState.BURNING
    if not np.any(active):
        # Still decay residual suppression wetness cleanly when no fire is active.
        s.suppression *= np.float32(WETNESS_DECAY_PER_TICK ** dt_frac)
        s.suppression[s.suppression < 1e-4] = 0.0
        s.substep += 1
        if advance_tick:
            s.tick += 1
        return

    # Only cells past the preheat threshold radiate heat to neighbors; this models
    # ignition delay and keeps macro spread speed consistent across substep counts.
    spread_sources = active & (s.burn >= SPREAD_READY_BURN)
    src_active = spread_sources.astype(np.float32)
    dryness = np.clip(1.0 - s.moisture, 0.0, 1.0).astype(np.float32)
    wet_damp = np.clip(1.0 - SUPPRESSION_IGNITION_DAMP * s.suppression, 0.05, 1.0).astype(np.float32)
    fuel_factor = np.clip(s.fuel, 0.0, 1.0).astype(np.float32)
    base_target = BASE_SPREAD_RATE * fuel_factor * dryness * wet_damp

    # Accumulate hazard rate across 8 neighbors so substep subdivision stays consistent.
    hazard_sum = np.zeros((size, size), dtype=np.float32)
    breach_attack = np.zeros((size, size), dtype=np.float32)
    max_src_intensity = np.zeros((size, size), dtype=np.float32)

    cell_m = float(sc.cell_size_m)
    for dr, dc in NEIGHBORS_8:
        dist = float(np.hypot(dr, dc))
        # Unit propagation vector from source -> target in (east, north) convention.
        ux = dc / dist
        uy = -dr / dist

        nbr_active = shift(src_active, dr, dc)
        if not np.any(nbr_active):
            continue

        src_u = shift(s.wind_u, dr, dc)
        src_v = shift(s.wind_v, dr, dc)
        w_align = src_u * ux + src_v * uy
        wind_mult = np.exp(np.clip(WIND_COEFF * w_align, -0.8, 1.35)).astype(np.float32)

        # Positive dz means target is UPHILL from source -> accelerates spread.
        dz = s.elevation - shift(s.elevation, dr, dc)
        slope_grade = dz / (dist * cell_m)
        slope_mult = np.exp(np.clip(SLOPE_COEFF * slope_grade, -0.7, 1.2)).astype(np.float32)

        src_int = shift(s.intensity, dr, dc)
        int_mult = np.clip(0.55 + 0.35 * src_int, 0.25, 1.85).astype(np.float32)

        rate = nbr_active * base_target * wind_mult * slope_mult * int_mult / np.float32(dist)
        hazard_sum += rate
        breach_attack = np.maximum(breach_attack, rate * (0.45 + 0.35 * src_int))
        max_src_intensity = np.maximum(max_src_intensity, nbr_active * src_int)

    # Convert continuous hazard rate into substep ignition probability: 1 - exp(-lambda * dt).
    p_ign = np.clip(1.0 - np.exp(-hazard_sum * np.float32(dt_frac)), 0.0, 0.85).astype(np.float32)

    rng_spread = np.random.default_rng([int(sc.seed) & 0xFFFFFFFF, int(s.substep), 1])
    rng_spot = np.random.default_rng([int(sc.seed) & 0xFFFFFFFF, int(s.substep), 2])

    unburned = (s.burn_state == BurnState.UNBURNED) & (s.fuel > 0.01)

    # Firebreak resistance erosion and potential breach under sustained/intense attack.
    fb_under_attack = unburned & s.firebreak & (breach_attack > 0.0)
    breached_mask = np.zeros((size, size), dtype=bool)
    if np.any(fb_under_attack):
        erosion = breach_attack[fb_under_attack] * np.float32(FIREBREAK_EROSION_SCALE * dt_frac)
        new_res = np.maximum(0.0, s.firebreak_resistance[fb_under_attack] - erosion)
        s.firebreak_resistance[fb_under_attack] = new_res
        local_breach = new_res <= 1e-4
        if np.any(local_breach):
            rows, cols = np.where(fb_under_attack)
            br_r, br_c = rows[local_breach], cols[local_breach]
            breached_mask[br_r, br_c] = True
            s.firebreak_resistance[br_r, br_c] = 0.0
            s.firebreak[br_r, br_c] = False
            s.breach_count += int(local_breach.sum())

    # Normal ignition (firebreaks block unless breached).
    eligible_normal = unburned & (~s.firebreak) & (~breached_mask)
    rolls = rng_spread.random((size, size), dtype=np.float32)
    new_ign = (eligible_normal & (rolls < p_ign)) | breached_mask
    if np.any(new_ign):
        s.burn[new_ign] = np.float32(0.02)
        s.burn_state[new_ign] = BurnState.BURNING
        init_int = np.clip(0.9 + 0.65 * max_src_intensity[new_ign], 0.5, 4.0)
        init_int *= np.clip(1.0 - 0.5 * s.suppression[new_ign], 0.25, 1.0)
        s.intensity[new_ign] = init_int.astype(np.float32)

    # Ember spotting can ignite unburned cells downwind (including across firebreaks).
    s.spot_ignitions += _apply_spotting(s, sc, dt_frac, active, rng_spot)

    # Advance burn progress, consume fuel, and update intensity ONLY on previously active cells.
    if np.any(active):
        act_fuel = s.fuel[active]
        act_moist = s.moisture[active]
        act_supp = s.suppression[active]
        act_int = s.intensity[active]
        act_wind = np.hypot(s.wind_u[active], s.wind_v[active])

        progress_delta = (
            BURN_PROGRESS_RATE
            * dt_frac
            * (0.45 + 0.55 * act_fuel)
            * np.clip(1.0 - 0.55 * act_moist, 0.2, 1.0)
            * np.clip(1.0 - 0.65 * act_supp, 0.15, 1.0)
        )
        s.burn[active] = np.clip(s.burn[active] + progress_delta, 0.0, 1.0).astype(np.float32)

        fuel_delta = FUEL_CONSUME_RATE * dt_frac * (0.40 + 0.60 * np.clip(act_int, 0.0, 3.0) / 3.0)
        s.fuel[active] = np.clip(act_fuel - fuel_delta, 0.0, 1.0).astype(np.float32)

        wind_boost = np.clip(1.0 + 0.07 * act_wind, 1.0, 1.9)
        target_int = (
            2.4
            * np.clip(s.fuel[active], 0.0, 1.0)
            * np.clip(1.0 - 0.85 * act_moist, 0.15, 1.0)
            * wind_boost
            * np.clip(1.0 - 0.82 * act_supp, 0.05, 1.0)
        )
        blend = np.float32(min(1.0, 0.45 * dt_frac * 4.0))
        s.intensity[active] = np.clip((1.0 - blend) * act_int + blend * target_int, 0.0, 10.0).astype(
            np.float32
        )

        # Knockdown / active extinction from sustained heavy suppression.
        extinguished = active & (s.suppression >= EXTINGUISH_SUPPRESSION_MIN) & (
            s.intensity <= EXTINGUISH_INTENSITY_MAX
        )
        if np.any(extinguished):
            s.burn_state[extinguished] = BurnState.EXTINGUISHED
            s.intensity[extinguished] = 0.0

        # Natural burnout when burn progress completes or fuel is exhausted.
        burned_out = (s.burn_state == BurnState.BURNING) & ((s.burn >= 1.0) | (s.fuel <= 0.02))
        if np.any(burned_out):
            s.burn_state[burned_out] = BurnState.BURNED
            s.burn[burned_out] = 1.0
            s.intensity[burned_out] = 0.0

    # Irreversible burned mask update (burned cells never revert).
    s.burned |= (s.burn_state == BurnState.BURNED) | (
        (s.burn_state == BurnState.BURNING) & (s.burn >= BURNED_THRESHOLD)
    )

    # Ensure inactive cells always have zero intensity.
    inactive = s.burn_state != BurnState.BURNING
    s.intensity[inactive] = 0.0

    # Evaporate residual wetness slowly over time.
    s.suppression *= np.float32(WETNESS_DECAY_PER_TICK ** dt_frac)
    s.suppression[s.suppression < 1e-4] = 0.0

    s.substep += 1
    if advance_tick:
        s.tick += 1

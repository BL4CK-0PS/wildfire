"""Paired closed-loop tactical evaluation on synthetic kernel fires.

The authoritative SimulationKernel is the ground truth and is only driven through `step()`.
Blackout arms see the fire solely through noisy, delayed synthetic packets generated from it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..agents import plan_for_policy
from ..forge.reward import compute_episode_reward
from ..kernel import SimulationKernel, compute_metrics
from ..models import ActionPlan, BurnState, Scenario
from .degrade import degrade
from .packet_store import CheckpointView
from .pipeline import assemble, run_model, with_calibration
from .reconstruction import StaticContext
from .schemas import BIN_EDGES, DEFAULT_SENSOR, GRID, BlackoutConfig
from .tactical import plan_from_prediction

ARMS = ("freeburn", "oracle", "blackout", "blackout_uncertainty")
COVERAGE = 0.07          # fraction of cells reporting per step (CAL01 is about 0.068)
PERCEPTION_EVERY = 2     # reconstruct every 20 minutes; plan every tick
SOURCES = ("SAT_A", "DRONE_A", "DRONE_B", "GROUND_A")


def make_scenario(seed: int, ticks: int) -> Scenario:
    rng = np.random.default_rng([seed, 1])
    r, c = (int(v) for v in rng.integers(20, 44, 2))
    speed, direction = float(rng.uniform(3, 8)), float(rng.uniform(0, 360))
    east, north = np.sin(np.radians(direction)), np.cos(np.radians(direction))
    assets = tuple(
        (int(np.clip(r - north * d + lat * east, 1, 62)), int(np.clip(c + east * d + lat * north, 1, 62)))
        for d, lat in ((10, 0), (14, 6), (14, -6)))
    return Scenario(seed=seed, steps=ticks, wind_speed=speed, wind_dir_deg=direction,
                    moisture=float(rng.uniform(0.18, 0.32)), ignitions=((r, c),), assets=assets)


def sense(kernel: SimulationKernel, tick: int, seed: int):
    """Noisy packets about the kernel's state at `tick`, in dataset orientation."""
    rng = np.random.default_rng([seed, tick, 2])
    state = kernel.snapshot()
    burning = (state.burn_state == BurnState.BURNING)[::-1].ravel()
    affected = (state.burn_state != BurnState.UNBURNED)[::-1].ravel()
    cells = np.flatnonzero(rng.random(GRID * GRID) < COVERAGE)
    truth = np.where(burning[cells], "burning", np.where(affected[cells], "burnt", "unaffected"))
    values = np.empty(len(cells))
    edges = np.asarray(BIN_EDGES)
    for name, mass in DEFAULT_SENSOR.items():
        sel = truth == name
        p = np.asarray(mass) / np.sum(mass)
        bins = rng.choice(len(p), sel.sum(), p=p)
        values[sel] = rng.uniform(edges[bins], edges[bins + 1])
    thermal = pd.DataFrame({
        "scenario_id": "SIM", "packet_id": [f"{tick:03d}-{c:04d}" for c in cells],
        "source_id": rng.choice(SOURCES, len(cells)), "cell": cells, "event_step": tick,
        "available_step": tick + rng.integers(0, 3, len(cells)), "value": values,
        "quality_hint": rng.uniform(0.4, 1.0, len(cells)),
    })
    u, v = float(state.wind_u.mean()), float(state.wind_v.mean())
    n = 12
    weather = pd.DataFrame({
        "scenario_id": "SIM", "packet_id": [f"{tick:03d}-w{i:02d}" for i in range(n)], "station_id": "S",
        "event_step": tick, "available_step": tick + rng.integers(0, 3, n),
        "speed_ms": np.clip(np.hypot(u, v) + rng.normal(0, 0.8, n), 0, 60),
        "from_deg": (np.degrees(np.arctan2(-u, -v)) + rng.normal(0, 8, n)) % 360,
    })
    return thermal, weather


def run_episode(arm: str, seed: int, ticks: int, calibration: dict, cfg: BlackoutConfig,
                data_dir=None, sensing: str | None = None, static: StaticContext | None = None) -> dict:
    scenario = make_scenario(seed, ticks)
    kernel = SimulationKernel(scenario)
    start = kernel.snapshot()
    base = static or StaticContext.load(data_dir)
    local = replace(base, fuel=start.fuel_load[::-1].astype(float), moisture=start.fuel_moisture[::-1].astype(float),
                    elevation=start.elevation[::-1].astype(float), burnable=start.fuel_load[::-1] > 0.01)
    cfg = with_calibration(cfg, calibration)
    iy, ix = scenario.ignitions[0]
    ignition = (GRID - 1 - iy) * GRID + ix
    thermal, weather = [], []
    pred, wind = None, (0.0, 0.0)
    tally = dict(proposed_actions=0, rejected_actions=0, executed_actions=0, held=0, fallbacks=0)
    water = crew_hazard = 0.0
    perception: list[float] = []

    for tick in range(ticks):
        if arm == "freeburn":
            plan = ActionPlan(kernel.state_version, kernel.tick, ())
        elif arm == "oracle":
            plan = plan_for_policy(kernel.snapshot(), "risk_aware", scenario)
        else:
            th, w = sense(kernel, tick, seed)
            thermal.append(th)
            weather.append(w)
            if tick % PERCEPTION_EVERY == 0:
                def arrived(parts):
                    df = pd.concat(parts, ignore_index=True)
                    df = df[df["available_step"] <= tick]
                    return df.sort_values(["event_step", "available_step", "packet_id"]).reset_index(drop=True)

                view = CheckpointView("SIM", tick, ignition, arrived(thermal), arrived(weather))
                if sensing:
                    view = degrade(view, sensing, seed)
                rec, markov, ensemble = run_model(view, local, calibration, cfg)
                pred, wind = assemble(rec, markov, ensemble, local, calibration), tuple(rec.wind)
                seen = pred["p_affected_now"] >= 0.5
                real = (kernel.snapshot().burn_state != BurnState.UNBURNED)[::-1].ravel()
                perception.append(2 * (seen & real).sum() / max(1, seen.sum() + real.sum()))
            snap = kernel.snapshot()
            result = plan_from_prediction(
                pred, local, wind, cfg, uncertainty_aware=arm == "blackout_uncertainty",
                base_scenario=scenario, units=snap.units, tick=snap.tick, state_version=snap.state_version,
                known={"firebreak": snap.firebreak, "firebreak_resistance": snap.firebreak_resistance,
                       "suppression": snap.suppression})
            plan = result.plan
            tally["held"] += len(result.held)
            tally["fallbacks"] += result.fallback is not None

        active = [a for a in plan.assignments if a.task != "hold"]
        step = kernel.step(action_plan=plan)
        tally["proposed_actions"] += len(active)
        tally["rejected_actions"] += len(step.validation.rejected)
        tally["executed_actions"] += sum(o.executed and o.task != "hold" for o in step.outcomes)
        water += sum(float(o.resource_spent) for o in step.outcomes if o.executed)
        after = kernel.snapshot()
        crew_hazard = max([crew_hazard] + [float(after.fire_intensity[u.row, u.col])
                                           for u in after.units if u.kind == "crew"])

    m = compute_metrics(kernel.state, scenario)
    units = kernel.snapshot().units
    utility = compute_episode_reward(
        burned_area_ha=m.burned_area_ha, lost_asset_priority=(1 - m.asset_survival) * len(scenario.assets),
        asset_survival_ratio=m.asset_survival, max_threat_exposure=0.0, containment_ratio=m.containment_ratio,
        containment_tick=None, breach_count=m.breach_count, water_consumed=water,
        resource_drops=m.resource_drops, travel_distance=int(sum(u.travel_distance for u in units)),
        rejected_actions=tally["rejected_actions"], max_crew_hazard_seen=crew_hazard,
        mission_completed=m.active_cells == 0)
    return {"arm": arm, "seed": seed, "sensing": sensing or "normal",
            "burned_area_ha": round(float(m.burned_area_ha), 3), "asset_survival": round(float(m.asset_survival), 4),
            "utility": round(float(utility.total_utility), 4), "resource_used": round(float(water), 3),
            "hard_violation": bool(utility.hard_constraint_violated),
            "perceived_affected_f1": round(float(np.mean(perception)), 4) if perception else None,
            **{k: int(v) for k, v in tally.items()}}


METRICS = ("burned_area_ha", "asset_survival", "utility", "resource_used", "proposed_actions",
           "rejected_actions", "executed_actions", "held", "fallbacks", "hard_violation",
           "perceived_affected_f1")
SENSING = (None, "dropout_50", "region_fire_16", "conflict_20", "delay_6")
DEV_SEEDS = tuple(range(100, 106))
EVAL_SEEDS = tuple(range(200, 216))


def _job(job):
    arm, seed, sensing, ticks, calibration, cfg, data_dir = job
    return run_episode(arm, seed, ticks, calibration, cfg, data_dir, sensing)


def summarise(episodes: list[dict], reference: str = "oracle") -> dict:
    """Means per (arm, sensing) and seed-paired differences from the true-state policy."""
    base = {e["seed"]: e for e in episodes if e["arm"] == reference}
    out = {}
    for key in sorted({(e["arm"], e["sensing"]) for e in episodes}):
        part = [e for e in episodes if (e["arm"], e["sensing"]) == key]
        row = {"episodes": len(part)}
        for metric in METRICS:
            values = [float(e[metric]) for e in part if e[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
        for metric in ("burned_area_ha", "asset_survival", "utility", "resource_used"):
            diff = np.array([e[metric] - base[e["seed"]][metric] for e in part], dtype=float)
            pick = np.random.default_rng(0).integers(0, len(diff), (2000, len(diff)))
            means = diff[pick].mean(1)
            row[f"{metric}_minus_{reference}"] = {
                "mean": float(diff.mean()),
                "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}
        out[f"{key[0]}|{key[1]}"] = row
    return out


def run_tactical(data_dir, calibration: dict, cfg: BlackoutConfig, ticks: int = 30, workers: int = 6) -> dict:
    """Choose the two tactical thresholds on development seeds, then score on fresh seeds."""
    from concurrent.futures import ProcessPoolExecutor

    data_dir = str(data_dir)
    with ProcessPoolExecutor(workers) as pool:
        def run(jobs):
            return list(pool.map(_job, [(*j[:3], ticks, calibration, j[3], data_dir) for j in jobs]))

        def pick(arm, options, chosen):
            scores = {}
            for label, update in options.items():
                trial = replace(chosen, **update)
                scores[label] = float(np.mean([e["utility"] for e in
                                               run([(arm, s, None, trial) for s in DEV_SEEDS])]))
            best = max(scores, key=scores.get)
            return replace(chosen, **options[best]), scores

        tuned, burning_scores = pick("blackout", {
            "threshold_0.1": {"tactical_mode": "threshold", "tactical_burning": 0.1},
            "threshold_0.3": {"tactical_mode": "threshold", "tactical_burning": 0.3},
            "expected_count": {"tactical_mode": "expected_count"}}, cfg)
        tuned, hold_scores = pick("blackout_uncertainty", {
            f"hold_{h}": {"hold_uncertainty": h} for h in (0.5, 0.7, 0.9)}, tuned)
        print("tactical thresholds chosen", flush=True)
        jobs = [(arm, s, None, tuned) for arm in ("freeburn", "oracle") for s in EVAL_SEEDS]
        jobs += [(arm, s, sensing, tuned) for arm in ("blackout", "blackout_uncertainty")
                 for sensing in SENSING for s in EVAL_SEEDS]
        episodes = run(jobs)
    return {
        "ticks": ticks, "development_seeds": list(DEV_SEEDS), "evaluation_seeds": list(EVAL_SEEDS),
        "development_utility": {"tactical_burning": burning_scores, "hold_uncertainty": hold_scores},
        "chosen": {"tactical_mode": tuned.tactical_mode, "tactical_burning": tuned.tactical_burning,
                   "hold_uncertainty": tuned.hold_uncertainty},
        "summary": summarise(episodes), "episodes": episodes,
    }

import type {
  AdaptionHistoryItem,
  BenchmarkRow,
  LiveRunStateResponse,
  RawDemoFrame,
  RawGridLayer,
  ScenarioPreset,
  SimulationFrame,
} from "../types/fireline";

export const GRID_SIZE = 64;
export const CELL_PX = 12;
export const TICK_MINUTES = 10;

export function clamp(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, n));
}

export function cellIdx(r: number, c: number): number {
  return r * GRID_SIZE + c;
}

export function inBounds(r: number, c: number): boolean {
  return r >= 0 && r < GRID_SIZE && c >= 0 && c < GRID_SIZE;
}

export function fmtTime(mins: number): string {
  const m = Math.max(0, Math.round(mins));
  const h = Math.floor(m / 60);
  const mm = m % 60;
  return `T+${String(h).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

export function pct(v: number): string {
  return `${Math.round(v * 100)}%`;
}

export function policyLabel(policy: string): string {
  const map: Record<string, string> = {
    freeburn: "Free-burn",
    greedy: "Greedy",
    risk_aware: "Risk-aware",
    risk_aware_kishanth: "Risk-aware (Kishanth)",
    deterministic_optimized: "Deterministic optimized",
    adaption_guided: "Adaption guided",
    foundry_learned: "Foundry learned (MLP)",
    adaptive_ppo: "Adaptive PPO",
  };
  return map[policy] ?? policy;
}

export function unitColor(kind: string): string {
  switch (kind) {
    case "engine":
      return "#8fc0ff";
    case "crew":
      return "#b7e07a";
    case "dozer":
      return "#f2c46d";
    case "aerial":
      return "#d7b4ff";
    default:
      return "#cfd8dc";
  }
}

export function unitGlyph(kind: string): string {
  switch (kind) {
    case "engine":
      return "E";
    case "crew":
      return "C";
    case "dozer":
      return "D";
    case "aerial":
      return "A";
    default:
      return "?";
  }
}

export function describeBurnState(code: number): [string, "ok" | "fire" | "burned" | "warn" | ""] {
  switch (code) {
    case 0:
      return ["Unburned", "ok"];
    case 1:
      return ["Burning", "fire"];
    case 2:
      return ["Burned", "burned"];
    case 3:
      return ["Extinguished", "warn"];
    default:
      return ["Unknown", ""];
  }
}

function flattenLayer(layer: RawGridLayer): number[] | undefined {
  if (!layer) return undefined;
  if (Array.isArray(layer)) {
    if (layer.length === 0) return [];
    if (Array.isArray(layer[0])) {
      const out: number[] = [];
      for (const row of layer as (number | boolean)[][]) {
        for (const v of row) out.push(Number(v));
      }
      return out;
    }
    return (layer as (number | boolean)[]).map((v) => Number(v));
  }
  if (typeof layer === "object" && Array.isArray(layer.value)) {
    return layer.value.map((v) => Number(v));
  }
  return undefined;
}

export function normalizeDemoFrame(raw: RawDemoFrame): SimulationFrame {
  const m = raw.metrics ?? {};
  const layers = raw.layers ?? {};
  return {
    tick: raw.tick ?? 0,
    source: "local_demo",
    layers: {
      burn_state: flattenLayer(layers.burn_state),
      fuel: flattenLayer(layers.fuel),
      moisture: flattenLayer(layers.moisture),
      elevation: flattenLayer(layers.elevation),
      intensity: flattenLayer(layers.intensity),
      suppression: flattenLayer(layers.suppression),
      firebreak: flattenLayer(layers.firebreak),
    },
    units: raw.units ?? [],
    metrics: {
      burned_cells: m.burned_cells ?? 0,
      burned_area_ha: m.burned_area_ha ?? m.burned_cells ?? 0,
      active_cells: m.active_cells ?? 0,
      extinguished_cells: m.extinguished_cells ?? 0,
      firebreak_cells: m.firebreak_cells ?? 0,
      breach_count: m.breach_count ?? 0,
      spot_ignitions: m.spot_ignitions ?? 0,
      containment_ratio: m.containment_ratio ?? 1,
      asset_survival: m.asset_survival ?? 1,
      resource_drops: m.resource_drops ?? 0,
      firebreaks_built: m.firebreaks_built ?? 0,
    },
  };
}

export function normalizeLiveSnapshot(
  snap: LiveRunStateResponse,
  scenario: ScenarioPreset | null,
): SimulationFrame {
  const g = snap.grids ?? {};
  const burnState = flattenLayer(g.burn_state);
  const extinguishedCount = burnState
    ? burnState.reduce((acc, v) => acc + (v === 3 ? 1 : 0), 0)
    : 0;
  const affected = snap.burned_cells + snap.active_cells + extinguishedCount;
  const containment = affected > 0 ? 1 - snap.active_cells / affected : 1;

  let assetSurvival = 1;
  if (scenario && scenario.assets.length > 0 && burnState) {
    const safe = scenario.assets.filter(([r, c]) => burnState[cellIdx(r, c)] !== 2).length;
    assetSurvival = safe / scenario.assets.length;
  }

  const totalDrops = snap.units.reduce((acc, u) => acc + (u.drops ?? 0), 0);

  return {
    tick: snap.tick,
    state_version: snap.state_version,
    source: "live_api",
    layers: {
      burn_state: burnState,
      fuel: flattenLayer(g.fuel_load),
      moisture: flattenLayer(g.fuel_moisture),
      elevation: flattenLayer(g.elevation),
      intensity: flattenLayer(g.fire_intensity),
      suppression: flattenLayer(g.suppression),
      firebreak: flattenLayer(g.firebreak),
    },
    units: snap.units ?? [],
    metrics: {
      burned_cells: snap.burned_cells,
      burned_area_ha: snap.burned_cells,
      active_cells: snap.active_cells,
      extinguished_cells: extinguishedCount,
      firebreak_cells: snap.firebreak_cells,
      breach_count: snap.breach_count,
      spot_ignitions: snap.spot_ignitions,
      containment_ratio: containment,
      asset_survival: assetSurvival,
      resource_drops: totalDrops,
      firebreaks_built: snap.firebreak_cells,
    },
  };
}

export function computeLocalRiskMap(frame: SimulationFrame): Float32Array | null {
  const { burn_state: burn, fuel, moisture, firebreak, suppression } = frame.layers;
  if (!burn || !fuel || !moisture) return null;

  const out = new Float32Array(GRID_SIZE * GRID_SIZE);
  const dirs: [number, number][] = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];

  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const i = cellIdx(r, c);
      if ((burn[i] ?? 0) !== 0 || (firebreak && firebreak[i])) {
        out[i] = 0;
        continue;
      }
      let n = 0;
      for (const [dr, dc] of dirs) {
        const rr = r + dr;
        const cc = c + dc;
        if (!inBounds(rr, cc)) continue;
        const b2 = burn[cellIdx(rr, cc)] ?? 0;
        if (b2 === 1) n += 1.0;
        else if (b2 === 2) n += 0.15;
      }
      if (n <= 0) continue;
      const dryness = 1 - (moisture[i] ?? 0.25);
      const wet = suppression ? (suppression[i] ?? 0) : 0;
      out[i] = clamp(n * (fuel[i] ?? 0.5) * dryness * (1 - 0.7 * wet) * 0.55, 0, 1);
    }
  }
  return out;
}

export function normalizeBenchmarkRows(
  data: unknown,
  sourceHint: BenchmarkRow["source"],
): BenchmarkRow[] {
  let rows: Record<string, unknown>[] = [];
  if (Array.isArray(data)) {
    rows = data as Record<string, unknown>[];
  } else if (data && typeof data === "object") {
    const obj = data as Record<string, unknown>;
    if (Array.isArray(obj.results)) rows = obj.results as Record<string, unknown>[];
    else if (Array.isArray(obj.rows)) rows = obj.rows as Record<string, unknown>[];
    else if (obj.policy) rows = [obj];
  }

  return rows.map((r) => ({
    policy: String(r.policy ?? "unknown"),
    burned_area_ha:
      typeof r.burned_area_ha === "number"
        ? r.burned_area_ha
        : typeof r.burned_cells === "number"
          ? r.burned_cells
          : null,
    asset_survival: typeof r.asset_survival === "number" ? r.asset_survival : null,
    resource_drops: typeof r.resource_drops === "number" ? r.resource_drops : null,
    firebreaks_built: typeof r.firebreaks_built === "number" ? r.firebreaks_built : null,
    containment_ratio: typeof r.containment_ratio === "number" ? r.containment_ratio : null,
    tick: typeof r.tick === "number" ? r.tick : null,
    source: sourceHint,
  }));
}

export function normalizeHistoryItem(r: Record<string, unknown>): AdaptionHistoryItem {
  return {
    tick: typeof r.tick === "number" ? r.tick : 0,
    state_version: typeof r.state_version === "number" ? r.state_version : 0,
    accepted: Boolean(r.accepted),
    fallback_used: Boolean(r.fallback_used),
    mode: String(r.mode ?? "unknown"),
    strategy: String(r.directive_strategy ?? r.strategy ?? "UNKNOWN"),
    source: String(r.directive_source ?? r.source ?? "unknown"),
    rationale: String(r.rationale ?? r.outcome_note ?? ""),
    confidence: typeof r.confidence === "number" ? r.confidence : null,
    priority_sectors: Array.isArray(r.priority_sectors) ? r.priority_sectors.map(String) : [],
    priority_assets: Array.isArray(r.priority_assets) ? r.priority_assets.map(String) : [],
    planning_horizon_ticks:
      typeof r.planning_horizon_ticks === "number" ? r.planning_horizon_ticks : null,
    latency_ms: typeof r.latency_ms === "number" ? r.latency_ms : null,
    validation_errors: Array.isArray(r.validation_errors) ? r.validation_errors.map(String) : [],
  };
}

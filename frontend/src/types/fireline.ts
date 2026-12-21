export type PolicyId =
  | "freeburn"
  | "greedy"
  | "risk_aware"
  | "deterministic_optimized"
  | "adaption_guided"
  | "foundry_learned"
  | "adaptive_ppo";

export type LayerKey =
  | "terrain"
  | "fuel"
  | "fire"
  | "burned"
  | "firebreak"
  | "risk"
  | "assets"
  | "units"
  | "routes"
  | "suppression"
  | "gridlines";

export type LayerVisibility = Record<LayerKey, boolean>;

export interface ScenarioPreset {
  id: string;
  name: string;
  description: string;
  seed: number;
  steps: number;
  wind_speed: number;
  wind_dir_deg: number;
  moisture: number;
  ignitions: [number, number][];
  assets: [number, number][];
  asset_ids: string[];
  base_location?: [number, number];
  refill_locations?: [number, number][];
}

export interface RunConfig {
  seed: number;
  steps: number;
  policy: PolicyId;
  wind_speed: number;
  wind_dir_deg: number;
  moisture: number;
}

export interface UnitInfo {
  id: string;
  kind: string;
  row: number;
  col: number;
  speed?: number;
  capacity?: number;
  remaining?: number;
  cooldown?: number;
  drops?: number;
  target?: [number, number] | null;
}

export interface FrameMetrics {
  burned_cells: number;
  burned_area_ha: number;
  active_cells: number;
  extinguished_cells?: number;
  firebreak_cells?: number;
  breach_count?: number;
  spot_ignitions?: number;
  containment_ratio: number;
  asset_survival: number;
  resource_drops: number;
  firebreaks_built: number;
}

export interface RawLayerContainer {
  value?: (number | boolean)[];
  Count?: number;
}

export type RawGridLayer =
  | (number | boolean)[]
  | (number | boolean)[][]
  | RawLayerContainer
  | undefined;

export interface SimulationFrame {
  tick: number;
  state_version?: number;
  source: "local_demo" | "live_api";
  layers: {
    burn_state?: Float32Array | number[];
    fuel?: Float32Array | number[];
    moisture?: Float32Array | number[];
    elevation?: Float32Array | number[];
    intensity?: Float32Array | number[];
    suppression?: Float32Array | number[];
    firebreak?: (number | boolean)[];
  };
  units: UnitInfo[];
  metrics: FrameMetrics;
}

export interface RawDemoFrame {
  tick: number;
  layers?: Record<string, RawGridLayer>;
  units?: UnitInfo[];
  metrics?: Partial<FrameMetrics>;
}

export interface DemoPlaybackFile {
  runs?: Record<string, { frames?: RawDemoFrame[] }>;
}

export interface BenchmarkRow {
  policy: string;
  burned_area_ha: number | null;
  asset_survival: number | null;
  resource_drops: number | null;
  firebreaks_built: number | null;
  containment_ratio: number | null;
  tick: number | null;
  source: "live_api" | "artifact" | "local_demo" | "unknown";
}

export interface AdaptionHistoryItem {
  tick: number;
  state_version: number;
  accepted: boolean;
  fallback_used: boolean;
  mode: string;
  strategy: string;
  source: string;
  rationale: string;
  confidence: number | null;
  priority_sectors: string[];
  priority_assets: string[];
  planning_horizon_ticks: number | null;
  latency_ms: number | null;
  validation_errors: string[];
}

export interface ApiInfo {
  available: boolean;
  base: string;
  schemaVersion: string | null;
  supportsRunsApi: boolean;
}

export interface LiveRunStatus {
  run_id: string;
  status: "created" | "queued" | "running" | "paused" | "completed" | "failed" | "cancelled";
  current_tick: number;
  total_ticks: number;
  progress: number;
  error?: string | null;
}

export interface LiveRunStateResponse {
  scenario_id: string;
  tick: number;
  state_version: number;
  substep: number;
  active_cells: number;
  burned_cells: number;
  firebreak_cells: number;
  breach_count: number;
  spot_ignitions: number;
  units: UnitInfo[];
  grids?: Record<string, number[][]>;
}

export interface LiveRunResult {
  run_id?: string;
  policy: string;
  seed: number;
  tick: number;
  burned_cells: number;
  burned_area_ha: number;
  active_cells: number;
  extinguished_cells: number;
  asset_survival: number;
  containment_ratio: number;
  resource_drops: number;
  firebreak_cells?: number;
  firebreaks_built?: number;
  breach_count?: number;
  spot_ignitions?: number;
}

export interface MissionCompileResponse {
  updated_config: {
    scenario_id: string;
    seed: number;
    steps: number;
    wind_speed: number;
    wind_dir_deg: number;
    moisture: number;
    ignitions: { row: number; col: number }[];
    assets: { row: number; col: number }[];
    asset_ids: string[];
    objectives: {
      asset_protection_weight: number;
      area_containment_weight: number;
      resource_conservation_weight: number;
      priority_assets: string[];
      restricted_kinds: string[];
      max_active_drops_per_tick: number;
      notes: string;
    };
  };
  delta: {
    wind_speed: number | null;
    wind_dir_deg: number | null;
    moisture: number | null;
    rationale: string;
    source: string;
    add_asset_ids: string[];
  };
  fallback_notes: string[];
}

export interface CellCoord {
  r: number;
  c: number;
}

export type PillVariant = "neutral" | "ok" | "warn" | "danger" | "muted";

export interface LearnedPolicyStatus {
  policy: string;
  family: "foundry" | "adaptive";
  available: boolean;
  runnable: boolean;
  torch_available: boolean;
  checkpoint: string | null;
  model_id: string | null;
  origin: "env" | "registry_champion" | "latest_checkpoint" | "none";
  promoted: boolean;
  detail: string;
}

export interface IntelligenceStatus {
  torch_available: boolean;
  registry_present: boolean;
  policies: Record<string, LearnedPolicyStatus>;
  counts: {
    forge_experiments: number;
    foundry_models: number;
    adaptive_models: number;
    foundry_checkpoints: number;
    adaptive_checkpoints: number;
  };
  champion_note: string;
}

export interface ForgeExperiment {
  experiment_id: string;
  name: string | null;
  status: string | null;
  scenario_count: number | null;
  total_episodes: number | null;
  policies: string[] | null;
}

export interface CompareResultRow {
  policy: string;
  mean: Record<string, number>;
  learned_policy: {
    model_id: string | null;
    promoted: boolean;
    active: boolean;
    decisions: number;
    fallbacks: number;
    error: string | null;
  } | null;
}

export interface CompareResponse {
  steps: number;
  seeds: number[];
  results: CompareResultRow[];
  note: string;
}

export interface CheckpointInfo {
  name: string;
  model_id: string;
  created_at: string | null;
  has_weights: boolean;
}

export interface RegistryModel {
  model_id: string;
  status: string;
}

export interface Promotion {
  candidate_model_id: string;
  decision: string;
  decided_at: string;
}

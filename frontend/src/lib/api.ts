import type {
  ApiInfo,
  CheckpointInfo,
  CompareResponse,
  Promotion,
  RegistryModel,
  ForgeExperiment,
  IntelligenceStatus,
  LiveRunResult,
  LiveRunStateResponse,
  LiveRunStatus,
  MissionCompileResponse,
  RunConfig,
  ScenarioPreset,
} from "../types/fireline";

export async function fetchJson<T>(url: string, opts: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
    ...opts,
    headers: {
      Accept: "application/json",
      ...(opts.headers ?? {}),
    },
  });
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data
        ? String((data as { detail: unknown }).detail)
        : `HTTP ${res.status} for ${url}`;
    throw new Error(detail);
  }
  return data as T;
}

export async function detectApi(): Promise<ApiInfo> {
  const candidates = ["", "http://127.0.0.1:8000", "http://localhost:8000"];
  for (const base of candidates) {
    try {
      const data = await fetchJson<{ status?: string; schema_version?: string }>(
        `${base}/api/health`,
        { method: "GET" },
      );
      if (data && data.status === "ok") {
        // Probe whether background /api/runs endpoint is exposed
        let supportsRunsApi = false;
        try {
          await fetchJson(`${base}/api/runs?limit=1`, { method: "GET" });
          supportsRunsApi = true;
        } catch {
          supportsRunsApi = false;
        }
        return {
          available: true,
          base,
          schemaVersion: data.schema_version ?? null,
          supportsRunsApi,
        };
      }
    } catch {
      // try next candidate
    }
  }
  return { available: false, base: "", schemaVersion: null, supportsRunsApi: false };
}

export function buildMissionConfigPayload(scenario: ScenarioPreset, cfg: RunConfig) {
  return {
    scenario_id: scenario.id,
    grid_size: 64,
    cell_size_m: 100.0,
    tick_duration_min: 10.0,
    seed: cfg.seed,
    steps: cfg.steps,
    substeps: 4,
    wind_speed: cfg.wind_speed,
    wind_dir_deg: cfg.wind_dir_deg,
    moisture: cfg.moisture,
    ignitions: scenario.ignitions.map(([row, col]) => ({ row, col })),
    assets: scenario.assets.map(([row, col]) => ({ row, col })),
    asset_ids: scenario.asset_ids,
    provenance: "frontend_mission_setup",
  };
}

export async function runLiveBenchmark(base: string, cfg: RunConfig): Promise<unknown> {
  return fetchJson(`${base}/api/benchmark`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seed: cfg.seed, steps: cfg.steps }),
  });
}

export async function runLiveSingle(base: string, cfg: RunConfig): Promise<LiveRunResult> {
  return fetchJson<LiveRunResult>(`${base}/api/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seed: cfg.seed, steps: cfg.steps, policy: cfg.policy }),
  });
}

export async function createBackgroundRun(
  base: string,
  scenario: ScenarioPreset,
  cfg: RunConfig,
  autoStart = true,
): Promise<{ run_id: string; status: string; message: string }> {
  return fetchJson(`${base}/api/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      scenario: buildMissionConfigPayload(scenario, cfg),
      policy: cfg.policy,
      auto_start: autoStart,
    }),
  });
}

export async function getRunStatus(base: string, runId: string): Promise<LiveRunStatus> {
  return fetchJson<LiveRunStatus>(`${base}/api/runs/${runId}/status`);
}

export async function getRunState(
  base: string,
  runId: string,
  includeGrids = true,
): Promise<LiveRunStateResponse> {
  return fetchJson<LiveRunStateResponse>(
    `${base}/api/runs/${runId}/state?include_grids=${includeGrids ? "true" : "false"}`,
  );
}

export async function getRunResults(base: string, runId: string): Promise<LiveRunResult> {
  return fetchJson<LiveRunResult>(`${base}/api/runs/${runId}/results`);
}

export async function pauseRun(base: string, runId: string): Promise<void> {
  await fetchJson(`${base}/api/runs/${runId}/pause`, { method: "POST" });
}

export async function resumeRun(base: string, runId: string): Promise<void> {
  await fetchJson(`${base}/api/runs/${runId}/resume`, { method: "POST" });
}

export async function cancelRun(base: string, runId: string): Promise<void> {
  await fetchJson(`${base}/api/runs/${runId}/cancel`, { method: "POST" });
}

export async function compileMissionBrief(
  base: string,
  briefText: string,
  scenario: ScenarioPreset,
  cfg: RunConfig,
): Promise<MissionCompileResponse> {
  return fetchJson<MissionCompileResponse>(`${base}/api/mission/compile`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      brief_text: briefText,
      base_config: buildMissionConfigPayload(scenario, cfg),
    }),
  });
}

export async function getIntelligenceStatus(base: string): Promise<IntelligenceStatus> {
  return fetchJson<IntelligenceStatus>(`${base}/api/intelligence/status`);
}

export async function getForgeExperiments(base: string): Promise<ForgeExperiment[]> {
  const res = await fetchJson<{ experiments: ForgeExperiment[] }>(`${base}/api/forge/experiments`);
  return res.experiments;
}

export async function comparePolicies(
  base: string,
  policies: string[],
  cfg: RunConfig,
): Promise<CompareResponse> {
  return fetchJson<CompareResponse>(`${base}/api/intelligence/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      policies,
      seeds: [cfg.seed],
      steps: Math.min(cfg.steps, 96),
      wind_speed: cfg.wind_speed,
      wind_dir_deg: cfg.wind_dir_deg,
      moisture: cfg.moisture,
    }),
  });
}

export async function stepRun(base: string, runId: string): Promise<{ tick: number; status: string }> {
  return fetchJson(`${base}/api/runs/${runId}/step`, { method: "POST" });
}

export async function resetRun(base: string, runId: string): Promise<void> {
  await fetchJson(`${base}/api/runs/${runId}/reset`, { method: "POST" });
}

export async function startRun(base: string, runId: string): Promise<void> {
  await fetchJson(`${base}/api/runs/${runId}/start`, { method: "POST" });
}

export async function getModelRegistry(
  base: string,
  family: "foundry" | "adaptive",
): Promise<{ models: RegistryModel[]; checkpoints: CheckpointInfo[] }> {
  return fetchJson(`${base}/api/${family}/models`);
}

export async function getPromotions(
  base: string,
  family: "foundry" | "adaptive",
): Promise<Promotion[]> {
  const res = await fetchJson<{ promotions: Promotion[] }>(`${base}/api/${family}/promotions`);
  return res.promotions;
}

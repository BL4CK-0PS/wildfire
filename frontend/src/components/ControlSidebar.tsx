import type {
  LayerKey,
  LayerVisibility,
  PolicyId,
  RunConfig,
  ScenarioPreset,
} from "../types/fireline";
import { clamp } from "../lib/normalizers";

interface ControlSidebarProps {
  scenarios: ScenarioPreset[];
  scenario: ScenarioPreset | null;
  config: RunConfig;
  layers: LayerVisibility;
  actionStatus: { text: string; isError: boolean };
  benchmarkBusy: boolean;
  missionBrief: string;
  missionBusy: boolean;
  apiSupportsRuns: boolean;
  apiAvailable: boolean;
  onSelectScenario: (id: string) => void;
  onConfigChange: (patch: Partial<RunConfig>) => void;
  onLoadScenario: () => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStep: () => void;
  onReset: () => void;
  onRunBenchmark: () => void;
  onToggleLayer: (key: LayerKey, checked: boolean) => void;
  onMissionBriefChange: (text: string) => void;
  onCompileMission: () => void;
}

const LAYER_META: { key: LayerKey; label: string; color: string; note?: string }[] = [
  { key: "terrain", label: "Terrain / elevation", color: "#6a7a5f" },
  { key: "fuel", label: "Fuel load", color: "#7a9a5a" },
  { key: "fire", label: "Active fire / intensity", color: "#ff6a3d" },
  { key: "burned", label: "Burned area", color: "#5a3a32" },
  { key: "firebreak", label: "Firebreaks", color: "#d6c17a" },
  { key: "risk", label: "Risk heat (local heuristic)", color: "#f0a05a", note: "UI" },
  { key: "assets", label: "Assets", color: "#7fd3d8" },
  { key: "units", label: "Units", color: "#9bc1ff" },
  { key: "routes", label: "Unit targets / routes", color: "#c9d7ea" },
  { key: "suppression", label: "Suppression / wetness", color: "#6fb7ff" },
  { key: "gridlines", label: "Gridlines", color: "#88938d" },
];

export function ControlSidebar({
  scenarios,
  scenario,
  config,
  layers,
  actionStatus,
  benchmarkBusy,
  missionBrief,
  missionBusy,
  apiSupportsRuns,
  apiAvailable,
  onSelectScenario,
  onConfigChange,
  onLoadScenario,
  onStart,
  onPause,
  onResume,
  onStep,
  onReset,
  onRunBenchmark,
  onToggleLayer,
  onMissionBriefChange,
  onCompileMission,
}: ControlSidebarProps) {
  return (
    <section className="panel col-left" aria-labelledby="controls-heading">
      <div className="panel-header">
        <h2 id="controls-heading">Scenario &amp; Controls</h2>
        <span className="panel-sub">Mission setup</span>
      </div>
      <div className="panel-body">
        <label className="field">
          <span>Scenario</span>
          <select
            value={scenario?.id ?? ""}
            onChange={(e) => onSelectScenario(e.target.value)}
          >
            {scenarios.map((sc) => (
              <option key={sc.id} value={sc.id}>
                {sc.name}
              </option>
            ))}
          </select>
        </label>
        <p className="hint">{scenario?.description ?? "Loading scenario…"}</p>

        <div className="divider" />

        <div className="field-grid">
          <label className="field field-inline">
            <span>Seed</span>
            <input
              type="number"
              min={0}
              max={2147483647}
              step={1}
              value={config.seed}
              onChange={(e) =>
                onConfigChange({
                  seed: clamp(parseInt(e.target.value || "7", 10), 0, 2147483647),
                })
              }
            />
          </label>
          <label className="field field-inline">
            <span>Steps (ticks)</span>
            <input
              type="number"
              min={1}
              max={500}
              step={1}
              value={config.steps}
              onChange={(e) =>
                onConfigChange({
                  steps: clamp(parseInt(e.target.value || "48", 10), 1, 500),
                })
              }
            />
          </label>
          <label className="field field-inline">
            <span>Policy</span>
            <select
              value={config.policy}
              onChange={(e) => onConfigChange({ policy: e.target.value as PolicyId })}
            >
              <option value="freeburn">Free-burn (no suppression)</option>
              <option value="greedy">Greedy (nearest fire)</option>
              <option value="risk_aware">Risk-aware (optimized)</option>
              {apiSupportsRuns && (
                <>
                  <option value="deterministic_optimized">Deterministic optimized</option>
                  <option value="adaption_guided">Adaption guided</option>
                  <option value="foundry_learned">Foundry learned (unpromoted candidate)</option>
                  <option value="adaptive_ppo">Adaptive PPO (unpromoted candidate)</option>
                </>
              )}
            </select>
          </label>
          <label className="field field-inline">
            <span>Wind speed (m/s)</span>
            <input
              type="number"
              min={0}
              max={60}
              step={0.5}
              value={config.wind_speed}
              onChange={(e) =>
                onConfigChange({
                  wind_speed: clamp(parseFloat(e.target.value || "5"), 0, 60),
                })
              }
            />
          </label>
          <label className="field field-inline">
            <span>Wind dir (deg)</span>
            <input
              type="number"
              min={0}
              max={359}
              step={1}
              value={config.wind_dir_deg}
              onChange={(e) =>
                onConfigChange({
                  wind_dir_deg: clamp(parseFloat(e.target.value || "90"), 0, 359),
                })
              }
            />
          </label>
          <label className="field field-inline">
            <span>Moisture</span>
            <input
              type="number"
              min={0.05}
              max={0.8}
              step={0.01}
              value={config.moisture}
              onChange={(e) =>
                onConfigChange({
                  moisture: clamp(parseFloat(e.target.value || "0.25"), 0.05, 0.8),
                })
              }
            />
          </label>
        </div>
        <p className="hint">
          {apiSupportsRuns
            ? "Live /api/runs engine ready. Start launches a real background run with per-tick grid polling."
            : "Scenario values apply to live API runs. Local playback uses the precomputed demo scenario."}
        </p>

        <div className="divider" />

        <div className="btn-row">
          <button className="btn" type="button" onClick={onLoadScenario}>
            Load Scenario
          </button>
          <button className="btn btn-primary" type="button" onClick={onStart}>
            Start
          </button>
        </div>
        <div className="btn-row compact">
          <button className="btn" type="button" onClick={onPause}>
            Pause
          </button>
          <button className="btn" type="button" onClick={onResume}>
            Resume
          </button>
          <button className="btn" type="button" onClick={onStep} title="Advance exactly one 10-min tick">
            Step +1
          </button>
          <button className="btn" type="button" onClick={onReset}>
            Reset
          </button>
        </div>
        <div className="btn-row compact">
          <button
            className="btn btn-ghost"
            type="button"
            disabled={benchmarkBusy}
            onClick={onRunBenchmark}
          >
            {benchmarkBusy ? "Running Benchmark…" : "Run Benchmark (API)"}
          </button>
        </div>
        <p
          className="hint"
          aria-live="polite"
          style={{ color: actionStatus.isError ? "#f2c2b8" : "#bcb7ab" }}
        >
          {actionStatus.text}
        </p>
      </div>

      <div className="panel-header panel-header-sub">
        <h2>Mission Brief</h2>
        <span className="panel-sub">/api/mission/compile</span>
      </div>
      <div className="panel-body">
        <label className="field">
          <span>Update instructions</span>
          <textarea
            rows={2}
            value={missionBrief}
            onChange={(e) => onMissionBriefChange(e.target.value)}
            placeholder="e.g. Wind speed 7.0 east wind, moisture 0.20, prioritize A_NORTH"
          />
        </label>
        <div className="btn-row">
          <button
            className="btn"
            type="button"
            disabled={missionBusy || !apiAvailable || !missionBrief.trim()}
            onClick={onCompileMission}
          >
            {missionBusy ? "Compiling…" : "Apply Mission Brief"}
          </button>
        </div>
      </div>

      <div className="panel-header panel-header-sub">
        <h2>Visualization Layers</h2>
        <span className="panel-sub">64×64 overlays</span>
      </div>
      <div className="panel-body panel-body-tight">
        <div className="layer-list">
          {LAYER_META.map((layer) => (
            <label key={layer.key} className="layer-item">
              <input
                type="checkbox"
                checked={layers[layer.key]}
                onChange={(e) => onToggleLayer(layer.key, e.target.checked)}
              />
              <span className="layer-swatch" style={{ background: layer.color }} />
              <span>{layer.label}</span>
              {layer.note && <span className="layer-note">{layer.note}</span>}
            </label>
          ))}
        </div>
        <p className="hint">
          &ldquo;Risk heat&rdquo; is a local UI visualization derived from the displayed frame.
          It is not the backend trained-risk artifact.
        </p>
      </div>
    </section>
  );
}

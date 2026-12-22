import type { FrameMetrics, ScenarioPreset } from "../types/fireline";
import { TICK_MINUTES, fmtTime } from "../lib/normalizers";

interface MetricsStripProps {
  tick: number;
  metrics: FrameMetrics | null;
  scenario: ScenarioPreset | null;
}

export function MetricsStrip({ tick, metrics, scenario }: MetricsStripProps) {
  const totalAssets = scenario?.assets.length ?? 0;
  const burnedHa = metrics?.burned_area_ha ?? 0;
  const active = metrics?.active_cells ?? 0;
  const contain = metrics?.containment_ratio ?? 1;
  const surv = metrics?.asset_survival ?? 1;
  const safeAssets = Math.round(surv * totalAssets);
  const drops = metrics?.resource_drops ?? 0;
  const breaks = metrics?.firebreaks_built ?? 0;

  const containColor = contain > 0.8 ? "#cfe7c8" : contain > 0.5 ? "#f0deb8" : "#f2c2b8";
  const assetColor = safeAssets === totalAssets ? "#cfe7c8" : "#f2c2b8";

  return (
    <div className="metrics-strip">
      <div className="metric">
        <span className="metric-label">Sim Time</span>
        <span className="metric-value">{fmtTime(tick * TICK_MINUTES)}</span>
      </div>
      <div className="metric">
        <span className="metric-label">Burned Area</span>
        <span className="metric-value">
          {Number.isInteger(burnedHa) ? burnedHa : burnedHa.toFixed(1)} ha
        </span>
      </div>
      <div className="metric">
        <span className="metric-label">Active Front</span>
        <span className="metric-value">{active} cells</span>
      </div>
      <div className="metric">
        <span className="metric-label">Containment</span>
        <span className="metric-value" style={{ color: containColor }}>
          {Math.round(contain * 100)}%
        </span>
      </div>
      <div className="metric">
        <span className="metric-label">Assets Safe</span>
        <span className="metric-value" style={{ color: assetColor }}>
          {safeAssets}/{totalAssets}
        </span>
      </div>
      <div className="metric">
        <span className="metric-label">Drops / Breaks</span>
        <span className="metric-value">
          {drops} / {breaks}
        </span>
      </div>
    </div>
  );
}

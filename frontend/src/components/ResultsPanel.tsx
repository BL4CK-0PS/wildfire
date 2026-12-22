import type { BenchmarkRow, PolicyId } from "../types/fireline";
import { pct, policyLabel } from "../lib/normalizers";

interface ResultsPanelProps {
  sourceTab: "live" | "artifact";
  rows: BenchmarkRow[];
  dataSource: BenchmarkRow["source"] | null;
  activePolicy: PolicyId;
  onSelectTab: (tab: "live" | "artifact") => void;
}

export function ResultsPanel({
  sourceTab,
  rows,
  dataSource,
  activePolicy,
  onSelectTab,
}: ResultsPanelProps) {
  const noteContent = (() => {
    if (dataSource === "live_api") {
      return (
        <>
          Live API benchmark loaded from <code>POST /api/benchmark</code> (real engine output).
          Selected policy: <strong>{policyLabel(activePolicy)}</strong>.
        </>
      );
    }
    if (dataSource === "artifact") {
      return (
        <>
          Saved artifact loaded from <code>/data/benchmark_artifact.json</code> (copied project
          artifact; real engine output).
        </>
      );
    }
    return (
      <>
        Live API mode calls <code>POST /api/benchmark</code> for real engine metrics. No fake
        numbers are shown.
      </>
    );
  })();

  return (
    <div className="panel" aria-labelledby="results-heading">
      <div className="panel-header">
        <h2 id="results-heading">Baseline vs Optimized</h2>
        <span className="panel-sub">Policy comparison</span>
      </div>
      <div className="results-controls">
        <div className="seg" role="radiogroup" aria-label="Result source">
          <button
            className={`seg-btn ${sourceTab === "live" ? "active" : ""}`}
            type="button"
            onClick={() => onSelectTab("live")}
          >
            Live API
          </button>
          <button
            className={`seg-btn ${sourceTab === "artifact" ? "active" : ""}`}
            type="button"
            onClick={() => onSelectTab("artifact")}
          >
            Saved artifact
          </button>
        </div>
      </div>
      <div className="results-note">{noteContent}</div>
      <div className="table-wrap">
        <table className="results-table">
          <thead>
            <tr>
              <th>Policy</th>
              <th>Burned (ha)</th>
              <th>Asset survival</th>
              <th>Drops</th>
              <th>Firebreaks</th>
              <th>Containment</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="muted">
                  No benchmark loaded yet. Click &ldquo;Run Benchmark (API)&rdquo; or switch to
                  &ldquo;Saved artifact&rdquo;.
                </td>
              </tr>
            ) : (
              rows.map((r) => (
                <tr key={r.policy} className={r.policy === activePolicy ? "active-row" : ""}>
                  <td>{policyLabel(r.policy)}</td>
                  <td>{r.burned_area_ha == null ? "n/a" : r.burned_area_ha.toFixed(2)}</td>
                  <td>{r.asset_survival == null ? "n/a" : pct(r.asset_survival)}</td>
                  <td>{r.resource_drops ?? "n/a"}</td>
                  <td>{r.firebreaks_built ?? "n/a"}</td>
                  <td>{r.containment_ratio == null ? "n/a" : pct(r.containment_ratio)}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

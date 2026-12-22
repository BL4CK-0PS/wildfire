import type { ApiInfo } from "../types/fireline";

interface SystemNotesPanelProps {
  apiInfo: ApiInfo;
  activeRunId: string | null;
}

export function SystemNotesPanel({ apiInfo, activeRunId }: SystemNotesPanelProps) {
  return (
    <div className="panel" aria-labelledby="notes-heading">
      <div className="panel-header">
        <h2 id="notes-heading">Run / System Notes</h2>
        <span className="panel-sub">Integration status</span>
      </div>
      <div className="panel-body">
        <div className="scenario-meta">
          <div>
            <dt>Frontend stack</dt>
            <dd>React 19 + Bun + TypeScript</dd>
          </div>
          <div>
            <dt>Backend endpoints</dt>
            <dd>
              {apiInfo.supportsRunsApi
                ? "/api/runs, /state, /mission/compile, /benchmark"
                : "/api/health, /api/run, /api/benchmark"}
            </dd>
          </div>
          <div>
            <dt>State/timeline API</dt>
            <dd>{apiInfo.supportsRunsApi ? "Connected (live polling)" : "Local demo fallback"}</dd>
          </div>
          <div>
            <dt>Active run ID</dt>
            <dd>{activeRunId ? `${activeRunId.slice(0, 8)}…` : "None"}</dd>
          </div>
          <div>
            <dt>Physics ownership</dt>
            <dd>Backend kernel (UI does not simulate)</dd>
          </div>
        </div>
        <p className="hint">
          Offline-capable dashboard. Zero CDN assets. Real engine simulation runs via FastAPI when
          online; falls back transparently to labeled local demo playback offline.
        </p>
      </div>
    </div>
  );
}

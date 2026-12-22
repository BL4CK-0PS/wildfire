import type { AdaptionHistoryItem } from "../types/fireline";

interface AdaptionPanelProps {
  items: AdaptionHistoryItem[];
  metaLabel: string;
  note: string;
  isDemo: boolean;
}

export function AdaptionPanel({ items, metaLabel, note, isDemo }: AdaptionPanelProps) {
  const last = items.length > 0 ? items[items.length - 1] : null;
  const badge = isDemo ? "DEMO FORMAT" : "TRACE RECORD";

  const rationaleParts: string[] = [];
  if (last?.rationale) rationaleParts.push(last.rationale);
  if (last?.priority_sectors.length) {
    rationaleParts.push(`Priority sectors: ${last.priority_sectors.join(", ")}.`);
  }
  if (last?.priority_assets.length) {
    rationaleParts.push(`Priority assets: ${last.priority_assets.join(", ")}.`);
  }
  if (note) rationaleParts.push(note);

  return (
    <div className="panel" aria-labelledby="adaption-heading">
      <div className="panel-header">
        <h2 id="adaption-heading">Adaption Directive &amp; History</h2>
        <span className="panel-sub">Tactical AI trace</span>
      </div>
      <div className="directive-summary">
        <div className="directive-card">
          <span className="label">Current status</span>
          <div className="value">
            {last ? (
              <>
                <span className={`tag ${last.accepted ? "tag-ok" : "tag-warn"}`}>
                  {last.strategy}
                </span>{" "}
                <span className="muted-inline">
                  ({badge} · {last.mode}
                  {last.fallback_used ? " · fallback" : ""})
                </span>
              </>
            ) : (
              "No directive records available."
            )}
          </div>
          <p className="rationale">{rationaleParts.join(" ")}</p>
        </div>
      </div>
      <div className="panel-header panel-header-sub">
        <h2>Decision history</h2>
        <span className="panel-sub">{metaLabel}</span>
      </div>
      <div className="history-list">
        {items.length === 0 ? (
          <div className="history-item muted">No directive history records.</div>
        ) : (
          [...items].reverse().map((item, idx) => (
            <div key={`${item.tick}-${item.state_version}-${idx}`} className="history-item">
              <div className="history-top">
                <span className="history-strategy">{item.strategy}</span>
                <span className="history-time">
                  tick {item.tick} · v{item.state_version}
                </span>
              </div>
              <div className="history-meta">
                {item.mode} · {item.fallback_used ? "fallback" : "accepted"}
                {item.latency_ms != null ? ` · ${item.latency_ms.toFixed(2)}ms` : ""}
              </div>
              <div className="history-rationale">{item.rationale || "(no rationale)"}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

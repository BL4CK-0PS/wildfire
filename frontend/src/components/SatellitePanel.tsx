import { fmtAge, fmtUtc } from "../lib/satellite";
import type { Feeds } from "../lib/useFeeds";

export function SatellitePanel({ feeds, available }: { feeds: Feeds; available: boolean }) {
  const { satellite: st, hotspots, totalHotspots, satError, busy } = feeds;
  const ended = st?.source_availability.filter((s) => s.current === false) ?? [];
  const note = !available
    ? "Backend API offline. Satellite observations are not simulated locally."
    : satError ??
      (st && !st.api_configured
        ? "Set NASA_FIRMS_MAP_KEY on the backend server and restart to enable live FIRMS ingestion."
        : st?.error ?? (st ? `Sources: ${st.sources.join(", ")}.` : "Checking satellite status…"));

  return (
    <div className="panel" aria-labelledby="satellite-heading">
      <div className="panel-header">
        <h2 id="satellite-heading">Satellite Intelligence</h2>
        <span className="panel-sub">{available ? st?.state_label ?? "CHECKING" : "OFFLINE"}</span>
      </div>
      <div className="panel-body">
        <div className="scenario-meta">
          <div>
            <dt>Latest pass (UTC)</dt>
            <dd>
              {st?.latest_observation_utc
                ? `${fmtUtc(st.latest_observation_utc)} (${fmtAge(st.observation_age_minutes)})`
                : "None"}
            </dd>
          </div>
          <div>
            <dt>Last fetch (UTC)</dt>
            <dd>{fmtUtc(st?.last_successful_ingestion?.finished_at)}</dd>
          </div>
          <div>
            <dt>Stored observations</dt>
            <dd>{st ? `${st.observation_count_in_bbox} in bbox / ${st.observation_count} total` : "—"}</dd>
          </div>
        </div>
        <div className="btn-row compact">
          <select aria-label="Time window" value={feeds.hours} onChange={(e) => feeds.setHours(e.target.value)}>
            <option value="">All stored</option>
            <option value="24">Last 24 h</option>
            <option value="72">Last 72 h</option>
          </select>
          <select aria-label="Satellite" value={feeds.satFilter} onChange={(e) => feeds.setSatFilter(e.target.value)}>
            <option value="">All satellites</option>
            <option value="Suomi NPP">Suomi NPP</option>
            <option value="NOAA-20">NOAA-20</option>
            <option value="NOAA-21">NOAA-21</option>
          </select>
          <button
            className="btn"
            type="button"
            onClick={feeds.pollSatellite}
            disabled={!available || busy.sat || !st?.api_configured}
          >
            {busy.sat ? "Refreshing…" : "Refresh FIRMS"}
          </button>
        </div>
        <p className="hint" role="status">
          {note}
          {ended.map((s) => ` ⚠ ${s.source}: no FIRMS data after ${s.max_date}.`)}
        </p>
        <p className="hint">
          {totalHotspots} detection(s) match. VIIRS pixels are ~375 m and are not mapped onto simulation cells.
        </p>
        <ul className="feed-list">
          {hotspots.slice(0, 50).map((o) => (
            <li key={o.observation_id}>
              <strong>
                {o.satellite} · {o.confidence ?? "?"}
              </strong>
              <span>
                {fmtUtc(o.acq_timestamp_utc)} · {o.latitude.toFixed(4)}°N, {o.longitude.toFixed(4)}°E · FRP{" "}
                {o.frp == null ? "n/a" : `${o.frp.toFixed(1)} MW`}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

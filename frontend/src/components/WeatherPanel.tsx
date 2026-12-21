import { fmtAge, fmtUtc } from "../lib/satellite";
import type { Feeds } from "../lib/useFeeds";
import type { RunConfig } from "../types/fireline";

interface WeatherPanelProps {
  feeds: Feeds;
  available: boolean;
  /** Copy the observed wind into the scenario; only the user triggers this. */
  onUseWind: (patch: Partial<RunConfig>) => void;
}

export function WeatherPanel({ feeds, available, onUseWind }: WeatherPanelProps) {
  const { weather: st, wxError, busy } = feeds;
  const cur = st?.current;
  const value = (v: number | null | undefined, digits: number, unit: string) =>
    v == null ? "—" : `${v.toFixed(digits)}${unit}`;
  const canUse = cur?.wind_speed_ms != null && cur.wind_direction_deg != null;

  return (
    <div className="panel" aria-labelledby="weather-heading">
      <div className="panel-header">
        <h2 id="weather-heading">Weather Conditions</h2>
        <span className="panel-sub">{available ? st?.state_label ?? "CHECKING" : "OFFLINE"}</span>
      </div>
      <div className="panel-body">
        <div className="scenario-meta">
          <div>
            <dt>Temperature / humidity</dt>
            <dd>
              {value(cur?.temperature_c, 1, " °C")} · {value(cur?.relative_humidity_pct, 0, "%")}
            </dd>
          </div>
          <div>
            <dt>Wind (10 m)</dt>
            <dd>
              {value(cur?.wind_speed_ms, 1, " m/s")} @ {value(cur?.wind_direction_deg, 0, "°")}
            </dd>
          </div>
          <div>
            <dt>Precipitation</dt>
            <dd>{value(cur?.precipitation_mm, 1, " mm")}</dd>
          </div>
          <div>
            <dt>Observed (UTC)</dt>
            <dd>{cur ? `${fmtUtc(cur.observed_at_utc)} (${fmtAge(st?.age_minutes)})` : "None"}</dd>
          </div>
        </div>
        <div className="btn-row compact">
          <button className="btn" type="button" onClick={feeds.pollWeather} disabled={!available || busy.wx}>
            {busy.wx ? "Refreshing…" : "Refresh Weather"}
          </button>
          <button
            className="btn btn-ghost"
            type="button"
            disabled={!canUse}
            title="Set the scenario wind speed and direction from this observation"
            onClick={() =>
              canUse &&
              onUseWind({
                wind_speed: Math.min(60, Math.max(0, cur.wind_speed_ms!)),
                wind_dir_deg: ((cur.wind_direction_deg! % 360) + 360) % 360,
              })
            }
          >
            Use wind in scenario
          </button>
        </div>
        {(wxError ?? st?.error) && (
          <p className="hint" role="alert">
            {wxError ?? st?.error}
          </p>
        )}
        <ul className="feed-list">
          {st?.forecast.slice(0, 6).map((r) => (
            <li key={r.record_id}>
              <strong>Forecast {fmtUtc(r.observed_at_utc)}</strong>
              <span>
                {value(r.temperature_c, 0, " °C")} · {value(r.relative_humidity_pct, 0, "%")} ·{" "}
                {value(r.wind_speed_ms, 1, " m/s")}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

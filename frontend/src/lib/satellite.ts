/** Satellite / weather / imagery types, API calls and pure map math (EPSG:4326 plate carrée). */
import { fetchJson } from "./api";

export interface Bbox {
  west: number;
  south: number;
  east: number;
  north: number;
}

export interface SatelliteStatus {
  api_configured: boolean;
  provider_reachable: boolean | null;
  state: string;
  state_label: string;
  observation_freshness: string;
  latest_observation_utc: string | null;
  observation_age_minutes: number | null;
  last_successful_ingestion: { finished_at: string | null } | null;
  observation_count: number;
  observation_count_in_bbox: number;
  sources: string[];
  source_availability: { source: string; current: boolean | null; max_date: string | null }[];
  default_bbox: Bbox;
  error: string | null;
}

export interface Hotspot {
  observation_id: string;
  satellite: string;
  latitude: number;
  longitude: number;
  acq_date: string;
  acq_timestamp_utc: string;
  frp: number | null;
  scan: number | null;
  track: number | null;
  confidence: string | null;
}

export interface WeatherRecord {
  record_id: string;
  observed_at_utc: string;
  temperature_c: number | null;
  relative_humidity_pct: number | null;
  precipitation_mm: number | null;
  wind_speed_ms: number | null;
  wind_direction_deg: number | null;
}

export interface WeatherStatus {
  state: string;
  state_label: string;
  age_minutes: number | null;
  current: WeatherRecord | null;
  forecast: WeatherRecord[];
  error: string | null;
}

export interface TileMatrix {
  level: number;
  top_left_lon: number;
  top_left_lat: number;
  matrix_width: number;
  matrix_height: number;
  deg_per_px: number;
  tile_span_deg: number;
}

export interface DateRange {
  start: string;
  end: string;
  period: string;
}

export interface ImageryProduct {
  id: string;
  name: string;
  available: boolean;
  latest_date: string;
  tile_matrices?: TileMatrix[];
  date_ranges?: DateRange[];
}

export interface ImageryCatalog {
  default_product: string | null;
  products: ImageryProduct[];
}

export const DEFAULT_BBOX: Bbox = { west: 76.45, south: 11.15, east: 76.95, north: 11.55 };

export const getSatelliteStatus = (base: string) =>
  fetchJson<SatelliteStatus>(`${base}/api/satellite/status`);

export async function getHotspots(
  base: string,
  hours: string,
  satellite: string,
): Promise<{ observations: Hotspot[]; total_matching: number }> {
  const params = new URLSearchParams({ limit: "1000" });
  if (hours) params.set("hours", hours);
  if (satellite) params.set("satellite", satellite);
  return fetchJson(`${base}/api/satellite/observations?${params}`);
}

export const refreshSatellite = (base: string) =>
  fetchJson<{ status: string }>(`${base}/api/satellite/refresh`, { method: "POST" });

export const getWeather = (base: string) => fetchJson<WeatherStatus>(`${base}/api/weather/current`);

export const refreshWeather = (base: string) =>
  fetchJson<{ status: string }>(`${base}/api/weather/refresh`, { method: "POST" });

export const getImageryCatalog = (base: string) =>
  fetchJson<ImageryCatalog>(`${base}/api/satellite/imagery/products`);

export const tileUrl = (base: string, product: string, day: string, z: number, r: number, c: number) =>
  `${base}/api/satellite/imagery/tiles/${encodeURIComponent(product)}/${day}/${z}/${r}/${c}`;

export function statePill(state: string | undefined): "ok" | "warn" | "danger" | "muted" {
  if (state === "recent") return "ok";
  if (state === "delayed" || state === "stale") return "warn";
  if (state === "offline" || state === "auth_error") return "danger";
  return "muted";
}

export function fmtUtc(iso: string | null | undefined): string {
  if (!iso) return "None";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : `${d.toISOString().slice(0, 16).replace("T", " ")}Z`;
}

export function fmtAge(minutes: number | null | undefined): string {
  if (minutes == null) return "age unknown";
  if (minutes < 90) return `${Math.round(minutes)} min ago`;
  if (minutes < 48 * 60) return `${(minutes / 60).toFixed(1)} h ago`;
  return `${Math.round(minutes / 1440)} d ago`;
}

// ---- date availability -------------------------------------------------------
const DAY_MS = 86_400_000;

function parseDay(s: string): number {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  return m ? Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : Number.NaN;
}

function periodDays(r: DateRange): number {
  const m = /^P(\d+)D$/.exec(r.period || "P1D");
  return m ? Math.max(1, Number(m[1])) : 1;
}

/** Nearest date with imagery before (dir = -1) or after (dir = 1) `day`, or null. */
export function adjacentDate(ranges: DateRange[], day: string, dir: -1 | 1): string | null {
  const t = parseDay(day);
  if (Number.isNaN(t)) return null;
  let best: number | null = null;
  for (const r of ranges) {
    const s = parseDay(r.start);
    const e = parseDay(r.end);
    const step = periodDays(r) * DAY_MS;
    if (dir < 0) {
      if (s >= t) continue;
      const c = s + Math.floor((Math.min(e, t - DAY_MS) - s) / step) * step;
      if (best === null || c > best) best = c;
    } else {
      if (e <= t) continue;
      const c = s + Math.ceil((Math.max(s, t + DAY_MS) - s) / step) * step;
      if (c <= e && (best === null || c < best)) best = c;
    }
  }
  return best === null ? null : new Date(best).toISOString().slice(0, 10);
}

// ---- map math ----------------------------------------------------------------
export interface MapView {
  cx: number;
  cy: number;
  /** degrees per canvas pixel */
  dpp: number;
}

export function fitView(bbox: Bbox, width: number, height: number): MapView {
  return {
    cx: (bbox.west + bbox.east) / 2,
    cy: (bbox.south + bbox.north) / 2,
    dpp: Math.max(((bbox.east - bbox.west) * 1.15) / width, ((bbox.north - bbox.south) * 1.15) / height),
  };
}

export function viewBounds(v: MapView, width: number, height: number): Bbox {
  return {
    west: v.cx - (v.dpp * width) / 2,
    east: v.cx + (v.dpp * width) / 2,
    south: v.cy - (v.dpp * height) / 2,
    north: v.cy + (v.dpp * height) / 2,
  };
}

/** Zoom by `factor` keeping the geographic point under canvas pixel (px, py) fixed. */
export function zoomAt(v: MapView, factor: number, px: number, py: number, width: number, height: number): MapView {
  const lon = v.cx + (px - width / 2) * v.dpp;
  const lat = v.cy - (py - height / 2) * v.dpp;
  const dpp = Math.min(0.08, Math.max(0.0002, v.dpp * factor));
  return { dpp, cx: lon - (px - width / 2) * dpp, cy: lat + (py - height / 2) * dpp };
}

/** Coarsest matrix that is at least as fine as the view (or the finest one available). */
export function chooseMatrix(matrices: TileMatrix[], dpp: number): TileMatrix | undefined {
  return matrices.find((m) => m.deg_per_px <= dpp) ?? matrices[matrices.length - 1];
}

export interface TileRect {
  z: number;
  row: number;
  col: number;
  x: number;
  y: number;
  size: number;
}

export function visibleTiles(m: TileMatrix, v: MapView, width: number, height: number, max = 64): TileRect[] {
  const b = viewBounds(v, width, height);
  const span = m.tile_span_deg;
  const clamp = (n: number, hi: number) => Math.min(hi, Math.max(0, n));
  const c0 = clamp(Math.floor((b.west - m.top_left_lon) / span), m.matrix_width - 1);
  const c1 = clamp(Math.floor((b.east - m.top_left_lon) / span - 1e-9), m.matrix_width - 1);
  const r0 = clamp(Math.floor((m.top_left_lat - b.north) / span), m.matrix_height - 1);
  const r1 = clamp(Math.floor((m.top_left_lat - b.south) / span - 1e-9), m.matrix_height - 1);
  if ((c1 - c0 + 1) * (r1 - r0 + 1) > max) return [];
  const out: TileRect[] = [];
  for (let row = r0; row <= r1; row++) {
    for (let col = c0; col <= c1; col++) {
      out.push({
        z: m.level,
        row,
        col,
        x: (m.top_left_lon + col * span - b.west) / v.dpp,
        y: (b.north - (m.top_left_lat - row * span)) / v.dpp,
        size: span / v.dpp,
      });
    }
  }
  return out;
}

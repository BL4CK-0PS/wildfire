import { useCallback, useEffect, useState } from "react";
import type { ApiInfo } from "../types/fireline";
import {
  getHotspots,
  getSatelliteStatus,
  getWeather,
  refreshSatellite,
  refreshWeather,
  type Hotspot,
  type SatelliteStatus,
  type WeatherStatus,
} from "./satellite";

const POLL_MS = 60_000;
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Live FIRMS + Open-Meteo feeds. Offline or unconfigured feeds are reported, never faked. */
export function useFeeds(apiInfo: ApiInfo) {
  const [satellite, setSatellite] = useState<SatelliteStatus | null>(null);
  const [hotspots, setHotspots] = useState<Hotspot[]>([]);
  const [totalHotspots, setTotalHotspots] = useState(0);
  const [weather, setWeather] = useState<WeatherStatus | null>(null);
  const [satError, setSatError] = useState<string | null>(null);
  const [wxError, setWxError] = useState<string | null>(null);
  const [hours, setHours] = useState("");
  const [satFilter, setSatFilter] = useState("");
  const [busy, setBusy] = useState({ sat: false, wx: false });
  const { available, base } = apiInfo;

  const loadSatellite = useCallback(async () => {
    if (!available) return;
    try {
      const [status, obs] = await Promise.all([getSatelliteStatus(base), getHotspots(base, hours, satFilter)]);
      setSatellite(status);
      setHotspots(obs.observations);
      setTotalHotspots(obs.total_matching);
      setSatError(null);
    } catch (e) {
      setSatError(message(e));
    }
  }, [available, base, hours, satFilter]);

  const loadWeather = useCallback(async () => {
    if (!available) return;
    try {
      setWeather(await getWeather(base));
      setWxError(null);
    } catch (e) {
      setWxError(message(e));
    }
  }, [available, base]);

  useEffect(() => {
    loadSatellite();
    loadWeather();
    const id = setInterval(() => {
      loadSatellite();
      loadWeather();
    }, POLL_MS);
    return () => clearInterval(id);
  }, [loadSatellite, loadWeather]);

  const pollSatellite = useCallback(async () => {
    setBusy((b) => ({ ...b, sat: true }));
    try {
      await refreshSatellite(base);
      await loadSatellite();
    } catch (e) {
      await loadSatellite();
      setSatError(`Refresh failed: ${message(e)}`);
    } finally {
      setBusy((b) => ({ ...b, sat: false }));
    }
  }, [base, loadSatellite]);

  const pollWeather = useCallback(async () => {
    setBusy((b) => ({ ...b, wx: true }));
    try {
      await refreshWeather(base);
      await loadWeather();
    } catch (e) {
      await loadWeather();
      setWxError(`Refresh failed: ${message(e)}`);
    } finally {
      setBusy((b) => ({ ...b, wx: false }));
    }
  }, [base, loadWeather]);

  return {
    satellite,
    hotspots,
    totalHotspots,
    weather,
    satError,
    wxError,
    hours,
    setHours,
    satFilter,
    setSatFilter,
    busy,
    pollSatellite,
    pollWeather,
  };
}

export type Feeds = ReturnType<typeof useFeeds>;

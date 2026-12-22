import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AdaptionHistoryItem,
  ApiInfo,
  BenchmarkRow,
  CellCoord,
  DemoPlaybackFile,
  LayerKey,
  LayerVisibility,
  PillVariant,
  PolicyId,
  RunConfig,
  ScenarioPreset,
  SimulationFrame,
} from "./types/fireline";
import {
  cancelRun,
  compileMissionBrief,
  createBackgroundRun,
  detectApi,
  fetchJson,
  getRunResults,
  getRunState,
  getRunStatus,
  pauseRun,
  resetRun,
  resumeRun,
  startRun,
  stepRun,
  runLiveBenchmark,
  runLiveSingle,
} from "./lib/api";
import {
  normalizeBenchmarkRows,
  normalizeDemoFrame,
  normalizeHistoryItem,
  normalizeLiveSnapshot,
  policyLabel,
} from "./lib/normalizers";
import { TopBar } from "./components/TopBar";
import { ControlSidebar } from "./components/ControlSidebar";
import { MetricsStrip } from "./components/MetricsStrip";
import { GridCanvas } from "./components/GridCanvas";
import { InspectPanel } from "./components/InspectPanel";
import { TimelineBar } from "./components/TimelineBar";
import { ResultsPanel } from "./components/ResultsPanel";
import { AdaptionPanel } from "./components/AdaptionPanel";
import { SystemNotesPanel } from "./components/SystemNotesPanel";
import { IntelligencePanel } from "./components/IntelligencePanel";
import { SatellitePanel } from "./components/SatellitePanel";
import { SatelliteMap } from "./components/SatelliteMap";
import { WeatherPanel } from "./components/WeatherPanel";
import { useFeeds } from "./lib/useFeeds";
import { Tabs } from "./components/Tabs";
import { statePill } from "./lib/satellite";
import "./index.css";

const DEFAULT_LAYERS: LayerVisibility = {
  terrain: true,
  fuel: false,
  fire: true,
  burned: true,
  firebreak: true,
  risk: false,
  assets: true,
  units: true,
  routes: false,
  suppression: true,
  gridlines: false,
};

const DEFAULT_CONFIG: RunConfig = {
  seed: 7,
  steps: 48,
  policy: "risk_aware",
  wind_speed: 5.0,
  wind_dir_deg: 90,
  moisture: 0.25,
};

export function App() {
  const [apiInfo, setApiInfo] = useState<ApiInfo>({
    available: false,
    base: "",
    schemaVersion: null,
    supportsRunsApi: false,
  });
  const [scenarios, setScenarios] = useState<ScenarioPreset[]>([]);
  const [scenario, setScenario] = useState<ScenarioPreset | null>(null);
  const [config, setConfig] = useState<RunConfig>(DEFAULT_CONFIG);
  const [layers, setLayers] = useState<LayerVisibility>(DEFAULT_LAYERS);

  const [demoRuns, setDemoRuns] = useState<Record<string, SimulationFrame[]>>({});
  const [frames, setFrames] = useState<SimulationFrame[]>([]);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(800);
  const [frameSourceLabel, setFrameSourceLabel] = useState("FRAME: LOCAL DEMO");

  const [selectedCell, setSelectedCell] = useState<CellCoord | null>(null);
  const [hoverCell, setHoverCell] = useState<CellCoord | null>(null);

  const [modePill, setModePill] = useState<{ text: string; variant: PillVariant }>({
    text: "MODE: LOCAL DEMO",
    variant: "muted",
  });
  const [simPill, setSimPill] = useState<{ text: string; variant: PillVariant }>({
    text: "SIM: IDLE",
    variant: "muted",
  });
  const [actionStatus, setActionStatus] = useState({
    text: "Loading local dashboard data…",
    isError: false,
  });
  const [bannerText, setBannerText] = useState<string>(
    "Local demo playback active. Detecting backend API…",
  );
  const [timelineHint, setTimelineHint] = useState<string>(
    "Timeline scrubs local demo frames. Start a live run when backend /api/runs is online.",
  );

  // Live run tracking
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const lastPolledTickRef = useRef<number>(-1);

  // Benchmark / results
  const [resultsTab, setResultsTab] = useState<"live" | "artifact">("live");
  const [liveBenchmarkRows, setLiveBenchmarkRows] = useState<BenchmarkRow[]>([]);
  const [artifactBenchmarkRows, setArtifactBenchmarkRows] = useState<BenchmarkRow[]>([]);
  const [benchmarkBusy, setBenchmarkBusy] = useState(false);

  // Adaption history
  const [historyItems, setHistoryItems] = useState<AdaptionHistoryItem[]>([]);
  const [historyMeta, setHistoryMeta] = useState("Loading…");
  const [historyNote, setHistoryNote] = useState("");
  const [historyIsDemo, setHistoryIsDemo] = useState(true);

  // Mission brief adaptation
  const [missionBrief, setMissionBrief] = useState("");
  const [missionBusy, setMissionBusy] = useState(false);

  const currentFrame = frames[frameIndex] ?? null;

  const feeds = useFeeds(apiInfo);
  const [mapMode, setMapMode] = useState<"grid" | "satellite">("grid");
  const feedPill = (label: string, st: { state: string; state_label: string } | null) => ({
    text: `${label}: ${apiInfo.available ? st?.state_label ?? "CHECKING" : "OFFLINE"}`,
    variant: (apiInfo.available ? statePill(st?.state) : "danger") as PillVariant,
  });

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const loadDemoFramesForPolicy = useCallback(
    (policy: PolicyId, runsMap?: Record<string, SimulationFrame[]>) => {
      const map = runsMap ?? demoRuns;
      const list = map[policy] ?? map.risk_aware ?? [];
      setFrames(list);
      setFrameIndex(0);
      setFrameSourceLabel("FRAME: LOCAL DEMO");
    },
    [demoRuns],
  );

  // Initial data bootstrap + API detection
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [scData, demoData] = await Promise.all([
          fetchJson<{ scenarios?: ScenarioPreset[] }>("/data/scenarios.json"),
          fetchJson<DemoPlaybackFile>("/data/demo_playback.json"),
        ]);
        if (cancelled) return;

        const list = scData.scenarios ?? [];
        setScenarios(list);
        const first = list[0] ?? null;
        if (first) {
          setScenario(first);
          setConfig({
            seed: first.seed,
            steps: first.steps,
            policy: "risk_aware",
            wind_speed: first.wind_speed,
            wind_dir_deg: first.wind_dir_deg,
            moisture: first.moisture,
          });
        }

        const normalizedRuns: Record<string, SimulationFrame[]> = {};
        if (demoData.runs) {
          for (const [k, v] of Object.entries(demoData.runs)) {
            normalizedRuns[k] = (v.frames ?? []).map(normalizeDemoFrame);
          }
        }
        setDemoRuns(normalizedRuns);
        const initialFrames = normalizedRuns.risk_aware ?? [];
        setFrames(initialFrames);
        setFrameIndex(0);
        setSimPill({ text: "SIM: READY (DEMO)", variant: "neutral" });
        setModePill({ text: "MODE: LOCAL DEMO PLAYBACK", variant: "muted" });

        // Artifact benchmark (optional)
        try {
          const art = await fetchJson<unknown>("/data/benchmark_artifact.json");
          if (!cancelled) setArtifactBenchmarkRows(normalizeBenchmarkRows(art, "artifact"));
        } catch {
          // optional
        }

        // Adaption history artifact -> demo fallback
        try {
          const trace = await fetchJson<{ trace_seed_7?: Record<string, unknown>[] }>(
            "/data/adaption_trace_artifact.json",
          );
          if (!cancelled && trace.trace_seed_7 && trace.trace_seed_7.length > 0) {
            setHistoryItems(trace.trace_seed_7.map(normalizeHistoryItem));
            setHistoryMeta("Project artifact (seed 7)");
            setHistoryNote(
              `Loaded ${trace.trace_seed_7.length} trace records from /data/adaption_trace_artifact.json.`,
            );
            setHistoryIsDemo(false);
          } else {
            throw new Error("empty trace");
          }
        } catch {
          try {
            const demo = await fetchJson<{
              note?: string;
              items?: Record<string, unknown>[];
            }>("/data/adaption_history_demo.json");
            if (!cancelled) {
              setHistoryItems((demo.items ?? []).map(normalizeHistoryItem));
              setHistoryMeta("Demo sample (no live trace)");
              setHistoryNote(demo.note ?? "Demo history sample.");
              setHistoryIsDemo(true);
            }
          } catch {
            if (!cancelled) {
              setHistoryItems([]);
              setHistoryMeta("Unavailable");
            }
          }
        }
      } catch (err) {
        if (!cancelled) {
          setActionStatus({
            text: `Failed to load local dashboard data: ${err instanceof Error ? err.message : String(err)}`,
            isError: true,
          });
        }
        return;
      }

      // Non-blocking API probe
      const info = await detectApi();
      if (cancelled) return;
      setApiInfo(info);
      if (info.available && info.supportsRunsApi) {
        setBannerText(
          "Backend API connected (/api/runs, /state, /mission/compile, /benchmark). Start launches real background simulations with per-tick 64×64 grid polling.",
        );
        setTimelineHint(
          "When you click Start, live frames stream directly from the FastAPI SimulationKernel.",
        );
        setActionStatus({
          text: "Live backend ready. Run a simulation, compile a mission brief, or run benchmark.",
          isError: false,
        });
      } else if (info.available) {
        setBannerText(
          "Backend API connected (legacy /api/health, /api/run, /api/benchmark). Map uses labeled local demo playback.",
        );
        setActionStatus({
          text: "Legacy API detected. Live benchmark and single-run summary are available.",
          isError: false,
        });
      } else {
        setBannerText(
          "Local demo playback active (API offline). Start FastAPI (uvicorn fireline.api:app --port 8000) for live simulation, mission adaptation, and benchmarks.",
        );
        setActionStatus({
          text: "API offline. Local demo playback is ready.",
          isError: false,
        });
      }
    }
    boot();
    return () => {
      cancelled = true;
      stopPolling();
    };
  }, [stopPolling]);

  // Demo playback timer
  useEffect(() => {
    if (!playing || activeRunId) return;
    if (frames.length === 0) return;
    const id = setInterval(() => {
      setFrameIndex((prev) => {
        if (prev >= frames.length - 1) {
          setPlaying(false);
          setSimPill({ text: "SIM: COMPLETE (DEMO)", variant: "neutral" });
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => clearInterval(id);
  }, [playing, speedMs, frames.length, activeRunId]);

  const handleSelectScenario = (id: string) => {
    const sc = scenarios.find((s) => s.id === id);
    if (!sc) return;
    setScenario(sc);
    setConfig((prev) => ({
      ...prev,
      seed: sc.seed,
      steps: sc.steps,
      wind_speed: sc.wind_speed,
      wind_dir_deg: sc.wind_dir_deg,
      moisture: sc.moisture,
    }));
    setActionStatus({ text: `Scenario selected: ${sc.name}.`, isError: false });
  };

  const handleConfigChange = (patch: Partial<RunConfig>) => {
    setConfig((prev) => {
      const next = { ...prev, ...patch };
      if (patch.policy && !activeRunId) {
        loadDemoFramesForPolicy(patch.policy);
        setActionStatus({
          text: `Policy set to ${policyLabel(patch.policy)}.`,
          isError: false,
        });
      }
      return next;
    });
  };

  const handleLoadScenario = async () => {
    stopPolling();
    setPlaying(false);
    if (activeRunId && apiInfo.supportsRunsApi) {
      try {
        await cancelRun(apiInfo.base, activeRunId);
      } catch {
        // ignore if already finished
      }
      setActiveRunId(null);
    }
    if (scenario) {
      setConfig((prev) => ({
        ...prev,
        seed: scenario.seed,
        steps: scenario.steps,
        wind_speed: scenario.wind_speed,
        wind_dir_deg: scenario.wind_dir_deg,
        moisture: scenario.moisture,
      }));
    }
    loadDemoFramesForPolicy(config.policy);
    setSimPill({ text: "SIM: READY", variant: "neutral" });
    setModePill({ text: "MODE: LOCAL DEMO PLAYBACK", variant: "muted" });
    setActionStatus({
      text: `Scenario "${scenario?.name ?? "default"}" loaded. Timeline reset.`,
      isError: false,
    });
  };

  const startLiveRunPolling = useCallback(
    (runId: string, activeScenario: ScenarioPreset) => {
      stopPolling();
      lastPolledTickRef.current = -1;
      pollTimerRef.current = setInterval(async () => {
        try {
          const status = await getRunStatus(apiInfo.base, runId);
          setSimPill({
            text: `SIM: ${status.status.toUpperCase()} (${Math.round(status.progress)}%)`,
            variant:
              status.status === "completed"
                ? "ok"
                : status.status === "failed" || status.status === "cancelled"
                  ? "danger"
                  : "warn",
          });

          if (status.current_tick !== lastPolledTickRef.current || status.status === "completed") {
            try {
              const snap = await getRunState(apiInfo.base, runId, true);
              lastPolledTickRef.current = snap.tick;
              const liveFrame = normalizeLiveSnapshot(snap, activeScenario);
              setFrames((prev) => {
                if (prev.length > 0 && prev[prev.length - 1]?.tick === liveFrame.tick) {
                  return [...prev.slice(0, -1), liveFrame];
                }
                const next = [...prev, liveFrame];
                setFrameIndex(next.length - 1);
                return next;
              });
            } catch {
              // Run may have completed and cleared in-memory state
            }
          }

          if (
            status.status === "completed" ||
            status.status === "failed" ||
            status.status === "cancelled"
          ) {
            stopPolling();
            setPlaying(false);
            if (status.status === "completed") {
              try {
                const res = await getRunResults(apiInfo.base, runId);
                setActionStatus({
                  text: `Live run completed (tick ${res.tick}): ${res.burned_area_ha.toFixed(1)} ha burned, ${Math.round(res.asset_survival * 100)}% assets safe, ${res.resource_drops} drops.`,
                  isError: false,
                });
              } catch {
                setActionStatus({ text: `Live run completed (${runId.slice(0, 8)}).`, isError: false });
              }
            } else {
              setActionStatus({
                text: `Run ${status.status}${status.error ? `: ${status.error}` : "."}`,
                isError: status.status === "failed",
              });
            }
          }
        } catch (err) {
          stopPolling();
          setActionStatus({
            text: `Polling failed: ${err instanceof Error ? err.message : String(err)}`,
            isError: true,
          });
        }
      }, 350);
    },
    [apiInfo.base, stopPolling],
  );

  const handleStart = async () => {
    stopPolling();
    setPlaying(false);

    if (apiInfo.available && apiInfo.supportsRunsApi && scenario) {
      setActionStatus({
        text: `Launching live /api/runs job (${policyLabel(config.policy)}, seed ${config.seed})…`,
        isError: false,
      });
      setSimPill({ text: "SIM: STARTING", variant: "warn" });
      try {
        const created = await createBackgroundRun(apiInfo.base, scenario, config);
        setActiveRunId(created.run_id);
        setFrames([]);
        setFrameIndex(0);
        setModePill({ text: "MODE: LIVE API RUN", variant: "ok" });
        setFrameSourceLabel("FRAME: LIVE KERNEL");
        setTimelineHint(
          `Streaming live 64×64 snapshots from run ${created.run_id.slice(0, 8)}… Use Pause/Resume/Reset to control the kernel.`,
        );
        startLiveRunPolling(created.run_id, scenario);
      } catch (err) {
        setSimPill({ text: "SIM: ERROR", variant: "danger" });
        setActionStatus({
          text: `Failed to start live run: ${err instanceof Error ? err.message : String(err)}`,
          isError: true,
        });
      }
      return;
    }

    // Fallback: demo playback (+ legacy /api/run final metrics if legacy backend is up)
    setActiveRunId(null);
    loadDemoFramesForPolicy(config.policy);
    setPlaying(true);
    setSimPill({ text: "SIM: PLAYING (DEMO)", variant: "ok" });
    if (apiInfo.available) {
      try {
        const res = await runLiveSingle(apiInfo.base, config);
        setModePill({ text: "MODE: LIVE API (FINAL SUMMARY)", variant: "ok" });
        setActionStatus({
          text: `Legacy /api/run complete: ${res.burned_area_ha.toFixed(1)} ha burned, ${Math.round(res.asset_survival * 100)}% survival.`,
          isError: false,
        });
      } catch (err) {
        setActionStatus({
          text: `Legacy /api/run failed: ${err instanceof Error ? err.message : String(err)}`,
          isError: true,
        });
      }
    } else {
      setModePill({ text: "MODE: LOCAL DEMO PLAYBACK", variant: "muted" });
      setActionStatus({
        text: "Playing local demo timeline (API offline).",
        isError: false,
      });
    }
  };

  const handlePause = async () => {
    if (activeRunId && apiInfo.supportsRunsApi) {
      try {
        await pauseRun(apiInfo.base, activeRunId);
        setSimPill({ text: "SIM: PAUSED (LIVE)", variant: "muted" });
        setActionStatus({ text: "Live simulation paused.", isError: false });
      } catch (err) {
        setActionStatus({
          text: `Pause failed: ${err instanceof Error ? err.message : String(err)}`,
          isError: true,
        });
      }
      return;
    }
    setPlaying(false);
    setSimPill({ text: "SIM: PAUSED", variant: "muted" });
    setActionStatus({ text: "Playback paused.", isError: false });
  };

  const handleStep = async () => {
    setPlaying(false);
    if (!apiInfo.available || !apiInfo.supportsRunsApi || !scenario) {
      setFrameIndex((i) => Math.min(i + 1, Math.max(0, frames.length - 1)));
      setActionStatus({ text: "Stepped local demo frame (API offline).", isError: false });
      return;
    }
    try {
      stopPolling();
      let runId = activeRunId;
      if (!runId) {
        runId = (await createBackgroundRun(apiInfo.base, scenario, config, false)).run_id;
        setActiveRunId(runId);
        setFrames([]);
        setModePill({ text: "MODE: LIVE API RUN", variant: "ok" });
        setFrameSourceLabel("FRAME: LIVE KERNEL");
      }
      const { tick, status } = await stepRun(apiInfo.base, runId);
      const frame = normalizeLiveSnapshot(await getRunState(apiInfo.base, runId, true), scenario);
      setFrames((prev) => {
        const next = [...prev.filter((f) => f.tick < frame.tick), frame];
        setFrameIndex(next.length - 1);
        return next;
      });
      setSimPill({ text: `SIM: ${status.toUpperCase()}`, variant: status === "completed" ? "ok" : "warn" });
      setActionStatus({ text: `Stepped to tick ${tick}.`, isError: false });
    } catch (err) {
      // A running job cannot be stepped; keep streaming it.
      if (activeRunId) startLiveRunPolling(activeRunId, scenario);
      setActionStatus({
        text: `Step failed: ${err instanceof Error ? err.message : String(err)}`,
        isError: true,
      });
    }
  };

  const handleResume = async () => {
    if (activeRunId && apiInfo.supportsRunsApi) {
      try {
        const { status } = await getRunStatus(apiInfo.base, activeRunId);
        if (status === "created") await startRun(apiInfo.base, activeRunId);
        else await resumeRun(apiInfo.base, activeRunId);
        if (scenario) startLiveRunPolling(activeRunId, scenario);
        setSimPill({ text: "SIM: RUNNING (LIVE)", variant: "warn" });
        setActionStatus({ text: "Live simulation resumed.", isError: false });
      } catch (err) {
        setActionStatus({
          text: `Resume failed: ${err instanceof Error ? err.message : String(err)}`,
          isError: true,
        });
      }
      return;
    }
    if (frames.length > 0) {
      setPlaying(true);
      setSimPill({ text: "SIM: PLAYING (DEMO)", variant: "ok" });
      setActionStatus({ text: "Playback resumed.", isError: false });
    }
  };

  const handleReset = async () => {
    stopPolling();
    setPlaying(false);
    if (activeRunId && apiInfo.supportsRunsApi && scenario) {
      try {
        await resetRun(apiInfo.base, activeRunId);
        const frame = normalizeLiveSnapshot(await getRunState(apiInfo.base, activeRunId, true), scenario);
        setFrames([frame]);
        setFrameIndex(0);
      } catch (err) {
        setActionStatus({
          text: `Reset failed: ${err instanceof Error ? err.message : String(err)}`,
          isError: true,
        });
        return;
      }
    } else {
      setFrameIndex(0);
    }
    setSimPill({ text: "SIM: RESET", variant: "neutral" });
    setActionStatus({ text: "Simulation view reset to tick 0.", isError: false });
  };

  const handleRunBenchmark = async () => {
    setResultsTab("live");
    if (!apiInfo.available) {
      setActionStatus({
        text: "Live benchmark unavailable: backend API is offline.",
        isError: true,
      });
      setSimPill({ text: "SIM: API OFFLINE", variant: "warn" });
      return;
    }
    setBenchmarkBusy(true);
    setSimPill({ text: "SIM: RUNNING BENCHMARK", variant: "warn" });
    setActionStatus({
      text: "Running benchmark via live API (/api/benchmark)…",
      isError: false,
    });
    try {
      const data = await runLiveBenchmark(apiInfo.base, config);
      setLiveBenchmarkRows(normalizeBenchmarkRows(data, "live_api"));
      setModePill({ text: "MODE: LIVE API (BENCHMARK)", variant: "ok" });
      setSimPill({ text: "SIM: BENCHMARK COMPLETE", variant: "ok" });
      setActionStatus({
        text: `Benchmark complete (seed ${config.seed}, steps ${config.steps}).`,
        isError: false,
      });
    } catch (err) {
      setSimPill({ text: "SIM: ERROR", variant: "danger" });
      setActionStatus({
        text: `Benchmark failed: ${err instanceof Error ? err.message : String(err)}`,
        isError: true,
      });
    } finally {
      setBenchmarkBusy(false);
    }
  };

  const handleCompileMission = async () => {
    if (!scenario || !apiInfo.available || !missionBrief.trim()) return;
    setMissionBusy(true);
    try {
      const res = await compileMissionBrief(apiInfo.base, missionBrief.trim(), scenario, config);
      const u = res.updated_config;
      setScenario((prev) =>
        prev
          ? {
              ...prev,
              wind_speed: u.wind_speed,
              wind_dir_deg: u.wind_dir_deg,
              moisture: u.moisture,
              assets: u.assets.map((a) => [a.row, a.col] as [number, number]),
              asset_ids: u.asset_ids,
            }
          : prev,
      );
      setConfig((prev) => ({
        ...prev,
        wind_speed: u.wind_speed,
        wind_dir_deg: u.wind_dir_deg,
        moisture: u.moisture,
      }));
      setActionStatus({
        text: `Mission brief applied (${res.delta.source}): wind=${u.wind_speed} m/s, dir=${u.wind_dir_deg}°, moisture=${u.moisture}, assets=${u.asset_ids.length}.`,
        isError: false,
      });
    } catch (err) {
      setActionStatus({
        text: `Mission compile failed: ${err instanceof Error ? err.message : String(err)}`,
        isError: true,
      });
    } finally {
      setMissionBusy(false);
    }
  };

  const apiPill: { text: string; variant: PillVariant } = apiInfo.available
    ? { text: apiInfo.supportsRunsApi ? "API: ONLINE (FULL)" : "API: ONLINE", variant: "ok" }
    : { text: "API: OFFLINE", variant: "warn" };

  const activeBenchmarkRows = resultsTab === "live" ? liveBenchmarkRows : artifactBenchmarkRows;
  const activeBenchmarkSource =
    resultsTab === "live"
      ? liveBenchmarkRows.length > 0
        ? "live_api"
        : null
      : artifactBenchmarkRows.length > 0
        ? "artifact"
        : null;

  return (
    <div className="app">
      <TopBar satPill={feedPill("SAT", feeds.satellite)} wxPill={feedPill("WX", feeds.weather)} apiPill={apiPill} modePill={modePill} simPill={simPill} />

      <div className="banner" role="status" aria-live="polite">
        <strong>{apiInfo.available ? "Backend API detected." : "Local demo playback active."}</strong>{" "}
        {bannerText}
      </div>

      <main className="workspace">
        <ControlSidebar
          scenarios={scenarios}
          scenario={scenario}
          config={config}
          layers={layers}
          actionStatus={actionStatus}
          benchmarkBusy={benchmarkBusy}
          missionBrief={missionBrief}
          missionBusy={missionBusy}
          apiSupportsRuns={apiInfo.supportsRunsApi}
          apiAvailable={apiInfo.available}
          onSelectScenario={handleSelectScenario}
          onConfigChange={handleConfigChange}
          onLoadScenario={handleLoadScenario}
          onStart={handleStart}
          onPause={handlePause}
          onResume={handleResume}
          onStep={handleStep}
          onReset={handleReset}
          onRunBenchmark={handleRunBenchmark}
          onToggleLayer={(key: LayerKey, checked: boolean) =>
            setLayers((prev) => ({ ...prev, [key]: checked }))
          }
          onMissionBriefChange={setMissionBrief}
          onCompileMission={handleCompileMission}
        />

        <section className="panel col-center" aria-labelledby="map-heading">
          <div className="panel-header">
            <div>
              <h2 id="map-heading">Operational Map</h2>
              <span className="panel-sub">
                64×64 grid · 100 m cells · click a cell to inspect
              </span>
            </div>
            <div className="panel-header-actions">
              <div className="seg" role="group" aria-label="Map view">
                {(["grid", "satellite"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`seg-btn ${mapMode === m ? "active" : ""}`}
                    aria-pressed={mapMode === m}
                    onClick={() => setMapMode(m)}
                  >
                    {m === "grid" ? "Sim Grid" : "Satellite map"}
                  </button>
                ))}
              </div>
              <span
                className={`pill ${frameSourceLabel.includes("LIVE") ? "pill-ok" : "pill-muted"}`}
              >
                {frameSourceLabel}
              </span>
            </div>
          </div>

          <MetricsStrip
            tick={currentFrame?.tick ?? 0}
            metrics={currentFrame?.metrics ?? null}
            scenario={scenario}
          />

          {mapMode === "satellite" ? (
            <SatelliteMap
              base={apiInfo.base}
              available={apiInfo.available}
              hotspots={feeds.hotspots}
              bbox={feeds.satellite?.default_bbox}
            />
          ) : (
          <div className="board-layout">
            <GridCanvas
              frame={currentFrame}
              scenario={scenario}
              layers={layers}
              selectedCell={selectedCell}
              hoverCell={hoverCell}
              onHoverCell={setHoverCell}
              onSelectCell={setSelectedCell}
            />
            <InspectPanel
              frame={currentFrame}
              scenario={scenario}
              selectedCell={selectedCell}
            />
          </div>
          )}

          <TimelineBar
            tick={currentFrame?.tick ?? 0}
            totalTicks={config.steps}
            frameIndex={frameIndex}
            maxFrameIndex={Math.max(0, frames.length - 1)}
            playing={playing}
            speedMs={speedMs}
            hint={timelineHint}
            onTogglePlay={() => {
              if (activeRunId) return;
              setPlaying((p) => {
                const next = !p;
                setSimPill({
                  text: next ? "SIM: PLAYING (DEMO)" : "SIM: PAUSED",
                  variant: next ? "ok" : "muted",
                });
                return next;
              });
            }}
            onScrub={(idx) => {
              setPlaying(false);
              setFrameIndex(idx);
            }}
            onSpeedChange={setSpeedMs}
          />
        </section>

        <section className="col-right panel-stack" aria-label="Feeds, results and intelligence">
          <Tabs
            label="Side panels"
            tabs={[
              {
                id: "feeds",
                label: "Live feeds",
                content: (
                  <>
                    <SatellitePanel feeds={feeds} available={apiInfo.available} />
                    <WeatherPanel feeds={feeds} available={apiInfo.available} onUseWind={handleConfigChange} />
                  </>
                ),
              },
              {
                id: "results",
                label: "Results",
                content: (
                  <>
                    <ResultsPanel
                      sourceTab={resultsTab}
                      rows={activeBenchmarkRows}
                      dataSource={activeBenchmarkSource}
                      activePolicy={config.policy}
                      onSelectTab={setResultsTab}
                    />
                    <IntelligencePanel apiInfo={apiInfo} config={config} />
                  </>
                ),
              },
              {
                id: "history",
                label: "History",
                content: (
                  <AdaptionPanel
                    items={historyItems}
                    metaLabel={historyMeta}
                    note={historyNote}
                    isDemo={historyIsDemo}
                  />
                ),
              },
              {
                id: "system",
                label: "System",
                content: <SystemNotesPanel apiInfo={apiInfo} activeRunId={activeRunId} />,
              },
            ]}
          />
        </section>
      </main>

      <footer className="footer">
        <p>
          <strong>THE FIRELINE</strong> React operations dashboard (Bun + React 19 + TypeScript) ·
          Offline-capable · Real engine metrics &amp; live snapshots via FastAPI · No external CDN
          assets.
        </p>
      </footer>
    </div>
  );
}
export default App;

// THE FIRELINE frontend dashboard (Harsath)
// - Renders 64x64 wildfire state on HTML Canvas
// - Uses real backend API when available (health/run/benchmark)
// - Uses clearly-labeled local demo playback when per-tick state API is unavailable
// - No simulation physics here; visualization/UI only

(() => {
  'use strict';

  const GRID = 64;
  const CELL_PX = 12; // canvas pixels per cell (768x768)
  const TICK_MINUTES = 10;

  const els = {
    apiStatusPill: document.getElementById('apiStatusPill'),
    satStatusPill: document.getElementById('satStatusPill'),
    wxStatusPill: document.getElementById('wxStatusPill'),
    modePill: document.getElementById('modePill'),
    simStatusPill: document.getElementById('simStatusPill'),
    dataBanner: document.getElementById('dataBanner'),
    scenarioSelect: document.getElementById('scenarioSelect'),
    scenarioDescription: document.getElementById('scenarioDescription'),
    seedInput: document.getElementById('seedInput'),
    stepsInput: document.getElementById('stepsInput'),
    policySelect: document.getElementById('policySelect'),
    windSpeedInput: document.getElementById('windSpeedInput'),
    windDirInput: document.getElementById('windDirInput'),
    moistureInput: document.getElementById('moistureInput'),
    configNote: document.getElementById('configNote'),
    actionStatus: document.getElementById('actionStatus'),
    btnLoadScenario: document.getElementById('btnLoadScenario'),
    btnStart: document.getElementById('btnStart'),
    btnPause: document.getElementById('btnPause'),
    btnResume: document.getElementById('btnResume'),
    btnStep: document.getElementById('btnStep'),
    btnReset: document.getElementById('btnReset'),
    btnRunBenchmark: document.getElementById('btnRunBenchmark'),
    btnPlayPause: document.getElementById('btnPlayPause'),
    timelineSlider: document.getElementById('timelineSlider'),
    timelineLabel: document.getElementById('timelineLabel'),
    playbackTime: document.getElementById('playbackTime'),
    playbackSpeed: document.getElementById('playbackSpeed'),
    timelineHint: document.getElementById('timelineHint'),
    frameSourcePill: document.getElementById('frameSourcePill'),
    mapSubtitle: document.getElementById('mapSubtitle'),
    btnViewSim: document.getElementById('btnViewSim'),
    btnViewSat: document.getElementById('btnViewSat'),
    canvas: document.getElementById('gridCanvas'),
    satCanvas: document.getElementById('satCanvas'),
    imageryBar: document.getElementById('imageryBar'),
    imageryMeta: document.getElementById('imageryMeta'),
    imageryPill: document.getElementById('imageryPill'),
    imgProductSelect: document.getElementById('imgProductSelect'),
    imgDateInput: document.getElementById('imgDateInput'),
    btnImgPrev: document.getElementById('btnImgPrev'),
    btnImgNext: document.getElementById('btnImgNext'),
    btnImgLatest: document.getElementById('btnImgLatest'),
    btnMapZoomIn: document.getElementById('btnMapZoomIn'),
    btnMapZoomOut: document.getElementById('btnMapZoomOut'),
    btnMapReset: document.getElementById('btnMapReset'),
    chkMatchDate: document.getElementById('chkMatchDate'),
    hoverOverlay: document.getElementById('hoverOverlay'),
    layerList: document.getElementById('layerList'),
    inspectCoord: document.getElementById('inspectCoord'),
    inspectBody: document.getElementById('inspectBody'),
    mTime: document.getElementById('mTime'),
    mBurned: document.getElementById('mBurned'),
    mActive: document.getElementById('mActive'),
    mContain: document.getElementById('mContain'),
    mAssets: document.getElementById('mAssets'),
    mOps: document.getElementById('mOps'),
    btnResultLive: document.getElementById('btnResultLive'),
    btnResultArtifact: document.getElementById('btnResultArtifact'),
    resultsNote: document.getElementById('resultsNote'),
    resultsBody: document.getElementById('resultsBody'),
    directiveStatus: document.getElementById('directiveStatus'),
    directiveRationale: document.getElementById('directiveRationale'),
    historyMeta: document.getElementById('historyMeta'),
    historyList: document.getElementById('historyList'),
    satPanelPill: document.getElementById('satPanelPill'),
    satReachable: document.getElementById('satReachable'),
    satLastFetch: document.getElementById('satLastFetch'),
    satLatestObs: document.getElementById('satLatestObs'),
    satFreshness: document.getElementById('satFreshness'),
    satCount: document.getElementById('satCount'),
    satBbox: document.getElementById('satBbox'),
    satHoursSelect: document.getElementById('satHoursSelect'),
    satFilterSelect: document.getElementById('satFilterSelect'),
    btnSatRefresh: document.getElementById('btnSatRefresh'),
    satMessage: document.getElementById('satMessage'),
    satListMeta: document.getElementById('satListMeta'),
    satObsList: document.getElementById('satObsList'),
    wxPanelPill: document.getElementById('wxPanelPill'),
    wxTemp: document.getElementById('wxTemp'),
    wxHumidity: document.getElementById('wxHumidity'),
    wxWind: document.getElementById('wxWind'),
    wxPrecip: document.getElementById('wxPrecip'),
    wxObserved: document.getElementById('wxObserved'),
    wxFreshness: document.getElementById('wxFreshness'),
    btnWxRefresh: document.getElementById('btnWxRefresh'),
    wxMessage: document.getElementById('wxMessage'),
    wxForecastList: document.getElementById('wxForecastList'),
  };

  const state = {
    api: { available: false, base: '', lastError: null },
    mode: 'local_demo', // local_demo | live_api
    scenarios: [],
    scenario: null,
    playback: {
      policy: 'risk_aware',
      frames: [],
      index: 0,
      playing: false,
      timer: null,
      sourceLabel: 'LOCAL DEMO',
    },
    selectedCell: null,
    hoverCell: null,
    layers: {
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
      satellite: true,
      imagery: true,
      gridlines: false,
    },
    mapView: 'sim', // 'sim' | 'sat'
    satellite: {
      status: null,
      observations: [],
      totalMatching: 0,
      truncated: false,
      defaultBbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
      selectedObsId: null,
      hoverObsId: null,
      loading: false,
      refreshing: false,
      obsRequestId: 0,
      error: null,
      projectedPoints: [], // cached [{x, y, obs, r}] for fast hit-testing
    },
    imagery: {
      products: [],
      productsById: {},
      productId: null,
      date: null,
      capabilities: null,
      loading: false,
      error: null,
      notice: null,
      view: null, // { cx, cy, dpp } — centre lon/lat and degrees per canvas pixel
      tiles: new Map(),
      lastSummary: {},
      pixelStats: null,
      matchDate: false,
      drag: null,
      dragMoved: false,
    },
    benchmark: { source: null, rows: [] },
    demoRuns: null,
    localBenchmark: null,
    adaptionHistory: [],
    liveRunCache: {}, // key: policy|seed|steps -> result
    liveRunInFlight: false,
    liveRun: {
      runId: null,
      status: 'idle', // idle | created | queued | running | paused | completed | failed | cancelled
      totalTicks: 48,
      lastFetchedTick: -1,
      pollTimer: null,
      pollSeq: 0,
      pollInFlight: false,
      active: false,
      key: null, // settings the loaded run was created with
      createSeq: 0,
    },
    weather: {
      status: null,
      refreshing: false,
      error: null,
    },
  };

  function clamp(n, a, b) { return Math.max(a, Math.min(b, n)); }
  function idx(r, c) { return r * GRID + c; }
  function inBounds(r, c) { return r >= 0 && r < GRID && c >= 0 && c < GRID; }
  function fmtTime(mins) {
    const m = Math.max(0, Math.round(mins));
    const h = Math.floor(m / 60);
    const mm = m % 60;
    return `T+${String(h).padStart(2,'0')}:${String(mm).padStart(2,'0')}`;
  }
  function pct(v) { return `${Math.round(v * 100)}%`; }
  function num(v, d=0) { return Number(v).toFixed(d); }
  function setPill(el, text, kind) {
    el.textContent = text;
    el.className = `pill ${kind || 'pill-muted'}`;
  }
  function setAction(msg, isError=false) {
    els.actionStatus.textContent = msg || '';
    els.actionStatus.style.color = isError ? '#f2c2b8' : '#bcb7ab';
  }
  function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
  }

  async function fetchJson(url, opts={}) {
    const res = await fetch(url, { headers: { 'Accept': 'application/json', ...(opts.headers||{}) }, ...opts });
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = { raw: text }; }
    if (!res.ok) {
      const err = new Error(`HTTP ${res.status} for ${url}`);
      err.status = res.status; err.data = data; throw err;
    }
    return data;
  }
  // ---------- Data loading ----------
  async function loadScenarios() {
    const data = await fetchJson('data/scenarios.json');
    state.scenarios = data.scenarios || [];
    els.scenarioSelect.innerHTML = '';
    for (const sc of state.scenarios) {
      const opt = document.createElement('option');
      opt.value = sc.id;
      opt.textContent = sc.name;
      els.scenarioSelect.appendChild(opt);
    }
    const saved = window.FirelinePlace && window.FirelinePlace.get();
    if (saved && saved.fuel && !state.scenarios.some(s => s.id === saved.id)) {
      state.scenarios.push(saved); // a place looked up earlier comes back with the page
      const opt = document.createElement('option');
      opt.value = saved.id;
      opt.textContent = saved.name;
      els.scenarioSelect.appendChild(opt);
    }
    const first = (saved && state.scenarios.find(s => s.id === saved.id)) || state.scenarios[0];
    if (first) applyScenarioToForm(first);
  }

  function getScenarioById(id) {
    return state.scenarios.find(s => s.id === id) || state.scenarios[0] || null;
  }

  function applyScenarioToForm(sc) {
    if (!sc) return;
    state.scenario = sc;
    els.scenarioSelect.value = sc.id;
    els.scenarioDescription.textContent = sc.description || '';
    els.seedInput.value = sc.seed;
    els.stepsInput.value = sc.steps;
    els.windSpeedInput.value = sc.wind_speed;
    els.windDirInput.value = sc.wind_dir_deg;
    els.moistureInput.value = sc.moisture;
    followSite(sc);
  }

  // Point every live panel at the scenario's location, and remember it for the other pages.
  function followSite(sc) {
    state.site = sc.lat == null ? null : { lat: sc.lat, lon: sc.lon, name: sc.place || sc.name };
    state.siteBbox = state.site && { west: sc.lon - 0.25, south: sc.lat - 0.2, east: sc.lon + 0.25, north: sc.lat + 0.2 };
    if (!state.site) return;
    if (window.FirelinePlace) window.FirelinePlace.set(sc);
    state.satellite.defaultBbox = state.siteBbox;
    state.satellite.observations = [];
    state.satellite.totalMatching = 0;
    state.satellite.status = null;
    state.satellite.error = null;
    state.weather.status = null; // never leave another place's reading on screen
    state.weather.error = null;
    state.imagery.view = null;
    if (currentProduct()) {
      setImageryDate(currentProduct().latest_date);
      state.imagery.autoSteps = 3;
    }
    renderWeatherPanel();
    scheduleMapRedraw();
    loadLiveData();
  }

  // The backend runs one refresh at a time; another tab or place may hold it for a few seconds.
  async function fetchWhenFree(url, options) {
    for (let attempt = 0; ; attempt++) {
      const res = await fetch(url, options);
      if (res.status !== 409 || attempt === 8) return res;
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  }

  const siteKey = () => (state.site ? `${state.site.lat},${state.site.lon}` : '');
  const siteQuery = (values) => (values ? '?' + new URLSearchParams(values).toString() : '');
  const firmsChecked = new Set();

  // Live weather and fire detections for the current place, fetching them if none are stored yet.
  async function loadLiveData() {
    if (!state.api.available) return;
    const key = siteKey();
    await Promise.all([
      (async () => {
        const wx = await loadWeatherStatus();
        if (key === siteKey() && wx && (!wx.current || wx.freshness !== 'recent')) await refreshWeatherData();
      })(),
      (async () => {
        const [sat] = await Promise.all([loadSatelliteStatus(), loadSatelliteObservations()]);
        if (key && key === siteKey() && sat && sat.api_configured && !firmsChecked.has(key)) {
          firmsChecked.add(key);
          await refreshSatelliteData();
        }
      })(),
    ]);
  }

  function readConfigFromForm() {
    return {
      seed: clamp(parseInt(els.seedInput.value || '7', 10), 0, 2147483647),
      steps: clamp(parseInt(els.stepsInput.value || '48', 10), 1, 500),
      policy: els.policySelect.value || 'risk_aware',
      wind_speed: clamp(parseFloat(els.windSpeedInput.value || '5'), 0, 60),
      wind_dir_deg: clamp(parseFloat(els.windDirInput.value || '90'), 0, 359),
      moisture: clamp(parseFloat(els.moistureInput.value || '0.25'), 0.05, 0.8),
    };
  }

  async function detectApi() {
    // Prefer port 8000 when served from static dev server on port 8080 to avoid noisy 404s.
    const sameOriginFirst = !(typeof location !== 'undefined' && location.port === '8080');
    let candidates = sameOriginFirst
      ? ['', 'http://127.0.0.1:8000', 'http://localhost:8000']
      : ['http://127.0.0.1:8000', 'http://localhost:8000', ''];
    // Optional explicit backend: ?api=http://127.0.0.1:8001 (http/https URLs only).
    if (typeof location !== 'undefined' && location.search) {
      const override = new URLSearchParams(location.search).get('api');
      if (override && /^https?:\/\/[^\s/]+(:\d+)?\/?$/.test(override)) candidates = [override.replace(/\/$/, '')];
    }
    for (const base of candidates) {
      let timer = null;
      try {
        const opts = { method: 'GET' };
        if (typeof AbortController !== 'undefined') {
          const ctrl = new AbortController();
          opts.signal = ctrl.signal;
          timer = setTimeout(() => ctrl.abort(), 3000);
        }
        const data = await fetchJson(`${base}/api/health`, opts);
        if (data && data.status === 'ok') {
          state.api.available = true;
          state.api.base = base;
          setPill(els.apiStatusPill, 'API: ONLINE', 'pill-ok');
          return true;
        }
      } catch (_) { /* try next */ }
      finally { if (timer) clearTimeout(timer); }
    }
    state.api.available = false;
    state.api.base = '';
    setPill(els.apiStatusPill, 'API: OFFLINE', 'pill-warn');
    return false;
  }

  async function loadDemoPlayback() {
    // Optional offline playback; without it the dashboard still runs on the backend.
    const data = await fetchJson('data/demo_playback.json').catch(() => null);
    state.demoRuns = data;
    // local artifact benchmark (real saved metrics)
    try {
      const art = await fetchJson('data/benchmark_artifact.json');
      state.localBenchmark = normalizeBenchmarkRows(art, 'artifact');
    } catch (_) {
      state.localBenchmark = null;
    }
  }

  async function loadAdaptionHistory() {
    // No live trace endpoint exists in current API. Use local demo/adaption trace artifact if present.
    // Prefer artifact trace (real file from project artifacts) but label clearly.
    try {
      const trace = await fetchJson('data/adaption_trace_artifact.json');
      // artifact contains trace_seed_7 etc; may be empty when no hosted run. Fall back to demo sample.
      const rows = (trace && trace.trace_seed_7 && trace.trace_seed_7.length) ? trace.trace_seed_7 : null;
      if (rows) {
        state.adaptionHistory = rows.map(normalizeHistoryItem);
        els.historyMeta.textContent = 'Project artifact (seed 7)';
        setDirectiveFromHistory(state.adaptionHistory, `Loaded ${rows.length} trace records from local artifact (adaption_trace_artifact.json).`, false);
        return;
      }
      // artifact exists but no rows (common in offline fallback mode with no trace saved) -> show demo
      const demo = await fetchJson('data/adaption_history_demo.json');
      state.adaptionHistory = (demo.items || []).map(normalizeHistoryItem);
      els.historyMeta.textContent = 'Demo sample (no live trace)';
      setDirectiveFromHistory(state.adaptionHistory, demo.note || 'Demo history sample.', true);
    } catch (_) {
      try {
        const demo = await fetchJson('data/adaption_history_demo.json');
        state.adaptionHistory = (demo.items || []).map(normalizeHistoryItem);
        els.historyMeta.textContent = 'Demo sample';
        setDirectiveFromHistory(state.adaptionHistory, demo.note || 'Demo history sample.', true);
      } catch (e) {
        state.adaptionHistory = [];
        els.historyList.innerHTML = '<div class="history-item muted">No history data available.</div>';
      }
    }
  }

  function normalizeHistoryItem(r) {
    return {
      tick: r.tick ?? 0,
      state_version: r.state_version ?? 0,
      accepted: !!r.accepted,
      fallback_used: !!r.fallback_used,
      mode: r.mode || 'unknown',
      strategy: r.directive_strategy || r.strategy || 'UNKNOWN',
      source: r.directive_source || r.source || 'unknown',
      rationale: r.rationale || r.outcome_note || '',
      confidence: r.confidence ?? null,
      priority_sectors: r.priority_sectors || [],
      priority_assets: r.priority_assets || [],
      planning_horizon_ticks: r.planning_horizon_ticks ?? null,
      latency_ms: r.latency_ms ?? null,
      validation_errors: r.validation_errors || [],
    };
  }

  function setDirectiveFromHistory(items, note, isDemo) {
    const last = items[items.length - 1];
    if (!last) {
      els.directiveStatus.textContent = 'No directive records available.';
      els.directiveRationale.textContent = note || '';
      renderHistory([]);
      return;
    }
    const badge = isDemo ? 'DEMO FORMAT' : 'TRACE RECORD';
    els.directiveStatus.innerHTML = `<span class="tag ${last.accepted ? 'tag-ok' : 'tag-warn'}">${escapeHtml(last.strategy)}</span> <span class="muted-inline">(${escapeHtml(badge)} · ${escapeHtml(last.mode)}${last.fallback_used ? ' · fallback' : ''})</span>`;
    const parts = [];
    if (last.rationale) parts.push(last.rationale);
    if (last.priority_sectors && last.priority_sectors.length) parts.push(`Priority sectors: ${last.priority_sectors.join(', ')}.`);
    if (last.priority_assets && last.priority_assets.length) parts.push(`Priority assets: ${last.priority_assets.join(', ')}.`);
    if (note) parts.push(note);
    els.directiveRationale.textContent = parts.join(' ');
    renderHistory(items);
  }

  function renderHistory(items) {
    if (!items || !items.length) {
      els.historyList.innerHTML = '<div class="history-item muted">No directive history records.</div>';
      return;
    }
    els.historyList.innerHTML = items.slice().reverse().map(item => `
      <div class="history-item">
        <div class="history-top">
          <span class="history-strategy">${escapeHtml(item.strategy)}</span>
          <span class="history-time">tick ${item.tick} · v${item.state_version}</span>
        </div>
        <div class="history-meta">${escapeHtml(item.mode)} · ${item.fallback_used ? 'fallback' : 'accepted'}${item.latency_ms != null ? ` · ${Number(item.latency_ms).toFixed(2)}ms` : ''}</div>
        <div class="history-rationale">${escapeHtml(item.rationale || '(no rationale)')}</div>
      </div>
    `).join('');
  }
  // ---------- Playback / frames ----------
  function getActiveRun() {
    if (!state.demoRuns || !state.demoRuns.runs) return null;
    return state.demoRuns.runs[state.playback.policy] || state.demoRuns.runs.risk_aware || null;
  }

  function loadPlaybackForPolicy(policy) {
    state.playback.policy = policy;
    const run = getActiveRun();
    state.playback.frames = (run && run.frames) ? run.frames : [];
    state.playback.index = 0;
    els.timelineSlider.min = 0;
    els.timelineSlider.max = Math.max(0, state.playback.frames.length - 1);
    els.timelineSlider.value = 0;
    updateTimelineLabels();
    renderCurrentFrame();
  }

  function currentFrame() {
    return state.playback.frames[state.playback.index] || null;
  }

  function setFrameIndex(i) {
    const max = Math.max(0, state.playback.frames.length - 1);
    state.playback.index = clamp(i, 0, max);
    els.timelineSlider.value = String(state.playback.index);
    updateTimelineLabels();
    renderCurrentFrame();
  }

  function updateTimelineLabels() {
    const frame = currentFrame();
    const totalTicks = (state.liveRun && state.liveRun.active)
      ? state.liveRun.totalTicks
      : ((state.scenario && state.scenario.steps) || 48);
    const tick = frame ? frame.tick : 0;
    els.timelineLabel.textContent = `Tick ${tick} / ${totalTicks}`;
    const mins = (frame && frame.sim_minutes != null) ? frame.sim_minutes : (tick * TICK_MINUTES);
    els.playbackTime.textContent = fmtTime(mins);
    els.mTime.textContent = fmtTime(mins);
  }

  function stopPlayback() {
    state.playback.playing = false;
    if (state.playback.timer) { clearInterval(state.playback.timer); state.playback.timer = null; }
    els.btnPlayPause.textContent = 'Play';
    els.btnPlayPause.setAttribute('aria-pressed', 'false');
    setPill(els.simStatusPill, 'SIM: PAUSED', 'pill-muted');
  }

  function startPlayback() {
    if (!state.playback.frames.length) return;
    stopPlayback();
    state.playback.playing = true;
    els.btnPlayPause.textContent = 'Pause';
    els.btnPlayPause.setAttribute('aria-pressed', 'true');
    setPill(els.simStatusPill, 'SIM: PLAYING (DEMO)', 'pill-ok');
    const ms = parseInt(els.playbackSpeed.value, 10) || 800;
    state.playback.timer = setInterval(() => {
      const max = state.playback.frames.length - 1;
      if (state.playback.index >= max) { stopPlayback(); setPill(els.simStatusPill, 'SIM: COMPLETE (DEMO)', 'pill-neutral'); return; }
      setFrameIndex(state.playback.index + 1);
    }, ms);
  }

  function togglePlayback() {
    if (state.playback.playing) stopPlayback(); else startPlayback();
  }
  // ---------- Rendering ----------
  const ctx = els.canvas.getContext('2d');
  // Offscreen canvas for static-ish base (terrain/fuel) to keep redraw cheap
  const baseCanvas = document.createElement('canvas');
  baseCanvas.width = GRID * CELL_PX;
  baseCanvas.height = GRID * CELL_PX;
  const baseCtx = baseCanvas.getContext('2d');

  function getLayer(frame, name) {
    if (!frame || !frame.layers) return null;
    const layer = frame.layers[name];
    if (!layer) return null;
    if (Array.isArray(layer)) return layer;
    // Local demo playback generated by PowerShell stores arrays as { value: [...], Count: n }.
    if (Array.isArray(layer.value)) return layer.value;
    return null;
  }

  function computeRiskMap(frame) {
    // Local UI-only heuristic for visualization (not backend risk model output).
    // Uses active fire adjacency + fuel + dryness + (1-wetness).
    const burn = getLayer(frame, 'burn_state');
    const fuel = getLayer(frame, 'fuel');
    const moisture = getLayer(frame, 'moisture');
    const firebreak = getLayer(frame, 'firebreak');
    const suppression = getLayer(frame, 'suppression');
    if (!burn || !fuel || !moisture) return null;
    const out = new Float32Array(GRID * GRID);
    const dirs = [[-1,0],[1,0],[0,-1],[0,1]];
    for (let r=0; r<GRID; r++) {
      for (let c=0; c<GRID; c++) {
        const i = idx(r,c);
        const bs = burn[i];
        if (bs !== 0) { out[i] = 0; continue; } // only unburned
        if (firebreak && firebreak[i]) { out[i] = 0; continue; }
        let n = 0;
        for (const [dr,dc] of dirs) {
          const rr=r+dr, cc=c+dc;
          if (!inBounds(rr,cc)) continue;
          const b2 = burn[idx(rr,cc)];
          if (b2 === 1) n += 1.0;
          else if (b2 === 2) n += 0.15;
        }
        if (n <= 0) { out[i] = 0; continue; }
        const dryness = 1 - (moisture[i] ?? 0.25);
        const wet = suppression ? (suppression[i] ?? 0) : 0;
        out[i] = clamp(n * (fuel[i] ?? 0.5) * dryness * (1 - 0.7 * wet) * 0.55, 0, 1);
      }
    }
    return out;
  }

  function colorForTerrain(elev, minE, maxE) {
    const t = (elev - minE) / Math.max(1, (maxE - minE));
    // muted earth/green ramp
    const r = Math.round(58 + 50 * t);
    const g = Math.round(74 + 45 * (1 - Math.abs(t - 0.5) * 0.8));
    const b = Math.round(52 + 25 * (1 - t));
    return [r,g,b];
  }

  function drawBase(frame) {
    const elev = getLayer(frame, 'elevation');
    const fuel = getLayer(frame, 'fuel');
    let minE = Infinity, maxE = -Infinity;
    if (elev) { for (let i=0;i<elev.length;i++){ const v=elev[i]; if(v<minE)minE=v; if(v>maxE)maxE=v; } }
    else { minE=0; maxE=1; }

    const img = baseCtx.createImageData(baseCanvas.width, baseCanvas.height);
    const data = img.data;
    for (let r=0; r<GRID; r++) {
      for (let c=0; c<GRID; c++) {
        const iCell = idx(r,c);
        let rr=35, gg=45, bb=38;
        if (state.layers.terrain && elev) {
          [rr,gg,bb] = colorForTerrain(elev[iCell], minE, maxE);
        } else {
          // neutral base
          rr=36; gg=44; bb=40;
        }
        if (state.layers.fuel && fuel) {
          const f = clamp(fuel[iCell] ?? 0, 0, 1);
          // tint toward olive/yellow-green for higher fuel
          rr = Math.round(rr * (0.75) + (90 + 40*f) * 0.25);
          gg = Math.round(gg * (0.72) + (110 + 55*f) * 0.28);
          bb = Math.round(bb * (0.78) + (45 + 15*f) * 0.22);
        }
        for (let y=0; y<CELL_PX; y++) {
          for (let x=0; x<CELL_PX; x++) {
            const p = ((r*CELL_PX + y) * baseCanvas.width + (c*CELL_PX + x)) * 4;
            data[p]=rr; data[p+1]=gg; data[p+2]=bb; data[p+3]=255;
          }
        }
      }
    }
    baseCtx.putImageData(img, 0, 0);
  }

  function draw() {
    const frame = currentFrame();
    ctx.clearRect(0,0,els.canvas.width, els.canvas.height);
    if (!frame) {
      ctx.fillStyle = '#141a17';
      ctx.fillRect(0,0,els.canvas.width, els.canvas.height);
      ctx.fillStyle = '#a8a39a';
      ctx.font = '16px Segoe UI';
      ctx.fillText('No frame loaded', 20, 30);
      return;
    }

    // base
    drawBase(frame);
    ctx.drawImage(baseCanvas, 0, 0);

    const burn = getLayer(frame, 'burn_state');
    const intensity = getLayer(frame, 'intensity');
    const firebreak = getLayer(frame, 'firebreak');
    const suppression = getLayer(frame, 'suppression');
    const risk = state.layers.risk ? computeRiskMap(frame) : null;

    // Burned / active fire / suppression overlays
    for (let r=0; r<GRID; r++) {
      for (let c=0; c<GRID; c++) {
        const i = idx(r,c);
        const x = c * CELL_PX;
        const y = r * CELL_PX;
        const bs = burn ? burn[i] : 0;

        if (state.layers.burned && bs === 2) {
          ctx.fillStyle = 'rgba(58, 35, 30, 0.88)';
          ctx.fillRect(x,y,CELL_PX,CELL_PX);
        } else if (state.layers.burned && bs === 3) {
          ctx.fillStyle = 'rgba(70, 62, 54, 0.82)';
          ctx.fillRect(x,y,CELL_PX,CELL_PX);
        }

        if (state.layers.risk && risk) {
          const rv = risk[i];
          if (rv > 0.02) {
            const a = clamp(rv * 0.85, 0.05, 0.75);
            ctx.fillStyle = `rgba(240, 150, 70, ${a.toFixed(3)})`;
            ctx.fillRect(x,y,CELL_PX,CELL_PX);
          }
        }

        if (state.layers.fire && bs === 1) {
          const inten = intensity ? clamp(intensity[i] / 3.0, 0, 1) : 0.6;
          // two-tone fire cell
          ctx.fillStyle = `rgba(255, ${Math.round(120 - 50*inten)}, ${Math.round(50 - 20*inten)}, ${0.55 + 0.35*inten})`;
          ctx.fillRect(x,y,CELL_PX,CELL_PX);
          ctx.fillStyle = `rgba(255, 220, 120, ${0.18 + 0.25*inten})`;
          ctx.fillRect(x+2,y+2,CELL_PX-4,CELL_PX-4);
        }

        if (state.layers.suppression && suppression) {
          const sv = suppression[i] || 0;
          if (sv > 0.02) {
            ctx.fillStyle = `rgba(90, 170, 255, ${clamp(sv * 0.55, 0.04, 0.55).toFixed(3)})`;
            ctx.fillRect(x,y,CELL_PX,CELL_PX);
          }
        }

        if (state.layers.firebreak && firebreak && firebreak[i]) {
          ctx.fillStyle = 'rgba(214, 193, 122, 0.92)';
          ctx.fillRect(x+1, y+1, CELL_PX-2, CELL_PX-2);
          ctx.strokeStyle = 'rgba(90,70,25,0.55)';
          ctx.lineWidth = 1;
          ctx.strokeRect(x+1.5, y+1.5, CELL_PX-3, CELL_PX-3);
        }
      }
    }

    // Assets
    if (state.layers.assets) {
      const assets = getAssetsForFrame(frame);
      assets.forEach((a) => {
        const r = a.r, c = a.c;
        const x = c * CELL_PX + CELL_PX/2;
        const y = r * CELL_PX + CELL_PX/2;
        const burned = a.burned !== null ? a.burned : (burn ? burn[idx(r,c)] === 2 : false);
        ctx.beginPath();
        ctx.fillStyle = burned ? '#8f6a5f' : '#7fd3d8';
        ctx.strokeStyle = '#142223';
        ctx.lineWidth = 1.5;
        ctx.moveTo(x, y-6); ctx.lineTo(x+6, y); ctx.lineTo(x, y+6); ctx.lineTo(x-6, y); ctx.closePath();
        ctx.fill(); ctx.stroke();
        ctx.fillStyle = 'rgba(235,242,240,0.95)';
        ctx.font = '9px Consolas, monospace';
        ctx.fillText(String(a.id).replace('A_',''), x+7, y-6);
      });
    }

    // Routes/targets
    if (state.layers.routes && frame.units) {
      for (const u of frame.units) {
        if (!u.target) continue;
        const [tr, tc] = u.target;
        const x1 = u.col * CELL_PX + CELL_PX/2;
        const y1 = u.row * CELL_PX + CELL_PX/2;
        const x2 = tc * CELL_PX + CELL_PX/2;
        const y2 = tr * CELL_PX + CELL_PX/2;
        ctx.strokeStyle = 'rgba(201,215,234,0.55)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
        ctx.fillStyle = 'rgba(201,215,234,0.75)';
        ctx.fillRect(x2-2,y2-2,4,4);
      }
    }

    // Units
    if (state.layers.units && frame.units) {
      for (const u of frame.units) {
        const x = u.col * CELL_PX + CELL_PX/2;
        const y = u.row * CELL_PX + CELL_PX/2;
        const color = unitColor(u.kind);
        ctx.beginPath();
        ctx.fillStyle = color;
        ctx.strokeStyle = '#101417';
        ctx.lineWidth = 1.2;
        ctx.arc(x, y, 4.2, 0, Math.PI*2);
        ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#111';
        ctx.font = 'bold 7px Consolas, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(unitGlyph(u.kind), x, y+0.5);
        ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
      }
    }

    // Gridlines
    if (state.layers.gridlines) {
      ctx.strokeStyle = 'rgba(180, 190, 185, 0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i=0; i<=GRID; i+=4) { // every 4 cells (400m) to reduce clutter
        const p = i * CELL_PX + 0.5;
        ctx.moveTo(p, 0); ctx.lineTo(p, GRID*CELL_PX);
        ctx.moveTo(0, p); ctx.lineTo(GRID*CELL_PX, p);
      }
      ctx.stroke();
    }

    // Selected / hover
    if (state.hoverCell) drawCellHighlight(state.hoverCell.r, state.hoverCell.c, 'rgba(255,255,255,0.35)', false);
    if (state.selectedCell) drawCellHighlight(state.selectedCell.r, state.selectedCell.c, '#ffe2a8', true);

    // Non-aligned WGS-84 satellite inset overlay (never maps 1:1 onto 100 m sim cells).
    if (state.layers.satellite) {
      drawSatelliteInset();
    }
  }

  // ---------- Satellite WGS-84 Canvas rendering ----------
  const satCtx = els.satCanvas ? els.satCanvas.getContext('2d') : null;
  function confidenceColor(conf) {
    const c = String(conf || '').toLowerCase();
    if (c === 'h' || c === 'high' || (Number(c) >= 80 && c !== '')) return '#ff4d6d';
    if (c === 'n' || c === 'nominal' || (Number(c) >= 40 && c !== '')) return '#ff9f43';
    if (c === 'l' || c === 'low' || c !== '') return '#f2d06b';
    return '#ff7b7b';
  }

  function confidenceTagClass(conf) {
    const c = String(conf || '').toLowerCase();
    if (c === 'h' || c === 'high' || (Number(c) >= 80 && c !== '')) return 'tag-conf-h';
    if (c === 'n' || c === 'nominal' || (Number(c) >= 40 && c !== '')) return 'tag-conf-n';
    return 'tag-conf-l';
  }

  function confidenceLabel(conf) {
    if (conf == null || conf === '') return 'n/a';
    const c = String(conf).toLowerCase();
    if (c === 'h') return 'HIGH (h)';
    if (c === 'n') return 'NOMINAL (n)';
    if (c === 'l') return 'LOW (l)';
    return String(conf);
  }

  function markerRadius(frp, obsCount) {
    const base = frp != null && Number.isFinite(Number(frp))
      ? clamp(3.5 + Math.sqrt(Math.max(0, Number(frp))) * 0.7, 3.5, 11)
      : 4.5;
    if (obsCount > 600) return Math.min(base, 4.0);
    if (obsCount > 250) return Math.min(base, 5.5);
    return base;
  }

  function drawSatelliteInset() {
    const obsList = state.satellite.observations || [];
    if (!obsList.length) return; // an empty inset would only hide that corner of the fire
    const w = 248, h = 178;
    const x0 = els.canvas.width - w - 14;
    const y0 = els.canvas.height - h - 14;
    const bbox = state.satellite.defaultBbox || { west: 76.45, south: 11.15, east: 76.95, north: 11.55 };

    ctx.save();
    ctx.fillStyle = 'rgba(13, 18, 16, 0.92)';
    ctx.strokeStyle = 'rgba(255, 77, 109, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.fillRect(x0, y0, w, h);
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, w - 1, h - 1);

    ctx.fillStyle = '#f5dede';
    ctx.font = 'bold 12px Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('SAT WGS-84 (UNALIGNED)', x0 + 10, y0 + 18);

    const innerX = x0 + 10;
    const innerY = y0 + 26;
    const innerW = w - 20;
    const innerH = h - 66;

    ctx.strokeStyle = 'rgba(160, 175, 168, 0.28)';
    ctx.lineWidth = 1;
    ctx.strokeRect(innerX + 0.5, innerY + 0.5, innerW - 1, innerH - 1);

    const lonSpan = Math.max(1e-6, bbox.east - bbox.west);
    const latSpan = Math.max(1e-6, bbox.north - bbox.south);
    const drawCount = Math.min(obsList.length, 1500);
    for (let i = 0; i < drawCount; i++) {
      const obs = obsList[i];
      const lon = Number(obs.longitude), lat = Number(obs.latitude);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
      if (lon < bbox.west || lon > bbox.east || lat < bbox.south || lat > bbox.north) {
        continue;
      }
      const px = innerX + ((lon - bbox.west) / lonSpan) * innerW;
      const py = innerY + ((bbox.north - lat) / latSpan) * innerH;
      ctx.fillStyle = confidenceColor(obs.confidence);
      ctx.beginPath();
      ctx.arc(px, py, obs.observation_id === state.satellite.selectedObsId ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    const statusText = state.satellite.status
      ? `${state.satellite.status.state_label} · ${obsList.length} pts`
      : 'OFFLINE · 0 pts';
    ctx.fillStyle = '#cfcac0';
    ctx.font = '11px Consolas, monospace';
    ctx.fillText(`${bbox.west.toFixed(2)}–${bbox.east.toFixed(2)}E, ${bbox.south.toFixed(2)}–${bbox.north.toFixed(2)}N`, x0 + 10, y0 + h - 22);
    ctx.fillStyle = '#f0ebe0';
    ctx.fillText(statusText, x0 + 10, y0 + h - 7);
    ctx.restore();
  }

  // ---------- Geographic satellite map: NASA GIBS imagery + NASA FIRMS hotspots ----------
  // Projection: EPSG:4326 plate carrée (linear lon/lat), which is the native grid of the
  // GIBS EPSG:4326 tiles. Imagery tiles and FIRMS WGS-84 points are both drawn with the same
  // lonToX/latToY transform, so they stay aligned at every zoom/pan/date.
  const MAP_PAD = { left: 70, right: 16, top: 40, bottom: 56 };
  const KM_PER_DEG_LAT = 111.32;
  const MAX_TILES_PER_VIEW = 64;
  const TILE_CACHE_LIMIT = 300;

  function mapPlot() {
    const W = els.satCanvas.width, H = els.satCanvas.height;
    return { x: MAP_PAD.left, y: MAP_PAD.top, w: W - MAP_PAD.left - MAP_PAD.right, h: H - MAP_PAD.top - MAP_PAD.bottom };
  }

  function fitViewToBbox(bb) {
    const p = mapPlot();
    const pad = 1.08;
    return {
      cx: (bb.west + bb.east) / 2,
      cy: (bb.south + bb.north) / 2,
      dpp: Math.max(((bb.east - bb.west) * pad) / p.w, ((bb.north - bb.south) * pad) / p.h),
    };
  }

  function ensureMapView() {
    if (!state.imagery.view) state.imagery.view = fitViewToBbox(state.satellite.defaultBbox);
    return state.imagery.view;
  }

  function currentProduct() {
    return state.imagery.productId ? state.imagery.productsById[state.imagery.productId] || null : null;
  }

  function minDegPerPx() {
    const prod = currentProduct();
    const finest = prod && prod.finest_deg_per_px ? prod.finest_deg_per_px : 0.002197265625;
    return finest / 8; // allow up to 8x overzoom (labelled as such)
  }

  function clampView(v) {
    v.dpp = clamp(v.dpp, minDegPerPx(), 0.08);
    const p = mapPlot();
    const halfH = (v.dpp * p.h) / 2;
    v.cy = clamp(v.cy, -90 + halfH, 90 - halfH);
    v.cx = clamp(v.cx, -180, 180);
    return v;
  }

  function viewBounds(v, p) {
    return {
      west: v.cx - (v.dpp * p.w) / 2,
      east: v.cx + (v.dpp * p.w) / 2,
      north: v.cy + (v.dpp * p.h) / 2,
      south: v.cy - (v.dpp * p.h) / 2,
    };
  }

  function canvasPoint(evt) {
    const rect = els.satCanvas.getBoundingClientRect();
    return {
      x: (evt.clientX - rect.left) * (els.satCanvas.width / rect.width),
      y: (evt.clientY - rect.top) * (els.satCanvas.height / rect.height),
    };
  }

  function pointToLonLat(pt) {
    const v = ensureMapView(), p = mapPlot(), b = viewBounds(v, p);
    return { lon: b.west + (pt.x - p.x) * v.dpp, lat: b.north - (pt.y - p.y) * v.dpp };
  }

  function zoomMapAt(factor, pt) {
    const v = ensureMapView(), p = mapPlot();
    const anchor = pt || { x: p.x + p.w / 2, y: p.y + p.h / 2 };
    const ll = pointToLonLat(anchor);
    v.dpp = v.dpp * factor;
    clampView(v);
    v.cx = ll.lon - (anchor.x - p.x - p.w / 2) * v.dpp;
    v.cy = ll.lat + (anchor.y - p.y - p.h / 2) * v.dpp;
    clampView(v);
    scheduleMapRedraw();
  }

  function panMapPx(dx, dy) {
    const v = ensureMapView();
    v.cx -= dx * v.dpp;
    v.cy += dy * v.dpp;
    clampView(v);
    scheduleMapRedraw();
  }

  function resetMapView() {
    state.imagery.view = fitViewToBbox(state.satellite.defaultBbox);
    scheduleMapRedraw();
  }

  let mapRedrawPending = false;
  function scheduleMapRedraw() {
    if (state.mapView !== 'sat') return;
    if (mapRedrawPending) return;
    mapRedrawPending = true;
    const run = () => { mapRedrawPending = false; drawSatelliteMap(); };
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(run);
    else if (typeof setTimeout === 'function') setTimeout(run, 0);
    else run();
  }

  // ----- date availability (from GIBS capabilities Time ranges returned by the backend) -----
  function parseIsoDay(s) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(s || ''));
    return m ? Date.UTC(+m[1], +m[2] - 1, +m[3]) : NaN;
  }
  const DAY_MS = 86400000;
  function isoDay(ms) { return new Date(ms).toISOString().slice(0, 10); }
  function rangePeriodDays(r) {
    const m = /^P(\d+)D$/.exec(r.period || 'P1D');
    return m ? Math.max(1, +m[1]) : 1;
  }
  function productHasDate(prod, day) {
    const t = parseIsoDay(day);
    if (!prod || !Number.isFinite(t)) return false;
    return (prod.date_ranges || []).some(r => {
      const s = parseIsoDay(r.start), e = parseIsoDay(r.end), p = rangePeriodDays(r);
      return t >= s && t <= e && Math.round((t - s) / DAY_MS) % p === 0;
    });
  }
  function adjacentAvailableDate(prod, day, dir) {
    const t = parseIsoDay(day);
    if (!prod || !Number.isFinite(t)) return null;
    let best = null;
    for (const r of prod.date_ranges || []) {
      const s = parseIsoDay(r.start), e = parseIsoDay(r.end), p = rangePeriodDays(r);
      if (dir < 0) {
        if (s >= t) continue;
        let c = Math.min(e, t - DAY_MS);
        c = s + Math.floor(Math.round((c - s) / DAY_MS) / p) * p * DAY_MS;
        if (best === null || c > best) best = c;
      } else {
        if (e <= t) continue;
        let c = Math.max(s, t + DAY_MS);
        c = s + Math.ceil(Math.round((c - s) / DAY_MS) / p) * p * DAY_MS;
        if (c <= e && (best === null || c < best)) best = c;
      }
    }
    return best === null ? null : isoDay(best);
  }

  // ----- tiles -----
  function chooseTileMatrix(prod, dpp) {
    const ms = prod.tile_matrices || [];
    let chosen = ms[0];
    for (const m of ms) { chosen = m; if (m.deg_per_px <= dpp) break; }
    return chosen;
  }

  function tileKey(pid, day, z, r, c) { return `${pid}|${day}|${z}|${r}|${c}`; }

  function decodeTileBlob(blob) {
    if (typeof createImageBitmap === 'function') return createImageBitmap(blob);
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(blob);
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('image decode failed')); };
      img.src = url;
    });
  }

  function evictTiles() {
    const tiles = state.imagery.tiles;
    while (tiles.size > TILE_CACHE_LIMIT) {
      const oldestKey = tiles.keys().next().value;
      const t = tiles.get(oldestKey);
      if (t && t.img && typeof t.img.close === 'function') t.img.close();
      tiles.delete(oldestKey);
    }
  }

  function requestTile(pid, day, z, r, c) {
    const key = tileKey(pid, day, z, r, c);
    const tiles = state.imagery.tiles;
    const existing = tiles.get(key);
    if (existing) {
      // refresh LRU position
      tiles.delete(key); tiles.set(key, existing);
      return existing;
    }
    const t = { key, z, r, c, status: 'loading', img: null, cache: null, fetchedAt: null, error: null, httpStatus: null };
    tiles.set(key, t);
    evictTiles();
    const url = `${state.api.base}/api/satellite/imagery/tiles/${encodeURIComponent(pid)}/${day}/${z}/${r}/${c}`;
    fetch(url, { headers: { 'Accept': 'image/*' } }).then(async (res) => {
      t.httpStatus = res.status;
      if (!res.ok) {
        let detail = null;
        try { detail = JSON.parse(await res.text()); } catch (_) { /* non-JSON */ }
        t.status = res.status === 404 ? 'missing' : 'error';
        t.error = (detail && detail.detail) || `HTTP ${res.status}`;
        return;
      }
      const ctype = (res.headers && res.headers.get && res.headers.get('content-type')) || '';
      if (!ctype.startsWith('image/')) { t.status = 'error'; t.error = `Unexpected content-type ${ctype || 'none'}`; return; }
      t.cache = res.headers.get('X-Imagery-Cache');
      t.fetchedAt = res.headers.get('X-Imagery-Fetched-At');
      t.img = await decodeTileBlob(await res.blob());
      t.status = 'ok';
    }).catch((err) => {
      t.status = 'error';
      t.error = err && err.message ? err.message : 'network error';
    }).finally(() => {
      state.imagery.pixelStats = null;
      scheduleMapRedraw();
    });
    return t;
  }

  // Draw a coarser already-loaded tile of the SAME product and date as a placeholder.
  function drawParentFallback(prod, day, m, r, c, rect) {
    const ms = prod.tile_matrices;
    const idx0 = ms.findIndex(x => x.level === m.level);
    for (let up = 1; up <= 3 && idx0 - up >= 0; up++) {
      const pm = ms[idx0 - up];
      const tileWest = m.top_left_lon + c * m.tile_span_deg;
      const tileNorth = m.top_left_lat - r * m.tile_span_deg;
      const pc = Math.floor((tileWest - pm.top_left_lon) / pm.tile_span_deg + 1e-9);
      const pr = Math.floor((pm.top_left_lat - tileNorth) / pm.tile_span_deg + 1e-9);
      const pt = state.imagery.tiles.get(tileKey(prod.id, day, pm.level, pr, pc));
      if (!pt || pt.status !== 'ok' || !pt.img) continue;
      const pxPerDeg = pm.tile_width / pm.tile_span_deg;
      const sx = (tileWest - (pm.top_left_lon + pc * pm.tile_span_deg)) * pxPerDeg;
      const sy = ((pm.top_left_lat - pr * pm.tile_span_deg) - tileNorth) * pxPerDeg;
      const sw = m.tile_span_deg * pxPerDeg;
      satCtx.drawImage(pt.img, sx, sy, sw, sw, rect.x, rect.y, rect.s, rect.s);
      return true;
    }
    return false;
  }

  function drawImageryTiles(v, p, b) {
    const im = state.imagery;
    const prod = currentProduct();
    const summary = { total: 0, ok: 0, loading: 0, missing: 0, error: 0, stale: 0, level: null, overzoom: false, errors: [], fetchedAt: [] };
    im.lastSummary = summary;
    if (!state.layers.imagery || !prod || !im.date || !state.api.available) return summary;
    const m = chooseTileMatrix(prod, v.dpp);
    if (!m) return summary;
    summary.level = m.level;
    summary.levelDegPerPx = m.deg_per_px;
    summary.overzoom = v.dpp < m.deg_per_px * 0.999;
    const span = m.tile_span_deg;
    const c0 = clamp(Math.floor((b.west - m.top_left_lon) / span), 0, m.matrix_width - 1);
    const c1 = clamp(Math.floor((b.east - m.top_left_lon) / span - 1e-9), 0, m.matrix_width - 1);
    const r0 = clamp(Math.floor((m.top_left_lat - b.north) / span), 0, m.matrix_height - 1);
    const r1 = clamp(Math.floor((m.top_left_lat - b.south) / span - 1e-9), 0, m.matrix_height - 1);
    if ((c1 - c0 + 1) * (r1 - r0 + 1) > MAX_TILES_PER_VIEW) return summary;
    const sizePx = span / v.dpp;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        summary.total++;
        const t = requestTile(prod.id, im.date, m.level, r, c);
        const rect = {
          x: p.x + (m.top_left_lon + c * span - b.west) / v.dpp,
          y: p.y + (b.north - (m.top_left_lat - r * span)) / v.dpp,
          s: sizePx,
        };
        if (t.status === 'ok' && t.img) {
          satCtx.drawImage(t.img, rect.x, rect.y, rect.s, rect.s);
          summary.ok++;
          if (t.cache === 'stale') summary.stale++;
          if (t.fetchedAt) summary.fetchedAt.push(t.fetchedAt);
        } else {
          if (t.status === 'loading') { summary.loading++; drawParentFallback(prod, im.date, m, r, c, rect); }
          else if (t.status === 'missing') { summary.missing++; summary.errors.push(t.error); }
          else { summary.error++; summary.errors.push(t.error); }
        }
      }
    }
    return summary;
  }

  // Measure the actually rendered imagery pixels inside the plot (before overlays are drawn).
  function measureRenderedImagery(p, summary) {
    const im = state.imagery;
    if (!summary.total || summary.loading || typeof satCtx.getImageData !== 'function') return;
    const v = im.view;
    const statsKey = `${im.productId}|${im.date}|${v.cx.toFixed(5)}|${v.cy.toFixed(5)}|${v.dpp.toExponential(4)}|${summary.ok}`;
    if (im.pixelStats && im.pixelStats.key === statsKey) return;
    let data;
    try { data = satCtx.getImageData(p.x, p.y, p.w, p.h).data; } catch (_) { return; }
    let n = 0, valid = 0, sr = 0, sg = 0, sb = 0;
    for (let i = 0; i < data.length; i += 4 * 7) {
      const r = data[i], g = data[i + 1], b2 = data[i + 2];
      n++;
      // GIBS Corrected Reflectance renders "no data" (not yet observed / outside swath) as black.
      if (r + g + b2 > 24) { valid++; sr += r; sg += g; sb += b2; }
    }
    im.pixelStats = {
      key: statsKey,
      sampled: n,
      validFraction: n ? valid / n : 0,
      meanRgb: valid ? [Math.round(sr / valid), Math.round(sg / valid), Math.round(sb / valid)] : null,
    };
    // The newest day is often blank here because the satellite has not passed over yet.
    const prod = currentProduct();
    if (im.pixelStats.validFraction >= 0.02) im.autoSteps = 0;
    else if (im.autoSteps > 0 && prod) {
      const blank = im.date, day = adjacentAvailableDate(prod, im.date, -1);
      if (day) setTimeout(() => { if (im.date === blank) setImageryDate(day, `No image here on ${blank} yet, so this is ${day}.`, true); }, 0);
    }
  }

  function niceStep(span, target) {
    const steps = [20, 10, 5, 2, 1, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005];
    for (const s of steps) if (span / s >= target) return s;
    return steps[steps.length - 1];
  }

  function fmtCoord(val, pos, neg, step) {
    const d = step >= 1 ? 0 : (step >= 0.1 ? 1 : (step >= 0.01 ? 2 : 3));
    return `${Math.abs(val).toFixed(d)}°${val >= 0 ? pos : neg}`;
  }

  function visibleHotspots() {
    const list = state.satellite.observations || [];
    if (state.imagery.matchDate && state.imagery.date) {
      return list.filter(o => (o.acq_date || String(o.acq_timestamp_utc || '').slice(0, 10)) === state.imagery.date);
    }
    return list;
  }

  function drawSatelliteMap() {
    if (!satCtx || !els.satCanvas) return;
    const W = els.satCanvas.width, H = els.satCanvas.height;
    const p = mapPlot();
    const v = clampView(ensureMapView());
    const b = viewBounds(v, p);
    const lonToX = lon => p.x + (lon - b.west) / v.dpp;
    const latToY = lat => p.y + (b.north - lat) / v.dpp;
    const im = state.imagery;

    satCtx.clearRect(0, 0, W, H);
    satCtx.fillStyle = '#0f1412';
    satCtx.fillRect(0, 0, W, H);
    satCtx.fillStyle = '#05070a';
    satCtx.fillRect(p.x, p.y, p.w, p.h);

    satCtx.save();
    if (typeof satCtx.rect === 'function' && typeof satCtx.clip === 'function') {
      satCtx.beginPath();
      satCtx.rect(p.x, p.y, p.w, p.h);
      satCtx.clip();
    }

    // 1) Real satellite imagery (NASA GIBS)
    const summary = drawImageryTiles(v, p, b);
    measureRenderedImagery(p, summary);

    // 2) Graticule
    const step = niceStep(b.east - b.west, 4);
    satCtx.strokeStyle = 'rgba(220, 230, 225, 0.22)';
    satCtx.lineWidth = 1;
    satCtx.font = '12px Consolas, monospace';
    const lonLabels = [], latLabels = [];
    for (let lon = Math.ceil(b.west / step) * step; lon <= b.east; lon += step) {
      const x = lonToX(lon);
      satCtx.beginPath(); satCtx.moveTo(x + 0.5, p.y); satCtx.lineTo(x + 0.5, p.y + p.h); satCtx.stroke();
      lonLabels.push([x, lon]);
    }
    for (let lat = Math.ceil(b.south / step) * step; lat <= b.north; lat += step) {
      const y = latToY(lat);
      satCtx.beginPath(); satCtx.moveTo(p.x, y + 0.5); satCtx.lineTo(p.x + p.w, y + 0.5); satCtx.stroke();
      latLabels.push([y, lat]);
    }

    // 3) Monitored bounding box
    const def = state.satellite.defaultBbox;
    const bx1 = lonToX(def.west), bx2 = lonToX(def.east), by1 = latToY(def.north), by2 = latToY(def.south);
    satCtx.strokeStyle = 'rgba(255, 196, 120, 0.95)';
    satCtx.setLineDash([8, 5]);
    satCtx.lineWidth = 2;
    satCtx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
    satCtx.setLineDash([]);
    satCtx.fillStyle = '#ffd9a8';
    satCtx.font = 'bold 12px Consolas, monospace';
    satCtx.textAlign = 'left';
    satCtx.fillText('Monitored region', bx1 + 6, by1 - 6);

    // 4) FIRMS hotspots at their original WGS-84 coordinates
    const projected = [];
    const obsList = visibleHotspots();
    const count = obsList.length;
    if (state.layers.satellite) {
      for (const obs of obsList) {
        const lon = Number(obs.longitude), lat = Number(obs.latitude);
        if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
        const x = lonToX(lon), y = latToY(lat);
        const col = confidenceColor(obs.confidence);
        // Detection pixel footprint: scan (along-scan, ~E-W) x track (along-track, ~N-S) in km.
        const scanKm = Number(obs.scan) > 0 ? Number(obs.scan) : 0.375;
        const trackKm = Number(obs.track) > 0 ? Number(obs.track) : 0.375;
        const fw = (scanKm / (KM_PER_DEG_LAT * Math.cos(lat * Math.PI / 180))) / v.dpp;
        const fh = (trackKm / KM_PER_DEG_LAT) / v.dpp;
        if (fw >= 5) {
          satCtx.strokeStyle = col;
          satCtx.lineWidth = 1.5;
          satCtx.strokeRect(x - fw / 2, y - fh / 2, fw, fh);
        }
        const r = fw >= 5 ? 3 : markerRadius(obs.frp, count);
        projected.push({ x, y, r: Math.max(r, fw / 2), obs });
        const isSel = obs.observation_id === state.satellite.selectedObsId;
        const isHov = obs.observation_id === state.satellite.hoverObsId;
        if (isSel || isHov) {
          satCtx.beginPath();
          satCtx.strokeStyle = isSel ? '#ffe2a8' : 'rgba(255,255,255,0.85)';
          satCtx.lineWidth = isSel ? 3 : 2;
          satCtx.arc(x, y, Math.max(r, fw / 2) + 6, 0, Math.PI * 2);
          satCtx.stroke();
        }
        satCtx.beginPath();
        satCtx.fillStyle = col;
        satCtx.arc(x, y, r, 0, Math.PI * 2);
        satCtx.fill();
        satCtx.strokeStyle = '#181012';
        satCtx.lineWidth = 1;
        satCtx.stroke();
      }
    }
    state.satellite.projectedPoints = projected;

    // 5) In-map status messages (imagery / hotspot empty & error states)
    const notes = [];
    if (!state.api.available) notes.push('Backend API offline — no satellite imagery or detections available.');
    else if (!state.layers.imagery) notes.push('Imagery layer is off.');
    else if (im.error) notes.push(`Imagery unavailable: ${im.error}`);
    else if (!currentProduct()) notes.push(im.loading ? 'Loading NASA GIBS product catalog…' : 'No imagery product available.');
    else if (summary.total && summary.missing + summary.error === summary.total) {
      notes.push(`NASA GIBS returned no tiles for ${im.date}: ${summary.errors[0] || 'unavailable'}`);
    } else if (summary.total && (summary.missing + summary.error) > 0) {
      notes.push(`${summary.missing + summary.error} of ${summary.total} imagery tiles failed to load.`);
    }
    if (state.layers.satellite && state.api.available && count === 0) {
      notes.push(im.matchDate
        ? `No stored FIRMS detections acquired on ${im.date || '—'} (UTC) in the current filter.`
        : 'No stored FIRMS detections in the current filter window.');
    }
    if (notes.length) {
      satCtx.font = '13px Segoe UI, sans-serif';
      satCtx.textAlign = 'left';
      let ny = p.y + 10;
      for (const n of notes) {
        const w = Math.min(p.w - 20, (typeof satCtx.measureText === 'function' ? satCtx.measureText(n).width : n.length * 7) + 16);
        satCtx.fillStyle = 'rgba(12, 16, 14, 0.82)';
        satCtx.fillRect(p.x + 10, ny, w, 22);
        satCtx.fillStyle = '#f1e6cf';
        satCtx.fillText(n, p.x + 18, ny + 15);
        ny += 26;
      }
    }

    // 6) Scale bar (E-W distance at view centre latitude)
    const kmPerPx = v.dpp * KM_PER_DEG_LAT * Math.cos(v.cy * Math.PI / 180);
    const targetKm = kmPerPx * 140;
    const kmSteps = [500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1];
    const scaleKm = kmSteps.find(s => s <= targetKm) || 0.1;
    const barPx = scaleKm / kmPerPx;
    const sx = p.x + p.w - barPx - 16, sy = p.y + p.h - 16;
    satCtx.fillStyle = 'rgba(12,16,14,0.75)';
    satCtx.fillRect(sx - 8, sy - 22, barPx + 16, 30);
    satCtx.strokeStyle = '#ece8df';
    satCtx.lineWidth = 2.5;
    satCtx.beginPath();
    satCtx.moveTo(sx, sy); satCtx.lineTo(sx + barPx, sy);
    satCtx.moveTo(sx, sy - 5); satCtx.lineTo(sx, sy + 5);
    satCtx.moveTo(sx + barPx, sy - 5); satCtx.lineTo(sx + barPx, sy + 5);
    satCtx.stroke();
    satCtx.fillStyle = '#ece8df';
    satCtx.font = 'bold 12px Consolas, monospace';
    satCtx.fillText(`${scaleKm} km`, sx, sy - 8);

    satCtx.restore();

    // Frame + axis labels (outside clip)
    satCtx.strokeStyle = '#536059';
    satCtx.lineWidth = 1.5;
    satCtx.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);
    satCtx.fillStyle = '#c4c9c3';
    satCtx.font = '12px Consolas, monospace';
    satCtx.textAlign = 'center';
    for (const [x, lon] of lonLabels) satCtx.fillText(fmtCoord(lon, 'E', 'W', step), x, p.y + p.h + 16);
    satCtx.textAlign = 'right';
    for (const [y, lat] of latLabels) satCtx.fillText(fmtCoord(lat, 'N', 'S', step), p.x - 6, y + 4);

    // Title / attribution: what is real imagery vs detections vs simulation.
    const prod = currentProduct();
    satCtx.textAlign = 'left';
    satCtx.fillStyle = '#f2ede4';
    satCtx.font = 'bold 13px Consolas, monospace';
    const title = prod && state.layers.imagery
      ? `NASA GIBS imagery: ${prod.name} · ${im.date} (UTC day)`
      : 'NASA GIBS imagery: off / unavailable';
    satCtx.fillText(title, p.x, 16);
    satCtx.fillStyle = '#b4bbb5';
    satCtx.font = '12px Consolas, monospace';
    satCtx.fillText(`NASA FIRMS hotspots: ${count} shown · simulated fire not shown (sim grid not georeferenced)`, p.x, 32);

    const items = [['High', '#ff4d6d'], ['Nominal', '#ff9f43'], ['Low', '#f2d06b']];
    let cx = p.x + 150;
    const ly = H - 20;
    satCtx.font = '12px Consolas, monospace';
    satCtx.fillStyle = '#a6a39a';
    satCtx.fillText('Confidence:', cx, ly + 4);
    cx += 90;
    for (const [label, color] of items) {
      satCtx.fillStyle = color;
      satCtx.beginPath(); satCtx.arc(cx + 5, ly, 5, 0, Math.PI * 2); satCtx.fill();
      satCtx.fillStyle = '#ece8df';
      satCtx.fillText(label, cx + 14, ly + 4);
      cx += 76;
    }
    satCtx.fillStyle = '#a6a39a';
    satCtx.fillText('□ scan×track pixel', cx + 4, ly + 4);
    satCtx.textAlign = 'start';
    satCtx.textBaseline = 'alphabetic';

    publishMapDebugState(summary, b);
    renderImageryMeta();
  }

  // Expose what is actually drawn as data attributes (used by browser verification).
  function publishMapDebugState(summary, b) {
    const ds = els.satCanvas.dataset;
    if (!ds) return;
    const st = state.imagery.pixelStats;
    ds.imageryProduct = state.imagery.productId || '';
    ds.imageryDate = state.imagery.date || '';
    ds.tilesTotal = String(summary.total);
    ds.tilesOk = String(summary.ok);
    ds.tilesLoading = String(summary.loading);
    ds.tilesMissing = String(summary.missing);
    ds.tilesError = String(summary.error);
    ds.tileLevel = summary.level == null ? '' : String(summary.level);
    ds.viewBounds = [b.west, b.south, b.east, b.north].map(x => x.toFixed(5)).join(',');
    ds.validPixelFraction = st ? st.validFraction.toFixed(4) : '';
    ds.meanRgb = st && st.meanRgb ? st.meanRgb.join(',') : '';
    ds.hotspotsDrawn = String((state.satellite.projectedPoints || []).length);
  }

  function renderImageryMeta() {
    if (!els.imageryMeta) return;
    const im = state.imagery;
    const prod = currentProduct();
    if (!state.api.available) {
      els.imageryMeta.textContent = 'Imagery unavailable: backend API offline.';
      if (els.imageryPill) setPill(els.imageryPill, 'IMAGERY: OFFLINE', 'pill-danger');
      return;
    }
    if (im.error && !prod) {
      els.imageryMeta.textContent = `NASA GIBS imagery unavailable: ${im.error}`;
      if (els.imageryPill) setPill(els.imageryPill, 'IMAGERY: UNAVAILABLE', 'pill-danger');
      return;
    }
    if (!prod) {
      els.imageryMeta.textContent = im.loading ? 'Loading NASA GIBS capabilities (first load can take ~20 s)…' : 'No imagery product selected.';
      if (els.imageryPill) setPill(els.imageryPill, 'IMAGERY: LOADING', 'pill-neutral');
      return;
    }
    const s = im.lastSummary || {};
    const todayMs = Date.now();
    const ageDays = Math.floor((todayMs - parseIsoDay(im.date)) / DAY_MS);
    const isLatest = im.date === prod.latest_date;
    const ageText = isLatest
      ? `latest date GIBS lists for this product, ${ageDays} d old`
      : `archive date, ${ageDays} d old (latest available ${prod.latest_date})`;
    const mPerPx = s.levelDegPerPx ? Math.round(s.levelDegPerPx * KM_PER_DEG_LAT * 1000) : null;
    const parts = [
      `${prod.name} — ${prod.platform} ${prod.instrument}, bands ${prod.bands}`,
      prod.sensor_resolution,
      `Date ${im.date} (UTC data-day composite; ${ageText})`,
      s.total ? `Tiles ${s.ok}/${s.total} loaded${s.loading ? `, ${s.loading} loading` : ''}${s.missing ? `, ${s.missing} missing` : ''}${s.error ? `, ${s.error} failed` : ''}${s.stale ? `, ${s.stale} served from stale cache` : ''}` : '',
      s.level != null ? `GIBS level ${s.level} (~${mPerPx} m/px)${s.overzoom ? ' — overzoomed beyond native tile resolution' : ''}` : '',
      im.pixelStats ? `Non-black (observed) pixels in view: ${(im.pixelStats.validFraction * 100).toFixed(1)}%` : '',
    ].filter(Boolean);
    let msg = parts.join(' · ');
    if (im.notice) msg = `${im.notice} ${msg}`;
    els.imageryMeta.textContent = msg;
    if (els.imageryPill) {
      const failed = s.total && s.missing + s.error === s.total;
      if (failed) setPill(els.imageryPill, `IMAGERY: NO TILES ${im.date}`, 'pill-danger');
      else if (isLatest && ageDays <= 2) setPill(els.imageryPill, `IMAGERY: ${im.date} (LATEST)`, 'pill-ok');
      else if (isLatest) setPill(els.imageryPill, `IMAGERY: ${im.date} (LATEST, ${ageDays} D OLD)`, 'pill-warn');
      else setPill(els.imageryPill, `IMAGERY: ${im.date} (ARCHIVE)`, 'pill-neutral');
    }
  }

  function syncImageryControls() {
    const im = state.imagery;
    const prod = currentProduct();
    if (els.imgProductSelect && prod) els.imgProductSelect.value = prod.id;
    if (els.imgDateInput) {
      els.imgDateInput.value = im.date || '';
      if (prod) {
        els.imgDateInput.min = prod.earliest_date || '';
        els.imgDateInput.max = prod.latest_date || '';
      }
      els.imgDateInput.disabled = !prod;
    }
    if (els.btnImgPrev) els.btnImgPrev.disabled = !prod || !adjacentAvailableDate(prod, im.date, -1);
    if (els.btnImgNext) els.btnImgNext.disabled = !prod || !adjacentAvailableDate(prod, im.date, +1);
    if (els.btnImgLatest) els.btnImgLatest.disabled = !prod || im.date === prod.latest_date;
    if (els.imgProductSelect) els.imgProductSelect.disabled = !im.products.length;
  }

  function setImageryDate(day, notice, auto = false) {
    const prod = currentProduct();
    if (!prod) return false;
    state.imagery.autoSteps = auto ? state.imagery.autoSteps - 1 : 0; // a date the person chose is kept, even if blank
    if (day && day === state.imagery.date && !notice) return true; // no-op: keep any current warning visible
    if (!productHasDate(prod, day)) {
      state.imagery.notice = `No ${prod.name} imagery for ${day || '(invalid date)'} — GIBS lists no data that day (gap or outside ${prod.earliest_date} to ${prod.latest_date}). Still showing ${state.imagery.date}.`;
      syncImageryControls();
      renderImageryMeta();
      return false;
    }
    state.imagery.date = day;
    state.imagery.notice = notice || null;
    state.imagery.pixelStats = null;
    syncImageryControls();
    scheduleMapRedraw();
    if (state.imagery.matchDate) { renderSatelliteList(); }
    return true;
  }

  function setImageryProduct(pid) {
    const prod = state.imagery.productsById[pid];
    if (!prod || !prod.available) return;
    const prevDate = state.imagery.date;
    state.imagery.productId = pid;
    state.imagery.pixelStats = null;
    if (prevDate && productHasDate(prod, prevDate)) {
      state.imagery.notice = null;
      syncImageryControls();
      scheduleMapRedraw();
    } else {
      state.imagery.date = null;
      setImageryDate(prod.latest_date, prevDate
        ? `${prevDate} is not available for ${prod.name}; switched to its latest available date ${prod.latest_date}.`
        : null);
      state.imagery.autoSteps = 3;
    }
  }

  async function loadImageryProducts() {
    const im = state.imagery;
    if (!state.api.available) { renderImageryMeta(); return; }
    im.loading = true;
    im.error = null;
    renderImageryMeta();
    try {
      const data = await fetchJson(`${state.api.base}/api/satellite/imagery/products`, { method: 'GET' });
      im.capabilities = data.capabilities || null;
      im.products = data.products || [];
      im.productsById = {};
      for (const p of im.products) im.productsById[p.id] = p;
      if (els.imgProductSelect) {
        els.imgProductSelect.innerHTML = im.products.map(p => {
          const label = p.available
            ? `${p.name} (${p.composite === 'true_color' ? 'true colour' : 'false colour'}, to ${p.latest_date})`
            : `${p.name} — unavailable`;
          return `<option value="${escapeHtml(p.id)}"${p.available ? '' : ' disabled'}>${escapeHtml(label)}</option>`;
        }).join('');
      }
      if (data.capabilities && data.capabilities.stale) {
        im.notice = `GIBS capabilities could not be refreshed (${data.capabilities.last_error || 'error'}); using copy fetched ${data.capabilities.fetched_at}.`;
      }
      if (data.default_product) setImageryProduct(data.default_product);
      else im.error = 'No catalog product is listed in the live GIBS capabilities.';
    } catch (err) {
      im.error = (err.data && err.data.detail) || err.message;
    } finally {
      im.loading = false;
      syncImageryControls();
      renderImageryMeta();
      scheduleMapRedraw();
    }
  }

  function drawCellHighlight(r,c,color,thick) {
    const x = c * CELL_PX, y = r * CELL_PX;
    ctx.strokeStyle = color;
    ctx.lineWidth = thick ? 2 : 1;
    ctx.strokeRect(x+0.5, y+0.5, CELL_PX-1, CELL_PX-1);
  }

  function unitColor(kind) {
    switch(kind) {
      case 'engine': return '#8fc0ff';
      case 'crew': return '#b7e07a';
      case 'dozer': return '#f2c46d';
      case 'aerial': return '#d7b4ff';
      default: return '#cfd8dc';
    }
  }
  function unitGlyph(kind) {
    switch(kind) {
      case 'engine': return 'E';
      case 'crew': return 'C';
      case 'dozer': return 'D';
      case 'aerial': return 'A';
      default: return '?';
    }
  }
  // ---------- Metrics / inspection ----------
  function renderMetrics(frame) {
    const m = frame ? frame.metrics : null;
    const sc = state.scenario;
    const totalAssets = (frame && Array.isArray(frame.assets))
      ? frame.assets.length
      : ((sc && sc.assets) ? sc.assets.length : 0);
    const burnedCells = m ? m.burned_cells : 0;
    const burnedHa = m ? m.burned_area_ha : 0;
    const active = m ? m.active_cells : 0;
    const contain = m ? m.containment_ratio : 1;
    const surv = m ? m.asset_survival : 1;
    const drops = m ? m.resource_drops : 0;
    const breaks = m ? m.firebreaks_built : 0;
    const safeAssets = Math.round(surv * totalAssets);

    els.mBurned.textContent = `${burnedHa} ha`;
    els.mActive.textContent = `${active} cells`;
    els.mContain.textContent = `${Math.round(contain * 100)}%`;
    els.mAssets.textContent = `${safeAssets}/${totalAssets}`;
    els.mOps.textContent = `${drops} / ${breaks}`;

    // color cues
    els.mContain.style.color = contain > 0.8 ? '#cfe7c8' : (contain > 0.5 ? '#f0deb8' : '#f2c2b8');
    els.mAssets.style.color = safeAssets === totalAssets ? '#cfe7c8' : '#f2c2b8';
  }

  function describeBurnState(code) {
    switch (code) {
      case 0: return ['Unburned', 'tag-ok'];
      case 1: return ['Burning', 'tag-fire'];
      case 2: return ['Burned', 'tag-burned'];
      case 3: return ['Extinguished', 'tag-warn'];
      default: return ['Unknown', ''];
    }
  }

  function renderInspection(frame) {
    if (!frame || !state.selectedCell) {
      els.inspectCoord.textContent = 'No cell selected';
      els.inspectBody.innerHTML = '<p class="inspect-empty">Click a grid cell to inspect terrain, fuel, fire state, suppression, and nearby units/assets.</p>';
      return;
    }
    const {r,c} = state.selectedCell;
    const i = idx(r,c);
    const burn = getLayer(frame,'burn_state');
    const fuel = getLayer(frame,'fuel');
    const moist = getLayer(frame,'moisture');
    const elev = getLayer(frame,'elevation');
    const inten = getLayer(frame,'intensity');
    const supp = getLayer(frame,'suppression');
    const fb = getLayer(frame,'firebreak');

    const bs = burn ? burn[i] : 0;
    const [bsLabel, bsClass] = describeBurnState(bs);
    const f = fuel ? fuel[i] : null;
    const mo = moist ? moist[i] : null;
    const el = elev ? elev[i] : null;
    const it = inten ? inten[i] : null;
    const su = supp ? supp[i] : null;
    const isFb = fb ? !!fb[i] : false;

    // Asset / units at or near cell
    const assets = getAssetsForFrame(frame);
    const assetHere = assets.find(a => a.r===r && a.c===c);
    const unitsHere = (frame.units || []).filter(u => u.row===r && u.col===c);
    const unitsNear = (frame.units || []).filter(u => Math.abs(u.row-r)+Math.abs(u.col-c) <= 2 && !(u.row===r && u.col===c));

    const rows = [];
    rows.push(`<div class="kv"><span class="k">Cell</span><span class="v">r ${r}, c ${c}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Burn state</span><span class="v"><span class="tag ${bsClass}">${bsLabel}</span></span></div>`);
    rows.push(`<div class="kv"><span class="k">Elevation</span><span class="v">${el!=null ? Number(el).toFixed(1)+' m' : 'n/a'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Fuel load</span><span class="v">${f!=null ? Number(f).toFixed(3) : 'n/a'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Moisture</span><span class="v">${mo!=null ? Number(mo).toFixed(3) : 'n/a'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Fire intensity</span><span class="v">${it!=null ? Number(it).toFixed(3) : 'n/a'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Suppression</span><span class="v">${su!=null ? Number(su).toFixed(3) : 'n/a'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Firebreak</span><span class="v">${isFb ? '<span class="tag tag-warn">YES</span>' : 'No'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Asset</span><span class="v">${assetHere ? escapeHtml(assetHere.id) : 'None'}</span></div>`);
    rows.push(`<div class="kv"><span class="k">Units here</span><span class="v">${unitsHere.length ? escapeHtml(unitsHere.map(u=>u.id).join(', ')) : 'None'}</span></div>`);
    if (unitsNear.length) {
      rows.push(`<div class="kv"><span class="k">Units nearby</span><span class="v">${escapeHtml(unitsNear.map(u=>`${u.id}(${u.row},${u.col})`).join(', '))}</span></div>`);
    }

    els.inspectCoord.textContent = `r ${r}, c ${c} · ${GRID*100/1000}km grid`;
    els.inspectBody.innerHTML = rows.join('');
  }

  function renderObservationInspection(obs) {
    if (!obs) return;
    const rows = [
      `<div class="kv"><span class="k">Source dataset</span><span class="v">${escapeHtml(obs.source_dataset || 'n/a')}</span></div>`,
      `<div class="kv"><span class="k">Satellite / Inst</span><span class="v">${escapeHtml(obs.satellite || 'n/a')} / ${escapeHtml(obs.instrument || 'VIIRS')}</span></div>`,
      `<div class="kv"><span class="k">Acquisition UTC</span><span class="v">${escapeHtml(obs.acq_timestamp_utc || 'n/a')}</span></div>`,
      `<div class="kv"><span class="k">Coordinates</span><span class="v">${Number(obs.latitude).toFixed(5)}°, ${Number(obs.longitude).toFixed(5)}°</span></div>`,
      `<div class="kv"><span class="k">Confidence</span><span class="v"><span class="tag ${confidenceTagClass(obs.confidence)}">${escapeHtml(confidenceLabel(obs.confidence))}</span></span></div>`,
      `<div class="kv"><span class="k">FRP</span><span class="v">${obs.frp != null ? Number(obs.frp).toFixed(2) + ' MW' : 'n/a'}</span></div>`,
      `<div class="kv"><span class="k">Brightness (TI4/canon)</span><span class="v">${obs.brightness != null ? Number(obs.brightness).toFixed(2) + ' K' : 'n/a'}</span></div>`,
      `<div class="kv"><span class="k">Bright TI5</span><span class="v">${obs.bright_ti5 != null ? Number(obs.bright_ti5).toFixed(2) + ' K' : 'n/a'}</span></div>`,
      `<div class="kv"><span class="k">Scan / Track</span><span class="v">${obs.scan != null ? Number(obs.scan).toFixed(2) : 'n/a'} / ${obs.track != null ? Number(obs.track).toFixed(2) : 'n/a'} km</span></div>`,
      `<div class="kv"><span class="k">Day / Night</span><span class="v">${escapeHtml(obs.daynight || 'n/a')}</span></div>`,
      `<div class="kv"><span class="k">Version</span><span class="v">${escapeHtml(obs.version || 'n/a')}</span></div>`,
      `<div class="kv"><span class="k">Location meaning</span><span class="v">Pixel centre; true fire may be anywhere in the ${obs.scan != null ? Number(obs.scan).toFixed(2) : '~0.38'} × ${obs.track != null ? Number(obs.track).toFixed(2) : '~0.38'} km pixel</span></div>`,
      `<div class="kv"><span class="k">Ingested (UTC)</span><span class="v">${escapeHtml(obs.ingested_at || 'n/a')}</span></div>`,
      `<div class="kv"><span class="k">Obs ID</span><span class="v" style="font-size:9px">${escapeHtml(obs.observation_id || '')}</span></div>`,
    ];
    els.inspectCoord.textContent = `${obs.instrument || 'FIRMS'} · ${Number(obs.latitude).toFixed(4)}°N, ${Number(obs.longitude).toFixed(4)}°E`;
    els.inspectBody.innerHTML = rows.join('');
  }

  function renderCurrentFrame() {
    const frame = currentFrame();
    renderMetrics(frame);
    if (state.mapView === 'sat') {
      drawSatelliteMap();
      const selObs = state.satellite.observations.find(o => o.observation_id === state.satellite.selectedObsId);
      if (selObs) {
        renderObservationInspection(selObs);
      } else {
        els.inspectCoord.textContent = 'No hotspot selected';
        els.inspectBody.innerHTML = '<p class="inspect-empty">Click a satellite hotspot marker on the WGS-84 map or select a row from Recent Detections to inspect timestamp, satellite, confidence, FRP, brightness, and source.</p>';
      }
    } else {
      draw();
      renderInspection(frame);
    }
  }

  function setMapView(mode) {
    state.mapView = mode === 'sat' ? 'sat' : 'sim';
    const isSat = state.mapView === 'sat';
    if (els.btnViewSim) {
      els.btnViewSim.classList.toggle('active', !isSat);
      els.btnViewSim.setAttribute('aria-selected', String(!isSat));
    }
    if (els.btnViewSat) {
      els.btnViewSat.classList.toggle('active', isSat);
      els.btnViewSat.setAttribute('aria-selected', String(isSat));
    }
    if (els.canvas) els.canvas.hidden = isSat;
    if (els.satCanvas) els.satCanvas.hidden = !isSat;
    if (els.imageryBar) els.imageryBar.hidden = !isSat;
    if (els.imageryMeta) els.imageryMeta.hidden = !isSat;
    if (els.imageryPill) els.imageryPill.hidden = !isSat;
    if (els.mapSubtitle) {
      els.mapSubtitle.textContent = isSat
        ? 'NASA GIBS imagery + NASA FIRMS hotspots · WGS-84 / EPSG:4326 · drag to pan, wheel to zoom, click a hotspot'
        : '64×64 grid · 100 m cells · click a cell to inspect';
    }
    if (els.hoverOverlay) {
      els.hoverOverlay.textContent = isSat ? 'Hover a hotspot' : 'Hover a cell';
    }
    renderCurrentFrame();
  }

  // ---------- Satellite Intelligence API integration ----------
  function satPillClass(st) {
    if (!st) return 'pill-warn';
    switch (st.state) {
      case 'recent': return 'pill-sat-live';
      case 'auth_error': return 'pill-danger';
      case 'delayed': return 'pill-warn';
      case 'stale': return 'pill-warn';
      case 'no_data': return 'pill-neutral';
      case 'offline': return 'pill-danger';
      case 'not_configured': return 'pill-muted';
      default: return 'pill-muted';
    }
  }

  function fmtAgeMinutes(mins) {
    if (mins == null || !Number.isFinite(Number(mins))) return '—';
    const m = Math.round(Number(mins));
    if (m < 60) return `${m} min ago`;
    const h = Math.floor(m / 60);
    const rem = m % 60;
    return `${h}h ${rem}m ago`;
  }

  function fmtShortUtc(iso) {
    if (!iso) return 'None';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const pad = n => String(n).padStart(2, '0');
    return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
  }

  function renderSatellitePanel() {
    const st = state.satellite.status;
    if (!els.satPanelPill) return;

    if (!state.api.available) {
      setPill(els.satStatusPill, 'SAT: OFFLINE', 'pill-danger');
      setPill(els.satPanelPill, 'OFFLINE', 'pill-danger');
      els.satReachable.textContent = 'No (API offline)';
      els.satLastFetch.textContent = 'Unavailable';
      els.satLatestObs.textContent = 'Unavailable';
      els.satFreshness.textContent = 'OFFLINE';
      els.satCount.textContent = '0';
      els.satMessage.textContent = 'Backend API offline. Satellite observations are not simulated locally.';
      els.satMessage.style.color = '#f2c2b8';
      els.btnSatRefresh.disabled = true;
      renderSatelliteList();
      return;
    }

    els.btnSatRefresh.disabled = state.satellite.refreshing || (st && !st.api_configured);
    if (!st) {
      setPill(els.satStatusPill, 'SAT: CHECKING', 'pill-neutral');
      setPill(els.satPanelPill, 'CHECKING', 'pill-neutral');
      return;
    }

    const pClass = satPillClass(st);
    setPill(els.satStatusPill, `SAT: ${st.state_label}`, pClass);
    setPill(els.satPanelPill, st.state_label, pClass);

    els.satReachable.textContent = st.provider_reachable === true
      ? 'Yes'
      : (st.provider_reachable === false ? 'No' : 'Unchecked');
    const lastSuccess = st.last_successful_ingestion;
    els.satLastFetch.textContent = lastSuccess
      ? `${fmtShortUtc(lastSuccess.finished_at)} (${fmtAgeMinutes(st.last_fetch_age_minutes)})`
      : 'Never';
    els.satLatestObs.textContent = st.latest_observation_utc
      ? `${fmtShortUtc(st.latest_observation_utc)} (${fmtAgeMinutes(st.observation_age_minutes)})`
      : 'None';
    els.satFreshness.textContent = (st.state === 'offline' && st.observation_count > 0)
      ? `CACHED (${String(st.observation_freshness || 'unknown').toUpperCase()})`
      : (st.observation_freshness ? st.observation_freshness.toUpperCase() : '—');
    els.satCount.textContent = `${state.siteBbox ? state.satellite.totalMatching || 0 : st.observation_count_in_bbox} in bbox / ${st.observation_count} total`;

    const bb = state.siteBbox || st.default_bbox || state.satellite.defaultBbox;
    els.satBbox.textContent = `${bb.west.toFixed(2)}–${bb.east.toFixed(2)}E, ${bb.south.toFixed(2)}–${bb.north.toFixed(2)}N`;

    if (state.satellite.error) {
      els.satMessage.textContent = state.satellite.error;
      els.satMessage.style.color = '#f2c2b8';
    } else if (!st.api_configured) {
      els.satMessage.textContent = 'Set NASA_FIRMS_MAP_KEY on the backend server and restart to enable live FIRMS ingestion.';
      els.satMessage.style.color = '#e8d7b3';
    } else if (st.state === 'auth_error') {
      els.satMessage.textContent = `NASA FIRMS rejected the configured MAP_KEY. Fix NASA_FIRMS_MAP_KEY on the server. ${st.error || ''}`;
      els.satMessage.style.color = '#f2c2b8';
    } else if (st.state === 'offline' && st.observation_count > 0) {
      els.satMessage.textContent = `NASA FIRMS unreachable (showing cached ${String(st.observation_freshness || 'stale').toUpperCase()} observations). ${st.error || ''}`;
      els.satMessage.style.color = '#f2c2b8';
    } else if (st.error) {
      els.satMessage.textContent = `Last attempt error: ${st.error}`;
      els.satMessage.style.color = '#f2c2b8';
    } else if (st.state === 'no_data') {
      const polled = !!st.last_successful_ingestion;
      els.satMessage.textContent = polled
        ? 'NASA FIRMS reachable — zero active-fire detections returned for the monitored region.'
        : 'Provider configured. No ingestion run completed yet (click Refresh FIRMS to poll).';
      els.satMessage.style.color = '#bcb7ab';
    } else {
      const sched = st.scheduler_running ? 'Scheduler ON (leader)' : (st.scheduler_role === 'standby' ? 'Scheduler standby' : 'Manual refresh');
      els.satMessage.textContent = `Sources: ${st.sources.join(', ')} · ${sched}.`;
      els.satMessage.style.color = '#bcb7ab';
    }

    const ended = (st.source_availability || []).filter(a => a && a.current === false);
    if (ended.length) {
      const txt = ended.map(a => `${a.source}: no FIRMS data after ${a.max_date}`).join('; ');
      els.satMessage.textContent = `${els.satMessage.textContent} ⚠ ${txt} — that source cannot contribute detections.`;
    }

    renderSatelliteList();
  }

  function renderSatelliteList() {
    if (!els.satObsList) return;
    const obsList = visibleHotspots();
    const total = state.satellite.totalMatching || obsList.length;
    const listCap = 100;
    if (obsList.length > listCap) {
      els.satListMeta.textContent = `Top ${listCap} listed (${total} plotted)`;
    } else {
      els.satListMeta.textContent = state.satellite.truncated
        ? `${obsList.length} of ${total} shown`
        : `${obsList.length} shown`;
    }

    if (!obsList.length) {
      const emptyMsg = !state.api.available
        ? 'Backend API offline — no satellite data shown.'
        : (state.satellite.status && !state.satellite.status.api_configured
            ? 'NOT CONFIGURED — set NASA_FIRMS_MAP_KEY on the server.'
            : (state.imagery.matchDate && state.imagery.date
                ? `No stored detections acquired on ${state.imagery.date} (UTC).`
                : 'No satellite detections match the current filter.'));
      els.satObsList.innerHTML = `<div class="history-item muted">${escapeHtml(emptyMsg)}</div>`;
      return;
    }

    const preview = obsList.slice(0, 100);
    els.satObsList.innerHTML = preview.map(obs => {
      const sel = obs.observation_id === state.satellite.selectedObsId ? ' selected' : '';
      const frpStr = obs.frp != null ? `${Number(obs.frp).toFixed(1)} MW` : 'n/a';
      const brStr = obs.brightness != null ? `${Number(obs.brightness).toFixed(1)} K` : 'n/a';
      return `<button type="button" class="sat-obs-item${sel}" data-obs-id="${escapeHtml(obs.observation_id)}">
        <div class="sat-obs-top">
          <span class="sat-obs-sat">${escapeHtml(obs.satellite)} · ${escapeHtml(obs.source_dataset.replace('_NRT',''))}</span>
          <span class="tag ${confidenceTagClass(obs.confidence)}">${escapeHtml(confidenceLabel(obs.confidence))}</span>
        </div>
        <div class="sat-obs-time">${escapeHtml(fmtShortUtc(obs.acq_timestamp_utc))} · ${Number(obs.latitude).toFixed(4)}°N, ${Number(obs.longitude).toFixed(4)}°E</div>
        <div class="sat-obs-meta">FRP ${escapeHtml(frpStr)} · Bright ${escapeHtml(brStr)} · ${escapeHtml(obs.daynight || '?')}</div>
      </button>`;
    }).join('');
  }

  async function loadSatelliteStatus() {
    if (!state.api.available) {
      state.satellite.status = null;
      renderSatellitePanel();
      return null;
    }
    try {
      const key = siteKey();
      const st = await fetchJson(`${state.api.base}/api/satellite/status${siteQuery(state.siteBbox)}`, { method: 'GET' });
      if (key !== siteKey()) return null;
      state.satellite.status = st;
      if (st && st.default_bbox) state.satellite.defaultBbox = state.siteBbox || st.default_bbox;
      state.satellite.error = null;
      renderSatellitePanel();
      return st;
    } catch (err) {
      state.satellite.error = `Status check failed: ${err.message}`;
      renderSatellitePanel();
      return null;
    }
  }

  async function loadSatelliteObservations() {
    if (!state.api.available) {
      state.satellite.observations = [];
      state.satellite.totalMatching = 0;
      renderSatellitePanel();
      renderCurrentFrame();
      return [];
    }
    const reqId = ++state.satellite.obsRequestId;
    const params = new URLSearchParams();
    const hours = els.satHoursSelect ? els.satHoursSelect.value : '';
    const satFilter = els.satFilterSelect ? els.satFilterSelect.value : '';
    if (hours) params.set('hours', hours);
    if (satFilter) params.set('satellite', satFilter);
    params.set('limit', '1000');
    if (state.siteBbox) Object.entries(state.siteBbox).forEach(([k, v]) => params.set(k, v.toFixed(4)));

    try {
      const data = await fetchJson(`${state.api.base}/api/satellite/observations?${params.toString()}`, { method: 'GET' });
      if (reqId !== state.satellite.obsRequestId) return state.satellite.observations;
      state.satellite.observations = data.observations || [];
      state.satellite.totalMatching = data.total_matching ?? state.satellite.observations.length;
      state.satellite.truncated = !!data.truncated;
      if (data.default_bbox) state.satellite.defaultBbox = state.siteBbox || data.default_bbox;
      renderSatellitePanel();
      renderCurrentFrame();
      return state.satellite.observations;
    } catch (err) {
      if (reqId !== state.satellite.obsRequestId) return state.satellite.observations;
      state.satellite.error = `Observation load failed: ${err.message}`;
      renderSatellitePanel();
      return [];
    }
  }

  async function refreshSatelliteData() {
    if (!state.api.available || state.satellite.refreshing) return;
    const key = siteKey();
    state.satellite.refreshing = true;
    state.satellite.error = null;
    if (els.btnSatRefresh) {
      els.btnSatRefresh.disabled = true;
      els.btnSatRefresh.textContent = 'Refreshing…';
    }
    els.satMessage.textContent = 'Polling NASA FIRMS VIIRS NRT area API…';
    els.satMessage.style.color = '#e8d7b3';

    try {
      const res = await fetchWhenFree(`${state.api.base}/api/satellite/refresh`, {
        method: 'POST',
        headers: { 'Accept': 'application/json', 'Content-Type': 'application/json' },
        body: state.siteBbox ? JSON.stringify(state.siteBbox) : undefined,
      });
      const text = await res.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch { data = null; }

      if (res.status === 409) {
        state.satellite.error = 'Refresh already in progress. Try again in a moment.';
      } else if (res.status === 503) {
        state.satellite.error = (data && data.error) || 'NASA_FIRMS_MAP_KEY is not configured.';
      } else if (!res.ok && res.status !== 207) {
        state.satellite.error = (data && data.error) || `Refresh failed (HTTP ${res.status}).`;
      } else if (res.status === 207 && data) {
        state.satellite.error = `Partial refresh: ${data.total_inserted} new, ${data.total_duplicates} dup. ${data.error || ''}`;
        els.satMessage.textContent = state.satellite.error;
        els.satMessage.style.color = '#f0deb8';
      } else if (data) {
        state.satellite.error = null;
        els.satMessage.textContent = `Refresh ${data.status}: ${data.total_inserted} new, ${data.total_duplicates} dup, ${data.total_quarantined} quarantined.`;
        els.satMessage.style.color = '#cfe7c8';
      }
    } catch (err) {
      state.satellite.error = `Refresh request failed: ${err.message}`;
    } finally {
      state.satellite.refreshing = false;
      if (els.btnSatRefresh) els.btnSatRefresh.textContent = 'Refresh FIRMS';
      await loadSatelliteStatus();
      await loadSatelliteObservations();
      if (key !== siteKey()) refreshSatelliteData(); // the place changed meanwhile
    }
  }
  // ---------- Benchmark / results ----------
  function normalizeBenchmarkRows(data, sourceHint) {
    // Accept either API benchmark array or artifact {results:[...]} or plain array
    let rows = [];
    if (Array.isArray(data)) rows = data;
    else if (data && Array.isArray(data.results)) rows = data.results;
    else if (data && Array.isArray(data.rows)) rows = data.rows;
    else if (data && data.policy) rows = [data];
    return rows.map(r => ({
      policy: r.policy || 'unknown',
      burned_area_ha: r.burned_area_ha ?? r.burned_cells ?? null,
      asset_survival: r.asset_survival ?? null,
      resource_drops: r.resource_drops ?? null,
      firebreaks_built: r.firebreaks_built ?? null,
      containment_ratio: r.containment_ratio ?? null,
      tick: r.tick ?? null,
      source: sourceHint || 'unknown',
    }));
  }

  function renderBenchmark() {
    const rows = state.benchmark.rows || [];
    const source = state.benchmark.source;
    if (!rows.length) {
      els.resultsBody.innerHTML = '<tr><td colspan="6" class="muted">No benchmark loaded yet. Click “Run Benchmark (API)” or switch to “Saved artifact”.</td></tr>';
      return;
    }
    const activePolicy = els.policySelect.value;
    const best = rows.slice().sort((a, b) =>
      (b.asset_survival - a.asset_survival) || (a.burned_area_ha - b.burned_area_ha))[0];
    const base = rows.find(r => r.policy === 'freeburn');
    const helped = !base || best.asset_survival > base.asset_survival || best.burned_area_ha < 0.95 * base.burned_area_ha;
    const verdict = helped
      ? `Best for this fire: <strong>${rows
        .filter(r => r.asset_survival === best.asset_survival && r.burned_area_ha === best.burned_area_ha)
        .map(r => escapeHtml(policyLabel(r.policy))).join(' and ')}</strong>.`
      : 'No policy made a real difference to this fire.';
    els.resultsBody.innerHTML = rows.map(r => {
      const active = r.policy === activePolicy ? 'active-row' : '';
      const surv = r.asset_survival == null ? 'n/a' : pct(r.asset_survival);
      const contain = r.containment_ratio == null ? 'n/a' : pct(r.containment_ratio);
      return `<tr class="${active}">
        <td>${escapeHtml(policyLabel(r.policy))}</td>
        <td>${r.burned_area_ha == null ? 'n/a' : Number(r.burned_area_ha).toFixed(2)}</td>
        <td>${surv}</td>
        <td>${r.resource_drops ?? 'n/a'}</td>
        <td>${r.firebreaks_built ?? 'n/a'}</td>
        <td>${contain}</td>
      </tr>`;
    }).join('');
    els.resultsBody.innerHTML += `<tr><td colspan="6">${verdict}</td></tr>`;

    if (source === 'live_api') {
      els.resultsNote.innerHTML = `Live API benchmark loaded from <code>POST /api/benchmark</code> (real engine output). Selected policy: <strong>${escapeHtml(policyLabel(activePolicy))}</strong>.`;
    } else if (source === 'artifact') {
      els.resultsNote.innerHTML = `Saved artifact loaded from <code>frontend/data/benchmark_artifact.json</code> (copied project artifact; real engine output).`;
    } else if (source === 'local_demo') {
      els.resultsNote.innerHTML = `Local demo benchmark summary (labeled). For authoritative numbers, run the live API benchmark.`;
    } else {
      els.resultsNote.textContent = 'Benchmark loaded.';
    }
  }

  function policyLabel(p) {
    const map = { freeburn: 'Free-burn', greedy: 'Greedy', risk_aware: 'Risk-aware', risk_aware_kishanth: 'Risk-aware (Kishanth)', deterministic_optimized: 'Deterministic optimized', adaption_guided: 'Adaption guided' };
    return map[p] || p;
  }

  async function runLiveBenchmark() {
    if (!state.api.available) {
      setAction('Live benchmark unavailable: backend API is offline. Start the API server, then retry.', true);
      setPill(els.simStatusPill, 'SIM: API OFFLINE', 'pill-warn');
      return;
    }
    const cfg = readConfigFromForm();
    setAction('Running benchmark via live API (/api/benchmark)… this may take a moment.');
    setPill(els.simStatusPill, 'SIM: RUNNING BENCHMARK', 'pill-warn');
    els.btnRunBenchmark.disabled = true;
    try {
      const body = { seed: cfg.seed, steps: cfg.steps, scenario: buildScenarioPayload().scenario };
      const data = await fetchJson(`${state.api.base}/api/benchmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      state.benchmark.rows = normalizeBenchmarkRows(data, 'live_api');
      state.benchmark.source = 'live_api';
      state.mode = 'live_api';
      setPill(els.modePill, 'MODE: LIVE API (BENCHMARK)', 'pill-ok');
      applyFrameSourcePill(state.liveRun.status);
      renderBenchmark();
      setAction(`Benchmark complete (seed ${cfg.seed}, steps ${cfg.steps}). Showing real API results.`);
      setPill(els.simStatusPill, 'SIM: BENCHMARK COMPLETE', 'pill-ok');
    } catch (err) {
      console.error(err);
      setAction(`Benchmark failed: ${err.message}.`, true);
      setPill(els.simStatusPill, 'SIM: ERROR', 'pill-danger');
    } finally {
      els.btnRunBenchmark.disabled = false;
    }
  }

  async function runLiveSingle() {
    // Uses existing POST /api/run endpoint (supported by current backend).
    if (!state.api.available) {
      setAction('Live run unavailable: backend API is offline. Start the API server, then retry.', true);
      return null;
    }
    if (state.liveRunInFlight) return null;
    const cfg = readConfigFromForm();
    const key = `${cfg.policy}|${cfg.seed}|${cfg.steps}`;
    if (state.liveRunCache[key]) return state.liveRunCache[key];
    state.liveRunInFlight = true;
    setAction(`Running live simulation via /api/run (${policyLabel(cfg.policy)}, seed ${cfg.seed}, ${cfg.steps} ticks)…`);
    setPill(els.simStatusPill, 'SIM: RUNNING (API)', 'pill-warn');
    try {
      const data = await fetchJson(`${state.api.base}/api/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ seed: cfg.seed, steps: cfg.steps, policy: cfg.policy })
      });
      state.liveRunCache[key] = data;
      setAction(`Live run complete via API. Final metrics loaded (no per-tick state API available for timeline).`);
      setPill(els.simStatusPill, 'SIM: RUN COMPLETE (API)', 'pill-ok');
      return data;
    } catch (err) {
      console.error(err);
      setAction(`Live run failed: ${err.message}.`, true);
      setPill(els.simStatusPill, 'SIM: ERROR', 'pill-danger');
      return null;
    } finally {
      state.liveRunInFlight = false;
    }
  }
  function showLiveRunSummary(result) {
    if (!result) return;
    // Show a compact summary in action status + update metrics panel with a synthetic "final frame" view.
    const m = {
      burned_cells: result.burned_cells,
      burned_area_ha: result.burned_area_ha,
      active_cells: result.active_cells,
      extinguished_cells: result.extinguished_cells,
      firebreak_cells: result.firebreak_cells,
      breach_count: result.breach_count,
      spot_ignitions: result.spot_ignitions,
      asset_survival: result.asset_survival,
      containment_ratio: result.containment_ratio,
      resource_drops: result.resource_drops,
      firebreaks_built: result.firebreaks_built,
    };
    // Update metric cards directly (final state summary)
    els.mTime.textContent = fmtTime((result.tick ?? 0) * TICK_MINUTES);
    els.mBurned.textContent = `${Number(m.burned_area_ha ?? 0).toFixed(2)} ha`;
    els.mActive.textContent = `${m.active_cells ?? 0} cells`;
    els.mContain.textContent = `${Math.round((m.containment_ratio ?? 0) * 100)}%`;
    const totalAssets = (state.scenario?.assets || []).length;
    const safeAssets = Math.round((m.asset_survival ?? 1) * totalAssets);
    els.mAssets.textContent = `${safeAssets}/${totalAssets}`;
    els.mOps.textContent = `${m.resource_drops ?? 0} / ${m.firebreaks_built ?? 0}`;

    setPill(els.modePill, 'MODE: LIVE API (FINAL SUMMARY)', 'pill-ok');
    els.frameSourcePill.textContent = 'FRAME: LOCAL DEMO MAP';
    els.frameSourcePill.className = 'pill pill-muted';
    els.timelineHint.textContent = 'Live API returned final-run metrics only (no per-tick state endpoint). Map/timeline remain on local demo playback; use benchmark panel for real policy comparison.';
  }

  // ---------- Assets helper (prefers real frame assets from backend) ----------
  function getAssetsForFrame(frame) {
    if (frame && Array.isArray(frame.assets)) {
      return frame.assets.map((a, ix) => ({
        r: a.row,
        c: a.col,
        id: a.id || `A${ix + 1}`,
        burned: !!a.burned,
      }));
    }
    return (state.scenario?.assets || []).map((a, ix) => ({
      r: a[0],
      c: a[1],
      id: (state.scenario.asset_ids || [])[ix] || `A${ix + 1}`,
      burned: null,
    }));
  }

  // ---------- Live Backend Simulation Lifecycle ----------
  function stopLivePolling() {
    if (state.liveRun.pollTimer) {
      clearTimeout(state.liveRun.pollTimer);
      state.liveRun.pollTimer = null;
    }
    state.liveRun.pollSeq++;
    state.liveRun.pollInFlight = false;
  }

  function buildScenarioPayload() {
    const cfg = readConfigFromForm();
    const sc = state.scenario || {};
    const payload = {
      scenario_id: sc.id || 'custom',
      seed: cfg.seed,
      steps: cfg.steps,
      wind_speed: cfg.wind_speed,
      wind_dir_deg: cfg.wind_dir_deg,
      moisture: cfg.moisture,
    };
    if (Array.isArray(sc.ignitions) && sc.ignitions.length) {
      payload.ignitions = sc.ignitions.map(p => ({ row: p[0], col: p[1] }));
    }
    if (Array.isArray(sc.assets) && sc.assets.length) {
      payload.assets = sc.assets.map(p => ({ row: p[0], col: p[1] }));
    }
    if (Array.isArray(sc.asset_ids) && sc.asset_ids.length === sc.assets?.length) {
      payload.asset_ids = sc.asset_ids;
    }
    if (sc.elevation) payload.elevation = sc.elevation;
    if (sc.fuel) payload.fuel = sc.fuel;
    return { scenario: payload, policy: cfg.policy };
  }

  function applyFrameSourcePill(status) {
    if (!state.liveRun.active) {
      els.frameSourcePill.textContent = 'FRAME: LOCAL DEMO';
      els.frameSourcePill.className = 'pill pill-muted';
      return;
    }
    if (status === 'running') {
      els.frameSourcePill.textContent = 'FRAME: LIVE SIMULATION';
      els.frameSourcePill.className = 'pill pill-ok';
    } else if (status === 'paused') {
      els.frameSourcePill.textContent = 'FRAME: BACKEND (PAUSED)';
      els.frameSourcePill.className = 'pill pill-warn';
    } else if (status === 'completed') {
      els.frameSourcePill.textContent = 'FRAME: BACKEND (COMPLETE)';
      els.frameSourcePill.className = 'pill pill-neutral';
    } else if (status === 'failed') {
      els.frameSourcePill.textContent = 'FRAME: BACKEND (FAILED)';
      els.frameSourcePill.className = 'pill pill-danger';
    } else {
      els.frameSourcePill.textContent = 'FRAME: BACKEND (READY)';
      els.frameSourcePill.className = 'pill pill-neutral';
    }
  }

  function appendBackendFrames(frames) {
    if (!Array.isArray(frames) || !frames.length) return;
    const byTick = new Map(state.playback.frames.map(f => [f.tick, f]));
    for (const f of frames) {
      byTick.set(f.tick, f);
      if (f.tick > state.liveRun.lastFetchedTick) {
        state.liveRun.lastFetchedTick = f.tick;
      }
    }
    state.playback.frames = Array.from(byTick.values()).sort((a, b) => a.tick - b.tick);
    els.timelineSlider.min = 0;
    els.timelineSlider.max = Math.max(0, state.playback.frames.length - 1);
    state.playback.index = state.playback.frames.length - 1;
    els.timelineSlider.value = String(state.playback.index);
    updateTimelineLabels();
    renderCurrentFrame();
  }

  async function createBackendRun({ autoStart = false } = {}) {
    if (!state.api.available) return null;
    stopPlayback();
    stopLivePolling();
    const { scenario, policy } = buildScenarioPayload();
    const key = JSON.stringify({ scenario, policy });
    const createSeq = ++state.liveRun.createSeq;
    const speedMs = parseInt(els.playbackSpeed.value, 10) || 400;
    const tickInterval = clamp(Math.round(speedMs * 0.45), 100, 1500);
    setAction(`Creating backend simulation run (${policyLabel(policy)}, seed ${scenario.seed}, ${scenario.steps} ticks)…`);
    const created = await fetchJson(`${state.api.base}/api/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scenario,
        policy,
        auto_start: autoStart,
        tick_interval_ms: tickInterval,
      }),
    });
    if (createSeq !== state.liveRun.createSeq) return null; // a newer choice replaced this one
    state.liveRun.key = key;
    state.liveRun.runId = created.run_id;
    state.liveRun.status = created.status;
    state.liveRun.totalTicks = scenario.steps;
    state.liveRun.lastFetchedTick = -1;
    state.liveRun.active = true;
    state.playback.policy = policy;
    state.playback.frames = [];
    state.playback.index = 0;
    state.mode = 'live_api';
    setPill(els.modePill, 'MODE: LIVE BACKEND', 'pill-ok');
    setPill(els.simStatusPill, `SIM: ${created.status.toUpperCase()}`, 'pill-neutral');
    applyFrameSourcePill(created.status);
    els.timelineHint.textContent = `Connected to backend run ${created.run_id.slice(0, 8)} (real kernel frames persisted in SQLite).`;

    const frameData = await fetchJson(`${state.api.base}/api/runs/${created.run_id}/frames?from_tick=0&limit=50&include_grids=true`);
    if (createSeq !== state.liveRun.createSeq) return null;
    appendBackendFrames(frameData.frames || []);
    return created;
  }

  // The loaded run no longer matches the form: another scenario, policy or fire setting was chosen.
  function runIsOutdated() {
    return !state.liveRun.active || !state.liveRun.runId || state.liveRun.key !== JSON.stringify(buildScenarioPayload());
  }

  function describeOutcome() {
    const frames = state.playback.frames;
    const last = frames[frames.length - 1];
    if (!last || !last.metrics) return 'Simulation complete.';
    const burned = `${Math.round(last.metrics.burned_area_ha)} ha burned`;
    const out = frames.find(f => f.tick > 0 && f.metrics && f.metrics.active_cells === 0);
    if (!out) return `Simulation complete: ${burned} and still burning after ${fmtTime(last.sim_minutes)}.`;
    const hint = state.playback.policy === 'freeburn' ? '' : ' To compare without crews, choose Free-burn in Fire settings and press Start.';
    return `Fire out at ${fmtTime(out.sim_minutes)}: ${burned}.${hint}`;
  }

  function scheduleLivePoll(delayMs = 350) {
    if (!state.liveRun.active || !state.liveRun.runId) return;
    if (state.liveRun.pollTimer) clearTimeout(state.liveRun.pollTimer);
    const seq = state.liveRun.pollSeq;
    const runId = state.liveRun.runId;
    state.liveRun.pollTimer = setTimeout(() => pollBackendFrames(seq, runId), delayMs);
  }

  async function pollBackendFrames(seq, runId) {
    if (seq !== state.liveRun.pollSeq || runId !== state.liveRun.runId) return;
    if (state.liveRun.pollInFlight) return;
    state.liveRun.pollInFlight = true;
    try {
      const fromTick = Math.max(0, state.liveRun.lastFetchedTick + 1);
      const data = await fetchJson(`${state.api.base}/api/runs/${runId}/frames?from_tick=${fromTick}&limit=100&include_grids=true`);
      if (seq !== state.liveRun.pollSeq || runId !== state.liveRun.runId) return;
      state.liveRun.status = data.status;
      state.liveRun.totalTicks = data.total_ticks ?? state.liveRun.totalTicks;
      appendBackendFrames(data.frames || []);
      applyFrameSourcePill(data.status);
      setPill(
        els.simStatusPill,
        `SIM: ${String(data.status || 'unknown').toUpperCase()}`,
        data.status === 'running' ? 'pill-ok' : (data.status === 'failed' ? 'pill-danger' : 'pill-neutral')
      );
      if (data.status === 'queued' || data.status === 'running') {
        scheduleLivePoll(320);
      } else {
        stopLivePolling();
        if (data.status === 'completed') {
          setAction(describeOutcome());
        } else if (data.status === 'failed') {
          setAction('Backend simulation failed. Inspect run status for details.', true);
        }
      }
    } catch (err) {
      if (seq !== state.liveRun.pollSeq) return;
      stopLivePolling();
      setAction(`Live frame poll failed: ${err.message}`, true);
      setPill(els.simStatusPill, 'SIM: POLL ERROR', 'pill-danger');
      applyFrameSourcePill('failed');
    } finally {
      if (seq === state.liveRun.pollSeq) state.liveRun.pollInFlight = false;
    }
  }

  async function startBackendSimulation() {
    if (!state.api.available) return;
    try {
      if (runIsOutdated() || ['completed', 'failed', 'cancelled'].includes(state.liveRun.status)) {
        await createBackendRun({ autoStart: false });
      }
      if (state.liveRun.status === 'created') {
        const res = await fetchJson(`${state.api.base}/api/runs/${state.liveRun.runId}/start`, { method: 'POST' });
        state.liveRun.status = res.status;
        setPill(els.simStatusPill, 'SIM: RUNNING', 'pill-ok');
        applyFrameSourcePill('running');
        setAction(`Live backend simulation started (run ${state.liveRun.runId.slice(0, 8)}).`);
        scheduleLivePoll(150);
      } else if (state.liveRun.status === 'paused') {
        await resumeBackendSimulation();
      } else if (state.liveRun.status === 'running' || state.liveRun.status === 'queued') {
        scheduleLivePoll(150);
      }
    } catch (err) {
      setAction(`Failed to start simulation: ${err.message}`, true);
      setPill(els.simStatusPill, 'SIM: ERROR', 'pill-danger');
    }
  }

  async function pauseBackendSimulation() {
    if (!state.liveRun.active || !state.liveRun.runId) {
      stopPlayback();
      setAction('Playback paused.');
      return;
    }
    stopLivePolling();
    try {
      const res = await fetchJson(`${state.api.base}/api/runs/${state.liveRun.runId}/pause`, { method: 'POST' });
      state.liveRun.status = res.status;
      setPill(els.simStatusPill, 'SIM: PAUSED', 'pill-warn');
      applyFrameSourcePill('paused');
      setAction(`Backend simulation paused at tick ${state.liveRun.lastFetchedTick}.`);
    } catch (err) {
      setAction(`Pause failed: ${err.message}`, true);
    }
  }

  async function resumeBackendSimulation() {
    if (!state.liveRun.active || !state.liveRun.runId) {
      startPlayback();
      setAction('Playback resumed.');
      return;
    }
    try {
      const res = await fetchJson(`${state.api.base}/api/runs/${state.liveRun.runId}/resume`, { method: 'POST' });
      state.liveRun.status = res.status;
      setPill(els.simStatusPill, 'SIM: RUNNING', 'pill-ok');
      applyFrameSourcePill('running');
      setAction('Backend simulation resumed.');
      scheduleLivePoll(150);
    } catch (err) {
      setAction(`Resume failed: ${err.message}`, true);
    }
  }

  async function stepBackendSimulation() {
    if (!state.api.available) {
      if (state.playback.frames.length) {
        stopPlayback();
        setFrameIndex(state.playback.index + 1);
        setAction('Stepped local demo frame (API offline).');
      }
      return;
    }
    try {
      if (runIsOutdated()) await createBackendRun({ autoStart: false });
      const frame = await fetchJson(`${state.api.base}/api/runs/${state.liveRun.runId}/step`, { method: 'POST' });
      state.liveRun.status = frame.status;
      appendBackendFrames([frame]);
      applyFrameSourcePill(frame.status);
      setPill(els.simStatusPill, `SIM: ${String(frame.status).toUpperCase()}`, frame.status === 'completed' ? 'pill-neutral' : 'pill-warn');
      setAction(`Stepped backend simulation to tick ${frame.tick}/${state.liveRun.totalTicks}.`);
    } catch (err) {
      setAction(`Step failed: ${err.message}`, true);
    }
  }

  async function resetBackendSimulation() {
    stopPlayback();
    stopLivePolling();
    if (!state.liveRun.active || !state.liveRun.runId) {
      setFrameIndex(0);
      setAction('Simulation view reset to tick 0.');
      setPill(els.simStatusPill, 'SIM: RESET', 'pill-neutral');
      return;
    }
    try {
      const frame = await fetchJson(`${state.api.base}/api/runs/${state.liveRun.runId}/reset`, { method: 'POST' });
      state.liveRun.status = frame.status;
      state.liveRun.lastFetchedTick = -1;
      state.playback.frames = [];
      appendBackendFrames([frame]);
      applyFrameSourcePill('created');
      setPill(els.simStatusPill, 'SIM: READY', 'pill-neutral');
      setAction(`Backend run ${state.liveRun.runId.slice(0, 8)} reset deterministically to tick 0.`);
    } catch (err) {
      setAction(`Reset failed: ${err.message}`, true);
    }
  }

  // ---------- Weather Conditions API integration ----------
  function wxPillClass(st) {
    if (!st) return 'pill-warn';
    switch (st.state) {
      case 'recent': return 'pill-ok';
      case 'delayed':
      case 'stale': return 'pill-warn';
      case 'offline': return 'pill-danger';
      default: return 'pill-muted';
    }
  }

  // What the simulation itself used, which for a past fire differs from today's weather.
  function usedWeather() {
    const w = state.scenario && state.scenario.weather;
    return w ? ` The simulation used ${Math.round(w.temperature_c)} °C and ${Math.round(w.humidity_pct)}% humidity (${w.when}).` : '';
  }

  function renderWeatherPanel() {
    if (!els.wxPanelPill) return;
    const st = state.weather.status;
    if (!state.api.available) {
      setPill(els.wxStatusPill, 'WX: OFFLINE', 'pill-danger');
      setPill(els.wxPanelPill, 'OFFLINE', 'pill-danger');
      els.wxTemp.textContent = 'Unavailable';
      els.wxHumidity.textContent = 'Unavailable';
      els.wxWind.textContent = 'Unavailable';
      els.wxPrecip.textContent = 'Unavailable';
      els.wxObserved.textContent = 'Unavailable';
      els.wxFreshness.textContent = 'OFFLINE';
      els.wxMessage.textContent = 'Backend API offline — no live weather shown.';
      els.wxMessage.style.color = '#f2c2b8';
      els.wxForecastList.innerHTML = '';
      if (els.btnWxRefresh) els.btnWxRefresh.disabled = true;
      return;
    }
    if (els.btnWxRefresh) els.btnWxRefresh.disabled = state.weather.refreshing;
    if (!st) {
      [els.wxTemp, els.wxHumidity, els.wxWind, els.wxPrecip, els.wxObserved, els.wxFreshness].forEach(n => { n.textContent = '—'; });
      els.wxForecastList.innerHTML = '';
      if (state.site) els.wxMessage.textContent = state.weather.error || `Loading weather for ${state.site.name}…`;
      return;
    }
    const pClass = wxPillClass(st);
    setPill(els.wxStatusPill, `WX: ${st.state_label}`, pClass);
    setPill(els.wxPanelPill, st.state_label, pClass);

    const cur = st.current;
    if (cur) {
      els.wxTemp.textContent = cur.temperature_c != null ? `${Number(cur.temperature_c).toFixed(1)} °C` : 'n/a';
      els.wxHumidity.textContent = cur.relative_humidity_pct != null ? `${Number(cur.relative_humidity_pct).toFixed(0)}%` : 'n/a';
      if (cur.wind_speed_ms != null) {
        const kmh = (Number(cur.wind_speed_ms) * 3.6).toFixed(1);
        const dir = cur.wind_direction_deg != null ? ` @ ${Math.round(cur.wind_direction_deg)}°` : '';
        els.wxWind.textContent = `${Number(cur.wind_speed_ms).toFixed(1)} m/s (${kmh} km/h)${dir}`;
      } else {
        els.wxWind.textContent = 'n/a';
      }
      els.wxPrecip.textContent = cur.precipitation_mm != null ? `${Number(cur.precipitation_mm).toFixed(1)} mm` : 'n/a';
      els.wxObserved.textContent = `${fmtShortUtc(cur.observed_at_utc)} (${fmtAgeMinutes(st.age_minutes)})`;
      els.wxFreshness.textContent = (st.state === 'offline')
        ? `CACHED (${String(st.freshness || 'stale').toUpperCase()})`
        : String(st.freshness || '—').toUpperCase();
    } else {
      els.wxTemp.textContent = '—';
      els.wxHumidity.textContent = '—';
      els.wxWind.textContent = '—';
      els.wxPrecip.textContent = '—';
      els.wxObserved.textContent = 'None';
      els.wxFreshness.textContent = String(st.freshness || 'NONE').toUpperCase();
    }

    if (state.weather.error || st.error) {
      els.wxMessage.textContent = state.weather.error || st.error;
      els.wxMessage.style.color = '#f2c2b8';
    } else if (st.state === 'no_data') {
      els.wxMessage.textContent = 'No weather observation cached yet. Click Refresh Weather to query Open-Meteo.';
      els.wxMessage.style.color = '#bcb7ab';
    } else {
      els.wxMessage.textContent = `Live weather for ${state.site ? state.site.name : `${Number(st.latitude).toFixed(2)}, ${Number(st.longitude).toFixed(2)}`}.${usedWeather()}`;
      els.wxMessage.style.color = '#bcb7ab';
    }

    const fc = Array.isArray(st.forecast) ? st.forecast.slice(0, 6) : [];
    if (fc.length) {
      els.wxForecastList.innerHTML = fc.map(row => {
        const t = row.temperature_c != null ? `${Number(row.temperature_c).toFixed(0)}°C` : '—';
        const rh = row.relative_humidity_pct != null ? `${Number(row.relative_humidity_pct).toFixed(0)}%` : '—';
        const ws = row.wind_speed_ms != null ? `${Number(row.wind_speed_ms).toFixed(1)}m/s` : '—';
        return `<div class="wx-fc-row"><span class="wx-fc-tag">FCST</span><span>${escapeHtml(fmtShortUtc(row.observed_at_utc).slice(11))}</span><span>${escapeHtml(t)} · ${escapeHtml(rh)} · ${escapeHtml(ws)}</span></div>`;
      }).join('');
    } else {
      els.wxForecastList.innerHTML = '';
    }
  }

  async function loadWeatherStatus() {
    if (!state.api.available) {
      state.weather.status = null;
      renderWeatherPanel();
      return null;
    }
    try {
      const key = siteKey();
      const st = await fetchJson(`${state.api.base}/api/weather/current${siteQuery(state.site && { lat: state.site.lat, lon: state.site.lon })}`, { method: 'GET' });
      if (key !== siteKey()) return null;
      state.weather.status = st;
      state.weather.error = null;
      renderWeatherPanel();
      return st;
    } catch (err) {
      state.weather.error = `Weather check failed: ${err.message}`;
      renderWeatherPanel();
      return null;
    }
  }

  async function refreshWeatherData() {
    if (!state.api.available || state.weather.refreshing) return;
    const key = siteKey();
    state.weather.refreshing = true;
    state.weather.error = null;
    if (els.btnWxRefresh) {
      els.btnWxRefresh.disabled = true;
      els.btnWxRefresh.textContent = 'Refreshing…';
    }
    try {
      const res = await fetchWhenFree(`${state.api.base}/api/weather/refresh${siteQuery(state.site && { lat: state.site.lat, lon: state.site.lon })}`, { method: 'POST', headers: { 'Accept': 'application/json' } });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        state.weather.error = (data && data.error) || `Weather refresh failed (HTTP ${res.status}).`;
      }
    } catch (err) {
      state.weather.error = `Weather refresh failed: ${err.message}`;
    } finally {
      state.weather.refreshing = false;
      if (els.btnWxRefresh) els.btnWxRefresh.textContent = 'Refresh Weather';
      await loadWeatherStatus();
      if (key !== siteKey()) refreshWeatherData(); // the place changed meanwhile
    }
  }

  // ---------- Simulate a user-entered place ----------
  async function simulatePlace() {
    const input = document.getElementById('placeInput');
    const button = document.getElementById('btnSimulatePlace');
    if (!input || !button) return;
    const query = input.value.trim();
    if (!query) { setAction('Type a place name or "lat, lon" first.', true); return; }
    if (!state.api.available) { setAction('Start the backend to simulate a place.', true); return; }
    const date = document.getElementById('placeDate').value || null;
    button.disabled = true;
    setAction(`Looking up ${query}…`);
    try {
      const sc = await fetchJson(`${state.api.base}/api/places/scenario`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, date })
      });
      state.scenarios = state.scenarios.filter(s => s.id !== sc.id).concat(sc);
      let opt = Array.from(els.scenarioSelect.options).find(o => o.value === sc.id);
      if (!opt) { opt = document.createElement('option'); els.scenarioSelect.appendChild(opt); }
      opt.value = sc.id;
      opt.textContent = sc.name;
      applyScenarioToForm(sc);
      await createBackendRun({ autoStart: false });
      await startBackendSimulation(); // also begins fetching frames
    } catch (err) {
      setAction(`Could not simulate that place: ${(err.data && err.data.detail) || err.message}`, true);
    } finally {
      button.disabled = false;
    }
  }

  // ---------- Events / UI wiring ----------
  function bindEvents() {
    const placeForm = document.getElementById('placeForm');
    if (placeForm) placeForm.addEventListener('submit', (e) => { e.preventDefault(); simulatePlace(); });
    els.scenarioSelect.addEventListener('change', () => {
      const sc = getScenarioById(els.scenarioSelect.value);
      applyScenarioToForm(sc);
      // Keep playback scenario meta in sync for labels
      renderCurrentFrame();
      setAction(`Scenario loaded: ${sc.name}.`);
      if (state.api.available) {
        createBackendRun({ autoStart: false })
          .then(run => { if (run) setAction(`${sc.name} is ready. Press Start.`); })
          .catch(err => setAction(`Could not load ${sc.name}: ${err.message}`, true));
      }
    });

    els.policySelect.addEventListener('change', () => {
      const p = els.policySelect.value;
      if (state.api.available) {
        renderBenchmark();
        setAction(`Policy set to ${policyLabel(p)}. Click Load Scenario or Start to run on backend.`);
      } else {
        loadPlaybackForPolicy(p);
        renderBenchmark();
        setAction(`Policy set to ${policyLabel(p)}. Local demo fallback switched.`);
      }
    });

    els.btnLoadScenario.addEventListener('click', async () => {
      const sc = getScenarioById(els.scenarioSelect.value);
      applyScenarioToForm(sc);
      stopPlayback();
      if (state.api.available) {
        try {
          await createBackendRun({ autoStart: false });
          setAction(`Scenario "${sc.name}" initialized on backend (tick 0 ready).`);
        } catch (err) {
          setAction(`Backend run creation failed: ${err.message}`, true);
        }
      } else {
        loadPlaybackForPolicy(els.policySelect.value);
        setAction(`Scenario "${sc.name}" loaded (local demo fallback).`);
        setPill(els.simStatusPill, 'SIM: READY (DEMO)', 'pill-neutral');
      }
    });

    els.btnStart.addEventListener('click', async () => {
      if (state.api.available) {
        await startBackendSimulation();
      } else {
        stopPlayback();
        setFrameIndex(0);
        startPlayback();
        setAction('Playing local demo fallback timeline (API offline).', false);
        setPill(els.modePill, 'MODE: LOCAL DEMO FALLBACK', 'pill-muted');
      }
    });

    els.btnPause.addEventListener('click', async () => {
      if (state.api.available && state.liveRun.active) await pauseBackendSimulation();
      else { stopPlayback(); setAction('Playback paused.'); }
    });
    els.btnResume.addEventListener('click', async () => {
      if (state.api.available && state.liveRun.active) await resumeBackendSimulation();
      else { startPlayback(); setAction('Playback resumed.'); }
    });
    if (els.btnStep) {
      els.btnStep.addEventListener('click', stepBackendSimulation);
    }
    els.btnReset.addEventListener('click', resetBackendSimulation);

    els.btnPlayPause.addEventListener('click', async () => {
      if (state.api.available && state.liveRun.active) {
        if (state.liveRun.status === 'running') await pauseBackendSimulation();
        else await startBackendSimulation();
      } else {
        togglePlayback();
      }
    });

    els.timelineSlider.addEventListener('input', (e) => {
      stopPlayback();
      setFrameIndex(parseInt(e.target.value, 10) || 0);
    });

    els.playbackSpeed.addEventListener('change', () => {
      if (state.playback.playing) startPlayback();
    });

    els.btnRunBenchmark.addEventListener('click', async () => {
      // Switch results tab to live and run
      setResultsSource('live');
      await runLiveBenchmark();
    });

    els.btnResultLive.addEventListener('click', () => setResultsSource('live'));
    els.btnResultArtifact.addEventListener('click', () => setResultsSource('artifact'));

    // Layer toggles
    els.layerList.addEventListener('change', (e) => {
      const t = e.target;
      if (!t || !t.dataset || !t.dataset.layer) return;
      state.layers[t.dataset.layer] = !!t.checked;
      renderCurrentFrame();
    });

    // Map view toggle (Simulation Grid vs WGS-84 Satellite Map)
    if (els.btnViewSim) els.btnViewSim.addEventListener('click', () => setMapView('sim'));
    if (els.btnViewSat) els.btnViewSat.addEventListener('click', () => setMapView('sat'));

    // Satellite controls
    if (els.btnSatRefresh) els.btnSatRefresh.addEventListener('click', refreshSatelliteData);
    if (els.btnWxRefresh) els.btnWxRefresh.addEventListener('click', refreshWeatherData);
    if (els.satHoursSelect) els.satHoursSelect.addEventListener('change', loadSatelliteObservations);
    if (els.satFilterSelect) els.satFilterSelect.addEventListener('change', loadSatelliteObservations);
    if (els.satObsList) {
      els.satObsList.addEventListener('click', (e) => {
        const btn = e.target.closest('.sat-obs-item');
        if (!btn || !btn.dataset.obsId) return;
        state.satellite.selectedObsId = btn.dataset.obsId;
        renderSatelliteList();
        const obs = (state.satellite.observations || []).find(o => o.observation_id === btn.dataset.obsId);
        if (obs && Number.isFinite(Number(obs.longitude)) && Number.isFinite(Number(obs.latitude))) {
          const v = ensureMapView();
          const b = viewBounds(v, mapPlot());
          const lon = Number(obs.longitude), lat = Number(obs.latitude);
          if (lon < b.west || lon > b.east || lat < b.south || lat > b.north) { v.cx = lon; v.cy = lat; clampView(v); }
        }
        setMapView('sat');
      });
    }

    // Satellite map: hover / click / drag-pan / wheel-zoom / keyboard
    if (els.satCanvas) {
      els.satCanvas.addEventListener('mousedown', (evt) => {
        if (evt.button !== undefined && evt.button !== 0) return;
        state.imagery.drag = { x: evt.clientX, y: evt.clientY };
        state.imagery.dragMoved = false;
      });
      els.satCanvas.addEventListener('mousemove', onSatCanvasMove);
      els.satCanvas.addEventListener('mouseleave', () => {
        state.satellite.hoverObsId = null;
        if (state.mapView === 'sat') {
          els.hoverOverlay.textContent = 'Hover a hotspot';
          scheduleMapRedraw();
        }
      });
      els.satCanvas.addEventListener('click', onSatCanvasClick);
      els.satCanvas.addEventListener('wheel', (evt) => {
        if (state.mapView !== 'sat') return;
        if (evt.preventDefault) evt.preventDefault();
        zoomMapAt(evt.deltaY < 0 ? 1 / 1.4 : 1.4, canvasPoint(evt));
      }, { passive: false });
      els.satCanvas.addEventListener('keydown', (evt) => {
        const k = evt.key;
        if (k === 'ArrowLeft') panMapPx(60, 0);
        else if (k === 'ArrowRight') panMapPx(-60, 0);
        else if (k === 'ArrowUp') panMapPx(0, 60);
        else if (k === 'ArrowDown') panMapPx(0, -60);
        else if (k === '+' || k === '=') zoomMapAt(1 / 1.4);
        else if (k === '-' || k === '_') zoomMapAt(1.4);
        else return;
        if (evt.preventDefault) evt.preventDefault();
      });
    }
    window.addEventListener('mouseup', () => { state.imagery.drag = null; });

    // Imagery controls
    if (els.imgProductSelect) els.imgProductSelect.addEventListener('change', () => setImageryProduct(els.imgProductSelect.value));
    if (els.imgDateInput) els.imgDateInput.addEventListener('change', () => setImageryDate(els.imgDateInput.value));
    if (els.btnImgPrev) els.btnImgPrev.addEventListener('click', () => {
      const d = adjacentAvailableDate(currentProduct(), state.imagery.date, -1);
      if (d) setImageryDate(d);
    });
    if (els.btnImgNext) els.btnImgNext.addEventListener('click', () => {
      const d = adjacentAvailableDate(currentProduct(), state.imagery.date, +1);
      if (d) setImageryDate(d);
    });
    if (els.btnImgLatest) els.btnImgLatest.addEventListener('click', () => {
      const prod = currentProduct();
      if (prod) setImageryDate(prod.latest_date);
    });
    if (els.btnMapZoomIn) els.btnMapZoomIn.addEventListener('click', () => zoomMapAt(1 / 1.6));
    if (els.btnMapZoomOut) els.btnMapZoomOut.addEventListener('click', () => zoomMapAt(1.6));
    if (els.btnMapReset) els.btnMapReset.addEventListener('click', resetMapView);
    if (els.chkMatchDate) els.chkMatchDate.addEventListener('change', () => {
      state.imagery.matchDate = !!els.chkMatchDate.checked;
      renderSatelliteList();
      scheduleMapRedraw();
    });

    // Canvas hover/click
    els.canvas.addEventListener('mousemove', onCanvasMove);
    els.canvas.addEventListener('mouseleave', () => { state.hoverCell = null; els.hoverOverlay.textContent = 'Hover a cell'; draw(); });
    els.canvas.addEventListener('click', onCanvasClick);
    els.canvas.addEventListener('keydown', (e) => {
      if (!state.selectedCell) state.selectedCell = {r:32,c:32};
      let {r,c} = state.selectedCell;
      if (e.key === 'ArrowUp') r--;
      else if (e.key === 'ArrowDown') r++;
      else if (e.key === 'ArrowLeft') c--;
      else if (e.key === 'ArrowRight') c++;
      else return;
      e.preventDefault();
      state.selectedCell = { r: clamp(r,0,GRID-1), c: clamp(c,0,GRID-1) };
      renderCurrentFrame();
    });

    window.addEventListener('resize', () => {
      // Canvas is CSS-scaled; redraw active canvas to keep overlays consistent.
      if (state.mapView === 'sat') drawSatelliteMap();
      else draw();
    });

    window.addEventListener('beforeunload', () => {
      stopPlayback();
      stopLivePolling();
    });
  }

  function setResultsSource(source) {
    const live = source === 'live';
    els.btnResultLive.classList.toggle('active', live);
    els.btnResultArtifact.classList.toggle('active', !live);
    if (live) {
      // keep existing live rows if present; else prompt
      if (state.benchmark.source !== 'live_api') {
        els.resultsNote.innerHTML = `Live API mode selected. Click <strong>Run Benchmark (API)</strong> to fetch real results from <code>/api/benchmark</code>.`;
        if (state.benchmark.source === 'artifact') {
          // keep showing artifact until live loaded? No, avoid confusion; clear table.
          state.benchmark = { source: null, rows: [] };
          renderBenchmark();
        }
      } else {
        renderBenchmark();
      }
    } else {
      if (state.localBenchmark && state.localBenchmark.length) {
        state.benchmark = { source: 'artifact', rows: state.localBenchmark };
      } else {
        state.benchmark = { source: null, rows: [] };
      }
      renderBenchmark();
    }
  }

  function canvasToCell(evt) {
    const rect = els.canvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (els.canvas.width / rect.width);
    const y = (evt.clientY - rect.top) * (els.canvas.height / rect.height);
    const c = clamp(Math.floor(x / CELL_PX), 0, GRID-1);
    const r = clamp(Math.floor(y / CELL_PX), 0, GRID-1);
    return {r,c};
  }

  function onCanvasMove(evt) {
    const cell = canvasToCell(evt);
    state.hoverCell = cell;
    const frame = currentFrame();
    const burn = frame ? getLayer(frame,'burn_state') : null;
    const bs = burn ? burn[idx(cell.r,cell.c)] : 0;
    const [label] = describeBurnState(bs);
    els.hoverOverlay.textContent = `r ${cell.r}, c ${cell.c} · ${label}`;
    draw();
  }

  function onCanvasClick(evt) {
    state.selectedCell = canvasToCell(evt);
    renderCurrentFrame();
  }

  function findNearestSatPoint(evt) {
    if (!els.satCanvas) return null;
    const rect = els.satCanvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (els.satCanvas.width / rect.width);
    const y = (evt.clientY - rect.top) * (els.satCanvas.height / rect.height);
    let best = null;
    let bestDist = 14;
    for (const pt of state.satellite.projectedPoints || []) {
      const d = Math.hypot(pt.x - x, pt.y - y);
      if (d <= Math.max(bestDist, pt.r + 6) && (best === null || d < bestDist)) {
        best = pt;
        bestDist = d;
      }
    }
    return best;
  }

  function onSatCanvasMove(evt) {
    const drag = state.imagery.drag;
    if (drag) {
      const rect = els.satCanvas.getBoundingClientRect();
      const scale = els.satCanvas.width / rect.width;
      const dx = (evt.clientX - drag.x) * scale, dy = (evt.clientY - drag.y) * scale;
      if (state.imagery.dragMoved || Math.hypot(dx, dy) > 4) {
        state.imagery.dragMoved = true;
        drag.x = evt.clientX; drag.y = evt.clientY;
        panMapPx(dx, dy);
        return;
      }
    }
    const ll = pointToLonLat(canvasPoint(evt));
    const pt = findNearestSatPoint(evt);
    const nextId = pt ? pt.obs.observation_id : null;
    if (pt) {
      const o = pt.obs;
      els.hoverOverlay.textContent = `${o.satellite} · ${Number(o.latitude).toFixed(4)}°N, ${Number(o.longitude).toFixed(4)}°E · FRP ${o.frp != null ? Number(o.frp).toFixed(1) : 'n/a'} MW · ${fmtShortUtc(o.acq_timestamp_utc)}`;
    } else {
      els.hoverOverlay.textContent = `${ll.lat.toFixed(4)}°N, ${ll.lon.toFixed(4)}°E (cursor)`;
    }
    if (nextId !== state.satellite.hoverObsId) {
      state.satellite.hoverObsId = nextId;
      scheduleMapRedraw();
    }
  }

  function onSatCanvasClick(evt) {
    if (state.imagery.dragMoved) { state.imagery.dragMoved = false; return; }
    const pt = findNearestSatPoint(evt);
    state.satellite.selectedObsId = pt ? pt.obs.observation_id : null;
    renderSatelliteList();
    renderCurrentFrame();
  }
  async function init() {
    bindEvents();
    setAction('Loading local dashboard data…');
    try {
      await loadScenarios();
      await loadDemoPlayback();
      await loadAdaptionHistory();
    } catch (err) {
      console.error(err);
      setAction(`Failed to load local dashboard data: ${err.message}`, true);
      els.dataBanner.innerHTML = '<strong>Dashboard failed to load its data files.</strong> Check that <code>frontend/data/scenarios.json</code> exists, then reload the page.';
      els.resultsBody.innerHTML = '<tr><td colspan="6" class="muted">Failed to load local data files.</td></tr>';
      return;
    }

    // default policy/run
    loadPlaybackForPolicy('risk_aware');
    setPill(els.simStatusPill, 'SIM: READY (DEMO)', 'pill-neutral');
    setPill(els.modePill, 'MODE: LOCAL DEMO PLAYBACK', 'pill-muted');

    // load local artifact benchmark as secondary option
    if (state.localBenchmark) {
      // keep live as default; artifact available on click
      els.resultsNote.innerHTML = `Live API mode selected. Click <strong>Run Benchmark (API)</strong> to fetch real results, or switch to <strong>Saved artifact</strong>.`;
    }

    // detect API (non-blocking for UI)
    const apiOk = await detectApi();
    if (apiOk) {
      els.dataBanner.innerHTML = '<strong>Backend API connected.</strong> Simulation controls (<code>Load Scenario</code>, <code>Start</code>, <code>Pause</code>, <code>Resume</code>, <code>Step +1</code>, <code>Reset</code>) drive real kernel runs persisted in SQLite. NASA FIRMS satellite hotspots and Open-Meteo weather use real external data only.';
      els.timelineHint.textContent = 'Click Load Scenario or Start to execute a real backend simulation run and scrub persisted frames.';
      setPill(els.modePill, 'MODE: LIVE BACKEND', 'pill-ok');
      setAction('Backend connected. Ready to create/start a live simulation run.');
      // GIBS catalog can take ~20 s on a cold backend; load it without blocking the dashboard.
      loadImageryProducts();
      loadLiveData(); // slow sources must not hold up the simulation
      try {
        await createBackendRun({ autoStart: false });
      } catch (err) {
        setAction(`Could not initialize default backend run: ${err.message}`, true);
      }
    } else {
      els.dataBanner.innerHTML = '<strong>Local demo fallback active (API offline).</strong> Start the backend API to run real simulations, fetch NASA FIRMS satellite observations, and load Open-Meteo weather. No fake satellite or weather values are displayed.';
      setPill(els.modePill, 'MODE: LOCAL DEMO FALLBACK', 'pill-muted');
      setAction('API offline. Local demo fallback playback is ready.');
      renderSatellitePanel();
      renderWeatherPanel();
    }

    // initial render
    renderCurrentFrame();
    renderBenchmark();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

})();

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
    canvas: document.getElementById('gridCanvas'),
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
      gridlines: false,
    },
    benchmark: { source: null, rows: [] },
    demoRuns: null,
    localBenchmark: null,
    adaptionHistory: [],
    liveRunCache: {}, // key: policy|seed|steps -> result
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
    const first = state.scenarios[0];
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
    // Prefer same-origin when served by backend; fallback to localhost:8000 for static serving.
    const candidates = ['', 'http://127.0.0.1:8000', 'http://localhost:8000'];
    for (const base of candidates) {
      try {
        const data = await fetchJson(`${base}/api/health`, { method: 'GET' });
        if (data && data.status === 'ok') {
          state.api.available = true;
          state.api.base = base;
          setPill(els.apiStatusPill, 'API: ONLINE', 'pill-ok');
          return true;
        }
      } catch (_) { /* try next */ }
    }
    state.api.available = false;
    state.api.base = '';
    setPill(els.apiStatusPill, 'API: OFFLINE', 'pill-warn');
    return false;
  }

  async function loadDemoPlayback() {
    const data = await fetchJson('data/demo_playback.json');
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
    const totalTicks = (state.scenario && state.scenario.steps) || 48;
    const tick = frame ? frame.tick : 0;
    els.timelineLabel.textContent = `Tick ${tick} / ${totalTicks}`;
    els.playbackTime.textContent = fmtTime(tick * TICK_MINUTES);
    els.mTime.textContent = fmtTime(tick * TICK_MINUTES);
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
    if (state.layers.assets && state.scenario && state.scenario.assets) {
      const ids = state.scenario.asset_ids || [];
      state.scenario.assets.forEach((a, idxA) => {
        const r=a[0], c=a[1];
        const x = c * CELL_PX + CELL_PX/2;
        const y = r * CELL_PX + CELL_PX/2;
        const burned = burn ? burn[idx(r,c)] === 2 : false;
        ctx.beginPath();
        ctx.fillStyle = burned ? '#8f6a5f' : '#7fd3d8';
        ctx.strokeStyle = '#142223';
        ctx.lineWidth = 1.5;
        // diamond marker
        ctx.moveTo(x, y-6); ctx.lineTo(x+6, y); ctx.lineTo(x, y+6); ctx.lineTo(x-6, y); ctx.closePath();
        ctx.fill(); ctx.stroke();
        // label
        const label = ids[idxA] || `A${idxA+1}`;
        ctx.fillStyle = 'rgba(235,242,240,0.95)';
        ctx.font = '9px Consolas, monospace';
        ctx.fillText(label.replace('A_',''), x+7, y-6);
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
    const totalAssets = (sc && sc.assets) ? sc.assets.length : 0;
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
    const assets = (state.scenario?.assets || []).map((a, ix) => ({ r:a[0], c:a[1], id:(state.scenario.asset_ids||[])[ix] || `A${ix+1}` }));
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

  function renderCurrentFrame() {
    const frame = currentFrame();
    renderMetrics(frame);
    draw();
    renderInspection(frame);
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
      const body = { seed: cfg.seed, steps: cfg.steps, policy: cfg.policy };
      const data = await fetchJson(`${state.api.base}/api/benchmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      state.benchmark.rows = normalizeBenchmarkRows(data, 'live_api');
      state.benchmark.source = 'live_api';
      state.mode = 'live_api';
      setPill(els.modePill, 'MODE: LIVE API (BENCHMARK)', 'pill-ok');
      els.frameSourcePill.textContent = 'FRAME: LOCAL DEMO';
      els.frameSourcePill.className = 'pill pill-muted';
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
    const cfg = readConfigFromForm();
    const key = `${cfg.policy}|${cfg.seed}|${cfg.steps}`;
    if (state.liveRunCache[key]) return state.liveRunCache[key];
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

  // ---------- Events / UI wiring ----------
  function bindEvents() {
    els.scenarioSelect.addEventListener('change', () => {
      const sc = getScenarioById(els.scenarioSelect.value);
      applyScenarioToForm(sc);
      // Keep playback scenario meta in sync for labels
      renderCurrentFrame();
      setAction(`Scenario loaded: ${sc.name}.`);
    });

    els.policySelect.addEventListener('change', () => {
      const p = els.policySelect.value;
      loadPlaybackForPolicy(p);
      renderBenchmark();
      setAction(`Policy set to ${policyLabel(p)}. Local demo playback switched to this policy (if available).`);
    });

    els.btnLoadScenario.addEventListener('click', () => {
      const sc = getScenarioById(els.scenarioSelect.value);
      applyScenarioToForm(sc);
      stopPlayback();
      loadPlaybackForPolicy(els.policySelect.value);
      setAction(`Scenario "${sc.name}" loaded. Timeline reset to start.`);
      setPill(els.simStatusPill, 'SIM: READY', 'pill-neutral');
    });

    els.btnStart.addEventListener('click', async () => {
      // If API available, run a real /api/run for selected policy and also start demo playback visualization.
      const cfg = readConfigFromForm();
      stopPlayback();
      setFrameIndex(0);
      startPlayback();
      if (state.api.available) {
        const result = await runLiveSingle();
        if (result) showLiveRunSummary(result);
      } else {
        setAction('Playing local demo timeline (API offline). Start the backend to fetch real run/benchmark metrics.', false);
        setPill(els.modePill, 'MODE: LOCAL DEMO PLAYBACK', 'pill-muted');
      }
    });

    els.btnPause.addEventListener('click', () => { stopPlayback(); setAction('Playback paused.'); });
    els.btnResume.addEventListener('click', () => { startPlayback(); setAction('Playback resumed.'); });
    els.btnReset.addEventListener('click', () => {
      stopPlayback();
      setFrameIndex(0);
      setAction('Simulation view reset to tick 0.');
      setPill(els.simStatusPill, 'SIM: RESET', 'pill-neutral');
    });

    els.btnPlayPause.addEventListener('click', togglePlayback);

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
      // Canvas is CSS-scaled; redraw not strictly necessary but keeps overlay consistent.
      draw();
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
      els.dataBanner.innerHTML = '<strong>Backend API detected.</strong> Live benchmark/run endpoints are available (<code>/api/health</code>, <code>/api/run</code>, <code>/api/benchmark</code>). The map timeline uses labeled local demo playback because the current backend does not expose per-tick state snapshots; benchmark numbers below can be fetched live from the real engine.';
      els.timelineHint.textContent = 'Timeline plays local demo frames (labeled). Use "Run Benchmark (API)" or "Start" to fetch real engine results from the backend.';
      setAction('Backend API detected. You can run live benchmark or live single-run metrics.');
    } else {
      els.dataBanner.innerHTML = '<strong>Local demo playback active (API offline).</strong> Start the backend API to fetch real benchmark/run metrics. Map/timeline shows labeled local demo playback data (not live engine frames).';
      setAction('API offline. Local demo playback is ready. Start backend to enable live benchmark/run calls.');
    }

    // initial render
    renderCurrentFrame();
    renderBenchmark();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

})();

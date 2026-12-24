"""Automated frontend dashboard tests executed via Node.js (mocked DOM/Canvas/fetch)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NODE_SCRIPT = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeElement(id) {
  const listeners = {};
  const attrs = {};
  const classes = new Set();
  return {
    id,
    textContent: '',
    innerHTML: '',
    value: '',
    disabled: false,
    hidden: false,
    checked: true,
    width: 768,
    height: 768,
    style: {},
    dataset: {},
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => { attrs[k] = String(v); },
    getAttribute: (k) => attrs[k] ?? null,
    appendChild: () => {},
    addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch: (ev, evtObj) => { (listeners[ev] || []).forEach(fn => fn(evtObj || {})); },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 768, height: 768 }),
    getContext: () => ({
      clearRect: () => {},
      fillRect: () => {},
      strokeRect: () => {},
      beginPath: () => {},
      closePath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      arc: () => {},
      fill: () => {},
      stroke: () => {},
      save: () => {},
      restore: () => {},
      setLineDash: () => {},
      drawImage: () => {},
      fillText: () => {},
      createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
      putImageData: () => {},
    }),
  };
}

async function runScenario(name, fetchMock) {
  const els = {};
  const getEl = (id) => (els[id] = els[id] || makeElement(id));
  const code = fs.readFileSync(process.env.APP_JS_PATH, 'utf8');

  const sandbox = {
    console,
    Math,
    Number,
    String,
    Array,
    Object,
    JSON,
    Date,
    Float32Array,
    Uint8ClampedArray,
    URLSearchParams,
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: () => 1,
    clearTimeout: () => {},
    document: {
      readyState: 'complete',
      getElementById: getEl,
      createElement: () => makeElement('created'),
      addEventListener: () => {},
    },
    window: {
      addEventListener: () => {},
    },
    fetch: fetchMock,
  };
  vm.createContext(sandbox);
  vm.runInContext(code, sandbox);
  // Allow async init() promises to settle.
  for (let i = 0; i < 20; i++) {
    await new Promise(resolve => setImmediate(resolve));
  }
  return els;
}

(async () => {
  const scenarioJson = { scenarios: [{ id: 's1', name: 'Test', seed: 7, steps: 2, wind_speed: 5, wind_dir_deg: 90, moisture: 0.25, assets: [] }] };
  const demoJson = { runs: { risk_aware: { frames: [{ tick: 0, layers: {}, metrics: { burned_cells: 0, burned_area_ha: 0, active_cells: 0, containment_ratio: 1, asset_survival: 1, resource_drops: 0, firebreaks_built: 0 }, units: [] }] } } };
  const sampleObs = {
    count: 1,
    total_matching: 1,
    truncated: false,
    default_bbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
    observations: [{
      observation_id: 'firms_test_1',
      source_dataset: 'VIIRS_SNPP_NRT',
      satellite: 'N',
      instrument: 'VIIRS',
      latitude: 11.4102,
      longitude: 76.6950,
      acq_timestamp_utc: '2026-12-19T21:00:00+00:00',
      brightness: 342.5,
      bright_ti4: 342.5,
      bright_ti5: 294.1,
      scan: 0.41,
      track: 0.37,
      frp: 18.4,
      confidence: 'h',
      version: '2.0NRT',
      daynight: 'D',
    }],
  };

  // Scenario 1: Backend online with real observation
  const elsOnline = await runScenario('online', async (url) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(scenarioJson);
    if (url.endsWith('data/demo_playback.json')) return mk(demoJson);
    if (url.endsWith('data/benchmark_artifact.json')) return mk([]);
    if (url.endsWith('data/adaption_trace_artifact.json')) return mk({});
    if (url.endsWith('data/adaption_history_demo.json')) return mk({ items: [] });
    if (url.endsWith('/api/health')) return mk({ status: 'ok' });
    if (url.endsWith('/api/satellite/status')) return mk({
      api_configured: true,
      provider_reachable: true,
      state: 'recent',
      state_label: 'RECENT PASS',
      observation_freshness: 'recent',
      latest_observation_utc: '2026-12-19T21:00:00+00:00',
      observation_age_minutes: 30,
      last_successful_ingestion: { finished_at: '2026-12-19T21:20:00+00:00' },
      last_fetch_age_minutes: 10,
      observation_count: 1,
      observation_count_in_bbox: 1,
      sources: ['VIIRS_SNPP_NRT'],
      default_bbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
      scheduler_running: false,
      error: null,
    });
    if (url.includes('/api/satellite/observations')) return mk(sampleObs);
    if (url.endsWith('/api/weather/current')) return mk({
      provider: 'open-meteo',
      enabled: true,
      provider_reachable: true,
      state: 'recent',
      state_label: 'CURRENT / RECENT',
      freshness: 'recent',
      age_minutes: 15,
      latitude: 11.4102,
      longitude: 76.6950,
      current: { record_kind: 'observed', observed_at_utc: '2026-12-19T22:30:00+00:00', temperature_c: 14.2, relative_humidity_pct: 78, precipitation_mm: 0.0, wind_speed_ms: 2.4, wind_direction_deg: 85 },
      forecast: [{ record_kind: 'forecast', observed_at_utc: '2026-12-19T23:00:00+00:00', temperature_c: 13.8, relative_humidity_pct: 80, wind_speed_ms: 2.1 }],
      error: null,
    });
    if (url.endsWith('/api/runs')) return mk({ run_id: 'run-live-1', status: 'created', message: 'created' }, 202);
    if (url.includes('/api/runs/run-live-1/frames')) return mk({
      run_id: 'run-live-1', status: 'created', current_tick: 0, total_ticks: 2, count: 1, total_frames: 1,
      frames: [{ tick: 0, sim_minutes: 0, status: 'created', assets: [], units: [], layers: {}, metrics: { burned_cells: 0, burned_area_ha: 0, active_cells: 1, containment_ratio: 1, asset_survival: 1, resource_drops: 0, firebreaks_built: 0 } }],
    });
    return mk({}, 404);
  });
  assert.strictEqual(elsOnline.apiStatusPill.textContent, 'API: ONLINE');
  assert.strictEqual(elsOnline.modePill.textContent, 'MODE: LIVE BACKEND');
  assert.strictEqual(elsOnline.frameSourcePill.textContent, 'FRAME: BACKEND (READY)');
  assert.strictEqual(elsOnline.wxStatusPill.textContent, 'WX: CURRENT / RECENT');
  assert.ok(elsOnline.wxTemp.textContent.includes('14.2'));
  assert.ok(elsOnline.wxForecastList.innerHTML.includes('FCST'));
  assert.strictEqual(elsOnline.satStatusPill.textContent, 'SAT: RECENT PASS');
  assert.strictEqual(elsOnline.satPanelPill.textContent, 'RECENT PASS');
  assert.ok(!elsOnline.satStatusPill.textContent.includes('LIVE'));
  assert.ok(elsOnline.satObsList.innerHTML.includes('firms_test_1'));
  assert.ok(elsOnline.satObsList.innerHTML.includes('18.4 MW'));
  assert.ok(elsOnline.satObsList.innerHTML.includes('342.5 K'));
  assert.ok(elsOnline.satObsList.innerHTML.includes('HIGH (h)'));
  assert.ok(elsOnline.satObsList.innerHTML.includes('2026-12-19 21:00 UTC'));
  assert.ok(!elsOnline.satObsList.innerHTML.includes('2026-12-19 21:00:'));

  // Scenario 2: Backend offline — zero fake detections shown
  const elsOffline = await runScenario('offline', async (url) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(scenarioJson);
    if (url.endsWith('data/demo_playback.json')) return mk(demoJson);
    if (url.endsWith('data/benchmark_artifact.json')) return mk([]);
    if (url.endsWith('data/adaption_trace_artifact.json')) return mk({});
    if (url.endsWith('data/adaption_history_demo.json')) return mk({ items: [] });
    throw new Error('ECONNREFUSED');
  });
  assert.strictEqual(elsOffline.apiStatusPill.textContent, 'API: OFFLINE');
  assert.strictEqual(elsOffline.satStatusPill.textContent, 'SAT: OFFLINE');
  assert.strictEqual(elsOffline.wxStatusPill.textContent, 'WX: OFFLINE');
  assert.strictEqual(elsOffline.btnSatRefresh.disabled, true);
  assert.strictEqual(elsOffline.btnWxRefresh.disabled, true);
  assert.ok(elsOffline.satObsList.innerHTML.includes('Backend API offline'));
  assert.strictEqual(elsOffline.satCount.textContent, '0');

  // Scenario 3: Backend online but NOT CONFIGURED
  const elsUnconf = await runScenario('unconfigured', async (url) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(scenarioJson);
    if (url.endsWith('data/demo_playback.json')) return mk(demoJson);
    if (url.endsWith('data/benchmark_artifact.json')) return mk([]);
    if (url.endsWith('data/adaption_trace_artifact.json')) return mk({});
    if (url.endsWith('data/adaption_history_demo.json')) return mk({ items: [] });
    if (url.endsWith('/api/health')) return mk({ status: 'ok' });
    if (url.endsWith('/api/satellite/status')) return mk({
      api_configured: false,
      provider_reachable: null,
      state: 'not_configured',
      state_label: 'NOT CONFIGURED',
      observation_freshness: 'none',
      observation_count: 0,
      observation_count_in_bbox: 0,
      sources: ['VIIRS_SNPP_NRT'],
      default_bbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
      scheduler_running: false,
      error: null,
    });
    if (url.includes('/api/satellite/observations')) return mk({ count: 0, total_matching: 0, truncated: false, observations: [] });
    return mk({}, 404);
  });
  assert.strictEqual(elsUnconf.satStatusPill.textContent, 'SAT: NOT CONFIGURED');
  assert.strictEqual(elsUnconf.btnSatRefresh.disabled, true);
  assert.ok(elsUnconf.satObsList.innerHTML.includes('NOT CONFIGURED'));

  // Scenario 4: NASA unreachable with cached stale observations — never labeled LIVE
  const elsCachedOffline = await runScenario('cached_offline', async (url) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(scenarioJson);
    if (url.endsWith('data/demo_playback.json')) return mk(demoJson);
    if (url.endsWith('data/benchmark_artifact.json')) return mk([]);
    if (url.endsWith('data/adaption_trace_artifact.json')) return mk({});
    if (url.endsWith('data/adaption_history_demo.json')) return mk({ items: [] });
    if (url.endsWith('/api/health')) return mk({ status: 'ok' });
    if (url.endsWith('/api/satellite/status')) return mk({
      api_configured: true,
      provider_reachable: false,
      state: 'offline',
      state_label: 'OFFLINE',
      observation_freshness: 'stale',
      latest_observation_utc: '2026-12-17T08:00:00+00:00',
      observation_age_minutes: 3600,
      observation_count: 1,
      observation_count_in_bbox: 1,
      sources: ['VIIRS_SNPP_NRT'],
      default_bbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
      scheduler_running: false,
      error: 'Connection timed out',
    });
    if (url.includes('/api/satellite/observations')) return mk(sampleObs);
    return mk({}, 404);
  });
  assert.strictEqual(elsCachedOffline.satStatusPill.textContent, 'SAT: OFFLINE');
  assert.strictEqual(elsCachedOffline.satFreshness.textContent, 'CACHED (STALE)');
  assert.ok(elsCachedOffline.satMessage.textContent.includes('cached STALE'));

  // Scenario 5: NASA reachable with legitimate zero detections
  const elsEmpty = await runScenario('empty', async (url) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(scenarioJson);
    if (url.endsWith('data/demo_playback.json')) return mk(demoJson);
    if (url.endsWith('data/benchmark_artifact.json')) return mk([]);
    if (url.endsWith('data/adaption_trace_artifact.json')) return mk({});
    if (url.endsWith('data/adaption_history_demo.json')) return mk({ items: [] });
    if (url.endsWith('/api/health')) return mk({ status: 'ok' });
    if (url.endsWith('/api/satellite/status')) return mk({
      api_configured: true,
      provider_reachable: true,
      state: 'no_data',
      state_label: 'NO DETECTIONS',
      observation_freshness: 'none',
      last_successful_ingestion: { finished_at: '2026-12-19T23:00:00+00:00' },
      last_fetch_age_minutes: 2,
      observation_count: 0,
      observation_count_in_bbox: 0,
      sources: ['VIIRS_SNPP_NRT'],
      default_bbox: { west: 76.45, south: 11.15, east: 76.95, north: 11.55 },
      scheduler_running: true,
      scheduler_role: 'leader',
      error: null,
    });
    if (url.includes('/api/satellite/observations')) return mk({ count: 0, total_matching: 0, truncated: false, observations: [] });
    return mk({}, 404);
  });
  assert.strictEqual(elsEmpty.satStatusPill.textContent, 'SAT: NO DETECTIONS');
  assert.ok(elsEmpty.satMessage.textContent.includes('zero active-fire detections'));

  // Scenario 6: choosing another scenario, or editing a setting, must change what Start runs
  const created = [];
  const two = { scenarios: ['first', 'second'].map((id, i) => ({ ...scenarioJson.scenarios[0], id, name: id, seed: i + 1 })) };
  const elsSwitch = await runScenario('switch', async (url, opts) => {
    const mk = (obj, status=200) => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(obj) });
    if (url.endsWith('data/scenarios.json')) return mk(two);
    if (url.endsWith('/api/health')) return mk({ status: 'ok' });
    if (url.endsWith('/api/runs')) { created.push(JSON.parse(opts.body)); return mk({ run_id: 'run-' + created.length, status: 'created' }, 202); }
    if (url.endsWith('/start')) return mk({ status: 'running', started: url });
    if (url.includes('/frames')) return mk({ status: 'created', frames: [] });
    return mk({}, 404);
  });
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r)); };
  elsSwitch.scenarioSelect.value = 'second';
  elsSwitch.scenarioSelect.dispatch('change');
  await settle();
  assert.strictEqual(created.at(-1).scenario.scenario_id, 'second');
  const before = created.length;
  elsSwitch.btnStart.dispatch('click');
  await settle();
  assert.strictEqual(created.length, before, 'Start reuses the loaded run when nothing changed');
  elsSwitch.policySelect.value = 'freeburn';
  elsSwitch.btnStart.dispatch('click');
  await settle();
  assert.strictEqual(created.at(-1).policy, 'freeburn');

  console.log(JSON.stringify({ ok: true, scenarios: 6 }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def test_frontend_satellite_rendering_and_offline_behavior() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")
    app_js = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    proc = subprocess.run(
        [node, "-e", NODE_SCRIPT],
        # Node on Windows aborts (CSPRNG assertion) without SystemRoot.
        env={
            "APP_JS_PATH": str(app_js),
            "PATH": "/usr/bin:/bin",
            **({"SystemRoot": os.environ["SystemRoot"]} if "SystemRoot" in os.environ else {}),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"Frontend test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["scenarios"] == 6

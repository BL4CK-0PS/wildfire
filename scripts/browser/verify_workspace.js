#!/usr/bin/env node
/* Real-browser verification of the Satellite Monitoring workspace (frontend/satellite.html).
 *
 * Runs Chromium against a running backend + static frontend and checks, with live NASA GIBS data:
 * connectivity, metadata, tile retrieval and origin, rendered pixels (compared with tiles fetched
 * directly from NASA GIBS, bypassing the backend and the frontend tile maths), region coverage,
 * product/date switching, zoom/pan, layer controls, missing-imagery and network-failure handling
 * (failures are injected in the browser with request interception and are labelled as such),
 * responsive layout, console errors, and absence of FIRMS/simulation dependencies.
 *
 * Usage: node verify_workspace.js [outDir]
 *   env FIRELINE_API_URL (default http://127.0.0.1:8001), FIRELINE_UI_URL (default http://127.0.0.1:8081),
 *       CHROMIUM_PATH (default: the Playwright-cached Chromium)
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright-core');

const API = process.env.FIRELINE_API_URL || 'http://127.0.0.1:8001';
const UI = process.env.FIRELINE_UI_URL || 'http://127.0.0.1:8081';
const CHROME = process.env.CHROMIUM_PATH || path.join(process.env.HOME, '.cache/ms-playwright/chromium-1255/chrome-linux64/chrome');
const OUT = path.resolve(process.argv[2] || path.join(__dirname, '../../artifacts/verify/workspace'));
const PAGE_URL = `${UI}/satellite.html?api=${encodeURIComponent(API)}`;
const GIBS = 'https://gibs.earthdata.nasa.gov/wmts/epsg4326/best';
fs.mkdirSync(OUT, { recursive: true });

const results = [];
function check(name, pass, evidence) {
  results.push({ name, pass: !!pass, evidence });
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}${evidence ? `  — ${typeof evidence === 'string' ? evidence : JSON.stringify(evidence)}` : ''}`);
}
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
const getJson = async (p) => { const r = await fetch(`${API}${p}`); return { status: r.status, body: await r.json() }; };

async function settled(page, extra = '') {
  await page.waitForFunction((cond) => {
    const d = document.getElementById('map').dataset;
    // eslint-disable-next-line no-new-func
    return Number(d.tilesTotal) > 0 && d.tilesLoading === '0' && (!cond || Function(`return (${cond})`)());
  }, extra, { timeout: 120000 });
  await page.waitForTimeout(400); // let the pixel measurement debounce run
}
const ds = (page) => page.evaluate(() => ({ ...document.getElementById('map').dataset }));
const text = (page, id) => page.$eval(`#${id}`, (e) => e.textContent.trim());

// Draw the decoded tiles of the base (or comparison) layer at their on-screen positions and read
// back pixels at container points.
async function sampleRendered(page, pts, which = 'base') {
  return page.evaluate(({ pts, which }) => {
    const layer = which === 'cmp' ? window.__sat.cmp : window.__sat.base;
    const c = window.__sat.map.getContainer();
    const cb = c.getBoundingClientRect();
    const cv = document.createElement('canvas');
    cv.width = Math.round(cb.width); cv.height = Math.round(cb.height);
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    for (const img of layer.renderedTiles()) {
      const r = img.getBoundingClientRect();
      ctx.drawImage(img, r.left - cb.left, r.top - cb.top, r.width, r.height);
    }
    return pts.map(([x, y]) => Array.from(ctx.getImageData(x, y, 1, 1).data.slice(0, 3)));
  }, { pts, which });
}

(async () => {
  const health = await getJson('/api/health').catch((e) => ({ status: 0, body: String(e) }));
  if (health.status !== 200) { console.error(`Backend not reachable at ${API}`); process.exit(2); }

  const browser = await chromium.launch({ executablePath: CHROME });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const consoleErrors = [];
  let phase = 'normal';
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push({ phase, text: m.text() }); });
  page.on('pageerror', (e) => consoleErrors.push({ phase, text: `pageerror: ${e.message}` }));
  const requests = [];
  page.on('request', (r) => requests.push(r.url()));
  const tileResponses = [];
  page.on('response', async (r) => {
    if (r.url().includes('/api/satellite/imagery/tiles/')) {
      const h = r.headers();
      tileResponses.push({ url: r.url(), status: r.status(), type: h['content-type'], upstream: h['x-imagery-upstream'], cache: h['x-imagery-cache'], phase });
    }
  });

  // ---------------------------------------------------------------- 1. connectivity
  const conn = await getJson('/api/satellite/imagery/connectivity?force=true');
  check('1. NASA GIBS connectivity (backend HEAD probe, cache bypassed)', conn.status === 200 && conn.body.reachable === true && conn.body.http_status === 200,
    { reachable: conn.body.reachable, http_status: conn.body.http_status, latency_ms: conn.body.latency_ms, target: conn.body.target });

  // ---------------------------------------------------------------- 2. metadata
  const cat = await getJson('/api/satellite/imagery/products');
  const products = new Map(cat.body.products.map((p) => [p.id, p]));
  const avail = cat.body.products.filter((p) => p.available);
  check('2. Real imagery metadata retrieved from live GIBS capabilities', cat.status === 200 && avail.length >= 5 && !cat.body.capabilities.stale,
    { available: avail.map((p) => `${p.id}@${p.latest_date}`), capabilities_fetched_at: cat.body.capabilities.fetched_at, stale: cat.body.capabilities.stale });

  await page.goto(PAGE_URL);
  await page.waitForFunction(() => window.__sat && window.__sat.ready, null, { timeout: 180000 });
  await settled(page);
  const def = products.get(cat.body.default_product);
  let d0 = await ds(page);
  await page.screenshot({ path: path.join(OUT, '01_default_desktop.png') });

  // ---------------------------------------------------------------- 3. tiles
  const firstTiles = tileResponses.filter((t) => t.url.includes(`/${def.id}/${def.latest_date}/`));
  const okTiles = firstTiles.filter((t) => t.status === 200);
  const hosts = [...new Set(okTiles.map((t) => { try { return new URL(t.upstream).host; } catch (_) { return null; } }))];
  check('3. Actual imagery tiles retrieved; upstream origin is NASA GIBS', okTiles.length > 0 && okTiles.every((t) => t.type === 'image/jpeg') && hosts.length === 1 && hosts[0] === 'gibs.earthdata.nasa.gov',
    { tiles: okTiles.length, upstreamHosts: hosts, example: okTiles[0] && okTiles[0].upstream, cache: okTiles.map((t) => t.cache) });

  // ---------------------------------------------------------------- 4. rendering
  const view = await page.evaluate(() => window.__sat.measureView());
  check('4. Imagery actually rendered in Chromium (decoded tile pixels)', d0.tilesOk === d0.tilesTotal && Number(d0.validFraction) >= 0.9 && view && view.validFraction > 0.5 && view.meanRgb,
    { tiles: `${d0.tilesOk}/${d0.tilesTotal}`, regionImageryFraction: d0.validFraction, viewImageryFraction: view && view.validFraction.toFixed(3), meanRgb: view && view.meanRgb });

  // ---------------------------------------------------------------- 5. region coverage
  const reg = cat.body.region;
  const geo = await page.evaluate((reg) => {
    const m = window.__sat.map; const b = m.getBounds(); const c = m.getCenter();
    return { w: b.getWest(), s: b.getSouth(), e: b.getEast(), n: b.getNorth(), lat: c.lat, lon: c.lng,
      outline: document.querySelectorAll('path.sw-region').length,
      contains: b.contains([[reg.south, reg.west], [reg.north, reg.east]]) };
  }, reg);
  check('5. Map opens on the Nilgiris/Ooty monitoring region', geo.contains && geo.outline === 1 && geo.lat > reg.south && geo.lat < reg.north && geo.lon > reg.west && geo.lon < reg.east,
    { region: reg, view: { w: geo.w.toFixed(3), s: geo.s.toFixed(3), e: geo.e.toFixed(3), n: geo.n.toFixed(3) }, center: [geo.lat.toFixed(4), geo.lon.toFixed(4)] });

  // ---------------------------------------------------------------- 6. alignment vs direct GIBS tiles
  const center = [(reg.south + reg.north) / 2, (reg.west + reg.east) / 2];
  await page.evaluate((c) => window.__sat.map.setView(c, 8, { animate: false }), center);
  await settled(page);
  const size = await page.evaluate(() => { const s = window.__sat.map.getSize(); return [s.x, s.y]; });
  const pts = [];
  for (let i = 1; i <= 5; i++) for (let j = 1; j <= 5; j++) pts.push([Math.round((size[0] * i) / 6), Math.round((size[1] * j) / 6)]);
  const geoPts = await page.evaluate((pts) => pts.map(([x, y]) => { const ll = window.__sat.map.containerPointToLatLng([x + 0.5, y + 0.5]); return [ll.lat, ll.lng]; }), pts);
  const dpp = 0.5625 / 2 ** 8;
  const need = new Map();
  const refs = geoPts.map(([lat, lon]) => {
    const gx = (lon + 180) / dpp, gy = (90 - lat) / dpp;
    const col = Math.floor(gx / 512), row = Math.floor(gy / 512);
    const px = Math.floor(gx) - col * 512, py = Math.floor(gy) - row * 512;
    const key = `${row}/${col}`;
    need.set(key, `${GIBS}/${def.id}/default/${def.latest_date}/250m/8/${row}/${col}.jpeg`);
    return { key, px, py };
  });
  const direct = {};
  for (const [key, url] of need) {
    const r = await fetch(url);
    direct[key] = { status: r.status, b64: Buffer.from(await r.arrayBuffer()).toString('base64') };
  }
  const directPx = await page.evaluate(async ({ direct, refs }) => {
    const ctxs = {};
    for (const [k, v] of Object.entries(direct)) {
      if (v.status !== 200) continue;
      const img = new Image(); img.src = `data:image/jpeg;base64,${v.b64}`; await img.decode();
      const cv = document.createElement('canvas'); cv.width = 512; cv.height = 512;
      const ctx = cv.getContext('2d', { willReadFrequently: true }); ctx.drawImage(img, 0, 0); ctxs[k] = ctx;
    }
    const at = (k, x, y) => (ctxs[k] ? Array.from(ctxs[k].getImageData(x, y, 1, 1).data.slice(0, 3)) : null);
    const sh = (r, n) => at(r.key, r.px >= n ? r.px - n : r.px + n, r.py);
    return refs.map((r) => ({ same: at(r.key, r.px, r.py), shift1: sh(r, 1), shift20: sh(r, 20), shift60: sh(r, 60) }));
  }, { direct, refs });
  const rendered = await sampleRendered(page, pts);
  const diff = (a, b) => (a && b ? (Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2])) / 3 : NaN);
  const dSame = rendered.map((p, i) => diff(p, directPx[i].same));
  const dShift = rendered.map((p, i) => diff(p, directPx[i].shift20));
  const dShift1 = rendered.map((p, i) => diff(p, directPx[i].shift1));
  const dShift60 = rendered.map((p, i) => diff(p, directPx[i].shift60));
  await page.screenshot({ path: path.join(OUT, '02_native_level8_alignment.png') });
  check('6. Projection/alignment: rendered pixels match tiles fetched directly from NASA GIBS (native level 8)',
    Object.values(direct).every((v) => v.status === 200) && median(dSame) <= 3 && median(dShift60) > median(dSame) + 3 && median(dShift) > median(dSame),
    { points: pts.length, medianDiff: median(dSame), maxDiff: Math.max(...dSame),
      controls_medianDiff: { shift_1px_250m: median(dShift1), shift_20px_5km: median(dShift), shift_60px_15km: median(dShift60) },
      exactPixelMatches: dSame.filter((v) => v === 0).length, exactMatchesWith1pxShift: dShift1.filter((v) => v === 0).length, directTiles: [...need.values()] });
  await page.click('#btnHome');
  await page.waitForTimeout(800);
  await settled(page);

  // ---------------------------------------------------------------- 7. product switching
  const before7 = await sampleRendered(page, pts);
  const alt = ['MODIS_Aqua_CorrectedReflectance_TrueColor', 'VIIRS_NOAA21_CorrectedReflectance_TrueColor'].find((id) => products.get(id) && products.get(id).available && products.get(id).latest_date_age_days <= 7);
  await page.click(`[data-product-id="${alt}"]`);
  await settled(page, `document.getElementById('map').dataset.product === '${alt}'`);
  const after7 = await sampleRendered(page, pts);
  const prodDiff = median(after7.map((p, i) => diff(p, before7[i])));
  const chip7 = await text(page, 'chipProduct');
  const altReqs = tileResponses.filter((t) => t.url.includes(`/tiles/${alt}/`) && t.status === 200).length;
  check('7. Product switching loads the new product and redraws', (await ds(page)).product === alt && altReqs > 0 && chip7 === products.get(alt).name && prodDiff > 2,
    { to: alt, tilesFetched: altReqs, chip: chip7, medianPixelChange: prodDiff });
  await page.screenshot({ path: path.join(OUT, '03_product_switch.png') });

  // ---------------------------------------------------------------- 8. date switching
  const dBefore = (await ds(page)).date;
  const before8 = await sampleRendered(page, pts);
  await page.click('#btnPrevDate');
  await settled(page, `document.getElementById('map').dataset.date !== '${dBefore}'`);
  const dAfter = (await ds(page)).date;
  const after8 = await sampleRendered(page, pts);
  const dateDiff = median(after8.map((p, i) => diff(p, before8[i])));
  const dateReqs = tileResponses.filter((t) => t.url.includes(`/tiles/${alt}/${dAfter}/`) && t.status === 200).length;
  check('8. Date switching (previous available date) loads that date\'s imagery', dAfter < dBefore && dateReqs > 0 && (await text(page, 'chipDate')).startsWith(dAfter) && dateDiff > 1,
    { from: dBefore, to: dAfter, tilesFetched: dateReqs, medianPixelChange: dateDiff });
  await page.click('#btnLatestDate');
  await settled(page, `document.getElementById('map').dataset.date === '${dBefore}'`);

  // ---------------------------------------------------------------- 9. zoom & pan
  const z0 = await page.evaluate(() => window.__sat.map.getZoom());
  await page.click('#btnZoomIn'); await page.waitForTimeout(700);
  const z1 = await page.evaluate(() => window.__sat.map.getZoom());
  await page.click('#btnZoomOut'); await page.waitForTimeout(700);
  const c0 = await page.evaluate(() => window.__sat.map.getCenter());
  const box = await page.$eval('#map', (e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
  await page.mouse.move(box.x + box.w / 2, box.y + box.h / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.w / 2 - 160, box.y + box.h / 2 - 90, { steps: 12 });
  await page.mouse.up();
  await page.waitForTimeout(700);
  const c1 = await page.evaluate(() => window.__sat.map.getCenter());
  await page.focus('#map'); await page.keyboard.press('Equal'); await page.waitForTimeout(700);
  const z2 = await page.evaluate(() => window.__sat.map.getZoom());
  await settled(page);
  const coordTxt = await text(page, 'coordText');
  check('9. Zoom (buttons, keyboard) and pan (drag) work; coordinates display', z1 === z0 + 0.5 && c1.lng > c0.lng && c1.lat < c0.lat && z2 > z0 && /°\s[NS],\s.*°\s[EW]/.test(coordTxt),
    { zoom: [z0, z1, z2], centerBefore: [c0.lat.toFixed(4), c0.lng.toFixed(4)], centerAfterDrag: [c1.lat.toFixed(4), c1.lng.toFixed(4)], coordinates: coordTxt });
  await page.click('#btnHome'); await page.waitForTimeout(800); await settled(page);

  // ---------------------------------------------------------------- 10. layer controls
  await page.click('#chkBase'); await page.waitForTimeout(300);
  const offImgs = await page.evaluate(() => document.querySelectorAll('.leaflet-tile-pane .gibs-layer img').length);
  const offTxt = await text(page, 'stTilesText');
  await page.click('#chkBase'); await settled(page);
  const onImgs = await page.evaluate(() => document.querySelectorAll('.leaflet-tile-pane .gibs-layer img').length);
  await page.click('#chkGrid'); await page.waitForTimeout(300);
  const gridOn = await page.evaluate(() => document.querySelectorAll('path.sw-grid-line').length);
  await page.click('#chkGrid'); await page.waitForTimeout(200);
  const gridOff = await page.evaluate(() => document.querySelectorAll('path.sw-grid-line').length);
  await page.click('#chkRegion'); await page.waitForTimeout(200);
  const regOff = await page.evaluate(() => document.querySelectorAll('path.sw-region').length);
  await page.click('#chkRegion'); await page.waitForTimeout(200);
  await page.$eval('#rngOpacity', (e) => { e.value = '50'; e.dispatchEvent(new Event('input')); });
  const opacity = await page.evaluate(() => window.__sat.base.getContainer().style.opacity);
  await page.$eval('#rngOpacity', (e) => { e.value = '100'; e.dispatchEvent(new Event('input')); });
  await page.click('#chkCompare');
  await page.waitForFunction(() => window.__sat.cmp && window.__sat.cmp.getStats().total > 0 && window.__sat.cmp.getStats().loading === 0, null, { timeout: 120000 });
  const cmp = await page.evaluate(() => ({ pid: window.__sat.cmp.productId, day: window.__sat.cmp.day, clip: window.__sat.map.getPane('comparePane').style.clip, divider: !document.getElementById('swipeDivider').hidden, stats: window.__sat.cmp.getStats() }));
  const div = await page.$eval('#swipeDivider .sw-divider-handle', (e) => { const r = e.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; });
  await page.mouse.move(div.x, div.y); await page.mouse.down(); await page.mouse.move(div.x - 150, div.y, { steps: 8 }); await page.mouse.up();
  const clip2 = await page.evaluate(() => window.__sat.map.getPane('comparePane').style.clip);
  await page.screenshot({ path: path.join(OUT, '04_compare_swipe.png') });
  const cmpReqs = tileResponses.filter((t) => t.url.includes(`/tiles/${cmp.pid}/${cmp.day}/`) && t.status === 200).length;
  check('10. Layer controls: imagery on/off, opacity, grid, region outline, swipe comparison', offImgs === 0 && /hidden/i.test(offTxt) && onImgs > 0 && gridOn > 0 && gridOff === 0 && regOff === 0 && opacity === '0.5' && cmp.clip.startsWith('rect(') && cmp.divider && clip2 !== cmp.clip && cmpReqs > 0 && cmp.stats.ok > 0,
    { imgsOff: offImgs, imgsOn: onImgs, gridLines: gridOn, opacityStyle: opacity, compare: `${cmp.pid} ${cmp.day}`, compareTiles: cmpReqs, clipBefore: cmp.clip, clipAfterDrag: clip2 });
  await page.click('#chkCompare'); await page.waitForTimeout(300);

  // ---------------------------------------------------------------- 11. metadata accuracy (daily + HLS)
  await page.click(`[data-product-id="${def.id}"]`);
  await settled(page, `document.getElementById('map').dataset.product === '${def.id}' && document.getElementById('mdObsNote').textContent !== 'Not available'`);
  await page.click('#mdAdvanced summary');
  const md = await page.evaluate(() => Object.fromEntries(['mdProduct', 'mdPlatform', 'mdInstrument', 'mdDate', 'mdResolution', 'mdLayerId', 'mdTms', 'mdBands', 'mdSensorRes', 'mdRange'].map((k) => [k, document.getElementById(k).textContent.trim()])));
  const meta = await getJson(`/api/satellite/imagery/metadata?product=${def.id}&date=${def.latest_date}`);
  const dailyOk = md.mdProduct === def.name && md.mdPlatform === def.platform && md.mdInstrument === def.instrument_full && md.mdDate.startsWith(def.latest_date)
    && md.mdResolution.startsWith(def.imagery_resolution) && md.mdLayerId === def.id && md.mdTms === def.tile_matrix_set && md.mdBands === def.bands
    && md.mdSensorRes === def.sensor_resolution && md.mdRange.startsWith(`${def.earliest_date} to ${def.latest_date}`) && meta.body.is_latest_available === md.mdDate.includes('latest available');
  const hlsId = 'HLS_S30_Nadir_BRDF_Adjusted_Reflectance';
  let hlsOk = false; let hlsEv = 'HLS_S30 not available';
  if (products.get(hlsId) && products.get(hlsId).available) {
    await page.click(`[data-product-id="${hlsId}"]`);
    await settled(page, `document.getElementById('map').dataset.product === '${hlsId}'`);
    const cov = await getJson(`/api/satellite/imagery/products/${hlsId}/coverage`);
    const hd = await ds(page);
    const rec = cov.body.dates.find((r) => r.date === hd.date);
    const best = cov.body.dates.filter((r) => r.status === 'ok' && r.coverage_fraction >= 0.5).map((r) => r.date).sort().reverse()[0];
    const covTxt = await text(page, 'mdCoverage');
    const bandsTxt = await text(page, 'mdBands');
    const zeroCellsDisabled = await page.evaluate((zeros) => zeros.every((d) => { const c = document.querySelector(`.sw-cell[data-date="${d}"]`); return !c || c.disabled; }), cov.body.dates.filter((r) => r.coverage_fraction === 0).map((r) => r.date));
    hlsOk = rec && hd.date === best && covTxt.startsWith(`${Math.round(rec.coverage_fraction * 100)}%`) && bandsTxt === 'Not available' && zeroCellsDisabled && Number(hd.validFraction) > 0.3;
    hlsEv = { selectedDate: hd.date, apiBestPass: best, apiCoverage: rec && rec.coverage_fraction, uiCoverage: covTxt.split('·')[0].trim(), renderedRegionFraction: hd.validFraction, bands: bandsTxt, passDates: cov.body.dates_with_imagery };
    await page.screenshot({ path: path.join(OUT, '05_hls_sentinel2_30m.png') });
  }
  check('11. Metadata shown equals backend/GIBS values (daily product and 30 m HLS with measured coverage)', dailyOk && hlsOk,
    { daily: md, hls: hlsEv });

  // ---------------------------------------------------------------- 12. missing imagery handling
  const terra = products.get('MODIS_Terra_CorrectedReflectance_TrueColor');
  const missingEv = {};
  let missOk = true;
  if (terra && terra.available) {
    await page.click(`[data-product-id="${terra.id}"]`);
    await settled(page, `document.getElementById('map').dataset.product === '${terra.id}'`);
    const gap = new Date(Date.parse(`${terra.latest_date}T00:00:00Z`) + 5 * 86400000).toISOString().slice(0, 10);
    await page.fill('#dateInput', gap);
    await page.waitForTimeout(300);
    const notice = await page.$eval('#dateNotice', (e) => ({ hidden: e.hidden, text: e.textContent }));
    const dd = (await ds(page)).date;
    missingEv.terraUnadvertisedDate = { requested: gap, mapDate: dd, notice: notice.text };
    missOk = missOk && !notice.hidden && dd === terra.latest_date && notice.text.includes(gap);
  }
  if (products.get(hlsId) && products.get(hlsId).available) {
    await page.click(`[data-product-id="${hlsId}"]`);
    await settled(page, `document.getElementById('map').dataset.product === '${hlsId}'`);
    const cov = await getJson(`/api/satellite/imagery/products/${hlsId}/coverage`);
    const zero = cov.body.dates.find((r) => r.status === 'ok' && r.coverage_fraction === 0);
    const cur = (await ds(page)).date;
    if (zero) {
      await page.fill('#dateInput', zero.date);
      await page.waitForTimeout(300);
      const n2 = await page.$eval('#dateNotice', (e) => ({ hidden: e.hidden, text: e.textContent }));
      missingEv.hlsNoPassDate = { requested: zero.date, mapDate: (await ds(page)).date, notice: n2.text };
      missOk = missOk && !n2.hidden && (await ds(page)).date === cur && /did not image/.test(n2.text);
    }
  }
  // Injected: backend answers 404 tile_not_found for every tile of one product/date.
  phase = 'injected';
  await page.click(`[data-product-id="${def.id}"]`);
  await settled(page, `document.getElementById('map').dataset.product === '${def.id}'`);
  const injDate = await page.evaluate(() => { const p = window.__sat.state.products.get(window.__sat.state.productId); let d = p.latest_date; for (let i = 0; i < 25; i++) d = new Date(Date.parse(d + 'T00:00:00Z') - 86400000).toISOString().slice(0, 10); return d; });
  await page.route(`**/api/satellite/imagery/tiles/${def.id}/${injDate}/**`, (r) => r.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'injected', code: 'tile_not_found' }) }));
  await page.fill('#dateInput', injDate);
  await settled(page, `document.getElementById('map').dataset.date === '${injDate}'`);
  const m404 = { ...(await ds(page)), nav: await text(page, 'navStatusText'), tiles: await text(page, 'stTilesText') };
  await page.screenshot({ path: path.join(OUT, '06_injected_missing_tiles.png') });
  missingEv.injected404 = { date: injDate, nav: m404.nav, tiles: m404.tiles };
  missOk = missOk && m404.tilesMissing === m404.tilesTotal && m404.nav === 'Unavailable' && /No imagery/.test(m404.tiles);
  await page.unroute(`**/api/satellite/imagery/tiles/${def.id}/${injDate}/**`);
  check('12. Missing imagery handled honestly (unadvertised date, no-pass HLS date, injected 404 tiles)', missOk, missingEv);

  // ---------------------------------------------------------------- 13. network failure
  const injDate2 = await page.evaluate(() => { const p = window.__sat.state.products.get(window.__sat.state.productId); let d = p.latest_date; for (let i = 0; i < 26; i++) d = new Date(Date.parse(d + 'T00:00:00Z') - 86400000).toISOString().slice(0, 10); return d; });
  await page.route(`**/api/satellite/imagery/tiles/${def.id}/${injDate2}/**`, (r) => r.abort('connectionrefused'));
  await page.route('**/api/satellite/imagery/connectivity**', (r) => r.abort('connectionrefused'));
  await page.fill('#dateInput', injDate2);
  await settled(page, `document.getElementById('map').dataset.date === '${injDate2}'`);
  await page.click('#btnCheckNow');
  await page.waitForFunction(() => document.getElementById('stService').dataset.state === 'error', null, { timeout: 20000 });
  const net = { ...(await ds(page)), nav: await text(page, 'navStatusText'), tiles: await text(page, 'stTilesText'), service: await text(page, 'stServiceText') };
  await page.screenshot({ path: path.join(OUT, '07_injected_network_failure.png') });
  await page.unroute(`**/api/satellite/imagery/tiles/${def.id}/${injDate2}/**`);
  await page.unroute('**/api/satellite/imagery/connectivity**');
  // Catalog failure on a fresh page: rest of the UI must remain.
  const p2 = await context.newPage();
  await p2.route('**/api/satellite/imagery/products', (r) => r.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'NASA GIBS capabilities unavailable: injected', code: 'capabilities_unreachable' }) }));
  await p2.goto(PAGE_URL);
  await p2.waitForFunction(() => !document.getElementById('mapMessage').hidden, null, { timeout: 30000 });
  const catFail = await p2.evaluate(() => ({ nav: document.getElementById('navStatusText').textContent, msg: document.getElementById('mapMessageText').textContent, panelVisible: getComputedStyle(document.getElementById('controlPanel')).display !== 'none', mapVisible: document.getElementById('map').getBoundingClientRect().height > 300 }));
  await p2.screenshot({ path: path.join(OUT, '08_injected_catalog_unavailable.png') });
  await p2.unroute('**/api/satellite/imagery/products');
  await p2.click('#btnRetry');
  await p2.waitForFunction(() => window.__sat.ready && document.getElementById('mapMessage').hidden && Number(document.getElementById('map').dataset.tilesOk) > 0, null, { timeout: 120000 });
  const recovered = await p2.evaluate(() => document.getElementById('navStatusText').textContent);
  await p2.close();
  check('13. Network failures reported as errors, UI preserved, recovery works (injected in browser)',
    net.tilesError === net.tilesTotal && net.nav === 'Error' && /failed/.test(net.tiles) && /Probe failed/.test(net.service) && catFail.nav === 'Unavailable' && /injected/.test(catFail.msg) && catFail.panelVisible && catFail.mapVisible && ['Connected', 'Loading'].includes(recovered),
    { tiles: net.tiles, nav: net.nav, service: net.service, catalogFailure: catFail, afterRetry: recovered });
  phase = 'normal';
  await page.click('#btnLatestDate');
  await settled(page);

  // ---------------------------------------------------------------- 17. thermal imagery
  {
    const bt = 'VIIRS_NOAA20_Brightness_Temp_BandI5_Day';
    const lstId = 'VIIRS_NOAA20_Land_Surface_Temp_Day';
    const ev = {};
    let ok = products.get(bt) && products.get(bt).available && products.get(bt).has_legend;
    try {
    if (ok) {
      const legend = await getJson(`/api/satellite/imagery/products/${bt}/legend`);
      const byRgb = new Map(legend.body.entries.map((e) => [e.rgb.join(','), e]));
      ev.legend = { status: legend.status, units: legend.body.units, classes: legend.body.entries.length, source: legend.body.source_url };
      await page.click(`[data-product-id="${bt}"]`);
      await settled(page, `document.getElementById('map').dataset.product === '${bt}' && !document.getElementById('mapLegend').hidden && document.getElementById('legendTicks').children.length === 5`);
      const btDate = (await ds(page)).date;
      // Go to native level 8 so one screen pixel == one source pixel, then point at the region centre.
      await page.evaluate((c) => window.__sat.map.setView(c, 8, { animate: false }), center);
      await settled(page);
      const mapBox = await page.$eval('#map', (e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
      const cpt = [Math.round(mapBox.w / 2) + 17, Math.round(mapBox.h / 2) - 11];
      await page.mouse.move(mapBox.x + cpt[0] + 0.5, mapBox.y + cpt[1] + 0.5);
      await page.waitForTimeout(250);
      const ui = await page.evaluate((pt) => ({ text: document.getElementById('valueText').textContent, latlng: window.__sat.map.containerPointToLatLng([pt[0] + 0.5, pt[1] + 0.5]) }), cpt);
      // Independent decode: fetch the tile straight from NASA GIBS, read the pixel, look it up in NASA's colormap.
      const gx = (ui.latlng.lng + 180) / dpp, gy = (90 - ui.latlng.lat) / dpp;
      const col = Math.floor(gx / 512), row = Math.floor(gy / 512);
      const durl = `${GIBS}/${bt}/default/${btDate}/250m/8/${row}/${col}.png`;
      const dr = await fetch(durl);
      const b64 = Buffer.from(await dr.arrayBuffer()).toString('base64');
      const rgba = await page.evaluate(async ({ b64, px, py }) => {
        const img = new Image(); img.src = `data:image/png;base64,${b64}`; await img.decode();
        const cv = document.createElement('canvas'); cv.width = 512; cv.height = 512;
        const ctx = cv.getContext('2d', { willReadFrequently: true }); ctx.drawImage(img, 0, 0);
        return Array.from(ctx.getImageData(px, py, 1, 1).data);
      }, { b64, px: Math.floor(gx) - col * 512, py: Math.floor(gy) - row * 512 });
      const entry = byRgb.get(rgba.slice(0, 3).join(','));
      const expectK = entry ? `(${entry.min}–${entry.max} K)` : null;
      ev.pointer = { ui: ui.text, directGibsPixel: rgba, nasaClassK: entry && [entry.min, entry.max], directTile: durl };
      ok = ok && dr.status === 200 && rgba[3] > 0 && entry && ui.text.startsWith('Brightness temperature:') && ui.text.includes(expectK);
      await page.screenshot({ path: path.join(OUT, '10_thermal_brightness_temp.png') });
      const st = await ds(page);
      ev.btRegion = { minK: st.tempMin, maxK: st.tempMax, regionStats: await text(page, 'stTemp') };
      ok = ok && Number(st.tempMin) >= 180 && Number(st.tempMax) <= 340 && Number(st.tempMin) < Number(st.tempMax);
      await page.click('#btnHome'); await page.waitForTimeout(800); await settled(page);
    }
    if (products.get(lstId) && products.get(lstId).available) {
      await page.click(`[data-product-id="${lstId}"]`);
      await settled(page, `document.getElementById('map').dataset.product === '${lstId}' && document.getElementById('map').dataset.tempMin !== ''`);
      const cov = await getJson(`/api/satellite/imagery/products/${lstId}/coverage`);
      const best = cov.body.dates.filter((r) => r.status === 'ok' && r.coverage_fraction >= 0.5).map((r) => r.date).sort().reverse()[0];
      const st = await ds(page);
      ev.lst = { selectedDate: st.date, apiBestDate: best, minK: st.tempMin, maxK: st.tempMax, regionStats: await text(page, 'stTemp'), quantity: await text(page, 'mdQuantity'), legendTitle: await text(page, 'legendTitle') };
      ok = ok && st.date === best && /Land surface temperature/.test(ev.lst.legendTitle) && Number(st.tempMax) > Number(st.tempMin);
      await page.screenshot({ path: path.join(OUT, '11_thermal_land_surface_temp.png') });
    }
    await page.click(`[data-product-id="${def.id}"]`);
    await settled(page, `document.getElementById('map').dataset.product === '${def.id}'`);
    ev.legendHiddenForColourProduct = await page.$eval('#mapLegend', (e) => e.hidden);
    ok = ok && ev.legendHiddenForColourProduct;
    } catch (e) {
      ok = false; ev.exception = String(e && e.message || e).slice(0, 300); ev.mapState = await ds(page).catch(() => null);
    }
    check('17. Thermal imagery: NASA colour scale, pointer temperature equals independent decode of the NASA pixel, region stats, LST date by measured coverage', ok, ev);
  }

  // ---------------------------------------------------------------- 14. responsive
  const sizes = [[1440, 900], [1280, 800], [1024, 768], [768, 1024], [390, 844]];
  const resp = [];
  for (const [w, h] of sizes) {
    const rp = await context.newPage();
    await rp.setViewportSize({ width: w, height: h });
    await rp.goto(PAGE_URL);
    await rp.waitForFunction(() => window.__sat && window.__sat.ready, null, { timeout: 120000 });
    await settled(rp);
    const r = await rp.evaluate(() => {
      const m = document.getElementById('map').getBoundingClientRect();
      const tb = document.querySelector('.sw-toolbar').getBoundingClientRect();
      const ctl = getComputedStyle(document.getElementById('btnOpenControls')).display !== 'none';
      return { scrollW: document.documentElement.scrollWidth, innerW: innerWidth, mapW: Math.round(m.width), mapH: Math.round(m.height),
        toolbarInside: tb.right <= innerWidth && tb.bottom <= innerHeight, controlsDrawer: ctl };
    });
    let drawerOk = true;
    if (r.controlsDrawer) {
      await rp.click('#btnOpenControls'); await rp.waitForTimeout(300);
      drawerOk = await rp.evaluate(() => { const p = document.getElementById('controlPanel').getBoundingClientRect(); const top = document.elementFromPoint(p.left + 40, p.top + 120); return p.left >= 0 && p.right <= innerWidth && document.getElementById('controlPanel').contains(top); });
      await rp.screenshot({ path: path.join(OUT, `09_responsive_${w}x${h}_drawer.png`) });
      await rp.click('#controlPanel [data-close-drawer]'); await rp.waitForTimeout(300);
    }
    await rp.screenshot({ path: path.join(OUT, `09_responsive_${w}x${h}.png`) });
    r.ok = r.scrollW <= r.innerW && r.mapH >= h * 0.5 && r.mapW >= (w <= 820 ? w * 0.99 : w * 0.45) && r.toolbarInside && drawerOk;
    resp.push({ size: `${w}x${h}`, ...r, drawerOk });
    await rp.close();
  }
  check('14. Responsive layout: no horizontal overflow, map dominant, drawers on small screens', resp.every((r) => r.ok), resp);

  // ---------------------------------------------------------------- 15. console errors
  const normalErrors = consoleErrors.filter((e) => e.phase === 'normal');
  check('15. No browser console errors during normal operation', normalErrors.length === 0,
    { normalPhaseErrors: normalErrors, injectedPhaseMessages: consoleErrors.filter((e) => e.phase === 'injected').length });

  // ---------------------------------------------------------------- 16. independence
  const apiPaths = [...new Set(requests.filter((u) => u.startsWith(API)).map((u) => new URL(u).pathname.replace(/\/tiles\/.*$/, '/tiles/…').replace(/\/products\/[^/]+\//, '/products/{id}/')))];
  const disallowed = apiPaths.filter((p) => !(p === '/api/health' || p.startsWith('/api/satellite/imagery/')));
  const srcFiles = ['frontend/satellite.html', 'frontend/satellite/workspace.js', 'frontend/satellite/gibs-layer.js'].map((f) => path.join(__dirname, '../..', f));
  const srcApi = [...new Set(srcFiles.flatMap((f) => fs.readFileSync(f, 'utf8').match(/\/api\/[A-Za-z0-9_/.-]*/g) || []))];
  const srcBad = srcApi.filter((p) => !(p === '/api/health' || p.startsWith('/api/satellite/imagery/')));
  const fireWords = srcFiles.flatMap((f) => (fs.readFileSync(f, 'utf8').match(/firms|hotspot|observations|\/simulat|run_manager|scenario/gi) || []).map((m) => `${path.basename(f)}:${m}`));
  check('16. No FIRMS / fire-detection / simulation dependencies (network + source)', disallowed.length === 0 && srcBad.length === 0 && fireWords.length === 0,
    { apiPathsRequested: apiPaths, sourceApiPaths: srcApi, fireOrSimReferences: fireWords });

  const ok200 = tileResponses.filter((t) => t.status === 200);
  check('Evidence: tile responses during the run by proxy cache state (miss = fetched from NASA GIBS during this run)', ok200.length > 0 && ok200.some((t) => t.cache === 'miss'),
    { total200: ok200.length, miss: ok200.filter((t) => t.cache === 'miss').length, hit: ok200.filter((t) => t.cache === 'hit').length, stale: ok200.filter((t) => t.cache === 'stale').length,
      nonGibsUpstream: ok200.filter((t) => !String(t.upstream).startsWith('https://gibs.earthdata.nasa.gov/')).length });
  fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify({ at: new Date().toISOString(), api: API, ui: UI, results }, null, 2));
  const failed = results.filter((r) => !r.pass);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed. Evidence: ${OUT}`);
  await browser.close();
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });

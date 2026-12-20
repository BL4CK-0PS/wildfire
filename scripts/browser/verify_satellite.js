// Real-browser verification of the satellite map (NASA GIBS imagery + NASA FIRMS hotspots).
//
// Usage:  node verify_satellite.js <outdir>
// Env:    FIRELINE_UI_URL   (default http://127.0.0.1:8081)
//         FIRELINE_API_URL  (default http://127.0.0.1:8001)
//         CHROMIUM_PATH     (default: Playwright's cached chromium-1255)
//
// Requires network access to gibs.earthdata.nasa.gov: the alignment checks fetch tiles DIRECTLY
// from NASA (bypassing the backend proxy) and compare them with the pixels the dashboard rendered.
// Expects at least one stored FIRMS observation (any region) for the hotspot click-through check.
// The 504 tile-failure check uses request interception: it tests the UI error path, it is not live evidence.
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');

const OUT = process.argv[2];
const API = (process.env.FIRELINE_API_URL || 'http://127.0.0.1:8001').replace(/\/$/, '');
const UI = `${(process.env.FIRELINE_UI_URL || 'http://127.0.0.1:8081').replace(/\/$/, '')}/?api=${API}`;
const EXE = process.env.CHROMIUM_PATH || `${process.env.HOME}/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome`;
if (!OUT) { console.error('usage: node verify_satellite.js <outdir>'); process.exit(2); }
const daysAgo = (n) => new Date(Date.now() - n * 86400000).toISOString().slice(0, 10);
const EMPTY_DATE = daysAgo(5);  // must not be an acquisition date of any stored detection (checked)
const FAIL_DATE = daysAgo(15);  // not yet in the browser tile cache when the failure is injected
const PAD = { left: 70, right: 16, top: 40, bottom: 56 }; // must match MAP_PAD in app.js
const results = [];
const log = (name, pass, detail) => { results.push({ name, pass, detail }); console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}  ${JSON.stringify(detail)}`); };

async function waitTiles(page, label, timeout = 90000) {
  await page.waitForFunction(() => {
    const d = document.getElementById('satCanvas').dataset;
    return d.tilesTotal && +d.tilesTotal > 0 && +d.tilesLoading === 0 && d.validPixelFraction !== '';
  }, null, { timeout });
  return page.evaluate(() => ({ ...document.getElementById('satCanvas').dataset }));
}

// Independent check: fetch the GIBS tile directly from NASA, compute the pixel for (lon,lat) with the
// published EPSG:4326 tile-matrix formula, and compare with the dashboard's rendered canvas pixel.
async function compareWithDirectGibs(page, product, day, level, points) {
  return page.evaluate(async ({ product, day, level, points, PAD }) => {
    const canvas = document.getElementById('satCanvas');
    const ds = canvas.dataset;
    const [west, south, east, north] = ds.viewBounds.split(',').map(Number);
    const plotW = canvas.width - PAD.left - PAD.right;
    const dpp = (east - west) / plotW;
    // GIBS EPSG:4326: level 0 = 0.5625 deg/px, halves per level, 512 px tiles, origin (-180, 90).
    const degPerPx = 0.5625 / Math.pow(2, level);
    const span = degPerPx * 512;
    const ctx = canvas.getContext('2d');
    const off = document.createElement('canvas'); off.width = 512; off.height = 512;
    const octx = off.getContext('2d');
    const cache = {};
    const out = [];
    for (const [lon, lat] of points) {
      const col = Math.floor((lon + 180) / span), row = Math.floor((90 - lat) / span);
      const key = `${row}/${col}`;
      if (!cache[key]) {
        const url = `https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/${product}/default/${day}/250m/${level}/${row}/${col}.jpeg`;
        const res = await fetch(url);
        if (!res.ok) { out.push({ lon, lat, error: `direct GIBS HTTP ${res.status}` }); continue; }
        cache[key] = await createImageBitmap(await res.blob());
      }
      octx.drawImage(cache[key], 0, 0);
      const tx = Math.floor(((lon + 180) - col * span) / degPerPx);
      const ty = Math.floor(((90 - lat) - row * span) / degPerPx);
      const avg = (c, x0, y0, r) => {
        const d = c.getImageData(Math.round(x0) - r, Math.round(y0) - r, 2 * r + 1, 2 * r + 1).data;
        let a = [0, 0, 0]; for (let i = 0; i < d.length; i += 4) { a[0] += d[i]; a[1] += d[i + 1]; a[2] += d[i + 2]; }
        const n = d.length / 4; return a.map(v => Math.round(v / n));
      };
      const ref = avg(octx, tx, ty, 2);
      const cx = PAD.left + (lon - west) / dpp, cy = PAD.top + (north - lat) / dpp;
      const scale = degPerPx / dpp; // displayed px per source px
      const got = avg(ctx, cx, cy, Math.max(1, Math.round(2 * scale)));
      const diff = Math.round((Math.abs(ref[0] - got[0]) + Math.abs(ref[1] - got[1]) + Math.abs(ref[2] - got[2])) / 3);
      out.push({ lon, lat, tile: key, ref, got, diff });
    }
    return out;
  }, { product, day, level, points, PAD });
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch({ executablePath: EXE, headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1250 } });
  const consoleErrors = [];
  page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', e => consoleErrors.push(`pageerror: ${e.message}`));
  const tileRequests = [];
  page.on('response', r => { if (r.url().includes('/api/satellite/imagery/tiles/')) tileRequests.push({ url: r.url(), status: r.status(), cache: r.headers()['x-imagery-cache'] }); });

  await page.goto(UI, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.getElementById('apiStatusPill').textContent.includes('ONLINE'), null, { timeout: 30000 });
  log('backend detected', true, await page.textContent('#apiStatusPill'));
  await page.waitForFunction(() => document.getElementById('imgProductSelect').options.length > 1, null, { timeout: 90000 });

  await page.click('#btnViewSat');
  let d1 = await waitTiles(page, 'initial');
  await page.screenshot({ path: path.join(OUT, '01_initial_noaa20_truecolor.png') });
  log('imagery tiles load (initial)', +d1.tilesOk === +d1.tilesTotal && +d1.tilesOk > 0, { product: d1.imageryProduct, date: d1.imageryDate, tiles: `${d1.tilesOk}/${d1.tilesTotal}`, level: d1.tileLevel, viewBounds: d1.viewBounds, validPixelFraction: d1.validPixelFraction, meanRgb: d1.meanRgb });
  log('rendered pixels are real imagery (not blank)', +d1.validPixelFraction > 0.5, { validPixelFraction: d1.validPixelFraction, meanRgb: d1.meanRgb });
  const [w, s, e, n] = d1.viewBounds.split(',').map(Number);
  log('map shows Nilgiris region', w < 76.45 && e > 76.95 && s < 11.15 && n > 11.55 && (e - w) < 1.0, { viewBounds: d1.viewBounds });
  log('tile requests are for selected product/date', tileRequests.length > 0 && tileRequests.every(t => t.url.includes(`/${d1.imageryProduct}/${d1.imageryDate}/`) && t.status === 200), tileRequests.slice(0, 4));

  // Alignment vs. independent direct GIBS fetch
  const pts = [[76.60, 11.40], [76.70, 11.25], [76.85, 11.45], [76.52, 11.20], [76.90, 11.30], [76.75, 11.50]];
  const cmp1 = await compareWithDirectGibs(page, d1.imageryProduct, d1.imageryDate, +d1.tileLevel, pts);
  const diffs1 = cmp1.map(c => c.diff).filter(x => x != null).sort((a, b) => a - b);
  log('imagery geographically aligned with direct NASA GIBS pixels', diffs1.length === pts.length && diffs1[Math.floor(diffs1.length / 2)] <= 12, cmp1);

  // Negative control: same comparison with a deliberately shifted location must disagree more.
  const shifted = pts.map(([lo, la]) => [lo + 0.05, la - 0.05]);
  const cmpShift = await compareWithDirectGibs(page, d1.imageryProduct, d1.imageryDate, +d1.tileLevel, shifted.map(p => p));
  // compare reference at shifted spot vs rendered at original spot by swapping: compute manually
  const refShift = cmpShift.map(c => c.ref);
  const gotOrig = cmp1.map(c => c.got);
  const ctrlDiffs = refShift.map((r, i) => Math.round((Math.abs(r[0] - gotOrig[i][0]) + Math.abs(r[1] - gotOrig[i][1]) + Math.abs(r[2] - gotOrig[i][2])) / 3)).sort((a, b) => a - b);
  log('negative control: ~5 km offset gives larger pixel difference', ctrlDiffs[Math.floor(ctrlDiffs.length / 2)] > diffs1[Math.floor(diffs1.length / 2)], { alignedMedian: diffs1[Math.floor(diffs1.length / 2)], offsetMedian: ctrlDiffs[Math.floor(ctrlDiffs.length / 2)] });

  // Date change
  const before = tileRequests.length;
  await page.click('#btnImgPrev');
  await page.waitForFunction((dd) => document.getElementById('satCanvas').dataset.imageryDate !== dd, d1.imageryDate);
  const d2 = await waitTiles(page, 'prev date');
  await page.screenshot({ path: path.join(OUT, '02_previous_date.png') });
  const newReqs = tileRequests.slice(before);
  const cmp2 = await compareWithDirectGibs(page, d2.imageryProduct, d2.imageryDate, +d2.tileLevel, pts);
  const med2 = cmp2.map(c => c.diff).sort((a, b) => a - b)[3];
  log('changing date changes imagery', d2.imageryDate !== d1.imageryDate && newReqs.length > 0 && newReqs.every(t => t.url.includes(`/${d2.imageryDate}/`)) && d2.meanRgb !== d1.meanRgb && med2 <= 12,
    { from: d1.imageryDate, to: d2.imageryDate, meanRgb: [d1.meanRgb, d2.meanRgb], newTileRequests: newReqs.length, directGibsMedianDiff: med2 });

  // Product change
  const before2 = tileRequests.length;
  await page.selectOption('#imgProductSelect', 'MODIS_Aqua_CorrectedReflectance_Bands721');
  await page.waitForFunction(() => document.getElementById('satCanvas').dataset.imageryProduct === 'MODIS_Aqua_CorrectedReflectance_Bands721');
  const d3 = await waitTiles(page, 'product');
  await page.screenshot({ path: path.join(OUT, '03_aqua_modis_bands721.png') });
  const reqs3 = tileRequests.slice(before2);
  const cmp3 = await compareWithDirectGibs(page, d3.imageryProduct, d3.imageryDate, +d3.tileLevel, pts);
  const med3 = cmp3.map(c => c.diff).sort((a, b) => a - b)[3];
  log('changing product changes imagery source', reqs3.length > 0 && reqs3.every(t => t.url.includes('/MODIS_Aqua_CorrectedReflectance_Bands721/')) && d3.meanRgb !== d2.meanRgb && med3 <= 12,
    { product: d3.imageryProduct, date: d3.imageryDate, meanRgb: d3.meanRgb, newTileRequests: reqs3.length, directGibsMedianDiff: med3 });
  log('imagery metadata shown', true, await page.textContent('#imageryMeta'));

  // Unavailable date for a product whose data ended (Terra ends 2026-12-02 per capabilities)
  await page.selectOption('#imgProductSelect', 'MODIS_Terra_CorrectedReflectance_TrueColor');
  await page.waitForFunction(() => document.getElementById('satCanvas').dataset.imageryProduct === 'MODIS_Terra_CorrectedReflectance_TrueColor');
  const d4 = await waitTiles(page, 'terra');
  const terraMeta = await page.textContent('#imageryMeta');
  await page.fill('#imgDateInput', '2026-12-10'); // fill() fires input+change
  await page.waitForTimeout(300);
  const d4b = await page.evaluate(() => ({ ...document.getElementById('satCanvas').dataset }));
  const meta4 = await page.textContent('#imageryMeta');
  await page.screenshot({ path: path.join(OUT, '04_unavailable_date_rejected.png') });
  log('unavailable date rejected with message, imagery not silently swapped', d4b.imageryDate === d4.imageryDate && meta4.includes('No Terra MODIS True Color imagery for 2026-12-10'),
    { terraDateShown: d4.imageryDate, attempted: '2026-12-10', metaAfterProductSwitch: terraMeta.slice(0, 160), message: meta4.slice(0, 200) });
  log('imagery pill does not claim live', !(await page.textContent('#imageryPill')).includes('LIVE'), await page.textContent('#imageryPill'));

  // Back to NOAA-20 latest, hotspots
  await page.selectOption('#imgProductSelect', 'VIIRS_NOAA20_CorrectedReflectance_TrueColor');
  await page.click('#btnImgLatest');
  await waitTiles(page, 'noaa20 latest');
  // select first detection from list -> map centres on it
  const firstId = await page.getAttribute('.sat-obs-item', 'data-obs-id');
  const backend = await page.evaluate(async ({ id, api }) => {
    const r = await fetch(`${api}/api/satellite/observations?limit=2000`);
    return (await r.json()).observations.find(o => o.observation_id === id);
  }, { id: firstId, api: API });
  await page.click('.sat-obs-item');
  const d5 = await waitTiles(page, 'hotspot view');
  // Click exactly where the backend coordinates project, using the view bounds the page reports.
  const geom = await page.evaluate(() => {
    const c = document.getElementById('satCanvas'); const r = c.getBoundingClientRect();
    return { bounds: c.dataset.viewBounds.split(',').map(Number), w: c.width, h: c.height, rect: { x: r.x, y: r.y, w: r.width, h: r.height } };
  });
  const [bw, bs, be, bn] = geom.bounds;
  const dppx = (be - bw) / (geom.w - PAD.left - PAD.right);
  const cxp = PAD.left + (backend.longitude - bw) / dppx, cyp = PAD.top + (bn - backend.latitude) / dppx;
  // deselect first, then click at projected position
  await page.mouse.click(geom.rect.x + 5, geom.rect.y + 5);
  await page.mouse.click(geom.rect.x + cxp * geom.rect.w / geom.w, geom.rect.y + cyp * geom.rect.h / geom.h);
  await page.waitForTimeout(200);
  const inspect = await page.textContent('#inspectBody');
  await page.screenshot({ path: path.join(OUT, '05_firms_hotspot_selected.png') });
  log('FIRMS hotspot renders at its backend lat/lon and details match backend record',
    +d5.hotspotsDrawn > 0 && inspect.includes(backend.observation_id) && inspect.includes(Number(backend.latitude).toFixed(5)) && inspect.includes(Number(backend.longitude).toFixed(5)) && inspect.includes(backend.acq_timestamp_utc),
    { obs: { id: backend.observation_id, lat: backend.latitude, lon: backend.longitude, t: backend.acq_timestamp_utc, frp: backend.frp, conf: backend.confidence, sat: backend.satellite }, hotspotsDrawn: d5.hotspotsDrawn, clickedCanvasPx: [Math.round(cxp), Math.round(cyp)] });

  // Zoom in on the hotspot: tiles at finer level, alignment still holds
  for (let i = 0; i < 3; i++) await page.click('#btnMapZoomIn');
  const d6 = await waitTiles(page, 'zoomed');
  await page.screenshot({ path: path.join(OUT, '06_zoomed_hotspot_footprint.png') });
  const [zw, zs, ze, zn] = d6.viewBounds.split(',').map(Number);
  const zpts = [[zw + (ze - zw) * 0.3, zs + (zn - zs) * 0.3], [zw + (ze - zw) * 0.7, zs + (zn - zs) * 0.6], [zw + (ze - zw) * 0.4, zs + (zn - zs) * 0.8], [zw + (ze - zw) * 0.8, zs + (zn - zs) * 0.2], [zw + (ze - zw) * 0.2, zs + (zn - zs) * 0.7]];
  const cmp6 = await compareWithDirectGibs(page, d6.imageryProduct, d6.imageryDate, +d6.tileLevel, zpts);
  const med6 = cmp6.map(c => c.diff).sort((a, b) => a - b)[2];
  log('alignment holds after zoom', med6 <= 14, { level: d6.tileLevel, viewBounds: d6.viewBounds, medianDiff: med6, diffs: cmp6.map(c => c.diff) });

  // Drag pan
  const box = await page.locator('#satCanvas').boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down(); await page.mouse.move(box.x + box.width / 2 + 150, box.y + box.height / 2 + 60, { steps: 6 }); await page.mouse.up();
  const d7 = await waitTiles(page, 'panned');
  log('drag pans the map', d7.viewBounds !== d6.viewBounds, { before: d6.viewBounds, after: d7.viewBounds });

  // Empty state: a date on which no stored detection was acquired + "imagery date only" filter
  await page.click('#btnMapReset');
  const storedDates = await page.evaluate(async (api) => {
    const r = await fetch(`${api}/api/satellite/observations?limit=2000`);
    return [...new Set((await r.json()).observations.map(o => o.acq_date))];
  }, API);
  await page.fill('#imgDateInput', EMPTY_DATE);
  await page.check('#chkMatchDate');
  const d8 = await waitTiles(page, 'empty date');
  const listText = (await page.textContent('#satObsList')).trim();
  await page.screenshot({ path: path.join(OUT, '07_no_detections_on_date_honest.png') });
  log('empty hotspot state shown honestly', d8.imageryDate === EMPTY_DATE && !storedDates.includes(EMPTY_DATE) && +d8.hotspotsDrawn === 0 && listText.includes(`No stored detections acquired on ${EMPTY_DATE}`),
    { storedDetectionDates: storedDates, imageryDate: d8.imageryDate, hotspotsDrawn: d8.hotspotsDrawn, list: listText.slice(0, 120) });
  await page.uncheck('#chkMatchDate');

  // Failure handling: intercept tile requests and make them fail (frontend error-path test, not live evidence)
  await page.route('**/api/satellite/imagery/tiles/**', route => route.fulfill({ status: 504, contentType: 'application/json', body: JSON.stringify({ detail: 'GIBS tile request timed out after 20.0s.', code: 'tile_timeout' }) }));
  await page.fill('#imgDateInput', FAIL_DATE); // a date not yet in the browser tile cache
  await page.waitForFunction((fd) => { const d = document.getElementById('satCanvas').dataset; return d.imageryDate === fd && +d.tilesError > 0 && +d.tilesLoading === 0; }, FAIL_DATE, { timeout: 30000 });
  const failMeta = await page.textContent('#imageryMeta');
  const failPill = await page.textContent('#imageryPill');
  await page.screenshot({ path: path.join(OUT, '08_injected_tile_failure.png') });
  log('tile failure displayed (injected 504)', failPill.includes('NO TILES') && failMeta.includes('failed'), { pill: failPill, meta: failMeta.slice(0, 200) });
  await page.unroute('**/api/satellite/imagery/tiles/**');

  // Existing dashboard: sim grid still works
  await page.click('#btnViewSim');
  const simVisible = await page.isVisible('#gridCanvas');
  const tl0 = await page.textContent('#timelineLabel');
  await page.click('#btnStep');
  await page.waitForTimeout(1500);
  const tl1 = await page.textContent('#timelineLabel');
  await page.screenshot({ path: path.join(OUT, '09_sim_grid_still_works.png') });
  log('sim grid view + Step control still operate', simVisible && tl0 !== tl1, { before: tl0, after: tl1 });

  const realErrors = consoleErrors.filter(e => !e.includes('504'));
  log('no unexpected console errors', realErrors.length === 0, realErrors.slice(0, 5));

  fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify({ results, tileRequestsSample: tileRequests.slice(0, 10) }, null, 2));
  await browser.close();
  const failed = results.filter(r => !r.pass).length;
  console.log(`\n${results.length - failed}/${results.length} checks passed`);
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });

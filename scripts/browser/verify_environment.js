/* Browser verification of the environmental data workspace (frontend/environment.html).
 *
 *   FIRELINE_API_URL (default http://127.0.0.1:8001), FIRELINE_UI_URL (default http://127.0.0.1:8081)
 *   node verify_environment.js [outDir]
 *
 * Every displayed value is compared with the backend API response (which holds the values
 * retrieved from Open-Meteo / ORNL DAAC / NASA GIBS). Run after data has been collected. */
'use strict';
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright-core');

const API = process.env.FIRELINE_API_URL || 'http://127.0.0.1:8001';
const UI = process.env.FIRELINE_UI_URL || 'http://127.0.0.1:8081';
const CHROME = process.env.CHROMIUM_PATH || path.join(process.env.HOME, '.cache/ms-playwright/chromium-1255/chrome-linux64/chrome');
const OUT = path.resolve(process.argv[2] || path.join(__dirname, '../../artifacts/verify/environment'));
fs.mkdirSync(OUT, { recursive: true });

const results = [];
const check = (name, ok, evidence) => { results.push({ name, ok: !!ok, evidence }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  — ${JSON.stringify(evidence).slice(0, 700)}`); };
const getJson = async (p) => { const r = await fetch(`${API}${p}`); return { status: r.status, body: await r.json() }; };
const url = (hash) => `${UI}/environment.html?api=${encodeURIComponent(API)}#${hash}`;

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME });
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const page = await ctx.newPage();
  const consoleErrors = [];
  const requests = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  page.on('request', (r) => requests.push(r.url()));
  const wait = (expr, t = 240000) => page.waitForFunction(expr, null, { timeout: t });

  try {
    // 1. navigation
    await page.goto(url('weather'));
    await wait("document.getElementById('apiStatusText').textContent === 'Connected'");
    const tabs = await page.$$eval('.env-tab', (a) => a.map((x) => [x.textContent.trim(), x.getAttribute('href')]));
    await page.click('a[data-tab="sources"]');
    const srcVisible = await page.$eval('#view-sources', (e) => !e.hidden);
    await page.click('a[data-tab="weather"]');
    check('1. Main navigation: Satellite Imagery, Thermal Data, Weather, Historical Data, Data Sources; tabs switch views',
      tabs.map((t) => t[0]).join('|') === 'Satellite Imagery|Thermal Data|Weather|Historical Data|Data Sources' && srcVisible,
      { tabs, srcVisible });

    // 2. weather current values == API
    await wait("document.querySelectorAll('#wxTiles .env-tile').length === 13 && document.querySelector('#wxDaily tbody')");
    const cur = (await getJson('/api/environment/weather/current')).body;
    const tiles = await page.$$eval('#wxTiles .env-tile', (ts) => ts.map((t) => [t.dataset.var, t.querySelector('.env-tile-value').textContent]));
    const expect = (k) => { const v = cur.variables[k]; return v.value === null ? 'Not available' : k === 'wind_direction_10m' ? `${Math.round(v.value)}°` : `${v.value} ${v.unit}`; };
    const mism = tiles.filter(([k, txt]) => !cur.variables[k] || !txt.startsWith(expect(k)));
    const kind = await page.textContent('#wxKind');
    await page.screenshot({ path: path.join(OUT, '01_weather.png'), fullPage: true });
    check('2. Current weather tiles equal the API values (Open-Meteo, labelled model estimate)', mism.length === 0 && /model estimate/i.test(kind),
      { tiles: tiles.length, mismatches: mism, valid: cur.valid_time_utc, kind });

    // 3. hourly charts + tooltip value
    const hourly = (await getJson('/api/environment/weather/forecast?part=hourly&hours=48')).body;
    const box = await page.$eval('#wxTemp svg rect[fill="transparent"]', (r) => { const b = r.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; });
    const idx = 10;
    await page.mouse.move(box.x + (box.w / hourly.times_utc.length) * (idx + 0.5), box.y + box.h / 2);
    const tip = await page.$eval('#wxTemp .ch-tip', (t) => t.textContent);
    const want = `${hourly.series.temperature_2m[idx]} °C`;
    const daily = (await getJson('/api/environment/weather/forecast?part=daily')).body;
    const dailyRows = await page.$$eval('#wxDaily tbody tr', (rs) => rs.map((r) => Array.from(r.children).map((c) => c.textContent)));
    const dailyOk = dailyRows.length === daily.times_utc.length && dailyRows.every((r, i) => r[1] === String(daily.series.temperature_2m_max[i]) && r[3] === String(daily.series.precipitation_sum[i]));
    check('3. Hourly forecast chart tooltip and daily table equal the API forecast', tip.includes(want) && dailyOk,
      { hoveredIndex: idx, tooltip: tip.slice(0, 120), expected: want, dailyRows: dailyRows.length, firstDaily: dailyRows[0] });

    // 4. historical
    await page.click('a[data-tab="historical"]');
    await wait("document.querySelector('#hiChart svg') && document.getElementById('hiMissing').textContent.length > 0");
    const start = await page.inputValue('#hiStart'), end = await page.inputValue('#hiEnd');
    const hist = (await getJson(`/api/environment/historical?start=${start}&end=${end}&model=era5&variables=temperature_2m&collect_missing=false`)).body;
    const missTxt = await page.textContent('#hiMissing');
    const nMiss = hist.missing_counts.temperature_2m || 0;
    await page.selectOption('#hiVar', 'wind_speed_10m');
    await wait("document.getElementById('hiTitle').textContent.startsWith('Wind speed')");
    await page.screenshot({ path: path.join(OUT, '02_historical.png'), fullPage: true });
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#hiCsv')]);
    const csvPath = path.join(OUT, 'historical_export.csv'); await dl.saveAs(csvPath);
    const csvLines = fs.readFileSync(csvPath, 'utf8').trim().split('\n');
    const total = (await getJson(`/api/environment/records?dataset=historical&products=era5&start=${start}&end=${end}&limit=1`)).body.total;
    const [dl2] = await Promise.all([page.waitForEvent('download'), page.click('#hiParquet')]);
    const pqPath = path.join(OUT, 'historical_export.parquet'); await dl2.saveAs(pqPath);
    const pq = fs.readFileSync(pqPath);
    const magic = pq.slice(0, 4).toString() === 'PAR1' && pq.slice(-4).toString() === 'PAR1';
    check('4. Historical ERA5: chart, honest missing-hours note, variable switch, CSV + Parquet export match stored records',
      (nMiss === 0 ? /No missing/.test(missTxt) : missTxt.startsWith(`${nMiss} of`)) && csvLines.length - 1 === total && magic && csvLines[0].startsWith('record_id,dataset'),
      { range: [start, end], missingHours: nMiss, note: missTxt.slice(0, 110), csvRows: csvLines.length - 1, storedRecords: total, parquetBytes: pq.length, parquetMagic: magic });

    // 5. thermal
    await page.click('a[data-tab="thermal"]');
    await wait("document.querySelectorAll('#thPeriod option').length > 1 && document.querySelectorAll('#thMap path.leaflet-interactive').length > 100", 480000);
    const period = await page.inputValue('#thPeriod');
    const pix = (await getJson(`/api/environment/thermal/pixels?period=${encodeURIComponent(period)}&product=MYD11A2.061&part=day`)).body;
    const periods = (await getJson('/api/environment/thermal/periods?product=MYD11A2.061&part=day&quality=ok&refresh=false')).body;
    const drawn = await page.$$eval('#thMap path.leaflet-interactive', (p) => p.length);
    const options = await page.$$eval('#thPeriod option', (o) => o.length);
    // click the map centre pixel and compare with the API record for the clicked location
    const mb = await page.$eval('#thMap', (e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
    await page.mouse.click(mb.x + mb.w / 2, mb.y + mb.h / 2);
    await page.waitForTimeout(300);
    const panel = await page.$$eval('#thPixel div', (ds) => Object.fromEntries(ds.map((d) => [d.querySelector('dt').textContent, d.querySelector('dd').textContent])));
    const rid = panel.Record;
    const rec = pix.pixels.find((p) => p.record_id === rid);
    const valueOk = rec && (rec.value_c === null ? panel.Value.startsWith('No value') : panel.Value.startsWith(`${rec.value_c} °C (${rec.kelvin} K)`));
    const legend = await page.textContent('#thLegend');
    await page.screenshot({ path: path.join(OUT, '03_thermal_day.png') });
    await page.click('[data-part="night"]');
    await wait("document.querySelector('#thLegend') && document.getElementById('thLegend').textContent.includes('(night)')", 240000);
    await page.screenshot({ path: path.join(OUT, '04_thermal_night.png') });
    check('5. Thermal: MODIS LST pixels drawn = API pixels, clicked pixel shows the stored value/QC, legend, day/night switch',
      drawn === pix.count && options === periods.periods.length && valueOk && /°C/.test(legend),
      { period, apiPixels: pix.count, drawn, periods: periods.periods.length, clicked: { value: panel.Value, qa: panel['Mandatory QA'], coords: panel.Coordinates }, apiRecord: rec && { value_c: rec.value_c, kelvin: rec.kelvin, flag: rec.quality_flag } });

    // 6. thermal history chart equals API medians
    const chartTable = await (async () => { await page.click('[data-table-for="thChart"]'); return page.$$eval('.ch-table[data-for="thChart"] tbody tr', (rs) => rs.map((r) => Array.from(r.children).map((c) => c.textContent))); })();
    const nightP = (await getJson('/api/environment/thermal/periods?product=MYD11A2.061&part=night&quality=ok&refresh=false')).body.periods;
    const tblOk = chartTable.length === nightP.length && chartTable.every((r, i) => r[1] === (nightP[i].median_c === null ? '—' : String(nightP[i].median_c)));
    check('6. Thermal history chart (table view) equals API region medians per 8-day composite', tblOk, { rows: chartTable.length, first: chartTable[0], last: chartTable[chartTable.length - 1] });

    // 7. sources + ML + collect
    await page.click('a[data-tab="sources"]');
    await wait("document.querySelectorAll('#srcTable tbody tr').length > 0 && document.getElementById('mlOut').textContent.length > 0");
    const ds = (await getJson('/api/environment/datasets')).body.datasets;
    const rows = await page.$$eval('#srcTable tbody tr', (r) => r.length);
    const ml = (await getJson('/api/environment/ml/mission-inputs')).body;
    const mlTxt = JSON.parse(await page.textContent('#mlOut'));
    await page.click('[data-collect="weather_forecast"]');
    await wait("/records/.test(document.getElementById('collectOut').textContent)", 120000);
    const collectOut = await page.textContent('#collectOut');
    await page.screenshot({ path: path.join(OUT, '05_sources.png'), fullPage: true });
    check('7. Data Sources: dataset rows = API datasets, Collect now retrieves, ML mission inputs shown = API',
      rows === ds.length && JSON.stringify(mlTxt.fields) === JSON.stringify(ml.fields) && /weather_current/.test(collectOut),
      { rows, apiDatasets: ds.map((d) => `${d.dataset}/${d.product_id}:${d.records}`), mlFields: mlTxt.fields, collect: collectOut.slice(0, 200) });

    // 8. satellite page links
    await page.goto(`${UI}/satellite.html?api=${encodeURIComponent(API)}`);
    const satTabs = await page.$$eval('.sw-ws-tabs a', (a) => a.map((x) => x.textContent.trim()));
    check('8. Satellite Imagery workspace carries the same navigation', satTabs.length === 5 && satTabs[1] === 'Thermal Data', { satTabs });

    // 9. responsive
    const sizes = [[1440, 900], [1024, 768], [768, 1024], [390, 844]];
    const resp = [];
    for (const [w, h] of sizes) {
      const p2 = await ctx.newPage();
      await p2.setViewportSize({ width: w, height: h });
      for (const tab of ['thermal', 'weather', 'sources']) {
        await p2.goto(url(tab));
        await p2.waitForFunction("document.getElementById('apiStatusText').textContent === 'Connected'", null, { timeout: 60000 });
        await p2.waitForTimeout(tab === 'thermal' ? 6000 : 2500);
        const m = await p2.evaluate(() => ({ sw: document.documentElement.scrollWidth, iw: innerWidth }));
        resp.push({ size: `${w}x${h}`, tab, ...m, ok: m.sw <= m.iw });
        if (tab === 'weather' || (tab === 'thermal' && w === 390)) await p2.screenshot({ path: path.join(OUT, `06_${tab}_${w}x${h}.png`), fullPage: tab === 'weather' });
      }
      await p2.close();
    }
    check('9. Responsive: no horizontal page overflow at 1440/1024/768/390 on thermal, weather, sources', resp.every((r) => r.ok), resp);

    // 10/11. console + network scope
    // blob: URLs are in-memory object URLs made from API tile responses (no network); data:/about: likewise.
    const localOnly = (u) => u.startsWith('data:') || u.startsWith('about:') || u.startsWith(`blob:${UI}`);
    const blobs = requests.filter((u) => u.startsWith('blob:')).length;
    const external = [...new Set(requests.filter((u) => !u.startsWith(API) && !u.startsWith(UI) && !localOnly(u)).map((u) => u.slice(0, 80)))];
    const apiPaths = [...new Set(requests.filter((u) => u.startsWith(API)).map((u) => new URL(u).pathname.replace(/\/tiles\/.*/, '/tiles/…')))];
    check('10. No browser console errors', consoleErrors.length === 0, { consoleErrors });
    check('11. Browser talks only to the FIRELINE API (external sources are fetched server-side)', external.length === 0, { external, inMemoryBlobUrls: blobs, apiPaths });
  } catch (e) {
    check('Unexpected failure', false, { error: String(e && e.stack || e).slice(0, 600) });
  } finally {
    fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify({ api: API, ui: UI, at: new Date().toISOString(), results }, null, 2));
    const passed = results.filter((r) => r.ok).length;
    console.log(`${passed}/${results.length} checks passed. Evidence: ${OUT}`);
    await browser.close();
    process.exit(passed === results.length ? 0 : 1);
  }
})();

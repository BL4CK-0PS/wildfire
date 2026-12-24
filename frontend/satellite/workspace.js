/* THE FIRELINE — Satellite Monitoring workspace (NASA GIBS imagery only).
 *
 * Independent of fire detection and simulation: this page only talks to /api/health and
 * /api/satellite/imagery/*. Every product, date, resolution and status shown comes from the
 * backend's live GIBS capabilities, measured coverage, tile responses or connectivity probe.
 */
(function () {
  'use strict';
  const { GIBS_CRS, GibsLayer, measureRendered } = window.FirelineGibs;

  const DAY_MS = 86400000;
  const STRIP_DAYS = 30;
  const CONNECTIVITY_POLL_MS = 5 * 60 * 1000;
  const CATALOG_RETRY_MS = 30 * 1000;
  const NOT_AVAILABLE = 'Not available';

  // ------------------------------------------------------------------ state
  const S = {
    api: null,
    catalog: null,
    catalogError: null,
    catalogLoading: false,
    products: new Map(),
    productId: null,
    date: null,
    meta: null, // /metadata response for productId+date
    coverage: new Map(), // productId -> {byDate: Map(date -> rec), start, loading, error, promise}
    compare: { on: false, productId: null, date: null, swipe: 0.5 },
    conn: null,
    connError: null,
    baseStats: null,
    cmpStats: null,
    lastOk: null,
    pixels: null,
    notice: null,
    layersOn: { base: true, region: true, grid: false },
    legends: new Map(), // productId -> {loading, error, data, byRgb}
    temp: null, // region temperature statistics from drawn pixels
    opacity: 1,
  };
  window.__sat = { state: S };

  const $ = (id) => document.getElementById(id);
  const el = {
    navStatus: $('navStatus'), navStatusText: $('navStatusText'), navLastText: $('navLastText'),
    productList: $('productList'), productListMsg: $('productListMsg'),
    dateInput: $('dateInput'), btnPrevDate: $('btnPrevDate'), btnNextDate: $('btnNextDate'), btnLatestDate: $('btnLatestDate'),
    dateStrip: $('dateStrip'), dateStripLegend: $('dateStripLegend'), dateNotice: $('dateNotice'), btnScanOlder: $('btnScanOlder'),
    chkBase: $('chkBase'), rngOpacity: $('rngOpacity'), outOpacity: $('outOpacity'), chkRegion: $('chkRegion'), chkGrid: $('chkGrid'),
    chkCompare: $('chkCompare'), compareControls: $('compareControls'), cmpProduct: $('cmpProduct'), cmpDate: $('cmpDate'),
    mapWrap: $('mapWrap'), map: $('map'), mapProgress: $('mapProgress'), mapBanner: $('mapBanner'),
    chipProduct: $('chipProduct'), chipDate: $('chipDate'), chipRes: $('chipRes'), chipFlag: $('chipFlag'),
    coordText: $('coordText'), zoomText: $('zoomText'), valueText: $('valueText'),
    mapLegend: $('mapLegend'), legendTitle: $('legendTitle'), legendBar: $('legendBar'), legendTicks: $('legendTicks'), legendNote: $('legendNote'),
    stTempRow: $('stTempRow'), stTemp: $('stTemp'),
    divider: $('swipeDivider'), swipeLeftLabel: $('swipeLeftLabel'), swipeRightLabel: $('swipeRightLabel'),
    mapMessage: $('mapMessage'), mapMessageTitle: $('mapMessageTitle'), mapMessageText: $('mapMessageText'), btnRetry: $('btnRetry'),
    stService: $('stService'), stServiceText: $('stServiceText'), stMetadata: $('stMetadata'), stMetadataText: $('stMetadataText'),
    stProduct: $('stProduct'), stProductText: $('stProductText'), stTiles: $('stTiles'), stTilesText: $('stTilesText'),
    stLast: $('stLast'), stCache: $('stCache'), stPixels: $('stPixels'), btnCheckNow: $('btnCheckNow'),
  };

  // ------------------------------------------------------------------ utils
  const pad2 = (n) => String(n).padStart(2, '0');
  const isoDay = (d) => `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
  const parseDay = (s) => new Date(`${s}T00:00:00Z`);
  const addDays = (s, n) => isoDay(new Date(parseDay(s).getTime() + n * DAY_MS));
  const daysBetween = (a, b) => Math.round((parseDay(b) - parseDay(a)) / DAY_MS);
  const fmtTimeUtc = (d) => `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())} UTC`;
  const fmtIsoUtc = (iso) => {
    if (!iso) return NOT_AVAILABLE;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? NOT_AVAILABLE : `${isoDay(d)} ${fmtTimeUtc(d)}`;
  };
  const fmtLat = (v) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? 'N' : 'S'}`;
  const fmtLon = (v) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? 'E' : 'W'}`;
  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const setText = (node, text) => { if (node) node.textContent = (text === null || text === undefined || text === '') ? NOT_AVAILABLE : String(text); };
  const relTime = (d) => {
    const s = Math.round((Date.now() - d.getTime()) / 1000);
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    return `${Math.floor(s / 3600)} h ago`;
  };

  async function fetchJson(path, { timeoutMs = 20000 } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const resp = await fetch(`${S.api}${FirelinePlace.url(path)}`, { signal: ctrl.signal, headers: { Accept: 'application/json' } });
      let body = null;
      try { body = await resp.json(); } catch (_) { body = null; }
      if (!resp.ok) {
        const err = new Error((body && body.detail) || `HTTP ${resp.status}`);
        err.status = resp.status; err.code = body && body.code;
        throw err;
      }
      return body;
    } catch (e) {
      if (e.name === 'AbortError') { const err = new Error('Request timed out'); err.code = 'timeout'; throw err; }
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }

  async function detectApi() {
    let candidates = location.port === '8080'
      ? ['http://127.0.0.1:8000', 'http://localhost:8000', '']
      : ['', 'http://127.0.0.1:8000', 'http://localhost:8000'];
    const override = new URLSearchParams(location.search).get('api');
    if (override && /^https?:\/\/[^\s/]+(:\d+)?\/?$/.test(override)) candidates = [override.replace(/\/$/, '')];
    for (const base of candidates) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 3000);
      try {
        const r = await fetch(`${base}/api/health`, { signal: ctrl.signal });
        if (r.ok) {
          const j = await r.json();
          if (j && j.status === 'ok') return base;
        }
      } catch (_) { /* try next */ } finally { clearTimeout(timer); }
    }
    return null;
  }

  // Date availability from GIBS Time dimension ranges (start/end/period_days).
  function productHasDate(p, day) {
    if (!p || !p.date_ranges || !day) return false;
    const t = parseDay(day).getTime();
    return p.date_ranges.some((r) => {
      const s = parseDay(r.start).getTime();
      const e = parseDay(r.end).getTime();
      if (t < s || t > e) return false;
      const period = r.period_days || 1;
      return Math.round((t - s) / DAY_MS) % period === 0;
    });
  }
  const isAcquisition = (p) => p && p.coverage === 'acquisition';
  // Products whose pixels can be blank for a date (30 m passes, thermal): dates are chosen from
  // the backend's measured coverage of the monitoring region.
  const isMeasured = (p) => p && p.coverage !== 'daily';
  const isThermal = (p) => p && p.composite === 'thermal';
  const noDataPhrase = (p, day) => (isAcquisition(p)
    ? `${p.platform} did not image the monitoring region on ${day}`
    : `${p.name} has no values over the monitoring region on ${day}`);
  const coverageOf = (pid, day) => {
    const c = S.coverage.get(pid);
    const rec = c && c.byDate.get(day);
    return rec || null;
  };
  // A date is selectable when GIBS advertises it, and for acquisition products when the
  // measured coverage of the region is > 0.
  function dateSelectable(pid, day) {
    const p = S.products.get(pid);
    if (!productHasDate(p, day)) return false;
    if (!isMeasured(p)) return true;
    const rec = coverageOf(pid, day);
    return !!(rec && rec.status === 'ok' && rec.coverage_fraction > 0);
  }

  // ------------------------------------------------------------------ map
  const map = L.map(el.map, {
    crs: GIBS_CRS,
    zoomControl: false,
    attributionControl: false,
    minZoom: 2,
    maxZoom: 11,
    zoomSnap: 0.25,
    zoomDelta: 0.5,
    wheelPxPerZoomLevel: 90,
    maxBounds: [[-90, -180], [90, 180]],
    maxBoundsViscosity: 1.0,
    keyboard: true,
  });
  window.__sat.map = map;
  L.control.scale({ imperial: false, position: 'bottomleft', maxWidth: 140 }).addTo(map);
  const attribution = L.control.attribution({ position: 'bottomright', prefix: '<a href="https://leafletjs.com" target="_blank" rel="noopener noreferrer">Leaflet</a>' }).addTo(map);
  map.createPane('comparePane').style.zIndex = 250;
  map.createPane('overlayLines').style.zIndex = 420;
  map.setView([11.35, 76.70], 9); // replaced by the backend's region once known

  let region = null; // {west,south,east,north}
  let regionLayer = null;
  const gridLayer = L.layerGroup();
  let baseLayer = null;
  let cmpLayer = null;

  function regionBounds() {
    return region ? L.latLngBounds([region.south, region.west], [region.north, region.east]) : null;
  }

  function fitRegion(animate) {
    const b = regionBounds();
    // Leave room for the product chip (top-left) and the toolbar (right).
    if (b) map.fitBounds(b, { paddingTopLeft: [28, 96], paddingBottomRight: [64, 56], animate: !!animate });
  }

  function setRegion(r) {
    const same = region && ['west', 'south', 'east', 'north'].every((k) => region[k] === r[k]);
    region = r;
    if (same) return;
    if (regionLayer) regionLayer.remove();
    const b = regionBounds();
    regionLayer = L.layerGroup([
      L.rectangle(b, { pane: 'overlayLines', color: '#f2b35b', weight: 1.5, dashArray: '6 4', fill: false, interactive: false, className: 'sw-region' }),
      L.marker([r.north, r.west], {
        pane: 'overlayLines', interactive: false, keyboard: false,
        icon: L.divIcon({ className: 'sw-region-label', html: `<span>${escapeHtml(FirelinePlace.name())}</span>`, iconSize: null, iconAnchor: [0, 22] }),
      }),
    ]);
    if (S.layersOn.region) regionLayer.addTo(map);
    fitRegion(false);
  }

  function tileUrl(pid, day, c) {
    return `${S.api}/api/satellite/imagery/tiles/${encodeURIComponent(pid)}/${day}/${c.z}/${c.y}/${c.x}`;
  }

  function makeLayer(pid, day, opts) {
    const p = S.products.get(pid);
    const layer = new GibsLayer((c) => tileUrl(pid, day, c), {
      maxNativeZoom: p.max_level,
      opacity: opts.opacity == null ? 1 : opts.opacity,
      pane: opts.pane || 'tilePane',
      zIndex: opts.zIndex || 1,
    });
    layer.productId = pid; layer.day = day;
    return layer;
  }

  function rebuildBaseLayer() {
    if (baseLayer) { baseLayer.remove(); baseLayer = null; }
    S.baseStats = null; S.pixels = null;
    const p = S.products.get(S.productId);
    if (!p || !p.available || !S.date) { renderStatus(); return; }
    map.setMaxZoom(isAcquisition(p) ? p.max_level + 2 : Math.max(p.max_level + 3, 11));
    baseLayer = makeLayer(S.productId, S.date, { opacity: S.opacity });
    baseLayer.on('tilestatus', (e) => {
      S.baseStats = e;
      if (e.lastOkAt && (!S.lastOk || e.lastOkAt > S.lastOk)) {
        S.lastOk = e.lastOkAt;
        // Imagery is arriving again after a failed or negative probe: re-probe now instead of
        // leaving the old failure on screen until the next scheduled check.
        if (S.connError || (S.conn && !S.conn.reachable)) checkConnectivity(false);
      }
      renderStatus();
    });
    baseLayer.on('load', schedulePixelMeasure);
    if (S.layersOn.base) baseLayer.addTo(map);
    window.__sat.base = baseLayer;
    renderStatus();
  }

  function rebuildCompareLayer() {
    if (cmpLayer) { cmpLayer.remove(); cmpLayer = null; }
    S.cmpStats = null;
    const c = S.compare;
    if (!c.on || !c.productId || !c.date || !S.products.get(c.productId)) { updateClip(); renderStatus(); return; }
    cmpLayer = makeLayer(c.productId, c.date, { pane: 'comparePane' });
    cmpLayer.on('tilestatus', (e) => { S.cmpStats = e; if (e.lastOkAt && (!S.lastOk || e.lastOkAt > S.lastOk)) S.lastOk = e.lastOkAt; renderStatus(); });
    cmpLayer.addTo(map);
    window.__sat.cmp = cmpLayer;
    updateClip();
    renderStatus();
  }

  // Swipe comparison: clip the comparison pane to the right of the divider.
  function updateClip() {
    const pane = map.getPane('comparePane');
    if (!S.compare.on) { pane.style.clip = ''; el.divider.hidden = true; return; }
    const size = map.getSize();
    const x = Math.round(size.x * S.compare.swipe);
    const nw = map.containerPointToLayerPoint([0, 0]);
    const se = map.containerPointToLayerPoint(size);
    pane.style.clip = `rect(${nw.y}px, ${se.x}px, ${se.y}px, ${nw.x + x}px)`;
    el.divider.hidden = false;
    el.divider.style.left = `${x}px`;
    el.divider.setAttribute('aria-valuenow', String(Math.round(S.compare.swipe * 100)));
  }
  map.on('move zoom resize viewreset', updateClip);

  (function setupDivider() {
    let dragging = false;
    const move = (clientX) => {
      const r = el.map.getBoundingClientRect();
      S.compare.swipe = Math.min(0.95, Math.max(0.05, (clientX - r.left) / r.width));
      updateClip();
    };
    el.divider.addEventListener('pointerdown', (e) => {
      dragging = true; el.divider.setPointerCapture(e.pointerId); map.dragging.disable(); e.preventDefault();
    });
    el.divider.addEventListener('pointermove', (e) => { if (dragging) move(e.clientX); });
    const end = (e) => { if (!dragging) return; dragging = false; try { el.divider.releasePointerCapture(e.pointerId); } catch (_) { /* ignore */ } map.dragging.enable(); };
    el.divider.addEventListener('pointerup', end);
    el.divider.addEventListener('pointercancel', end);
    el.divider.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      S.compare.swipe = Math.min(0.95, Math.max(0.05, S.compare.swipe + (e.key === 'ArrowLeft' ? -0.05 : 0.05)));
      updateClip(); e.preventDefault(); e.stopPropagation();
    });
  })();

  // Graticule (WGS-84 degrees), recomputed for the visible extent.
  function niceStep(span) {
    const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30];
    return steps.find((s) => span / s <= 8) || 30;
  }
  function drawGrid() {
    gridLayer.clearLayers();
    if (!S.layersOn.grid) return;
    const b = map.getBounds();
    const step = niceStep(Math.max(b.getEast() - b.getWest(), b.getNorth() - b.getSouth()));
    const decimals = step < 0.1 ? 2 : step < 1 ? (step === 0.25 ? 2 : 1) : 0;
    const w = Math.max(-180, b.getWest() - step), e = Math.min(180, b.getEast() + step);
    const s = Math.max(-90, b.getSouth() - step), n = Math.min(90, b.getNorth() + step);
    const line = { pane: 'overlayLines', color: '#e6edf3', weight: 0.8, opacity: 0.45, interactive: false, className: 'sw-grid-line' };
    for (let lon = Math.ceil(w / step) * step; lon <= e; lon += step) {
      gridLayer.addLayer(L.polyline([[s, lon], [n, lon]], line));
      gridLayer.addLayer(L.marker([b.getNorth(), lon], { pane: 'overlayLines', interactive: false, keyboard: false,
        icon: L.divIcon({ className: 'sw-grid-label', html: `<span>${Math.abs(lon).toFixed(decimals)}° ${lon >= 0 ? 'E' : 'W'}</span>`, iconSize: null, iconAnchor: [-3, -4] }) }));
    }
    for (let lat = Math.ceil(s / step) * step; lat <= n; lat += step) {
      gridLayer.addLayer(L.polyline([[lat, w], [lat, e]], line));
      gridLayer.addLayer(L.marker([lat, b.getWest()], { pane: 'overlayLines', interactive: false, keyboard: false,
        icon: L.divIcon({ className: 'sw-grid-label', html: `<span>${Math.abs(lat).toFixed(decimals)}° ${lat >= 0 ? 'N' : 'S'}</span>`, iconSize: null, iconAnchor: [-4, 18] }) }));
    }
  }
  gridLayer.addTo(map);
  map.on('moveend', drawGrid);

  // Coordinates, zoom/resolution readout and overzoom flag.
  let pointerFrame = null;
  function onPointer(latlng) {
    el.coordText.textContent = `${fmtLat(latlng.lat)}, ${fmtLon(latlng.lng)}`;
    if (pointerFrame) cancelAnimationFrame(pointerFrame);
    pointerFrame = requestAnimationFrame(() => { pointerFrame = null; renderPointerValue(latlng); });
  }
  map.on('mousemove', (e) => onPointer(e.latlng));
  map.on('click', (e) => onPointer(e.latlng));
  map.on('mouseout', () => { el.coordText.textContent = 'Point at or tap the map for coordinates'; setPointerValue(null); });
  function renderZoom() {
    const z = map.getZoom();
    const lat = map.getCenter().lat;
    const mPerPx = (0.5625 / Math.pow(2, z)) * 111320 * Math.cos((lat * Math.PI) / 180);
    const p = S.products.get(S.productId);
    let text = `Zoom ${z.toFixed(2).replace(/\.?0+$/, '')} · ${mPerPx >= 1000 ? (mPerPx / 1000).toFixed(1) + ' km' : Math.round(mPerPx) + ' m'} per screen px`;
    el.chipFlag.hidden = true;
    if (p && p.available) {
      const factor = Math.pow(2, z - p.max_level);
      if (factor > 1.05) {
        el.chipFlag.hidden = false;
        el.chipFlag.textContent = `Enlarged ${factor < 10 ? factor.toFixed(1).replace(/\.0$/, '') : Math.round(factor)}× beyond the ${p.imagery_resolution} native pixels`;
      }
      text += ` · native ${p.max_level}`;
    }
    el.zoomText.textContent = text;
  }
  map.on('zoomend moveend', renderZoom);
  map.on('moveend', schedulePixelMeasure);

  // Measure the region's rendered imagery pixels after tiles settle.
  let pixelTimer = null;
  function schedulePixelMeasure() {
    clearTimeout(pixelTimer);
    pixelTimer = setTimeout(measurePixels, 250);
  }
  function measurePixels() {
    if (!baseLayer || !S.layersOn.base || !region) { S.pixels = null; renderStatus(); return; }
    const st = baseLayer.getStats();
    if (st.loading > 0) return; // re-run on the layer's next 'load'
    const size = map.getSize();
    const nw = map.latLngToContainerPoint([region.north, region.west]);
    const se = map.latLngToContainerPoint([region.south, region.east]);
    const x0 = Math.max(0, Math.min(nw.x, se.x)), x1 = Math.min(size.x, Math.max(nw.x, se.x));
    const y0 = Math.max(0, Math.min(nw.y, se.y)), y1 = Math.min(size.y, Math.max(nw.y, se.y));
    if (x1 - x0 < 4 || y1 - y0 < 4) { S.pixels = { inView: false }; renderStatus(); return; }
    try {
      const fullRegion = x0 <= Math.min(nw.x, se.x) && x1 >= Math.max(nw.x, se.x) && y0 <= Math.min(nw.y, se.y) && y1 >= Math.max(nw.y, se.y);
      const m = measureRendered(map, [baseLayer], { x: x0, y: y0, width: x1 - x0, height: y1 - y0 });
      S.pixels = { inView: true, partial: !fullRegion, ...m, productId: baseLayer.productId, day: baseLayer.day };
      measureTemperature();
      skipBlankDay();
    } catch (e) {
      S.pixels = { inView: true, error: String(e && e.message || e) };
    }
    renderStatus();
  }
  // The newest day is often blank here because the satellite has not passed over yet.
  function skipBlankDay() {
    const px = S.pixels;
    if (!S.autoSteps || !px.inView || px.partial || px.day !== S.date) return;
    if (px.validFraction > 0.02) { S.autoSteps = 0; return; }
    const blank = S.date, day = adjacentDate(-1);
    S.autoSteps -= 1;
    if (day) setDate(day, { source: 'auto' }).then(() => setNotice(`No image over ${FirelinePlace.name()} on ${blank} yet, so this is ${day}.`, 'info'));
  }
  window.__sat.measureView = () => (baseLayer ? measureRendered(map, [baseLayer], { x: 0, y: 0, width: map.getSize().x, height: map.getSize().y }) : null);

  // ------------------------------------------------------------------ thermal: legend & values
  const K0 = 273.15;
  const fmtC = (k) => `${(k - K0).toFixed(1)} °C`;
  const quantityName = (p) => (p && p.measurement === 'land_surface_temperature' ? 'Land surface temperature'
    : p && p.measurement === 'brightness_temperature' ? 'Brightness temperature' : null);

  async function loadLegend(pid) {
    const p = S.products.get(pid);
    if (!p || !p.has_legend || S.legends.has(pid)) { renderLegend(); return; }
    const rec = { loading: true, error: null, data: null, byRgb: null };
    S.legends.set(pid, rec);
    renderLegend();
    try {
      const data = await fetchJson(`/api/satellite/imagery/products/${encodeURIComponent(pid)}/legend`);
      rec.data = data;
      rec.byRgb = new Map(data.entries.map((e) => [e.rgb.join(','), e]));
    } catch (e) {
      rec.error = e.message;
      S.legends.delete(pid); // allow a retry on the next selection
      S.legends.set(`${pid}#failed`, rec);
    } finally {
      rec.loading = false;
      if (pid === S.productId) { renderLegend(); renderDetails(); schedulePixelMeasure(); }
    }
  }
  const currentLegend = () => {
    const p = S.products.get(S.productId);
    if (!isThermal(p)) return null;
    return S.legends.get(S.productId) || S.legends.get(`${S.productId}#failed`) || null;
  };

  // Value for an exact NASA colour: the class interval in kelvin (no interpolation, no guessing).
  function entryText(e) {
    if (e.min === null && e.max === null) return 'value class without bounds';
    if (e.min === null) return `below ${fmtC(e.max)} (${e.max} K)`;
    if (e.max === null) return `above ${fmtC(e.min)} (${e.min} K)`;
    if (e.max - e.min > 5) return `${fmtC(e.min)} to ${fmtC(e.max)} (${e.min}–${e.max} K, NASA class)`;
    const mid = (e.min + e.max) / 2;
    return `${fmtC(mid)} (${e.min}–${e.max} K)`;
  }

  function setPointerValue(text) {
    el.valueText.textContent = text || 'Point at or tap the map to read a value';
    el.valueText.classList.toggle('is-idle', !text);
  }

  function renderPointerValue(latlng) {
    const p = S.products.get(S.productId);
    const lg = currentLegend();
    if (!isThermal(p) || !baseLayer || !S.layersOn.base) { setPointerValue(null); return; }
    if (!lg || !lg.byRgb) { setPointerValue(lg && lg.error ? 'Temperature: colour scale unavailable' : null); return; }
    const r = baseLayer.sampleAt(latlng);
    const label = quantityName(p);
    if (r.status === 'none' || r.status === 'loading') { setPointerValue(null); return; }
    if (r.status !== 'ok') { setPointerValue(`${label}: tile not available`); return; }
    if (r.rgba[3] === 0) { setPointerValue(`${label}: no value here on ${S.date}`); return; }
    const e = lg.byRgb.get(r.rgba.slice(0, 3).join(','));
    setPointerValue(e ? `${label}: ${entryText(e)}` : `${label}: colour not in NASA scale (not decoded)`);
  }

  function renderLegend() {
    const p = S.products.get(S.productId);
    const lg = currentLegend();
    el.mapLegend.hidden = !(isThermal(p) && S.layersOn.base);
    el.mapWrap.classList.toggle('has-legend', !el.mapLegend.hidden);
    if (el.mapLegend.hidden) return;
    const ctx = el.legendBar.getContext('2d');
    ctx.clearRect(0, 0, el.legendBar.width, el.legendBar.height);
    el.legendTicks.replaceChildren();
    if (!lg || lg.loading) { el.legendTitle.textContent = `${quantityName(p)} · loading NASA colour scale…`; el.legendNote.textContent = ''; return; }
    if (!lg.data) { el.legendTitle.textContent = `${quantityName(p)}`; el.legendNote.textContent = `Colour scale unavailable: ${lg.error}`; return; }
    const entries = lg.data.entries;
    const w = el.legendBar.width / entries.length;
    entries.forEach((e, i) => { ctx.fillStyle = `rgb(${e.rgb.join(',')})`; ctx.fillRect(Math.floor(i * w), 0, Math.ceil(w) + 1, el.legendBar.height); });
    el.legendTitle.textContent = `${quantityName(p)} · °C (${lg.data.units || 'K'})${lg.data.stale ? ' · cached scale' : ''}`;
    // Ticks at evenly spaced classes; open-ended classes are labelled with their bound.
    const n = 5;
    for (let k = 0; k < n; k++) {
      const i = Math.round((k / (n - 1)) * (entries.length - 1));
      const e = entries[i];
      const v = k === 0 ? (e.max !== null && (e.min === null || e.max - e.min > 5) ? e.max : e.min)
        : k === n - 1 ? (e.min !== null && (e.max === null || e.max - e.min > 5) ? e.min : e.max)
          : (e.min + e.max) / 2;
      const span = document.createElement('span');
      span.style.left = `${(k / (n - 1)) * 100}%`;
      span.textContent = `${k === 0 && e.max - e.min > 5 ? '<' : k === n - 1 && e.max - e.min > 5 ? '>' : ''}${Math.round(v - K0)}°`;
      el.legendTicks.appendChild(span);
    }
    el.legendNote.textContent = p.measurement === 'brightness_temperature'
      ? 'Top-of-atmosphere; relative differences, includes clouds.'
      : 'Ground surface temperature; blank = no value for this date.';
  }

  function measureTemperature() {
    const p = S.products.get(S.productId);
    const lg = currentLegend();
    S.temp = null;
    if (!isThermal(p) || !baseLayer || !S.layersOn.base || !region || !lg || !lg.byRgb) return;
    const vals = [];
    let blank = 0, unmatched = 0;
    const res = baseLayer.forEachPixelIn(regionBounds(), (r, g, b, a) => {
      if (a === 0) { blank += 1; return; }
      const e = lg.byRgb.get(`${r},${g},${b}`);
      if (!e) { unmatched += 1; return; }
      vals.push(e);
    });
    if (!res) return;
    const mids = vals.filter((e) => e.min !== null && e.max !== null).map((e) => (e.min + e.max) / 2).sort((a, b) => a - b);
    S.temp = {
      level: res.level, pixels: res.pixels, missingTiles: res.missingTiles, blank, unmatched, valued: vals.length,
      min: vals.length ? Math.min(...vals.map((e) => (e.min === null ? -Infinity : e.min))) : null,
      max: vals.length ? Math.max(...vals.map((e) => (e.max === null ? Infinity : e.max))) : null,
      median: mids.length ? mids[Math.floor(mids.length / 2)] : null,
      productId: S.productId, day: S.date,
    };
  }

  // ------------------------------------------------------------------ catalog & products
  async function loadCatalog() {
    S.catalogLoading = true; S.catalogError = null;
    renderStatus();
    try {
      const cat = await fetchJson('/api/satellite/imagery/products', { timeoutMs: 120000 });
      S.catalog = cat;
      S.products = new Map(cat.products.map((p) => [p.id, p]));
      if (cat.region) setRegion(cat.region);
      hideMapMessage();
      const keep = S.productId && S.products.get(S.productId) && S.products.get(S.productId).available;
      renderProductList();
      fillCompareProducts();
      if (!keep) await selectProduct(cat.default_product, { initial: true });
      else renderProductList();
    } catch (e) {
      S.catalogError = e;
      showMapMessage('NASA GIBS imagery catalog unavailable',
        `${e.message}. The rest of the workspace stays usable; the catalog is retried automatically every 30 seconds.`);
      el.productListMsg && (el.productListMsg.textContent = `Catalog unavailable: ${e.message}`);
      setTimeout(() => { if (S.catalogError) loadCatalog(); }, CATALOG_RETRY_MS);
    } finally {
      S.catalogLoading = false;
      renderStatus();
    }
  }

  const GROUPS = [
    { key: 'tc', title: 'Daily · natural colour · 250 m', test: (p) => p.coverage === 'daily' && p.composite === 'true_color' },
    { key: 'th', title: 'Thermal · heat (temperature)', test: (p) => p.composite === 'thermal' },
    { key: 'hr', title: 'Detailed passes · natural colour · 30 m', test: (p) => p.coverage === 'acquisition' },
    { key: 'fc', title: 'Daily · burn-scar false colour · 250 m', test: (p) => p.coverage === 'daily' && p.composite === 'false_color' },
  ];

  function latestLine(p) {
    if (!p.available) return { text: p.unavailable_reason || 'Not available from NASA GIBS', cls: 'bad' };
    if (p.latest_date_age_days != null && p.latest_date_age_days > 7) return { text: `Imagery ended ${p.latest_date} (per NASA GIBS)`, cls: 'warn' };
    return { text: `Latest ${p.latest_date}`, cls: '' };
  }

  function renderProductList() {
    const frag = document.createDocumentFragment();
    for (const g of GROUPS) {
      const items = Array.from(S.products.values()).filter(g.test);
      if (!items.length) continue;
      const h = document.createElement('p');
      h.className = 'sw-group-title';
      h.textContent = g.title;
      frag.appendChild(h);
      for (const p of items) {
        const sel = p.id === S.productId;
        const ll = latestLine(p);
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `sw-product${sel ? ' is-selected' : ''}`;
        b.setAttribute('role', 'radio');
        b.setAttribute('aria-checked', sel ? 'true' : 'false');
        b.dataset.productId = p.id;
        b.disabled = !p.available;
        b.title = p.description || '';
        b.innerHTML = `
          <span class="sw-product-radio" aria-hidden="true"></span>
          <span class="sw-product-body">
            <span class="sw-product-name">${escapeHtml(p.name)}</span>
            <span class="sw-product-sub">${escapeHtml(p.platform)} · ${escapeHtml(p.instrument)} <span class="sw-badge">${escapeHtml(p.imagery_resolution || NOT_AVAILABLE)}</span></span>
            <span class="sw-product-latest ${ll.cls}">${escapeHtml(ll.text)}</span>
            ${sel ? `<span class="sw-product-desc">${escapeHtml(p.description || '')}</span>` : ''}
          </span>`;
        b.addEventListener('click', () => selectProduct(p.id));
        frag.appendChild(b);
      }
    }
    el.productList.replaceChildren(frag);
  }

  async function selectProduct(pid, { initial = false } = {}) {
    const p = S.products.get(pid);
    if (!p || !p.available) return;
    S.productId = pid;
    S.notice = null;
    S.autoSteps = 0;
    renderProductList();
    const prevDate = S.date;
    loadLegend(pid);
    if (isMeasured(p)) {
      S.date = null;
      rebuildBaseLayer();
      renderDateControls();
      await ensureCoverage(pid);
      if (S.productId !== pid) return;
      const c = S.coverage.get(pid);
      if (prevDate && dateSelectable(pid, prevDate)) S.date = prevDate;
      else {
        const dates = Array.from(c.byDate.values()).filter((r) => r.status === 'ok' && r.coverage_fraction > 0).map((r) => r.date).sort().reverse();
        const good = dates.find((d) => coverageOf(pid, d).coverage_fraction >= 0.5);
        S.date = good || dates[0] || null;
        if (!S.date) setNotice(c.error ? `Could not measure ${p.name} coverage: ${c.error}` : `${p.name} has no values over the monitoring region in the scanned period. Try scanning earlier days.`);
        else if (prevDate && !initial) setNotice(`${noDataPhrase(p, prevDate)} (or coverage was under 50%); showing the most recent date with good region coverage (${S.date}).`, 'info');
      }
    } else if (prevDate && productHasDate(p, prevDate) && !initial) {
      S.date = prevDate;
    } else {
      S.date = p.latest_date;
      S.autoSteps = 3;
      if (prevDate && !initial && prevDate !== S.date) setNotice(`${p.name} has no imagery for ${prevDate}; showing its latest date (${S.date}).`, 'info');
    }
    afterSelectionChange();
  }

  function afterSelectionChange() {
    rebuildBaseLayer();
    renderDateControls();
    renderChip();
    renderZoom();
    renderAttribution();
    renderLegend();
    S.temp = null;
    loadMetadata();
    if (S.compare.on) { fillCompareDates(); }
  }

  async function ensureCoverage(pid, { older = false } = {}) {
    const p = S.products.get(pid);
    if (!isMeasured(p)) return;
    let c = S.coverage.get(pid);
    if (!c) { c = { byDate: new Map(), start: null, loading: false, error: null, promise: null }; S.coverage.set(pid, c); }
    if (c.promise) return c.promise;
    if (c.start && !older) return;
    const end = c.start ? addDays(c.start, -1) : p.latest_date;
    const start = addDays(end, -(STRIP_DAYS - 1));
    c.loading = true; c.error = null;
    renderDateControls();
    c.promise = fetchJson(`/api/satellite/imagery/products/${encodeURIComponent(pid)}/coverage?start=${start}&end=${end}`, { timeoutMs: 180000 })
      .then((res) => {
        res.dates.forEach((r) => c.byDate.set(r.date, r));
        c.start = res.start;
        c.method = res.method;
      })
      .catch((e) => { c.error = e.message; })
      .finally(() => { c.loading = false; c.promise = null; renderDateControls(); renderStatus(); });
    return c.promise;
  }

  async function loadMetadata() {
    const pid = S.productId, day = S.date;
    S.meta = null;
    renderDetails();
    if (!pid || !day) return;
    try {
      const m = await fetchJson(`/api/satellite/imagery/metadata?product=${encodeURIComponent(pid)}&date=${day}`);
      if (pid === S.productId && day === S.date) { S.meta = m; renderDetails(); renderChip(); }
    } catch (e) {
      if (pid === S.productId && day === S.date) { S.meta = { error: e.message }; renderDetails(); }
    }
  }

  // ------------------------------------------------------------------ dates
  function setNotice(text, kind) {
    S.notice = text ? { text, kind: kind || 'warn' } : null;
    el.dateNotice.hidden = !S.notice;
    if (S.notice) { el.dateNotice.textContent = text; el.dateNotice.dataset.kind = S.notice.kind; }
  }

  function adjacentDate(dir) {
    const p = S.products.get(S.productId);
    if (!p || !S.date) return null;
    let d = S.date;
    for (let i = 0; i < 400; i++) {
      d = addDays(d, dir);
      if (d > p.latest_date || (p.earliest_date && d < p.earliest_date)) return null;
      if (isMeasured(p)) {
        const c = S.coverage.get(p.id);
        if (c && c.start && d < c.start) return null; // not scanned yet
      }
      if (dateSelectable(p.id, d)) return d;
    }
    return null;
  }

  async function setDate(day, { source } = {}) {
    if (source !== 'auto') S.autoSteps = 0; // the person chose a date: keep it even if it is blank
    const p = S.products.get(S.productId);
    if (!p || !day) return;
    if (day === S.date) { renderDateControls(); return; }
    if (!productHasDate(p, day)) {
      setNotice(`NASA GIBS has no ${p.name} imagery for ${day}. ${p.earliest_date ? `Available ${p.earliest_date} to ${p.latest_date}, with gaps.` : ''} The map still shows ${S.date}.`);
      renderDateControls();
      return;
    }
    if (isMeasured(p)) {
      const c = S.coverage.get(p.id);
      if (!coverageOf(p.id, day) && c && c.start && day < c.start) {
        await ensureCoverage(p.id, { older: true });
      }
      const rec = coverageOf(p.id, day);
      if (!rec || rec.status !== 'ok') {
        setNotice(`Coverage for ${day} could not be measured${rec && rec.error ? `: ${rec.error}` : ''}. The map still shows ${S.date || 'no date'}.`);
        renderDateControls();
        return;
      }
      if (!(rec.coverage_fraction > 0)) {
        setNotice(`${noDataPhrase(p, day)} (0% measured coverage). The map still shows ${S.date || 'no date'}.`);
        renderDateControls();
        return;
      }
    }
    S.date = day;
    setNotice(null);
    afterSelectionChange();
  }

  function renderDateControls() {
    const p = S.products.get(S.productId);
    const acq = isMeasured(p);
    const c = p ? S.coverage.get(p.id) : null;
    el.dateInput.disabled = !p;
    if (p) {
      el.dateInput.min = p.earliest_date || '';
      el.dateInput.max = p.latest_date || '';
      el.dateInput.value = S.date || '';
    }
    el.btnPrevDate.disabled = !adjacentDate(-1);
    el.btnNextDate.disabled = !adjacentDate(1);
    const latestSel = p ? (acq ? (c ? Array.from(c.byDate.keys()).sort().reverse().find((d) => dateSelectable(p.id, d)) : null) : p.latest_date) : null;
    el.btnLatestDate.disabled = !latestSel || latestSel === S.date;
    el.btnScanOlder.hidden = !(acq && c && c.start && !c.loading);
    el.btnScanOlder.textContent = isAcquisition(p) ? 'Scan 30 earlier days for passes' : 'Scan 30 earlier days';

    // Availability strip: the 30 days ending at the product's latest date.
    const frag = document.createDocumentFragment();
    if (p && p.latest_date) {
      const end = p.latest_date;
      for (let i = STRIP_DAYS - 1; i >= 0; i--) {
        const d = addDays(end, -i);
        const cell = document.createElement('button');
        cell.type = 'button';
        cell.className = 'sw-cell';
        cell.dataset.date = d;
        let label;
        if (!productHasDate(p, d)) { cell.classList.add('is-none'); label = 'no imagery in NASA GIBS'; }
        else if (acq) {
          const rec = coverageOf(p.id, d);
          if (!rec) { cell.classList.add(c && c.loading ? 'is-scanning' : 'is-unknown'); label = c && c.loading ? 'measuring coverage…' : 'not measured'; }
          else if (rec.status !== 'ok') { cell.classList.add('is-error'); label = `coverage check failed: ${rec.error || ''}`; }
          else if (rec.coverage_fraction <= 0) { cell.classList.add('is-none'); label = isAcquisition(p) ? 'no pass over the region (0%)' : 'no values over the region (0%)'; }
          else {
            cell.classList.add('is-pass');
            cell.style.setProperty('--cov', String(Math.max(0.25, rec.coverage_fraction)));
            label = `${isAcquisition(p) ? 'pass covering' : 'values for'} ${Math.round(rec.coverage_fraction * 100)}% of the region`;
          }
        } else { cell.classList.add('is-ok'); label = 'imagery available'; }
        if (d === S.date) cell.classList.add('is-selected');
        cell.title = `${d}: ${label}`;
        cell.setAttribute('aria-label', `${d}: ${label}`);
        cell.disabled = !dateSelectable(p.id, d);
        cell.addEventListener('click', () => setDate(d, { source: 'strip' }));
        frag.appendChild(cell);
      }
    }
    el.dateStrip.replaceChildren(frag);
    if (!p) el.dateStripLegend.textContent = '';
    else if (acq) {
      el.dateStripLegend.textContent = c && c.loading
        ? `Measuring which days have ${isAcquisition(p) ? p.platform + ' passes' : 'values'} over the region (reads NASA tiles)…`
        : (c && c.error ? `Coverage check failed: ${c.error}` : `Last 30 days · shaded = ${isAcquisition(p) ? p.platform + ' pass' : 'values'} over the region (darker = more of the region covered)`);
    } else {
      el.dateStripLegend.textContent = `Last 30 days to ${p.latest_date} · filled = imagery published by NASA GIBS`;
    }
  }

  // ------------------------------------------------------------------ compare
  function fillCompareProducts() {
    const prev = el.cmpProduct.value;
    el.cmpProduct.replaceChildren(...Array.from(S.products.values()).filter((p) => p.available).map((p) => {
      const o = document.createElement('option'); o.value = p.id; o.textContent = `${p.name} (${p.imagery_resolution})`; return o;
    }));
    if (prev && S.products.get(prev)) el.cmpProduct.value = prev;
  }

  async function fillCompareDates() {
    const pid = S.compare.productId;
    const p = S.products.get(pid);
    if (!p) return;
    let dates = [];
    if (isMeasured(p)) {
      el.cmpDate.replaceChildren(new Option('Measuring coverage…', ''));
      await ensureCoverage(pid);
      const c = S.coverage.get(pid);
      dates = Array.from(c.byDate.values()).filter((r) => r.status === 'ok' && r.coverage_fraction > 0).map((r) => r.date).sort().reverse();
    } else {
      for (let d = p.latest_date, i = 0; i < 120 && dates.length < 60; i++, d = addDays(d, -1)) if (productHasDate(p, d)) dates.push(d);
    }
    if (pid !== S.compare.productId) return;
    if (!dates.length) {
      el.cmpDate.replaceChildren(new Option('No dates with imagery', ''));
      S.compare.date = null; rebuildCompareLayer(); return;
    }
    el.cmpDate.replaceChildren(...dates.map((d) => {
      const rec = coverageOf(pid, d);
      return new Option(rec ? `${d} · ${Math.round(rec.coverage_fraction * 100)}% of region` : d, d);
    }));
    let pick = S.compare.date && dates.includes(S.compare.date) ? S.compare.date : null;
    if (!pick) {
      // Default: same product a week or more before the selected date (before/after view).
      pick = (pid === S.productId && S.date) ? (dates.find((d) => d <= addDays(S.date, -7)) || dates[dates.length - 1]) : dates[0];
    }
    el.cmpDate.value = pick;
    S.compare.date = pick;
    rebuildCompareLayer();
    renderCompareLabels();
  }

  function renderCompareLabels() {
    const a = S.products.get(S.productId), b = S.products.get(S.compare.productId);
    el.swipeLeftLabel.textContent = a ? `${a.platform} · ${S.date || '—'}` : 'Selected';
    el.swipeRightLabel.textContent = b ? `${b.platform} · ${S.compare.date || '—'}` : 'Comparison';
  }

  // ------------------------------------------------------------------ rendering
  function renderChip() {
    const p = S.products.get(S.productId);
    if (!p) { el.chipProduct.textContent = S.catalogError ? 'Imagery unavailable' : 'Loading imagery…'; el.chipDate.textContent = '—'; el.chipRes.textContent = '—'; return; }
    el.chipProduct.textContent = p.name;
    let dateText = S.date ? `${S.date} (UTC day)` : 'No date selected';
    if (S.date && p.latest_date === S.date) dateText += ' · latest available';
    else if (S.date && p.latest_date) dateText += ` · ${daysBetween(S.date, p.latest_date)} d before latest`;
    el.chipDate.textContent = dateText;
    el.chipRes.textContent = `${p.imagery_resolution} pixels`;
    renderCompareLabels();
  }

  function renderAttribution() {
    const p = S.products.get(S.productId);
    attribution.setPrefix('<a href="https://leafletjs.com" target="_blank" rel="noopener noreferrer">Leaflet</a>');
    if (S._attr) attribution.removeAttribution(S._attr);
    S._attr = `Imagery: <a href="https://nasa-gibs.github.io/gibs-api-docs/" target="_blank" rel="noopener noreferrer">NASA GIBS</a>${p ? ` · ${escapeHtml(p.platform)} ${escapeHtml(p.instrument)}` : ''}${S.date ? ` · ${S.date}` : ''}`;
    attribution.addAttribution(S._attr);
  }

  function renderDetails() {
    const p = S.products.get(S.productId);
    const m = S.meta && !S.meta.error ? S.meta : null;
    setText($('mdProduct'), p && p.name);
    setText($('mdPlatform'), p && p.platform);
    setText($('mdInstrument'), p && (p.instrument_full || p.instrument));
    let dateText = null;
    if (p && S.date) {
      dateText = `${S.date} (UTC day)`;
      if (m) {
        const back = p.latest_date ? daysBetween(S.date, p.latest_date) : null;
        dateText += m.is_latest_available ? ' · latest available' : (back ? ` · ${back} day${back === 1 ? '' : 's'} before latest` : '');
        if (m.still_processing_possible) dateText += ' · NASA may still be adding passes';
      }
    }
    setText($('mdDate'), dateText);
    setText($('mdResolution'), p && `${p.imagery_resolution} per pixel`);
    setText($('mdQuantity'), p && (quantityName(p) ? `${quantityName(p)} (kelvin; shown in °C and K)` : 'Reflected sunlight (colour image)'));
    const lgd = currentLegend();
    setText($('mdColormap'), p && p.has_legend ? (lgd && lgd.data ? `${lgd.data.source_url} (${lgd.data.entries.length} classes)` : 'NASA GIBS colormap (loading)') : null);
    let cov = null;
    if (p && region) {
      const r = `${region.west}°E–${region.east}°E, ${region.south}°N–${region.north}°N`;
      if (isMeasured(p)) {
        const rec = S.date ? coverageOf(p.id, S.date) : null;
        const what = isAcquisition(p) ? 'imaged' : 'with values';
        cov = rec && rec.status === 'ok' ? `${Math.round(rec.coverage_fraction * 100)}% of the monitoring region ${what} on this date (measured from NASA tiles) · region ${r}` : `Partial coverage · region ${r}`;
      } else cov = `Global daily composite · monitoring region ${r}`;
    }
    setText($('mdCoverage'), cov);
    setText($('mdSource'), p && 'NASA Global Imagery Browse Services (GIBS), WMTS, via this platform\'s caching proxy');
    $('mdDescription').textContent = p ? (p.description || '') : '';
    setText($('mdLayerId'), p && p.id);
    setText($('mdTitle'), p && p.title);
    setText($('mdBands'), p && p.bands);
    setText($('mdSensorRes'), p && p.sensor_resolution);
    setText($('mdRevisit'), p && p.revisit);
    setText($('mdLatency'), p && p.latency);
    setText($('mdObsNote'), m ? m.observation_time_note : (S.meta && S.meta.error ? `Metadata request failed: ${S.meta.error}` : null));
    setText($('mdProjection'), p && 'Geographic WGS-84 latitude/longitude (EPSG:4326), north up');
    setText($('mdTms'), p && p.tile_matrix_set);
    setText($('mdNative'), p && p.finest_deg_per_px ? `Level ${p.max_level} · ${p.finest_deg_per_px.toPrecision(6)}° per pixel` : null);
    setText($('mdRange'), p && p.earliest_date ? `${p.earliest_date} to ${p.latest_date}${p.date_ranges && p.date_ranges.length > 1 ? ` (${p.date_ranges.length - 1} gaps)` : ''}` : null);
    setText($('mdBounds'), region && `W ${region.west}, S ${region.south}, E ${region.east}, N ${region.north}`);
  }

  function setCheck(li, textEl, state, text) {
    li.dataset.state = state;
    textEl.textContent = text;
  }

  function tilesSummary(stats, hidden) {
    if (hidden) return { state: 'idle', text: 'Imagery layer hidden' };
    if (!stats || stats.total === 0) return { state: S.productId && S.date ? 'loading' : 'idle', text: S.productId && S.date ? 'Requesting tiles…' : 'Not started' };
    const shown = stats.ok + stats.stale;
    if (stats.loading > 0) return { state: 'loading', text: `Loading ${stats.loading} of ${stats.total} tiles…` };
    if (stats.error > 0) return { state: 'error', text: `${stats.error} of ${stats.total} tiles failed${stats.errors.length ? `: ${stats.errors[0]}` : ''}` };
    if (stats.stale > 0) return { state: 'error', text: `${stats.stale} of ${stats.total} tiles shown from the local cache because NASA GIBS could not be reached` };
    if (shown === 0 && stats.missing > 0) return { state: 'unavailable', text: `No imagery here for this date: NASA GIBS returned no tiles (${stats.missing} missing)` };
    if (stats.missing > 0) return { state: 'ok', text: `${shown} of ${stats.total} tiles rendered; ${stats.missing} have no imagery from NASA` };
    return { state: 'ok', text: `${shown} of ${stats.total} tiles rendered` };
  }

  function renderStatus() {
    // Service reachability (active probe)
    if (S.connError) setCheck(el.stService, el.stServiceText, 'error', `Probe failed: ${S.connError}`);
    else if (!S.conn) setCheck(el.stService, el.stServiceText, 'loading', 'Checking…');
    else if (S.conn.reachable) setCheck(el.stService, el.stServiceText, 'ok', `Reachable · ${Math.round(S.conn.latency_ms)} ms · checked ${fmtIsoUtc(S.conn.checked_at).slice(11)}`);
    else setCheck(el.stService, el.stServiceText, 'error', `Unreachable · ${S.conn.error || 'no response'} · checked ${fmtIsoUtc(S.conn.checked_at).slice(11)}`);

    // Metadata (capabilities catalog)
    const caps = S.catalog && S.catalog.capabilities;
    if (S.catalogLoading && !S.catalog) setCheck(el.stMetadata, el.stMetadataText, 'loading', 'Loading NASA GIBS capabilities (about 6 MB on first load)…');
    else if (S.catalogError) setCheck(el.stMetadata, el.stMetadataText, S.catalogError.status === 503 ? 'unavailable' : 'error', `Unavailable: ${S.catalogError.message}`);
    else if (caps && caps.stale) setCheck(el.stMetadata, el.stMetadataText, 'error', `Using a cached copy from ${fmtIsoUtc(caps.fetched_at)}; refresh failed: ${caps.last_error || 'unknown error'}`);
    else if (caps) setCheck(el.stMetadata, el.stMetadataText, 'ok', `Available · capabilities from ${fmtIsoUtc(caps.fetched_at)}`);

    // Selected product
    const p = S.products.get(S.productId);
    if (!S.catalog) setCheck(el.stProduct, el.stProductText, S.catalogError ? 'unavailable' : 'loading', S.catalogError ? 'Catalog unavailable' : 'Waiting for catalog…');
    else if (!p) setCheck(el.stProduct, el.stProductText, 'unavailable', 'No product available');
    else if (!S.date) {
      const c = S.coverage.get(p.id);
      setCheck(el.stProduct, el.stProductText, c && c.loading ? 'loading' : 'unavailable', c && c.loading ? `Measuring ${p.name} coverage of the region…` : `${p.name}: no date with imagery selected`);
    } else {
      const ended = p.latest_date_age_days != null && p.latest_date_age_days > 7;
      setCheck(el.stProduct, el.stProductText, ended ? 'unavailable' : 'ok',
        `${p.name} · ${S.date} listed by NASA GIBS${ended ? ` · no newer imagery since ${p.latest_date}` : ''}`);
    }

    // Tiles
    const base = tilesSummary(S.baseStats, !S.layersOn.base);
    let tilesText = base.text, tilesState = base.state;
    if (S.compare.on && S.cmpStats) {
      const cmp = tilesSummary(S.cmpStats, false);
      tilesText += ` · comparison: ${cmp.text.charAt(0).toLowerCase()}${cmp.text.slice(1)}`;
      const rank = { error: 4, unavailable: 3, loading: 2, ok: 1, idle: 0 };
      if (rank[cmp.state] > rank[tilesState]) tilesState = cmp.state;
    }
    setCheck(el.stTiles, el.stTilesText, tilesState, tilesText);
    setText($('mdRetrieval'), tilesText);

    // Last retrieval / cache / pixels
    if (S.lastOk) {
      el.navLastText.textContent = fmtTimeUtc(S.lastOk);
      el.navLastText.parentElement.title = `Last tile received ${S.lastOk.toISOString()} (${relTime(S.lastOk)})`;
      el.stLast.textContent = `${isoDay(S.lastOk)} ${fmtTimeUtc(S.lastOk)} (${relTime(S.lastOk)})`;
    } else { el.navLastText.textContent = '—'; el.stLast.textContent = NOT_AVAILABLE; }
    const bs = S.baseStats;
    if (bs && (bs.ok + bs.stale) > 0) {
      el.stCache.textContent = `${bs.cacheMiss} fetched from NASA now · ${bs.cacheHit} from the local cache${bs.stale ? ` · ${bs.stale} stale` : ''}${bs.upstreamHosts.length ? ` · origin ${bs.upstreamHosts.join(', ')}` : ''}`;
    } else el.stCache.textContent = NOT_AVAILABLE;
    if (!S.pixels) el.stPixels.textContent = NOT_AVAILABLE;
    else if (!S.pixels.inView) el.stPixels.textContent = 'Region not in view';
    else if (S.pixels.error) el.stPixels.textContent = `Could not measure: ${S.pixels.error}`;
    else el.stPixels.textContent = `${Math.round(S.pixels.validFraction * 100)}%${S.pixels.partial ? ' of the visible part' : ''} (measured from the drawn tiles)`;

    const thermal = isThermal(p);
    el.stTempRow.hidden = !thermal;
    if (thermal) {
      const t = S.temp;
      if (!t) el.stTemp.textContent = NOT_AVAILABLE;
      else if (!t.valued) el.stTemp.textContent = `No values in the region on ${t.day} (${t.blank} blank pixels)`;
      else {
        const share = Math.round((t.valued / Math.max(1, t.pixels)) * 100);
        el.stTemp.textContent = `${fmtC(t.min)} to ${fmtC(t.max)}, median ${t.median !== null ? fmtC(t.median) : NOT_AVAILABLE} · ${share}% of region pixels have values (level ${t.level}${t.unmatched ? `, ${t.unmatched} colours not decoded` : ''}${t.missingTiles ? `, ${t.missingTiles} tiles not loaded` : ''})`;
      }
    }

    // Overall navigation status
    let state = 'loading', label = 'Loading', why = 'Loading imagery';
    const anyErr = tilesState === 'error';
    if (S.catalogError) { state = S.catalogError.status === 503 ? 'unavailable' : 'error'; label = state === 'error' ? 'Error' : 'Unavailable'; why = S.catalogError.message; }
    else if (S.catalogLoading && !S.catalog) { state = 'loading'; label = 'Loading'; why = 'Loading the NASA GIBS catalog'; }
    else if (anyErr) { state = 'error'; label = 'Error'; why = tilesText; }
    else if (S.conn && !S.conn.reachable) { state = 'error'; label = 'Error'; why = `NASA GIBS unreachable: ${S.conn.error || ''}`; }
    else if (tilesState === 'loading') { state = 'loading'; label = 'Loading'; why = tilesText; }
    else if (tilesState === 'unavailable' || (S.catalog && (!p || !S.date))) { state = 'unavailable'; label = 'Unavailable'; why = tilesState === 'unavailable' ? tilesText : 'No imagery selected'; }
    else if (tilesState === 'ok' || tilesState === 'idle') { state = 'connected'; label = 'Connected'; why = `Imagery retrieved from NASA GIBS via the backend. ${tilesText}`; }
    el.navStatus.dataset.state = state;
    el.navStatusText.textContent = label;
    el.navStatus.title = why;

    // On-map explanation when the selected imagery cannot be shown (status panel has details).
    const bannerState = S.layersOn.base ? base.state : 'idle';
    el.mapBanner.hidden = !(bannerState === 'error' || bannerState === 'unavailable') || !!S.catalogError;
    if (!el.mapBanner.hidden) { el.mapBanner.textContent = base.text; el.mapBanner.dataset.kind = bannerState; }

    const loading = (S.baseStats && S.baseStats.loading > 0) || (S.cmpStats && S.cmpStats.loading > 0) || (S.catalogLoading && !S.catalog);
    el.mapProgress.hidden = !loading;

    // Test/debug hooks (read-only)
    const d = el.map.dataset;
    d.product = S.productId || ''; d.date = S.date || ''; d.status = state;
    d.tilesTotal = bs ? bs.total : 0; d.tilesOk = bs ? bs.ok : 0; d.tilesLoading = bs ? bs.loading : 0;
    d.tilesMissing = bs ? bs.missing : 0; d.tilesError = bs ? bs.error : 0; d.tilesStale = bs ? bs.stale : 0;
    d.validFraction = S.pixels && S.pixels.validFraction != null ? S.pixels.validFraction.toFixed(4) : '';
    d.tempMin = S.temp && S.temp.valued ? S.temp.min : ''; d.tempMax = S.temp && S.temp.valued ? S.temp.max : '';
  }

  function showMapMessage(title, text) {
    el.mapMessageTitle.textContent = title;
    el.mapMessageText.textContent = text;
    el.mapMessage.hidden = false;
  }
  function hideMapMessage() { el.mapMessage.hidden = true; }

  // ------------------------------------------------------------------ connectivity
  let connInFlight = null;
  async function checkConnectivity(force) {
    if (connInFlight && !force) return connInFlight;
    connInFlight = (async () => {
    try {
      S.conn = await fetchJson(`/api/satellite/imagery/connectivity${force ? '?force=true' : ''}`, { timeoutMs: 25000 });
      S.connError = null;
    } catch (e) {
      S.connError = e.message;
    }
    renderStatus();
    })();
    try { await connInFlight; } finally { connInFlight = null; }
  }

  // ------------------------------------------------------------------ events
  el.dateInput.addEventListener('change', () => { if (el.dateInput.value) setDate(el.dateInput.value, { source: 'input' }); });
  el.btnPrevDate.addEventListener('click', () => { const d = adjacentDate(-1); if (d) setDate(d); });
  el.btnNextDate.addEventListener('click', () => { const d = adjacentDate(1); if (d) setDate(d); });
  el.btnLatestDate.addEventListener('click', () => {
    const p = S.products.get(S.productId);
    if (!p) return;
    if (isMeasured(p)) {
      const c = S.coverage.get(p.id);
      const d = c && Array.from(c.byDate.keys()).sort().reverse().find((x) => dateSelectable(p.id, x));
      if (d) setDate(d);
    } else setDate(p.latest_date);
  });
  el.btnScanOlder.addEventListener('click', async () => {
    await ensureCoverage(S.productId, { older: true });
    renderDateControls();
    if (!S.date) {
      const c = S.coverage.get(S.productId);
      const d = c && Array.from(c.byDate.keys()).sort().reverse().find((x) => dateSelectable(S.productId, x));
      if (d) { setNotice(null); S.date = d; afterSelectionChange(); }
    }
  });

  el.chkBase.addEventListener('change', () => {
    S.layersOn.base = el.chkBase.checked;
    if (baseLayer) { if (S.layersOn.base) baseLayer.addTo(map); else baseLayer.remove(); }
    if (!S.layersOn.base) { S.pixels = null; S.temp = null; setPointerValue(null); } else schedulePixelMeasure();
    renderLegend();
    renderStatus();
  });
  el.rngOpacity.addEventListener('input', () => {
    S.opacity = Number(el.rngOpacity.value) / 100;
    el.outOpacity.textContent = `${el.rngOpacity.value}%`;
    if (baseLayer) baseLayer.setOpacity(S.opacity);
  });
  el.chkRegion.addEventListener('change', () => {
    S.layersOn.region = el.chkRegion.checked;
    if (regionLayer) { if (S.layersOn.region) regionLayer.addTo(map); else regionLayer.remove(); }
  });
  el.chkGrid.addEventListener('change', () => { S.layersOn.grid = el.chkGrid.checked; drawGrid(); });
  el.chkCompare.addEventListener('change', () => {
    S.compare.on = el.chkCompare.checked;
    el.compareControls.hidden = !S.compare.on;
    if (S.compare.on) {
      if (!S.compare.productId) { S.compare.productId = S.productId; el.cmpProduct.value = S.productId; }
      fillCompareDates();
    } else rebuildCompareLayer();
    updateClip();
  });
  el.cmpProduct.addEventListener('change', () => { S.compare.productId = el.cmpProduct.value; S.compare.date = null; fillCompareDates(); });
  el.cmpDate.addEventListener('change', () => { S.compare.date = el.cmpDate.value || null; rebuildCompareLayer(); renderCompareLabels(); });

  $('btnZoomIn').addEventListener('click', () => map.zoomIn(0.5));
  $('btnZoomOut').addEventListener('click', () => map.zoomOut(0.5));
  $('btnHome').addEventListener('click', () => fitRegion(true));
  $('btnFullscreen').addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (el.mapWrap.requestFullscreen) el.mapWrap.requestFullscreen().catch(() => {});
  });
  document.addEventListener('fullscreenchange', () => setTimeout(() => map.invalidateSize(), 50));
  el.btnRetry.addEventListener('click', () => { hideMapMessage(); loadCatalog(); checkConnectivity(true); });
  el.btnCheckNow.addEventListener('click', () => { checkConnectivity(true); if (S.catalogError) loadCatalog(); });

  // Drawers (tablet / mobile)
  const drawers = { btnOpenControls: 'controlPanel', btnOpenDetails: 'detailsPanel' };
  const backdrop = $('drawerBackdrop');
  function closeDrawers() {
    for (const [btn, panel] of Object.entries(drawers)) { $(panel).classList.remove('is-open'); $(btn).setAttribute('aria-expanded', 'false'); }
    backdrop.hidden = true;
  }
  for (const [btn, panel] of Object.entries(drawers)) {
    $(btn).addEventListener('click', () => {
      const open = !$(panel).classList.contains('is-open');
      closeDrawers();
      if (open) { $(panel).classList.add('is-open'); $(btn).setAttribute('aria-expanded', 'true'); backdrop.hidden = false; }
    });
  }
  backdrop.addEventListener('click', closeDrawers);
  document.querySelectorAll('[data-close-drawer]').forEach((b) => b.addEventListener('click', closeDrawers));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawers(); });

  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => map.invalidateSize({ pan: false })).observe(el.map);
  setInterval(renderStatus, 30000); // keep relative times current

  // ------------------------------------------------------------------ init
  (async function init() {
    renderStatus();
    renderZoom();
    S.api = await detectApi();
    if (S.api === null) {
      S.catalogError = new Error('Backend API not reachable');
      showMapMessage('Backend not reachable', 'The FastAPI backend is not running or not reachable from this page. Start it with ./scripts/start.sh, then retry.');
      renderStatus();
      el.btnRetry.onclick = () => location.reload();
      return;
    }
    window.__sat.api = S.api;
    checkConnectivity(false);
    setInterval(() => checkConnectivity(false), CONNECTIVITY_POLL_MS);
    await loadCatalog();
    window.__sat.ready = true;
  })();
})();

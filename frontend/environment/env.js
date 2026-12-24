/* THE FIRELINE · Environmental data workspace (thermal, weather, historical, sources).
 * Every value shown comes from /api/environment/* (stored records retrieved from the real
 * sources). Nothing is computed into existence here beyond formatting and region statistics. */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const S = { api: null, tab: null, th: { product: 'MYD11A2.061', part: 'day', quality: 'ok', periods: [], period: null },
    hi: { days: 30, model: 'era5', variable: 'temperature_2m' }, loaded: {}, map: null, pixLayer: null };
  const K0 = 273.15;
  const SIN_R = 6371007.181, CELL = 926.6254330558338;

  // ------------------------------------------------------------------ api
  async function detectApi() {
    let candidates = location.port === '8080' ? ['http://127.0.0.1:8000', 'http://localhost:8000', '']
      : ['', 'http://127.0.0.1:8000', 'http://localhost:8000'];
    const override = new URLSearchParams(location.search).get('api');
    if (override && /^https?:\/\/[^\s/]+(:\d+)?\/?$/.test(override)) candidates = [override.replace(/\/$/, '')];
    for (const base of candidates) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 3000);
      try {
        const r = await fetch(`${base}/api/health`, { signal: ctrl.signal });
        if (r.ok && (await r.json()).status === 'ok') return base;
      } catch (_) { /* next */ } finally { clearTimeout(timer); }
    }
    return null;
  }
  async function api(path, { timeoutMs = 60000, method = 'GET' } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const r = await fetch(`${S.api}${FirelinePlace.url(path)}`, { method, signal: ctrl.signal, headers: { Accept: 'application/json' } });
      let body = null;
      try { body = await r.json(); } catch (_) { body = null; }
      if (!r.ok) { const e = new Error((body && (body.error || body.detail)) || `HTTP ${r.status}`); e.code = body && body.code; throw e; }
      return body;
    } catch (e) {
      if (e.name === 'AbortError') throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)} s`);
      throw e;
    } finally { clearTimeout(timer); }
  }
  const qs = (o) => Object.entries(o).filter(([, v]) => v !== null && v !== undefined && v !== '').map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');

  // ------------------------------------------------------------------ helpers
  const fmtAge = (s) => (s == null ? 'never' : s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 172800 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`);
  const isoShort = (iso) => (iso ? iso.replace('T', ' ').replace(/:00Z$/, ' UTC').replace(/Z$/, ' UTC') : 'Not available');
  function dl(target, pairs) {
    target.replaceChildren();
    pairs.forEach(([k, v]) => {
      const d = document.createElement('div');
      const dt = document.createElement('dt'); dt.textContent = k;
      const dd = document.createElement('dd'); dd.textContent = v == null || v === '' ? 'Not available' : v;
      d.append(dt, dd); target.appendChild(d);
    });
  }
  function setBusy(node, busy) { node.classList.toggle('is-busy', !!busy); }
  function banner(msg, kind = 'error') {
    const b = $('banner');
    b.hidden = !msg; b.textContent = msg || ''; b.dataset.kind = kind;
  }
  function setApiStatus(state, text) { $('apiStatus').dataset.state = state; $('apiStatusText').textContent = text; }

  // OKLCH -> sRGB hex (for a perceptually even single-hue sequential ramp)
  function oklch(L, C, h) {
    const a = C * Math.cos(h * Math.PI / 180), b = C * Math.sin(h * Math.PI / 180);
    const l_ = L + 0.3963377774 * a + 0.2158037573 * b, m_ = L - 0.1055613458 * a - 0.0638541728 * b, s_ = L - 0.0894841775 * a - 1.2914855480 * b;
    const l = l_ ** 3, m = m_ ** 3, s = s_ ** 3;
    const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s];
    return '#' + rgb.map((c) => { const v = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; return Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0'); }).join('');
  }
  const ramp = (t) => oklch(0.36 + 0.56 * t, 0.06 + 0.1 * Math.sin(Math.PI * Math.min(1, t * 1.1)), 55);

  // ------------------------------------------------------------------ tabs
  function showTab(tab) {
    if (!['thermal', 'weather', 'historical', 'sources'].includes(tab)) tab = 'thermal';
    S.tab = tab;
    document.querySelectorAll('.env-view').forEach((v) => { v.hidden = v.dataset.view !== tab; });
    document.querySelectorAll('.env-tab[data-tab]').forEach((a) => {
      const on = a.dataset.tab === tab;
      a.classList.toggle('is-on', on);
      if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    });
    if (!S.api) return;
    if (!S.loaded[tab]) { S.loaded[tab] = true; ({ thermal: initThermal, weather: loadWeather, historical: initHistorical, sources: loadSources })[tab](); }
    if (tab === 'thermal' && S.map) setTimeout(() => S.map.invalidateSize(), 0);
  }

  // ------------------------------------------------------------------ thermal
  function pixelPolygon(lat, lon) {
    const toXY = (la, lo) => [SIN_R * lo * Math.PI / 180 * Math.cos(la * Math.PI / 180), SIN_R * la * Math.PI / 180];
    const toLL = (x, y) => { const la = y / SIN_R; return [la * 180 / Math.PI, (x / (SIN_R * Math.cos(la))) * 180 / Math.PI]; };
    const [x, y] = toXY(lat, lon), h = CELL / 2;
    return [toLL(x - h, y + h), toLL(x + h, y + h), toLL(x + h, y - h), toLL(x - h, y - h)];
  }

  async function initThermal() {
    const { GIBS_CRS, GibsLayer, WORLD_BOUNDS } = window.FirelineGibs;
    S.map = L.map('thMap', { crs: GIBS_CRS, minZoom: 3, maxZoom: 11, zoomSnap: 0.25, maxBounds: WORLD_BOUNDS, attributionControl: true });
    L.control.scale({ imperial: false }).addTo(S.map);
    S.map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
    const ds = await api('/api/environment/datasets').catch(() => null);
    const reg = ds ? ds.region : { west: 76.45, south: 11.15, east: 76.95, north: 11.55 };
    S.region = reg;
    S.map.fitBounds([[reg.south, reg.west], [reg.north, reg.east]], { padding: [16, 16] });
    L.rectangle([[reg.south, reg.west], [reg.north, reg.east]], { color: '#e8a15c', weight: 1.5, dashArray: '4 4', fill: false, interactive: false }).addTo(S.map);
    try {
      const cat = await api('/api/satellite/imagery/products', { timeoutMs: 120000 });
      const base = cat.products.find((p) => p.id === 'VIIRS_NOAA20_CorrectedReflectance_TrueColor' && p.available);
      if (base) {
        new GibsLayer((c) => `${S.api}/api/satellite/imagery/tiles/${base.id}/${base.latest_date}/${c.z}/${c.y}/${c.x}`,
          { maxNativeZoom: base.max_level, opacity: 0.85, attribution: `Base: NASA GIBS ${base.name} ${base.latest_date}` }).addTo(S.map);
      }
    } catch (_) { /* base imagery optional context; LST pixels still render */ }
    S.map.attributionControl.addAttribution('LST: NASA LP DAAC MODIS v6.1 via ORNL DAAC');
    await loadThermalPeriods();
  }

  async function loadThermalPeriods(refresh = true) {
    const view = $('view-thermal');
    setBusy(view, true);
    $('thMapNote').textContent = 'Retrieving MODIS land surface temperature from NASA (ORNL DAAC)… the first retrieval can take a minute or two.';
    try {
      const r = await api(`/api/environment/thermal/periods?${qs({ product: S.th.product, part: S.th.part, quality: S.th.quality, refresh })}`, { timeoutMs: 420000 });
      S.th.periods = r.periods;
      $('thProductNote').textContent = `${r.product_info.title}. DOI ${r.product_info.doi}. ${r.product_info.note || ''}`.trim();
      const sel = $('thPeriod');
      sel.replaceChildren();
      [...r.periods].reverse().forEach((p) => {
        sel.appendChild(new Option(`${p.start.slice(0, 10)} – ${p.end.slice(0, 10)} · ${Math.round(p.valid_fraction * 100)}% valid`, p.start));
      });
      if (!r.periods.length) sel.appendChild(new Option('No composites stored', ''));
      const keep = r.periods.find((p) => p.start === S.th.period);
      const best = [...r.periods].reverse().find((p) => p.valid_fraction >= 0.3) || r.periods[r.periods.length - 1];
      S.th.period = keep ? keep.start : best && best.start;
      sel.value = S.th.period || '';
      const failed = (r.collected || []).filter((c) => c.error);
      banner(failed.length ? `Thermal retrieval problem: ${failed.map((c) => `${c.product_id}: ${c.error}`).join('; ')} — showing stored data.` : '');
      renderThermalChart();
      await loadThermalPixels();
    } catch (e) {
      banner(`Thermal data unavailable: ${e.message}`);
      $('thMapNote').textContent = '';
    } finally { setBusy(view, false); }
  }

  function renderThermalChart() {
    const periods = S.th.periods;
    EnvChart.render($('thChart'), {
      times: periods.map((p) => p.start), timeMode: 'date', unit: '°C', height: 220,
      series: [{ name: `${S.th.part === 'day' ? 'Day' : 'Night'} median`, values: periods.map((p) => p.median_c), unit: '°C' }],
      tooltipExtra: (i) => [['min', periods[i].min_c == null ? 'no value' : `${periods[i].min_c} °C`],
        ['max', periods[i].max_c == null ? 'no value' : `${periods[i].max_c} °C`],
        ['valid pixels', `${periods[i].valid_pixels} of ${periods[i].pixels} (${Math.round(periods[i].valid_fraction * 100)}%)`]],
      emptyText: 'No stored composites yet.', label: 'Region median land surface temperature per 8-day composite',
    });
  }

  async function loadThermalPixels() {
    if (S.pixLayer) { S.pixLayer.remove(); S.pixLayer = null; }
    const period = S.th.period;
    const pinfo = S.th.periods.find((p) => p.start === period);
    if (!period || !pinfo) { $('thLegend').replaceChildren(); dl($('thStats'), []); return; }
    const r = await api(`/api/environment/thermal/pixels?${qs({ period, product: S.th.product, part: S.th.part })}`);
    const use = (px) => px.value_c !== null && (S.th.quality === 'all' || (S.th.quality === 'ok' && px.quality_ok) || (S.th.quality === 'good' && px.quality_flag === 'good'));
    const vals = r.pixels.filter(use).map((p) => p.value_c);
    const lo = vals.length ? Math.min(...vals) : 0, hi = vals.length ? Math.max(...vals) : 1;
    S.pixLayer = L.layerGroup().addTo(S.map);
    r.pixels.forEach((px) => {
      const ok = use(px);
      const t = hi > lo ? (px.value_c - lo) / (hi - lo) : 0.5;
      const poly = L.polygon(pixelPolygon(px.lat, px.lon), ok
        ? { stroke: false, fillColor: ramp(t), fillOpacity: 0.85 }
        : { color: '#7d8894', weight: 0.6, opacity: 0.6, fill: true, fillOpacity: 0, dashArray: '2 2' });
      poly.on('click', () => showPixel(px, ok));
      poly.addTo(S.pixLayer);
    });
    // legend
    const lg = $('thLegend'); lg.replaceChildren();
    const title = document.createElement('div'); title.className = 'env-legend-title';
    title.textContent = `Land surface temperature (${S.th.part}) · °C`;
    const bar = document.createElement('div'); bar.className = 'env-legend-bar';
    bar.style.background = `linear-gradient(90deg, ${[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => ramp(t)).join(',')})`;
    const ticks = document.createElement('div'); ticks.className = 'env-legend-ticks';
    [lo, (lo + hi) / 2, hi].forEach((v) => { const s = document.createElement('span'); s.textContent = vals.length ? `${v.toFixed(1)}°` : '—'; ticks.appendChild(s); });
    const miss = document.createElement('div'); miss.className = 'env-legend-miss';
    miss.textContent = '▢ dashed outline = no value (cloud / not produced / filtered by quality)';
    lg.append(title, bar, ticks, miss);
    $('thMapNote').textContent = `${r.count} pixels · 1 km MODIS sinusoidal grid · colour range is this period's min–max`;
    dl($('thStats'), [
      ['Composite period', `${period.slice(0, 10)} to ${pinfo.end.slice(0, 10)} (8-day mean of daily LST)`],
      ['Region median', pinfo.median_c == null ? null : `${pinfo.median_c} °C`],
      ['Region range', pinfo.min_c == null ? null : `${pinfo.min_c} °C to ${pinfo.max_c} °C`],
      ['Region mean', pinfo.mean_c == null ? null : `${pinfo.mean_c} °C`],
      ['Pixels with values', `${pinfo.valid_pixels} of ${pinfo.pixels} (${Math.round(pinfo.valid_fraction * 100)}%)`],
      ['Spatial resolution', '1 km (926.6 m sinusoidal cell)'],
      ['Retrieved', isoShort(pinfo.retrieved)],
      ['Quantity', 'Land surface (skin) temperature — not air temperature'],
    ]);
    const qb = $('thQualityBars'); qb.replaceChildren();
    const labels = { good: 'Good (QA 00)', other_quality: 'Other quality (QA 01)', not_produced_cloud: 'Not produced: cloud (QA 10)', not_produced_other: 'Not produced: other (QA 11)', missing: 'Fill value', failed_range_check: 'Failed range check' };
    Object.entries(pinfo.flags).sort((a, b) => b[1] - a[1]).forEach(([f, n]) => {
      const row = document.createElement('div'); row.className = 'env-qrow';
      const name = document.createElement('span'); name.textContent = labels[f] || f;
      const track = document.createElement('span'); track.className = 'env-qtrack';
      const fill = document.createElement('span'); fill.className = `env-qfill q-${f}`; fill.style.width = `${(n / pinfo.pixels) * 100}%`;
      track.appendChild(fill);
      const num = document.createElement('strong'); num.textContent = `${n}`;
      row.append(num, name, track); qb.appendChild(row);
    });
  }

  function showPixel(px, used) {
    const q = px.qc || {};
    dl($('thPixel'), [
      ['Value', px.value_c == null ? `No value — ${px.missing_reason || 'not produced'}` : `${px.value_c} °C (${px.kelvin} K)${used ? '' : ' · excluded by quality filter'}`],
      ['Coordinates', `${px.lat.toFixed(5)}° N, ${px.lon.toFixed(5)}° E (pixel centre)`],
      ['Mandatory QA', q.mandatory_qa ? `${q.mandatory_qa} · ${q.mandatory_qa_text}` : null],
      ['LST error', q.lst_error], ['Emissivity error', q.emissivity_error], ['Data quality', q.data_quality],
      ['Mean view time', q.mean_view_time_local_solar_h == null ? null : `${q.mean_view_time_local_solar_h} h local solar (≈ ${q.mean_view_time_utc_h} h UTC)`],
      ['Clear-sky field', q.clear_sky_raw == null ? null : `raw ${q.clear_sky_raw} (${q.clear_sky_bits_set} bits set)`],
      ['Raw value', px.raw == null ? null : `${px.raw} × 0.02 K`],
      ['Record', px.record_id],
    ]);
  }

  // ------------------------------------------------------------------ weather
  const WX_TILES = [
    ['temperature_2m', 'Air temperature (2 m)'], ['apparent_temperature', 'Feels like'], ['relative_humidity_2m', 'Relative humidity'],
    ['dew_point_2m', 'Dew point'], ['precipitation', 'Precipitation'], ['rain', 'Rain'], ['wind_speed_10m', 'Wind speed (10 m)'],
    ['wind_direction_10m', 'Wind direction'], ['wind_gusts_10m', 'Wind gusts'], ['pressure_msl', 'Pressure (sea level)'],
    ['surface_pressure', 'Surface pressure'], ['cloud_cover', 'Cloud cover'], ['shortwave_radiation', 'Solar radiation'],
  ];
  const aggText = (a) => (a || '').replace(/preceding_(\d+)s_/, (_, s) => `preceding ${Math.round(s / 60)} min `).replace('preceding_hour_', 'preceding hour ').replace(/_/g, ' ');
  const compass = (d) => ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'][Math.round(d / 22.5) % 16];

  async function loadWeather() {
    const view = $('view-weather');
    setBusy(view, true);
    try {
      const [cur, hourly, daily] = await Promise.all([
        api('/api/environment/weather/current'),
        api('/api/environment/weather/forecast?part=hourly&hours=48'),
        api('/api/environment/weather/forecast?part=daily'),
      ]);
      banner(cur.refresh && cur.refresh.error ? `Open-Meteo refresh failed (${cur.refresh.error}); showing data retrieved ${fmtAge(cur.refresh.age_s)}.` : '', 'warn');
      $('wxMeta').textContent = `Valid ${isoShort(cur.valid_time_utc)} · retrieved ${isoShort(cur.retrieval_time_utc)} · grid cell ${cur.latitude.toFixed(3)}° N, ${cur.longitude.toFixed(3)}° E · ${cur.note}`;
      const tiles = $('wxTiles'); tiles.replaceChildren();
      WX_TILES.forEach(([k, label]) => {
        const v = cur.variables[k];
        const t = document.createElement('div'); t.className = 'env-tile'; t.dataset.var = k;
        const l = document.createElement('div'); l.className = 'env-tile-label'; l.textContent = label;
        const n = document.createElement('div'); n.className = 'env-tile-value';
        n.textContent = !v || v.value == null ? 'Not available' : k === 'wind_direction_10m' ? `${Math.round(v.value)}° ${compass(v.value)}` : `${v.value} ${v.unit}`;
        const a = document.createElement('div'); a.className = 'env-tile-agg';
        a.textContent = !v ? '' : k === 'wind_direction_10m' ? 'direction as reported' : aggText(v.aggregation);
        t.append(l, n, a); tiles.appendChild(t);
      });
      const H = hourly.series, T = hourly.times_utc;
      EnvChart.render($('wxTemp'), { times: T, unit: '°C', series: [
        { name: 'Air temp', values: H.temperature_2m || [] }, { name: 'Feels like', values: H.apparent_temperature || [] }, { name: 'Dew point', values: H.dew_point_2m || [] }] });
      EnvChart.render($('wxRain'), { times: T, unit: 'mm', kind: 'bar', series: [{ name: 'Precipitation (preceding hour)', values: H.precipitation || [] }] });
      EnvChart.render($('wxWind'), { times: T, unit: 'm/s', yMin: 0, series: [{ name: 'Wind speed', values: H.wind_speed_10m || [] }, { name: 'Gusts', values: H.wind_gusts_10m || [] }] });
      EnvChart.render($('wxHum'), { times: T, unit: '%', yMin: 0, yMax: 100, series: [{ name: 'Humidity', values: H.relative_humidity_2m || [] }, { name: 'Cloud cover', values: H.cloud_cover || [] }] });
      $('wxDailyNote').textContent = `${daily.temporal_resolution || ''} · days are shown by local date; stored with UTC start and end · retrieved ${isoShort(daily.retrieval_time_utc)}`;
      const D = daily.series, tbl = $('wxDaily'); tbl.replaceChildren();
      const cols = [['Date', null], ['Max °C', 'temperature_2m_max'], ['Min °C', 'temperature_2m_min'], ['Precip mm', 'precipitation_sum'], ['Rain mm', 'rain_sum'],
        ['Precip hours', 'precipitation_hours'], ['Wind max m/s', 'wind_speed_10m_max'], ['Gust max m/s', 'wind_gusts_10m_max'], ['Dominant dir', 'wind_direction_10m_dominant'], ['Solar MJ/m²', 'shortwave_radiation_sum']];
      const thead = document.createElement('thead'); const hr = document.createElement('tr');
      cols.forEach(([h]) => { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); });
      thead.appendChild(hr); tbl.appendChild(thead);
      const tb = document.createElement('tbody');
      daily.times_utc.forEach((t, i) => {
        const tr = document.createElement('tr');
        cols.forEach(([, k]) => {
          const td = document.createElement('td');
          if (!k) td.textContent = daily.local_dates[i] || t.slice(0, 10);
          else { const v = (D[k] || [])[i]; td.textContent = v == null ? '—' : k === 'wind_direction_10m_dominant' ? `${v}° ${compass(v)}` : String(v); }
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
    } catch (e) {
      banner(`Weather unavailable: ${e.message}`);
    } finally { setBusy(view, false); }
  }

  // ------------------------------------------------------------------ historical
  const HI_VARS = [['temperature_2m', 'Air temperature (2 m)'], ['relative_humidity_2m', 'Relative humidity'], ['dew_point_2m', 'Dew point'],
    ['apparent_temperature', 'Apparent temperature'], ['precipitation', 'Precipitation'], ['rain', 'Rain'], ['wind_speed_10m', 'Wind speed (10 m)'],
    ['wind_direction_10m', 'Wind direction'], ['wind_gusts_10m', 'Wind gusts'], ['pressure_msl', 'Pressure (sea level)'],
    ['surface_pressure', 'Surface pressure'], ['cloud_cover', 'Cloud cover'], ['shortwave_radiation', 'Solar radiation']];
  const dayStr = (d) => d.toISOString().slice(0, 10);

  function setHiRange(days) {
    const end = new Date(Date.now() - 86400e3);
    const start = new Date(end.getTime() - (days - 1) * 86400e3);
    $('hiStart').value = dayStr(start); $('hiEnd').value = dayStr(end);
    document.querySelectorAll('[data-days]').forEach((b) => { const on = Number(b.dataset.days) === days; b.classList.toggle('is-on', on); b.setAttribute('aria-checked', String(on)); });
  }

  function initHistorical() {
    const sel = $('hiVar');
    HI_VARS.forEach(([k, l]) => sel.appendChild(new Option(l, k)));
    $('hiEnd').max = dayStr(new Date(Date.now() - 86400e3));
    setHiRange(30);
    loadHistorical();
  }

  async function loadHistorical() {
    const start = $('hiStart').value, end = $('hiEnd').value, model = $('hiModel').value, variable = $('hiVar').value;
    if (!start || !end || start > end) { banner('Choose a valid date range (start on or before end).'); return; }
    const params = { dataset: 'historical', products: model, start, end };
    $('hiCsv').href = `${S.api}${FirelinePlace.url(`/api/environment/export?${qs({ ...params, format: 'csv' })}`)}`;
    $('hiParquet').href = `${S.api}${FirelinePlace.url(`/api/environment/export?${qs({ ...params, format: 'parquet' })}`)}`;
    const view = $('view-historical');
    setBusy(view, true);
    try {
      const r = await api(`/api/environment/historical?${qs({ start, end, model, variables: variable })}`, { timeoutMs: 180000 });
      banner('');
      const label = HI_VARS.find(([k]) => k === variable)[1];
      const u = r.units[variable] || {};
      $('hiTitle').textContent = `${label} · ${model === 'era5' ? 'ERA5' : 'ERA5-Land'} reanalysis`;
      $('hiMeta').textContent = r.latitude == null ? '' : `Hourly, UTC · grid cell ${r.latitude}° N, ${r.longitude}° E · ${r.spatial_resolution} · ${aggText(u.aggregation)} · retrieved ${isoShort(r.retrieval_time_utc)} · ${r.source}`;
      EnvChart.render($('hiChart'), { times: r.times_utc, unit: u.unit || '', height: 260, kind: ['precipitation', 'rain'].includes(variable) ? 'bar' : 'line',
        series: [{ name: label, values: r.series[variable] || [] }], emptyText: 'No values for this variable in this range (see missing-data note).' });
      const miss = r.missing_counts[variable] || 0;
      $('hiMissing').textContent = miss ? `${miss} of ${r.times_utc.length} hours have no value (${r.missing_reasons.join('; ')}). Gaps are left empty, never filled.` : 'No missing hours in this range.';
    } catch (e) {
      banner(`Historical data unavailable: ${e.message}`);
    } finally { setBusy(view, false); }
  }

  // ------------------------------------------------------------------ sources
  async function loadSources() {
    const view = $('view-sources');
    setBusy(view, true);
    try {
      const [ds, src] = await Promise.all([api('/api/environment/datasets'), api('/api/environment/sources')]);
      const r = ds.region;
      $('srcRegion').textContent = `Monitoring region W ${r.west}, S ${r.south}, E ${r.east}, N ${r.north} · point weather at ${ds.point.latitude}° N, ${ds.point.longitude}° E (region centre; Open-Meteo returns the nearest model grid cell)`;
      const t = $('srcTable'); t.replaceChildren();
      const head = ['Category', 'Product', 'Kind', 'Variables', 'Geographic coverage', 'Observation period (UTC)', 'Resolution', 'Last retrieval', 'Freshness', 'Records', 'Quality', 'Export'];
      const thead = document.createElement('thead'); const tr = document.createElement('tr');
      head.forEach((h) => { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); });
      thead.appendChild(tr); t.appendChild(thead);
      const tb = document.createElement('tbody');
      if (!ds.datasets.length) {
        const row = document.createElement('tr'); const td = document.createElement('td'); td.colSpan = head.length;
        td.textContent = 'Nothing collected yet. Use "Collect now" below.'; row.appendChild(td); tb.appendChild(row);
      }
      ds.datasets.forEach((d) => {
        const row = document.createElement('tr');
        const okPct = d.records ? Math.round((d.quality_ok / d.records) * 100) : 0;
        const cells = [
          d.dataset.replace(/_/g, ' '), d.product_id, d.record_kind.replace(/_/g, ' '),
          d.variables.length > 3 ? `${d.variables.slice(0, 3).join(', ')} +${d.variables.length - 3}` : d.variables.join(', '),
          d.locations > 1 ? `${d.locations} locations · ${d.south.toFixed(3)}–${d.north.toFixed(3)}° N, ${d.west.toFixed(3)}–${d.east.toFixed(3)}° E` : `${d.north.toFixed(3)}° N, ${d.east.toFixed(3)}° E`,
          `${isoShort(d.first_obs)} → ${isoShort(d.last_obs)}`, `${d.spatial_resolution} · ${d.temporal_resolution}`,
          `${isoShort(d.last_success_utc)}${d.last_error ? ` · last attempt failed: ${d.last_error}` : ''}`,
          `${d.freshness.state.replace('_', ' ')} (${fmtAge(d.freshness.age_s)})`,
          `${d.records.toLocaleString()} (${d.missing.toLocaleString()} missing)`,
          d.record_kind === 'imagery_reference' ? 'references' : `${okPct}% pass · ${Object.entries(d.quality_flags).map(([k, v]) => `${k} ${v}`).join(', ')}`,
        ];
        cells.forEach((c, i) => { const td = document.createElement('td'); td.textContent = c; if (i === 8) td.dataset.fresh = d.freshness.state; row.appendChild(td); });
        const ex = document.createElement('td');
        ['csv', 'parquet'].forEach((f) => {
          const a = document.createElement('a'); a.className = 'env-link'; a.textContent = f.toUpperCase();
          a.href = `${S.api}${FirelinePlace.url(`/api/environment/export?${qs({ dataset: d.dataset, products: d.product_id, format: f })}`)}`;
          a.setAttribute('download', ''); ex.appendChild(a); ex.appendChild(document.createTextNode(' '));
        });
        row.appendChild(ex); tb.appendChild(row);
      });
      t.appendChild(tb);
      const rt = $('srcRetr'); rt.replaceChildren();
      const h2 = document.createElement('tr');
      ['Source', 'Dataset / product', 'Last attempt', 'Result'].forEach((h) => { const th = document.createElement('th'); th.textContent = h; h2.appendChild(th); });
      const th2 = document.createElement('thead'); th2.appendChild(h2); rt.appendChild(th2);
      const b2 = document.createElement('tbody');
      const names = Object.fromEntries(src.sources.flatMap((s) => s.datasets.map((d) => [d, s.name])));
      src.retrievals.forEach((x) => {
        const row = document.createElement('tr');
        [names[x.dataset] || x.source, `${x.dataset} · ${x.product_id}`, isoShort(x.finished_utc),
          x.ok ? `OK · ${x.records} records (${x.inserted} new, ${x.updated} updated)` : `Failed · ${x.error}`].forEach((c, i) => {
          const td = document.createElement('td'); td.textContent = c; if (i === 3) td.dataset.fresh = x.ok ? 'fresh' : 'stale'; row.appendChild(td);
        });
        b2.appendChild(row);
      });
      if (!src.retrievals.length) { const row = document.createElement('tr'); const td = document.createElement('td'); td.colSpan = 4; td.textContent = 'No retrievals yet.'; row.appendChild(td); b2.appendChild(row); }
      rt.appendChild(b2);
      $('mlSchemaLink').href = `${S.api}/api/environment/ml/schema`;
      api('/api/environment/ml/mission-inputs').then((m) => { $('mlOut').textContent = JSON.stringify({ fields: m.fields, not_provided: m.not_provided, valid_time_utc: m.valid_time_utc, record_kind: m.record_kind, source_values: m.source_values, conversions: m.conversions, provenance: m.provenance }, null, 2); })
        .catch((e) => { $('mlOut').textContent = `Mission inputs unavailable: ${e.message}`; });
    } catch (e) {
      banner(`Dataset catalogue unavailable: ${e.message}`);
    } finally { setBusy(view, false); }
  }

  async function collect(dataset, btn) {
    const out = $('collectOut');
    btn.disabled = true;
    out.textContent = `Collecting ${dataset}…`;
    let path = `/api/environment/collect/${dataset}`;
    if (dataset === 'historical') {
      const end = new Date(Date.now() - 86400e3);
      path += `?${qs({ start: dayStr(new Date(end.getTime() - 29 * 86400e3)), end: dayStr(end), model: 'era5' })}`;
    }
    try {
      const r = await api(path, { method: 'POST', timeoutMs: 600000 });
      out.textContent = r.results.map((x) => (x.error ? `${x.product_id}: FAILED ${x.error}` : `${x.dataset} · ${x.product_id}: ${x.records} records (${x.inserted} new, ${x.updated} updated, ${x.missing} missing)`)).join('\n');
      S.loaded = { sources: true };
      loadSources();
    } catch (e) {
      out.textContent = `Failed: ${e.message}`;
    } finally { btn.disabled = false; }
  }

  // ------------------------------------------------------------------ events
  function bind() {
    window.addEventListener('hashchange', () => showTab(location.hash.slice(1)));
    $('thProduct').addEventListener('change', (e) => { S.th.product = e.target.value; S.th.period = null; loadThermalPeriods(); });
    document.querySelectorAll('[data-part]').forEach((b) => b.addEventListener('click', () => {
      S.th.part = b.dataset.part;
      document.querySelectorAll('[data-part]').forEach((x) => { const on = x === b; x.classList.toggle('is-on', on); x.setAttribute('aria-checked', String(on)); });
      loadThermalPeriods(false);
    }));
    $('thPeriod').addEventListener('change', (e) => { S.th.period = e.target.value; loadThermalPixels(); });
    $('thQuality').addEventListener('change', (e) => { S.th.quality = e.target.value; loadThermalPeriods(false); });
    $('thRefresh').addEventListener('click', async () => {
      const b = $('thRefresh'); b.disabled = true;
      try { await api(`/api/environment/collect/thermal?${qs({ products: S.th.product.split('.')[0] })}`, { method: 'POST', timeoutMs: 600000 }); await loadThermalPeriods(false); }
      catch (e) { banner(`Thermal retrieval failed: ${e.message}`); } finally { b.disabled = false; }
    });
    $('wxRefresh').addEventListener('click', async () => {
      const b = $('wxRefresh'); b.disabled = true;
      try { await api('/api/environment/collect/weather_forecast', { method: 'POST' }); await loadWeather(); }
      catch (e) { banner(`Weather refresh failed: ${e.message}`); } finally { b.disabled = false; }
    });
    document.querySelectorAll('[data-days]').forEach((b) => b.addEventListener('click', () => { setHiRange(Number(b.dataset.days)); loadHistorical(); }));
    ['hiStart', 'hiEnd'].forEach((id) => $(id).addEventListener('change', () => document.querySelectorAll('[data-days]').forEach((b) => { b.classList.remove('is-on'); b.setAttribute('aria-checked', 'false'); })));
    $('hiLoad').addEventListener('click', loadHistorical);
    $('hiModel').addEventListener('change', loadHistorical);
    $('hiVar').addEventListener('change', loadHistorical);
    $('srcReload').addEventListener('click', loadSources);
    document.querySelectorAll('[data-collect]').forEach((b) => b.addEventListener('click', () => collect(b.dataset.collect, b)));
    document.querySelectorAll('[data-table-for]').forEach((b) => b.addEventListener('click', () => EnvChart.toggleTable($(b.dataset.tableFor), b)));
    let rz = null;
    window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (S.tab === 'weather' && S.loaded.weather) loadWeather(); if (S.tab === 'thermal' && S.th.periods.length) renderThermalChart(); }, 300); });
  }

  async function start() {
    bind();
    showTab(location.hash.slice(1) || 'thermal');
    S.api = await detectApi();
    if (S.api === null) {
      setApiStatus('error', 'Backend unreachable');
      banner('The FIRELINE API is not reachable. Start it with: uvicorn fireline.api:app --port 8000');
      return;
    }
    setApiStatus('connected', 'Connected');
    showTab(S.tab);
  }
  window.__env = { state: S };
  start();
})();

/* Minimal SVG time-series charts for the environmental workspace (no dependencies).
 * One y-axis per chart; nulls break lines (never interpolated); crosshair tooltip lists every
 * series; legend for >= 2 series plus end labels; a table view mirrors the plotted values. */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const SERIES = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)'];

  function niceTicks(lo, hi, n = 4) {
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo;
    const step0 = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 0.5) || 10 * mag;
    const t0 = Math.floor(lo / step) * step;
    const ticks = [];
    for (let t = t0; t <= hi + step * 0.5; t += step) ticks.push(Math.round(t * 1e6) / 1e6);
    return ticks;
  }

  const fmtTime = (iso, mode) => {
    const d = new Date(iso);
    const p = (x) => String(x).padStart(2, '0');
    if (mode === 'date') return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())}`;
    if (mode === 'short') return `${p(d.getUTCDate())}/${p(d.getUTCMonth() + 1)} ${p(d.getUTCHours())}:00`;
    return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
  };

  /**
   * render(container, {times, series:[{name, values, unit}], kind:'line'|'bar', unit, timeMode,
   *                    tooltipExtra:(i)=>[[label,value]], yMin, yMax})
   */
  function render(container, opts) {
    const { times, series, kind = 'line', unit = '', timeMode = 'datetime' } = opts;
    container.replaceChildren();
    container.classList.add('ch-root');
    const all = series.flatMap((s) => s.values).filter((v) => v !== null && v !== undefined);
    if (!times.length || !all.length) {
      const p = document.createElement('p');
      p.className = 'ch-empty';
      p.textContent = opts.emptyText || 'No values for this selection.';
      container.appendChild(p);
      container.__table = null;
      return;
    }
    const W = Math.max(280, container.clientWidth || 600);
    const H = opts.height || 200;
    const m = { l: 44, r: series.length > 1 ? 74 : 16, t: 26, b: 26 };
    let lo = opts.yMin !== undefined ? opts.yMin : Math.min(...all);
    let hi = opts.yMax !== undefined ? opts.yMax : Math.max(...all);
    if (kind === 'bar') lo = Math.min(0, lo);
    const ticks = niceTicks(lo, hi);
    lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
    const n = times.length;
    const band = (W - m.l - m.r) / n;
    const x = (i) => m.l + band * (i + 0.5);
    const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo || 1));

    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
      'aria-label': opts.label || series.map((s) => s.name).join(', ') });
    container.appendChild(svg);
    // grid + y labels
    ticks.forEach((t) => {
      el('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: 'ch-grid' }, svg);
      const lab = el('text', { x: m.l - 6, y: y(t) + 3.5, class: 'ch-axis', 'text-anchor': 'end' }, svg);
      lab.textContent = `${t}`;
    });
    const ul = el('text', { x: m.l - 6, y: 14, class: 'ch-axis', 'text-anchor': 'end' }, svg);
    ul.textContent = unit;
    // x labels (~6)
    const every = Math.max(1, Math.ceil(n / 6));
    for (let i = 0; i < n; i += every) {
      const t = el('text', { x: x(i), y: H - 8, class: 'ch-axis', 'text-anchor': 'middle' }, svg);
      t.textContent = fmtTime(times[i], timeMode === 'datetime' ? 'short' : timeMode);
    }
    // marks
    const ends = [];
    series.forEach((s, si) => {
      const color = s.color || SERIES[si];
      if (kind === 'bar') {
        const bw = Math.max(1, band / series.length - 2);
        s.values.forEach((v, i) => {
          if (v === null || v === undefined) return;
          const h = Math.max(0, y(lo) - y(v));
          const bx = x(i) - band / 2 + 1 + si * (bw + 2);
          if (h <= 0) { el('line', { x1: bx, x2: bx + bw, y1: y(lo), y2: y(lo), class: 'ch-zero' }, svg); return; }
          const r = Math.min(4, bw / 2, h);
          el('path', { d: `M${bx},${y(lo)} V${y(v) + r} Q${bx},${y(v)} ${bx + r},${y(v)} H${bx + bw - r} Q${bx + bw},${y(v)} ${bx + bw},${y(v) + r} V${y(lo)} Z`, fill: color }, svg);
        });
      } else {
        let d = '';
        let pen = false;
        s.values.forEach((v, i) => {
          if (v === null || v === undefined) { pen = false; return; }
          d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
          pen = true;
        });
        el('path', { d, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
        // isolated points (surrounded by nulls) and sparse series get markers
        s.values.forEach((v, i) => {
          if (v === null || v === undefined) return;
          const prev = s.values[i - 1], next = s.values[i + 1];
          if (n <= 24 || ((prev === null || prev === undefined) && (next === null || next === undefined))) {
            el('circle', { cx: x(i), cy: y(v), r: 4, fill: color, stroke: 'var(--surface)', 'stroke-width': 2 }, svg);
          }
        });
        if (series.length > 1) {  // end label position (dodged below)
          let li = s.values.length - 1;
          while (li >= 0 && (s.values[li] === null || s.values[li] === undefined)) li--;
          if (li >= 0) ends.push({ name: s.name, y: y(s.values[li]) });
        }
      }
    });
    // end labels, nudged apart so they never overlap (min 13 px), kept inside the plot height
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    const overflow = ends.length ? ends[ends.length - 1].y - (H - m.b) : 0;
    if (overflow > 0) ends.forEach((e) => { e.y -= overflow; });
    ends.forEach((e) => { const t = el('text', { x: W - m.r + 6, y: e.y + 3.5, class: 'ch-endlabel' }, svg); t.textContent = e.name; });
    // legend (>= 2 series)
    if (series.length > 1) {
      let lx = m.l;
      series.forEach((s, si) => {
        const color = s.color || SERIES[si];
        if (kind === 'bar') el('rect', { x: lx, y: 6, width: 10, height: 10, rx: 2, fill: color }, svg);
        else el('line', { x1: lx, x2: lx + 14, y1: 11, y2: 11, stroke: color, 'stroke-width': 2 }, svg);
        const t = el('text', { x: lx + 18, y: 15, class: 'ch-legend' }, svg);
        t.textContent = s.name;
        lx += 30 + s.name.length * 6.4;
      });
    }
    // hover: crosshair + tooltip
    const cross = el('line', { y1: m.t, y2: H - m.b, class: 'ch-cross', visibility: 'hidden' }, svg);
    const hit = el('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent', tabindex: 0 }, svg);
    const tip = document.createElement('div');
    tip.className = 'ch-tip';
    tip.hidden = true;
    container.appendChild(tip);
    const show = (i) => {
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      tip.replaceChildren();
      const head = document.createElement('div'); head.className = 'ch-tip-time';
      head.textContent = fmtTime(times[i], timeMode === 'date' ? 'date' : 'datetime');
      tip.appendChild(head);
      series.forEach((s, si) => {
        const row = document.createElement('div'); row.className = 'ch-tip-row';
        const key = document.createElement('span'); key.className = 'ch-tip-key'; key.style.background = s.color || SERIES[si];
        const val = document.createElement('strong'); const v = s.values[i];
        val.textContent = v === null || v === undefined ? 'no value' : `${v} ${s.unit || unit}`;
        const nm = document.createElement('span'); nm.textContent = s.name;
        row.append(key, val, nm); tip.appendChild(row);
      });
      (opts.tooltipExtra ? opts.tooltipExtra(i) : []).forEach(([k, v]) => {
        const row = document.createElement('div'); row.className = 'ch-tip-row ch-tip-extra';
        const val = document.createElement('strong'); val.textContent = v;
        const nm = document.createElement('span'); nm.textContent = k;
        row.append(val, nm); tip.appendChild(row);
      });
      tip.hidden = false;
      const px = (x(i) / W) * container.clientWidth;
      tip.style.left = `${Math.min(Math.max(4, px + 12), container.clientWidth - tip.offsetWidth - 4)}px`;
      tip.style.top = '4px';
    };
    let cur = n - 1;
    hit.addEventListener('pointermove', (e) => {
      const r = svg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / r.width) * W;
      cur = Math.max(0, Math.min(n - 1, Math.floor((sx - m.l) / band)));
      show(cur);
    });
    hit.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); });
    hit.addEventListener('focus', () => show(cur));
    hit.addEventListener('blur', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); });
    hit.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') { cur = Math.max(0, cur - 1); show(cur); e.preventDefault(); }
      if (e.key === 'ArrowRight') { cur = Math.min(n - 1, cur + 1); show(cur); e.preventDefault(); }
    });
    // table view data
    container.__table = { head: ['Time (UTC)', ...series.map((s) => `${s.name} (${s.unit || unit})`)],
      rows: times.map((t, i) => [fmtTime(t, timeMode === 'date' ? 'date' : 'datetime'), ...series.map((s) => (s.values[i] === null || s.values[i] === undefined ? '—' : String(s.values[i])))]) };
    if (container.__showTable) renderTable(container);
  }

  function renderTable(container) {
    const old = container.parentElement.querySelector(`.ch-table[data-for="${container.id}"]`);
    if (old) old.remove();
    if (!container.__showTable || !container.__table) return;
    const wrap = document.createElement('div');
    wrap.className = 'env-table-wrap ch-table';
    wrap.dataset.for = container.id;
    const table = document.createElement('table'); table.className = 'env-table';
    const tr = document.createElement('tr');
    container.__table.head.forEach((h) => { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); });
    const thead = document.createElement('thead'); thead.appendChild(tr); table.appendChild(thead);
    const tb = document.createElement('tbody');
    container.__table.rows.forEach((r) => {
      const row = document.createElement('tr');
      r.forEach((c) => { const td = document.createElement('td'); td.textContent = c; row.appendChild(td); });
      tb.appendChild(row);
    });
    table.appendChild(tb); wrap.appendChild(table);
    container.insertAdjacentElement('afterend', wrap);
  }

  function toggleTable(container, button) {
    container.__showTable = !container.__showTable;
    button.textContent = container.__showTable ? 'Hide table' : 'Show table';
    renderTable(container);
  }

  window.EnvChart = { render, toggleTable, fmtTime };
})();

/* THE FIRELINE — NASA GIBS EPSG:4326 imagery for Leaflet.
 *
 * GIBS_CRS: Leaflet CRS matching the GIBS EPSG:4326 WMTS tile matrix sets exactly.
 *   GIBS level z has 0.5625 / 2^z degrees per pixel, 512 px tiles, top-left corner (-180, 90)
 *   (values from the live WMTSCapabilities.xml). With Leaflet's scale(z) = 256 * 2^z, the
 *   transformation (1/144, 1.25, -1/144, 0.625) gives  x = (lon + 180) * 2^z / 0.5625  and
 *   y = (90 - lat) * 2^z / 0.5625, so Leaflet zoom z == GIBS TileMatrix z and Leaflet tile
 *   (x, y) == GIBS (TileCol, TileRow). No reprojection: imagery and WGS-84 coordinates share
 *   one linear plate carree transform.
 *
 * GibsLayer: a GridLayer whose tiles are loaded with fetch() through the backend proxy, so it can
 *   (a) cancel requests for tiles that leave the view (AbortController), (b) know the real HTTP
 *   outcome of every tile (rendered / no imagery (404) / failed) and the proxy cache state, and
 *   (c) keep the canvas readable (blob: URLs are same-origin) for rendered-pixel verification.
 *   Missing tiles are left empty: no placeholder image is ever drawn.
 */
(function (global) {
  'use strict';
  const L = global.L;

  const GIBS_CRS = L.extend({}, L.CRS.EPSG4326, {
    code: 'EPSG:4326',
    transformation: new L.Transformation(1 / 144, 1.25, -1 / 144, 0.625),
  });

  const WORLD_BOUNDS = L.latLngBounds([-90, -180], [90, 180]);

  const GibsLayer = L.GridLayer.extend({
    options: {
      tileSize: 512,
      bounds: WORLD_BOUNDS,
      noWrap: true,
      keepBuffer: 1,
      updateWhenZooming: false,
      className: 'gibs-layer',
    },

    // urlFor(coords) -> string. coords.z is the (clamped) native GIBS level.
    initialize(urlFor, options) {
      L.setOptions(this, options);
      this._urlFor = urlFor;
      this._tiles2 = new Map(); // key -> {status, el, ctrl, url, cache, fetchedAt, objectUrl}
      this._generation = 0;
      this.on('tileunload', this._onUnload, this);
    },

    setUrlFunction(urlFor) {
      this._urlFor = urlFor;
      this._generation += 1;
      this._abortAll();
      this.redraw();
      this._emit();
    },

    createTile(coords, done) {
      const img = document.createElement('img');
      img.alt = '';
      img.setAttribute('role', 'presentation');
      img.decoding = 'async';
      const key = this._tileCoordsToKey(coords);
      const url = this._urlFor(coords);
      const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
      const rec = { status: 'loading', el: img, ctrl, url, cache: null, fetchedAt: null, objectUrl: null, upstream: null, gen: this._generation };
      this._tiles2.set(key, rec);
      img.dataset.tileKey = key;
      img.dataset.tileStatus = 'loading';
      this._emit();

      fetch(url, ctrl ? { signal: ctrl.signal } : {})
        .then(async (resp) => {
          if (rec.gen !== this._generation || this._tiles2.get(key) !== rec) return;
          rec.cache = resp.headers.get('X-Imagery-Cache');
          rec.fetchedAt = resp.headers.get('X-Imagery-Fetched-At');
          rec.upstream = resp.headers.get('X-Imagery-Upstream');
          if (resp.status === 404) {
            let code = 'tile_not_found';
            try { code = (await resp.json()).code || code; } catch (_) { /* ignore */ }
            this._finish(key, rec, code === 'tile_not_found' ? 'missing' : 'error', new Error(code), done);
            return;
          }
          if (!resp.ok) {
            let detail = `HTTP ${resp.status}`;
            try { detail = (await resp.json()).detail || detail; } catch (_) { /* ignore */ }
            rec.error = detail;
            this._finish(key, rec, 'error', new Error(detail), done);
            return;
          }
          const blob = await resp.blob();
          if (rec.gen !== this._generation || this._tiles2.get(key) !== rec) return;
          rec.objectUrl = URL.createObjectURL(blob);
          img.onload = () => this._finish(key, rec, rec.cache === 'stale' ? 'stale' : 'ok', null, done);
          img.onerror = () => { rec.error = 'Image could not be decoded'; this._finish(key, rec, 'error', new Error('decode'), done); };
          img.src = rec.objectUrl;
        })
        .catch((err) => {
          if (err && err.name === 'AbortError') return; // obsolete tile, already unloaded
          if (this._tiles2.get(key) !== rec) return;
          rec.error = 'Network error reaching the backend';
          this._finish(key, rec, 'error', err instanceof Error ? err : new Error(String(err)), done);
        });
      return img;
    },

    _finish(key, rec, status, err, done) {
      rec.status = status;
      rec.el.dataset.tileStatus = status;
      if (status === 'ok' || status === 'stale') this._lastOkAt = new Date();
      done(err, rec.el);
      this._emit();
    },

    _onUnload(e) {
      const key = e.tile && e.tile.dataset ? e.tile.dataset.tileKey : null;
      const rec = key ? this._tiles2.get(key) : null;
      if (!rec || rec.el !== e.tile) return;
      if (rec.status === 'loading' && rec.ctrl) rec.ctrl.abort();
      if (rec.objectUrl) URL.revokeObjectURL(rec.objectUrl);
      this._tiles2.delete(key);
      this._emit();
    },

    _abortAll() {
      for (const rec of this._tiles2.values()) {
        if (rec.status === 'loading' && rec.ctrl) rec.ctrl.abort();
        if (rec.objectUrl) URL.revokeObjectURL(rec.objectUrl);
      }
      this._tiles2.clear();
    },

    onRemove(map) {
      this._abortAll();
      L.GridLayer.prototype.onRemove.call(this, map);
      this._emit();
    },

    _emit() {
      if (this._emitPending) return;
      this._emitPending = true;
      Promise.resolve().then(() => {
        this._emitPending = false;
        this.fire('tilestatus', this.getStats());
      });
    },

    getStats() {
      const s = { total: 0, loading: 0, ok: 0, stale: 0, missing: 0, error: 0, cacheHit: 0, cacheMiss: 0, errors: [], upstreamHosts: [], lastOkAt: this._lastOkAt || null };
      const hosts = new Set();
      for (const rec of this._tiles2.values()) {
        s.total += 1;
        s[rec.status] += 1;
        if (rec.status === 'ok' || rec.status === 'stale') {
          if (rec.cache === 'hit') s.cacheHit += 1;
          if (rec.cache === 'miss') s.cacheMiss += 1;
          if (rec.upstream) { try { hosts.add(new URL(rec.upstream).host); } catch (_) { /* ignore */ } }
        }
        if (rec.status === 'error' && rec.error && s.errors.length < 3 && !s.errors.includes(rec.error)) s.errors.push(rec.error);
      }
      s.upstreamHosts = Array.from(hosts);
      return s;
    },

    // Exact decoded pixels of a loaded tile at its own (native) resolution, cached per tile.
    _imageData(rec) {
      if (!rec.imageData) {
        const c = document.createElement('canvas');
        c.width = rec.el.naturalWidth; c.height = rec.el.naturalHeight;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(rec.el, 0, 0);
        rec.imageData = ctx.getImageData(0, 0, c.width, c.height);
      }
      return rec.imageData;
    },

    _loadedRec(x, y, z) {
      const rec = this._tiles2.get(`${x}:${y}:${z}`);
      return rec && (rec.status === 'ok' || rec.status === 'stale') && rec.el.complete && rec.el.naturalWidth > 0 ? rec : null;
    },

    // RGBA of the source pixel under a lat/lng, read from the tile image (no screen scaling).
    sampleAt(latlng) {
      const z = this._tileZoom;
      if (!this._map || z === undefined || z === null) return { status: 'none' };
      const p = this._map.project(latlng, z);
      const tx = Math.floor(p.x / 512), ty = Math.floor(p.y / 512);
      const raw = this._tiles2.get(`${tx}:${ty}:${z}`);
      if (!raw) return { status: 'none' };
      const rec = this._loadedRec(tx, ty, z);
      if (!rec) return { status: raw.status };
      const id = this._imageData(rec);
      const px = Math.min(id.width - 1, Math.floor(p.x) - tx * 512);
      const py = Math.min(id.height - 1, Math.floor(p.y) - ty * 512);
      const i = (py * id.width + px) * 4;
      return { status: 'ok', rgba: [id.data[i], id.data[i + 1], id.data[i + 2], id.data[i + 3]], level: z };
    },

    // Visit every source pixel of the loaded tiles inside a lat/lng bounds (current tile level).
    // visit(r, g, b, a) is called per pixel; returns {level, pixels, missingTiles}.
    forEachPixelIn(bounds, visit) {
      const z = this._tileZoom;
      if (!this._map || z === undefined || z === null) return null;
      const nw = this._map.project(bounds.getNorthWest(), z);
      const se = this._map.project(bounds.getSouthEast(), z);
      const out = { level: z, pixels: 0, missingTiles: 0 };
      for (let ty = Math.floor(nw.y / 512); ty <= Math.floor((se.y - 1e-6) / 512); ty++) {
        for (let tx = Math.floor(nw.x / 512); tx <= Math.floor((se.x - 1e-6) / 512); tx++) {
          const rec = this._loadedRec(tx, ty, z);
          if (!rec) { out.missingTiles += 1; continue; }
          const id = this._imageData(rec);
          const x0 = Math.max(0, Math.floor(nw.x) - tx * 512), x1 = Math.min(id.width - 1, Math.ceil(se.x) - 1 - tx * 512);
          const y0 = Math.max(0, Math.floor(nw.y) - ty * 512), y1 = Math.min(id.height - 1, Math.ceil(se.y) - 1 - ty * 512);
          const d = id.data;
          for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) {
              const i = (y * id.width + x) * 4;
              visit(d[i], d[i + 1], d[i + 2], d[i + 3]);
              out.pixels += 1;
            }
          }
        }
      }
      return out;
    },

    // Loaded tile <img> elements with their on-screen rectangles (for pixel measurement).
    renderedTiles() {
      const out = [];
      for (const rec of this._tiles2.values()) {
        if ((rec.status === 'ok' || rec.status === 'stale') && rec.el.complete && rec.el.naturalWidth > 0) out.push(rec.el);
      }
      return out;
    },
  });

  /* Measure what is actually drawn inside a screen rectangle (map-container pixels) by compositing
   * the decoded tile images into an offscreen canvas. Returns the fraction of pixels that carry
   * imagery (opaque and not pure black, which GIBS uses for "not observed"), and the mean colour.
   * clip: optional {xMin, xMax} in container px to restrict to part of the view (swipe compare). */
  function measureRendered(map, layers, rect, clip) {
    const container = map.getContainer();
    const cb = container.getBoundingClientRect();
    const scale = 0.5;
    const w = Math.max(1, Math.round(rect.width * scale));
    const h = Math.max(1, Math.round(rect.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    for (const layer of layers) {
      const pane = layer.getPane ? layer.getPane() : null;
      if (pane && pane.style.display === 'none') continue;
      const op = parseFloat(layer.options.opacity == null ? 1 : layer.options.opacity);
      ctx.globalAlpha = Number.isFinite(op) ? op : 1;
      for (const img of layer.renderedTiles()) {
        const r = img.getBoundingClientRect();
        ctx.drawImage(img, (r.left - cb.left - rect.x) * scale, (r.top - cb.top - rect.y) * scale, r.width * scale, r.height * scale);
      }
    }
    ctx.globalAlpha = 1;
    const data = ctx.getImageData(0, 0, w, h).data;
    let n = 0, valid = 0, sr = 0, sg = 0, sb = 0;
    const x0 = clip ? Math.max(0, Math.floor((clip.xMin - rect.x) * scale)) : 0;
    const x1 = clip ? Math.min(w, Math.ceil((clip.xMax - rect.x) * scale)) : w;
    for (let y = 0; y < h; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * w + x) * 4;
        n += 1;
        if (data[i + 3] > 0 && (data[i] + data[i + 1] + data[i + 2]) > 15) {
          valid += 1; sr += data[i]; sg += data[i + 1]; sb += data[i + 2];
        }
      }
    }
    return {
      pixels: n,
      validFraction: n ? valid / n : 0,
      meanRgb: valid ? [Math.round(sr / valid), Math.round(sg / valid), Math.round(sb / valid)] : null,
    };
  }

  global.FirelineGibs = { GIBS_CRS, GibsLayer, WORLD_BOUNDS, measureRendered };
})(window);

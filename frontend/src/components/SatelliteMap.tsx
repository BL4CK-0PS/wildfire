import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEFAULT_BBOX,
  adjacentDate,
  chooseMatrix,
  fitView,
  getImageryCatalog,
  tileUrl,
  visibleTiles,
  zoomAt,
  type Hotspot,
  type ImageryProduct,
  type MapView,
  type Bbox,
} from "../lib/satellite";

const SIZE = 640;
const TILE_LIMIT = 300;

function isMostlyBlack(ctx: CanvasRenderingContext2D): boolean {
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  let lit = 0;
  let total = 0;
  for (let i = 0; i < data.length; i += 4 * 97) {
    total++;
    if (data[i]! + data[i + 1]! + data[i + 2]! > 60) lit++;
  }
  return lit / total < 0.05;
}

interface SatelliteMapProps {
  base: string;
  available: boolean;
  hotspots: Hotspot[];
  bbox: Bbox | undefined;
}

/** NASA GIBS imagery with FIRMS detections at their original WGS-84 coordinates. */
export function SatelliteMap({ base, available, hotspots, bbox = DEFAULT_BBOX }: SatelliteMapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tiles = useRef(new Map<string, HTMLImageElement>());
  const failed = useRef(new Set<string>());
  const drag = useRef<{ x: number; y: number } | null>(null);
  const [products, setProducts] = useState<ImageryProduct[]>([]);
  const [productId, setProductId] = useState<string | null>(null);
  const [date, setDate] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tileVersion, setTileVersion] = useState(0);
  const [view, setView] = useState<MapView>(() => fitView(bbox, SIZE, SIZE));
  const product = useMemo(() => products.find((p) => p.id === productId), [products, productId]);

  useEffect(() => {
    if (!available) return;
    let cancelled = false;
    getImageryCatalog(base)
      .then((c) => {
        if (cancelled) return;
        const usable = c.products.filter((p) => p.available);
        setProducts(usable);
        const first = usable.find((p) => p.id === c.default_product) ?? usable[0];
        setProductId(first?.id ?? null);
        setDate(first?.latest_date ?? null);
        setError(first ? null : "No imagery product is currently listed by NASA GIBS.");
      })
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [available, base]);

  const loadTile = useCallback(
    (url: string) => {
      const cached = tiles.current.get(url);
      if (cached) return cached;
      const img = new Image();
      img.onload = () => setTileVersion((v) => v + 1);
      img.onerror = () => {
        failed.current.add(url);
        setTileVersion((v) => v + 1);
      };
      img.src = url;
      tiles.current.set(url, img);
      if (tiles.current.size > TILE_LIMIT) {
        tiles.current.delete(tiles.current.keys().next().value!);
      }
      return img;
    },
    [],
  );

  const [missing, setMissing] = useState(0);
  const [blank, setBlank] = useState(false);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#05070a";
    ctx.fillRect(0, 0, SIZE, SIZE);

    let bad = 0;
    let pending = 0;
    let drawn = 0;
    const matrix = product?.tile_matrices && chooseMatrix(product.tile_matrices, view.dpp);
    if (available && product && matrix && date) {
      for (const t of visibleTiles(matrix, view, SIZE, SIZE)) {
        const url = tileUrl(base, product.id, date, t.z, t.row, t.col);
        const img = loadTile(url);
        if (failed.current.has(url)) bad++;
        else if (img.complete && img.naturalWidth) {
          ctx.drawImage(img, t.x, t.y, t.size, t.size);
          drawn++;
        } else pending++;
      }
    }
    setMissing(bad);
    // GIBS renders not-yet-observed areas as black. Measure before overlays are drawn.
    setBlank(drawn > 0 && pending === 0 && isMostlyBlack(ctx));

    const west = view.cx - (view.dpp * SIZE) / 2;
    const north = view.cy + (view.dpp * SIZE) / 2;
    const x = (lon: number) => (lon - west) / view.dpp;
    const y = (lat: number) => (north - lat) / view.dpp;

    ctx.strokeStyle = "#ffc478";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 5]);
    ctx.strokeRect(x(bbox.west), y(bbox.north), x(bbox.east) - x(bbox.west), y(bbox.south) - y(bbox.north));
    ctx.setLineDash([]);

    for (const h of hotspots) {
      ctx.beginPath();
      ctx.arc(x(h.longitude), y(h.latitude), 5, 0, Math.PI * 2);
      ctx.fillStyle = h.confidence === "h" ? "#ff4d2e" : h.confidence === "l" ? "#e0b15a" : "#ff8a3d";
      ctx.fill();
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }, [available, base, bbox, date, hotspots, loadTile, product, tileVersion, view]);

  const canvasPoint = (e: { clientX: number; clientY: number }) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { x: ((e.clientX - rect.left) * SIZE) / rect.width, y: ((e.clientY - rect.top) * SIZE) / rect.height };
  };
  const zoom = (factor: number, px = SIZE / 2, py = SIZE / 2) =>
    setView((v) => zoomAt(v, factor, px, py, SIZE, SIZE));
  const step = (dir: -1 | 1) => {
    const next = product?.date_ranges && date ? adjacentDate(product.date_ranges, date, dir) : null;
    if (next) setDate(next);
  };

  return (
    <div className="sat-map">
      <div className="btn-row compact">
        <select
          aria-label="Imagery product"
          value={productId ?? ""}
          disabled={!products.length}
          onChange={(e) => {
            const p = products.find((x) => x.id === e.target.value);
            setProductId(e.target.value);
            setDate(p?.latest_date ?? null);
          }}
        >
          {!products.length && <option value="">No imagery catalog</option>}
          {products.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        <button className="btn" type="button" aria-label="Previous imagery date" onClick={() => step(-1)}>
          ◀
        </button>
        <span className="pill pill-muted">{date ?? "no date"}</span>
        <button className="btn" type="button" aria-label="Next imagery date" onClick={() => step(1)}>
          ▶
        </button>
        <button className="btn" type="button" aria-label="Zoom in" onClick={() => zoom(0.6)}>
          +
        </button>
        <button className="btn" type="button" aria-label="Zoom out" onClick={() => zoom(1 / 0.6)}>
          −
        </button>
        <button className="btn" type="button" onClick={() => setView(fitView(bbox, SIZE, SIZE))}>
          Nilgiris
        </button>
      </div>
      <canvas
        ref={canvasRef}
        width={SIZE}
        height={SIZE}
        tabIndex={0}
        aria-label="Satellite map: NASA GIBS imagery with NASA FIRMS hotspots. Drag to pan, plus and minus to zoom."
        onWheel={(e) => {
          const p = canvasPoint(e);
          zoom(e.deltaY > 0 ? 1.25 : 0.8, p.x, p.y);
        }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = canvasPoint(e);
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          const p = canvasPoint(e);
          const dx = p.x - drag.current.x;
          const dy = p.y - drag.current.y;
          drag.current = p;
          setView((v) => ({ ...v, cx: v.cx - dx * v.dpp, cy: v.cy + dy * v.dpp }));
        }}
        onPointerUp={() => (drag.current = null)}
        onKeyDown={(e) => {
          if (e.key === "+" || e.key === "=") zoom(0.6);
          else if (e.key === "-") zoom(1 / 0.6);
          else if (e.key.startsWith("Arrow")) {
            e.preventDefault();
            const d = 60;
            setView((v) => ({
              ...v,
              cx: v.cx + (e.key === "ArrowLeft" ? -d : e.key === "ArrowRight" ? d : 0) * v.dpp,
              cy: v.cy + (e.key === "ArrowDown" ? -d : e.key === "ArrowUp" ? d : 0) * v.dpp,
            }));
          }
        }}
      />
      <p className="hint" role="status">
        {!available
          ? "Backend offline: no imagery or detections are shown."
          : error ?? `Imagery: NASA GIBS. Dots: ${hotspots.length} FIRMS detection(s), not simulation cells.`}
        {missing > 0 && ` ${missing} tile(s) unavailable for this date.`}
        {blank && ` NASA has no imagery over this view for ${date} yet — press ◀ for an earlier date.`}
      </p>
    </div>
  );
}

import { useEffect, useRef } from "react";
import type {
  CellCoord,
  LayerVisibility,
  ScenarioPreset,
  SimulationFrame,
} from "../types/fireline";
import {
  CELL_PX,
  GRID_SIZE,
  cellIdx,
  clamp,
  computeLocalRiskMap,
  describeBurnState,
  unitColor,
  unitGlyph,
} from "../lib/normalizers";

interface GridCanvasProps {
  frame: SimulationFrame | null;
  scenario: ScenarioPreset | null;
  layers: LayerVisibility;
  selectedCell: CellCoord | null;
  hoverCell: CellCoord | null;
  onHoverCell: (cell: CellCoord | null) => void;
  onSelectCell: (cell: CellCoord) => void;
}

const CANVAS_SIZE = GRID_SIZE * CELL_PX;

function colorForTerrain(elev: number, minE: number, maxE: number): [number, number, number] {
  const t = (elev - minE) / Math.max(1, maxE - minE);
  return [
    Math.round(58 + 50 * t),
    Math.round(74 + 45 * (1 - Math.abs(t - 0.5) * 0.8)),
    Math.round(52 + 25 * (1 - t)),
  ];
}

function drawCellHighlight(
  ctx: CanvasRenderingContext2D,
  r: number,
  c: number,
  color: string,
  thick: boolean,
) {
  const x = c * CELL_PX;
  const y = r * CELL_PX;
  ctx.strokeStyle = color;
  ctx.lineWidth = thick ? 2 : 1;
  ctx.strokeRect(x + 0.5, y + 0.5, CELL_PX - 1, CELL_PX - 1);
}

export function GridCanvas({
  frame,
  scenario,
  layers,
  selectedCell,
  hoverCell,
  onHoverCell,
  onSelectCell,
}: GridCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!baseCanvasRef.current) {
      const off = document.createElement("canvas");
      off.width = CANVAS_SIZE;
      off.height = CANVAS_SIZE;
      baseCanvasRef.current = off;
    }
    const baseCanvas = baseCanvasRef.current;
    const baseCtx = baseCanvas.getContext("2d");
    if (!baseCtx) return;

    ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    if (!frame) {
      ctx.fillStyle = "#141a17";
      ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      ctx.fillStyle = "#a8a39a";
      ctx.font = "16px Segoe UI, sans-serif";
      ctx.fillText("No frame loaded", 20, 30);
      return;
    }

    // 1. Base terrain/fuel raster
    const {
      elevation: elev,
      fuel,
      burn_state: burn,
      intensity,
      firebreak,
      suppression,
    } = frame.layers;

    let minE = Infinity;
    let maxE = -Infinity;
    if (elev && elev.length > 0) {
      for (let i = 0; i < elev.length; i++) {
        const v = elev[i] ?? 0;
        if (v < minE) minE = v;
        if (v > maxE) maxE = v;
      }
    } else {
      minE = 0;
      maxE = 1;
    }

    const img = baseCtx.createImageData(CANVAS_SIZE, CANVAS_SIZE);
    const data = img.data;
    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const iCell = cellIdx(r, c);
        let rr = 36;
        let gg = 44;
        let bb = 40;
        if (layers.terrain && elev) {
          [rr, gg, bb] = colorForTerrain(elev[iCell] ?? 0, minE, maxE);
        }
        if (layers.fuel && fuel) {
          const f = clamp(fuel[iCell] ?? 0, 0, 1);
          rr = Math.round(rr * 0.75 + (90 + 40 * f) * 0.25);
          gg = Math.round(gg * 0.72 + (110 + 55 * f) * 0.28);
          bb = Math.round(bb * 0.78 + (45 + 15 * f) * 0.22);
        }
        for (let y = 0; y < CELL_PX; y++) {
          for (let x = 0; x < CELL_PX; x++) {
            const p = ((r * CELL_PX + y) * CANVAS_SIZE + (c * CELL_PX + x)) * 4;
            data[p] = rr;
            data[p + 1] = gg;
            data[p + 2] = bb;
            data[p + 3] = 255;
          }
        }
      }
    }
    baseCtx.putImageData(img, 0, 0);
    ctx.drawImage(baseCanvas, 0, 0);

    // 2. Dynamic cell overlays
    const risk = layers.risk ? computeLocalRiskMap(frame) : null;
    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const i = cellIdx(r, c);
        const x = c * CELL_PX;
        const y = r * CELL_PX;
        const bs = burn ? (burn[i] ?? 0) : 0;

        if (layers.burned && bs === 2) {
          ctx.fillStyle = "rgba(58, 35, 30, 0.88)";
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
        } else if (layers.burned && bs === 3) {
          ctx.fillStyle = "rgba(70, 62, 54, 0.82)";
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
        }

        if (layers.risk && risk) {
          const rv = risk[i] ?? 0;
          if (rv > 0.02) {
            ctx.fillStyle = `rgba(240, 150, 70, ${clamp(rv * 0.85, 0.05, 0.75).toFixed(3)})`;
            ctx.fillRect(x, y, CELL_PX, CELL_PX);
          }
        }

        if (layers.fire && bs === 1) {
          const inten = intensity ? clamp((intensity[i] ?? 0.6) / 3.0, 0, 1) : 0.6;
          ctx.fillStyle = `rgba(255, ${Math.round(120 - 50 * inten)}, ${Math.round(50 - 20 * inten)}, ${(0.55 + 0.35 * inten).toFixed(3)})`;
          ctx.fillRect(x, y, CELL_PX, CELL_PX);
          ctx.fillStyle = `rgba(255, 220, 120, ${(0.18 + 0.25 * inten).toFixed(3)})`;
          ctx.fillRect(x + 2, y + 2, CELL_PX - 4, CELL_PX - 4);
        }

        if (layers.suppression && suppression) {
          const sv = suppression[i] ?? 0;
          if (sv > 0.02) {
            ctx.fillStyle = `rgba(90, 170, 255, ${clamp(sv * 0.55, 0.04, 0.55).toFixed(3)})`;
            ctx.fillRect(x, y, CELL_PX, CELL_PX);
          }
        }

        if (layers.firebreak && firebreak && firebreak[i]) {
          ctx.fillStyle = "rgba(214, 193, 122, 0.92)";
          ctx.fillRect(x + 1, y + 1, CELL_PX - 2, CELL_PX - 2);
          ctx.strokeStyle = "rgba(90,70,25,0.55)";
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 1.5, y + 1.5, CELL_PX - 3, CELL_PX - 3);
        }
      }
    }

    // 3. Assets
    if (layers.assets && scenario?.assets) {
      const ids = scenario.asset_ids ?? [];
      scenario.assets.forEach(([r, c], idxA) => {
        const x = c * CELL_PX + CELL_PX / 2;
        const y = r * CELL_PX + CELL_PX / 2;
        const burned = burn ? burn[cellIdx(r, c)] === 2 : false;
        ctx.beginPath();
        ctx.fillStyle = burned ? "#8f6a5f" : "#7fd3d8";
        ctx.strokeStyle = "#142223";
        ctx.lineWidth = 1.5;
        ctx.moveTo(x, y - 6);
        ctx.lineTo(x + 6, y);
        ctx.lineTo(x, y + 6);
        ctx.lineTo(x - 6, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        const label = (ids[idxA] ?? `A${idxA + 1}`).replace("A_", "");
        ctx.fillStyle = "rgba(235,242,240,0.95)";
        ctx.font = "9px Consolas, monospace";
        ctx.fillText(label, x + 7, y - 6);
      });
    }

    // 4. Unit routes
    if (layers.routes && frame.units) {
      for (const u of frame.units) {
        if (!u.target) continue;
        const [tr, tc] = u.target;
        const x1 = u.col * CELL_PX + CELL_PX / 2;
        const y1 = u.row * CELL_PX + CELL_PX / 2;
        const x2 = tc * CELL_PX + CELL_PX / 2;
        const y2 = tr * CELL_PX + CELL_PX / 2;
        ctx.strokeStyle = "rgba(201,215,234,0.55)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.fillStyle = "rgba(201,215,234,0.75)";
        ctx.fillRect(x2 - 2, y2 - 2, 4, 4);
      }
    }

    // 5. Units
    if (layers.units && frame.units) {
      for (const u of frame.units) {
        const x = u.col * CELL_PX + CELL_PX / 2;
        const y = u.row * CELL_PX + CELL_PX / 2;
        ctx.beginPath();
        ctx.fillStyle = unitColor(u.kind);
        ctx.strokeStyle = "#101417";
        ctx.lineWidth = 1.2;
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#111";
        ctx.font = "bold 7px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(unitGlyph(u.kind), x, y + 0.5);
        ctx.textAlign = "start";
        ctx.textBaseline = "alphabetic";
      }
    }

    // 6. 400 m Gridlines
    if (layers.gridlines) {
      ctx.strokeStyle = "rgba(180, 190, 185, 0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= GRID_SIZE; i += 4) {
        const p = i * CELL_PX + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, CANVAS_SIZE);
        ctx.moveTo(0, p);
        ctx.lineTo(CANVAS_SIZE, p);
      }
      ctx.stroke();
    }

    // 7. Hover / Selected highlight
    if (hoverCell) {
      drawCellHighlight(ctx, hoverCell.r, hoverCell.c, "rgba(255,255,255,0.35)", false);
    }
    if (selectedCell) {
      drawCellHighlight(ctx, selectedCell.r, selectedCell.c, "#ffe2a8", true);
    }
  }, [frame, scenario, layers, selectedCell, hoverCell]);

  function pointerToCell(evt: React.MouseEvent<HTMLCanvasElement>): CellCoord {
    const rect = evt.currentTarget.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (CANVAS_SIZE / rect.width);
    const y = (evt.clientY - rect.top) * (CANVAS_SIZE / rect.height);
    return {
      r: clamp(Math.floor(y / CELL_PX), 0, GRID_SIZE - 1),
      c: clamp(Math.floor(x / CELL_PX), 0, GRID_SIZE - 1),
    };
  }

  function handleKeyDown(evt: React.KeyboardEvent<HTMLCanvasElement>) {
    let { r, c } = selectedCell ?? { r: 32, c: 32 };
    if (evt.key === "ArrowUp") r--;
    else if (evt.key === "ArrowDown") r++;
    else if (evt.key === "ArrowLeft") c--;
    else if (evt.key === "ArrowRight") c++;
    else return;
    evt.preventDefault();
    onSelectCell({ r: clamp(r, 0, GRID_SIZE - 1), c: clamp(c, 0, GRID_SIZE - 1) });
  }

  const hoverLabel = (() => {
    if (!hoverCell) return "Hover a cell";
    const burn = frame?.layers.burn_state;
    const bs = burn ? (burn[cellIdx(hoverCell.r, hoverCell.c)] ?? 0) : 0;
    const [label] = describeBurnState(bs);
    return `r ${hoverCell.r}, c ${hoverCell.c} · ${label}`;
  })();

  return (
    <div className="canvas-wrap">
      <div className="canvas-frame">
        <canvas
          ref={canvasRef}
          className="grid-canvas"
          width={CANVAS_SIZE}
          height={CANVAS_SIZE}
          aria-label="Wildfire simulation grid"
          tabIndex={0}
          onMouseMove={(e) => onHoverCell(pointerToCell(e))}
          onMouseLeave={() => onHoverCell(null)}
          onClick={(e) => onSelectCell(pointerToCell(e))}
          onKeyDown={handleKeyDown}
        />
        <div className="canvas-overlay">{hoverLabel}</div>
      </div>
      <div className="canvas-legend-row">
        <span className="legend-item">
          <span className="sw sw-fire" />
          Active fire
        </span>
        <span className="legend-item">
          <span className="sw sw-burned" />
          Burned
        </span>
        <span className="legend-item">
          <span className="sw sw-break" />
          Firebreak
        </span>
        <span className="legend-item">
          <span className="sw sw-asset" />
          Asset
        </span>
        <span className="legend-item">
          <span className="sw sw-risk" />
          Risk
        </span>
        <span className="legend-item">
          <span className="sw sw-unit" />
          Unit
        </span>
      </div>
    </div>
  );
}

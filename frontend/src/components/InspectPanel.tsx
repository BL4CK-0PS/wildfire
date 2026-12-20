import type { CellCoord, ScenarioPreset, SimulationFrame } from "../types/fireline";
import { GRID_SIZE, cellIdx, describeBurnState } from "../lib/normalizers";

interface InspectPanelProps {
  frame: SimulationFrame | null;
  scenario: ScenarioPreset | null;
  selectedCell: CellCoord | null;
}

export function InspectPanel({ frame, scenario, selectedCell }: InspectPanelProps) {
  if (!frame || !selectedCell) {
    return (
      <aside className="inspect-panel" aria-labelledby="inspect-heading">
        <div className="inspect-header">
          <h3 id="inspect-heading">Cell / Unit Inspection</h3>
          <span className="panel-sub">No cell selected</span>
        </div>
        <div className="inspect-body">
          <p className="inspect-empty">
            Click a grid cell to inspect terrain, fuel, fire state, suppression, and nearby
            units/assets.
          </p>
        </div>
      </aside>
    );
  }

  const { r, c } = selectedCell;
  const i = cellIdx(r, c);
  const { burn_state, fuel, moisture, elevation, intensity, suppression, firebreak } =
    frame.layers;

  const bs = burn_state ? (burn_state[i] ?? 0) : 0;
  const [bsLabel, bsVariant] = describeBurnState(bs);

  const assets = (scenario?.assets ?? []).map(([ar, ac], ix) => ({
    r: ar,
    c: ac,
    id: scenario?.asset_ids?.[ix] ?? `A${ix + 1}`,
  }));
  const assetHere = assets.find((a) => a.r === r && a.c === c);
  const unitsHere = frame.units.filter((u) => u.row === r && u.col === c);
  const unitsNear = frame.units.filter(
    (u) => Math.abs(u.row - r) + Math.abs(u.col - c) <= 2 && !(u.row === r && u.col === c),
  );

  const fmtVal = (arr: Float32Array | number[] | undefined, digits: number, suffix = "") => {
    const v = arr?.[i];
    return v !== undefined ? `${Number(v).toFixed(digits)}${suffix}` : "n/a";
  };

  return (
    <aside className="inspect-panel" aria-labelledby="inspect-heading">
      <div className="inspect-header">
        <h3 id="inspect-heading">Cell / Unit Inspection</h3>
        <span className="panel-sub">
          r {r}, c {c} · {(GRID_SIZE * 100) / 1000}km grid
        </span>
      </div>
      <div className="inspect-body">
        <div className="kv">
          <span className="k">Cell</span>
          <span className="v">
            r {r}, c {c}
          </span>
        </div>
        <div className="kv">
          <span className="k">Burn state</span>
          <span className="v">
            <span className={`tag ${bsVariant ? `tag-${bsVariant}` : ""}`}>{bsLabel}</span>
          </span>
        </div>
        <div className="kv">
          <span className="k">Elevation</span>
          <span className="v">{fmtVal(elevation, 1, " m")}</span>
        </div>
        <div className="kv">
          <span className="k">Fuel load</span>
          <span className="v">{fmtVal(fuel, 3)}</span>
        </div>
        <div className="kv">
          <span className="k">Moisture</span>
          <span className="v">{fmtVal(moisture, 3)}</span>
        </div>
        <div className="kv">
          <span className="k">Fire intensity</span>
          <span className="v">{fmtVal(intensity, 3)}</span>
        </div>
        <div className="kv">
          <span className="k">Suppression</span>
          <span className="v">{fmtVal(suppression, 3)}</span>
        </div>
        <div className="kv">
          <span className="k">Firebreak</span>
          <span className="v">
            {firebreak?.[i] ? <span className="tag tag-warn">YES</span> : "No"}
          </span>
        </div>
        <div className="kv">
          <span className="k">Asset</span>
          <span className="v">{assetHere ? assetHere.id : "None"}</span>
        </div>
        <div className="kv">
          <span className="k">Units here</span>
          <span className="v">
            {unitsHere.length ? unitsHere.map((u) => u.id).join(", ") : "None"}
          </span>
        </div>
        {unitsNear.length > 0 && (
          <div className="kv">
            <span className="k">Units nearby</span>
            <span className="v">
              {unitsNear.map((u) => `${u.id}(${u.row},${u.col})`).join(", ")}
            </span>
          </div>
        )}
      </div>
    </aside>
  );
}

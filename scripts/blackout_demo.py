"""Build the offline BLACKOUT demo dashboard by running the frozen candidate now.

    python scripts/blackout_demo.py            # -> artifacts/blackout/demo/index.html

Everything shown is computed at build time from the supplied packets; nothing is prerecorded.
Degradation is injected deliberately (and labelled) to show the failure modes. No truth is read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fireline.blackout.degrade import degrade  # noqa: E402
from fireline.blackout.freeze import verify  # noqa: E402
from fireline.blackout.guard import install_guard  # noqa: E402
from fireline.blackout.packet_store import PacketStore  # noqa: E402
from fireline.blackout.pipeline import (assemble, baseline_predictions, run_model,  # noqa: E402
                                        with_calibration)
from fireline.blackout.quality import packet_reliability  # noqa: E402
from fireline.blackout.reconstruction import StaticContext  # noqa: E402
from fireline.blackout.schemas import GRID, N_CELLS, BlackoutConfig  # noqa: E402
from fireline.blackout.tactical import plan_from_prediction, tactical_record  # noqa: E402

# (checkpoint, injected degradation): coverage gets progressively worse
TIMELINE = ((18, None), (30, "dropout_25"), (42, "conflict_20"), (54, "delay_6"), (66, "combined"))


def grid(a, digits=2):
    """North-up flat list; NaN -> null."""
    north = np.asarray(a, float).reshape(GRID, GRID)[::-1].ravel()
    return [None if np.isnan(v) else round(float(v), digits) for v in north]


def frame(view, static, spec, cfg, note):
    calibration = spec["calibration"]
    started = time.perf_counter()
    rec, markov, kernel = run_model(view, static, calibration, cfg)
    pred = assemble(rec, markov, kernel, static, calibration)
    seconds = time.perf_counter() - started
    wind = tuple(rec.wind)
    cfg = with_calibration(cfg, calibration)
    record = tactical_record(plan_from_prediction(pred, static, wind, cfg))

    # Naive comparison: same policy fed a thermal threshold on the latest packets.
    naive = baseline_predictions(view, static, cfg)["thermal_threshold"]
    naive |= {"uncertainty_30m": np.zeros(N_CELLS), "confidence": np.ones(N_CELLS)}
    naive_record = tactical_record(plan_from_prediction(naive, static, wind, cfg, uncertainty_aware=False))

    packets = packet_reliability(view.thermal)
    recent = packets[packets["event_step"] >= view.step - cfg.recent_window]
    observed = np.full(N_CELLS, np.nan)
    latest = recent.groupby("cell")["value"].last()
    observed[latest.index.to_numpy(dtype=int)] = latest.to_numpy()
    reliability = packets.groupby("source_id")["reliability"].mean()
    late = view.weather["available_step"] - view.weather["event_step"]
    return {
        "scenario": view.scenario_id, "step": view.step, "note": note, "seconds": round(seconds, 2),
        "layers": {
            "observed": grid(observed), "coverage": grid(np.exp(-np.nan_to_num(pred["freshness_steps"], nan=1e9) / 6)),
            "burning": grid(pred["p_burning_now"]), "affected": grid(pred["p_affected_now"]),
            "uncertainty": grid(pred["uncertainty_60m"]), "new30": grid(pred["p_new_affected_30m"], 3),
            "new60": grid(pred["p_new_affected_60m"], 3),
        },
        "reliability": {k: round(float(v), 2) for k, v in reliability.items()},
        "stats": {
            "thermal packets": len(view.thermal), "weather packets": len(view.weather),
            "late weather packets": int((late > 0).sum()),
            "cells reporting in last hour": int(np.isfinite(observed).sum()),
            "expected affected ha": round(float(pred["p_affected_now"].sum())),
            "expected new 60 min ha": round(float(pred["p_new_affected_60m"].sum())),
            "wind toward (deg)": round(float(np.degrees(np.arctan2(*wind)) % 360)),
            "wind (m/s)": round(float(np.hypot(*wind)), 1),
        },
        "plan": record, "naive_plan": naive_record,
    }


def evidence(root: Path) -> dict:
    def load(name):
        path = root / "phase2" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    metrics = load("candidate_run/metrics.json")
    selection, robust, tactical = load("selection.json"), load("robustness.json"), load("tactical.json")
    out = {}
    if metrics and selection:
        agg = metrics["aggregate"]
        rows = [("base-rate guess", agg["base_rate_reference"]), ("thermal threshold", agg["thermal_threshold"]),
                ("reliability fusion", agg["reliability_fusion"]), ("BLACKOUT (fitted on these labels)", agg["blackout"])]
        table = [["model", "burning", "affected", "new 30 min", "new 60 min"]]
        table += [[n] + [f"{r[t + '_brier']:.3f}" for t in ("burning", "affected", "new30", "new60")] for n, r in rows]
        held = selection["targets"]
        for scheme, label in (("loco", "BLACKOUT, checkpoint held out"), ("forward", "BLACKOUT, fitted on the past only")):
            row = [label]
            for t in ("burning", "affected", "new3", "new6"):
                c = held[t]["chosen"]
                row.append(f"{held[t]['post_calibration'][c['post']][scheme]:.3f}")
            table.append(row)
        out["CAL01 Brier score (lower is better)"] = table
    if robust:
        names = ("clean", "dropout_50", "region_fire_32", "conflict_20", "delay_6", "combined")
        out["Robustness (held-out checkpoints)"] = [["condition", "affected Brier", "affected F1", "burning F1"]] + [
            [n] + [f"{robust['results'][n]['candidate'][k]:.3f}" for k in ("affected_brier", "affected_f1", "burning_f1")]
            for n in names]
    if tactical:
        rows = [["arm | sensing", "burned ha", "utility", "utility vs true state (95% CI)"]]
        for key, v in tactical["summary"].items():
            d = v["utility_minus_oracle"]
            rows.append([key.replace("|None", "|normal"), f"{v['burned_area_ha']:.1f}", f"{v['utility']:.1f}",
                         f"{d['mean']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"])
        out["Tactical closed loop (synthetic kernel fires, paired seeds)"] = rows
    return out


PAGE = """<!doctype html><meta charset=utf-8><title>FIRELINE BLACKOUT</title><style>
body{font:14px system-ui,sans-serif;margin:16px;background:#111418;color:#e6e6e6}
h1{font-size:18px;margin:0 0 4px}h2{font-size:15px;margin:18px 0 6px}p{margin:4px 0;color:#aab}
button{background:#222831;color:#e6e6e6;border:1px solid #3a4250;border-radius:4px;padding:5px 10px;margin:2px;cursor:pointer}
button.on{background:#c2410c;border-color:#c2410c}
.g{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0}figcaption{margin-bottom:3px}
canvas{width:272px;height:272px;image-rendering:pixelated;border:1px solid #3a4250}
table{border-collapse:collapse;margin:4px 0}td,th{border:1px solid #3a4250;padding:3px 8px;text-align:left}
.tag{font-size:11px;border-radius:3px;padding:1px 5px;margin-right:5px}
.o{background:#2563eb}.i{background:#c2410c}.f{background:#7c3aed}.c{background:#4b5563}
</style>
<h1>FIRELINE BLACKOUT: wildfire intelligence under sensor failure</h1>
<p>Synthetic benchmark. Built __BUILT__ from the frozen candidate __HASH__. Maps are north-up, 64×64, 100 m cells.
No ground truth is read by this page.</p>
<div id=tabs></div><p id=note></p><div class=g id=maps></div>
<h2>Situation</h2><div class=g><div id=stats></div><div id=rel></div></div>
<h2>Decision: BLACKOUT input vs naive thermal-threshold input (same risk_aware policy)</h2>
<p>The scenario supplies no assets, so none are prioritised. Units are FIRELINE's standard fleet, placed fresh at each checkpoint.
White squares mark BLACKOUT targets.</p><div class=g id=plans></div>
<div id=ev></div>
<script>
const D=__DATA__,T=__TERRAIN__,E=__EVIDENCE__;
const L=[["observed","o","OBSERVED","latest thermal reading, past hour (black = no data)"],
["coverage","o","OBSERVED","sensor coverage / freshness"],["terrain","c","CONTEXT","elevation"],
["burning","i","INFERRED","P(burning now)"],["affected","i","INFERRED","P(affected now)"],
["uncertainty","i","INFERRED","uncertainty (heuristic score, 60 min)"],
["new30","f","FORECAST","P(newly affected within 30 min), scale 0-0.3"],
["new60","f","FORECAST","P(newly affected within 60 min), scale 0-0.3"]];
const el=(t,h)=>{const e=document.createElement(t);if(h!==undefined)e.innerHTML=h;return e};
const table=rows=>"<table>"+rows.map((r,i)=>"<tr>"+r.map(c=>i?`<td>${c}</td>`:`<th>${c}</th>`).join("")+"</tr>").join("")+"</table>";
function draw(cv,a,key,plan){const x=cv.getContext("2d"),im=x.createImageData(64,64);
a.forEach((v,i)=>{let c=[0,0,0];if(v!==null){let t=Math.min(1,Math.max(0,key.startsWith("new")?v/0.3:v));
c=key==="coverage"?[20,40+180*t,60+190*t]:key==="terrain"?[40+150*t,60+120*t,40+90*t]:key==="uncertainty"?[30+180*t,30+150*t,60+190*t]:[35+220*t,35+120*t*t,40*(1-t)];}
im.data.set([...c,255],i*4)});x.putImageData(im,0,0);
if(plan){x.fillStyle="#fff";plan.assignments.forEach(u=>{if(u.target_row_col_north_up){const[r,c]=u.target_row_col_north_up;x.fillRect(c,r,1,1)}})}}
function show(n){const f=D[n];document.querySelectorAll("#tabs button").forEach((b,i)=>b.className=i===n?"on":"");
note.textContent=f.note+` (inference took ${f.seconds}s)`;maps.innerHTML="";
L.forEach(([k,cls,tag,label])=>{const fig=el("figure",`<figcaption><span class="tag ${cls}">${tag}</span>${label}</figcaption>`),cv=el("canvas");
cv.width=cv.height=64;fig.appendChild(cv);maps.appendChild(fig);draw(cv,k==="terrain"?T:f.layers[k],k,k==="affected"?f.plan:null)});
stats.innerHTML=table([["measure","value"],...Object.entries(f.stats)]);
rel.innerHTML=table([["source","mean reliability weight"],...Object.entries(f.reliability)]);
plans.innerHTML="";[["BLACKOUT",f.plan],["Naive threshold",f.naive_plan]].forEach(([name,p])=>{
plans.appendChild(el("div",`<b>${name}</b><br>strategy: ${p.strategy}; feasible: ${p.feasible}; planned resource: ${p.planned_resource_total}; held: ${p.held_for_uncertainty_or_safety.join(", ")||"none"}`+
table([["unit","task","cell","cost"],...p.assignments.map(a=>[a.unit_id,a.task,a.target_cell_id||"-",a.resource_cost])])))});}
D.forEach((f,i)=>{const b=el("button",`${f.scenario} t=${f.step*10} min`);b.onclick=()=>show(i);tabs.appendChild(b)});
ev.innerHTML=Object.entries(E).map(([k,v])=>`<h2>${k}</h2>`+table(v)).join("");
document.onkeydown=e=>{const i=[...tabs.children].findIndex(b=>b.className==="on");
if(e.key==="ArrowRight")show(Math.min(D.length-1,i+1));if(e.key==="ArrowLeft")show(Math.max(0,i-1))};
show(0);
</script>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="PS1_THE_BLACKOUT_Wind_Shift_Datasets")
    parser.add_argument("--artifacts", default="artifacts/blackout")
    parser.add_argument("--scenario", default="BLIND01")
    args = parser.parse_args()
    install_guard()  # no truth, no network
    root = Path(args.artifacts)
    spec = verify(root / "candidate", args.data)
    cfg = BlackoutConfig(**spec["config"])
    store, static = PacketStore.load(args.data), StaticContext.load(args.data)
    frames = []
    for step, kind in TIMELINE:
        view = store.view(args.scenario, step)
        note = "Supplied packets, unmodified." if kind is None else f"Degradation injected for the demo: {kind}."
        if kind:
            view = degrade(view, kind, cfg.seed)
        frames.append(frame(view, static, spec, cfg, note))
        print(f"step {step}: {frames[-1]['seconds']}s ({note})", flush=True)

    elevation = (static.elevation - static.elevation.min()) / np.ptp(static.elevation)
    digest = (root / "candidate" / "candidate.sha256").read_text().strip()[:16]
    page = PAGE
    for key, value in (("__DATA__", frames), ("__TERRAIN__", grid(elevation)), ("__EVIDENCE__", evidence(root))):
        page = page.replace(key, json.dumps(value, separators=(",", ":")))
    page = page.replace("__BUILT__", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")).replace("__HASH__", digest)
    out = root / "demo" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()

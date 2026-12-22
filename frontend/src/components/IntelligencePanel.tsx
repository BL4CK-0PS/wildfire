import { useCallback, useEffect, useState } from "react";
import {
  comparePolicies,
  getForgeExperiments,
  getIntelligenceStatus,
  getModelRegistry,
  getPromotions,
} from "../lib/api";
import { pct, policyLabel } from "../lib/normalizers";
import type {
  ApiInfo,
  CompareResponse,
  CheckpointInfo,
  ForgeExperiment,
  IntelligenceStatus,
  Promotion,
  RunConfig,
} from "../types/fireline";

interface IntelligencePanelProps {
  apiInfo: ApiInfo;
  config: RunConfig;
}

const COMPARE_POLICIES = ["freeburn", "greedy", "risk_aware", "foundry_learned", "adaptive_ppo"];

function originLabel(origin: string, promoted: boolean): string {
  if (promoted) return "promoted champion";
  if (origin === "latest_checkpoint") return "unpromoted candidate";
  if (origin === "env") return "env override";
  return "none";
}

export function IntelligencePanel({ apiInfo, config }: IntelligencePanelProps) {
  const [status, setStatus] = useState<IntelligenceStatus | null>(null);
  const [experiments, setExperiments] = useState<ForgeExperiment[]>([]);
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [registry, setRegistry] = useState<
    { family: string; checkpoints: CheckpointInfo[]; statuses: Record<string, string>; promotions: Promotion[] }[]
  >([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!apiInfo.available) return;
    let cancelled = false;
    (async () => {
      try {
        const [s, e] = await Promise.all([
          getIntelligenceStatus(apiInfo.base),
          getForgeExperiments(apiInfo.base),
        ]);
        const families = await Promise.all(
          (["foundry", "adaptive"] as const).map(async (family) => {
            const [m, promotions] = await Promise.all([
              getModelRegistry(apiInfo.base, family),
              getPromotions(apiInfo.base, family),
            ]);
            const statuses = Object.fromEntries(m.models.map((x) => [x.model_id, x.status]));
            return { family, checkpoints: m.checkpoints, statuses, promotions };
          }),
        );
        if (!cancelled) {
          setStatus(s);
          setExperiments(e);
          setRegistry(families);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [apiInfo.available, apiInfo.base]);

  const runCompare = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      setCompare(await comparePolicies(apiInfo.base, COMPARE_POLICIES, config));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, [apiInfo.base, config]);

  return (
    <div className="panel" aria-labelledby="intel-heading">
      <div className="panel-header">
        <h2 id="intel-heading">Learned Intelligence</h2>
        <span className="panel-sub">Forge · Foundry · Adaptive</span>
      </div>
      <div className="panel-body">
        {!apiInfo.available ? (
          <p className="hint">Backend offline: learned-policy status is unavailable.</p>
        ) : (
          <>
            <div className="scenario-meta">
              {status &&
                Object.values(status.policies).map((p) => (
                  <div key={p.policy}>
                    <dt>{policyLabel(p.policy)}</dt>
                    <dd>
                      {p.runnable ? p.model_id : "unavailable"} ·{" "}
                      {originLabel(p.origin, p.promoted)}
                      {!p.torch_available && " · PyTorch missing"}
                    </dd>
                  </div>
                ))}
              <div>
                <dt>Forge experiments</dt>
                <dd>
                  {experiments.length === 0
                    ? "none found"
                    : experiments
                        .map((x) => `${x.experiment_id} (${x.total_episodes ?? "?"} episodes)`)
                        .join(", ")}
                </dd>
              </div>
              {status && (
                <div>
                  <dt>Registry</dt>
                  <dd>
                    {status.registry_present ? "present" : "not created yet"} ·{" "}
                    {status.counts.foundry_checkpoints} Foundry / {status.counts.adaptive_checkpoints}{" "}
                    Adaptive checkpoints
                  </dd>
                </div>
              )}
            </div>
            {registry.map((r) => (
              <details key={r.family}>
                <summary>
                  {r.family === "foundry" ? "Foundry" : "Adaptive"} models ({r.checkpoints.length})
                </summary>
                <ul className="feed-list">
                  {r.checkpoints.map((c) => (
                    <li key={c.name}>
                      <strong>{c.name}</strong>
                      <span>{r.statuses[c.model_id] ?? "not in registry"}</span>
                    </li>
                  ))}
                  {r.promotions.map((p) => (
                    <li key={`${p.candidate_model_id}-${p.decided_at}`}>
                      <strong>
                        {p.decision}: {p.candidate_model_id}
                      </strong>
                      <span>{p.decided_at.slice(0, 10)}</span>
                    </li>
                  ))}
                </ul>
              </details>
            ))}
            <div className="btn-row compact">
              <button className="btn" type="button" onClick={runCompare} disabled={busy}>
                {busy ? "Comparing…" : `Compare policies (seed ${config.seed})`}
              </button>
            </div>
            {error && (
              <p className="hint" role="alert">
                {error}
              </p>
            )}
            {compare && (
              <div className="table-wrap">
                <table className="results-table">
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>Burned (ha)</th>
                      <th>Asset survival</th>
                      <th>Containment</th>
                      <th>Fallbacks</th>
                    </tr>
                  </thead>
                  <tbody>
                    {compare.results.map((r) => (
                      <tr key={r.policy}>
                        <td>{policyLabel(r.policy)}</td>
                        <td>{r.mean.burned_area_ha?.toFixed(2) ?? "n/a"}</td>
                        <td>{r.mean.asset_survival == null ? "n/a" : pct(r.mean.asset_survival)}</td>
                        <td>
                          {r.mean.containment_ratio == null ? "n/a" : pct(r.mean.containment_ratio)}
                        </td>
                        <td>
                          {r.learned_policy
                            ? r.learned_policy.active
                              ? `${r.learned_policy.fallbacks}/${r.learned_policy.decisions}`
                              : "inactive → risk-aware"
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="hint">
              {compare
                ? `Single-seed, ${compare.steps}-step inspection run — not promotion evidence. `
                : ""}
              {status?.champion_note}
            </p>
          </>
        )}
      </div>
    </div>
  );
}

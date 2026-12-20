"""Explicit, auditable candidate-versus-champion promotion gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import PromotionCriteria


@dataclass
class PromotionDecision:
    promoted: bool
    decision: str  # "PROMOTED" | "REJECTED"
    candidate_model_id: str
    champion_name: str
    checks: list[dict[str, Any]]
    regressions: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "decision": self.decision,
            "candidate_model_id": self.candidate_model_id,
            "champion_name": self.champion_name,
            "checks": self.checks,
            "regressions": self.regressions,
            "rationale": self.rationale,
        }


def evaluate_promotion(
    *,
    candidate_model_id: str,
    champion_name: str,
    candidate_summary: dict[str, Any],
    champion_summary: dict[str, Any],
    val_metrics: dict[str, Any],
    scenario_count: int,
    fallback_rate: float,
    criteria: PromotionCriteria | None = None,
) -> PromotionDecision:
    """Evaluate every explicit promotion criterion. Rejects candidates that fail any check."""
    crit = criteria or PromotionCriteria()
    checks: list[dict[str, Any]] = []
    regressions: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: Any, detail: str) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "value": value,
                "threshold": threshold,
                "detail": detail,
            }
        )
        if not passed:
            regressions.append(f"{name}: {detail}")

    # 1. Sample size
    add_check(
        "min_eval_scenarios",
        scenario_count >= crit.min_eval_scenarios,
        scenario_count,
        f">= {crit.min_eval_scenarios}",
        f"Evaluated on {scenario_count} scenarios (min {crit.min_eval_scenarios}).",
    )

    # 2. Validation macro F1 on primary spatial decision
    sec_f1 = float(((val_metrics.get("heads") or {}).get("primary_sector") or {}).get("macro_f1", 0.0))
    add_check(
        "val_sector_macro_f1",
        sec_f1 >= crit.min_sector_macro_f1,
        round(sec_f1, 4),
        f">= {crit.min_sector_macro_f1}",
        f"Validation primary_sector macro-F1={sec_f1:.4f}.",
    )

    # 3. Action feasibility
    feas = float((candidate_summary.get("action_feasibility_rate") or {}).get("mean") or 0.0)
    add_check(
        "action_feasibility_rate",
        feas >= crit.min_action_feasibility_rate,
        round(feas, 4),
        f">= {crit.min_action_feasibility_rate}",
        f"Action feasibility rate={feas:.4f}.",
    )

    # 4. Hard constraint violation rate
    hvr = float(candidate_summary.get("hard_violation_rate", 1.0))
    add_check(
        "hard_violation_rate",
        hvr <= crit.max_hard_violation_rate,
        round(hvr, 4),
        f"<= {crit.max_hard_violation_rate}",
        f"Hard constraint violation rate={hvr:.4f}.",
    )

    # 5. Fallback rate
    add_check(
        "fallback_rate",
        fallback_rate <= crit.max_fallback_rate,
        round(fallback_rate, 4),
        f"<= {crit.max_fallback_rate}",
        f"Inference fallback rate={fallback_rate:.4f}.",
    )

    # 6. Inference latency
    lat = float((candidate_summary.get("avg_decision_latency_ms") or {}).get("mean") or 0.0)
    add_check(
        "avg_inference_latency_ms",
        lat <= crit.max_avg_inference_ms,
        round(lat, 4),
        f"<= {crit.max_avg_inference_ms}",
        f"Avg decision latency={lat:.4f} ms.",
    )

    # 7. Asset survival regression vs champion
    c_surv = float((candidate_summary.get("asset_survival") or {}).get("mean") or 0.0)
    ch_surv = float((champion_summary.get("asset_survival") or {}).get("mean") or 0.0)
    surv_delta = c_surv - ch_surv
    add_check(
        "asset_survival_vs_champion",
        surv_delta >= -crit.max_asset_survival_regression,
        round(surv_delta, 4),
        f">= {-crit.max_asset_survival_regression}",
        f"Candidate survival={c_surv:.4f} vs champion={ch_surv:.4f} (delta={surv_delta:+.4f}).",
    )

    # 8. Burned area vs champion (lower is better)
    c_burn = float((candidate_summary.get("burned_area_ha") or {}).get("mean") or 0.0)
    ch_burn = float((champion_summary.get("burned_area_ha") or {}).get("mean") or 0.0)
    burn_ok = (not crit.require_non_worse_burned_area) or (c_burn <= ch_burn)
    add_check(
        "burned_area_vs_champion",
        burn_ok,
        round(c_burn - ch_burn, 2),
        "<= 0.0 ha" if crit.require_non_worse_burned_area else "optional",
        f"Candidate burned={c_burn:.2f} ha vs champion={ch_burn:.2f} ha (delta={c_burn - ch_burn:+.2f} ha).",
    )

    # 9. Utility vs champion (higher is better)
    c_util = float((candidate_summary.get("total_utility") or {}).get("mean") or 0.0)
    ch_util = float((champion_summary.get("total_utility") or {}).get("mean") or 0.0)
    util_ok = (not crit.require_non_worse_utility) or (c_util >= ch_util)
    add_check(
        "utility_vs_champion",
        util_ok,
        round(c_util - ch_util, 2),
        ">= 0.0" if crit.require_non_worse_utility else "optional",
        f"Candidate utility={c_util:.2f} vs champion={ch_util:.2f} (delta={c_util - ch_util:+.2f}).",
    )

    promoted = len(regressions) == 0
    decision = "PROMOTED" if promoted else "REJECTED"
    rationale = (
        f"Candidate {candidate_model_id} passed all {len(checks)} promotion checks against {champion_name}."
        if promoted
        else f"Candidate {candidate_model_id} rejected ({len(regressions)}/{len(checks)} checks failed): "
        + "; ".join(regressions)
    )
    return PromotionDecision(
        promoted=promoted,
        decision=decision,
        candidate_model_id=candidate_model_id,
        champion_name=champion_name,
        checks=checks,
        regressions=regressions,
        rationale=rationale,
    )

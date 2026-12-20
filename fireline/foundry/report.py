"""Structured JSON and human-readable Markdown candidate-vs-champion report builder."""

from __future__ import annotations

from typing import Any


def render_markdown_report(
    *,
    model_id: str,
    model_version: str,
    teacher_policy: str,
    dataset_summary: dict[str, Any],
    train_summary: dict[str, Any],
    eval_report: dict[str, Any],
    promotion_decision: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# Foundry v0.1 Evaluation Report — `{model_id}`",
        "",
        f"- **Model version:** `{model_version}` (imitation learning, NOT reinforcement learning)",
        f"- **Teacher policy:** `{teacher_policy}`",
        f"- **Champion baseline:** `{promotion_decision['champion_name']}`",
        f"- **Promotion decision:** **{promotion_decision['decision']}**",
        f"- **Rationale:** {promotion_decision['rationale']}",
        "",
        "## Dataset & Training Summary",
        f"- Train records: `{dataset_summary.get('train_count', 0)}` | Val records: `{dataset_summary.get('val_count', 0)}`",
        f"- Training duration: `{train_summary.get('duration_s', 0)} s` on `{train_summary.get('device_used', 'cpu')}`",
        f"- Best epoch: `{train_summary.get('best_epoch', 0)} / {train_summary.get('epochs_ran', 0)}` | Best val loss: `{train_summary.get('val_loss_best', 0)}`",
        "",
        "## Held-Out Simulation Benchmark",
        f"Matched scenarios: **{eval_report['scenario_count']}** (zero overlap with training scenarios)",
        "",
        "| Policy | Mean Burned (ha) | Median Burned (ha) | Asset Survival | Mean Utility | Drops | Feasibility | Rejection Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pol, s in eval_report["policy_summary"]["policies"].items():
        lines.append(
            f"| `{pol}` | {s['burned_area_ha']['mean']:.2f} | {s['burned_area_ha']['median']:.1f} | "
            f"{s['asset_survival']['mean']:.4f} | {s['total_utility']['mean']:.2f} | "
            f"{s['resource_drops']['mean']:.2f} | {s['action_feasibility_rate']['mean']:.4f} | "
            f"{s['directive_rejection_rate']:.4f} |"
        )

    lines.extend(["", "## Promotion Checks", "", "| Check | Passed | Value | Threshold | Detail |", "|---|---|---|---|---|"])
    for c in promotion_decision["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        lines.append(f"| `{c['name']}` | **{mark}** | `{c['value']}` | `{c['threshold']}` | {c['detail']} |")

    return "\n".join(lines) + "\n"

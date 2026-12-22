"""CLI for FIRELINE Adaptive Intelligence v0.1 (`python -m fireline.adaptive`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..forge.scenario_generator import generate_scenario, generate_scenario_batch
from ..forge.storage import write_json_atomic
from .config import AdaptiveConfig, AdaptiveEnvConfig, AdaptiveEvalConfig, PPOConfig
from .registry import AdaptiveRegistry, evaluate_adaptive_promotion
from .reward import run_reward_sanity_check


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="adaptive",
        description="FIRELINE Adaptive Intelligence v0.1 — PPO RL tactical agent.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("sanity-check", help="Run reward sanity check across baseline & random policies.")
    sc.add_argument("--scenarios", type=int, default=12)
    sc.add_argument("--seed", type=int, default=4000)
    sc.add_argument("--steps", type=int, default=24)
    sc.add_argument("--out", default="artifacts/adaptive/reward_sanity_check.json")

    tr = sub.add_parser("train", help="Train PPO agent against authoritative SimulationKernel (requires torch).")
    tr.add_argument("--updates", type=int, default=10)
    tr.add_argument("--rollout-steps", type=int, default=64)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    tr.add_argument("--resume", default=None)
    tr.add_argument("--model-id", default=None)
    tr.add_argument("--out-dir", default="artifacts/adaptive")

    ins = sub.add_parser("inspect", help="Inspect checkpoint metadata JSON.")
    ins.add_argument("--checkpoint", required=True)

    ev = sub.add_parser("evaluate", help="Evaluate PPO checkpoint on held-out scenarios (requires torch).")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--scenarios", type=int, default=100)
    ev.add_argument("--base-seed", type=int, default=120000)
    ev.add_argument("--steps", type=int, default=28)
    ev.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    ev.add_argument("--out", default="artifacts/adaptive/eval_report.json")

    cmp_p = sub.add_parser("compare", help="Compare baseline policies on matched held-out scenarios.")
    cmp_p.add_argument("--scenarios", type=int, default=30)
    cmp_p.add_argument("--base-seed", type=int, default=120000)
    cmp_p.add_argument("--steps", type=int, default=28)
    cmp_p.add_argument("--policies", default="freeburn,greedy,risk_aware,adaption_guided")
    cmp_p.add_argument("--out", default=None)

    rn = sub.add_parser("run", help="Run one episode with a trained PPO checkpoint (requires torch).")
    rn.add_argument("--checkpoint", required=True)
    rn.add_argument("--seed", type=int, default=120001)
    rn.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    rn.add_argument("--steps", type=int, default=28)

    rg = sub.add_parser("registry", help="List adaptive models and promotion decisions.")
    rg.add_argument("--db", default="artifacts/forge/forge.sqlite3")

    pr = sub.add_parser("promote", help="Run candidate-vs-champion promotion gate on eval JSON.")
    pr.add_argument("--eval-json", required=True)
    pr.add_argument("--model-id", required=True)
    pr.add_argument("--db", default="artifacts/forge/forge.sqlite3")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "sanity-check":
        res = run_reward_sanity_check(
            scenario_count=args.scenarios, base_seed=args.seed, steps=args.steps
        )
        if args.out:
            write_json_atomic(args.out, res)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "inspect":
        meta = json.loads((Path(args.checkpoint) / "metadata.json").read_text(encoding="utf-8"))
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "compare":
        from .evaluation import evaluate_adaptive_policies

        scs = generate_scenario_batch(count=args.scenarios, base_seed=args.base_seed, steps=args.steps)
        rep = evaluate_adaptive_policies(
            scs, [x.strip() for x in args.policies.split(",") if x.strip()]
        )
        if args.out:
            write_json_atomic(args.out, rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=2))
        return 0

    if args.cmd == "registry":
        reg = AdaptiveRegistry(args.db)
        try:
            print(json.dumps({"models": reg.list_models(), "promotions": reg.list_promotions()}, indent=2))
        finally:
            reg.close()
        return 0

    if args.cmd == "promote":
        data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
        champ = data["champion_policy"]
        dec = evaluate_adaptive_promotion(
            candidate_model_id=args.model_id,
            champion_name=champ,
            candidate_summary=data["policy_summary"]["policies"]["adaptive_ppo"],
            champion_summary=data["policy_summary"]["policies"][champ],
            scenario_count=data["scenario_count"],
            family_deltas=data.get("family_utility_deltas"),
        )
        reg = AdaptiveRegistry(args.db)
        try:
            reg.record_decision(dec)
        finally:
            reg.close()
        print(json.dumps(dec.to_dict(), indent=2))
        return 0

    # PyTorch-requiring commands
    if args.cmd == "train":
        from .trainer import train_ppo_agent

        cfg = AdaptiveConfig(
            output_dir=args.out_dir,
            ppo=PPOConfig(
                total_updates=args.updates,
                rollout_steps=args.rollout_steps,
                seed=args.seed,
                device=args.device,
            ),
        )
        res = train_ppo_agent(cfg, resume_from=args.resume, model_id=args.model_id)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "evaluate":
        from .evaluation import evaluate_adaptive_policies
        from .inference import AdaptiveInferenceAdapter

        adapter = AdaptiveInferenceAdapter(args.checkpoint, device=args.device, deterministic=True)
        scs = generate_scenario_batch(count=args.scenarios, base_seed=args.base_seed, steps=args.steps)
        rep = evaluate_adaptive_policies(
            scs,
            ["freeburn", "greedy", "risk_aware", "adaption_guided", "adaptive_ppo"],
            adaptive_adapter=adapter,
        )
        write_json_atomic(args.out, rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=2))
        return 0

    if args.cmd == "run":
        from ..forge.config import RolloutConfig
        from ..forge.rollout import run_rollout
        from .inference import AdaptiveInferenceAdapter

        adapter = AdaptiveInferenceAdapter(args.checkpoint, device=args.device, deterministic=True)
        sc = generate_scenario(seed=args.seed, steps=args.steps)
        res = run_rollout(sc, adapter, rollout_config=RolloutConfig(planning_interval=2))
        print(json.dumps({"metrics": res.metrics, "reward": res.reward.to_dict()}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

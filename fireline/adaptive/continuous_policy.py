"""Continuous Tactical Objective Actor-Critic (FIRELINE Adaptive Intelligence v0.6).

Replaces the coarse discrete (strategy, single sector, 3-way resource_mode, dead task)
action space with the richer contract-native representation used by `adaption_guided`:
  - strategy (Categorical, 4): StrategyMode
  - weights_logits (Normal -> softmax simplex, 3): continuous ObjectiveWeights
    (asset_protection, area_containment, resource_conservation)
  - sector_logits (Normal/Bernoulli ranking, 16): top-3 priority_sectors
  - asset_logits (Normal/Bernoulli ranking, 4): top-2 unburned priority_assets

Zero changes to SimulationKernel or fireline.contracts schemas.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical, Normal

from ..agents import plan_for_policy
from ..application.adapters import contract_plan_to_model_plan
from ..contracts import (
    ActionPlan as ContractActionPlan,
    MissionObjectives,
    ObjectiveWeights,
    StrategyMode,
    TacticalDirective,
)
from ..forge.observation_builder import ForgeObservation
from ..forge.policy_runner import PolicyDecision
from ..forge.scenario import ForgeScenario
from ..intelligence import build_action_plan
from ..models import Scenario, State
from .action_encoder import SECTORS, STRATEGIES
from .config import AdaptiveConfig, AdaptiveEnvConfig, AdaptiveRewardConfig
from .environment import FirelineRLEnv
from .network import _ortho_init, resolve_device
from .ppo import RunningFamilyStats
from .state_encoder import FEATURE_DIM, StateEncoder

CONT_SCHEMA_VERSION = "adaptive_continuous_v0.6"
N_STRATEGIES = len(STRATEGIES)  # 4
N_WEIGHTS = 3  # (asset_protection, area_containment, resource_conservation)
N_SECTORS = len(SECTORS)  # 16
N_ASSETS = 4  # ranked top unburned assets (padded if < 4)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -20.0, 20.0))
    return (e / np.sum(e)).astype(np.float32)


def validate_continuous_action(action: dict[str, Any]) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if "strategy" not in action:
        errs.append("missing:strategy")
    elif not (0 <= int(action["strategy"]) < N_STRATEGIES):
        errs.append(f"invalid_strategy:{action['strategy']}")
    for key, dim in (("weight_logits", N_WEIGHTS), ("sector_scores", N_SECTORS), ("asset_scores", N_ASSETS)):
        if key not in action:
            errs.append(f"missing:{key}")
            continue
        arr = np.asarray(action[key], dtype=np.float32)
        if arr.shape != (dim,):
            errs.append(f"bad_shape:{key}:{arr.shape}")
        elif not np.all(np.isfinite(arr)):
            errs.append(f"non_finite:{key}")
    return (len(errs) == 0, errs)


def decode_continuous_to_directive(
    action: dict[str, Any],
    obs: ForgeObservation,
    *,
    top_k_sectors: int = 3,
    top_k_assets: int = 2,
) -> tuple[TacticalDirective, MissionObjectives]:
    """Convert validated continuous outputs -> authoritative TacticalDirective + MissionObjectives."""
    ok, errs = validate_continuous_action(action)
    if not ok:
        raise ValueError(f"Invalid continuous action: {errs}")

    strategy = StrategyMode(STRATEGIES[int(action["strategy"])])
    # Map unconstrained weight logits onto strictly positive normalized ObjectiveWeights simplex
    w_raw = _softmax_np(np.asarray(action["weight_logits"], dtype=np.float32))
    # Clamp minimum share slightly so contracts & optimizer always keep valid positive weights
    w_clamped = np.clip(w_raw, 0.03, 0.94)
    w_norm = w_clamped / float(w_clamped.sum())
    weights = ObjectiveWeights(
        asset_protection=round(float(w_norm[0]), 4),
        area_containment=round(float(w_norm[1]), 4),
        resource_conservation=round(float(w_norm[2]), 4),
    )

    # Top-K active/risk/asset-bearing sectors ranked by neural sector_scores
    sec_scores = np.asarray(action["sector_scores"], dtype=np.float32)
    sec_valid = np.zeros(N_SECTORS, dtype=bool)
    for s in obs.context.sectors:
        if s.sector_id in SECTORS and (s.active_cells > 0 or s.risk_score > 0.01 or s.assets_in_sector > 0):
            sec_valid[SECTORS.index(s.sector_id)] = True
    if not sec_valid.any():
        sec_valid[:] = True
    masked_sec = np.where(sec_valid, sec_scores, -1e9)
    top_sec_idx = np.argsort(-masked_sec)[: min(top_k_sectors, int(sec_valid.sum()))]
    prio_sectors = [SECTORS[int(i)] for i in top_sec_idx]

    # Top-K unburned assets ranked by neural asset_scores (up to N_ASSETS)
    unburned = [a for a in obs.context.assets if not a.burned]
    a_scores = np.asarray(action["asset_scores"], dtype=np.float32)
    ranked_unburned: list[tuple[float, str]] = []
    for idx, a in enumerate(unburned[:N_ASSETS]):
        ranked_unburned.append((float(a_scores[idx]), a.asset_id))
    ranked_unburned.sort(key=lambda t: t[0], reverse=True)
    prio_assets = [aid for _, aid in ranked_unburned[:top_k_assets]]
    # Preserve explicit mission priority assets
    for aid in obs.context.objectives.priority_assets:
        if aid not in prio_assets and len(prio_assets) < 16:
            prio_assets.append(aid)

    adj_obj = obs.context.objectives.model_copy(
        update={
            "asset_protection_weight": weights.asset_protection,
            "area_containment_weight": weights.area_containment,
            "resource_conservation_weight": weights.resource_conservation,
            "priority_assets": prio_assets[:16],
        }
    )
    horizon = 2 if strategy in (StrategyMode.ASSET_PROTECTION, StrategyMode.HEAD_FIRE) else 3
    directive = TacticalDirective(
        based_on_state_version=obs.context.state_version,
        based_on_tick=obs.context.tick,
        strategy=strategy,
        weights=weights,
        priority_sectors=prio_sectors,
        priority_assets=prio_assets[:16],
        planning_horizon_ticks=horizon,
        rationale=(
            f"Adaptive v0.6 ({CONT_SCHEMA_VERSION}): strategy={strategy.value}, "
            f"w=({weights.asset_protection:.2f},{weights.area_containment:.2f},{weights.resource_conservation:.2f}), "
            f"sectors={prio_sectors}, assets={prio_assets[:2]}"
        ),
        source="adaption_local",
        confidence=0.72,
    )
    return directive, adj_obj


class ContinuousObjectiveActorCritic(nn.Module):
    """LayerNorm+GELU actor predicting Strategy + continuous ObjectiveWeights + Sector/Asset ranks."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        actor_hidden_dims: list[int] | None = None,
        critic_hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        a_dims = list(actor_hidden_dims or [128, 64])
        c_dims = list(critic_hidden_dims or [256, 128])
        self.input_dim = int(input_dim)
        self.actor_hidden_dims = a_dims
        self.critic_hidden_dims = c_dims

        a_layers: list[nn.Module] = []
        prev = self.input_dim
        for h in a_dims:
            lin = nn.Linear(prev, h)
            _ortho_init(lin, gain=2.0**0.5)
            a_layers.extend([lin, nn.LayerNorm(h), nn.GELU()])
            prev = h
        self.actor_net = nn.Sequential(*a_layers)

        self.strategy_head = nn.Linear(prev, N_STRATEGIES)
        self.weight_mu_head = nn.Linear(prev, N_WEIGHTS)
        self.sector_head = nn.Linear(prev, N_SECTORS)
        self.asset_head = nn.Linear(prev, N_ASSETS)
        for h_lin in (self.strategy_head, self.weight_mu_head, self.sector_head, self.asset_head):
            _ortho_init(h_lin, gain=0.05)

        # Learnable bounded log-std for continuous weight_logits and sector/asset ranking logits
        self.weight_log_std = nn.Parameter(torch.full((N_WEIGHTS,), -0.8))
        self.sector_log_std = nn.Parameter(torch.full((N_SECTORS,), -0.9))
        self.asset_log_std = nn.Parameter(torch.full((N_ASSETS,), -0.9))

        c_layers: list[nn.Module] = []
        prev_c = self.input_dim
        for h in c_dims:
            lin = nn.Linear(prev_c, h)
            _ortho_init(lin, gain=2.0**0.5)
            c_layers.extend([lin, nn.Tanh()])
            prev_c = h
        self.critic_net = nn.Sequential(*c_layers)
        self.value_head = nn.Linear(prev_c, 1)
        _ortho_init(self.value_head, gain=1.0)

    def _dists(self, obs: torch.Tensor) -> tuple[Categorical, Normal, Normal, Normal]:
        feat = self.actor_net(obs)
        d_strat = Categorical(logits=self.strategy_head(feat))
        w_std = torch.exp(torch.clamp(self.weight_log_std, -2.5, 0.5))
        s_std = torch.exp(torch.clamp(self.sector_log_std, -2.5, 0.5))
        a_std = torch.exp(torch.clamp(self.asset_log_std, -2.5, 0.5))
        d_w = Normal(self.weight_mu_head(feat), w_std)
        d_sec = Normal(self.sector_head(feat), s_std)
        d_ast = Normal(self.asset_head(feat), a_std)
        return d_strat, d_w, d_sec, d_ast

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.critic_net(obs)).squeeze(-1)

    def act(
        self,
        obs: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        d_strat, d_w, d_sec, d_ast = self._dists(obs)
        if deterministic:
            s = d_strat.probs.argmax(dim=-1)
            w = d_w.mean
            sec = d_sec.mean
            ast = d_ast.mean
        else:
            s = d_strat.sample()
            w = d_w.sample()
            sec = d_sec.sample()
            ast = d_ast.sample()
        lp = (
            d_strat.log_prob(s)
            + d_w.log_prob(w).sum(dim=-1)
            + 0.25 * d_sec.log_prob(sec).sum(dim=-1)
            + 0.25 * d_ast.log_prob(ast).sum(dim=-1)
        )
        return {"strategy": s, "weight_logits": w, "sector_scores": sec, "asset_scores": ast}, lp, self.value(obs)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_strat, d_w, d_sec, d_ast = self._dists(obs)
        lp = (
            d_strat.log_prob(actions["strategy"])
            + d_w.log_prob(actions["weight_logits"]).sum(dim=-1)
            + 0.25 * d_sec.log_prob(actions["sector_scores"]).sum(dim=-1)
            + 0.25 * d_ast.log_prob(actions["asset_scores"]).sum(dim=-1)
        )
        ent = (
            d_strat.entropy()
            + 0.25 * d_w.entropy().sum(dim=-1)
            + 0.05 * d_sec.entropy().sum(dim=-1)
            + 0.05 * d_ast.entropy().sum(dim=-1)
        )
        return lp, ent, self.value(obs)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_continuous_checkpoint(
    dest: str | Path,
    *,
    model: ContinuousObjectiveActorCritic,
    encoder: StateEncoder,
    model_id: str,
    metadata_extra: dict[str, Any] | None = None,
) -> Path:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    wp = d / "weights.pt"
    tmp_w = d / ".weights.tmp"
    torch.save(model.state_dict(), tmp_w)
    os.replace(tmp_w, wp)
    meta = {
        "schema_version": CONT_SCHEMA_VERSION,
        "model_id": model_id,
        "model_type": "ContinuousObjectiveActorCritic",
        "architecture": {
            "input_dim": model.input_dim,
            "actor_hidden_dims": model.actor_hidden_dims,
            "critic_hidden_dims": model.critic_hidden_dims,
            "parameter_count": model.parameter_count(),
        },
        "state_encoder": encoder.to_dict(),
        "weights_sha256": _sha256_file(wp),
        **(metadata_extra or {}),
    }
    fd, tmp_m = tempfile.mkstemp(prefix=".v06_", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, indent=2, sort_keys=True))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_m, d / "metadata.json")
    finally:
        if os.path.exists(tmp_m):
            os.unlink(tmp_m)
    return d


def load_continuous_checkpoint(
    src: str | Path,
    *,
    device: str = "auto",
) -> tuple[ContinuousObjectiveActorCritic, StateEncoder, dict[str, Any]]:
    d = Path(src)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("schema_version") != CONT_SCHEMA_VERSION:
        raise ValueError(f"Schema mismatch: {meta.get('schema_version')} != {CONT_SCHEMA_VERSION}")
    wp = d / "weights.pt"
    if _sha256_file(wp) != meta["weights_sha256"]:
        raise ValueError("Continuous checkpoint SHA-256 mismatch!")
    dev = resolve_device(device)
    arch = meta["architecture"]
    model = ContinuousObjectiveActorCritic(
        input_dim=int(arch["input_dim"]),
        actor_hidden_dims=list(arch["actor_hidden_dims"]),
        critic_hidden_dims=list(arch["critic_hidden_dims"]),
    ).to(dev)
    sd = torch.load(wp, map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    enc = StateEncoder.from_dict(meta["state_encoder"])
    return model, enc, meta


class ContinuousInferenceAdapter:
    """Contract-compatible rollout adapter wrapping ContinuousObjectiveActorCritic."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        device: str = "auto",
        deterministic: bool = True,
        policy_name: str = "v06_continuous",
    ) -> None:
        self.device = resolve_device(device)
        self.deterministic = deterministic
        self.policy_name = policy_name
        self.policy_version = CONT_SCHEMA_VERSION
        self.model, self.encoder, self.meta = load_continuous_checkpoint(
            checkpoint_dir, device=str(self.device)
        )
        self.fallback_count = 0
        self.last_fallback_reason = ""

    def decide(
        self,
        obs: ForgeObservation,
        ro_state: State,
        kernel_scenario: Scenario,
        forge_scenario: ForgeScenario,
        risk_map: np.ndarray,
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        try:
            vec = self.encoder.encode(obs)
            ot = torch.from_numpy(vec).unsqueeze(0).to(self.device)
            with torch.no_grad():
                act_t, _, _ = self.model.act(ot, deterministic=self.deterministic)
            action = {
                "strategy": int(act_t["strategy"][0].item()),
                "weight_logits": act_t["weight_logits"][0].cpu().numpy(),
                "sector_scores": act_t["sector_scores"][0].cpu().numpy(),
                "asset_scores": act_t["asset_scores"][0].cpu().numpy(),
            }
            directive, adj_obj = decode_continuous_to_directive(action, obs)
            c_plan = build_action_plan(
                ro_state,
                kernel_scenario,
                ro_state.units,
                directive,
                risk_map,
                state_version=obs.context.state_version,
                external_tick=obs.context.tick,
                asset_ids=forge_scenario.mission.asset_ids,
                objectives=adj_obj,
            )
            m_plan = contract_plan_to_model_plan(c_plan)
            dt = (time.perf_counter() - t0) * 1000.0
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=directive,
                contract_plan=c_plan,
                model_plan=m_plan,
                latency_ms=round(dt, 4),
                rationale=directive.rationale,
            )
        except Exception as exc:
            self.fallback_count += 1
            self.last_fallback_reason = f"{type(exc).__name__}: {exc}"
            m_plan = plan_for_policy(ro_state.snapshot(), "risk_aware", kernel_scenario)
            dt = (time.perf_counter() - t0) * 1000.0
            return PolicyDecision(
                policy_name=self.policy_name,
                policy_version=self.policy_version,
                directive=None,
                contract_plan=None,
                model_plan=m_plan,
                latency_ms=round(dt, 4),
                rationale=f"Fallback to risk_aware: {self.last_fallback_reason}",
                metadata={"fallback": True},
            )


def collect_adaption_teacher_dataset(
    scenarios: list[ForgeScenario],
    *,
    planning_interval: int = 2,
) -> dict[str, np.ndarray]:
    """Run REAL `adaption_guided` (DeterministicTacticalPolicy) rollouts to collect teacher labels."""
    from ..adaption import DeterministicTacticalPolicy
    from ..forge.observation_builder import build_forge_observation
    from ..forge.policy_runner import ForgePolicyRunner
    from ..forge.rollout import _apply_terrain_modifiers, _units_from_scenario
    from ..kernel import SimulationKernel
    from ..models import wind_components

    teacher = DeterministicTacticalPolicy()
    enc = StateEncoder()
    raw_list, strat_list, w_list, sec_list, ast_list = [], [], [], [], []
    for sc in scenarios:
        k = SimulationKernel(sc.to_kernel_scenario(), units=_units_from_scenario(sc))
        _apply_terrain_modifiers(k, sc)
        shift_map = {ws.at_tick: ws for ws in sc.wind_shifts}
        prev_m, prev_note, prev_burned, water_used, shifts = None, "", int(k.state.burned.sum()), 0.0, 0
        last_plan = None
        for t in range(sc.mission.steps):
            if t in shift_map:
                ws = shift_map[t]
                k.scenario.wind_dir_deg = ws.wind_dir_deg
                k.scenario.wind_speed = ws.wind_speed
                k.scenario.wind = wind_components(ws.wind_dir_deg, ws.wind_speed)
                shifts += 1
            if t % planning_interval == 0 or last_plan is None:
                obs, ro, rmap = build_forge_observation(
                    k, sc,
                    prev_burned_cells=prev_burned,
                    previous_directive_mode=prev_m,
                    previous_outcome_note=prev_note,
                    water_consumed=water_used,
                    active_wind_shift_count=shifts,
                )
                d = teacher.propose(obs.context)
                # Record real teacher outputs
                raw_list.append(enc.encode_raw(obs))
                strat_list.append(STRATEGIES.index(d.strategy.value))
                wn = np.asarray(d.weights.normalized(), dtype=np.float32)
                w_list.append(np.log(np.clip(wn, 1e-3, 1.0)).astype(np.float32))
                sec_t = np.zeros(N_SECTORS, dtype=np.float32)
                for rank_i, sid in enumerate(d.priority_sectors[:3]):
                    if sid in SECTORS:
                        sec_t[SECTORS.index(sid)] = 1.0 - 0.15 * rank_i
                sec_list.append(sec_t)
                unburned = [a.asset_id for a in obs.context.assets if not a.burned][:N_ASSETS]
                ast_t = np.zeros(N_ASSETS, dtype=np.float32)
                for rank_i, aid in enumerate(d.priority_assets[:2]):
                    if aid in unburned:
                        ast_t[unburned.index(aid)] = 1.0 - 0.2 * rank_i
                ast_list.append(ast_t)

                c_plan = build_action_plan(
                    ro, k.scenario, ro.units, d, rmap,
                    state_version=obs.context.state_version,
                    external_tick=obs.context.tick,
                    asset_ids=sc.mission.asset_ids,
                    objectives=sc.mission.objectives,
                )
                last_plan = contract_plan_to_model_plan(c_plan)
                prev_m = d.strategy
            sr = k.step(action_plan=last_plan)
            water_used += sum(float(o.resource_spent) for o in sr.outcomes if o.executed)
            prev_burned = int(k.state.burned.sum())
            prev_note = f"t={t} b={prev_burned}"
    return {
        "raw_obs": np.vstack(raw_list).astype(np.float32),
        "strategy": np.asarray(strat_list, dtype=np.int64),
        "weight_logits": np.vstack(w_list).astype(np.float32),
        "sector_targets": np.vstack(sec_list).astype(np.float32),
        "asset_targets": np.vstack(ast_list).astype(np.float32),
    }


def supervised_warmstart_continuous(
    model: ContinuousObjectiveActorCritic,
    dataset: dict[str, np.ndarray],
    encoder: StateEncoder,
    *,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit encoder strictly on teacher raw_obs and supervised-warm-start actor heads."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder.fit(dataset["raw_obs"])
    assert encoder._inner is not None
    x_np = encoder._inner.transform(dataset["raw_obs"])
    x_t = torch.from_numpy(x_np).to(device)
    s_t = torch.from_numpy(dataset["strategy"]).to(device)
    w_t = torch.from_numpy(dataset["weight_logits"]).to(device)
    sec_t = torch.from_numpy(dataset["sector_targets"]).to(device)
    ast_t = torch.from_numpy(dataset["asset_targets"]).to(device)

    actor_params = (
        list(model.actor_net.parameters())
        + list(model.strategy_head.parameters())
        + list(model.weight_mu_head.parameters())
        + list(model.sector_head.parameters())
        + list(model.asset_head.parameters())
    )
    opt = torch.optim.Adam(actor_params, lr=lr)
    n = x_t.shape[0]
    w_target_probs = F.softmax(w_t, dim=-1)
    model.train()
    losses = []
    for _ in range(epochs):
        idx = rng.permutation(n)
        ep_l = []
        for start in range(0, n, batch_size):
            b = torch.from_numpy(idx[start : start + batch_size]).to(device)
            feat = model.actor_net(x_t[b])
            l_s = F.cross_entropy(model.strategy_head(feat), s_t[b])
            l_w = F.kl_div(F.log_softmax(model.weight_mu_head(feat), dim=-1), w_target_probs[b], reduction="batchmean")
            l_sec = F.mse_loss(model.sector_head(feat), sec_t[b])
            l_ast = F.mse_loss(model.asset_head(feat), ast_t[b])
            loss = l_s + 2.0 * l_w + 1.5 * l_sec + 1.5 * l_ast
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_l.append(float(loss.item()))
        losses.append(float(np.mean(ep_l)))

    model.eval()
    with torch.no_grad():
        feat = model.actor_net(x_t)
        s_acc = float((model.strategy_head(feat).argmax(dim=-1) == s_t).float().mean().item())
        w_mae = float((F.softmax(model.weight_mu_head(feat), dim=-1) - w_target_probs).abs().mean().item())
        sec_pred = model.sector_head(feat).cpu().numpy()
        sec_true = sec_t.cpu().numpy()
        top1_sec = float(np.mean(sec_pred.argmax(axis=1) == sec_true.argmax(axis=1)))
    return {
        "n_teacher_samples": int(n),
        "epochs": epochs,
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
        "train_strategy_acc": round(s_acc, 4),
        "train_weight_mae": round(w_mae, 4),
        "train_top1_sector_acc": round(top1_sec, 4),
    }


def _step_env_with_continuous_action(
    env: FirelineRLEnv,
    action: dict[str, Any],
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
    """Execute a continuous objective action on FirelineRLEnv across all sub-ticks without modifying kernel."""
    from ..models import BurnState
    from .reward import compute_step_reward

    assert env.kernel is not None and env.scenario is not None and env._obs is not None
    assert env._ro_state is not None and env._risk_map is not None
    k = env.kernel
    sc = env.scenario
    obs = env._obs

    invalid = False
    try:
        directive, adj_obj = decode_continuous_to_directive(action, obs)
        c_plan = build_action_plan(
            env._ro_state, k.scenario, env._ro_state.units, directive, env._risk_map,
            state_version=obs.context.state_version, external_tick=obs.context.tick,
            asset_ids=sc.mission.asset_ids, objectives=adj_obj,
        )
        m_plan = contract_plan_to_model_plan(c_plan)
    except Exception:
        invalid = True
        env._invalid_actions += 1
        m_plan = plan_for_policy(env._ro_state.snapshot(), "risk_aware", k.scenario)
        directive = None

    burned_before = float(k.state.burned.sum())
    lost_before = env._lost_priority()
    breach_before = int(k.state.breach_count)
    drops_before = int(sum(u.drops for u in k.state.units))
    water_before = env._water_consumed
    suppressed_cells, max_crew_haz, step_rej = 0, 0.0, 0
    horizon = min(env.env_config.max_ticks, sc.mission.steps)

    for sub_i in range(env.env_config.planning_interval):
        if k.tick >= horizon:
            break
        env._apply_wind_shift_if_due()
        if sub_i == 0 or invalid or directive is None:
            sr = k.step(action_plan=m_plan)
        else:
            env._refresh_observation()
            sub_d, sub_o = decode_continuous_to_directive(action, env._obs)
            sub_c = build_action_plan(
                env._ro_state, k.scenario, env._ro_state.units, sub_d, env._risk_map,
                state_version=env._obs.context.state_version, external_tick=env._obs.context.tick,
                asset_ids=sc.mission.asset_ids, objectives=sub_o,
            )
            sr = k.step(action_plan=contract_plan_to_model_plan(sub_c))
        step_rej += len(sr.validation.rejected)
        for o in sr.outcomes:
            if o.executed:
                env._water_consumed += float(o.resource_spent)
                suppressed_cells += int(o.cells_affected)
        for u in k.state.units:
            if u.kind == "crew":
                max_crew_haz = max(max_crew_haz, float(k.state.intensity[u.row, u.col]))
        if env.env_config.terminate_on_extinguished and sr.metrics.active_cells == 0:
            break

    env._total_rejected += step_rej
    burned_after = float(k.state.burned.sum())
    lost_after = env._lost_priority()
    breach_after = int(k.state.breach_count)
    drops_after = int(sum(u.drops for u in k.state.units))
    env._total_drops = drops_after
    active_after = int((k.state.burn_state == BurnState.BURNING).sum())
    ext_after = int((k.state.burn_state == BurnState.EXTINGUISHED).sum())
    aff = int(burned_after) + active_after + ext_after
    contain_after = 1.0 - (active_after / aff) if aff > 0 else 1.0
    env._prev_burned = int(burned_after)
    env._prev_note = f"t={k.tick} b={burned_after:.0f}"
    env._refresh_observation()
    exp_after = sum(a.threat_score * a.priority for a in env._obs.context.assets if not a.burned)
    extinguished = active_after == 0 and env.env_config.terminate_on_extinguished
    catastrophe = (burned_after / 4096.0) >= env.env_config.terminate_on_catastrophe_burned_ratio
    terminated = bool(extinguished or catastrophe)
    truncated = bool((not terminated) and (k.tick >= horizon))
    all_saved = all(not a.burned for a in env._obs.context.assets)
    sr_rew = compute_step_reward(
        burned_delta_ha=burned_after - burned_before,
        asset_loss_delta_priority=lost_after - lost_before,
        exposure_delta=exp_after - env._prev_exposure,
        containment_delta=contain_after - env._prev_containment,
        suppressed_cells=suppressed_cells,
        breach_delta=breach_after - breach_before,
        water_delta=env._water_consumed - water_before,
        drops_delta=drops_after - drops_before,
        invalid_action=invalid,
        crew_hazard_intensity=max_crew_haz,
        terminated=terminated,
        extinguished=extinguished,
        catastrophe=catastrophe,
        all_assets_saved=all_saved,
        config=env.reward_config,
    )
    if sr_rew.hard_violation:
        env._safety_violations += 1
    env._prev_exposure = exp_after
    env._prev_containment = contain_after
    env._episode_reward += sr_rew.reward
    env._last_reward_components = sr_rew.components
    env._done = terminated or truncated
    return env.state_encoder.encode(env._obs), sr_rew.reward, terminated, truncated, {
        "family": sc.family.value,
        "action_valid": not invalid,
        "fallback_used": invalid,
        "burned_area_ha": burned_after,
    }


def train_continuous_ppo(
    model: ContinuousObjectiveActorCritic,
    encoder: StateEncoder,
    train_scenarios: list[ForgeScenario],
    val_scenarios: list[ForgeScenario] | None = None,
    *,
    output_dir: str | Path,
    model_id: str,
    device: str = "cuda",
    total_updates: int = 80,
    rollout_steps: int = 128,
    batch_size: int = 32,
    ppo_epochs: int = 4,
    actor_lr: float = 1e-4,
    critic_lr: float = 8e-4,
    entropy_coef: float = 0.004,
    clip_range: float = 0.2,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_grad_norm: float = 0.5,
    eval_every: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ContinuousObjectiveActorCritic with v0.5's proven [256,128] unit-loss critic."""
    from .trainer import _BalancedScenarioDeck

    dev = resolve_device(device)
    model.to(dev)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("critic_net.", "value_head."))]
    critic_params = list(model.critic_net.parameters()) + list(model.value_head.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": actor_params, "lr": actor_lr, "base_lr": actor_lr},
            {"params": critic_params, "lr": critic_lr, "base_lr": critic_lr},
        ],
        eps=1e-5,
    )
    v_crit = nn.SmoothL1Loss(beta=10.0)
    fam_stats = RunningFamilyStats()
    deck = _BalancedScenarioDeck(train_scenarios, rng)
    env_cfg = AdaptiveEnvConfig(max_ticks=28, planning_interval=2, seed=seed)
    env = FirelineRLEnv(env_config=env_cfg, reward_config=AdaptiveRewardConfig(), state_encoder=encoder)

    out = Path(output_dir)
    ckpt_best = out / "checkpoints" / f"{model_id}_best"
    ckpt_last = out / "checkpoints" / model_id
    run_dir = out / "runs" / model_id
    run_dir.mkdir(parents=True, exist_ok=True)

    best_val_rew = float("-inf")
    best_upd = 0
    val_hist, hist = [], []
    ep_count = 0
    t0 = time.perf_counter()

    cur_sc = deck.next()
    obs, info = env.reset(scenario=cur_sc)
    cur_fam = info["family"]

    for upd in range(1, total_updates + 1):
        frac = (upd - 1) / max(1, total_updates - 1)
        scale = float(max(0.1, 1.0 - 0.9 * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * scale

        obs_b, s_b, w_b, sec_b, ast_b = [], [], [], [], []
        rew_b, val_b, lp_b, term_b, trunc_b, boot_b, fam_b = [], [], [], [], [], [], []
        cat_eps = 0
        model.eval()
        for _ in range(rollout_steps):
            ot = torch.from_numpy(obs).unsqueeze(0).to(dev)
            with torch.no_grad():
                at, lpt, vt = model.act(ot, deterministic=False)
            act_np = {
                "strategy": int(at["strategy"][0].item()),
                "weight_logits": at["weight_logits"][0].cpu().numpy(),
                "sector_scores": at["sector_scores"][0].cpu().numpy(),
                "asset_scores": at["asset_scores"][0].cpu().numpy(),
            }
            next_obs, rew, term, trunc, ninfo = _step_env_with_continuous_action(env, act_np)
            boot = 0.0
            if trunc and not term:
                with torch.no_grad():
                    boot = float(model.value(torch.from_numpy(next_obs).unsqueeze(0).to(dev)).item())
            obs_b.append(obs)
            s_b.append(act_np["strategy"])
            w_b.append(act_np["weight_logits"])
            sec_b.append(act_np["sector_scores"])
            ast_b.append(act_np["asset_scores"])
            rew_b.append(float(rew))
            val_b.append(float(vt[0].item()))
            lp_b.append(float(lpt[0].item()))
            term_b.append(bool(term))
            trunc_b.append(bool(trunc))
            boot_b.append(boot)
            fam_b.append(cur_fam)
            if term or trunc:
                em = env.episode_metrics()
                if float(em.get("asset_survival", 1.0)) < 0.9999:
                    cat_eps += 1
                ep_count += 1
                cur_sc = deck.next()
                next_obs, ninfo = env.reset(scenario=cur_sc)
                cur_fam = ninfo["family"]
            obs = next_obs

        with torch.no_grad():
            last_v = float(model.value(torch.from_numpy(obs).unsqueeze(0).to(dev)).item())

        # GAE respecting terminated vs truncated
        n = len(rew_b)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for i in reversed(range(n)):
            if term_b[i]:
                nnt, nv = 0.0, 0.0
            elif trunc_b[i]:
                nnt, nv = 0.0, boot_b[i]
            else:
                nnt, nv = 1.0, (last_v if i == n - 1 else val_b[i + 1])
            delta = rew_b[i] + gamma * nv - val_b[i]
            last_gae = delta + gamma * gae_lambda * nnt * last_gae
            adv[i] = np.float32(last_gae)
        ret = adv + np.asarray(val_b, dtype=np.float32)
        adv_norm = fam_stats.scale_advantages(adv, fam_b)

        obs_t = torch.from_numpy(np.vstack(obs_b).astype(np.float32)).to(dev)
        acts_t = {
            "strategy": torch.from_numpy(np.asarray(s_b, dtype=np.int64)).to(dev),
            "weight_logits": torch.from_numpy(np.vstack(w_b).astype(np.float32)).to(dev),
            "sector_scores": torch.from_numpy(np.vstack(sec_b).astype(np.float32)).to(dev),
            "asset_scores": torch.from_numpy(np.vstack(ast_b).astype(np.float32)).to(dev),
        }
        old_lp_t = torch.from_numpy(np.asarray(lp_b, dtype=np.float32)).to(dev)
        adv_t = torch.from_numpy(adv_norm).to(dev)
        ret_t = torch.from_numpy(ret).to(dev)

        model.train()
        p_losses, v_losses, ents, kls, cfs, ga_l, gc_l = [], [], [], [], [], [], []
        for _ in range(ppo_epochs):
            perm = rng.permutation(n)
            for st in range(0, n, batch_size):
                idx = torch.from_numpy(perm[st : st + batch_size]).to(dev)
                sub_acts = {k: v[idx] for k, v in acts_t.items()}
                new_lp, ent, val = model.evaluate_actions(obs_t[idx], sub_acts)
                lr_t = new_lp - old_lp_t[idx]
                ratio = torch.exp(torch.clamp(lr_t, -10.0, 10.0))
                s1 = ratio * adv_t[idx]
                s2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv_t[idx]
                pl = -torch.min(s1, s2).mean()
                vl = v_crit(val, ret_t[idx])
                loss = pl + 0.5 * vl - entropy_coef * ent.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                ga = float(nn.utils.clip_grad_norm_(actor_params, max_grad_norm).item())
                gc = float(nn.utils.clip_grad_norm_(critic_params, 2.0).item())
                optimizer.step()
                with torch.no_grad():
                    akl = float(((ratio - 1.0) - lr_t).mean().item())
                    cf = float((torch.abs(ratio - 1.0) > clip_range).float().mean().item())
                p_losses.append(float(pl.item()))
                v_losses.append(float(vl.item()))
                ents.append(float(ent.mean().item()))
                kls.append(akl)
                cfs.append(cf)
                ga_l.append(ga)
                gc_l.append(gc)

        vy = float(np.var(ret))
        ev = 0.0 if vy < 1e-8 else float(1.0 - np.var(ret - np.asarray(val_b)) / vy)
        v_mae = float(np.mean(np.abs(ret - np.asarray(val_b))))
        row = {
            "update": upd, "episodes_total": ep_count,
            "policy_loss": round(float(np.mean(p_losses)), 5),
            "value_loss": round(float(np.mean(v_losses)), 4),
            "entropy": round(float(np.mean(ents)), 4),
            "approx_kl": round(float(np.mean(kls)), 5),
            "clip_fraction": round(float(np.mean(cfs)), 4),
            "explained_variance": round(ev, 4),
            "value_mae": round(v_mae, 3),
            "grad_norm_actor": round(float(np.mean(ga_l)), 4),
            "grad_norm_critic": round(float(np.mean(gc_l)), 4),
            "catastrophic_episodes": cat_eps,
        }
        if val_scenarios and (upd % eval_every == 0 or upd == total_updates):
            v_env = FirelineRLEnv(env_config=env_cfg, reward_config=AdaptiveRewardConfig(), state_encoder=encoder)
            v_rews, v_b, v_s = [], [], []
            model.eval()
            for sc in val_scenarios:
                vo, _ = v_env.reset(seed=sc.seed, scenario=sc)
                done = False
                while not done:
                    vt_obs = torch.from_numpy(vo).unsqueeze(0).to(dev)
                    with torch.no_grad():
                        vat, _, _ = model.act(vt_obs, deterministic=True)
                    va = {
                        "strategy": int(vat["strategy"][0].item()),
                        "weight_logits": vat["weight_logits"][0].cpu().numpy(),
                        "sector_scores": vat["sector_scores"][0].cpu().numpy(),
                        "asset_scores": vat["asset_scores"][0].cpu().numpy(),
                    }
                    vo, _, tm, tr, _ = _step_env_with_continuous_action(v_env, va)
                    done = tm or tr
                em = v_env.episode_metrics()
                v_rews.append(float(em["episode_reward"]))
                v_b.append(float(em.get("burned_area_ha", em.get("burned_cells", 0.0))))
                v_s.append(float(em.get("asset_survival", 0.0)))
            vr = round(float(np.mean(v_rews)), 4)
            vm = {"update": upd, "mean_val_reward": vr, "mean_val_burned_ha": round(float(np.mean(v_b)), 2), "mean_val_survival": round(float(np.mean(v_s)), 4)}
            val_hist.append(vm)
            row["val_metrics"] = vm
            if vr > best_val_rew:
                best_val_rew = vr
                best_upd = upd
                save_continuous_checkpoint(ckpt_best, model=model, encoder=encoder, model_id=f"{model_id}_best", metadata_extra={"update": upd, "val_metrics": vm})
        hist.append(row)

    save_continuous_checkpoint(ckpt_last, model=model, encoder=encoder, model_id=model_id, metadata_extra={"update": total_updates})
    rep = {
        "model_id": model_id,
        "checkpoint_dir": str(ckpt_last),
        "best_checkpoint_dir": str(ckpt_best) if best_upd > 0 else str(ckpt_last),
        "best_update": best_upd,
        "best_val_reward": best_val_rew if best_upd > 0 else None,
        "duration_s": round(time.perf_counter() - t0, 2),
        "episodes_total": ep_count,
        "val_history": val_hist,
        "history": hist,
    }
    (run_dir / "train_report.json").write_text(json.dumps(rep, indent=2))
    return rep

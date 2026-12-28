"""Phase 3 pipeline: Train Standard & Safe Carbon-Aware Double DQN on CPU,
benchmark all 6 methods on held-out test episodes, and export .pt/.csv/.json artifacts.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sim.agents.baselines import (
    BaseScheduler,
    GreedyLatencyScheduler,
    LocalOnlyScheduler,
    NearestEdgeScheduler,
    RoundRobinScheduler,
)
from sim.agents.double_dqn import DDQNConfig, DoubleDQNAgent
from sim.envs.config import SimConfig
from sim.envs.iov_mec_env import IoVMECEnv


def evaluate_drl_agent(
    name: str,
    agent: DoubleDQNAgent,
    cfg: SimConfig,
    num_episodes: int = 15,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    eval_cfg = SimConfig.from_dict(cfg.to_dict())
    eval_cfg.shield.enabled = agent.cfg.use_safe_shield
    env = IoVMECEnv(eval_cfg)

    latencies_ms: List[float] = []
    energies_j: List[float] = []
    carbons_g: List[float] = []
    rewards: List[float] = []
    sla_violations: List[bool] = []
    cache_hits: List[bool] = []
    interventions: List[bool] = []
    edge_tasks = 0
    migrations = 0
    migration_ms_list: List[float] = []
    rsu_counts = np.zeros(len(cfg.rsus), dtype=np.int64)
    target_counts = {"local": 0, "edge": 0, "cloud": 0}
    action_counts = np.zeros(cfg.action_dim, dtype=np.int64)

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        while not done:
            shield_res = env.get_shield_result()
            action, intervened = agent.select_action(
                state=obs,
                shield=env.shield,
                shield_result=shield_res,
                training=False,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            latencies_ms.append(info["latency_ms"])
            energies_j.append(info["energy_j"])
            carbons_g.append(info["carbon_g"])
            rewards.append(reward)
            sla_violations.append(info["sla_violated"])
            cache_hits.append(info["cache_hit"])
            interventions.append(intervened)
            target_counts[info["target_type"]] += 1
            action_counts[action] += 1
            if info["target_type"] == "edge":
                edge_tasks += 1
                rsu_counts[info["target_rsu"] - 1] += 1
            if info["migrated"]:
                migrations += 1
                migration_ms_list.append(info["migration_ms"])

    total_tasks = len(latencies_ms)
    rsu_shares = rsu_counts / max(1, rsu_counts.sum())
    rsu_load_std = float(np.std(rsu_shares)) if rsu_counts.sum() > 0 else 0.0

    return {
        "policy": name,
        "mean_reward": float(np.mean(rewards)),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "p99_latency_ms": float(np.percentile(latencies_ms, 99)),
        "mean_energy_j": float(np.mean(energies_j)),
        "mean_carbon_mg": float(np.mean(carbons_g) * 1000.0),
        "total_carbon_g_per_ep": float(np.sum(carbons_g) / num_episodes),
        "sla_violation_pct": float(np.mean(sla_violations) * 100.0),
        "shield_intervention_pct": float(np.mean(interventions) * 100.0),
        "cache_hit_pct": float(np.mean(cache_hits) * 100.0),
        "edge_cache_hit_pct": float(np.sum(cache_hits) / max(1, edge_tasks) * 100.0),
        "migration_rate_pct": float(migrations / total_tasks * 100.0),
        "mean_migration_ms": float(np.mean(migration_ms_list)) if migration_ms_list else 0.0,
        "rsu_load_std": rsu_load_std,
        "rsu_split_pct": {
            f"RSU-{i + 1}": round(float(rsu_counts[i] / total_tasks * 100.0), 1)
            for i in range(len(cfg.rsus))
        },
        "target_split_pct": {
            k: round(v / total_tasks * 100.0, 1) for k, v in target_counts.items()
        },
    }


def evaluate_baseline(
    scheduler: BaseScheduler,
    cfg: SimConfig,
    num_episodes: int = 15,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    env = IoVMECEnv(cfg)

    latencies_ms: List[float] = []
    energies_j: List[float] = []
    carbons_g: List[float] = []
    rewards: List[float] = []
    sla_violations: List[bool] = []
    cache_hits: List[bool] = []
    edge_tasks = 0
    migrations = 0
    migration_ms_list: List[float] = []
    rsu_counts = np.zeros(len(cfg.rsus), dtype=np.int64)
    target_counts = {"local": 0, "edge": 0, "cloud": 0}

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        scheduler.reset()
        done = False
        while not done:
            action = scheduler.select_action(obs, env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            latencies_ms.append(info["latency_ms"])
            energies_j.append(info["energy_j"])
            carbons_g.append(info["carbon_g"])
            rewards.append(reward)
            sla_violations.append(info["sla_violated"])
            cache_hits.append(info["cache_hit"])
            target_counts[info["target_type"]] += 1
            if info["target_type"] == "edge":
                edge_tasks += 1
                rsu_counts[info["target_rsu"] - 1] += 1
            if info["migrated"]:
                migrations += 1
                migration_ms_list.append(info["migration_ms"])

    total_tasks = len(latencies_ms)
    rsu_shares = rsu_counts / max(1, rsu_counts.sum())
    rsu_load_std = float(np.std(rsu_shares)) if rsu_counts.sum() > 0 else 0.0

    return {
        "policy": scheduler.name,
        "mean_reward": float(np.mean(rewards)),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "p99_latency_ms": float(np.percentile(latencies_ms, 99)),
        "mean_energy_j": float(np.mean(energies_j)),
        "mean_carbon_mg": float(np.mean(carbons_g) * 1000.0),
        "total_carbon_g_per_ep": float(np.sum(carbons_g) / num_episodes),
        "sla_violation_pct": float(np.mean(sla_violations) * 100.0),
        "shield_intervention_pct": 0.0,
        "cache_hit_pct": float(np.mean(cache_hits) * 100.0),
        "edge_cache_hit_pct": float(np.sum(cache_hits) / max(1, edge_tasks) * 100.0),
        "migration_rate_pct": float(migrations / total_tasks * 100.0),
        "mean_migration_ms": float(np.mean(migration_ms_list)) if migration_ms_list else 0.0,
        "rsu_load_std": rsu_load_std,
        "rsu_split_pct": {
            f"RSU-{i + 1}": round(float(rsu_counts[i] / total_tasks * 100.0), 1)
            for i in range(len(cfg.rsus))
        },
        "target_split_pct": {
            k: round(v / total_tasks * 100.0, 1) for k, v in target_counts.items()
        },
    }


def train_agent(
    label: str,
    sim_cfg: SimConfig,
    use_safe_shield: bool,
    episodes: int,
    seed: int,
    device: str = "cpu",
) -> Tuple[DoubleDQNAgent, Dict[str, Any]]:
    train_cfg = SimConfig.from_dict(sim_cfg.to_dict())
    train_cfg.shield.enabled = use_safe_shield
    env = IoVMECEnv(train_cfg)

    total_env_steps = episodes * train_cfg.episode_steps
    ddqn_cfg = DDQNConfig(
        state_dim=train_cfg.state_dim,
        action_dim=train_cfg.action_dim,
        hidden_dim=128,
        gamma=0.95,
        lr=1e-3,
        lr_min=1.5e-4,
        batch_size=128,
        buffer_capacity=60_000,
        min_buffer_size=1_500,
        tau=0.005,
        update_every=4,
        eps_start=1.0,
        eps_end=0.03,
        eps_decay_steps=int(total_env_steps * 0.60),
        use_safe_shield=use_safe_shield,
        seed=seed,
    )
    agent = DoubleDQNAgent(ddqn_cfg, device=device)

    history: Dict[str, List[float]] = {
        "episode": [],
        "mean_reward": [],
        "sla_violation_pct": [],
        "mean_carbon_mg": [],
        "mean_latency_ms": [],
        "cache_hit_pct": [],
        "shield_intervention_pct": [],
        "epsilon": [],
        "val_episodes": [],
        "val_reward": [],
    }

    best_val_reward = -float("inf")
    best_state_dict = copy.deepcopy(agent.online_net.state_dict())

    t0 = time.perf_counter()
    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed * 100 + ep)
        done = False
        ep_rewards: List[float] = []
        ep_sla: List[bool] = []
        ep_carbon_mg: List[float] = []
        ep_lat_ms: List[float] = []
        ep_hit: List[bool] = []
        ep_intervene: List[bool] = []

        while not done:
            shield_res = env.get_shield_result()
            action, intervened = agent.select_action(
                state=obs,
                shield=env.shield,
                shield_result=shield_res,
                training=True,
            )
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(
                state=obs,
                action=action,
                reward=reward,
                next_state=next_obs,
                done=False,  # continuing MDP truncated at horizon
                next_mask=info["action_mask"],
            )
            progress = agent.total_steps / max(1, total_env_steps)
            agent.update(progress_frac=progress)

            obs = next_obs
            ep_rewards.append(reward)
            ep_sla.append(info["sla_violated"])
            ep_carbon_mg.append(info["carbon_mg"])
            ep_lat_ms.append(info["latency_ms"])
            ep_hit.append(info["cache_hit"])
            ep_intervene.append(intervened)

        history["episode"].append(ep)
        history["mean_reward"].append(float(np.mean(ep_rewards)))
        history["sla_violation_pct"].append(float(np.mean(ep_sla) * 100.0))
        history["mean_carbon_mg"].append(float(np.mean(ep_carbon_mg)))
        history["mean_latency_ms"].append(float(np.mean(ep_lat_ms)))
        history["cache_hit_pct"].append(float(np.mean(ep_hit) * 100.0))
        history["shield_intervention_pct"].append(float(np.mean(ep_intervene) * 100.0))
        history["epsilon"].append(float(agent.epsilon()))

        if ep % 25 == 0 or ep == episodes:
            val_metrics = evaluate_drl_agent(
                name=label,
                agent=agent,
                cfg=train_cfg,
                num_episodes=5,
                base_seed=5000,
            )
            val_r = val_metrics["mean_reward"]
            history["val_episodes"].append(ep)
            history["val_reward"].append(val_r)
            if val_r > best_val_reward:
                best_val_reward = val_r
                best_state_dict = copy.deepcopy(agent.online_net.state_dict())

            elapsed = time.perf_counter() - t0
            print(
                f"[{label}] Ep {ep:3d}/{episodes} | "
                f"TrainR={history['mean_reward'][-1]:+.3f} | "
                f"ValR={val_r:+.3f} (Best={best_val_reward:+.3f}) | "
                f"ValSLA={val_metrics['sla_violation_pct']:.2f}% | "
                f"ValCO2={val_metrics['mean_carbon_mg']:.3f}mg | "
                f"eps={agent.epsilon():.2f} | {elapsed:.1f}s"
            )

    # Restore best validation checkpoint
    agent.online_net.load_state_dict(best_state_dict)
    agent.target_net.load_state_dict(best_state_dict)
    agent.online_net.eval()
    train_time_s = time.perf_counter() - t0
    history["train_time_s"] = round(train_time_s, 2)
    history["best_val_reward"] = round(best_val_reward, 4)
    return agent, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark IoV-MEC Double DQN agents.")
    parser.add_argument("--episodes", type=int, default=350, help="Training episodes per DRL agent.")
    parser.add_argument("--test-episodes", type=int, default=15, help="Held-out evaluation episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (default: cpu).")
    args = parser.parse_args()

    sim_cfg = SimConfig(seed=args.seed)
    models_dir = Path("results/models")
    metrics_dir = Path("results/metrics")
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== FAZ 3 EGITIM BASLIYOR (device={args.device}, episodes={args.episodes}, seed={args.seed}) ===")
    std_agent, std_hist = train_agent(
        label="Double DQN (Standard)",
        sim_cfg=sim_cfg,
        use_safe_shield=False,
        episodes=args.episodes,
        seed=args.seed,
        device=args.device,
    )
    safe_agent, safe_hist = train_agent(
        label="Safe Carbon-Aware DDQN",
        sim_cfg=sim_cfg,
        use_safe_shield=True,
        episodes=args.episodes,
        seed=args.seed,
        device=args.device,
    )

    # Export models & shared config for Layer 2 Docker scheduler
    std_agent.save(models_dir / "std_ddqn.pt", extra_meta={"label": "Double DQN (Standard)"})
    safe_agent.save(models_dir / "safe_ddqn.pt", extra_meta={"label": "Safe Carbon-Aware Double DQN"})
    sim_cfg.save_json(models_dir / "model_config.json")

    print("\n=== 6 YONTEM HELD-OUT TEST KIYASLAMASI (15 Episode x 400 Adim = 6000 Gorev) ===")
    baselines: List[BaseScheduler] = [
        LocalOnlyScheduler(),
        NearestEdgeScheduler(),
        RoundRobinScheduler(),
        GreedyLatencyScheduler(),
    ]
    rows: List[Dict[str, Any]] = [
        evaluate_baseline(b, sim_cfg, num_episodes=args.test_episodes, base_seed=1000)
        for b in baselines
    ]
    rows.append(
        evaluate_drl_agent(
            "Double DQN (Standard)", std_agent, sim_cfg, num_episodes=args.test_episodes, base_seed=1000
        )
    )
    rows.append(
        evaluate_drl_agent(
            "Safe Carbon-Aware DDQN", safe_agent, sim_cfg, num_episodes=args.test_episodes, base_seed=1000
        )
    )

    df = pd.DataFrame(rows)
    show_cols = [
        "policy",
        "mean_reward",
        "mean_latency_ms",
        "p99_latency_ms",
        "mean_energy_j",
        "mean_carbon_mg",
        "total_carbon_g_per_ep",
        "sla_violation_pct",
        "shield_intervention_pct",
        "cache_hit_pct",
        "migration_rate_pct",
    ]
    print(df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== HEDEF DUGUM VE RSU DAGILIMLARI (%) ===")
    for r in rows:
        print(f"  {r['policy']:<24} | Targets={r['target_split_pct']} | RSUs={r['rsu_split_pct']}")

    # Export flat CSV + rich JSON
    flat_df = df.drop(columns=["rsu_split_pct", "target_split_pct"])
    flat_df.to_csv(metrics_dir / "benchmark_summary.csv", index=False)

    summary_payload = {
        "meta": {
            "seed": args.seed,
            "train_episodes": args.episodes,
            "test_episodes": args.test_episodes,
            "episode_steps": sim_cfg.episode_steps,
            "device": args.device,
            "std_train_time_s": std_hist["train_time_s"],
            "safe_train_time_s": safe_hist["train_time_s"],
        },
        "methods": rows,
    }
    (metrics_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (metrics_dir / "training_curves.json").write_text(
        json.dumps({"standard_ddqn": std_hist, "safe_ddqn": safe_hist}, indent=2),
        encoding="utf-8",
    )
    print(f"\nCiktilar kaydedildi: {models_dir}/ ve {metrics_dir}/")


if __name__ == "__main__":
    main()

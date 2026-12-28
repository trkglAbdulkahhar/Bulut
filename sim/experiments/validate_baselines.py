"""Phase 2 verification script: evaluate the 4 baseline schedulers + Safe-RL shield sanity check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from sim.agents.baselines import (
    BaseScheduler,
    GreedyLatencyScheduler,
    LocalOnlyScheduler,
    NearestEdgeScheduler,
    RoundRobinScheduler,
)
from sim.envs.config import SimConfig
from sim.envs.iov_mec_env import IoVMECEnv


def evaluate_policy(
    scheduler: BaseScheduler,
    cfg: SimConfig,
    num_episodes: int = 10,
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
    norm_t_list: List[float] = []
    norm_e_list: List[float] = []
    norm_g_list: List[float] = []
    norm_m_list: List[float] = []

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

            t_n, e_n, g_n, m_n = info["norm_terms"]
            norm_t_list.append(t_n)
            norm_e_list.append(e_n)
            norm_g_list.append(g_n)
            norm_m_list.append(m_n)

    total_tasks = len(latencies_ms)
    rsu_shares = rsu_counts / max(1, rsu_counts.sum())
    rsu_load_std = float(np.std(rsu_shares)) if rsu_counts.sum() > 0 else 0.0

    return {
        "policy": scheduler.name,
        "mean_reward": float(np.mean(rewards)),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p99_latency_ms": float(np.percentile(latencies_ms, 99)),
        "mean_energy_j": float(np.mean(energies_j)),
        "total_carbon_g_per_ep": float(np.sum(carbons_g) / num_episodes),
        "mean_carbon_mg": float(np.mean(carbons_g) * 1000.0),
        "sla_violation_pct": float(np.mean(sla_violations) * 100.0),
        "cache_hit_pct": float(np.mean(cache_hits) * 100.0),
        "edge_cache_hit_pct": float(np.sum(cache_hits) / max(1, edge_tasks) * 100.0),
        "migration_rate_pct": float(migrations / total_tasks * 100.0),
        "mean_migration_ms": float(np.mean(migration_ms_list)) if migration_ms_list else 0.0,
        "rsu_load_std": rsu_load_std,
        "target_split": {k: round(v / total_tasks * 100.0, 1) for k, v in target_counts.items()},
        "mean_norm_terms": {
            "T_tilde": round(float(np.mean(norm_t_list)), 3),
            "E_tilde": round(float(np.mean(norm_e_list)), 3),
            "G_tilde": round(float(np.mean(norm_g_list)), 3),
            "M_tilde": round(float(np.mean(norm_m_list)), 3),
        },
    }


def verify_safe_shield(cfg: SimConfig, episodes: int = 5) -> Dict[str, float]:
    """Sanity-check SafeSLAShield on a random policy: compare unshielded vs shielded."""
    results = {}
    for label, enabled in [("Random (Unshielded)", False), ("Random + Safe-RL Shield", True)]:
        test_cfg = SimConfig.from_dict(cfg.to_dict())
        test_cfg.shield.enabled = enabled
        env = IoVMECEnv(test_cfg)
        rng = np.random.default_rng(777)
        violations = []
        interventions = []
        for ep in range(episodes):
            _, _ = env.reset(seed=2000 + ep)
            done = False
            while not done:
                raw_a = int(rng.integers(0, test_cfg.action_dim))
                shield_res = env.get_shield_result()
                final_a, intervened = env.shield.filter_action(
                    proposed_action=raw_a,
                    q_values=None,
                    shield_result=shield_res,
                    rng=rng,
                    explore=True,
                )
                _, _, term, trunc, info = env.step(final_a)
                done = term or trunc
                violations.append(info["sla_violated"])
                interventions.append(intervened)
        results[label] = {
            "sla_violation_pct": round(float(np.mean(violations) * 100.0), 2),
            "shield_intervention_pct": round(float(np.mean(interventions) * 100.0), 2),
        }
    return results


def main() -> None:
    cfg = SimConfig()
    schedulers: List[BaseScheduler] = [
        LocalOnlyScheduler(),
        NearestEdgeScheduler(),
        RoundRobinScheduler(),
        GreedyLatencyScheduler(),
    ]

    rows = [evaluate_policy(s, cfg, num_episodes=15, base_seed=1000) for s in schedulers]

    df = pd.DataFrame(rows)
    display_cols = [
        "policy",
        "mean_reward",
        "mean_latency_ms",
        "p99_latency_ms",
        "mean_energy_j",
        "mean_carbon_mg",
        "total_carbon_g_per_ep",
        "sla_violation_pct",
        "cache_hit_pct",
        "migration_rate_pct",
    ]
    print("\n=== FAZ 2: BASELINE DOGRULAMA SONUCLARI (15 Episode x 400 Adim = 6000 Gorev) ===")
    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== NORMALIZE ODUL TERIMLERI KALIBRASYON KONTROLU (clip [0, 3.0]) ===")
    for r in rows:
        print(f"  {r['policy']:<18} -> {r['mean_norm_terms']} | target_split={r['target_split']}")

    shield_check = verify_safe_shield(cfg, episodes=5)
    print("\n=== SAFE-RL SHIELD SANITY CHECK (Random Politika Uzerinde) ===")
    for k, v in shield_check.items():
        print(f"  {k:<26} -> {v}")

    out_dir = Path("results/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "phase2_baselines.csv", index=False)
    (out_dir / "phase2_baselines.json").write_text(
        json.dumps({"baselines": rows, "shield_sanity": shield_check}, indent=2),
        encoding="utf-8",
    )
    print(f"\nKaydedildi: {out_dir / 'phase2_baselines.csv'}")


if __name__ == "__main__":
    main()

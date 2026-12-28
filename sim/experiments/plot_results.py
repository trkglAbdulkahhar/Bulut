"""Generate publication-ready benchmark & training plots in results/plots/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "Local-Only": "#64748b",
    "Nearest Edge": "#f59e0b",
    "Round-Robin": "#ef4444",
    "Greedy (Latency)": "#3b82f6",
    "Double DQN (Standard)": "#8b5cf6",
    "Safe Carbon-Aware DDQN": "#10b981",
}


def rolling_mean(arr: List[float], window: int = 15) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) < window:
        return a
    kernel = np.ones(window) / window
    return np.convolve(a, kernel, mode="valid")


def plot_training_curves(curves: Dict[str, Any], out_dir: Path) -> None:
    std = curves["standard_ddqn"]
    safe = curves["safe_ddqn"]
    win = 15

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=160)

    # 1. Episode Mean Reward
    ax = axes[0]
    ep_std = np.array(std["episode"])[win - 1 :]
    ep_safe = np.array(safe["episode"])[win - 1 :]
    ax.plot(std["episode"], std["mean_reward"], color=COLORS["Double DQN (Standard)"], alpha=0.18)
    ax.plot(safe["episode"], safe["mean_reward"], color=COLORS["Safe Carbon-Aware DDQN"], alpha=0.18)
    ax.plot(ep_std, rolling_mean(std["mean_reward"], win), color=COLORS["Double DQN (Standard)"], lw=2.2, label="Double DQN (Standard)")
    ax.plot(ep_safe, rolling_mean(safe["mean_reward"], win), color=COLORS["Safe Carbon-Aware DDQN"], lw=2.4, label="Safe Carbon-Aware DDQN")
    ax.set_title("Eğitim Ödül Yakınsaması (15-Ep Hareketli Ort.)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Ortalama Adım Ödülü")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 2. Training SLA Violations (highlights Safe-RL shield during exploration!)
    ax = axes[1]
    ax.plot(std["episode"], std["sla_violation_pct"], color=COLORS["Double DQN (Standard)"], alpha=0.18)
    ax.plot(safe["episode"], safe["sla_violation_pct"], color=COLORS["Safe Carbon-Aware DDQN"], alpha=0.18)
    ax.plot(ep_std, rolling_mean(std["sla_violation_pct"], win), color=COLORS["Double DQN (Standard)"], lw=2.2, label="Standard (Maskesiz)")
    ax.plot(ep_safe, rolling_mean(safe["sla_violation_pct"], win), color=COLORS["Safe Carbon-Aware DDQN"], lw=2.4, label="Safe-RL Shield Aktif")
    ax.set_title("Eğitim Sırasında SLA İhlal Oranı (%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("SLA İhlali (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 3. Carbon Emission During Training
    ax = axes[2]
    ax.plot(ep_std, rolling_mean(std["mean_carbon_mg"], win), color=COLORS["Double DQN (Standard)"], lw=2.2, label="Double DQN (Standard)")
    ax.plot(ep_safe, rolling_mean(safe["mean_carbon_mg"], win), color=COLORS["Safe Carbon-Aware DDQN"], lw=2.4, label="Safe Carbon-Aware DDQN")
    ax.set_title("Eğitim Boyunca Görev Başı Karbon (mgCO₂)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Ortalama Karbon (mgCO₂)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "01_training_curves.png")
    plt.close(fig)


def plot_latency_and_sla(methods: List[Dict[str, Any]], out_dir: Path) -> None:
    names = [m["policy"] for m in methods]
    mean_lat = [m["mean_latency_ms"] for m in methods]
    p99_lat = [m["p99_latency_ms"] for m in methods]
    sla = [m["sla_violation_pct"] for m in methods]
    colors = [COLORS.get(n, "#334155") for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    x = np.arange(len(names))
    w = 0.36

    # Latency
    ax = axes[0]
    b1 = ax.bar(x - w / 2, mean_lat, width=w, color="#0ea5e9", label="Ortalama Gecikme")
    b2 = ax.bar(x + w / 2, p99_lat, width=w, color="#1e3a8a", alpha=0.85, label="p99 Gecikme")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Gecikme (ms)")
    ax.set_title("Ortalama ve p99 Gecikme Kıyaslaması", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_ylim(0, max(p99_lat) * 1.12)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)

    # SLA Violations
    ax = axes[1]
    bars = ax.bar(x, sla, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("SLA / Deadline İhlal Oranı (%)")
    ax.set_title("SLA İhlal Oranı (Düşük Daha İyi)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(sla) * 1.12)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "02_latency_and_sla.png")
    plt.close(fig)


def plot_carbon_and_targets(methods: List[Dict[str, Any]], out_dir: Path) -> None:
    names = [m["policy"] for m in methods]
    carbon_mg = [m["mean_carbon_mg"] for m in methods]
    energy_j = [m["mean_energy_j"] for m in methods]
    colors = [COLORS.get(n, "#334155") for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    x = np.arange(len(names))

    # Carbon
    ax = axes[0]
    bars = ax.bar(x, carbon_mg, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Görev Başı Karbon (mgCO₂)")
    ax.set_title("Karbon Salımı (Düşük Daha İyi)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(carbon_mg) * 1.14)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    # Energy
    ax = axes[1]
    bars = ax.bar(x, energy_j, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Görev Başı Enerji (Joule)")
    ax.set_title("Enerji Tüketimi (Düşük Daha İyi)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(energy_j) * 1.14)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    # Stacked Target + RSU Breakdown
    ax = axes[2]
    local_s = np.array([m["target_split_pct"]["local"] for m in methods])
    rsu1_s = np.array([m["rsu_split_pct"]["RSU-1"] for m in methods])
    rsu2_s = np.array([m["rsu_split_pct"]["RSU-2"] for m in methods])
    rsu3_s = np.array([m["rsu_split_pct"]["RSU-3"] for m in methods])
    cloud_s = np.array([m["target_split_pct"]["cloud"] for m in methods])

    ax.bar(x, local_s, label="Local (120g)", color="#94a3b8")
    ax.bar(x, rsu1_s, bottom=local_s, label="RSU-1 Yeşil (60g)", color="#10b981")
    ax.bar(x, rsu2_s, bottom=local_s + rsu1_s, label="RSU-2 Hibrit (220g)", color="#3b82f6")
    ax.bar(x, rsu3_s, bottom=local_s + rsu1_s + rsu2_s, label="RSU-3 Şebeke (380g)", color="#f59e0b")
    ax.bar(x, cloud_s, bottom=local_s + rsu1_s + rsu2_s + rsu3_s, label="Cloud (450g)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Görev Dağılımı (%)")
    ax.set_title("Hedef Düğüm ve Karbon Profili Dağılımı", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, frameon=True)
    ax.set_ylim(0, 134)

    fig.tight_layout()
    fig.savefig(out_dir / "03_carbon_and_energy.png")
    plt.close(fig)


def plot_cache_and_migration(methods: List[Dict[str, Any]], out_dir: Path) -> None:
    names = [m["policy"] for m in methods]
    cache_hit = [m["cache_hit_pct"] for m in methods]
    mig_rate = [m["migration_rate_pct"] for m in methods]
    rewards = [m["mean_reward"] for m in methods]
    colors = [COLORS.get(n, "#334155") for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)
    x = np.arange(len(names))

    ax = axes[0]
    bars = ax.bar(x, rewards, color=colors, width=0.58)
    ax.axhline(0.0, color="#334155", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Ortalama Adım Ödülü")
    ax.set_title("Toplam Çok Amaçlı Ödül (Yüksek Daha İyi)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(min(rewards) * 1.14, 0.12)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        val = bar.get_height()
        offset = 0.04 if val >= 0 else -0.17
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.3f}", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, cache_hit, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Önbellek İsabet Oranı (%)")
    ax.set_title("Kenar Önbellek İsabet Oranı (Yüksek Daha İyi)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(cache_hit) * 1.14)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    ax = axes[2]
    bars = ax.bar(x, mig_rate, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Servis Göç Oranı (%)")
    ax.set_title("Hareketlilik Servis Göç Oranı", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(mig_rate) * 1.14)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "04_reward_cache_migration.png")
    plt.close(fig)


def plot_pareto(methods: List[Dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=160)
    offsets = {
        "Local-Only": (-118, 12),
        "Nearest Edge": (12, -8),
        "Round-Robin": (12, -10),
        "Greedy (Latency)": (12, 4),
        "Double DQN (Standard)": (14, 8),
        "Safe Carbon-Aware DDQN": (14, -22),
    }
    for m in methods:
        name = m["policy"]
        lat = m["mean_latency_ms"]
        co2 = m["mean_carbon_mg"]
        sla_ok = max(5.0, 100.0 - m["sla_violation_pct"])
        size = 60 + sla_ok * 3.2
        ax.scatter(
            lat,
            co2,
            s=size,
            color=COLORS.get(name, "#334155"),
            edgecolors="#0f172a",
            linewidths=1.2,
            alpha=0.9,
            zorder=4,
        )
        dx, dy = offsets.get(name, (10, 6))
        ax.annotate(
            f"{name}\n(SLA: {100.0 - m['sla_violation_pct']:.2f}%, R={m['mean_reward']:+.2f})",
            (lat, co2),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            fontweight="bold" if "Safe" in name else "normal",
        )

    ax.set_xlim(25, 445)
    ax.set_ylim(0.02, 0.52)
    ax.set_xlabel("Ortalama Gecikme (ms) — Düşük Daha İyi")
    ax.set_ylabel("Görev Başı Karbon Salımı (mgCO₂) — Düşük Daha İyi")
    ax.set_title("Gecikme – Karbon Pareto Dengesi (Daire Boyutu = SLA Başarımı)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "05_pareto_latency_carbon.png")
    plt.close(fig)


def main() -> None:
    metrics_dir = Path("results/metrics")
    out_dir = Path("results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((metrics_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((metrics_dir / "training_curves.json").read_text(encoding="utf-8"))
    methods = summary["methods"]

    plot_training_curves(curves, out_dir)
    plot_latency_and_sla(methods, out_dir)
    plot_carbon_and_targets(methods, out_dir)
    plot_cache_and_migration(methods, out_dir)
    plot_pareto(methods, out_dir)
    print(f"5 grafik uretildi: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

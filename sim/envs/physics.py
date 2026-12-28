"""Stateless IoV-MEC 3C + Mobility physics, state encoding, and cost calculations.

Shared by:
  - Layer 1 Gymnasium environment (actual step simulation)
  - Safe-RL Action Shield (analytical latency & load prediction)
  - Layer 2 FastAPI DRL Scheduler (identical 22-dim state vector construction)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

import numpy as np

from sim.envs.config import RSUConfig, SimConfig


JOULES_PER_KWH = 3_600_000.0


@dataclass
class VehicleState:
    vehicle_id: int
    position_m: float
    speed_mps: float
    direction: int = 1  # +1 eastbound, -1 westbound
    prev_rsu: int = 0   # 0 = none, 1..3 = RSU id


@dataclass
class TaskSpec:
    data_mb: float
    cpu_gcycles: float
    deadline_s: float
    content_id: int
    state_mb: float
    popularity_score: float  # normalized [0, 1] online popularity estimate


@dataclass
class ActionOutcome:
    action: int
    target_type: str       # "local" | "edge" | "cloud"
    target_rsu: int        # 0 for local/cloud, 1..3 for edge
    cache_write: bool
    cache_hit: bool
    migrated: bool
    latency_s: float
    tx_s: float
    queue_s: float
    exec_s: float
    migration_s: float
    cache_write_s: float
    energy_j: float
    dev_energy_j: float
    node_energy_j: float
    net_energy_j: float
    carbon_g: float
    sla_violated: bool
    reward: float
    norm_terms: Tuple[float, float, float, float]


def decode_action(action: int) -> Tuple[str, int, bool]:
    """Decode discrete action ID in {0..7} -> (target_type, target_rsu, cache_write)."""
    if action == 0:
        return "local", 0, False
    if action in (1, 2, 3):
        return "edge", action, False
    if action in (4, 5, 6):
        return "edge", action - 3, True
    if action == 7:
        return "cloud", 0, False
    raise ValueError(f"Invalid action ID: {action}. Expected integer in 0..7.")


def compute_channel(
    vehicle_pos_m: float,
    rsu: RSUConfig,
    cfg: SimConfig,
) -> Tuple[float, float, bool]:
    """Compute (normalized_channel_gain, uplink_rate_mbps, in_coverage) for vehicle->RSU."""
    net = cfg.network
    dist = max(net.min_distance_m, abs(vehicle_pos_m - rsu.position_m))
    in_coverage = abs(vehicle_pos_m - rsu.position_m) <= rsu.coverage_radius_m

    snr = net.snr_ref_linear * ((net.ref_distance_m / dist) ** net.path_loss_exponent)
    rate_mbps = rsu.bandwidth_mhz * math.log2(1.0 + snr)

    # Normalize gain smoothly to [0, 1] relative to max achievable rate at min_distance_m
    snr_max = net.snr_ref_linear * ((net.ref_distance_m / net.min_distance_m) ** net.path_loss_exponent)
    rate_max = rsu.bandwidth_mhz * math.log2(1.0 + snr_max)
    gain_norm = float(np.clip(rate_mbps / rate_max, 0.0, 1.0))
    if not in_coverage:
        # Outside direct cell radius -> attenuate effective direct channel indicator
        gain_norm *= 0.35
    return gain_norm, float(rate_mbps), in_coverage


def nearest_rsu_index(vehicle_pos_m: float, rsus: Sequence[RSUConfig]) -> int:
    """Return 0-based index of the geographically closest RSU."""
    return int(np.argmin([abs(vehicle_pos_m - r.position_m) for r in rsus]))


def build_state_vector(
    vehicle: VehicleState,
    task: TaskSpec,
    rsu_queues_s: Sequence[float],
    cache_hits: Sequence[bool],
    cloud_queue_s: float,
    cfg: SimConfig,
) -> np.ndarray:
    """Build the canonical 22-dim normalized state vector in [0, 1]^22.

    Order (identical across sim/ and cluster/scheduler):
      [0]     x / L
      [1]     v / v_max
      [2..4]  channel gains g_1, g_2, g_3
      [5..7]  prev_rsu one-hot (RSU 1..3)
      [8]     D_in / D_max
      [9]     C_cpu / C_max
      [10]    deadline / deadline_max
      [11]    content popularity score in [0, 1]
      [12..20] for each RSU j in 1..3: [q_j_norm, cache_hit_j, carbon_j_norm]
      [21]    cloud_queue_norm
    """
    pos_norm = float(np.clip(vehicle.position_m / cfg.vehicle.road_length_m, 0.0, 1.0))
    speed_norm = float(np.clip(vehicle.speed_mps / cfg.vehicle.max_speed_mps, 0.0, 1.0))

    gains = [compute_channel(vehicle.position_m, rsu, cfg)[0] for rsu in cfg.rsus]
    prev_one_hot = [1.0 if vehicle.prev_rsu == (i + 1) else 0.0 for i in range(len(cfg.rsus))]

    data_norm = float(np.clip(task.data_mb / cfg.task.data_max_mb, 0.0, 1.0))
    cpu_norm = float(np.clip(task.cpu_gcycles / cfg.task.cpu_max_gcycles, 0.0, 1.0))
    deadline_norm = float(np.clip(task.deadline_s / cfg.task.deadline_max_s, 0.0, 1.0))
    pop_norm = float(np.clip(task.popularity_score, 0.0, 1.0))

    max_carbon = cfg.max_carbon_intensity
    rsu_feats: List[float] = []
    for i, rsu in enumerate(cfg.rsus):
        q_norm = float(np.clip(rsu_queues_s[i] / cfg.network.max_rsu_queue_s, 0.0, 1.0))
        hit_val = 1.0 if cache_hits[i] else 0.0
        c_norm = float(np.clip(rsu.carbon_intensity_g_per_kwh / max_carbon, 0.0, 1.0))
        rsu_feats.extend([q_norm, hit_val, c_norm])

    cloud_q_norm = float(np.clip(cloud_queue_s / cfg.cloud.max_queue_s, 0.0, 1.0))

    state = np.array(
        [pos_norm, speed_norm]
        + gains
        + prev_one_hot
        + [data_norm, cpu_norm, deadline_norm, pop_norm]
        + rsu_feats
        + [cloud_q_norm],
        dtype=np.float32,
    )
    assert state.shape == (cfg.state_dim,), f"Expected state dim {cfg.state_dim}, got {state.shape}"
    return state


def evaluate_action(
    vehicle: VehicleState,
    task: TaskSpec,
    rsu_queues_s: Sequence[float],
    cache_hits: Sequence[bool],
    cloud_queue_s: float,
    action: int,
    cfg: SimConfig,
    jitter_factor: float = 1.0,
) -> ActionOutcome:
    """Evaluate exact (or analytical when jitter_factor=1.0) cost & reward for an action."""
    target_type, target_rsu, cache_write = decode_action(action)
    net = cfg.network
    veh_cfg = cfg.vehicle
    task_cfg = cfg.task
    rew_cfg = cfg.reward

    tx_s = 0.0
    queue_s = 0.0
    exec_s = 0.0
    migration_s = 0.0
    cache_write_s = 0.0
    dev_energy_j = 0.0
    node_energy_j = 0.0
    net_energy_j = 0.0
    cache_hit = False
    migrated = False
    node_carbon_intensity = veh_cfg.local_carbon_intensity_g_per_kwh

    if target_type == "local":
        exec_s = (task.cpu_gcycles / veh_cfg.local_cpu_ghz) * jitter_factor
        dev_energy_j = veh_cfg.local_power_w * exec_s
        node_carbon_intensity = veh_cfg.local_carbon_intensity_g_per_kwh

    elif target_type == "edge":
        idx = target_rsu - 1
        rsu = cfg.rsus[idx]
        cache_hit = bool(cache_hits[idx])
        node_carbon_intensity = rsu.carbon_intensity_g_per_kwh

        # Wireless uplink (direct if in coverage; otherwise via nearest RSU + fiber backhaul)
        _, direct_rate, in_cov = compute_channel(vehicle.position_m, rsu, cfg)
        eff_data_mb = task.data_mb * (
            1.0 - task_cfg.cache_hit_tx_reduction if cache_hit else 1.0
        )

        if in_cov:
            wireless_tx_s = (eff_data_mb / direct_rate) * jitter_factor
            backhaul_s = 0.0
        else:
            near_idx = nearest_rsu_index(vehicle.position_m, cfg.rsus)
            _, near_rate, _ = compute_channel(vehicle.position_m, cfg.rsus[near_idx], cfg)
            hops = max(1, abs(near_idx - idx))
            wireless_tx_s = (eff_data_mb / near_rate) * jitter_factor
            backhaul_s = (eff_data_mb / net.backhaul_rate_mbps + hops * net.backhaul_hop_delay_s) * jitter_factor

        tx_s = wireless_tx_s + backhaul_s
        queue_s = float(rsu_queues_s[idx])

        eff_cpu = task.cpu_gcycles * (
            1.0 - task_cfg.cache_hit_compute_reduction if cache_hit else 1.0
        )
        exec_s = (eff_cpu / rsu.cpu_ghz) * jitter_factor

        if vehicle.prev_rsu != 0 and vehicle.prev_rsu != target_rsu:
            migrated = True
            mig_hops = max(1, abs(vehicle.prev_rsu - target_rsu))
            migration_s = (
                task.state_mb / net.migration_rate_mbps
                + mig_hops * net.migration_handoff_delay_s
            ) * jitter_factor

        if cache_write and not cache_hit:
            cache_write_s = task_cfg.cache_write_delay_s

        dev_energy_j = veh_cfg.tx_power_w * wireless_tx_s
        node_energy_j = rsu.active_power_w * (exec_s + cache_write_s)
        net_energy_j = net.migration_power_w * (backhaul_s + migration_s)

    else:  # cloud
        near_idx = nearest_rsu_index(vehicle.position_m, cfg.rsus)
        _, near_rate, _ = compute_channel(vehicle.position_m, cfg.rsus[near_idx], cfg)
        wireless_tx_s = (task.data_mb / near_rate) * jitter_factor
        core_rtt_s = cfg.cloud.base_rtt_s * jitter_factor
        tx_s = wireless_tx_s + core_rtt_s
        queue_s = float(cloud_queue_s)
        exec_s = (task.cpu_gcycles / cfg.cloud.cpu_ghz) * jitter_factor
        node_carbon_intensity = cfg.cloud.carbon_intensity_g_per_kwh

        dev_energy_j = veh_cfg.tx_power_w * wireless_tx_s
        node_energy_j = cfg.cloud.active_power_w * exec_s
        net_energy_j = cfg.cloud.core_net_power_w * core_rtt_s

    latency_s = tx_s + queue_s + exec_s + migration_s + cache_write_s
    energy_j = dev_energy_j + node_energy_j + net_energy_j

    carbon_g = (
        (dev_energy_j / JOULES_PER_KWH) * veh_cfg.local_carbon_intensity_g_per_kwh
        + (node_energy_j / JOULES_PER_KWH) * node_carbon_intensity
        + (net_energy_j / JOULES_PER_KWH) * net.grid_network_carbon_g_per_kwh
    )

    sla_violated = latency_s > task.deadline_s

    # Normalized and clipped reward components for stable DRL training
    clip_max = rew_cfg.norm_clip_max
    t_tilde = float(np.clip(latency_s / max(task.deadline_s, 1e-6), 0.0, clip_max))
    e_tilde = float(np.clip(energy_j / rew_cfg.energy_ref_j, 0.0, clip_max))
    g_tilde = float(np.clip(carbon_g / rew_cfg.carbon_ref_g, 0.0, clip_max))
    m_tilde = float(np.clip(migration_s / rew_cfg.migration_ref_s, 0.0, clip_max))

    cost = (
        rew_cfg.w_latency * t_tilde
        + rew_cfg.w_energy * e_tilde
        + rew_cfg.w_carbon * g_tilde
        + rew_cfg.w_migration * m_tilde
    )
    reward = -cost
    if cache_hit:
        reward += rew_cfg.cache_hit_bonus
    if sla_violated:
        overshoot = float(np.clip((latency_s - task.deadline_s) / task.deadline_s, 0.0, 2.0))
        reward -= rew_cfg.sla_violation_penalty + rew_cfg.sla_overshoot_weight * overshoot

    return ActionOutcome(
        action=action,
        target_type=target_type,
        target_rsu=target_rsu,
        cache_write=cache_write,
        cache_hit=cache_hit,
        migrated=migrated,
        latency_s=latency_s,
        tx_s=tx_s,
        queue_s=queue_s,
        exec_s=exec_s,
        migration_s=migration_s,
        cache_write_s=cache_write_s,
        energy_j=energy_j,
        dev_energy_j=dev_energy_j,
        node_energy_j=node_energy_j,
        net_energy_j=net_energy_j,
        carbon_g=carbon_g,
        sla_violated=sla_violated,
        reward=float(reward),
        norm_terms=(t_tilde, e_tilde, g_tilde, m_tilde),
    )

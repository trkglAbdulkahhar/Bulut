"""Configuration dataclasses for the IoV-MEC 3C + Mobility simulation.

All parameters are JSON-serializable so Layer 1 (sim/) and Layer 2 (cluster/scheduler)
share identical normalization constants, topology, and Safe-RL thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RSUConfig:
    rsu_id: int
    name: str
    position_m: float
    coverage_radius_m: float
    cpu_ghz: float
    cache_capacity: int
    carbon_intensity_g_per_kwh: float
    active_power_w: float
    bandwidth_mhz: float = 20.0


@dataclass
class CloudConfig:
    cpu_ghz: float = 40.0
    base_rtt_s: float = 0.060
    carbon_intensity_g_per_kwh: float = 450.0
    active_power_w: float = 220.0
    core_net_power_w: float = 180.0
    max_queue_s: float = 0.50


@dataclass
class VehicleConfig:
    num_vehicles: int = 12
    road_length_m: float = 1500.0
    min_speed_mps: float = 8.0
    max_speed_mps: float = 22.0
    local_cpu_ghz: float = 1.5
    local_power_w: float = 4.5
    tx_power_w: float = 1.2
    local_carbon_intensity_g_per_kwh: float = 120.0


@dataclass
class TaskConfig:
    data_min_mb: float = 0.5
    data_max_mb: float = 4.0
    cpu_min_gcycles: float = 0.15
    cpu_max_gcycles: float = 1.20
    deadline_min_s: float = 0.12
    deadline_max_s: float = 0.30
    state_min_mb: float = 10.0
    state_max_mb: float = 25.0
    num_contents: int = 20
    zipf_alpha: float = 0.95
    cache_hit_compute_reduction: float = 0.68
    cache_hit_tx_reduction: float = 0.35
    cache_write_delay_s: float = 0.003


@dataclass
class NetworkConfig:
    # Simplified Shannon-Hartley constants for realistic V2I throughput (25-115 Mbps)
    snr_ref_linear: float = 250.0
    ref_distance_m: float = 60.0
    path_loss_exponent: float = 2.1
    min_distance_m: float = 20.0
    backhaul_rate_mbps: float = 500.0
    backhaul_hop_delay_s: float = 0.008
    migration_rate_mbps: float = 500.0
    migration_handoff_delay_s: float = 0.010
    migration_power_w: float = 25.0
    grid_network_carbon_g_per_kwh: float = 280.0
    max_rsu_queue_s: float = 0.50
    step_dt_s: float = 0.035
    mobility_dt_s: float = 0.18
    bg_load_prob: float = 0.12
    bg_load_min_s: float = 0.015
    bg_load_max_s: float = 0.055


@dataclass
class RewardConfig:
    w_latency: float = 0.40
    w_energy: float = 0.20
    w_carbon: float = 0.25
    w_migration: float = 0.15
    cache_hit_bonus: float = 0.15
    sla_violation_penalty: float = 2.0
    sla_overshoot_weight: float = 0.50
    # Calibrated reference scales so all normalized terms live in ~[0.1, 2.5]
    energy_ref_j: float = 8.0
    carbon_ref_g: float = 0.0006  # 0.6 mgCO2 = 0.0006 gCO2
    migration_ref_s: float = 0.050
    norm_clip_max: float = 3.0


@dataclass
class SafeShieldConfig:
    enabled: bool = True
    safety_margin: float = 0.95
    critical_queue_ratio: float = 0.92


@dataclass
class SimConfig:
    seed: int = 42
    episode_steps: int = 400
    state_dim: int = 22
    action_dim: int = 8
    stochastic_jitter_std: float = 0.03
    rsus: List[RSUConfig] = field(
        default_factory=lambda: [
            RSUConfig(
                rsu_id=1,
                name="edge-1",
                position_m=250.0,
                coverage_radius_m=350.0,
                cpu_ghz=8.0,
                cache_capacity=6,
                carbon_intensity_g_per_kwh=60.0,
                active_power_w=110.0,
            ),
            RSUConfig(
                rsu_id=2,
                name="edge-2",
                position_m=750.0,
                coverage_radius_m=350.0,
                cpu_ghz=14.0,
                cache_capacity=8,
                carbon_intensity_g_per_kwh=220.0,
                active_power_w=150.0,
            ),
            RSUConfig(
                rsu_id=3,
                name="edge-3",
                position_m=1250.0,
                coverage_radius_m=350.0,
                cpu_ghz=6.0,
                cache_capacity=4,
                carbon_intensity_g_per_kwh=380.0,
                active_power_w=100.0,
            ),
        ]
    )
    cloud: CloudConfig = field(default_factory=CloudConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    shield: SafeShieldConfig = field(default_factory=SafeShieldConfig)

    @property
    def max_carbon_intensity(self) -> float:
        return max(
            [r.carbon_intensity_g_per_kwh for r in self.rsus]
            + [self.cloud.carbon_intensity_g_per_kwh, self.vehicle.local_carbon_intensity_g_per_kwh]
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimConfig":
        return cls(
            seed=data["seed"],
            episode_steps=data["episode_steps"],
            state_dim=data.get("state_dim", 22),
            action_dim=data.get("action_dim", 8),
            stochastic_jitter_std=data.get("stochastic_jitter_std", 0.03),
            rsus=[RSUConfig(**r) for r in data["rsus"]],
            cloud=CloudConfig(**data["cloud"]),
            vehicle=VehicleConfig(**data["vehicle"]),
            task=TaskConfig(**data["task"]),
            network=NetworkConfig(**data["network"]),
            reward=RewardConfig(**data["reward"]),
            shield=SafeShieldConfig(**data["shield"]),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "SimConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

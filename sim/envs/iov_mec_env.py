"""Gymnasium environment for IoV-MEC 3C (Comm/Comp/Cache) + Mobility scheduling."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sim.agents.safe_shield import SafeSLAShield, ShieldResult
from sim.envs.config import SimConfig
from sim.envs.physics import (
    ActionOutcome,
    TaskSpec,
    VehicleState,
    build_state_vector,
    evaluate_action,
)


class LRUCache:
    """Fixed-capacity LRU edge cache for a single RSU."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._store: OrderedDict[int, bool] = OrderedDict()

    def reset(self) -> None:
        self._store.clear()

    def contains(self, content_id: int) -> bool:
        return content_id in self._store

    def touch(self, content_id: int) -> bool:
        if content_id in self._store:
            self._store.move_to_end(content_id)
            return True
        return False

    def put(self, content_id: int) -> None:
        if self.capacity <= 0:
            return
        if content_id in self._store:
            self._store.move_to_end(content_id)
            return
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[content_id] = True

    def items(self) -> List[int]:
        return list(self._store.keys())


class IoVMECEnv(gym.Env):
    """3-Tier IoV-MEC Environment: Vehicles -> 3 Heterogeneous RSUs + LRU Cache -> Cloud."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[SimConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else SimConfig()
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.cfg.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.cfg.action_dim)

        self.shield = SafeSLAShield(self.cfg)
        self.rng = np.random.default_rng(self.cfg.seed)

        # Precompute Zipf content probabilities
        ranks = np.arange(1, self.cfg.task.num_contents + 1, dtype=np.float64)
        weights = 1.0 / (ranks ** self.cfg.task.zipf_alpha)
        self._zipf_probs = weights / weights.sum()

        self.vehicles: List[VehicleState] = []
        self.caches: List[LRUCache] = [LRUCache(r.cache_capacity) for r in self.cfg.rsus]
        self.rsu_queues_s: List[float] = [0.0 for _ in self.cfg.rsus]
        self.cloud_queue_s: float = 0.0

        # Online request counter for content popularity estimation (identical to Redis logic)
        self._content_counts: np.ndarray = np.ones(self.cfg.task.num_contents, dtype=np.float64)
        self._step_count: int = 0

        self.current_vehicle_idx: int = 0
        self.current_task: Optional[TaskSpec] = None
        self._current_obs: Optional[np.ndarray] = None

    def _init_vehicles(self) -> None:
        vcfg = self.cfg.vehicle
        self.vehicles = []
        # Spread vehicles across the 1500m corridor with realistic heterogeneous speeds
        positions = np.linspace(50.0, vcfg.road_length_m - 50.0, vcfg.num_vehicles)
        for vid in range(vcfg.num_vehicles):
            jitter_pos = float(np.clip(positions[vid] + self.rng.uniform(-40.0, 40.0), 0.0, vcfg.road_length_m))
            speed = float(self.rng.uniform(vcfg.min_speed_mps, vcfg.max_speed_mps))
            direction = 1 if (vid % 2 == 0) else -1
            self.vehicles.append(
                VehicleState(
                    vehicle_id=vid,
                    position_m=jitter_pos,
                    speed_mps=speed,
                    direction=direction,
                    prev_rsu=0,
                )
            )

    def _advance_mobility_and_queues(self) -> None:
        dt = self.cfg.network.step_dt_s
        mob_dt = self.cfg.network.mobility_dt_s
        road_len = self.cfg.vehicle.road_length_m

        for v in self.vehicles:
            v.position_m += v.direction * v.speed_mps * mob_dt
            if v.position_m >= road_len:
                v.position_m = road_len - (v.position_m - road_len)
                v.direction = -1
            elif v.position_m <= 0.0:
                v.position_m = -v.position_m
                v.direction = 1

        # Drain server queues over elapsed time dt
        for i in range(len(self.rsu_queues_s)):
            self.rsu_queues_s[i] = max(0.0, self.rsu_queues_s[i] - dt)
            # Occasional background non-IoV edge traffic burst
            if self.rng.random() < self.cfg.network.bg_load_prob:
                burst = float(self.rng.uniform(self.cfg.network.bg_load_min_s, self.cfg.network.bg_load_max_s))
                self.rsu_queues_s[i] = min(self.cfg.network.max_rsu_queue_s, self.rsu_queues_s[i] + burst)

        self.cloud_queue_s = max(0.0, self.cloud_queue_s - dt)

    def _sample_task(self) -> TaskSpec:
        tcfg = self.cfg.task
        content_id = int(self.rng.choice(tcfg.num_contents, p=self._zipf_probs))

        # Online popularity score normalized against max seen count (avoids peeking true Zipf)
        self._content_counts[content_id] += 1.0
        pop_score = float(self._content_counts[content_id] / np.max(self._content_counts))

        # Three realistic IoV task classes: light telemetry, medium vision/map, heavy LiDAR/fusion
        profile = self.rng.choice(3, p=[0.30, 0.45, 0.25])
        if profile == 0:
            data_mb = float(self.rng.uniform(tcfg.data_min_mb, 1.3))
            cpu_gc = float(self.rng.uniform(tcfg.cpu_min_gcycles, 0.38))
            deadline_s = float(self.rng.uniform(0.18, tcfg.deadline_max_s))
        elif profile == 1:
            data_mb = float(self.rng.uniform(1.2, 2.7))
            cpu_gc = float(self.rng.uniform(0.40, 0.85))
            deadline_s = float(self.rng.uniform(0.15, 0.26))
        else:
            data_mb = float(self.rng.uniform(2.4, tcfg.data_max_mb))
            cpu_gc = float(self.rng.uniform(0.80, tcfg.cpu_max_gcycles))
            deadline_s = float(self.rng.uniform(tcfg.deadline_min_s, 0.22))

        state_mb = float(self.rng.uniform(tcfg.state_min_mb, tcfg.state_max_mb))
        return TaskSpec(
            data_mb=data_mb,
            cpu_gcycles=cpu_gc,
            deadline_s=deadline_s,
            content_id=content_id,
            state_mb=state_mb,
            popularity_score=pop_score,
        )

    def get_cache_hits(self, content_id: int) -> List[bool]:
        return [c.contains(content_id) for c in self.caches]

    def get_shield_result(self) -> ShieldResult:
        assert self.current_task is not None
        vehicle = self.vehicles[self.current_vehicle_idx]
        hits = self.get_cache_hits(self.current_task.content_id)
        return self.shield.compute_mask(
            vehicle=vehicle,
            task=self.current_task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=hits,
            cloud_queue_s=self.cloud_queue_s,
        )

    def _build_obs(self) -> np.ndarray:
        assert self.current_task is not None
        vehicle = self.vehicles[self.current_vehicle_idx]
        hits = self.get_cache_hits(self.current_task.content_id)
        return build_state_vector(
            vehicle=vehicle,
            task=self.current_task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=hits,
            cloud_queue_s=self.cloud_queue_s,
            cfg=self.cfg,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._step_count = 0
        self._init_vehicles()
        for c in self.caches:
            c.reset()
        self.rsu_queues_s = [0.0 for _ in self.cfg.rsus]
        self.cloud_queue_s = 0.0
        self._content_counts = np.ones(self.cfg.task.num_contents, dtype=np.float64)

        self.current_vehicle_idx = int(self.rng.integers(0, len(self.vehicles)))
        self.current_task = self._sample_task()
        self._current_obs = self._build_obs()
        shield_res = self.get_shield_result()
        return self._current_obs.copy(), {"action_mask": shield_res.mask.copy()}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.current_task is not None
        vehicle = self.vehicles[self.current_vehicle_idx]
        task = self.current_task
        hits = self.get_cache_hits(task.content_id)

        # Small stochastic wireless/compute jitter around analytical physics
        jitter = float(
            np.clip(self.rng.normal(1.0, self.cfg.stochastic_jitter_std), 0.88, 1.15)
        )
        outcome: ActionOutcome = evaluate_action(
            vehicle=vehicle,
            task=task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=hits,
            cloud_queue_s=self.cloud_queue_s,
            action=int(action),
            cfg=self.cfg,
            jitter_factor=jitter,
        )

        # Apply state transitions (queues, caches, stateful service anchor)
        if outcome.target_type == "edge":
            idx = outcome.target_rsu - 1
            self.rsu_queues_s[idx] = min(
                self.cfg.network.max_rsu_queue_s,
                self.rsu_queues_s[idx] + outcome.exec_s + outcome.cache_write_s,
            )
            if outcome.cache_hit:
                self.caches[idx].touch(task.content_id)
            if outcome.cache_write:
                self.caches[idx].put(task.content_id)
            vehicle.prev_rsu = outcome.target_rsu
        elif outcome.target_type == "cloud":
            self.cloud_queue_s = min(
                self.cfg.cloud.max_queue_s,
                self.cloud_queue_s + outcome.exec_s,
            )

        self._step_count += 1
        terminated = False
        truncated = self._step_count >= self.cfg.episode_steps

        # Advance vehicles & drain queues, then pick next active vehicle & task
        self._advance_mobility_and_queues()
        self.current_vehicle_idx = int(self.rng.integers(0, len(self.vehicles)))
        self.current_task = self._sample_task()
        self._current_obs = self._build_obs()
        next_shield = self.get_shield_result()

        info: Dict[str, Any] = {
            "action": outcome.action,
            "target_type": outcome.target_type,
            "target_rsu": outcome.target_rsu,
            "latency_ms": outcome.latency_s * 1000.0,
            "deadline_ms": task.deadline_s * 1000.0,
            "energy_j": outcome.energy_j,
            "carbon_g": outcome.carbon_g,
            "carbon_mg": outcome.carbon_g * 1000.0,
            "cache_hit": outcome.cache_hit,
            "cache_write": outcome.cache_write,
            "migrated": outcome.migrated,
            "migration_ms": outcome.migration_s * 1000.0,
            "sla_violated": outcome.sla_violated,
            "norm_terms": outcome.norm_terms,
            "rsu_queues_s": list(self.rsu_queues_s),
            "action_mask": next_shield.mask.copy(),
        }
        return self._current_obs.copy(), outcome.reward, terminated, truncated, info

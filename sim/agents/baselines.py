"""Four baseline schedulers for IoV-MEC benchmarking.

1. LocalOnlyScheduler: Always executes locally on the vehicle (a = 0).
2. NearestEdgeScheduler: Always offloads to the geographically nearest RSU with LRU caching.
3. RoundRobinScheduler: Cycles tasks across RSU-1, RSU-2, RSU-3 with LRU caching.
4. GreedyLatencyScheduler: Picks the action minimizing instantaneous predicted latency.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from sim.envs.iov_mec_env import IoVMECEnv
from sim.envs.physics import evaluate_action, nearest_rsu_index


class BaseScheduler(ABC):
    name: str

    def reset(self) -> None:
        pass

    @abstractmethod
    def select_action(self, obs: np.ndarray, env: IoVMECEnv) -> int:
        raise NotImplementedError


class LocalOnlyScheduler(BaseScheduler):
    name = "Local-Only"

    def select_action(self, obs: np.ndarray, env: IoVMECEnv) -> int:
        return 0


class NearestEdgeScheduler(BaseScheduler):
    name = "Nearest Edge"

    def select_action(self, obs: np.ndarray, env: IoVMECEnv) -> int:
        vehicle = env.vehicles[env.current_vehicle_idx]
        idx = nearest_rsu_index(vehicle.position_m, env.cfg.rsus)
        # Actions 4, 5, 6 = offload to RSU 1, 2, 3 + LRU cache
        return 4 + idx


class RoundRobinScheduler(BaseScheduler):
    name = "Round-Robin"

    def __init__(self) -> None:
        self._counter = 0

    def reset(self) -> None:
        self._counter = 0

    def select_action(self, obs: np.ndarray, env: IoVMECEnv) -> int:
        rsu_idx = self._counter % len(env.cfg.rsus)
        self._counter += 1
        return 4 + rsu_idx


class GreedyLatencyScheduler(BaseScheduler):
    """Latency-greedy scheduler (always caches when choosing edge, ignores carbon)."""

    name = "Greedy (Latency)"

    def select_action(self, obs: np.ndarray, env: IoVMECEnv) -> int:
        assert env.current_task is not None
        vehicle = env.vehicles[env.current_vehicle_idx]
        hits = env.get_cache_hits(env.current_task.content_id)

        # Evaluate local (0), edge+cache (4, 5, 6), and cloud (7)
        candidate_actions = [0, 4, 5, 6, 7]
        best_action = 0
        best_latency = float("inf")
        for a in candidate_actions:
            out = evaluate_action(
                vehicle=vehicle,
                task=env.current_task,
                rsu_queues_s=env.rsu_queues_s,
                cache_hits=hits,
                cloud_queue_s=env.cloud_queue_s,
                action=a,
                cfg=env.cfg,
                jitter_factor=1.0,
            )
            if out.latency_s < best_latency:
                best_latency = out.latency_s
                best_action = a
        return best_action

"""Safe-RL / SLA Guard Layer (Predictive Action Masking & Shielding).

Blocks exploration or overload actions predicted to violate the task deadline or
exceed the critical server queue threshold. Can be toggled on/off for ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from sim.envs.config import SimConfig
from sim.envs.physics import (
    TaskSpec,
    VehicleState,
    decode_action,
    evaluate_action,
)


@dataclass
class ShieldResult:
    mask: np.ndarray                # shape (8,), bool: True = safe/valid
    predicted_latencies_s: np.ndarray  # shape (8,), float
    fallback_action: int            # min-latency action if no action satisfies SLA
    any_safe: bool


class SafeSLAShield:
    """Analytical predictive action mask & fallback shield for IoV-MEC."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg

    def compute_mask(
        self,
        vehicle: VehicleState,
        task: TaskSpec,
        rsu_queues_s: Sequence[float],
        cache_hits: Sequence[bool],
        cloud_queue_s: float,
    ) -> ShieldResult:
        n_actions = self.cfg.action_dim
        pred_latencies = np.zeros(n_actions, dtype=np.float32)
        mask = np.zeros(n_actions, dtype=bool)

        safe_deadline = self.cfg.shield.safety_margin * task.deadline_s
        crit_q = self.cfg.shield.critical_queue_ratio

        for a in range(n_actions):
            outcome = evaluate_action(
                vehicle=vehicle,
                task=task,
                rsu_queues_s=rsu_queues_s,
                cache_hits=cache_hits,
                cloud_queue_s=cloud_queue_s,
                action=a,
                cfg=self.cfg,
                jitter_factor=1.0,
            )
            pred_latencies[a] = outcome.latency_s

            target_type, target_rsu, _ = decode_action(a)
            if target_type == "edge":
                q_ratio = rsu_queues_s[target_rsu - 1] / self.cfg.network.max_rsu_queue_s
            elif target_type == "cloud":
                q_ratio = cloud_queue_s / self.cfg.cloud.max_queue_s
            else:
                q_ratio = 0.0

            if outcome.latency_s <= safe_deadline and q_ratio < crit_q:
                mask[a] = True

        fallback_action = int(np.argmin(pred_latencies))
        return ShieldResult(
            mask=mask,
            predicted_latencies_s=pred_latencies,
            fallback_action=fallback_action,
            any_safe=bool(np.any(mask)),
        )

    def filter_action(
        self,
        proposed_action: int,
        q_values: np.ndarray | None,
        shield_result: ShieldResult,
        rng: np.random.Generator | None = None,
        explore: bool = False,
    ) -> Tuple[int, bool]:
        """Apply the safety mask to a proposed action or Q-value vector.

        Returns:
            (selected_action, intervened)
        """
        if not self.cfg.shield.enabled:
            return proposed_action, False

        if not shield_result.any_safe:
            chosen = shield_result.fallback_action
            return chosen, (chosen != proposed_action)

        valid_actions = np.flatnonzero(shield_result.mask)
        if explore:
            if shield_result.mask[proposed_action]:
                return proposed_action, False
            chosen = int(rng.choice(valid_actions)) if rng is not None else int(valid_actions[0])
            return chosen, True

        if shield_result.mask[proposed_action]:
            return proposed_action, False

        if q_values is not None:
            masked_q = np.where(shield_result.mask, q_values, -np.inf)
            chosen = int(np.argmax(masked_q))
            return chosen, True

        # No Q-values provided: pick lowest predicted latency among safe actions
        safe_latencies = np.where(shield_result.mask, shield_result.predicted_latencies_s, np.inf)
        chosen = int(np.argmin(safe_latencies))
        return chosen, True

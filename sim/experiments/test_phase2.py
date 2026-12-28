"""Unit tests for Phase 2: determinism, state bounds, reward clipping, and Safe-RL shield."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from sim.envs.config import SimConfig
from sim.envs.iov_mec_env import IoVMECEnv


def test_determinism_and_bounds() -> None:
    cfg = SimConfig(seed=42, episode_steps=50)
    env1 = IoVMECEnv(cfg)
    env2 = IoVMECEnv(cfg)

    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)
    assert np.array_equal(obs1, obs2), "Initial observations must match for identical seeds."

    for step in range(50):
        a = step % cfg.action_dim
        o1, r1, t1, tr1, info1 = env1.step(a)
        o2, r2, t2, tr2, info2 = env2.step(a)

        assert o1.shape == (22,)
        assert np.all(o1 >= 0.0) and np.all(o1 <= 1.0), f"Obs out of [0,1]: {o1}"
        assert np.array_equal(o1, o2), f"Step {step} obs mismatch!"
        assert r1 == r2 and t1 == t2 and tr1 == tr2, f"Step {step} reward/done mismatch!"

        for term in info1["norm_terms"]:
            assert 0.0 <= term <= cfg.reward.norm_clip_max, f"Norm term not clipped: {term}"


def test_shield_fallback_under_congestion() -> None:
    cfg = SimConfig(seed=42)
    env = IoVMECEnv(cfg)
    env.reset(seed=42)

    # Force extreme congestion across all RSUs and Cloud + tight deadline
    env.rsu_queues_s = [cfg.network.max_rsu_queue_s] * len(cfg.rsus)
    env.cloud_queue_s = cfg.cloud.max_queue_s
    assert env.current_task is not None
    env.current_task.deadline_s = 0.05
    env.current_task.cpu_gcycles = 1.2

    res = env.get_shield_result()
    assert not res.any_safe, "No action should be safe under extreme congestion."
    chosen, intervened = env.shield.filter_action(
        proposed_action=0,
        q_values=np.ones(cfg.action_dim),
        shield_result=res,
        explore=False,
    )
    assert chosen == res.fallback_action
    assert chosen == int(np.argmin(res.predicted_latencies_s))
    assert isinstance(intervened, bool)


def test_config_json_roundtrip() -> None:
    cfg = SimConfig()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cfg.json"
        cfg.save_json(p)
        loaded = SimConfig.load_json(p)
        assert cfg.to_dict() == loaded.to_dict()


if __name__ == "__main__":
    test_determinism_and_bounds()
    test_shield_fallback_under_congestion()
    test_config_json_roundtrip()
    print("ALL PHASE 2 UNIT TESTS PASSED.")

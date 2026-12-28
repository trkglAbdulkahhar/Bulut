"""FastAPI DRL Scheduler + Dashboard Gateway for Layer 2 (IoV-MEC Cluster).

Loads the Phase 3 trained Double DQN checkpoints (`safe_ddqn.pt`, `std_ddqn.pt`)
and `model_config.json`, constructs the exact 22-dim state vector from live cluster
telemetry + Redis edge cache, applies the Safe-RL SLA Shield, dispatches real HTTP
requests to Edge/Cloud containers, and streams live telemetry to the Web Dashboard.
"""

from __future__ import annotations

import asyncio
from collections import deque
import json
import os
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Set
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
import numpy as np
from pydantic import BaseModel

from cluster.scheduler.cache_store import EdgeCacheStore
from sim.agents.double_dqn import DoubleDQNAgent
from sim.agents.safe_shield import SafeSLAShield
from sim.envs.config import SimConfig
from sim.envs.physics import (
    TaskSpec,
    VehicleState,
    build_state_vector,
    compute_channel,
    decode_action,
    evaluate_action,
    nearest_rsu_index,
)


PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "results" / "models"))
METRICS_DIR = Path(os.getenv("METRICS_DIR", PROJECT_ROOT / "results" / "metrics"))
PLOTS_DIR = Path(os.getenv("PLOTS_DIR", PROJECT_ROOT / "results" / "plots"))
DASHBOARD_DIR = Path(os.getenv("DASHBOARD_DIR", PROJECT_ROOT / "dashboard"))

EDGE_URLS = {
    1: os.getenv("EDGE1_URL", "http://edge-1:8001"),
    2: os.getenv("EDGE2_URL", "http://edge-2:8002"),
    3: os.getenv("EDGE3_URL", "http://edge-3:8003"),
}
CLOUD_URL = os.getenv("CLOUD_URL", "http://cloud:8004")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

VALID_POLICIES = {
    "safe_ddqn": "Safe Carbon-Aware DDQN",
    "std_ddqn": "Double DQN (Standard)",
    "greedy": "Greedy (Latency)",
    "nearest_edge": "Nearest Edge",
    "round_robin": "Round-Robin",
    "local_only": "Local-Only",
}


class ScheduleTaskRequest(BaseModel):
    vehicle_id: int
    position_m: float
    speed_mps: float
    direction: int = 1
    prev_rsu: int = 0
    data_mb: float
    cpu_gcycles: float
    deadline_s: float
    content_id: int
    state_mb: float = 16.0


class VehicleSyncItem(BaseModel):
    vehicle_id: int
    position_m: float
    speed_mps: float
    direction: int = 1
    prev_rsu: int = 0


class VehicleSyncRequest(BaseModel):
    vehicles: List[VehicleSyncItem]


class PolicyUpdateRequest(BaseModel):
    policy: Optional[str] = None
    safe_shield_enabled: Optional[bool] = None
    traffic_mode: Optional[str] = None  # "normal" | "burst"


class LiveMetrics:
    def __init__(self, window: int = 200) -> None:
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.total_tasks = 0
        self.latencies_ms: Deque[float] = deque(maxlen=self.window)
        self.energies_j: Deque[float] = deque(maxlen=self.window)
        self.carbons_mg: Deque[float] = deque(maxlen=self.window)
        self.sla_violations: Deque[int] = deque(maxlen=self.window)
        self.cache_hits: Deque[int] = deque(maxlen=self.window)
        self.migrations: Deque[int] = deque(maxlen=self.window)
        self.interventions: Deque[int] = deque(maxlen=self.window)
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=18)
        self.target_counts: Dict[str, int] = {
            "local": 0,
            "edge-1": 0,
            "edge-2": 0,
            "edge-3": 0,
            "cloud": 0,
        }
        self.total_carbon_g = 0.0

    def record(self, event: Dict[str, Any]) -> None:
        self.total_tasks += 1
        self.latencies_ms.append(float(event["latency_ms"]))
        self.energies_j.append(float(event["energy_j"]))
        self.carbons_mg.append(float(event["carbon_mg"]))
        self.sla_violations.append(1 if event["sla_violated"] else 0)
        self.cache_hits.append(1 if event["cache_hit"] else 0)
        self.migrations.append(1 if event["migrated"] else 0)
        self.interventions.append(1 if event["shield_intervened"] else 0)
        self.total_carbon_g += float(event["carbon_mg"]) / 1000.0
        target = event["target_label"]
        if target in self.target_counts:
            self.target_counts[target] += 1
        self.recent_events.appendleft(event)

    def summary(self) -> Dict[str, Any]:
        n = len(self.latencies_ms)
        if n == 0:
            return {
                "total_tasks": 0,
                "window_tasks": 0,
                "mean_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
                "mean_energy_j": 0.0,
                "mean_carbon_mg": 0.0,
                "total_carbon_g": 0.0,
                "sla_violation_pct": 0.0,
                "sla_compliance_pct": 100.0,
                "cache_hit_pct": 0.0,
                "migration_rate_pct": 0.0,
                "shield_intervention_pct": 0.0,
                "target_counts": dict(self.target_counts),
            }

        lats = np.asarray(self.latencies_ms, dtype=np.float64)
        sla_v = float(np.mean(self.sla_violations) * 100.0)
        return {
            "total_tasks": self.total_tasks,
            "window_tasks": n,
            "mean_latency_ms": round(float(np.mean(lats)), 2),
            "p99_latency_ms": round(float(np.percentile(lats, 99)), 2),
            "mean_energy_j": round(float(np.mean(self.energies_j)), 3),
            "mean_carbon_mg": round(float(np.mean(self.carbons_mg)), 3),
            "total_carbon_g": round(self.total_carbon_g, 4),
            "sla_violation_pct": round(sla_v, 2),
            "sla_compliance_pct": round(100.0 - sla_v, 2),
            "cache_hit_pct": round(float(np.mean(self.cache_hits) * 100.0), 1),
            "migration_rate_pct": round(float(np.mean(self.migrations) * 100.0), 1),
            "shield_intervention_pct": round(float(np.mean(self.interventions) * 100.0), 1),
            "target_counts": dict(self.target_counts),
        }


class ClusterOrchestrator:
    def __init__(self) -> None:
        cfg_path = MODELS_DIR / "model_config.json"
        self.cfg: SimConfig = SimConfig.load_json(cfg_path) if cfg_path.exists() else SimConfig()
        self.shield = SafeSLAShield(self.cfg)

        self.safe_agent: Optional[DoubleDQNAgent] = None
        self.std_agent: Optional[DoubleDQNAgent] = None
        if (MODELS_DIR / "safe_ddqn.pt").exists():
            self.safe_agent = DoubleDQNAgent.load(MODELS_DIR / "safe_ddqn.pt", device="cpu")
        if (MODELS_DIR / "std_ddqn.pt").exists():
            self.std_agent = DoubleDQNAgent.load(MODELS_DIR / "std_ddqn.pt", device="cpu")

        self.cache = EdgeCacheStore(
            capacities={r.rsu_id: r.cache_capacity for r in self.cfg.rsus},
            num_contents=self.cfg.task.num_contents,
            redis_url=REDIS_URL,
        )

        self.active_policy: str = "safe_ddqn"
        self.safe_shield_enabled: bool = True
        self.traffic_mode: str = "normal"
        self.rr_counter: int = 0

        self.metrics = LiveMetrics(window=200)
        self.vehicles: Dict[int, Dict[str, Any]] = {}
        self.rsu_queues_s: List[float] = [0.0, 0.0, 0.0]
        self.cloud_queue_s: float = 0.0
        self.node_health: Dict[str, Dict[str, Any]] = {}
        self.last_health_poll: float = 0.0
        self.ws_clients: Set[WebSocket] = set()
        self.http: Optional[httpx.AsyncClient] = None

    async def startup(self) -> None:
        self.http = httpx.AsyncClient(timeout=5.0)
        await self.poll_nodes_health(force=True)

    async def shutdown(self) -> None:
        if self.http is not None:
            await self.http.aclose()

    async def poll_nodes_health(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self.last_health_poll) < 0.25:
            return
        self.last_health_poll = now
        if self.http is None:
            return

        async def _fetch(name: str, url: str) -> tuple[str, Dict[str, Any]]:
            try:
                resp = await self.http.get(f"{url}/health")  # type: ignore[union-attr]
                resp.raise_for_status()
                return name, resp.json()
            except Exception as exc:
                return name, {"status": "offline", "name": name, "error": str(exc), "queue_s": 0.0, "queue_ratio": 0.0}

        targets = [
            ("edge-1", EDGE_URLS[1]),
            ("edge-2", EDGE_URLS[2]),
            ("edge-3", EDGE_URLS[3]),
            ("cloud", CLOUD_URL),
        ]
        results = await asyncio.gather(*[_fetch(n, u) for n, u in targets])
        for name, data in results:
            self.node_health[name] = data
            if name == "edge-1":
                self.rsu_queues_s[0] = float(data.get("queue_s", 0.0))
            elif name == "edge-2":
                self.rsu_queues_s[1] = float(data.get("queue_s", 0.0))
            elif name == "edge-3":
                self.rsu_queues_s[2] = float(data.get("queue_s", 0.0))
            elif name == "cloud":
                self.cloud_queue_s = float(data.get("queue_s", 0.0))

    def select_action(
        self,
        state_vec: np.ndarray,
        vehicle: VehicleState,
        task: TaskSpec,
        cache_hits: List[bool],
    ) -> tuple[int, bool, Dict[str, Any]]:
        """Choose discrete action in 0..7 according to active policy + Safe-RL shield."""
        self.cfg.shield.enabled = self.safe_shield_enabled
        shield_res = self.shield.compute_mask(
            vehicle=vehicle,
            task=task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=cache_hits,
            cloud_queue_s=self.cloud_queue_s,
        )

        intervened = False
        q_vals: Optional[np.ndarray] = None

        if self.active_policy == "safe_ddqn" and self.safe_agent is not None:
            self.safe_agent.cfg.use_safe_shield = self.safe_shield_enabled
            q_vals = self.safe_agent.predict_q(state_vec)
            action, intervened = self.safe_agent.select_action(
                state=state_vec,
                shield=self.shield,
                shield_result=shield_res,
                training=False,
            )
        elif self.active_policy == "std_ddqn" and self.std_agent is not None:
            self.std_agent.cfg.use_safe_shield = False
            q_vals = self.std_agent.predict_q(state_vec)
            action = int(np.argmax(q_vals))
        elif self.active_policy == "greedy":
            best_a, best_lat = 0, float("inf")
            for a in (0, 4, 5, 6, 7):
                out = evaluate_action(
                    vehicle, task, self.rsu_queues_s, cache_hits, self.cloud_queue_s, a, self.cfg
                )
                if out.latency_s < best_lat:
                    best_lat = out.latency_s
                    best_a = a
            action = best_a
        elif self.active_policy == "nearest_edge":
            idx = nearest_rsu_index(vehicle.position_m, self.cfg.rsus)
            action = 4 + idx
        elif self.active_policy == "round_robin":
            idx = self.rr_counter % len(self.cfg.rsus)
            self.rr_counter += 1
            action = 4 + idx
        else:  # local_only
            action = 0

        debug = {
            "safe_mask": [bool(x) for x in shield_res.mask],
            "any_safe": shield_res.any_safe,
            "q_values": [round(float(x), 3) for x in q_vals] if q_vals is not None else None,
        }
        return int(action), bool(intervened), debug

    async def schedule_and_execute(self, req: ScheduleTaskRequest) -> Dict[str, Any]:
        await self.poll_nodes_health(force=False)

        pop_score = self.cache.record_content_request(req.content_id)
        rsu_ids = [r.rsu_id for r in self.cfg.rsus]
        cache_hits = self.cache.get_cache_hits(req.content_id, rsu_ids)

        prev_rsu = self.vehicles.get(req.vehicle_id, {}).get("prev_rsu", req.prev_rsu)
        vehicle = VehicleState(
            vehicle_id=req.vehicle_id,
            position_m=req.position_m,
            speed_mps=req.speed_mps,
            direction=req.direction,
            prev_rsu=prev_rsu,
        )
        task = TaskSpec(
            data_mb=req.data_mb,
            cpu_gcycles=req.cpu_gcycles,
            deadline_s=req.deadline_s,
            content_id=req.content_id,
            state_mb=req.state_mb,
            popularity_score=pop_score,
        )

        state_vec = build_state_vector(
            vehicle=vehicle,
            task=task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=cache_hits,
            cloud_queue_s=self.cloud_queue_s,
            cfg=self.cfg,
        )

        action, intervened, debug = self.select_action(state_vec, vehicle, task, cache_hits)
        target_type, target_rsu, cache_write = decode_action(action)
        task_id = uuid.uuid4().hex[:10]

        # Compute physical network/migration transfer components identically to sim/envs/physics.py
        analytical = evaluate_action(
            vehicle=vehicle,
            task=task,
            rsu_queues_s=self.rsu_queues_s,
            cache_hits=cache_hits,
            cloud_queue_s=self.cloud_queue_s,
            action=action,
            cfg=self.cfg,
            jitter_factor=1.0,
        )

        if target_type == "local":
            # Simulate local vehicle OBU execution (capped sleep for responsive live demo while preserving true ms)
            await asyncio.sleep(min(0.25, analytical.latency_s))
            exec_result = {
                "task_id": task_id,
                "node": "local",
                "rsu_id": 0,
                "cache_hit": False,
                "migrated": False,
                "latency_ms": round(analytical.latency_s * 1000.0, 2),
                "tx_ms": 0.0,
                "queue_ms": 0.0,
                "exec_ms": round(analytical.exec_s * 1000.0, 2),
                "migration_ms": 0.0,
                "energy_j": round(analytical.energy_j, 4),
                "carbon_mg": round(analytical.carbon_g * 1000.0, 4),
            }
            target_label = "local"

        elif target_type == "edge":
            idx = target_rsu - 1
            rsu = self.cfg.rsus[idx]
            hit = cache_hits[idx]
            eff_data = task.data_mb * (1.0 - self.cfg.task.cache_hit_tx_reduction if hit else 1.0)
            _, direct_rate, in_cov = compute_channel(vehicle.position_m, rsu, self.cfg)
            if in_cov:
                wireless_tx_s = eff_data / direct_rate
                backhaul_s = 0.0
            else:
                near_idx = nearest_rsu_index(vehicle.position_m, self.cfg.rsus)
                _, near_rate, _ = compute_channel(vehicle.position_m, self.cfg.rsus[near_idx], self.cfg)
                hops = max(1, abs(near_idx - idx))
                wireless_tx_s = eff_data / near_rate
                backhaul_s = eff_data / self.cfg.network.backhaul_rate_mbps + hops * self.cfg.network.backhaul_hop_delay_s

            payload = {
                "task_id": task_id,
                "vehicle_id": req.vehicle_id,
                "content_id": req.content_id,
                "data_mb": req.data_mb,
                "cpu_gcycles": req.cpu_gcycles,
                "cache_hit": hit,
                "cache_write": cache_write,
                "migrated": analytical.migrated,
                "wireless_tx_s": wireless_tx_s,
                "backhaul_s": backhaul_s,
                "migration_s": analytical.migration_s,
                "cache_write_s": self.cfg.task.cache_write_delay_s if (cache_write and not hit) else 0.0,
            }
            assert self.http is not None
            resp = await self.http.post(f"{EDGE_URLS[target_rsu]}/execute", json=payload)
            resp.raise_for_status()
            exec_result = resp.json()

            self.rsu_queues_s[idx] = float(exec_result.get("queue_s_after", self.rsu_queues_s[idx]))
            if hit:
                self.cache.touch(target_rsu, req.content_id)
            if cache_write:
                self.cache.put(target_rsu, req.content_id)
            prev_rsu = target_rsu
            target_label = f"edge-{target_rsu}"

        else:  # cloud
            near_idx = nearest_rsu_index(vehicle.position_m, self.cfg.rsus)
            _, near_rate, _ = compute_channel(vehicle.position_m, self.cfg.rsus[near_idx], self.cfg)
            wireless_tx_s = task.data_mb / near_rate
            payload = {
                "task_id": task_id,
                "vehicle_id": req.vehicle_id,
                "content_id": req.content_id,
                "data_mb": req.data_mb,
                "cpu_gcycles": req.cpu_gcycles,
                "wireless_tx_s": wireless_tx_s,
                "core_rtt_s": self.cfg.cloud.base_rtt_s,
            }
            assert self.http is not None
            resp = await self.http.post(f"{CLOUD_URL}/execute", json=payload)
            resp.raise_for_status()
            exec_result = resp.json()
            self.cloud_queue_s = float(exec_result.get("queue_s_after", self.cloud_queue_s))
            target_label = "cloud"

        deadline_ms = round(req.deadline_s * 1000.0, 1)
        latency_ms = float(exec_result["latency_ms"])
        sla_violated = latency_ms > deadline_ms

        event = {
            "task_id": task_id,
            "timestamp": round(time.time(), 3),
            "vehicle_id": req.vehicle_id,
            "position_m": round(req.position_m, 1),
            "content_id": req.content_id,
            "policy": self.active_policy,
            "action": action,
            "target_type": target_type,
            "target_rsu": target_rsu,
            "target_label": target_label,
            "prev_rsu_before": vehicle.prev_rsu,
            "cache_hit": bool(exec_result["cache_hit"]),
            "cache_write": cache_write,
            "migrated": bool(exec_result["migrated"]),
            "shield_intervened": intervened,
            "latency_ms": latency_ms,
            "deadline_ms": deadline_ms,
            "sla_violated": sla_violated,
            "energy_j": float(exec_result["energy_j"]),
            "carbon_mg": float(exec_result["carbon_mg"]),
            "migration_ms": float(exec_result.get("migration_ms", 0.0)),
            "debug": debug,
        }

        self.vehicles[req.vehicle_id] = {
            "vehicle_id": req.vehicle_id,
            "position_m": round(req.position_m, 1),
            "speed_mps": round(req.speed_mps, 1),
            "direction": req.direction,
            "prev_rsu": prev_rsu,
            "last_target": target_label,
            "last_cache_hit": event["cache_hit"],
            "last_migrated": event["migrated"],
            "last_sla_violated": sla_violated,
            "last_updated": event["timestamp"],
        }

        self.metrics.record(event)
        await self.broadcast_live()
        return event

    def live_snapshot(self) -> Dict[str, Any]:
        cached_items = self.cache.get_all_cached_items()
        rsus_view = []
        for i, r in enumerate(self.cfg.rsus):
            h = self.node_health.get(r.name, {})
            rsus_view.append(
                {
                    "rsu_id": r.rsu_id,
                    "name": r.name,
                    "position_m": r.position_m,
                    "coverage_radius_m": r.coverage_radius_m,
                    "cpu_ghz": r.cpu_ghz,
                    "carbon_intensity_g_per_kwh": r.carbon_intensity_g_per_kwh,
                    "cache_capacity": r.cache_capacity,
                    "cached_items": cached_items.get(r.rsu_id, []),
                    "queue_s": round(self.rsu_queues_s[i], 4),
                    "queue_ratio": round(min(1.0, self.rsu_queues_s[i] / self.cfg.network.max_rsu_queue_s), 3),
                    "status": h.get("status", "unknown"),
                    "total_tasks": h.get("total_tasks", 0),
                }
            )
        cloud_h = self.node_health.get("cloud", {})
        return {
            "timestamp": round(time.time(), 3),
            "active_policy": self.active_policy,
            "active_policy_label": VALID_POLICIES.get(self.active_policy, self.active_policy),
            "safe_shield_enabled": self.safe_shield_enabled,
            "traffic_mode": self.traffic_mode,
            "cache_backend": self.cache.backend,
            "models_loaded": {
                "safe_ddqn": self.safe_agent is not None,
                "std_ddqn": self.std_agent is not None,
            },
            "road_length_m": self.cfg.vehicle.road_length_m,
            "rsus": rsus_view,
            "cloud": {
                "name": "cloud",
                "cpu_ghz": self.cfg.cloud.cpu_ghz,
                "base_rtt_ms": round(self.cfg.cloud.base_rtt_s * 1000.0, 1),
                "carbon_intensity_g_per_kwh": self.cfg.cloud.carbon_intensity_g_per_kwh,
                "queue_s": round(self.cloud_queue_s, 4),
                "queue_ratio": round(min(1.0, self.cloud_queue_s / self.cfg.cloud.max_queue_s), 3),
                "status": cloud_h.get("status", "unknown"),
                "total_tasks": cloud_h.get("total_tasks", 0),
            },
            "vehicles": sorted(self.vehicles.values(), key=lambda x: x["vehicle_id"]),
            "metrics": self.metrics.summary(),
            "recent_events": list(self.metrics.recent_events),
        }

    async def broadcast_live(self) -> None:
        if not self.ws_clients:
            return
        payload = json.dumps(self.live_snapshot())
        dead: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


orch = ClusterOrchestrator()
app = FastAPI(title="IoV-MEC Safe Carbon-Aware DRL Scheduler & Dashboard")


@app.on_event("startup")
async def on_startup() -> None:
    await orch.startup()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await orch.shutdown()


if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


@app.get("/")
async def serve_dashboard() -> FileResponse:
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def api_health() -> Dict[str, Any]:
    await orch.poll_nodes_health(force=True)
    return {
        "status": "ok",
        "active_policy": orch.active_policy,
        "safe_shield_enabled": orch.safe_shield_enabled,
        "traffic_mode": orch.traffic_mode,
        "cache_backend": orch.cache.backend,
        "models_loaded": {
            "safe_ddqn": orch.safe_agent is not None,
            "std_ddqn": orch.std_agent is not None,
        },
        "nodes": {k: v.get("status", "unknown") for k, v in orch.node_health.items()},
    }


@app.get("/api/live")
async def api_live() -> Dict[str, Any]:
    await orch.poll_nodes_health(force=False)
    return orch.live_snapshot()


@app.post("/api/schedule")
async def api_schedule(req: ScheduleTaskRequest) -> Dict[str, Any]:
    try:
        return await orch.schedule_and_execute(req)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Target compute node unavailable: {exc}") from exc


@app.post("/api/vehicles/sync")
async def api_vehicles_sync(req: VehicleSyncRequest) -> Dict[str, Any]:
    now = round(time.time(), 3)
    for v in req.vehicles:
        existing = orch.vehicles.get(v.vehicle_id, {})
        orch.vehicles[v.vehicle_id] = {
            "vehicle_id": v.vehicle_id,
            "position_m": round(v.position_m, 1),
            "speed_mps": round(v.speed_mps, 1),
            "direction": v.direction,
            "prev_rsu": existing.get("prev_rsu", v.prev_rsu),
            "last_target": existing.get("last_target", ""),
            "last_cache_hit": existing.get("last_cache_hit", False),
            "last_migrated": existing.get("last_migrated", False),
            "last_sla_violated": existing.get("last_sla_violated", False),
            "last_updated": now,
        }
    await orch.broadcast_live()
    return {"status": "ok", "traffic_mode": orch.traffic_mode}


@app.post("/api/policy")
async def api_set_policy(req: PolicyUpdateRequest) -> Dict[str, Any]:
    if req.policy is not None:
        if req.policy not in VALID_POLICIES:
            raise HTTPException(status_code=400, detail=f"Unknown policy: {req.policy}")
        orch.active_policy = req.policy
        orch.rr_counter = 0
    if req.safe_shield_enabled is not None:
        orch.safe_shield_enabled = req.safe_shield_enabled
    if req.traffic_mode is not None:
        if req.traffic_mode not in ("normal", "burst"):
            raise HTTPException(status_code=400, detail="traffic_mode must be 'normal' or 'burst'")
        orch.traffic_mode = req.traffic_mode
    await orch.broadcast_live()
    return {
        "active_policy": orch.active_policy,
        "active_policy_label": VALID_POLICIES[orch.active_policy],
        "safe_shield_enabled": orch.safe_shield_enabled,
        "traffic_mode": orch.traffic_mode,
    }


@app.post("/api/reset-metrics")
async def api_reset_metrics() -> Dict[str, str]:
    orch.metrics.reset()
    orch.cache.reset()
    orch.rr_counter = 0
    for v in orch.vehicles.values():
        v["prev_rsu"] = 0
        v["last_target"] = ""
    if orch.http is not None:
        await asyncio.gather(
            *[orch.http.post(f"{url}/reset") for url in list(EDGE_URLS.values()) + [CLOUD_URL]],
            return_exceptions=True,
        )
    await orch.poll_nodes_health(force=True)
    await orch.broadcast_live()
    return {"status": "reset"}


@app.get("/api/benchmark")
async def api_benchmark() -> Dict[str, Any]:
    summary_path = METRICS_DIR / "benchmark_summary.json"
    if not summary_path.exists():
        return {"available": False, "methods": [], "plots": []}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plots = sorted([p.name for p in PLOTS_DIR.glob("*.png")]) if PLOTS_DIR.exists() else []
    return {
        "available": True,
        "meta": summary.get("meta", {}),
        "methods": summary.get("methods", []),
        "plots": [f"/plots/{name}" for name in plots],
    }


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    orch.ws_clients.add(websocket)
    try:
        await websocket.send_text(json.dumps(orch.live_snapshot()))
        while True:
            await asyncio.sleep(1.0)
            await orch.poll_nodes_health(force=False)
            await websocket.send_text(json.dumps(orch.live_snapshot()))
    except WebSocketDisconnect:
        orch.ws_clients.discard(websocket)
    except Exception:
        orch.ws_clients.discard(websocket)

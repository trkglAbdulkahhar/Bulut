"""FastAPI Edge/RSU Node microservice.

Simulates heterogeneous CPU capacity, live request queuing, and application-layer
network/migration/cache delays (no tc/NET_ADMIN required — cross-platform safe).
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel


RSU_ID = int(os.getenv("RSU_ID", "1"))
RSU_NAME = os.getenv("RSU_NAME", f"edge-{RSU_ID}")
POSITION_M = float(os.getenv("POSITION_M", "250.0"))
CPU_GHZ = float(os.getenv("CPU_GHZ", "8.0"))
CARBON_INTENSITY = float(os.getenv("CARBON_INTENSITY", "60.0"))
ACTIVE_POWER_W = float(os.getenv("ACTIVE_POWER_W", "110.0"))
CACHE_CAPACITY = int(os.getenv("CACHE_CAPACITY", "6"))
MAX_QUEUE_S = float(os.getenv("MAX_QUEUE_S", "0.50"))
CACHE_HIT_COMPUTE_REDUCTION = float(os.getenv("CACHE_HIT_COMPUTE_REDUCTION", "0.68"))
MIGRATION_POWER_W = float(os.getenv("MIGRATION_POWER_W", "25.0"))
GRID_CARBON = float(os.getenv("GRID_CARBON", "280.0"))
TX_POWER_W = float(os.getenv("TX_POWER_W", "1.2"))
LOCAL_CARBON = float(os.getenv("LOCAL_CARBON", "120.0"))
JOULES_PER_KWH = 3_600_000.0

app = FastAPI(title=f"IoV-MEC Edge Node ({RSU_NAME})")


class NodeState:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.busy_until = time.monotonic()
        self.active_requests = 0
        self.total_tasks = 0
        self.total_cache_hits = 0
        self.total_migrations_in = 0

    def current_queue_s(self) -> float:
        now = time.monotonic()
        return float(min(MAX_QUEUE_S, max(0.0, self.busy_until - now)))


state = NodeState()


class ExecuteRequest(BaseModel):
    task_id: str
    vehicle_id: int
    content_id: int
    data_mb: float
    cpu_gcycles: float
    cache_hit: bool = False
    cache_write: bool = False
    migrated: bool = False
    wireless_tx_s: float = 0.015
    backhaul_s: float = 0.0
    migration_s: float = 0.0
    cache_write_s: float = 0.0


@app.get("/health")
async def health() -> Dict[str, Any]:
    q_s = state.current_queue_s()
    return {
        "status": "ok",
        "node_type": "edge",
        "rsu_id": RSU_ID,
        "name": RSU_NAME,
        "position_m": POSITION_M,
        "cpu_ghz": CPU_GHZ,
        "carbon_intensity_g_per_kwh": CARBON_INTENSITY,
        "cache_capacity": CACHE_CAPACITY,
        "queue_s": round(q_s, 4),
        "queue_ratio": round(min(1.0, q_s / MAX_QUEUE_S), 4),
        "active_requests": state.active_requests,
        "total_tasks": state.total_tasks,
        "total_cache_hits": state.total_cache_hits,
        "total_migrations_in": state.total_migrations_in,
    }


@app.post("/execute")
async def execute_task(req: ExecuteRequest) -> Dict[str, Any]:
    t_start = time.perf_counter()

    # 1. Application-layer network & migration delay simulation (cross-platform)
    net_delay_s = max(0.0, req.wireless_tx_s + req.backhaul_s + req.migration_s)
    if net_delay_s > 0.0:
        await asyncio.sleep(net_delay_s)

    # 2. Compute time (reduced on cache hit) + live FCFS queue reservation
    eff_cpu = req.cpu_gcycles * (1.0 - CACHE_HIT_COMPUTE_REDUCTION if req.cache_hit else 1.0)
    exec_s = eff_cpu / CPU_GHZ
    write_s = req.cache_write_s if (req.cache_write and not req.cache_hit) else 0.0
    service_s = exec_s + write_s

    async with state.lock:
        now = time.monotonic()
        queue_wait_s = min(MAX_QUEUE_S, max(0.0, state.busy_until - now))
        start_time = max(now, state.busy_until)
        state.busy_until = min(now + MAX_QUEUE_S, start_time + service_s)
        state.active_requests += 1

    try:
        if queue_wait_s + service_s > 0.0:
            await asyncio.sleep(queue_wait_s + service_s)
    finally:
        async with state.lock:
            state.active_requests = max(0, state.active_requests - 1)
            state.total_tasks += 1
            if req.cache_hit:
                state.total_cache_hits += 1
            if req.migrated:
                state.total_migrations_in += 1

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    sim_total_s = net_delay_s + queue_wait_s + service_s

    dev_energy_j = TX_POWER_W * req.wireless_tx_s
    node_energy_j = ACTIVE_POWER_W * service_s
    net_energy_j = MIGRATION_POWER_W * (req.backhaul_s + req.migration_s)
    total_energy_j = dev_energy_j + node_energy_j + net_energy_j

    carbon_g = (
        (dev_energy_j / JOULES_PER_KWH) * LOCAL_CARBON
        + (node_energy_j / JOULES_PER_KWH) * CARBON_INTENSITY
        + (net_energy_j / JOULES_PER_KWH) * GRID_CARBON
    )

    return {
        "task_id": req.task_id,
        "node": RSU_NAME,
        "rsu_id": RSU_ID,
        "cache_hit": req.cache_hit,
        "migrated": req.migrated,
        "latency_ms": round(sim_total_s * 1000.0, 2),
        "wall_ms": round(wall_ms, 2),
        "tx_ms": round((req.wireless_tx_s + req.backhaul_s) * 1000.0, 2),
        "queue_ms": round(queue_wait_s * 1000.0, 2),
        "exec_ms": round(exec_s * 1000.0, 2),
        "migration_ms": round(req.migration_s * 1000.0, 2),
        "energy_j": round(total_energy_j, 4),
        "carbon_g": carbon_g,
        "carbon_mg": round(carbon_g * 1000.0, 4),
        "queue_s_after": round(state.current_queue_s(), 4),
    }


@app.post("/reset")
async def reset_stats() -> Dict[str, str]:
    async with state.lock:
        state.busy_until = time.monotonic()
        state.total_tasks = 0
        state.total_cache_hits = 0
        state.total_migrations_in = 0
    return {"status": "reset", "node": RSU_NAME}

"""FastAPI Remote Cloud Node microservice.

High CPU capacity (40 GHz), high core-network RTT (~60 ms), and high carbon intensity
(450 gCO2/kWh), matching ARCHITECTURE.md.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel


CPU_GHZ = float(os.getenv("CPU_GHZ", "40.0"))
BASE_RTT_S = float(os.getenv("BASE_RTT_S", "0.060"))
CARBON_INTENSITY = float(os.getenv("CARBON_INTENSITY", "450.0"))
ACTIVE_POWER_W = float(os.getenv("ACTIVE_POWER_W", "220.0"))
CORE_NET_POWER_W = float(os.getenv("CORE_NET_POWER_W", "180.0"))
MAX_QUEUE_S = float(os.getenv("MAX_QUEUE_S", "0.50"))
GRID_CARBON = float(os.getenv("GRID_CARBON", "280.0"))
TX_POWER_W = float(os.getenv("TX_POWER_W", "1.2"))
LOCAL_CARBON = float(os.getenv("LOCAL_CARBON", "120.0"))
JOULES_PER_KWH = 3_600_000.0

app = FastAPI(title="IoV-MEC Remote Cloud Node")


class CloudState:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.busy_until = time.monotonic()
        self.active_requests = 0
        self.total_tasks = 0

    def current_queue_s(self) -> float:
        now = time.monotonic()
        return float(min(MAX_QUEUE_S, max(0.0, self.busy_until - now)))


state = CloudState()


class CloudExecuteRequest(BaseModel):
    task_id: str
    vehicle_id: int
    content_id: int
    data_mb: float
    cpu_gcycles: float
    wireless_tx_s: float = 0.015
    core_rtt_s: float = BASE_RTT_S


@app.get("/health")
async def health() -> Dict[str, Any]:
    q_s = state.current_queue_s()
    return {
        "status": "ok",
        "node_type": "cloud",
        "name": "cloud",
        "cpu_ghz": CPU_GHZ,
        "base_rtt_ms": round(BASE_RTT_S * 1000.0, 1),
        "carbon_intensity_g_per_kwh": CARBON_INTENSITY,
        "queue_s": round(q_s, 4),
        "queue_ratio": round(min(1.0, q_s / MAX_QUEUE_S), 4),
        "active_requests": state.active_requests,
        "total_tasks": state.total_tasks,
    }


@app.post("/execute")
async def execute_task(req: CloudExecuteRequest) -> Dict[str, Any]:
    t_start = time.perf_counter()

    net_delay_s = max(0.0, req.wireless_tx_s + req.core_rtt_s)
    if net_delay_s > 0.0:
        await asyncio.sleep(net_delay_s)

    exec_s = req.cpu_gcycles / CPU_GHZ
    async with state.lock:
        now = time.monotonic()
        queue_wait_s = min(MAX_QUEUE_S, max(0.0, state.busy_until - now))
        start_time = max(now, state.busy_until)
        state.busy_until = min(now + MAX_QUEUE_S, start_time + exec_s)
        state.active_requests += 1

    try:
        if queue_wait_s + exec_s > 0.0:
            await asyncio.sleep(queue_wait_s + exec_s)
    finally:
        async with state.lock:
            state.active_requests = max(0, state.active_requests - 1)
            state.total_tasks += 1

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    sim_total_s = net_delay_s + queue_wait_s + exec_s

    dev_energy_j = TX_POWER_W * req.wireless_tx_s
    node_energy_j = ACTIVE_POWER_W * exec_s
    net_energy_j = CORE_NET_POWER_W * req.core_rtt_s
    total_energy_j = dev_energy_j + node_energy_j + net_energy_j

    carbon_g = (
        (dev_energy_j / JOULES_PER_KWH) * LOCAL_CARBON
        + (node_energy_j / JOULES_PER_KWH) * CARBON_INTENSITY
        + (net_energy_j / JOULES_PER_KWH) * GRID_CARBON
    )

    return {
        "task_id": req.task_id,
        "node": "cloud",
        "rsu_id": 0,
        "cache_hit": False,
        "migrated": False,
        "latency_ms": round(sim_total_s * 1000.0, 2),
        "wall_ms": round(wall_ms, 2),
        "tx_ms": round(net_delay_s * 1000.0, 2),
        "queue_ms": round(queue_wait_s * 1000.0, 2),
        "exec_ms": round(exec_s * 1000.0, 2),
        "migration_ms": 0.0,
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
    return {"status": "reset", "node": "cloud"}

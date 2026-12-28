"""Live IoV Vehicle Mobility & HTTP Workload Generator for Layer 2 Cluster.

Continuously moves 12 vehicles along the 1500m corridor, syncs positions to the
DRL Scheduler for the live 2D map, and dispatches realistic Zipf-distributed
IoV tasks over HTTP. Supports dynamic normal/burst traffic modes.
"""

from __future__ import annotations

import asyncio
import os
import random
from typing import Dict, List

import httpx
import numpy as np


SCHEDULER_URL = os.getenv("SCHEDULER_URL", "http://scheduler:8000")
ROAD_LENGTH_M = float(os.getenv("ROAD_LENGTH_M", "1500.0"))
NUM_VEHICLES = int(os.getenv("NUM_VEHICLES", "12"))
NUM_CONTENTS = int(os.getenv("NUM_CONTENTS", "20"))
ZIPF_ALPHA = float(os.getenv("ZIPF_ALPHA", "0.95"))
SEED = int(os.getenv("SEED", "42"))


class LiveVehicle:
    def __init__(self, vid: int, pos_m: float, speed_mps: float, direction: int) -> None:
        self.vehicle_id = vid
        self.position_m = pos_m
        self.speed_mps = speed_mps
        self.direction = direction
        self.prev_rsu = 0

    def step(self, dt_s: float) -> None:
        self.position_m += self.direction * self.speed_mps * dt_s
        if self.position_m >= ROAD_LENGTH_M:
            self.position_m = ROAD_LENGTH_M - (self.position_m - ROAD_LENGTH_M)
            self.direction = -1
        elif self.position_m <= 0.0:
            self.position_m = -self.position_m
            self.direction = 1

    def to_sync_dict(self) -> Dict[str, object]:
        return {
            "vehicle_id": self.vehicle_id,
            "position_m": round(self.position_m, 2),
            "speed_mps": round(self.speed_mps, 2),
            "direction": self.direction,
            "prev_rsu": self.prev_rsu,
        }


def make_zipf_probs(num_contents: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, num_contents + 1, dtype=np.float64)
    w = 1.0 / (ranks ** alpha)
    return w / w.sum()


def sample_task_payload(v: LiveVehicle, rng: np.random.Generator, zipf_probs: np.ndarray) -> Dict[str, object]:
    content_id = int(rng.choice(NUM_CONTENTS, p=zipf_probs))
    profile = int(rng.choice(3, p=[0.30, 0.45, 0.25]))
    if profile == 0:
        data_mb = float(rng.uniform(0.5, 1.3))
        cpu_gc = float(rng.uniform(0.15, 0.38))
        deadline_s = float(rng.uniform(0.18, 0.30))
    elif profile == 1:
        data_mb = float(rng.uniform(1.2, 2.7))
        cpu_gc = float(rng.uniform(0.40, 0.85))
        deadline_s = float(rng.uniform(0.15, 0.26))
    else:
        data_mb = float(rng.uniform(2.4, 4.0))
        cpu_gc = float(rng.uniform(0.80, 1.20))
        deadline_s = float(rng.uniform(0.12, 0.22))

    return {
        "vehicle_id": v.vehicle_id,
        "position_m": round(v.position_m, 2),
        "speed_mps": round(v.speed_mps, 2),
        "direction": v.direction,
        "prev_rsu": v.prev_rsu,
        "data_mb": round(data_mb, 3),
        "cpu_gcycles": round(cpu_gc, 3),
        "deadline_s": round(deadline_s, 3),
        "content_id": content_id,
        "state_mb": round(float(rng.uniform(10.0, 25.0)), 2),
    }


async def wait_for_scheduler(client: httpx.AsyncClient) -> None:
    while True:
        try:
            r = await client.get(f"{SCHEDULER_URL}/api/health")
            if r.status_code == 200:
                print(f"[workload-gen] Scheduler ready at {SCHEDULER_URL}", flush=True)
                return
        except Exception:
            pass
        await asyncio.sleep(1.0)


async def send_task(client: httpx.AsyncClient, v: LiveVehicle, payload: Dict[str, object]) -> None:
    try:
        resp = await client.post(f"{SCHEDULER_URL}/api/schedule", json=payload)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("target_type") == "edge":
                v.prev_rsu = int(data.get("target_rsu", v.prev_rsu))
    except Exception:
        pass


async def run_loop() -> None:
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    zipf_probs = make_zipf_probs(NUM_CONTENTS, ZIPF_ALPHA)

    positions = np.linspace(60.0, ROAD_LENGTH_M - 60.0, NUM_VEHICLES)
    vehicles: List[LiveVehicle] = [
        LiveVehicle(
            vid=i,
            pos_m=float(positions[i]),
            speed_mps=float(rng.uniform(9.0, 21.0)),
            direction=1 if (i % 2 == 0) else -1,
        )
        for i in range(NUM_VEHICLES)
    ]

    traffic_mode = "normal"
    tick_dt = 0.25

    async with httpx.AsyncClient(timeout=6.0) as client:
        await wait_for_scheduler(client)
        tick = 0
        while True:
            for v in vehicles:
                v.step(tick_dt * 1.4)

            # Sync vehicle coordinates and read active traffic mode
            try:
                sync_resp = await client.post(
                    f"{SCHEDULER_URL}/api/vehicles/sync",
                    json={"vehicles": [v.to_sync_dict() for v in vehicles]},
                )
                if sync_resp.status_code == 200:
                    traffic_mode = sync_resp.json().get("traffic_mode", "normal")
            except Exception:
                pass

            batch_size = 3 if traffic_mode == "burst" else 1
            chosen = [vehicles[int(rng.integers(0, len(vehicles)))] for _ in range(batch_size)]
            tasks = [
                send_task(client, v, sample_task_payload(v, rng, zipf_probs))
                for v in chosen
            ]
            await asyncio.gather(*tasks)

            tick += 1
            await asyncio.sleep(0.18 if traffic_mode == "burst" else tick_dt)


if __name__ == "__main__":
    asyncio.run(run_loop())

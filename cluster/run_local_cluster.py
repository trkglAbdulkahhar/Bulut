"""Local multi-process runner for the exact same 6 FastAPI/Python microservices
(edge-1, edge-2, edge-3, cloud, scheduler + dashboard, workload-gen) without Docker.

Useful for instant local verification and demos on machines without Docker Desktop.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import List


ROOT = Path(__file__).resolve().parents[1]
SCHEDULER_PORT = os.getenv("SCHEDULER_PORT", "8080")


def spawn_cluster(include_workload: bool = True) -> List[subprocess.Popen]:
    py = sys.executable
    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = str(ROOT)

    specs = [
        (
            "edge-1",
            [py, "-m", "uvicorn", "cluster.edge_node.app:app", "--host", "127.0.0.1", "--port", "8001", "--log-level", "warning"],
            {"PORT": "8001", "RSU_ID": "1", "RSU_NAME": "edge-1", "POSITION_M": "250", "CPU_GHZ": "8.0", "CARBON_INTENSITY": "60", "ACTIVE_POWER_W": "110", "CACHE_CAPACITY": "6"},
        ),
        (
            "edge-2",
            [py, "-m", "uvicorn", "cluster.edge_node.app:app", "--host", "127.0.0.1", "--port", "8002", "--log-level", "warning"],
            {"PORT": "8002", "RSU_ID": "2", "RSU_NAME": "edge-2", "POSITION_M": "750", "CPU_GHZ": "14.0", "CARBON_INTENSITY": "220", "ACTIVE_POWER_W": "150", "CACHE_CAPACITY": "8"},
        ),
        (
            "edge-3",
            [py, "-m", "uvicorn", "cluster.edge_node.app:app", "--host", "127.0.0.1", "--port", "8003", "--log-level", "warning"],
            {"PORT": "8003", "RSU_ID": "3", "RSU_NAME": "edge-3", "POSITION_M": "1250", "CPU_GHZ": "6.0", "CARBON_INTENSITY": "380", "ACTIVE_POWER_W": "100", "CACHE_CAPACITY": "4"},
        ),
        (
            "cloud",
            [py, "-m", "uvicorn", "cluster.cloud_node.app:app", "--host", "127.0.0.1", "--port", "8004", "--log-level", "warning"],
            {"PORT": "8004", "CPU_GHZ": "40.0", "BASE_RTT_S": "0.060", "CARBON_INTENSITY": "450", "ACTIVE_POWER_W": "220", "CORE_NET_POWER_W": "180"},
        ),
        (
            "scheduler",
            [py, "-m", "uvicorn", "cluster.scheduler.app:app", "--host", "127.0.0.1", "--port", SCHEDULER_PORT, "--log-level", "warning"],
            {
                "EDGE1_URL": "http://127.0.0.1:8001",
                "EDGE2_URL": "http://127.0.0.1:8002",
                "EDGE3_URL": "http://127.0.0.1:8003",
                "CLOUD_URL": "http://127.0.0.1:8004",
                "REDIS_URL": os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
                "PROJECT_ROOT": str(ROOT),
            },
        ),
    ]

    if include_workload:
        specs.append(
            (
                "workload-gen",
                [py, "-u", str(ROOT / "cluster" / "workload_gen" / "generator.py")],
                {"SCHEDULER_URL": f"http://127.0.0.1:{SCHEDULER_PORT}"},
            )
        )

    procs: List[subprocess.Popen] = []
    for name, cmd, extra_env in specs:
        env = base_env.copy()
        env.update(extra_env)
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        procs.append(p)
        print(f"[local-cluster] Started {name} (pid={p.pid})", flush=True)
        if name == "cloud":
            time.sleep(1.5)
    return procs


def stop_cluster(procs: List[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p.kill()


def main() -> None:
    procs = spawn_cluster(include_workload=True)
    print(f"\n[local-cluster] Web Dashboard: http://127.0.0.1:{SCHEDULER_PORT}\nPress Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[local-cluster] Shutting down...", flush=True)
    finally:
        stop_cluster(procs)


if __name__ == "__main__":
    main()

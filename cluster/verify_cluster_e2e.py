"""End-to-end verification of Layer 2 microservices, live DRL routing,
policy hot-swapping, WebSocket telemetry, Dashboard assets, and Docker artifacts.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

import httpx
import websockets

from cluster.run_local_cluster import spawn_cluster, stop_cluster


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8080"


def verify_docker_files() -> None:
    required = [
        ROOT / "docker-compose.yml",
        ROOT / "cluster" / "edge_node" / "Dockerfile",
        ROOT / "cluster" / "cloud_node" / "Dockerfile",
        ROOT / "cluster" / "scheduler" / "Dockerfile",
        ROOT / "cluster" / "workload_gen" / "Dockerfile",
    ]
    for p in required:
        assert p.exists() and p.stat().st_size > 0, f"Missing Docker artifact: {p}"
    print("[E2E] Docker Compose & 4 Dockerfiles verified on disk.")


async def run_probes() -> None:
    async with httpx.AsyncClient(timeout=5.0) as client:
        # 1. Wait for scheduler + all 4 compute nodes to come online
        deadline = time.monotonic() + 20.0
        health = None
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"{BASE_URL}/api/health")
                if r.status_code == 200:
                    data = r.json()
                    nodes = data.get("nodes", {})
                    if all(nodes.get(n) == "ok" for n in ("edge-1", "edge-2", "edge-3", "cloud")):
                        health = data
                        break
            except Exception:
                pass
            await asyncio.sleep(0.5)

        assert health is not None, "Cluster nodes did not become healthy in time."
        assert health["models_loaded"]["safe_ddqn"], "safe_ddqn.pt failed to load!"
        assert health["models_loaded"]["std_ddqn"], "std_ddqn.pt failed to load!"
        print(f"[E2E] /api/health OK -> {health}")

        # 2. Verify Dashboard HTML, CSS, JS, Benchmark API & Plots
        for path in ("/", "/static/styles.css", "/static/app.js", "/plots/05_pareto_latency_carbon.png"):
            r = await client.get(f"{BASE_URL}{path}")
            assert r.status_code == 200, f"Failed GET {path}: {r.status_code}"

        bench = (await client.get(f"{BASE_URL}/api/benchmark")).json()
        assert bench["available"] and len(bench["methods"]) == 6 and len(bench["plots"]) == 5
        print(f"[E2E] Dashboard + Benchmark API OK ({len(bench['methods'])} methods, {len(bench['plots'])} plots).")

        # 3. Let workload-gen run under Safe Carbon-Aware DDQN until >= 10 tasks complete
        t_wait = time.monotonic() + 10.0
        live_safe = None
        while time.monotonic() < t_wait:
            live_safe = (await client.get(f"{BASE_URL}/api/live")).json()
            if live_safe["metrics"]["total_tasks"] >= 10:
                break
            await asyncio.sleep(0.4)
        assert live_safe is not None
        m_safe = live_safe["metrics"]
        assert m_safe["total_tasks"] >= 10, f"Expected >= 10 live tasks, got {m_safe['total_tasks']}"
        assert len(live_safe["vehicles"]) == 12, f"Expected 12 vehicles, got {len(live_safe['vehicles'])}"
        print(
            f"[E2E] Live Safe Carbon-Aware DDQN ({m_safe['total_tasks']} tasks): "
            f"lat={m_safe['mean_latency_ms']}ms, SLA={m_safe['sla_compliance_pct']}%, "
            f"CO2={m_safe['mean_carbon_mg']}mg, cache_hit={m_safe['cache_hit_pct']}%, "
            f"targets={m_safe['target_counts']}"
        )

        # 4. Hot-switch to Nearest Edge + Burst traffic + Reset metrics
        await client.post(f"{BASE_URL}/api/reset-metrics")
        pol = (
            await client.post(
                f"{BASE_URL}/api/policy",
                json={"policy": "nearest_edge", "traffic_mode": "burst"},
            )
        ).json()
        assert pol["active_policy"] == "nearest_edge" and pol["traffic_mode"] == "burst"
        t_wait = time.monotonic() + 8.0
        live_near = None
        while time.monotonic() < t_wait:
            live_near = (await client.get(f"{BASE_URL}/api/live")).json()
            if live_near["metrics"]["total_tasks"] >= 12:
                break
            await asyncio.sleep(0.4)
        assert live_near is not None
        m_near = live_near["metrics"]
        assert m_near["total_tasks"] >= 12, f"Burst traffic expected >=12 tasks, got {m_near['total_tasks']}"
        print(
            f"[E2E] Live Nearest Edge (BURST, {m_near['total_tasks']} tasks): "
            f"lat={m_near['mean_latency_ms']}ms, SLA={m_near['sla_compliance_pct']}%, "
            f"CO2={m_near['mean_carbon_mg']}mg, targets={m_near['target_counts']}"
        )

        # 5. Switch back to Safe DDQN + verify WebSocket live stream
        await client.post(
            f"{BASE_URL}/api/policy",
            json={"policy": "safe_ddqn", "safe_shield_enabled": True, "traffic_mode": "normal"},
        )
        async with websockets.connect("ws://127.0.0.1:8080/ws/live") as ws:
            raw = await asyncio.wait_for(ws.recv(), timeout=4.0)
            frame = json.loads(raw)
            assert frame["active_policy"] == "safe_ddqn"
            assert len(frame["rsus"]) == 3
            print(f"[E2E] WebSocket /ws/live OK (received live frame with {len(frame['vehicles'])} vehicles).")


def main() -> None:
    verify_docker_files()
    procs = spawn_cluster(include_workload=True)
    try:
        asyncio.run(run_probes())
        print("\n=== ALL LAYER 2 E2E MICROSERVICE & DASHBOARD CHECKS PASSED ===")
    finally:
        stop_cluster(procs)


if __name__ == "__main__":
    main()

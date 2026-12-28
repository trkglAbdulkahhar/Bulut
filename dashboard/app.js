let liveState = null;
let activeBeams = [];
let lastSeenTaskId = null;

const TARGET_COLORS = {
  local: "#94a3b8",
  "edge-1": "#10b981",
  "edge-2": "#38bdf8",
  "edge-3": "#f59e0b",
  cloud: "#ef4444",
};

const PLOT_LABELS = {
  "01_training_curves.png": "Eğitim Ödül Yakınsaması, Safe-RL SLA Koruması ve Karbon Düşüşü",
  "02_latency_and_sla.png": "Ortalama & p99 Gecikme ve SLA İhlal Oranı Kıyaslaması",
  "03_carbon_and_energy.png": "Karbon Salımı, Enerji Tüketimi ve Hedef Düğüm Dağılımı",
  "04_reward_cache_migration.png": "Toplam Çok Amaçlı Ödül, Önbellek İsabeti ve Servis Göçü",
  "05_pareto_latency_carbon.png": "Gecikme – Karbon Pareto Dengesi (SLA Başarımı)",
};

// Tab switching (+ optional ?tab=benchmark deep-link)
function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

const initialTab = new URLSearchParams(location.search).get("tab");
if (initialTab === "benchmark" || initialTab === "live") {
  activateTab(initialTab);
}

// Policy buttons
document.querySelectorAll(".pol-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    await fetch("/api/policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ policy: btn.dataset.policy }),
    });
  });
});

// Safe-RL Shield toggle
document.getElementById("btn-shield").addEventListener("click", async () => {
  if (!liveState) return;
  await fetch("/api/policy", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ safe_shield_enabled: !liveState.safe_shield_enabled }),
  });
});

// Traffic mode toggle
document.getElementById("btn-traffic").addEventListener("click", async () => {
  if (!liveState) return;
  const nextMode = liveState.traffic_mode === "burst" ? "normal" : "burst";
  await fetch("/api/policy", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ traffic_mode: nextMode }),
  });
});

// Reset metrics
document.getElementById("btn-reset").addEventListener("click", async () => {
  await fetch("/api/reset-metrics", { method: "POST" });
  activeBeams = [];
  lastSeenTaskId = null;
});

// Lightbox
const lightbox = document.getElementById("lightbox");
lightbox.addEventListener("click", () => lightbox.classList.add("hidden"));

function openLightbox(src) {
  document.getElementById("lightbox-img").src = src;
  lightbox.classList.remove("hidden");
}

function updateUI(state) {
  liveState = state;
  const m = state.metrics;

  document.getElementById("cache-badge").textContent = `Cache: ${state.cache_backend}`;

  // Node health pills
  const pills = [];
  (state.rsus || []).forEach((r) => {
    const cls = r.status === "ok" ? "pill-ok" : "pill-err";
    pills.push(`<span class="pill ${cls}">${r.name}: ${r.status === "ok" ? "OK" : "OFF"}</span>`);
  });
  if (state.cloud) {
    const cls = state.cloud.status === "ok" ? "pill-ok" : "pill-err";
    pills.push(`<span class="pill ${cls}">cloud: ${state.cloud.status === "ok" ? "OK" : "OFF"}</span>`);
  }
  document.getElementById("node-pills").innerHTML = pills.join("");

  // Active policy button
  document.querySelectorAll(".pol-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.policy === state.active_policy);
  });

  // Shield & traffic buttons
  const shieldBtn = document.getElementById("btn-shield");
  shieldBtn.textContent = `Safe-RL Shield: ${state.safe_shield_enabled ? "AÇIK" : "KAPALI"}`;
  shieldBtn.classList.toggle("on", !!state.safe_shield_enabled);

  const trafficBtn = document.getElementById("btn-traffic");
  const isBurst = state.traffic_mode === "burst";
  trafficBtn.textContent = isBurst ? "Trafik: PATLAMA (Burst)" : "Trafik: Normal";
  trafficBtn.classList.toggle("burst", isBurst);

  // KPIs
  document.getElementById("kpi-lat").textContent = m.mean_latency_ms.toFixed(1);
  document.getElementById("kpi-p99").textContent = m.p99_latency_ms.toFixed(1);
  document.getElementById("kpi-sla").textContent = m.sla_compliance_pct.toFixed(2);
  document.getElementById("kpi-sla-v").textContent = m.sla_violation_pct.toFixed(2);
  document.getElementById("kpi-co2").textContent = m.mean_carbon_mg.toFixed(3);
  document.getElementById("kpi-co2-tot").textContent = m.total_carbon_g.toFixed(4);
  document.getElementById("kpi-cache").textContent = m.cache_hit_pct.toFixed(1);
  document.getElementById("kpi-energy").textContent = m.mean_energy_j.toFixed(2);
  document.getElementById("kpi-mig").textContent = m.migration_rate_pct.toFixed(1);
  document.getElementById("kpi-total").textContent = m.total_tasks;
  document.getElementById("kpi-shield").textContent = m.shield_intervention_pct.toFixed(1);
  document.getElementById("kpi-pol").textContent = state.active_policy_label;

  // Target distribution bars
  const tc = m.target_counts || {};
  const total = Math.max(1, Object.values(tc).reduce((a, b) => a + b, 0));
  const labels = [
    ["edge-1", "RSU-1 Yeşil (60 gCO₂/kWh)"],
    ["edge-2", "RSU-2 Hibrit (220 gCO₂/kWh)"],
    ["edge-3", "RSU-3 Şebeke (380 gCO₂/kWh)"],
    ["cloud", "Uzak Bulut (450 gCO₂/kWh)"],
    ["local", "Yerel Araç (120 gCO₂/kWh)"],
  ];
  document.getElementById("target-bars").innerHTML = labels
    .map(([key, label]) => {
      const cnt = tc[key] || 0;
      const pct = ((cnt / total) * 100).toFixed(1);
      return `
        <div class="bar-row">
          <div class="bar-meta"><span>${label}</span><span>${pct}% (${cnt})</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${TARGET_COLORS[key]}"></div></div>
        </div>`;
    })
    .join("");

  // RSU detail cards
  document.getElementById("rsu-cards").innerHTML = (state.rsus || [])
    .map((r) => {
      const qPct = Math.round(r.queue_ratio * 100);
      const qColor = qPct > 75 ? "#ef4444" : qPct > 40 ? "#f59e0b" : "#10b981";
      const chips = (r.cached_items || []).length
        ? r.cached_items.map((c) => `<span class="chip">C${c}</span>`).join("")
        : `<span style="color:#64748b">Boş</span>`;
      return `
        <div class="rsu-box">
          <h3><span>${r.name.toUpperCase()} (${r.position_m}m)</span><span>${r.cpu_ghz} GHz</span></h3>
          <div style="color:#94a3b8">${r.carbon_intensity_g_per_kwh} gCO₂/kWh • Kuyruk: ${(r.queue_s * 1000).toFixed(0)}ms</div>
          <div class="bar-track" style="margin-top:6px"><div class="bar-fill" style="width:${qPct}%;background:${qColor}"></div></div>
          <div class="chips">${chips}</div>
        </div>`;
    })
    .join("");

  // Track newest beam animation (and seed 2 recent beams on initial load)
  if (state.recent_events && state.recent_events.length > 0) {
    if (lastSeenTaskId === null) {
      const nowMs = performance.now();
      state.recent_events.slice(0, 3).forEach((ev, idx) => {
        activeBeams.push({ event: ev, born: nowMs - idx * 140 });
      });
      lastSeenTaskId = state.recent_events[0].task_id;
    } else {
      const newest = state.recent_events[0];
      if (newest.task_id !== lastSeenTaskId) {
        lastSeenTaskId = newest.task_id;
        activeBeams.push({ event: newest, born: performance.now() });
        if (activeBeams.length > 14) activeBeams.shift();
      }
    }
  }

  // Event log table
  const rows = (state.recent_events || []).slice(0, 12).map((e) => {
    const tags = [];
    if (e.cache_hit) tags.push('<span class="tag tag-hit">CACHE HIT</span>');
    if (e.migrated) tags.push(`<span class="tag tag-mig">MIG +${e.migration_ms.toFixed(0)}ms</span>`);
    if (e.shield_intervened) tags.push('<span class="tag tag-shield">SAFE SHIELD</span>');
    tags.push(e.sla_violated ? '<span class="tag tag-fail">SLA İHLAL</span>' : '<span class="tag tag-ok">SLA OK</span>');
    return `
      <tr>
        <td><code>${e.task_id}</code></td>
        <td>V-${e.vehicle_id}</td>
        <td>${e.position_m}m</td>
        <td>C${e.content_id}</td>
        <td><strong style="color:${TARGET_COLORS[e.target_label] || '#e2e8f0'}">${e.target_label}</strong></td>
        <td>${e.latency_ms.toFixed(1)} / ${e.deadline_ms.toFixed(0)} ms</td>
        <td>${e.carbon_mg.toFixed(3)} mg</td>
        <td>${tags.join("")}</td>
      </tr>`;
  });
  document.getElementById("events-tbody").innerHTML = rows.join("");
}

function drawCanvas() {
  const canvas = document.getElementById("iov-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padX = 55;
  const roadW = W - padX * 2;
  const roadY = 250;
  const rsuY = 148;
  const cloudX = W / 2;
  const cloudY = 40;
  const roadLen = liveState ? liveState.road_length_m : 1500;
  const xOf = (m) => padX + (m / roadLen) * roadW;

  // Cloud node (auto-sized with measureText so text never overflows)
  const cloudTitle = "UZAK BULUT (40 GHz • 450 gCO₂/kWh)";
  const cQ = liveState && liveState.cloud ? (liveState.cloud.queue_s * 1000).toFixed(0) : "0";
  const cloudSub = `Base RTT: 60ms • Kuyruk: ${cQ}ms`;
  ctx.font = "bold 12px sans-serif";
  const cloudTitleW = ctx.measureText(cloudTitle).width;
  ctx.font = "11px sans-serif";
  const cloudSubW = ctx.measureText(cloudSub).width;
  const cloudBoxW = Math.max(256, Math.ceil(Math.max(cloudTitleW, cloudSubW)) + 32);

  ctx.fillStyle = "#1e293b";
  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(cloudX - cloudBoxW / 2, cloudY - 22, cloudBoxW, 44, 10);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(cloudTitle, cloudX, cloudY - 2);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px sans-serif";
  ctx.fillText(cloudSub, cloudX, cloudY + 14);

  // RSUs + coverage arcs
  const rsus = liveState ? liveState.rsus : [];
  const rsuCoords = {};
  const rsuPalette = { 1: "#10b981", 2: "#38bdf8", 3: "#f59e0b" };

  rsus.forEach((r) => {
    const rx = xOf(r.position_m);
    const covPx = (r.coverage_radius_m / roadLen) * roadW;
    const col = rsuPalette[r.rsu_id] || "#38bdf8";
    rsuCoords[r.rsu_id] = { x: rx, y: rsuY };

    // Backhaul fiber link to cloud
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(rx, rsuY - 20);
    ctx.lineTo(cloudX, cloudY + 22);
    ctx.stroke();
    ctx.setLineDash([]);

    // Coverage ring
    ctx.fillStyle = `${col}14`;
    ctx.strokeStyle = `${col}55`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.ellipse(rx, roadY, covPx, 48, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // RSU tower box (auto-sized with measureText)
    const rsuTitle = `RSU-${r.rsu_id} (${r.cpu_ghz}GHz)`;
    const rsuSub = `${r.carbon_intensity_g_per_kwh}g • Q:${(r.queue_s * 1000).toFixed(0)}ms`;
    ctx.font = "bold 12px sans-serif";
    const rsuW1 = ctx.measureText(rsuTitle).width;
    ctx.font = "11px sans-serif";
    const rsuW2 = ctx.measureText(rsuSub).width;
    const rsuBoxW = Math.max(156, Math.ceil(Math.max(rsuW1, rsuW2)) + 28);

    ctx.fillStyle = "#111827";
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(rx - rsuBoxW / 2, rsuY - 22, rsuBoxW, 44, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(rsuTitle, rx, rsuY - 4);
    ctx.fillStyle = col;
    ctx.font = "11px sans-serif";
    ctx.fillText(rsuSub, rx, rsuY + 13);
  });

  // Highway road
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(padX, roadY - 22, roadW, 44);
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([14, 10]);
  ctx.beginPath();
  ctx.moveTo(padX, roadY);
  ctx.lineTo(padX + roadW, roadY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Distance markers
  ctx.fillStyle = "#64748b";
  ctx.font = "10px sans-serif";
  ctx.textAlign = "center";
  [0, 250, 500, 750, 1000, 1250, 1500].forEach((m) => {
    ctx.fillText(`${m}m`, xOf(m), roadY + 38);
  });

  // Active offloading & migration beams
  const now = performance.now();
  activeBeams = activeBeams.filter((b) => now - b.born < 950);
  activeBeams.forEach((b) => {
    const e = b.event;
    const alpha = Math.max(0, 1 - (now - b.born) / 950);
    const vx = xOf(e.position_m);
    const vy = roadY + (e.vehicle_id % 2 === 0 ? -10 : 10);

    if (e.target_type === "edge" && rsuCoords[e.target_rsu]) {
      const dst = rsuCoords[e.target_rsu];
      const beamColor = e.migrated ? `rgba(168,85,247,${alpha})` : e.cache_hit ? `rgba(16,185,129,${alpha})` : `rgba(56,189,248,${alpha})`;
      ctx.strokeStyle = beamColor;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(vx, vy);
      ctx.lineTo(dst.x, dst.y + 22);
      ctx.stroke();

      // Migration arc between previous RSU and new RSU
      if (e.migrated && e.prev_rsu_before && rsuCoords[e.prev_rsu_before]) {
        const srcRsu = rsuCoords[e.prev_rsu_before];
        ctx.strokeStyle = `rgba(168,85,247,${alpha})`;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(srcRsu.x, srcRsu.y);
        ctx.quadraticCurveTo((srcRsu.x + dst.x) / 2, rsuY - 50, dst.x, dst.y);
        ctx.stroke();
      }
    } else if (e.target_type === "cloud") {
      ctx.strokeStyle = `rgba(239,68,68,${alpha})`;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(vx, vy);
      ctx.lineTo(cloudX, cloudY + 22);
      ctx.stroke();
    }
  });

  // Vehicles
  const vehicles = liveState ? liveState.vehicles : [];
  vehicles.forEach((v) => {
    const vx = xOf(v.position_m);
    const vy = roadY + (v.direction > 0 ? 10 : -10);
    const col = TARGET_COLORS[v.last_target] || "#e2e8f0";

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.roundRect(vx - 11, vy - 6, 22, 12, 4);
    ctx.fill();

    ctx.fillStyle = "#0b1120";
    ctx.font = "bold 9px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${v.vehicle_id}`, vx, vy + 3);
  });

  requestAnimationFrame(drawCanvas);
}

async function loadBenchmark() {
  try {
    const resp = await fetch("/api/benchmark");
    const data = await resp.json();
    if (!data.available) return;

    const meta = data.meta || {};
    document.getElementById("bench-meta").textContent =
      `Seed=${meta.seed} • Eğitim=${meta.train_episodes} Ep • Test=${meta.test_episodes} Ep`;

    document.getElementById("bench-tbody").innerHTML = data.methods
      .map((m) => {
        const isBest = m.policy.includes("Safe");
        return `
          <tr class="${isBest ? "highlight-row" : ""}">
            <td>${m.policy}</td>
            <td>${m.mean_reward.toFixed(3)}</td>
            <td>${m.mean_latency_ms.toFixed(2)}</td>
            <td>${m.p99_latency_ms.toFixed(2)}</td>
            <td>${m.mean_energy_j.toFixed(3)}</td>
            <td>${m.mean_carbon_mg.toFixed(3)}</td>
            <td>${m.sla_violation_pct.toFixed(2)}%</td>
            <td>${m.shield_intervention_pct.toFixed(2)}%</td>
            <td>${m.cache_hit_pct.toFixed(2)}%</td>
            <td>${m.migration_rate_pct.toFixed(2)}%</td>
          </tr>`;
      })
      .join("");

    document.getElementById("plots-grid").innerHTML = data.plots
      .map((src) => {
        const fname = src.split("/").pop();
        const cap = PLOT_LABELS[fname] || fname;
        return `
          <div class="plot-card" onclick="openLightbox('${src}')">
            <img src="${src}" alt="${cap}" />
            <div class="plot-caption">${cap}</div>
          </div>`;
      })
      .join("");
  } catch (err) {
    console.error("Benchmark load failed:", err);
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  const badge = document.getElementById("ws-badge");

  ws.onopen = () => {
    badge.textContent = "Canlı Akış: AKTİF";
    badge.className = "pill pill-ok";
  };
  ws.onmessage = (ev) => {
    try {
      updateUI(JSON.parse(ev.data));
    } catch {}
  };
  ws.onclose = () => {
    badge.textContent = "Yeniden Bağlanıyor...";
    badge.className = "pill pill-warn";
    setTimeout(connectWS, 1500);
  };
}

fetch("/api/live").then((r) => r.json()).then(updateUI).catch(() => {});
loadBenchmark();
connectWS();
requestAnimationFrame(drawCanvas);

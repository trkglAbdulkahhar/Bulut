let liveState = null;
let activeBeams = [];
let lastSeenTaskId = null;
let wsConnected = false;

const TARGET_COLORS = {
  local: "#64748b",
  "edge-1": "#16a34a",
  "edge-2": "#2563eb",
  "edge-3": "#d97706",
  cloud: "#dc2626",
};

const PLOT_LABELS = {
  "01_training_curves.png": "Eğitim Ödül Yakınsaması, SLA Koruması ve Karbon Düşüşü",
  "02_latency_and_sla.png": "Ortalama / p99 Gecikme ve SLA İhlal Oranı",
  "03_carbon_and_energy.png": "Karbon Salımı, Enerji Tüketimi ve Düğüm Dağılımı",
  "04_reward_cache_migration.png": "Toplam Ödül, Önbellek İsabeti ve Servis Göçü",
  "05_pareto_latency_carbon.png": "Gecikme ve Karbon Pareto Dengesi",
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

// SLA Shield toggle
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

function updateHeaderStatus(state) {
  const dot = document.getElementById("status-dot");
  const text = document.getElementById("status-text");
  const popover = document.getElementById("status-popover");

  if (!state) {
    dot.className = "status-dot warn";
    text.textContent = "Bağlanıyor...";
    return;
  }

  const nodes = [];
  (state.rsus || []).forEach((r) => nodes.push({ name: r.name, ok: r.status === "ok", info: `${r.cpu_ghz} GHz, ${(r.queue_s * 1000).toFixed(0)} ms` }));
  if (state.cloud) {
    nodes.push({ name: "cloud", ok: state.cloud.status === "ok", info: `${state.cloud.cpu_ghz} GHz, ${(state.cloud.queue_s * 1000).toFixed(0)} ms` });
  }
  const onlineCount = nodes.filter((n) => n.ok).length;
  const allOk = wsConnected && onlineCount === nodes.length && nodes.length > 0;
  const cacheLabel = state.cache_backend === "redis" ? "Redis" : "Yerel Önbellek";

  dot.className = `status-dot ${allOk ? "ok" : wsConnected ? "warn" : "err"}`;
  const connLabel = wsConnected ? "Canlı" : "Bağlantı kesik";
  text.textContent = `${connLabel} · ${cacheLabel} · ${onlineCount}/${nodes.length} düğüm çevrimiçi`;

  popover.innerHTML = nodes
    .map(
      (n) => `
      <div class="popover-row">
        <span><span class="status-dot ${n.ok ? "ok" : "err"}" style="margin-right:6px"></span>${n.name}</span>
        <span style="color:#6b7280">${n.ok ? n.info : "çevrimdışı"}</span>
      </div>`
    )
    .join("");
}

function updateUI(state) {
  liveState = state;
  const m = state.metrics;

  updateHeaderStatus(state);

  // Active policy button
  document.querySelectorAll(".pol-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.policy === state.active_policy);
  });

  // Shield & traffic buttons
  const shieldBtn = document.getElementById("btn-shield");
  shieldBtn.textContent = `SLA Kalkanı: ${state.safe_shield_enabled ? "Açık" : "Kapalı"}`;
  shieldBtn.classList.toggle("on", !!state.safe_shield_enabled);

  const trafficBtn = document.getElementById("btn-traffic");
  const isBurst = state.traffic_mode === "burst";
  trafficBtn.textContent = isBurst ? "Yük: Patlama" : "Yük: Normal";
  trafficBtn.classList.toggle("burst", isBurst);

  // KPIs
  document.getElementById("kpi-lat").textContent = m.mean_latency_ms.toFixed(1);
  document.getElementById("kpi-p99").textContent = m.p99_latency_ms.toFixed(1);

  const slaEl = document.getElementById("kpi-sla");
  slaEl.textContent = m.sla_compliance_pct.toFixed(2);
  slaEl.parentElement.className = `kpi-value ${m.sla_compliance_pct >= 98 ? "ok" : m.sla_compliance_pct >= 90 ? "warn" : "err"}`;
  document.getElementById("kpi-sla-v").textContent = m.sla_violation_pct.toFixed(2);

  document.getElementById("kpi-co2").textContent = m.mean_carbon_mg.toFixed(3);
  document.getElementById("kpi-co2-tot").textContent = m.total_carbon_g.toFixed(4);
  document.getElementById("kpi-cache").textContent = m.cache_hit_pct.toFixed(1);
  document.getElementById("kpi-energy").textContent = m.mean_energy_j.toFixed(2);
  document.getElementById("kpi-mig").textContent = m.migration_rate_pct.toFixed(1);
  document.getElementById("kpi-total").textContent = m.total_tasks;
  document.getElementById("kpi-shield").textContent = m.shield_intervention_pct.toFixed(1);
  document.getElementById("kpi-shield-sub").textContent = state.safe_shield_enabled ? "Kalkan etkin" : "Kalkan devre dışı";

  // Target distribution bars
  const tc = m.target_counts || {};
  const total = Math.max(1, Object.values(tc).reduce((a, b) => a + b, 0));
  const labels = [
    ["edge-1", "RSU-1 (60 gCO₂/kWh)"],
    ["edge-2", "RSU-2 (220 gCO₂/kWh)"],
    ["edge-3", "RSU-3 (380 gCO₂/kWh)"],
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
      const qColor = qPct > 75 ? "#dc2626" : qPct > 40 ? "#d97706" : "#2563eb";
      const chips = (r.cached_items || []).length
        ? r.cached_items.map((c) => `<span class="chip">C${c}</span>`).join("")
        : `<span style="color:#9ca3af;font-size:0.72rem">Boş</span>`;
      return `
        <div class="rsu-box">
          <h3><span>RSU-${r.rsu_id} (${r.position_m} m)</span><span>${r.cpu_ghz} GHz</span></h3>
          <div class="rsu-meta">${r.carbon_intensity_g_per_kwh} gCO₂/kWh, Kuyruk: ${(r.queue_s * 1000).toFixed(0)} ms</div>
          <div class="bar-track" style="margin-top:6px"><div class="bar-fill" style="width:${qPct}%;background:${qColor}"></div></div>
          <div class="chips">${chips}</div>
        </div>`;
    })
    .join("");

  // Track newest beam animation (and seed recent beams on initial load)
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
    if (e.cache_hit) tags.push('<span class="tag tag-hit">İsabet</span>');
    if (e.migrated) tags.push(`<span class="tag tag-mig">Göç +${e.migration_ms.toFixed(0)} ms</span>`);
    if (e.shield_intervened) tags.push('<span class="tag tag-shield">Kalkan</span>');
    tags.push(e.sla_violated ? '<span class="tag tag-fail">SLA İhlali</span>' : '<span class="tag tag-ok">SLA Tamam</span>');
    return `
      <tr>
        <td><code>${e.task_id}</code></td>
        <td>V-${e.vehicle_id}</td>
        <td>${e.position_m} m</td>
        <td>C${e.content_id}</td>
        <td><strong style="color:${TARGET_COLORS[e.target_label] || '#1f2937'}">${e.target_label}</strong></td>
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

  // Flat light schematic background
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, W, H);

  const padX = 52;
  const roadW = W - padX * 2;
  const roadY = 238;
  const rsuY = 140;
  const cloudX = W / 2;
  const cloudY = 38;
  const roadLen = liveState ? liveState.road_length_m : 1500;
  const xOf = (m) => padX + (m / roadLen) * roadW;

  // Cloud node (flat light box, auto-sized via measureText)
  const cloudTitle = "Uzak Bulut (40 GHz, 450 gCO₂/kWh)";
  const cQ = liveState && liveState.cloud ? (liveState.cloud.queue_s * 1000).toFixed(0) : "0";
  const cloudSub = `Temel RTT: 60 ms, Kuyruk: ${cQ} ms`;
  ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  const cloudTitleW = ctx.measureText(cloudTitle).width;
  ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  const cloudSubW = ctx.measureText(cloudSub).width;
  const cloudBoxW = Math.max(250, Math.ceil(Math.max(cloudTitleW, cloudSubW)) + 32);

  // Backhaul links first (behind boxes)
  const rsus = liveState ? liveState.rsus : [];
  const rsuCoords = {};
  const rsuStroke = { 1: "#16a34a", 2: "#2563eb", 3: "#d97706" };
  const rsuTint = { 1: "rgba(22, 163, 74, 0.06)", 2: "rgba(37, 99, 235, 0.06)", 3: "rgba(217, 119, 6, 0.06)" };

  rsus.forEach((r) => {
    const rx = xOf(r.position_m);
    const covPx = (r.coverage_radius_m / roadLen) * roadW;
    const stroke = rsuStroke[r.rsu_id] || "#2563eb";
    const fill = rsuTint[r.rsu_id] || "rgba(37, 99, 235, 0.06)";
    rsuCoords[r.rsu_id] = { x: rx, y: rsuY };

    // Dashed fiber link to cloud
    ctx.strokeStyle = "#cbd5e1";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(rx, rsuY - 21);
    ctx.lineTo(cloudX, cloudY + 21);
    ctx.stroke();
    ctx.setLineDash([]);

    // Coverage arc
    ctx.fillStyle = fill;
    ctx.strokeStyle = `${stroke}55`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(rx, roadY, covPx, 46, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });

  // Draw Cloud box
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(cloudX - cloudBoxW / 2, cloudY - 21, cloudBoxW, 42, 6);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#111827";
  ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(cloudTitle, cloudX, cloudY - 3);
  ctx.fillStyle = "#6b7280";
  ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillText(cloudSub, cloudX, cloudY + 13);

  // Draw RSU boxes (auto-sized with measureText)
  rsus.forEach((r) => {
    const rx = xOf(r.position_m);
    const col = rsuStroke[r.rsu_id] || "#2563eb";
    const rsuTitle = `RSU-${r.rsu_id} (${r.cpu_ghz} GHz)`;
    const rsuSub = `${r.carbon_intensity_g_per_kwh} gCO₂/kWh, Q: ${(r.queue_s * 1000).toFixed(0)} ms`;
    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    const w1 = ctx.measureText(rsuTitle).width;
    ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    const w2 = ctx.measureText(rsuSub).width;
    const rsuBoxW = Math.max(168, Math.ceil(Math.max(w1, w2)) + 28);

    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(rx - rsuBoxW / 2, rsuY - 21, rsuBoxW, 42, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#111827";
    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(rsuTitle, rx, rsuY - 3);
    ctx.fillStyle = "#4b5563";
    ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText(rsuSub, rx, rsuY + 13);
  });

  // Road strip (clean neutral dark gray)
  ctx.fillStyle = "#475569";
  ctx.beginPath();
  ctx.roundRect(padX, roadY - 21, roadW, 42, 4);
  ctx.fill();

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([12, 10]);
  ctx.beginPath();
  ctx.moveTo(padX + 6, roadY);
  ctx.lineTo(padX + roadW - 6, roadY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Distance scale ticks
  ctx.fillStyle = "#6b7280";
  ctx.font = "10.5px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  [0, 250, 500, 750, 1000, 1250, 1500].forEach((m) => {
    ctx.fillText(`${m} m`, xOf(m), roadY + 36);
  });

  // Active offloading & migration lines (flat crisp lines)
  const now = performance.now();
  activeBeams = activeBeams.filter((b) => now - b.born < 950);
  activeBeams.forEach((b) => {
    const e = b.event;
    const alpha = Math.max(0.15, 1 - (now - b.born) / 950);
    const vx = xOf(e.position_m);
    const vy = roadY + (e.vehicle_id % 2 === 0 ? -9 : 9);

    if (e.target_type === "edge" && rsuCoords[e.target_rsu]) {
      const dst = rsuCoords[e.target_rsu];
      const stroke = e.migrated
        ? `rgba(124, 58, 237, ${alpha})`
        : e.cache_hit
        ? `rgba(22, 163, 74, ${alpha})`
        : `rgba(37, 99, 235, ${alpha})`;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(vx, vy);
      ctx.lineTo(dst.x, dst.y + 21);
      ctx.stroke();

      if (e.migrated && e.prev_rsu_before && rsuCoords[e.prev_rsu_before]) {
        const srcRsu = rsuCoords[e.prev_rsu_before];
        ctx.strokeStyle = `rgba(124, 58, 237, ${alpha})`;
        ctx.setLineDash([5, 3]);
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(srcRsu.x, srcRsu.y);
        ctx.quadraticCurveTo((srcRsu.x + dst.x) / 2, rsuY - 46, dst.x, dst.y);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    } else if (e.target_type === "cloud") {
      ctx.strokeStyle = `rgba(220, 38, 38, ${alpha})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(vx, vy);
      ctx.lineTo(cloudX, cloudY + 21);
      ctx.stroke();
    }
  });

  // Vehicles
  const vehicles = liveState ? liveState.vehicles : [];
  vehicles.forEach((v) => {
    const vx = xOf(v.position_m);
    const vy = roadY + (v.direction > 0 ? 10 : -10);
    const col = TARGET_COLORS[v.last_target] || "#2563eb";

    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(vx - 11, vy - 6, 22, 12, 3);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#111827";
    ctx.font = "600 9px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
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
    const totalTasks = (meta.test_episodes || 15) * (meta.episode_steps || 400);
    document.getElementById("bench-meta").textContent =
      `Seed: ${meta.seed} · Eğitim: ${meta.train_episodes} bölüm · Test: ${meta.test_episodes} bölüm (${totalTasks} görev)`;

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

  ws.onopen = () => {
    wsConnected = true;
    updateHeaderStatus(liveState);
  };
  ws.onmessage = (ev) => {
    try {
      wsConnected = true;
      updateUI(JSON.parse(ev.data));
    } catch {}
  };
  ws.onclose = () => {
    wsConnected = false;
    updateHeaderStatus(liveState);
    setTimeout(connectWS, 1500);
  };
}

fetch("/api/live").then((r) => r.json()).then(updateUI).catch(() => {});
loadBenchmark();
connectWS();
requestAnimationFrame(drawCanvas);

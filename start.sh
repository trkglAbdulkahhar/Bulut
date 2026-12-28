#!/usr/bin/env bash
set -euo pipefail

export SCHEDULER_PORT="${SCHEDULER_PORT:-8080}"
DASHBOARD_URL="http://localhost:${SCHEDULER_PORT}"
HEALTH_URL="${DASHBOARD_URL}/api/health"

open_browser() {
  local url="$1"
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "$url" >/dev/null 2>&1 || true
  fi
}

echo "===================================================================="
echo " IoV-MEC Safe & Carbon-Aware DRL Kaynak Zamanlama Platformu"
echo "===================================================================="

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  echo "[DOCKER] 7 konteynerli küme derleniyor ve başlatılıyor (Port: ${SCHEDULER_PORT})..."
  docker compose up --build -d

  echo "[BEKLENİYOR] Scheduler sağlık kontrolü (${HEALTH_URL})..."
  for _ in $(seq 1 30); do
    if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  echo ""
  echo "[HAZIR] Web Dashboard: ${DASHBOARD_URL}"
  open_browser "${DASHBOARD_URL}"
  echo ""
  echo "Kümeyi durdurmak için : docker compose down"
  echo "Canlı loglar için     : docker compose logs -f scheduler"
  echo "===================================================================="
else
  echo "[YEREL MOD] Docker bulunamadı veya Engine kapalı. Yerel Python moduna geçiliyor..."
  echo "[BİLGİ] Web Dashboard: ${DASHBOARD_URL}"
  (sleep 4 && open_browser "${DASHBOARD_URL}") &
  python3 -m cluster.run_local_cluster
fi

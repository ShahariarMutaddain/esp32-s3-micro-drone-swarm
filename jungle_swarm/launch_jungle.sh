#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GZ_SIM_RESOURCE_PATH="${DIR}/models:${GZ_SIM_RESOURCE_PATH:-}"

echo "Launching 20-Drone ESP32-S3 Jungle Swarm World (10 STD + 10 CAM, 38 trees, 10 animals)..."
echo "Resource path: ${GZ_SIM_RESOURCE_PATH}"
echo "If WSLg shows a black viewport, rerun with: LIBGL_ALWAYS_SOFTWARE=1 ./launch_jungle.sh"
echo ""

exec gz sim -r "${DIR}/worlds/esp32_jungle_swarm_20.sdf"

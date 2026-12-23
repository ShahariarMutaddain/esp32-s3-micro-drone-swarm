#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GZ_SIM_RESOURCE_PATH="${DIR}/models:${GZ_SIM_RESOURCE_PATH:-}"

echo "Launching 10-drone ESP32-S3 swarm world in Gazebo Harmonic..."
echo "Resource path: ${GZ_SIM_RESOURCE_PATH}"
echo "If WSLg shows a black viewport, rerun with: LIBGL_ALWAYS_SOFTWARE=1 ./launch_swarm.sh"
echo ""

# Start Gazebo running immediately (-r)
exec gz sim -r "${DIR}/worlds/esp32_swarm_10.sdf"

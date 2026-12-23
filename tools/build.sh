#!/usr/bin/env bash
# Build the single ROS 2 package. No launch or deployment.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export PYTHONDONTWRITEBYTECODE=1
out="${BUILD_ROOT:-$PWD}"
exec colcon --log-base "$out/log" build --base-paths "$PWD" \
  --build-base "$out/build" --install-base "$out/install" \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3

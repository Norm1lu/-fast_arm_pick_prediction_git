#!/usr/bin/env bash
# Only synthetic messages, in a private Linux network, IPC and shared memory.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ROS_DOMAIN_ID=211
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
exec /usr/bin/python3 tests/mock_isolation.py -- /usr/bin/python3 -m pytest -q -rs -p no:cacheprovider "$PWD/tests"

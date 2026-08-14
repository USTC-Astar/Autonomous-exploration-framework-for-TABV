#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -m compileall -q \
  "$workspace/src/tabv_autonomous_exploration" \
  "$workspace/src/tabv_voxblox_reconstruction"

python3 -m unittest discover \
  -s "$workspace/src/tabv_voxblox_reconstruction/test" \
  -p 'test_*.py' \
  -v


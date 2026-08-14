#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$workspace/setup_env.sh"

if ! rosservice call /tabv/reconstruction/save "{}"; then
  echo "Map export failed. Make sure run_simulation.sh is still running." >&2
  exit 1
fi


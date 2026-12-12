#!/usr/bin/env bash
# Repo-root entry point the sprint orchestrator runs: delegates to the world model's 5090 script so there is one source of truth.
set -euo pipefail
exec "$(dirname "$0")/../world_model/scripts/run_5090.sh" "$@"

#!/usr/bin/env bash
set -euo pipefail
tool_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$tool_dir/../scripts/leader.sh" simulate "$@"

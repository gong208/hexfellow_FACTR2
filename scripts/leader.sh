#!/usr/bin/env bash
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
python="$repo_root/.venv/bin/python"
command="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
case "$command" in
  read) entry=preview_leader.py; set -- --read "$@" ;;
  reset) entry=reset_leader_reference.py ;;
  preview) entry=preview_leader.py ;;
  simulate) entry=run_leader_sim.py ;;
  test) exec "$python" -m unittest discover -s "$repo_root/leader_tools" -p 'test_*.py' "$@" ;;
  help|-h|--help) echo 'Usage: bash scripts/leader.sh {read|reset|preview|simulate|test} [options]'; exit 0 ;;
  *) echo "Unknown leader command: $command" >&2; exit 2 ;;
esac
if [ ! -x "$python" ]; then
  echo 'Missing repository .venv. See leader_tools/README.md for installation.' >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gui=false
case "$command" in preview|simulate) gui=true ;; esac
for argument in "$@"; do
  case "$argument" in --read|--headless|--help|-h) gui=false ;; esac
done
if [ "$(uname -s)" = Darwin ] && [ "$gui" = true ]; then
  python_lib="$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
  export DYLD_FALLBACK_LIBRARY_PATH="$python_lib:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
  exec "$python" "$repo_root/.venv/bin/mjpython" "$repo_root/leader_tools/$entry" "$@"
else
  exec "$python" "$repo_root/leader_tools/$entry" "$@"
fi

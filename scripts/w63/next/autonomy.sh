#!/usr/bin/env bash
# Start in the control worktree. Existing acquisitions and shared leases own their identities.
set -e
cd "$(dirname "$0")/../../.."
source scripts/autodl_d57_env.sh >/dev/null
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
mkdir -p work/auto
exec python -B -u -m w63.next.autonomy >>work/auto/supervisor.log 2>&1

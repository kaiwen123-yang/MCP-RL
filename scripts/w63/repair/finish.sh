#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../../.."
source scripts/autodl_d57_env.sh >/dev/null
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
mkdir -p work/repair
exec python -B -u -m w63.repair.campaign >>work/repair/controller.log 2>&1

#!/usr/bin/env bash
# Run the unchanged stage ladder. Each stage holds exactly one shared physical slot.
set -eu
role=$1
case_id=$2
source scripts/autodl_d57_env.sh
commit=$(git rev-parse --short=10 HEAD)
pool=/root/autodl-tmp/MCP-RL-w62/scripts/w61/lease.py
for level in E30 E60 E300 E600; do
    # Full 5000 Hz contact and 500 Hz command data, with stage-specific disk reservations.
    case "$level" in E30) scratch=2;; E60) scratch=4;; E300) scratch=13;; E600) scratch=25;; esac
    python "$pool" --runtime "$PWD" --job "w62-$role-$commit-${case_id,,}-${level,,}" --slots 1 --cores 1.3 --ram-gib 2.5 --scratch-gib "$scratch" --         python -u scripts/w62/qualify.py --controller "$role" --case "$case_id" --level "$level"
done

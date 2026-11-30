#!/usr/bin/env bash
# Run inside a one-revision checkout. The formal gate follows the actual X and B0 evidence.
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
source scripts/w62/learning/env.sh
study=w62-e-b0-execution-v1
artifacts=results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning/$study
jobs=work/w62/learning/$study
mkdir -p "$jobs"
exec 9>"$jobs/whole-run.lock"
flock -n 9
python -m w62.learning.development > "$jobs/development.log" 2>&1
python -m w62.learning.qualify "$1" "$artifacts/b0-e-development.json" > "$jobs/eligibility.log" 2>&1
python -m w62.learning.campaign run > "$jobs/formal-train.log" 2>&1 &
trainer=$!
python -m w62.learning.watch > "$jobs/evaluate.log" 2>&1 &
evaluator=$!
wait "$trainer"
wait "$evaluator"


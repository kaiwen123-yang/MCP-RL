#!/usr/bin/env bash
set -eu
source scripts/w62/learning/env.sh
study=w62-e-b0-execution-v1
jobs=work/w62/learning/$study
results=results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning/$study
exec 9>"$jobs/whole-run.lock"
flock 9
python -m w62.learning.qualify "$1" "$results/b0-e-development.json" > "$jobs/eligibility-split.log" 2>&1
python "$2" run > "$jobs/formal-train.log" 2>&1 &
train=$!
python -m w62.learning.watch > "$jobs/evaluate.log" 2>&1 &
evaluation=$!
wait "$train"
wait "$evaluation"


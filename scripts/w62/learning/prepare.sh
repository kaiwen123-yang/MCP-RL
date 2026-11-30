#!/usr/bin/env bash
set -eu
src=$(git rev-parse --show-toplevel)
revision=$(git rev-parse "$1^{commit}")
runtime=/root/autodl-tmp/MCP-RL-w62-learning/work/w62/snapshots/${revision:0:12}
base=/root/autodl-tmp/MCP-RL-w59
mkdir -p "$(dirname "$runtime")"
if ! test -e "$runtime/.git"; then
    git -C "$src" worktree add --quiet --detach --no-checkout "$runtime" "$revision"
    git -C "$runtime" sparse-checkout set --cone scripts src experiments patches
    git -C "$runtime" checkout --quiet --detach "$revision"
fi
mkdir -p "$runtime/work/r11-frozen"
for data in envs upstreams assets w56-r60 w57-m terrain-memory; do
    if ! test -e "$runtime/work/$data"; then ln -s "$base/work/$data" "$runtime/work/$data"; fi
done
if ! test -e "$runtime/work/r11-frozen/S5-r41"; then
    ln -s "$base/work/r11-frozen/S5-r41" "$runtime/work/r11-frozen/S5-r41"
fi
printf '%s\n' "$runtime"


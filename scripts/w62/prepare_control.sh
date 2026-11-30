#!/usr/bin/env bash
set -eu
root=$(git rev-parse --show-toplevel)
rev=$(git rev-parse "$1^{commit}")
r=/root/autodl-tmp/MCP-RL-w62-control/work/w62/runtime-${rev:0:12}
base=/root/autodl-tmp/MCP-RL-w59
if ! test -e "$r/.git"; then
    git -C "$root" worktree add --quiet --detach --no-checkout "$r" "$rev"
    git -C "$r" sparse-checkout set --cone scripts src experiments patches
    git -C "$r" checkout --quiet --detach "$rev"
fi
mkdir -p "$r/work/r11-frozen" "$r/work/w62-results"
for name in envs upstreams assets w56-r60 w57-m terrain-memory; do
    if ! test -e "$r/work/$name"; then ln -s "$base/work/$name" "$r/work/$name"; fi
done
if ! test -e "$r/work/r11-frozen/S5-r41"; then ln -s "$base/work/r11-frozen/S5-r41" "$r/work/r11-frozen/S5-r41"; fi
echo "$r"

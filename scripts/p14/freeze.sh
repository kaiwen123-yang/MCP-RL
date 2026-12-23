#!/bin/bash
# Create a single frozen worktree from an already published P14 commit.
set -eo pipefail
umask 077
base=/root/autodl-tmp
cd "$(dirname "$0")/../.."
rev=$1
[[ "$rev" =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$rev" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
[[ "$(gh api repos/kaiwen123-yang/MCP-RL/commits/$rev --jq .sha)" == "$rev" ]]
root="$base/MCP-RL-p04-${rev:0:12}"
[[ ! -e "$root" && ! -L "$root" ]]
git worktree add --detach --no-checkout "$root" "$rev"
git -C "$root" sparse-checkout set --cone configs experiments scripts src tests docs/research/20261223-p14 results/terrain_memory/p14
git -C "$root" checkout -q --detach "$rev"
mkdir -p "$root/work/p04"
for d in assets envs r11-frozen terrain-memory upstreams w56-r60 w57-m; do
    input="$base/MCP-RL-p04-13094c84189d/work/$d"
    [[ -e "$input" ]]
    ln -s "$input" "$root/work/$d"
done
cd "$root"
git rev-parse HEAD
git status -sb

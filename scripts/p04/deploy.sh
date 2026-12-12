set -eo pipefail
base=/root/autodl-tmp
cd "$base"
export CODEX_HOOK=0
anchor=$base/MCP-RL-p02x-f334773a0820
sha=$1
target=$base/MCP-RL-p04-${sha:0:12}
[[ ! -e "$target" && "$sha" =~ ^[0-9a-f]{40}$ ]]
git clone -q --shared --no-checkout "$anchor" "$target"
cd "$target"
git bundle unbundle "$base/p04-$sha.bundle" |grep "$sha"
git sparse-checkout init --cone
git sparse-checkout set scripts src experiments tests configs
git checkout --detach "$sha"
git merge-base --is-ancestor cbd395d8 HEAD
git remote set-url origin https://github.com/kaiwen123-yang/MCP-RL.git
mkdir -p work/{envs,upstreams,assets,w56-r60,w57-m,r11-frozen,p04}
for name in envs/d57 upstreams/mujoco_mpc assets/B_random1000--ideal-potentials.npz w56-r60/columns.so w57-m/material.so r11-frozen/S5-r41 terrain-memory; do
  ln -s "$(readlink -e "$anchor/work/$name")" "work/$name"
done
test -z "$(git status --porcelain --untracked-files=no)" && echo "$PWD"

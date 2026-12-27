#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
MJ=$(python -c 'import mujoco,pathlib; assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
target=work/collisionD4
flags=(-DMCP_D4)
if [[ ${1:-} == wide ]];then
    target=work/extentD4
    flags+=(-DMCP_EXTENT)
fi
mkdir -p "$target"
export TMPDIR="$PWD/$target"
g++ "${flags[@]}" -DMCP_INERTIAL -DMCP_SUPPORT -DMCP_CORRECT -DMCP_CROSS -DMCP_HISTORY -DMCP_CHAIN -DMCP_SURFACE_RATE -DMCP_POLISH -DMCP_WALKWAY -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o "$target/build-$$.so"
mv "$target/build-$$.so" "$target/w2_trot.so"
sha256sum "$target/w2_trot.so"

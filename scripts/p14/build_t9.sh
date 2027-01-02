#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
MJ=$(python -c 'import mujoco,pathlib; assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
target=work/motionT9
flags=(-DMCP_T9 -DMCP_R9 -DMCP_Q8 -DMCP_P8 -DMCP_O8 -DMCP_M8 -DMCP_J8 -DMCP_K7 -DMCP_U6 -DMCP_L4 -DMCP_H5 -DMCP_H5_STRESS -DMCP_C6 -DMCP_U5 -DMCP_H4 -DMCP_D6 -DMCP_Z5 -DMCP_D4 -DMCP_J4 -DMCP_EXTENT)
mkdir -p "$target"
export TMPDIR="$PWD/$target"
g++ "${flags[@]}" -DMCP_INERTIAL -DMCP_SUPPORT -DMCP_CORRECT -DMCP_CROSS -DMCP_HISTORY -DMCP_CHAIN -DMCP_SURFACE_RATE -DMCP_POLISH -DMCP_WALKWAY -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o "$target/build-$$.so"
mv "$target/build-$$.so" "$target/w2_trot.so"
sha256sum "$target/w2_trot.so"

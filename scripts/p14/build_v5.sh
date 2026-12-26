#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/polishedV5
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/polishedV5"
g++ -DMCP_INERTIAL -DMCP_SUPPORT -DMCP_CORRECT -DMCP_CROSS -DMCP_HISTORY -DMCP_CHAIN -DMCP_SURFACE_RATE -DMCP_POLISH -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/polishedV5/build-$$.so
mv work/polishedV5/build-$$.so work/polishedV5/v5_trot.so
sha256sum work/polishedV5/v5_trot.so

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/transportZ3
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/transportZ3"
g++ -DMCP_LATCH -DMCP_JOINT -DMCP_TRANSPORT -DMCP_SURFACE_RATE -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/transportZ3/build-$$.so
mv work/transportZ3/build-$$.so work/transportZ3/z3_trot.so
sha256sum work/transportZ3/z3_trot.so

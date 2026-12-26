#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/rangeP4
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/rangeP4"
g++ -DMCP_LATCH -DMCP_SUPPORT -DMCP_TOOLKIT -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/rangeP4/build-$$.so
mv work/rangeP4/build-$$.so work/rangeP4/p4_trot.so
sha256sum work/rangeP4/p4_trot.so

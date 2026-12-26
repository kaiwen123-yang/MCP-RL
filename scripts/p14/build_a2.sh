#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/probeA2
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/probeA2"
g++ -DMCP_LATCH -DMCP_PROBE -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/probeA2/build-$$.so
mv work/probeA2/build-$$.so work/probeA2/a2_trot.so
sha256sum work/probeA2/a2_trot.so

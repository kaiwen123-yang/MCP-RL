#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/gridV3
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/gridV3"
g++ -DMCP_SURFACE_RATE -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/v3_grid.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/gridV3/build-$$.so
mv work/gridV3/build-$$.so work/gridV3/v3_grid.so
sha256sum work/gridV3/v3_grid.so

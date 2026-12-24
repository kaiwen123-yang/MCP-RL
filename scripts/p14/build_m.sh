#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/fast62
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/fast62"
g++ -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/m_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/fast62/build-$$.so
mv work/fast62/build-$$.so work/fast62/m_trot.so
sha256sum work/fast62/m_trot.so

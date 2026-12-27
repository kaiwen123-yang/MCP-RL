#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
MJ=$(python -c 'import mujoco,pathlib; assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
target=work/measuredK8
mkdir -p "$target"
export TMPDIR="$PWD/$target"
g++ -DMCP_K7 -DMCP_K8 -DMCP_H4 -DMCP_H5 -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/k5_readout.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o "$target/build-$$.so"
mv "$target/build-$$.so" "$target/k8_readout.so"
sha256sum "$target/k8_readout.so"

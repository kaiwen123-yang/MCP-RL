#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
export CUDA_VISIBLE_DEVICES=''
mkdir -p work/observedS3
MJ=$(python -c 'import mujoco,pathlib;assert mujoco.__version__=="3.2.3";print(pathlib.Path(mujoco.__file__).parent)')
export TMPDIR="$PWD/work/observedS3"
g++ -DMCP_INERTIAL -DMCP_SUPPORT -DMCP_CORRECT -DMCP_CROSS -DMCP_HISTORY -O3 -Wall -std=c++17 -shared -fPIC -I"$MJ/include" scripts/p14/o_trot.cpp "$MJ"/libmujoco.so.3.2.3 -Wl,-rpath,"$MJ" -o work/observedS3/build-$$.so
mv work/observedS3/build-$$.so work/observedS3/s3_trot.so
sha256sum work/observedS3/s3_trot.so

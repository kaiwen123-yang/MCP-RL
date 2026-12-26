#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/assayD2
export TMPDIR="$PWD/work/assayD2"
g++ -std=c++17 -Wall -Wextra -O3 -fPIC -shared scripts/p14/d2_slide.cpp -o work/assayD2/d2.so
sha256sum work/assayD2/d2.so

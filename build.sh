#!/bin/bash
# build: needs VITASDK set and the core built in ../pcsx_rearmed (see README)
cd "$(dirname "$0")"
[ -f b/CMakeCache.txt ] || cmake -S . -B b -G Ninja -DCMAKE_BUILD_TYPE=Release > cfg.log 2>&1 || { tail -8 cfg.log; exit 1; }
cmake --build b -j 16 > build.log 2>&1; echo EXIT $?; grep -E "undefined reference|error|warning: implicit" build.log | head -20

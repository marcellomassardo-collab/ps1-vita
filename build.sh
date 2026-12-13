#!/bin/bash
# build: needs VITASDK set and the core built in ../pcsx_rearmed (see README)
cd "$(dirname "$0")"
[ -f b/CMakeCache.txt ] || cmake -S . -B b -G Ninja -DCMAKE_BUILD_TYPE=Release > cfg.log 2>&1 || { tail -8 cfg.log; exit 1; }
cmake --build b -j 16 > build.log 2>&1; r=$?
if [ $r -ne 0 ] && grep -q "Converting to Sony ELF" build.log && ! grep -q "error:" build.log; then
	# vita-elf-create crashed: the code segment ended on a 64 KB page (src/pad.c): other padding, again
	p=$(grep -o "PS1V_PAD:STRING=[0-9]*" b/CMakeCache.txt | cut -d= -f2); p=$(( ${p:-16} == 16 ? 80 : 16 ))
	cmake -S . -B b -DPS1V_PAD=$p > cfg.log 2>&1 && cmake --build b -j 16 > build.log 2>&1; r=$?
	echo "(padding $p: the code segment had ended on a page boundary)"
fi
echo EXIT $r; grep -E "undefined reference|error|warning: implicit" build.log | head -20

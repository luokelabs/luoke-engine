#!/bin/sh
# 在装了探针的源码树里编两个实现（不占 GPU）。用法：build.sh <源码目录> <日志目录>
export PATH=/opt/homebrew/bin:$PATH
. "$HOME/.cargo/env"
SRC="$1"; LOGS="$2"
cd "$SRC" || exit 1
nice tools/rt_build.sh > "$LOGS/build-rt.log" 2>&1; echo "rt rc=$?" > "$LOGS/build.status"
nice tools/build.sh release > "$LOGS/build-sw.log" 2>&1; echo "sw rc=$?" >> "$LOGS/build.status"
touch "$LOGS/build.done"

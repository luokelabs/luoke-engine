#!/bin/sh
# 16 GB 机器上的一串运行：run_all.sh <阶段>...（r1 r2 r3 mail ballast guard）。一格一个引擎进程，一格跑完才起下一格。
# 每格之前看磁盘可用不少于 9 GiB、根目录里没有 STOP 文件。r1 的每格之前把专家文件整个读一遍，把权重挤出系统的文件缓存（冷加载）。
set -u
cd "$(dirname "$0")/.."
B="/usr/bin/python3 -I scripts/bench16.py"
check() {
    free=$(df -g . | tail -1 | awk '{print $4}')
    if [ "$free" -lt 9 ]; then echo "disk low: $free GiB"; exit 3; fi
    if [ -e STOP ]; then echo "STOP"; exit 4; fi
}
for stage in "$@"; do
    case "$stage" in
        r1) for gb in 4 2 1; do check; cat experts/*/layer-*.rows > /dev/null; $B perf --experts-gb $gb --label r1-cold; done ;;
        r2) for gb in 2 1 4; do check; $B perf --experts-gb $gb --label r2; done ;;
        r3) for gb in 1 4 2; do check; $B perf --experts-gb $gb --label r3; done ;;
        mail) for gb in 4 2 1; do check; $B mail --experts-gb $gb --payloads mail-samples.jsonl --limit 20 --label r1; done ;;
        ballast) for gb in 4 2; do check; $B ballast --experts-gb $gb --label r1; sleep 30; done ;;
        guard) for gb in 4 2; do check; $B guard --experts-gb $gb --label r1; done ;;
        *) echo "unknown stage $stage"; exit 2 ;;
    esac
done
echo "ALL DONE $*"

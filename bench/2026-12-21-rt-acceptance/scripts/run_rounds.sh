#!/bin/zsh
# 三轮，每轮三组各跑一次，顺序轮换；每次运行单独拿一次机器锁。
#   run_rounds.sh <根目录> <拿锁的脚本> <锁的 owner 文件> [轮次说明，默认三轮]
# 根目录下要有：bin/swift/luoke-engine、bin/rt/luoke-engine、models/、experts/、q/（luoke-bench、luoke-mail）、
# scripts/serve_bench.py（bench/2026-12-12-qwen4-table-reads/scripts/ 的那一份）、scripts/engines.json。
# 每次运行前等内存压力回到 1 级、和上一次隔开 60 秒。
set -u
ROOT=$1; LOCK=$2; OWNER=$3
cd "$ROOT" || exit 1
export CMP3_ROOT=$ROOT CMP3_LOCK_OWNER=$OWNER
mkdir -p results le-base home tmp
ROUNDS=("1 swift rt0 rtmap0" "2 rtmap0 swift rt0" "3 rt0 rtmap0 swift")
[ $# -ge 4 ] && ROUNDS=("${(@s:;:)4}")
for spec in "${ROUNDS[@]}"; do
  set -- ${=spec}; R=$1; shift
  for E in "$@"; do
    n=0
    while [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" != "1" ] && [ $n -lt 30 ]; do sleep 20; n=$((n+1)); done
    T=$("$LOCK" acquire "lane V: rt vs swift acceptance: $E r$R" 29)
    export CMP3_LOCK_TOKEN=$T
    # 每次运行从空的落盘缓存开始：同样的提示词不会从上一次运行留下的状态接上。KEEP=1 时留着上一次的（看缓存已经有东西时的情形）
    [ -z "${KEEP:-}" ] && rm -rf le-base/prefix-cache
    echo "== $E r$R ($(date '+%F %T')) pressure $(sysctl -n kern.memorystatus_vm_pressure_level) free $(df -k . | tail -1 | awk '{printf "%.2f", $4/1048576}') GiB"
    /usr/bin/python3 -I scripts/serve_bench.py --engine $E --round $R --phases perf,conc,quality --quality-set rewrite --quality-sample 60 \
        --config scripts/engines.json --max-minutes 22 --hard-minutes 27 --out results
    echo "   after $E r$R: free $(df -k . | tail -1 | awk '{printf "%.2f", $4/1048576}') GiB, prefix-cache $(du -sk le-base/prefix-cache 2>/dev/null | cut -f1) KiB in $(find le-base/prefix-cache -type f 2>/dev/null | wc -l | tr -d ' ') files"
    "$LOCK" release "$T"
    sleep 60
  done
done
echo finished

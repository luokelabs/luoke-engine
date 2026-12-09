#!/bin/bash
# 在这台 Mac 上量一次「神经引擎 vs GPU vs CPU」，出报告。测试包解开以后，在包目录里跑：
#
#   ./RUN.sh            第一次会先装环境（要联网，几分钟），然后量（约 1 小时，第一次要为神经引擎编译），最后出报告
#
# 量的时候请：插上电源；关掉别的大程序（尤其是用 GPU 的：游戏、视频、本地大模型）；别让机器睡眠（脚本用 caffeinate 撑着）。
# 跑完把最后打印的那个 .tar.gz 发回来就行（几 MB；里面只有测试包自带数据的结果和这台机器的型号、内存、系统版本）。
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd)
T="$B/src/bench/ane-trial/trial.sh"
say() { echo "$(date '+%H:%M:%S') $*"; }

[ "$(uname -m)" = arm64 ] || { echo "要 Apple 芯片的 Mac"; exit 1; }
major=$(sw_vers -productVersion | cut -d. -f1)
[ "$major" -ge 15 ] || { echo "要 macOS 15 或更新（这台是 $(sw_vers -productVersion)）"; exit 1; }
free_gb=$(df -g "$B" | awk 'NR==2 {print $4}')
[ "$free_gb" -ge 20 ] || { echo "磁盘只剩 ${free_gb} GB，要 20 GB 以上（神经引擎编译时系统的临时文件要占十几 GB，编完回落；编好的缓存量完会删）"; exit 1; }
if pmset -g batt | grep -q "Battery Power"; then
    echo "现在在用电池：功率和用时都会和插电时不同。插上电源再跑（或者按回车照跑）。"
    read -r _
fi
if [ ! -x "$B/.venv-coreml/bin/python" ] || [ ! -x "$B/.venv-mlx/bin/python" ]; then
    say "第一次跑：装环境"
    "$T" setup "$B"
fi
out="$B/runs/$(date +%Y%m%d-%H%M)"
say "开始量，结果在 ${out}（约 1 小时）"
# 量的过程中出了错、被中断，也要把已有的结果打包：不让 set -e 在打包之前退出；Ctrl-C 只停下量的那一步（trial.sh 自己清理），这里接着打包
rc=0
trap 'say "收到中断：停下来，把已有的结果打包"' INT TERM
caffeinate -i -s "$T" run "$B" --out "$out" "$@" || rc=$?
trap - INT TERM
if [ "$rc" != 0 ]; then
    say "量的过程中出了错或被中断（退出码 ${rc}），照样把已有的结果打包"
    [ -f "$out/report.html" ] || "$T" report "$out" > /dev/null 2>&1 || say "报告没出来（结果包里有各步的 log）"
fi
[ -d "$out" ] || { say "没有结果目录 ${out}，没东西可打包"; exit "$((rc == 0 ? 1 : rc))"; }
name="ane-trial-$(sysctl -n hw.model)-$(sysctl -n hw.memsize | awk '{print int($1/2^30)}')GB-$(basename "$out").tar.gz"
tar -czf "$B/runs/$name" -C "$out" . || { say "打包没成：请直接发回目录 $out"; exit 1; }
[ "$rc" = 0 ] && say "好了。报告：$out/report.html"
say "请把这个文件发回来：$B/runs/$name"
exit "$rc"

#!/bin/zsh
# 在开发的机器上跑：把各章交给验收机器的图形会话跑，打出结果，把截图和结果拿回来。
#   ACCEPT_HOST=<ssh 的主机名> ACCEPT_ROOT=<那边的根目录，相对家目录> tools/acceptance/remote.sh <章…>
#   例：tools/acceptance/remote.sh 40-models 50-server
#       tools/acceptance/remote.sh all                    不占 GPU 的各章，照顺序，最后是收尾对账
#       tools/acceptance/remote.sh 80-gpu 85-experts 99-reconcile   占 GPU 的两章（先在那台机器上排到 GPU），再对一次账
# 截图和结果拿回到 ${ACCEPT_SHOTS:-./acceptance-out}（结果里有 _record.txt：验的是哪个提交、哪个包、什么机器；
# _engine.log、_app.log：引擎和应用的日志）。有一章不过，退出码就不是 0。
host=${ACCEPT_HOST:?要 ACCEPT_HOST}; root=${ACCEPT_ROOT:?要 ACCEPT_ROOT}
out=${ACCEPT_SHOTS:-./acceptance-out}; mkdir -p $out
chapters=($@); [ ${#chapters} -gt 0 ] || { sed -n '2,7p' $0; exit 2; }
[ "$1" = all ] && chapters=(stop 10-cli 20-menu 30-general 40-models 50-server 60-memory 65-diagnostics-about 70-lifecycle 90-download 99-reconcile)
bad=0
for chapter in $chapters; do
  chapter=${chapter%.sh}
  ssh $host "cd ~/$root && echo 'zsh src/tools/acceptance/$chapter.sh \$PWD' | src/tools/acceptance/gui.sh . $chapter ${ACCEPT_TIMEOUT:-900}" || bad=1
done
rsync -a --exclude='_*' "$host:$root/run/shots/" $out/shots/ 2>/dev/null
rsync -a "$host:$root/run/results/" $out/results/ 2>/dev/null
[ -e $out/results/_record.txt ] && { print -- "---- 这一次验的："; cat $out/results/_record.txt; }
exit $bad

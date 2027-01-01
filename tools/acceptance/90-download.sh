#!/bin/zsh
# 第 9 章：下载（要联网，不占 GPU）。只验开头和取消：下几百 MB 就停，不下完。90-download.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=90-download; source ${0:A:h}/lib.sh
M="$B/models"; ID=Qwen4-35B-A3B-oQ4e-mtp; S="$M/.downloads/$ID"
got() { du -sk "$S" 2>/dev/null | cut -f1; }
ensure || exit 2
rm -rf "$S"; tab 1; shot K01-before
y=$(row $ID) || { fail K01 "下载列表里有 $ID"; finish; exit 1; }
rbtn $y 1; sleep 6; shot K01-downloading
# 盘上放不下这个模型时应用不开始下载，那一行写着还差多少：这一章就验不了，明说没验，不当成不过
if [[ "$(words)" == *"$(flat 磁盘空间不够)"* ]]; then
  skip K01 "盘上放不下 $ID，应用没有开始下载（那一行写着磁盘空间不够）：K01–K07 这一次没验，腾出地方再跑" "$(df -h "$M" | awk 'END{print "可用 " $4}')"
  # 没开始就不该取到东西；应用给这个模型建的空目录拿掉，收尾对账时模型目录里不留这一章的东西
  eq K01 "没有开始下载：.downloads/$ID 里一个文件都没有" "$(find "$S" -type f 2>/dev/null | wc -l | tr -d ' ')" 0
  rmdir "$S" "$M/.downloads" 2>/dev/null
  finish; exit 3
fi
[ "$(got)" -gt 1000 ] 2>/dev/null && pass K01 "按下载：.downloads/$ID 里开始有东西了" || fail K01 "按下载：开始有东西了" "$(got) KB"
sees K01 "那一行出现百分比" "%"
has K01 "菜单栏图标旁写着 ↓" "$($BIN/ax title $(app_pid))" "↓"
look K01 "下载中的那一行：进度条、百分比、取消按钮（方块）" K01-downloading
ok K02 "引擎看不到取了一半的模型" test ! -e "$M/$ID"
y=$(row $ID); rbtn $y 1; sleep 2; a=$(got); sleep 3; b=$(got)
eq K03 "按取消：不再往下取" "$b" "$a"
ok K03 "取到的留着" test "$a" -gt 1000
ok K03 "没有留下 curl 进程" eval "! pgrep -f '$S' >/dev/null"
shot K03-cancelled; sees K03 "那一行还写着百分比" "%"
look K03 "取消以后的那一行：进度条和百分比留着，按钮变回下载（提示是继续下载）" K03-cancelled
hasnt K03 "菜单栏图标旁的 ↓ 没了" "$($BIN/ax title $(app_pid))" "↓"
has K04 "models 里它是 N% downloaded" "$(engine models | grep qwen4-4bit)" "% downloaded"

# 命令行接着取：pull 认得出取到一半的，Ctrl-C 停，再跑接着取
# 要一个真的终端：进度只往终端上写，Ctrl-C 也只有终端发得出来（后台进程收不到 SIGINT）
expect -c "
  set timeout 40
  spawn env HOME=$H $ENGINE pull qwen4-4bit
  sleep 8
  send \\003
  expect eof
" > $RUN/pull.log 2>&1
log="$(tr '\r' '\n' < $RUN/pull.log)"; c=$(got)
[ "$c" -gt "$b" ] && pass K05 "pull 接着取（比取消时多了）" || fail K05 "pull 接着取" "$b KB → $c KB"
has K05 "打出进度" "$log" "Downloading qwen4-4bit"
has K06 "Ctrl-C：说取到的留着、再跑接着取" "$log" "What was downloaded is kept"
ok K06 "停下来了：没有留下 pull 和 curl 进程" eval "! pgrep -f '$S' >/dev/null && ! pgrep -f 'luoke-engine pull' >/dev/null"
ok K06 "模型目录里还是没有它" test ! -e "$M/$ID"
# 窗口里看得到命令行取的进度；收尾：把取了一半的删掉
close_settings; open_settings; tab 1; shot K07-after-pull; sees K07 "窗口里那一行还是取了一半的样子" "%"
rm -rf "$S"; rmdir "$M/.downloads" 2>/dev/null
finish

#!/bin/zsh
# 第 8 章：加载、卸载、对话、生成中的界面、图钉自动加载、命令行的 run（占 GPU）。80-gpu.sh <根目录>
# 机器是共用的：先照那台机器的办法排到 GPU 再跑。要 fixtures.sh 搭的全部模型（两个 0.8B、一个 9B、一个 Qwen4）。
ROOT=${1:?根目录}; CHAPTER=80-gpu; source ${0:A:h}/lib.sh
S=Qwen3.5-0.8B-4bit; O=Own-0.8B; N=Qwen3.5-9B-4bit; Q=Qwen4-35B-A3B-oQ3e-mtp
ensure || exit 2
# 从干净的样子开始：什么都没加载，没有记着的模型，「常规」页的三个开关开着
for id in $(loaded); do unload $id; done; sleep 4
for id in $(remembered | tr -d '[]" \n' | tr ',' '\n'); do mbtn $id 3; done
tab 0; shot _g 0.3
[ "$(pref confirm_quit)" = false ] && toggle 生成中退出先确认 "Confirm Quit While Generating"
[ "$(pref show_speed)" = false ] && toggle 图标旁显示速度 "Show Speed in Menu Bar"
[ "$(pref autoload_models)" = false ] && toggle 启动时加载模型 "Load Models at Launch"
[ -z "$(loaded)" ] && [ "$(remembered)" = "[]" ] || { fail J00 "开始前什么都没加载、没有记着的模型" "$(loaded) $(remembered)"; finish; exit 1; }

# ---- 在「模型」页加载 ----
mbtn $S 2 now; snap J01-loading
saw J01 "按加载：那一行马上写着加载中" 加载中
until_ok 60 is_loaded $S && pass J01 "$S 加载上了" || fail J01 "$S 加载上了" "$(loaded)"
sleep 4; shot J01-loaded; sees_not J01 "加载完，「加载中」没了" 加载中
has J01 "应用记下了它（tray.json 的 models）：下次起来自己加载" "$(remembered)" "\"$S\""
look J01 "加载着的那一行排到最前面：圆点亮着（珊瑚红），图钉点着，加载按钮变成卸载" J01-loaded
sleep 3; m="$(menu)"
has J02 "菜单「模型」里它打了勾" "$m" "1	$S"
hasnt J02 "不再写未加载" "$m" "$S　未加载"
has J02 "它下面有「卸载」" "$m" "2	卸载"
a="$(ask $S '用一句话介绍东京。' 60)"
[ -n "$a" ] && pass J03 "问一句，有回答：${a:0:40}" || fail J03 "问一句，有回答"
sleep 6; m="$(menu)"
hasnt J04 "菜单「请求」里有这一条了" "$m" "还没有请求"
has J04 "「详情」里近 5 分钟是 1 条请求" "$m" "近 5 分钟　1 条请求"
tab 4; shot J04-diagnostics; look J04 "「诊断」页：请求是 1，首字有秒数，曲线上有一个鼓包" J04-diagnostics
tab 3; shot J04-memory; look J04 "「内存」页：页头不再是 0.0 GB" J04-memory

# ---- 在菜单里再加载两个，三个同时加载着 ----
press_menu "^$N　" >/dev/null
has J05 "在菜单里按一个没加载的：马上写着加载中" "$(menu)" "$N　加载中"
until_ok 120 is_loaded $N && is_loaded $S && pass J05 "两个模型同时加载着" || fail J05 "两个模型同时加载着" "$(loaded)"
a="$(ask $N '1+1 等于几？' 30)"; b="$(ask $S '1+2 等于几？' 30)"
[ -n "$a" ] && [ -n "$b" ] && pass J05 "两个都答得了" || fail J05 "两个都答得了" "「$a」「$b」"
has J05 "在菜单里加载的也记下了" "$(remembered)" "\"$N\""
sleep 3; press_menu "^$O　" >/dev/null; until_ok 60 is_loaded $O && pass J05 "再加载一个自己目录里的：三个同时加载着" || fail J05 "三个同时加载着" "$(loaded)"
tab 1; sleep 4; shot J05-three-loaded
look J05 "三行都排在前面、圆点和图钉都亮着；自己目录里的 $O 加载着时只有图钉和卸载，没有废纸篓" J05-three-loaded

# ---- 卸载：页面上一个，菜单里两个 ----
mbtn $S 2 now; snap J06-unloading
saw J06 "按卸载：那一行马上写着卸载中" 卸载中
until_ok 30 eval "! is_loaded $S" && pass J06 "$S 卸掉了" || fail J06 "$S 卸掉了"
is_loaded $O && is_loaded $N && pass J06 "另外两个还加载着" || fail J06 "另外两个还加载着" "$(loaded)"
sleep 3; hasnt J06 "卸载的不再记着" "$(remembered)" "\"$S\""
press_menu "=卸载" >/dev/null
until_ok 30 eval '[ $(loaded | wc -l) -eq 1 ]' && pass J07 "在菜单里按「卸载」：卸掉一个，另一个还在" || fail J07 "在菜单里按「卸载」" "$(loaded)"
sleep 3; press_menu "=卸载" >/dev/null
until_ok 30 eval '[ -z "$(loaded)" ]' && pass J07 "再按一次：都卸掉了" || fail J07 "再按一次：都卸掉了" "$(loaded)"
sleep 6; m="$(menu)"; has J07 "菜单里它们回到未加载" "$m" "$O　未加载"; has J07 "菜单里它们回到未加载" "$m" "$N　未加载"
eq J07 "记着的模型空了" "$(remembered)" "[]"

# ---- Qwen4：常驻专家有上限时，其余的放在文件里 ----
gb=$(pref engine.qwen4_experts_gb)
mbtn $Q 2
until_ok 240 is_loaded $Q && pass J08 "别处找到的 Qwen4 加载上了" || fail J08 "别处找到的 Qwen4 加载上了" "$(tail -3 "$B/logs/engine.log")"
a="$(ask $Q '用一句话介绍京都。' 60)"; [ -n "$a" ] && pass J08 "按目录名问，有回答：${a:0:40}" || fail J08 "按目录名问，有回答"
a="$(ask qwen4-3bit '1+1 等于几？' 30)"; [ -n "$a" ] && pass J08 "按清单上的短名 qwen4-3bit 问，有回答" || fail J08 "按短名问，有回答"
if [ -n "$gb" ] && [ "$gb" != 0 ]; then
  ok J09 "常驻专家设了 $gb GB：experts/$Q 下有专家文件" eval "[ \$(du -sk '$B/experts/$Q' | cut -f1) -gt 1000000 ]"
  rss=$(( $(ps -o rss= -p $(serve_pid)) / 1048576 ))
  [ $rss -le $((gb + 6)) ] && pass J09 "引擎进程常驻内存 $rss GB，没把全部专家读进来" || fail J09 "引擎进程常驻内存" "$rss GB，上限设的是 $gb GB"
fi
sleep 3; mbtn $Q 2; until_ok 60 eval "! is_loaded $Q" && pass J09 "Qwen4 卸掉了" || fail J09 "Qwen4 卸掉了"

# ---- 生成中：图标旁的速度、状态行、退出和重启先问 ----
sleep 3; mbtn $N 2; until_ok 120 is_loaded $N && pass J10 "$N 加载上了" || fail J10 "$N 加载上了" "$(loaded)"
close_settings
long $N; until_ok 20 busy && pass J10 "有请求在生成：菜单的状态行写着生成中" || fail J10 "菜单的状态行写着生成中" "$(menu | head -1)"
sleep 3; t="$($BIN/ax title $(app_pid))"
[[ "$t" == *[0-9]* ]] && pass J10 "图标旁写着速度（$t）" || fail J10 "图标旁写着速度" "是「$t」"
has J10 "状态行带 token/s" "$(menu | head -1)" "token/s"
press_menu "=退出螺壳引擎" >/dev/null 2>&1 &
alert J11-quit-asks && pass J11 "生成中按退出：先弹出确认框" || fail J11 "生成中按退出：先弹出确认框"
sees J11 "确认框问仍要退出" "有请求正在生成，仍要退出"
tap 取消 1 exact; sleep 1
kill -0 $(app_pid) 2>/dev/null && busy && pass J11 "按取消：应用还在，请求还在生成" || fail J11 "按取消：应用还在，请求还在生成"
open_settings; tab 2; sp=$(serve_pid); busy || fail J12 "按重启之前请求还在生成" "$(menu | head -1)"; hbtn 1
alert J12-restart-asks && pass J12 "生成中按重启引擎：先弹出确认框" || fail J12 "生成中按重启引擎：先弹出确认框"
sees J12 "确认框问仍要重启引擎" "有请求正在生成，仍要重启引擎"
tap 取消 1 exact; sleep 1
eq J12 "按取消：引擎没重启" "$(serve_pid)" "$sp"
busy && pass J12 "请求还在生成" || fail J12 "请求还在生成"
# 确认框的另一条路：按「重启」。引擎换一个子进程，正在生成的断了；记着的模型自己再加载上，后面的请求接着生成
pid=$(app_pid); hbtn 1
alert J24-restart-confirm && tap 重启 1 exact || fail J24 "生成中按重启引擎：弹出确认框"
until_ok 30 eval '[ -n "$(serve_pid)" ] && [ "$(serve_pid)" != "'$sp'" ]' && pass J24 "确认框里按「重启」：引擎换了一个子进程" || fail J24 "确认框里按「重启」：引擎换了一个子进程" "还是 $sp"
kill -0 $sp 2>/dev/null && fail J24 "原来的子进程退了" "pid $sp 还在" || pass J24 "原来的子进程退了"
kill -0 $pid 2>/dev/null && pass J24 "应用还在" || fail J24 "应用还在"
until_ok 120 is_loaded $N && pass J24 "重启以后记着的模型自己加载上" || fail J24 "重启以后记着的模型自己加载上" "$(loaded) $(remembered)"
until_ok 60 busy && pass J24 "后面的请求接着生成" || fail J24 "后面的请求接着生成" "$(menu | head -1)"
# 按「退出」：应用和引擎都退了，加载着的模型还记着，再起来自己加载
close_settings; pid=$(app_pid); sp=$(serve_pid); P=$(port_now)
press_menu "=退出螺壳引擎" >/dev/null 2>&1 &
alert J25-quit-confirm && tap 退出 1 exact || fail J25 "生成中按退出：弹出确认框"
until_ok 15 eval "! kill -0 $pid 2>/dev/null" && pass J25 "确认框里按「退出」：应用退了" || fail J25 "确认框里按「退出」：应用退了"
until_ok 15 eval "! kill -0 $sp 2>/dev/null" && pass J25 "引擎子进程也退了" || fail J25 "引擎子进程也退了" "pid $sp 还在"
eq J25 "端口不再答话" "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P/v1/status)" 000
has J25 "生成中退出的，加载着的模型还记着" "$(remembered)" "\"$N\""
start_app; until_ok 120 is_loaded $N && pass J25 "再起来：它自己加载上" || fail J25 "再起来：它自己加载上" "$(loaded)"
until_ok 60 busy || fail J13 "再起来以后请求接着生成" "$(menu | head -1)"
open_settings
# 关掉「退出先确认」「图标旁显示速度」：图标旁没有数，生成中直接退
tab 0; shot _g 0.3; toggle 生成中退出先确认 "Confirm Quit While Generating"; toggle 图标旁显示速度 "Show Speed in Menu Bar"
eq J13 "两个开关关掉" "$(pref confirm_quit)$(pref show_speed)" falsefalse
sleep 2
if busy; then
  t="$($BIN/ax title $(app_pid))"; [[ "$t" != *[0-9]* ]] && pass J13 "关掉图标旁显示速度：生成中图标旁也没有数" || fail J13 "关掉图标旁显示速度" "还写着「$t」"
  close_settings; pid=$(app_pid); press_menu "=退出螺壳引擎" >/dev/null 2>&1
  until_ok 15 eval "! kill -0 $pid 2>/dev/null" && pass J13 "退出先确认关着：生成中按退出直接退了" || fail J13 "生成中按退出直接退了"
else
  fail J13 "回答在验完之前就结束了：换一个更长的提问再跑" "$(menu | head -1)"; close_settings; quit_app
fi
stop_long

# ---- 再起来：记着的模型自己加载；图钉；「启动时加载模型」----
start_app; until_ok 120 is_loaded $N && pass J14 "在应用里加载过、没卸载的模型：应用再起来时自己加载" || fail J14 "应用再起来时自己加载" "$(loaded) $(remembered)"
open_settings; tab 0; shot _g 0.3; toggle 生成中退出先确认 "Confirm Quit While Generating"; toggle 图标旁显示速度 "Show Speed in Menu Bar"
eq J14 "两个开关开回来" "$(pref confirm_quit)$(pref show_speed)" truetrue
mbtn $N 2; until_ok 30 eval "! is_loaded $N"; sleep 3
eq J14 "卸载以后记着的模型空了" "$(remembered)" "[]"
mbtn $S 3; has J15 "只点图钉、不加载：记下了" "$(remembered)" "\"$S\""
close_settings; quit_app
start_app; until_ok 60 is_loaded $S && pass J15 "点了图钉的模型：应用起来时自己加载" || fail J15 "点了图钉的模型：应用起来时自己加载" "$(loaded)"
open_settings; tab 1; sleep 3; shot J15-pinned-loaded; look J15 "$S 那一行排在最前面、图钉点着、圆点亮着" J15-pinned-loaded
tab 0; shot _g 0.3; toggle 启动时加载模型 "Load Models at Launch"; close_settings; quit_app
start_app; sleep 8; is_loaded $S && fail J16 "关掉启动时加载模型：起来时不加载" "加载了" || pass J16 "关掉启动时加载模型：起来时不加载"
has J16 "图钉还记着" "$(remembered)" "\"$S\""
open_settings; tab 0; shot _g 0.3; toggle 启动时加载模型 "Load Models at Launch"
mbtn $S 3
eq J16 "改回去：图钉拿掉、启动时加载开着" "$(remembered)$(pref autoload_models)" "[]true"

# ---- 命令行的 run：应用开着时用应用里的引擎 ----
r="$(engine run $S '用一句话介绍大阪。' --max-tokens 40 2>$RUN/run.err </dev/null)"; eq J17 "run <模型> <提示词>：退出码 0" $? 0
[ -n "$r" ] && pass J17 "标准输出是回答：${r:0:40}" || fail J17 "标准输出是回答"
has J17 "说在运行着的引擎里加载" "$(cat $RUN/run.err)" "Loading $S in the running engine..."
is_loaded $S && pass J17 "模型留在应用的引擎里" || fail J17 "模型留在应用的引擎里"
r="$(engine run $S '1+1 等于几？' --max-tokens 20 2>$RUN/run.err </dev/null)"
hasnt J18 "再跑一次：已经加载着，不再说 Loading" "$(cat $RUN/run.err)" "Loading"
r="$(print '用一句话介绍名古屋。' | engine run $S --max-tokens 40 2>/dev/null)"
[ -n "$r" ] && pass J19 "提示词从管道来：有回答" || fail J19 "提示词从管道来：有回答"
r="$(print -n '' | engine run $S 2>&1)"; eq J19 "管道里是空的：退出码 1" $? 1
has J19 "说提示词是空的" "$r" "the prompt is empty"
r="$(engine run $S '9 乘 9 等于几？' --thinking --max-tokens 400 2>/dev/null </dev/null)"; eq J20 "run --thinking：退出码 0" $? 0
[ -n "$r" ] && pass J20 "有输出" || fail J20 "有输出"
# 不带提示词、在终端里：一问一答地聊，/bye 结束（用 9B：0.8B 记不住上一句说的）
expect -c "
  set timeout 90
  spawn env HOME=$H $ENGINE run $N --max-tokens 60
  expect \">>> \"; send \"我叫小林。\r\"
  expect \">>> \"; send \"我叫什么？\r\"
  expect \">>> \"; send \"/bye\r\"
  expect eof
" > $RUN/chat.log 2>&1
c="$(tr -d '\r' < $RUN/chat.log)"
has J21 "聊天：先说怎么用" "$c" "Type a message and press Return. /bye or Ctrl-D ends the chat."
eq J21 "三次提示符（两问一个 /bye）" "$(print -r -- "$c" | grep -c '^>>> ')" 3
has J21 "记得上一句说的（第二问答出小林）" "$(print -r -- "$c" | sed -n '/我叫什么/,$p' | sed 1d)" 小林

# ---- 应用没开着：run 自己加载 ----
sleep 3; close_settings; quit_app || fail J22 "应用退了" "pid $(app_pid) 还在"
r="$(engine run $S '用一句话介绍福冈。' --max-tokens 40 2>$RUN/run.err </dev/null)"; eq J22 "没有引擎在跑：run 自己加载，退出码 0" $? 0
[ -n "$r" ] && pass J22 "有回答：${r:0:40}" || fail J22 "有回答"
has J22 "说 Loading" "$(cat $RUN/run.err)" "Loading $S..."
has J22 "说加载用了几秒、怎么让模型留着" "$(cat $RUN/run.err)" "Keep \`luoke-engine serve\` running"
r="$(engine run qwen4-3bit '1+1 等于几？' --max-tokens 20 2>/dev/null </dev/null)"; [ -n "$r" ] && pass J23 "run 用清单上的短名（权重在别处）：有回答" || fail J23 "run 用清单上的短名：有回答"
start_app
finish

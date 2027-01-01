# 各章脚本共用的函数。用法：`ROOT=<根目录>; CHAPTER=<这一章的名字>; source lib.sh`。在图形会话里跑（经 gui.sh）。
# 每一项验收打一行：`PASS|FAIL|LOOK|SKIP <编号> <说明> [实际看到的]`，同时记进 run/results/<章>.txt。
#   PASS、FAIL 是机器判的；LOOK 是留了截图、要人（会话）看图核对长相的；SKIP 是这一次没法验（写着为什么），不算过。

ROOT=${ROOT:A}
BIN=$ROOT/bin; RUN=$ROOT/run; SHOTS=$RUN/shots
H=$ROOT/home                                   # 假的家目录（fixtures.sh 搭的）
B="$H/Library/Application Support/LuokeEngine"   # 引擎的目录（契约里的 B）
ENGINE=$ROOT/out/LuokeEngine.app/Contents/MacOS/luoke-engine
RESULT=$RUN/results/${CHAPTER:-misc}.txt
mkdir -p $SHOTS $RUN/results; : > $RESULT
# 这一次验的是什么、在什么机器上：记在 run/results/_record.txt，和各章的结果一起拿回去。
# 提交号取 <根>/commit（搭的时候写的）；机器只记芯片、内存、系统版本，不记名字
{
  print -r -- "时间	$(date '+%Y-%m-%d %H:%M %Z')"
  print -r -- "提交	$(cat $ROOT/commit 2>/dev/null || print 没记)"
  print -r -- "版本	$($ENGINE --version 2>/dev/null)"
  print -r -- "可执行文件的 SHA-256	$(shasum -a 256 $ENGINE 2>/dev/null | cut -d' ' -f1)"
  print -r -- "芯片	$(sysctl -n machdep.cpu.brand_string)"
  print -r -- "内存	$(( $(sysctl -n hw.memsize) >> 30 )) GB"
  print -r -- "系统	macOS $(sw_vers -productVersion)（$(sw_vers -buildVersion)）"
} > $RUN/results/_record.txt

# 带着假的家目录跑引擎的命令行
engine() { HOME=$H $ENGINE "$@"; }

note() { print -r -- "$1	$2	$3	${4:-}" | tee -a $RESULT; }
pass() { note PASS "$1" "$2"; }
fail() { note FAIL "$1" "$2" "${3:-}"; }
look() { note LOOK "$1" "$2" "${3:-}"; }
skip() { note SKIP "$1" "$2" "${3:-}"; }
# eq <编号> <说明> <实际> <应该>
eq() { [ "$3" = "$4" ] && pass "$1" "$2" || fail "$1" "$2" "是「$3」，应该是「$4」"; }
# has <编号> <说明> <一段字> <里面应该有的>
has() { [[ "$3" == *"$4"* ]] && pass "$1" "$2" || fail "$1" "$2" "没有「$4」：${3:0:300}"; }
# hasnt <编号> <说明> <一段字> <里面不该有的>
hasnt() { [[ "$3" != *"$4"* ]] && pass "$1" "$2" || fail "$1" "$2" "不该有「$4」"; }
# ok <编号> <说明> <命令…>：命令成功就算过
ok() { local id=$1 what=$2; shift 2; "$@" >/dev/null 2>&1 && pass "$id" "$what" || fail "$id" "$what" "命令没成：$*"; }
# 等到命令成功，最多 <秒>。until <秒> <命令…>
until_ok() { local t=$1; shift; local i; for i in $(seq $((t*2))); do "$@" >/dev/null 2>&1 && return 0; sleep 0.5; done; return 1; }

# ---- 设置文件、进程、HTTP ----
# tray.json 里的一项（没有是空的）：pref engine.port
pref() { plutil -extract "$1" raw -o - "$B/tray.json" 2>/dev/null; }
app_pid() { cat $RUN/app.pid 2>/dev/null; }
# 应用起的那个 serve 子进程：pid、整条命令行
serve_pid() { ps -axo pid=,ppid=,command= | awk -v p=$(app_pid) '$2==p && / serve /{print $1; exit}'; }
serve_args() { ps -axo ppid=,command= | awk -v p=$(app_pid) '$1==p && / serve /{$1=""; print; exit}'; }
port_now() { local a="$(serve_args)"; a=${a##*--port }; print ${a%% *}; }
key() { engine key; }
# 验收起的进程里还在跑的，一行一个（pid 和命令行）：这个包的可执行文件起的（应用、引擎子进程、pull、run），
# 和命令行里带着假家目录的（下载用的 curl）。只看，不停。none_ours：一个都没有
ours() { local all="$(ps -axo pid=,command=)"; print -r -- "$all" | awk -v a="$ROOT/out/" -v h="$H/" 'index($0, a) || index($0, h)'; }
none_ours() { [ -z "$(ours)" ]; }
# GET /v1/status（引擎没答是空的）
status() { curl -s -m 5 -H "Authorization: Bearer $(key)" "http://127.0.0.1:${1:-$(port_now)}/v1/status"; }
# 现在加载着的模型，一行一个
loaded() { status | plutil -extract models json -o - - 2>/dev/null | tr '{' '\n' | sed -n 's/.*"id":"\([^"]*\)".*/\1/p'; }
is_loaded() { loaded | grep -qx "$1"; }
# 问一句，打出答的字。ask <模型> <问题> [最多几个 token]
ask() {
  curl -s -m 180 -H "Authorization: Bearer $(key)" -H "Content-Type: application/json" "http://127.0.0.1:$(port_now)/v1/chat/completions" \
    -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}],\"max_tokens\":${3:-60},\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
    | plutil -extract choices.0.message.content raw -o - - 2>/dev/null
}

# 卸掉一个模型（直接问引擎，不经应用：应用记着的模型不变）
unload() { curl -s -m 120 -o /dev/null -X POST -H "Authorization: Bearer $(key)" "http://127.0.0.1:$(port_now)/v1/models/$1/unload"; }
# 应用记着的模型（tray.json 的 models）：在应用里加载过还没卸载的、点了图钉的，下次起来自己加载。没有是 []
remembered() { plutil -extract models json -o - "$B/tray.json" 2>/dev/null || print '[]'; }

# ---- 起、停应用 ----
start_app() {
  local old=$(app_pid); [ -n "$old" ] && kill -0 $old 2>/dev/null && { print "上一个应用（pid $old）还开着：先退掉它"; return 1; }
  HOME=${1:-$H} nohup $ENGINE > $RUN/app.log 2>&1 &
  echo $! > $RUN/app.pid
  until_ok 30 serve_pid && until_ok 30 eval '[ -n "$(status)" ]'
}
# 照访达里双击的那条路起：经 LaunchServices（open），不是直接跑包里的可执行文件。假的家目录用 open --env 带进去
# （双击带不了环境变量，所以真的双击、真的家目录不在这里验）。pid 照「父进程是 launchd、命令行就是那个可执行文件」找
launch_app() {
  local old=$(app_pid); [ -n "$old" ] && kill -0 $old 2>/dev/null && { print "上一个应用（pid $old）还开着：先退掉它"; return 1; }
  rm -f $RUN/app.pid
  open -g -n --env HOME=${1:-$H} $ROOT/out/LuokeEngine.app || return 1
  until_ok 15 eval '[ -n "$(ls_pid)" ]' || return 1
  ls_pid > $RUN/app.pid
  until_ok 30 serve_pid && until_ok 30 eval '[ -n "$(status)" ]'
}
ls_pid() { ps -axo pid=,ppid=,command= | awk -v e="$ENGINE" '$2==1 && $3==e && NF==3{print $1; exit}'; }
# 从菜单退出。应用每秒问一次引擎：刚答完一条请求的那一秒里它还当是在生成，退出会先问一句。
# 弹了确认框就按框里的「退出」（不按掉应用就一直停在那儿），并说一声。
quit_app() {
  local pid=$(app_pid) i word="=$(menu_word 退出螺壳引擎 'Quit Luoke Engine')"; [ -n "$pid" ] && kill -0 $pid 2>/dev/null || return 0
  $BIN/ax press $pid "$word" >/dev/null 2>&1 &
  for i in $(seq 40); do
    kill -0 $pid 2>/dev/null || return 0
    if WINLAYER=8 win; then
      print "退出时弹了确认框（应用认为有请求在生成）：按了「退出」"
      WINLAYER=8 shot _quit 0.3; tap "$(menu_word 退出 Quit)" 1 exact
    elif [ $((i % 6)) -eq 0 ]; then
      $BIN/ax press $pid "$word" >/dev/null 2>&1 &   # 应用刚起来的头几秒菜单还没画好，头一下可能没按到：再按
    fi
    sleep 0.5
  done
  return 1
}

# ---- 菜单（辅助功能接口，不用打开菜单）----
menu() { $BIN/ax menu $(app_pid); }
press_menu() { $BIN/ax press $(app_pid) "$@"; }
# 现在的界面语言下该用的那个词：menu_word <中文> <英文>
menu_word() { [ "$(shown_lang)" = en ] && print -r -- "$2" || print -r -- "$1"; }

# ---- 设置窗口：截图、认字、按名字找、点 ----
# 窗口现在的位置和大小：设 WX WY WW WH；没开着返回 1
# 应用自己弹的确认框在第 8 层：`WINLAYER=8 win`、`WINLAYER=8 shot <名字>` 找的、截的是它
win() {
  local line="$($BIN/clk windows LuokeEngine | awk -v l=" layer ${WINLAYER:-0} " 'index($0, l){print; exit}')"
  [ -n "$line" ] || return 1
  WX=$(print -r -- $line | sed 's/.* x \([0-9]*\) y .*/\1/'); WY=$(print -r -- $line | sed 's/.* y \([0-9]*\) w .*/\1/')
  WW=$(print -r -- $line | sed 's/.* w \([0-9]*\) h .*/\1/'); WH=$(print -r -- $line | sed 's/.* h \([0-9]*\)$/\1/')
}
# 应用刚起来的头几秒菜单还没画好，按不到就再按
open_settings() {
  local i; win && return 0
  for i in 1 2 3 4 5 6; do
    press_menu "=$(menu_word 设置… Settings…)" >/dev/null 2>&1; until_ok 3 win && { sleep 0.6; return 0; }
  done
  print "设置窗口没打开"; return 1
}
close_settings() { win || return 0; front; $BIN/clk click $((WX+19)) $((WY+16)); sleep 0.6; }
# 让设置窗口在最前面（点它的标题栏），鼠标停在不出提示条的地方
front() { win || return 1; $BIN/clk click $((WX+WW/2)) $((WY+14)); sleep 0.3; }
# shot <名字>：截设置窗口，认出里面的字。图在 run/shots/<名字>.png，字在 .txt（x y 宽 高 字，屏幕坐标）
shot() {
  win || { print "设置窗口没开着"; return 1; }
  $BIN/clk move $((WX+WW/2)) $((WY+14)); sleep ${2:-0.9}
  win; screencapture -x -R $WX,$WY,$WW,$WH -t png $SHOTS/$1.png
  $BIN/see $SHOTS/$1.png $WX $WY > $SHOTS/$1.txt; LAST=$1
}
# 认字会把 o 和 0、l 和 1 认混，空格和圆点也不稳：比的时候都抹平
flat() { print -r -- "$1" | sed 's/．//g; s/・//g; s/…//g' | tr -d ' •·.' | tr 'A-Z' 'a-z' | tr '0l' 'o1' | sed 's/緩/缓/g; s/坂存/缓存/g; s/內/内/g; s/肉存/内存/g; s/楧/模/g; s/：/:/g; s/^dm1x$/om1x/'; }
# 上一张截图里的全部字（抹平以后连成一行）
words() { flat "$(cut -f5 $SHOTS/${1:-$LAST}.txt | tr '\n' ' ')"; }
# sees <编号> <说明> <字>：上一张截图里有这些字
# 认字偶尔会漏、会认花：没认出时等一秒重截一张再认一次
sees() {
  [[ "$(words)" == *"$(flat "$3")"* ]] && { pass "$1" "$2"; return; }
  sleep 1; shot $LAST 0.3
  [[ "$(words)" == *"$(flat "$3")"* ]] && pass "$1" "$2" || fail "$1" "$2" "截图 $LAST 里没认出「$3」"
}
# saw：和 sees 一样，但不重截（给 snap 截的那一下用）
saw() { [[ "$(words)" == *"$(flat "$3")"* ]] && pass "$1" "$2" || fail "$1" "$2" "截图 $LAST 里没认出「$3」"; }
sees_not() { [[ "$(words)" != *"$(flat "$3")"* ]] && pass "$1" "$2" || fail "$1" "$2" "截图 $LAST 里不该有「$3」"; }
# at <字> [第几个，从 1 数] [exact]：上一张截图里这行字的中心，打出 "x y"；没有返回 1。
# 带 exact 时整行抹平后要和 <字> 一样（开头多认出的圆点不算），不带是包含。
at() {
  local want="$(flat "$1")" n=${2:-1} exact=${3:-} seen=0 x y w h text f
  while IFS=$'\t' read -r x y w h text; do
    f="$(flat "$text")"
    if { [ -n "$exact" ] && [ "$f" = "$want" ]; } || { [ -z "$exact" ] && [[ "$f" == *"$want"* ]]; }; then
      seen=$((seen+1)); [ $seen -eq $n ] && { print $((x+w/2)) $((y+h/2)); return 0; }
    fi
  done < $SHOTS/$LAST.txt
  return 1
}
# 点上一张截图里的一行字。tap <字> [第几个]
tap() { local p; p=($(at "$@")) || { print "没找到「$1」"; return 1; }; $BIN/clk click $p[1] $p[2]; sleep 0.5; }
# 切到一页：tab <第几页>，0 常规、1 模型、2 服务、3 内存、4 诊断、5 关于。中文的六个一样宽，英文的跟着字宽
tab() {
  front || return 1
  local en=(136 192 248 304 370 436) x=$((146+56*$1)); [ "$(shown_lang)" = en ] && x=$en[$(($1+1))]
  $BIN/clk click $((WX+x)) $((WY+55)); sleep 0.8
}
# 界面现在是哪种语言：tray.json 里记的；记的是跟随系统（或者没记）就看系统的第一语言
shown_lang() {
  case "$(pref language)" in
    en) print en ;; zh) print zh ;;
    *) [[ "$(defaults read -g AppleLanguages 2>/dev/null | sed -n 2p)" == *zh* ]] && print zh || print en ;;
  esac
}
# 一行最右边数过来第几个按钮（每个按钮宽 47 点）：1 是最后一个。rbtn <行的 y> <第几个>
# 第三个参数给 now：按完不等，紧接着用 snap 截「按了马上有反应」的那一下
rbtn() { win; $BIN/clk click $((WX+WW-59-47*($2-1))) $1; [ -n "${3:-}" ] || sleep 0.5; }
# snap <名字>：马上截设置窗口（不挪鼠标、不等），再认字
snap() { screencapture -x -R $WX,$WY,$WW,$WH -t png $SHOTS/$1.png; $BIN/see $SHOTS/$1.png $WX $WY > $SHOTS/$1.txt; LAST=$1; }
# 模型那一行的 y：row <模型名> [第几个]
row() { local p; p=($(at "$1" ${2:-1} exact)) || return 1; print $p[2]; }
# 按「模型」页一个模型那一行从右数第几个按钮。加载着的排到前面，行的位置会变：每次先重截一张再找。
# 没加载的：1 放大镜或废纸篓、2 加载、3 图钉；加载着的别处的模型一样（2 是卸载）；加载着的自己的模型没有废纸篓：1 卸载、2 图钉
mbtn() { tab 1; shot _m 0.5; local y; y=$(row $1) || { print "「模型」页没有 $1 这一行"; return 1; }; rbtn $y $2 ${3:-}; }
# 上一张截图里有没有整行是 <字> 的；几行是
has_row() { row "$1" >/dev/null; }
rows() { local n=0 t; cut -f5 $SHOTS/$LAST.txt | while read -r t; do [ "$(flat "$t")" = "$(flat "$1")" ] && n=$((n+1)); done; print $n; }
# 一行右边的开关（按行名找）。toggle <行名的中文> <英文>
toggle() { local p; p=($(at "$(menu_word "$1" "$2")")) || return 1; win; $BIN/clk click $((WX+WW-66)) $p[2]; sleep 0.6; }
# 页头右边的按钮，从右数第几个（模型页只有文件夹；服务页 1 是重启、2 是复制地址；内存页改了没用上时有重启）
hbtn() { win; $BIN/clk click $((WX+WW-47-47*(${1:-1}-1))) $((WY+157)); sleep 0.6; }
# 往一行右边的输入框里填字、回车。fill <行的 y> <字>
# 双击选中框里原来的那个数再打：这个应用没有「编辑」菜单，⌘A 在框里不管用
fill() { win; $BIN/clk dclick $((WX+WW-60)) $1; sleep 0.4; $BIN/clk type "$2"; $BIN/clk key 36; sleep 0.8; }
# 没开着就起应用、打开设置窗口
ensure() { kill -0 $(app_pid 2>/dev/null) 2>/dev/null || start_app || { print "应用没起来"; return 1; }; open_settings; }
# 按页头的重启引擎，等新的 serve 子进程答话
restart_engine() {
  local old=$(serve_pid); hbtn 1
  until_ok 30 eval '[ -n "$(serve_pid)" ] && [ "$(serve_pid)" != "'$old'" ]' && until_ok 30 eval '[ -n "$(status)" ]'
}
# 滑块滑到第几档（从 0 数）。slide <行名中文> <英文> <第几档> <一共几档>
slide() {
  local p; p=($(at "$(menu_word "$1" "$2")")) || return 1; win
  $BIN/clk click $((WX+373+150*$3/($4-1))) $p[2]; sleep 0.6
}
# 访达现在最前面那个窗口的标题；关掉它（点它的关闭按钮），把设置窗口叫回来
finder_title() { $BIN/clk windows Finder | awk '/ layer 0 /{print; exit}' | sed 's/.* name \(.*\) x [0-9]* y .*/\1/'; }
finder_close() {
  local line="$($BIN/clk windows Finder | awk '/ layer 0 /{print; exit}')"; [ -n "$line" ] || return 0
  local x=$(print -r -- $line | sed 's/.* x \([0-9]*\) y .*/\1/') y=$(print -r -- $line | sed 's/.* y \([0-9]*\) w .*/\1/')
  $BIN/clk click $((x+26)) $((y+26)); sleep 0.6; open_settings
}
# 把刚进废纸篓的那个模型拿回模型目录：各章跑完留下的模型和开始时一样，登录用户的废纸篓里不留东西。
# untrash <名字>；废纸篓里没有返回 1
untrash() {
  local got=(~/.Trash/$1*(Nom)); [ ${#got} -gt 0 ] || return 1
  rm -rf "$B/models/$1"; mv $got[1] "$B/models/$1"
}
# ---- 生成中 ----
# 让引擎一直有请求在生成，到 stop_long 为止：两路各自一条接一条地问（一条答完到下一条之间有空当，两路错开就盖住了）。
# long <模型>
long() {
  local i; touch $RUN/gen.on
  for i in 1 2; do
    ( while [ -e $RUN/gen.on ]; do
        curl -sf -m 300 -o /dev/null -H "Authorization: Bearer $(key)" -H "Content-Type: application/json" "http://127.0.0.1:$(port_now)/v1/chat/completions" \
          -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"写一篇两千字的文章，讲日本四季的风物，分春夏秋冬四节。\"}],\"max_tokens\":1500,\"chat_template_kwargs\":{\"enable_thinking\":false}}" || sleep 1
      done ) &
    sleep 2
  done
}
stop_long() { rm -f $RUN/gen.on; }
# 菜单的状态行是不是「生成中」
busy() { menu | grep -q "$(menu_word 生成中 Generating)"; }
# 应用自己弹的确认框：等它出来、截图认字（之后可以 tap 里面的按钮）。它开着时应用别的都不动：验完一定要按掉。
alert() { WINLAYER=8 until_ok ${2:-8} win || return 1; sleep 0.5; WINLAYER=8 shot $1 0.3; }
# 收尾：这一章有没有不过的
# 一章的最后：引擎和应用的日志抄一份到结果旁边（_engine.log、_app.log），打出这一章几过几不过
finish() { cp "$B/logs/engine.log" $RUN/results/_engine.log 2>/dev/null; cp $RUN/app.log $RUN/results/_app.log 2>/dev/null; local bad=$(grep -c "^FAIL" $RESULT) not=$(grep -c "^SKIP" $RESULT); print -r -- "---- $CHAPTER：$(grep -c '^PASS' $RESULT) 过，$bad 不过，$(grep -c '^LOOK' $RESULT) 要看图$([ $not -gt 0 ] && print "，$not 没验")"; [ $bad -eq 0 ] && [ $not -eq 0 ]; }

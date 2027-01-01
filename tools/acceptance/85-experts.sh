#!/bin/zsh
# 第 8.5 章：常驻专家这条链从头走到尾（占 GPU）。85-experts.sh <根目录>
# 滑块 → tray.json → 重启引擎 → 引擎带的参数 → Qwen4 自己再加载 → 引擎实际占的内存，连着换三档：2 GB、8 GB、全部。
# 60-memory 验的是滑块记下什么、重启带什么参数；这一章验的是这些参数到了加载着的模型上真的管用。
# 每一档读两路：引擎自己报的占用，和内核给引擎进程记的内存映射表（映射着多少专家文件），后一路不经过引擎。
# 机器是共用的：先照那台机器的办法排到 GPU 再跑。跑完把滑块放回开始时的那一档。
ROOT=${1:?根目录}; CHAPTER=85-experts; source ${0:A:h}/lib.sh
Q=Qwen4-35B-A3B-oQ3e-mtp; G=1073741824
ensure || exit 2
flag() { [[ " $(serve_args) " == *" $1 "* ]]; }
# 引擎自己报的现在占着的内存（/v1/status 的 memory.active_bytes），字节
active() { status | plutil -extract memory.active_bytes raw -o - - 2>/dev/null; }
gb() { printf '%.1f' $(( ${1:-0} / 1073741824.0 )); }
# 专家文件一共多大（experts/<模型>/*.rows），字节
rows() { local n=0 f; for f in "$B/experts/$Q"/*.rows(N); do n=$((n + $(stat -f %z "$f"))); done; print $n; }
# 不经过引擎的一路：内核给引擎子进程记的内存映射表（vmmap）。留用的专家一个一段映射着，放掉的取消映射，
# 所以专家文件映射着的总大小就是现在留用的；全部常驻时一段都不映射，专家在进程自己的内存里。
# 打出「专家文件映射着的字节 进程自己的物理占用字节」；读不了时物理占用是 0。读的时候进程会停一下。
maps() {
  vmmap -wide $(serve_pid) 2>/dev/null | awk '
    function bytes(s,  n) { n = s + 0; if (s ~ /G$/) n *= 1073741824; else if (s ~ /M$/) n *= 1048576; else if (s ~ /K$/) n *= 1024; return n }
    /^Physical footprint:/ { mine = bytes($3) }
    /\.rows/ && /\[/ { sub(/.*\[/, ""); split($0, size, " "); mapped += bytes(size[1]) }
    END { printf "%.0f %.0f\n", mapped, mine }'
}
# 这台机器读不读得了别的进程的映射表：没开开发者模式时系统要弹框问，那里不读，这几条记没验
MAPS=1
[[ "$(DevToolsSecurity -status 2>&1)" == *enabled* ]] || { MAPS=0; skip L03 "这台机器没开开发者模式，读引擎的内存映射表要弹框确认：L03–L06 里「内核的映射表」那几条这一次没验"; }
# 有上限的一档：映射着的专家文件就是上限那么多（少不过 0.5 GB，多不过 0.1 GB），进程自己的内存里没有整份专家。
# mapped <编号> <上限几 GB>，读到的留在 MAPPED、MINE
mapped() {
  MAPPED=0 MINE=0; [ $MAPS = 1 ] || return 0
  local m=($(maps)); MAPPED=${m[1]:-0} MINE=${m[2]:-0}
  [ $MINE -gt 0 ] || { MAPS=0; skip $1 "读不了引擎的内存映射表（vmmap 没有给出这个进程的）：L03–L06 里「内核的映射表」那几条这一次没验"; return 0; }
  [ $MAPPED -ge $(($2*G - G/2)) ] && [ $MAPPED -le $(($2*G + G/10)) ] \
    && pass $1 "内核的映射表里，引擎映射着 $(gb $MAPPED) GB 专家文件：就是上限那么多" \
    || fail $1 "内核的映射表里映射着的专家文件就是上限那么多" "映射着 $(gb $MAPPED) GB，上限 $2 GB"
  [ $MINE -lt $R ] && pass $1 "进程自己的物理占用 $(gb $MINE) GB，比专家文件（$(gb $R) GB）小：没有把专家整份读进来" \
    || fail $1 "进程自己的物理占用比专家文件小" "$(gb $MINE) GB，专家文件 $(gb $R) GB"
}
# 全部常驻的一档：专家文件一段都不映射，专家在进程自己的内存里。unmapped <编号>
unmapped() {
  [ $MAPS = 1 ] || return 0
  local m=($(maps)); local kept=${m[1]:-0} mine=${m[2]:-0}
  [ $mine -gt 0 ] || { MAPS=0; skip $1 "读不了引擎的内存映射表（vmmap 没有给出这个进程的）：这一档「内核的映射表」那两条这一次没验"; return 0; }
  eq $1 "内核的映射表里，专家文件一段都不映射" "$kept" 0
  [ $mine -gt $R ] && pass $1 "进程自己的物理占用 $(gb $mine) GB，比专家文件（$(gb $R) GB）大：专家在进程自己的内存里" \
    || fail $1 "进程自己的物理占用比专家文件大" "$(gb $mine) GB，专家文件 $(gb $R) GB"
}
# 「内存」页页头的那个大数。认字有时把后面的「GB」连上来认花（「11.2∞8」），只取开头带一位小数的数
hero() { cut -f5 $SHOTS/$LAST.txt | tr ',' '.' | grep -m1 -oE '^[0-9]+\.[0-9]'; }
# 滑到第几档（0 是 1 GB，16 是全部），再重启引擎
set_kept() { tab 3; shot _m 0.3; slide 常驻专家 "Experts in Memory" $1 17; }
# 问几句长一点的，让它用到各层的专家；占的内存稳下来再读
warm() {
  local a
  a="$(ask $Q '用三句话介绍京都的四季。' 120)"; [ -n "$a" ] || return 1
  a="$(ask $Q '写一个判断回文串的 Python 函数，并解释它。' 160)"; [ -n "$a" ] || return 1
  a="$(ask $Q 'Explain in three sentences how a bicycle stays upright.' 120)"; [ -n "$a" ] || return 1
  sleep 3
}
# 「内存」页页头的数和引擎报的对得上（差不到 0.6 GB）。page <编号> <说明> <截图名>
page() {
  local a=$(active) h d; tab 3; shot $3; h=$(hero)
  [ -n "$h" ] || { sleep 1; shot $3 0.3; h=$(hero); }
  d=$(( ${h:-0} - ${a:-0} / 1073741824.0 )); (( d < 0 )) && d=$(( -d ))
  [ -n "$h" ] && (( d < 0.6 )) && pass $1 "$2（页头 $h GB，引擎报 $(gb $a) GB）" || fail $1 "$2" "页头认出的是「$h」，引擎报 $(gb $a) GB"
}

# 从干净的样子开始：什么都没加载、没有记着的模型；记下开始时滑块在哪，跑完放回去
for id in $(loaded); do unload $id; done; sleep 4
tab 1; for id in $(remembered | tr -d '[]" \n' | tr ',' '\n'); do mbtn $id 3; done
was=$(pref engine.qwen4_experts_gb)

# ---- 2 GB：滑、重启、加载 ----
old="$(serve_args)"; sp=$(serve_pid); kept="$(cat "$B/tray.json")"
set_kept 1; shot _m 0.3; sees L01 "滑到 2 GB：旁边写着 2 GB" "2 GB"
eq L01 "还没按重启引擎：tray.json 没变" "$(cat "$B/tray.json")" "$kept"
eq L01 "引擎还是原来的参数、原来的子进程" "$(serve_args) $(serve_pid)" "$old $sp"
restart_engine; a="$(serve_args)"
eq L02 "按了重启引擎才记下：tray.json 记 2" "$(pref engine.qwen4_experts_gb)" 2
has L02 "重启以后引擎带 --qwen4-experts-gb 2" "$a " "--qwen4-experts-gb 2 "
has L02 "专家文件的目录在引擎目录的 experts 下" "$a" "--qwen4-experts-dir $B/experts"
flag --qwen4-experts-in-memory && fail L02 "不带 --qwen4-experts-in-memory" "$a" || pass L02 "不带 --qwen4-experts-in-memory"
tab 1; mbtn $Q 2
until_ok 300 is_loaded $Q && pass L03 "上限 2 GB 时加载 Qwen4：加载上了" || fail L03 "上限 2 GB 时加载 Qwen4" "$(tail -3 "$B/logs/engine.log")"
R=$(rows)
[ $R -gt $((8*G)) ] && pass L03 "专家写进了文件（experts/$Q 下 $(gb $R) GB）" || fail L03 "专家写进了文件" "只有 $(gb $R) GB"
ok L03 "专家文件旁记着是照哪份权重写的（weights）" test -s "$B/experts/$Q/weights"
warm && pass L03 "问三句都有回答" || fail L03 "问三句都有回答"
A2=$(active); mapped L03 2; K2=$MAPPED; page L03 "「内存」页页头的数和引擎报的对得上" L03-kept-2
look L03 "常驻专家在 2 GB，页头是引擎现在占的内存，没有重启按钮" L03-kept-2

# ---- 8 GB：模型加载着时改，重启以后它自己照新的上限加载 ----
sp=$(serve_pid); set_kept 7
eq L04 "模型加载着时滑到 8 GB、还没按重启引擎：tray.json 里还是 2" "$(pref engine.qwen4_experts_gb)" 2
has L04 "引擎还带着 2" "$(serve_args) " "--qwen4-experts-gb 2 "
eq L04 "还是原来的子进程" "$(serve_pid)" "$sp"
is_loaded $Q && pass L04 "模型还加载着" || fail L04 "模型还加载着" "$(loaded)"
restart_engine
eq L04 "按了重启引擎才记下：tray.json 记 8" "$(pref engine.qwen4_experts_gb)" 8
has L04 "重启以后带 --qwen4-experts-gb 8" "$(serve_args) " "--qwen4-experts-gb 8 "
until_ok 300 is_loaded $Q && pass L04 "重启以后 Qwen4 自己加载上（应用记着它）" || fail L04 "重启以后 Qwen4 自己加载上" "$(loaded) $(remembered)"
eq L04 "专家文件没有重写（还是 $(gb $R) GB）" "$(rows)" "$R"
warm && pass L04 "问三句都有回答" || fail L04 "问三句都有回答"
A8=$(active); mapped L04 8; K8=$MAPPED; page L04 "「内存」页页头的数和引擎报的对得上" L04-kept-8

# ---- 全部：不映射，专家都读进内存 ----
set_kept 16
eq L05 "滑到最右（全部）、还没按重启引擎：tray.json 里还是 8" "$(pref engine.qwen4_experts_gb)" 8
restart_engine; a="$(serve_args)"
eq L05 "按了重启引擎才记下：tray.json 记 0" "$(pref engine.qwen4_experts_gb)" 0
flag --qwen4-experts-in-memory && pass L05 "重启以后带 --qwen4-experts-in-memory" || fail L05 "重启以后带 --qwen4-experts-in-memory" "$a"
flag --qwen4-experts-gb && fail L05 "不再带 --qwen4-experts-gb" "$a" || pass L05 "不再带 --qwen4-experts-gb"
until_ok 300 is_loaded $Q && pass L05 "重启以后 Qwen4 自己加载上" || fail L05 "重启以后 Qwen4 自己加载上" "$(loaded)"
warm && pass L05 "问三句都有回答" || fail L05 "问三句都有回答"
AA=$(active); unmapped L05; page L05 "「内存」页页头的数和引擎报的对得上" L05-kept-all
look L05 "常驻专家在全部，页头的数比有上限时大" L05-kept-all

# ---- 三档放在一起比：有上限时占的内存就是「不算专家的那部分 + 上限」，全部时专家都在内存里 ----
# 不算专家的那部分 = 全部常驻时占的 − 专家文件的大小；上下各让 1.5 GB（前缀缓存、生成时临时用的）
base=$((AA - R)); slack=$((3*G/2))
near() { [ $1 -le $((base + $2*G + slack)) ] && [ $1 -ge $((base + $2*G - slack)) ]; }
print -r -- "量到的：上限 2 GB 时占 $(gb $A2) GB，8 GB 时占 $(gb $A8) GB，全部时占 $(gb $AA) GB；专家文件 $(gb $R) GB，不算专家的部分 $(gb $base) GB"
[ $AA -gt $((R + G)) ] && pass L06 "全部常驻：占 $(gb $AA) GB，比专家文件（$(gb $R) GB）大，专家都在内存里" || fail L06 "全部常驻时专家都在内存里" "占 $(gb $AA) GB，专家文件 $(gb $R) GB"
near $A2 2 && pass L06 "上限 2 GB：占 $(gb $A2) GB，和「不算专家的 $(gb $base) + 2」差不到 1.5 GB" || fail L06 "上限 2 GB 时占的内存" "$(gb $A2) GB，应该在 $(gb $((base + 2*G))) GB 上下 1.5 GB 以内"
near $A8 8 && pass L06 "上限 8 GB：占 $(gb $A8) GB，和「不算专家的 $(gb $base) + 8」差不到 1.5 GB" || fail L06 "上限 8 GB 时占的内存" "$(gb $A8) GB，应该在 $(gb $((base + 8*G))) GB 上下 1.5 GB 以内"
[ $A2 -lt $((AA - 4*G)) ] && pass L06 "上限 2 GB 比全部常驻少占 4 GB 以上（少 $(gb $((AA - A2))) GB）" || fail L06 "上限 2 GB 比全部常驻少占 4 GB 以上" "只少 $(gb $((AA - A2))) GB"
[ $A8 -ge $((A2 + 4*G)) ] && pass L06 "上限从 2 GB 调到 8 GB，多占 4 GB 以上（2 GB 时 $(gb $A2)，8 GB 时 $(gb $A8)）" || fail L06 "上限从 2 GB 调到 8 GB，多占 4 GB 以上" "2 GB 时 $(gb $A2)，8 GB 时 $(gb $A8)"
[ $MAPS = 1 ] && { [ $K8 -ge $((K2 + 4*G)) ] && pass L06 "内核的映射表里，上限从 2 GB 调到 8 GB 多映射 4 GB 以上（2 GB 时 $(gb $K2)，8 GB 时 $(gb $K8)）" || fail L06 "内核的映射表里，上限从 2 GB 调到 8 GB 多映射 4 GB 以上" "2 GB 时 $(gb $K2)，8 GB 时 $(gb $K8)"; }

# ---- 收尾：卸掉、不再记着；滑块放回开始时的那一档，重启用上 ----
tab 1; mbtn $Q 2; until_ok 60 eval "! is_loaded $Q" && pass L07 "Qwen4 卸掉了" || fail L07 "Qwen4 卸掉了"
sleep 3; eq L07 "记着的模型空了" "$(remembered | tr -d ' \n')" "[]"
case "$was" in
  "") print "开始时滑块没动过（tray.json 里没记）：滑过以后回不到「没记」，留在全部" ;;
  0) ;;
  *) set_kept $((was - 1)); restart_engine ;;
esac
eq L07 "滑块放回开始时的那一档（${was:-没记过，留在全部}）" "$(pref engine.qwen4_experts_gb)" "${was:-0}"
[ -n "$was" ] && [ "$was" != 0 ] && has L07 "重启以后引擎带回 --qwen4-experts-gb $was" "$(serve_args) " "--qwen4-experts-gb $was "
finish

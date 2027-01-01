#!/bin/zsh
# 第 6 章：设置窗口「内存」页（不占 GPU）。60-memory.sh <根目录>
# 跑完时常驻专家留在 4 GB、引擎已经重启用上：80-gpu.sh 接着用。
ROOT=${1:?根目录}; CHAPTER=60-memory; source ${0:A:h}/lib.sh
ensure || exit 2
flag() { [[ " $(serve_args) " == *" $1 "* ]]; }
tab 3; shot F01-memory
for word in 常驻专家 前缀缓存 磁盘缓存 最大上下文 接受图片 "512 MB" 自动 32K 64K 128K; do sees F01 "「内存」页有「$word」" "$word"; done
look F01 "「内存」页的长相：页头是引擎现在用的内存和一根条；常驻专家一个滑块；前缀缓存、磁盘缓存两个带刻度的滑块；最大上下文四段选在 ∞；接受图片开着；没有重启按钮" F01-memory
mem=$(( $(sysctl -n hw.memsize) >> 30 ))
if [ -z "$(pref engine.qwen4_experts_gb)" ]; then
  if [ $mem -gt 32 ]; then
    sees F02 "没动过滑块、内存大于 32 GB 的机器：常驻专家是全部" 全部
    flag --qwen4-experts-gb && fail F02 "这时引擎不带专家的参数" "$(serve_args)" || pass F02 "这时引擎不带专家的参数"
  else
    sees F02 "没动过滑块、内存不超过 32 GB 的机器：常驻专家是 4 GB" "4 GB"
    has F02 "这时引擎带 --qwen4-experts-gb 4" "$(serve_args)" "--qwen4-experts-gb 4"
  fi
fi

# 这几项都是改了先只留在窗口里，按了重启引擎才记进 tray.json、才用上；没按就换页、关窗口的不算数
# 常驻专家：17 档，1 GB 到 16 GB 加「全部」
k=$(pref engine.qwen4_experts_gb)
case "$k" in "") [ $mem -gt 32 ] && was=全部 || was="4 GB" ;; 0) was=全部 ;; *) was="$k GB" ;; esac
kept="$(cat "$B/tray.json")"; before="$(serve_args) $(serve_pid)"
slide 常驻专家 "Experts in Memory" 0 17; shot _mem 0.3; sees F03 "滑到最左：旁边写着 1 GB" "1 GB"
slide 常驻专家 "Experts in Memory" 8 17; shot F03-experts-9; sees F03 "滑到中间第 9 档：旁边写着 9 GB" "9 GB"
eq F03 "只滑不按重启引擎：tray.json 没变" "$(cat "$B/tray.json")" "$kept"
eq F03 "引擎还是原来的参数、原来的子进程" "$(serve_args) $(serve_pid)" "$before"
look F03 "滑块在中间，页头右边出现珊瑚红的重启按钮" F03-experts-9

# 没按重启引擎就换页：滑块回到原来的位置
tab 2; tab 3; shot F16-switched-back
sees_not F16 "滑了没按重启引擎，换到别的页再回来：不再写着 9 GB" "9 GB"
sees F16 "常驻专家回到原来的那一档（$was）" "$was"
eq F16 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
look F16 "滑块回到原来的位置，页头右边没有重启按钮" F16-switched-back
# 切过去马上切回来（不等应用下一秒重画）也一样
slide 常驻专家 "Experts in Memory" 8 17; win
$BIN/clk click $((WX+146+56*2)) $((WY+55)); $BIN/clk click $((WX+146+56*3)) $((WY+55)); sleep 0.4; shot F16-quick 0.3
sees_not F16 "切过去马上切回来：也不再写着 9 GB" "9 GB"
# 关掉窗口再打开
slide 常驻专家 "Experts in Memory" 8 17; close_settings; open_settings; tab 3; shot F17-reopened
sees_not F17 "滑了没按重启引擎，关掉窗口再打开：不再写着 9 GB" "9 GB"
eq F17 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
eq F17 "引擎一直是原来的参数、原来的子进程" "$(serve_args) $(serve_pid)" "$before"

slide 常驻专家 "Experts in Memory" 16 17; shot _mem 0.3; sees F04 "滑到最右：旁边写着全部" 全部
restart_engine; flag --qwen4-experts-in-memory && pass F04 "全部常驻、按重启引擎：带 --qwen4-experts-in-memory" || fail F04 "全部常驻、按重启引擎：带 --qwen4-experts-in-memory" "$(serve_args)"
eq F04 "按了重启引擎才记下：tray.json 记 0" "$(pref engine.qwen4_experts_gb)" 0
shot F04-restarted; sees F04 "滑块旁还写着全部" 全部
look F04 "重启以后重启按钮没了" F04-restarted

# 前缀缓存：7 档 关 256 MB 512 MB 1 2 4 8 GB；磁盘缓存：8 档 关 1 2 4 8 16 32 GB 加自动；最大上下文；接受图片；常驻专家。几项一起改
kept="$(cat "$B/tray.json")"
slide 前缀缓存 "Prefix Cache" 4 7
slide 磁盘缓存 "Disk Cache" 2 8
shot F06-caches; sees F05 "前缀缓存滑到第 5 档、磁盘缓存滑到第 3 档：旁边都写着 2 GB" "2 GB"
tap 32K 1 exact
shot _mem 0.3; toggle 接受图片 "Accept Images"
slide 常驻专家 "Experts in Memory" 3 17
shot F09-all-set; look F09 "几项都改了：4 GB、2 GB、2 GB、32K、接受图片关着，重启按钮是珊瑚红" F09-all-set
eq F09 "五项都改了、还没按重启引擎：tray.json 没变" "$(cat "$B/tray.json")" "$kept"
restart_engine; a="$(serve_args)"
eq F10 "按重启引擎，五项一起记下：前缀缓存 2048、磁盘缓存 2048、最大上下文 32768、接受图片 false、常驻专家 4" "$(pref engine.prefix_cache_mb) $(pref engine.prefix_disk_mb) $(pref engine.max_context_tokens) $(pref engine.images) $(pref engine.qwen4_experts_gb)" "2048 2048 32768 false 4"
has F10 "子进程带 --prefix-cache-mb 2048" "$a" "--prefix-cache-mb 2048"
has F10 "子进程带 --prefix-disk-mb 2048" "$a" "--prefix-disk-mb 2048"
has F10 "子进程带 --max-context-tokens 32768" "$a" "--max-context-tokens 32768"
has F10 "子进程带 --no-images" "$a" "--no-images"
has F10 "子进程带 --qwen4-experts-gb 4" "$a" "--qwen4-experts-gb 4"
has F10 "专家的文件放在引擎目录的 experts 下" "$a" "--qwen4-experts-dir $B/experts"
close_settings; open_settings; tab 3; shot F10-reopened; sees F10 "关掉设置窗口再打开：常驻专家还写着 4 GB" "4 GB"

# 两个缓存都关掉
slide 磁盘缓存 "Disk Cache" 0 8
slide 前缀缓存 "Prefix Cache" 0 7
restart_engine; a="$(serve_args)"
eq F11 "磁盘缓存滑到最左（关）、重启：记 0" "$(pref engine.prefix_disk_mb)" 0
eq F12 "前缀缓存滑到最左（关）、重启：记 0" "$(pref engine.prefix_cache_mb)" 0
has F12 "子进程带 --prefix-cache-mb 0 和 --prefix-disk-mb 0" "$a " "--prefix-cache-mb 0 --prefix-disk-mb 0 "
# 改回去：磁盘缓存回自动、前缀缓存回 512 MB、上下文回 ∞、图片开；常驻专家留在 4 GB
shot _mem 0.3
slide 磁盘缓存 "Disk Cache" 7 8
slide 前缀缓存 "Prefix Cache" 2 7
# ∞ 认字认不出来：它是四段里最左的一段
shot _mem 0.3; win; $BIN/clk click $((WX+373)) $(at 最大上下文 | cut -d' ' -f2); sleep 0.6
toggle 接受图片 "Accept Images"
restart_engine; a="$(serve_args)"
eq F11 "磁盘缓存滑到最右（自动）、重启：不再记" "$(pref engine.prefix_disk_mb)" ""
eq F12 "前缀缓存滑回 512 MB、重启：记 512" "$(pref engine.prefix_cache_mb)" 512
eq F13 "最大上下文选回 ∞、重启：不再记" "$(pref engine.max_context_tokens)" ""
eq F14 "接受图片开回来、重启：不再记（没记就是接受）" "$(pref engine.images)" ""
flag --no-images && fail F15 "重启后不再带 --no-images" "$a" || pass F15 "重启后不再带 --no-images"
flag --max-context-tokens && fail F15 "重启后不再带 --max-context-tokens" "$a" || pass F15 "重启后不再带 --max-context-tokens"
flag --prefix-disk-mb && fail F15 "重启后不再带 --prefix-disk-mb" "$a" || pass F15 "重启后不再带 --prefix-disk-mb"
has F15 "常驻专家留在 4 GB" "$a" "--qwen4-experts-gb 4"
finish

#!/bin/zsh
# 第 5 章：设置窗口「服务」页（不占 GPU）。50-server.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=50-server; source ${0:A:h}/lib.sh
ensure || exit 2
P=$(port_now); tab 2; shot E01-server
sees E01 "页头写着现在的端口" ":$P"
for word in 同时处理 密钥; do sees E01 "有「$word」这一行" "$word"; done
look E01 "「服务」页的长相：页头是端口和 127.0.0.1、圆点亮着、复制和重启两个按钮；端口输入框；同时处理 1 2 4 8 选在 8；密钥是圆点不是明文" E01-server

# 复制地址、复制密钥
print -n x | pbcopy; hbtn 2; eq E02 "复制地址：剪贴板是 http://127.0.0.1:端口" "$(pbpaste)" "http://127.0.0.1:$P"
print -n x | pbcopy; p=($(at 密钥)); rbtn $p[2] 1; eq E03 "复制密钥：剪贴板是 luoke-engine key 打出的那个" "$(pbpaste)" "$(key)"
print -n x | pbcopy

# 端口：填一个不是数的，不收；填一个新的，先只留在窗口里，按了重启引擎才记下、才用上
py=$(( $(at 同时处理 | cut -d' ' -f2) - 42 )); kept="$(cat "$B/tray.json")"
fill $py abc; shot E04-port-rejected; sees E04 "端口填 abc：输入框写回原来的端口" "$P"
eq E04 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
N=$((P+7)); fill $py $N
shot E05-port-unapplied; sees E05 "端口填 $N：输入框里是 $N" "$N"
eq E05 "还没按重启引擎：tray.json 没变" "$(cat "$B/tray.json")" "$kept"
eq E05 "引擎还在老端口上" "$(port_now)" "$P"
look E05 "改了还没用上：页头还是 :$P，输入框是 $N，重启按钮变成珊瑚红" E05-port-unapplied

# 没按重启引擎就换页、关窗口：不算数，这一页回到原来的样子
tab 3; tab 2; shot E10-switched-back
sees_not E10 "填了新端口、没按重启引擎就换到别的页再回来：输入框里不再是 $N" "$N"
eq E10 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
look E10 "回到原来的样子：输入框是 $P，重启按钮不是珊瑚红" E10-switched-back
fill $py $N; close_settings; open_settings; tab 2; shot E10-reopened
sees_not E10 "填了新端口、没按重启引擎就关掉窗口再打开：输入框里不再是 $N" "$N"
eq E10 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
# 填了一半、没按回车就换页：哪一页都不该被改
tab 3; shot _m0 0.3; m0="$(words)"; tab 2; shot _s 0.3
win; $BIN/clk dclick $((WX+WW-60)) $py; sleep 0.4; $BIN/clk type $((P+9)); sleep 0.3
tab 3; shot _m1 0.3; eq E11 "端口填了一半、没按回车就换到「内存」页：「内存」页没有被改" "$(words)" "$m0"
tab 2; shot E11-half-typed; sees_not E11 "再回来：输入框里不是填了一半的 $((P+9))" "$((P+9))"
eq E11 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"
eq E11 "引擎还是原来的端口" "$(port_now)" "$P"
look E11 "输入框是 $P、没有在填；重启按钮不是珊瑚红" E11-half-typed
# 填了一半、没按回车就关掉窗口再打开
win; $BIN/clk dclick $((WX+WW-60)) $py; sleep 0.4; $BIN/clk type $((P+9)); sleep 0.3
close_settings; open_settings; tab 2; shot E11-half-typed-reopened
sees_not E11 "端口填了一半、没按回车就关掉窗口再打开：输入框里不是填了一半的 $((P+9))" "$((P+9))"
eq E11 "tray.json 没变" "$(cat "$B/tray.json")" "$kept"

fill $py $N
restart_engine && pass E06 "填了新端口、按重启引擎：换了一个 serve 子进程，答话了" || fail E06 "按重启引擎" "$(serve_args)"
eq E06 "按了重启引擎才记下：tray.json 的端口是 $N" "$(pref engine.port)" "$N"
eq E06 "新的子进程在新端口上" "$(port_now)" "$N"
sleep 2; shot E06-port-applied; sees E06 "页头换成新端口" ":$N"
sleep 5; has E06 "菜单「详情」里的地址也换了" "$(menu)" "127.0.0.1:$N"
print -n x | pbcopy; hbtn 2; eq E06 "复制地址跟着换" "$(pbpaste)" "http://127.0.0.1:$N"; print -n x | pbcopy

# 同时处理：四段从右边数 8 4 2 1，每段 29 点
lanes() { local p=($(at 同时处理)); win; $BIN/clk click $((WX+WW-54-29*$1)) $p[2]; sleep 0.6; }
l0=$(pref engine.max_concurrent_requests)
lanes 2; eq E07 "同时处理选 2、还没重启：tray.json 里还是原来的" "$(pref engine.max_concurrent_requests)" "$l0"
shot E07-lanes; look E07 "同时处理选在 2，重启按钮是珊瑚红" E07-lanes
# 端口改回去，两项一起重启
fill $py $P; restart_engine; a="$(serve_args)"
eq E08 "两项一起重启：tray.json 记下同时处理 2、端口 $P" "$(pref engine.max_concurrent_requests) $(pref engine.port)" "2 $P"
has E08 "子进程带 --max-concurrent-requests 2" "$a " "--max-concurrent-requests 2 "
eq E08 "回到原来的端口" "$(port_now)" "$P"
lanes 0; restart_engine
eq E09 "同时处理选回 8、重启：tray.json 记 8" "$(pref engine.max_concurrent_requests)" 8
has E09 "子进程带 --max-concurrent-requests 8" "$(serve_args) " "--max-concurrent-requests 8 "
finish

#!/bin/zsh
# 第 7 章：退出、再起来、一个模型都没有时的样子（不占 GPU）。70-lifecycle.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=70-lifecycle; source ${0:A:h}/lib.sh
ensure || exit 2; close_settings
P=$(port_now); pid=$(app_pid); sp=$(serve_pid); before="$(cat "$B/tray.json")"
quit_app && pass I01 "菜单里按退出：应用退了" || fail I01 "菜单里按退出：应用退了"
kill -0 $sp 2>/dev/null && fail I01 "引擎子进程也退了" "pid $sp 还在" || pass I01 "引擎子进程也退了"
eq I01 "端口不再答话" "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P/v1/status)" 000

# 一个模型都没有的家目录：头一次起来
E=$ROOT/home-empty; rm -rf $E; mkdir -p "$E/Library/Application Support/LuokeEngine"
printf '{"language":"zh","engine":{"port":%s}}\n' $((P+3)) > "$E/Library/Application Support/LuokeEngine/tray.json"
keep_h=$H; keep_b=$B; H=$E; B="$E/Library/Application Support/LuokeEngine"
start_app $E && pass I02 "空的家目录：应用起得来，引擎答话" || fail I02 "空的家目录：应用起得来" "$(tail -3 $RUN/app.log)"
ok I02 "头一次起来建了模型目录" test -d "$B/models"
eq I02 "头一次起来生成了密钥" "$(engine key | wc -c | tr -d ' ')" 65
sleep 5; has I03 "菜单「模型」里写着模型目录里没有模型" "$(menu)" "模型目录里没有模型"
open_settings; tab 1; shot I03-no-models
sees I03 "「模型」页写着还没有模型" 还没有模型
sees I03 "页头是 0 个模型" "GB 0 个模型"
has_row Qwen4-35B-A3B-oQ3e-mtp && has_row Qwen4-35B-A3B-oQ4e-mtp && pass I03 "下载列表里两个 Qwen4 都在" || fail I03 "下载列表里两个 Qwen4 都在"
look I03 "一个模型都没有时「模型」页的长相" I03-no-models
close_settings; quit_app; H=$keep_h; B=$keep_b; rm -rf $E

# 回到原来的家目录：设置都还在
start_app && pass I04 "再起来：引擎答话" || fail I04 "再起来：引擎答话" "$(tail -3 $RUN/app.log)"
eq I04 "tray.json 没被改" "$(cat "$B/tray.json")" "$before"
eq I04 "还在原来的端口上" "$(port_now)" "$P"
[ -n "$(pref engine.qwen4_experts_gb)" ] && has I04 "设置里记的引擎参数带上了" "$(serve_args)" "--qwen4-experts-gb $(pref engine.qwen4_experts_gb)"

# 照访达里双击的那条路起：经 LaunchServices（open），不是直接跑包里的可执行文件。前面各章的应用都是直接跑可执行文件起的
quit_app; until_ok 10 none_ours && pass I05 "起之前这个包没有进程在跑" || fail I05 "起之前这个包没有进程在跑" "$(ours)"
launch_app && pass I05 "经 LaunchServices 起（open LuokeEngine.app）：应用起来了，引擎答话" || fail I05 "经 LaunchServices 起：应用起来了，引擎答话" "$(ours)"
sleep 5; pid=$(app_pid); sp=$(serve_pid)
kill -0 $pid 2>/dev/null && pass I05 "起来 5 秒以后应用还在（没有一闪就退）" || fail I05 "起来 5 秒以后应用还在" "应用的进程没了"
eq I05 "应用的父进程是 launchd" "$(ps -o ppid= -p $pid | tr -d ' ')" 1
eq I05 "这个包的进程正好两个：应用和它的引擎子进程" "$(ours | wc -l | tr -d ' ')" 2
has I05 "菜单在：状态行写着引擎运行中" "$(menu | head -1)" 引擎运行中
eq I05 "用的是带进去的家目录里的设置：在 $P 端口上" "$(port_now)" "$P"
has I05 "带密钥问得到状态" "$(status)" '"version"'
open_settings && pass I05 "设置窗口打得开" || fail I05 "设置窗口打得开"; close_settings
quit_app && pass I06 "这样起来的应用从菜单退出：应用退了" || fail I06 "这样起来的应用从菜单退出：应用退了"
kill -0 $sp 2>/dev/null && fail I06 "引擎子进程也退了" "pid $sp 还在" || pass I06 "引擎子进程也退了"
eq I06 "端口不再答话" "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P/v1/status)" 000
until_ok 10 none_ours && pass I06 "这个包的进程一个不剩" || fail I06 "这个包的进程一个不剩" "$(ours)"
start_app
finish

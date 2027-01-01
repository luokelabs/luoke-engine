#!/bin/zsh
# 最后一章：收尾对账（不占 GPU）。别的章都跑完以后跑：退掉应用，核对验收没有留下进程、占着的端口、改了没改回的设置、
# 多出来或者少了的模型、取了一半的下载、废纸篓里的东西、落在外面的密钥。99-reconcile.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=99-reconcile; source ${0:A:h}/lib.sh
P=${ACCEPT_PORT:-8431}; M="$B/models"
kill -0 $(app_pid 2>/dev/null) 2>/dev/null && { close_settings; stop_long; quit_app; }

until_ok 10 none_ours && pass M01 "验收起的进程一个不剩（应用、引擎子进程、pull、run、下载的 curl）" || fail M01 "验收起的进程一个不剩" "$(ours)"
for p in $P $((P+3)) $((P+7)); do
  eq M02 "端口 $p 不再答话" "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/v1/status)" 000
done

# 设置：各章改过的都改回去了。60-memory 有意留下的两项（常驻专家 4 GB、前缀缓存）不算
eq M03 "语言是中文" "$(pref language)" zh
eq M03 "端口是 $P" "$(pref engine.port)" "$P"
eq M03 "记着的模型是空的" "$(remembered | tr -d ' \n')" "[]"
hasnt M03 "三个开关都开着（没有记成关的）" "$(pref show_speed) $(pref autoload_models) $(pref confirm_quit)" false
eq M03 "同时处理是 8（或者没记）" "${$(pref engine.max_concurrent_requests):-8}" 8
eq M03 "最大上下文、接受图片、磁盘缓存都没记着" "$(pref engine.max_context_tokens)$(pref engine.images)$(pref engine.prefix_disk_mb)" ""

# 模型：和 fixtures.sh 搭好时一样
want="Own-0.8B Own-rm Qwen--Qwen4-35B-A3B-oQ3e-mtp Qwen3.5-0.8B-4bit Qwen3.5-0.8B-hand Qwen3.5-9B-4bit Qwen4-35B-A3B-oQ3e-mtp"
engine models > /dev/null 2>&1
eq M04 "模型目录里是搭好时的那七个" "$(ls "$M" | sort | tr '\n' ' ' | sed 's/ $//')" "$want"
[ -d "$M/Own-0.8B" ] && [ ! -L "$M/Own-0.8B" ] && [ -d "$M/Own-rm" ] && [ ! -L "$M/Own-rm" ] && pass M04 "自己的两个是真的目录" || fail M04 "自己的两个是真的目录"
eq M04 "别处的五个是链接" "$(find "$M" -maxdepth 1 -type l | wc -l | tr -d ' ')" 5
eq M05 "没有取了一半的下载" "$(ls -A "$M/.downloads" 2>/dev/null | wc -l | tr -d ' ')" 0
eq M06 "登录用户的废纸篓里没有验收的模型" "$(print -l ~/.Trash/Own-*(N) | grep -c .)" 0

# 密钥：只在假的家目录里（settings.json，只有自己读得了），没落到剪贴板、结果、日志、认出来的字里
k="$(key)"
eq M07 "密钥的文件只有自己读得了" "$(stat -f %Lp "$B/settings.json")" 600
[ "$(pbpaste)" != "$k" ] && pass M07 "剪贴板里不是密钥" || fail M07 "剪贴板里不是密钥"
eq M07 "结果、脚本的输出、日志、认出来的字里都没有密钥" "$(grep -rlF -- "$k" $RUN "$B/logs" 2>/dev/null | wc -l | tr -d ' ')" 0
finish

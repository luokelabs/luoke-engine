#!/bin/zsh
# 第 3 章：设置窗口「常规」页（不占 GPU）。30-general.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=30-general; source ${0:A:h}/lib.sh
ensure || exit 2
# 从中文开始
[ "$(pref language)" = zh ] || { tab 0; shot _lang; tap "中文" 1 exact; }
tab 0; shot C01-general
for word in 语言 跟随系统 中文 English 图标旁显示速度 启动时加载模型 生成中退出先确认; do sees C01 "「常规」页有「$word」" "$word"; done
look C01 "「常规」页的长相：两组四行，语言选在中文，三个开关" C01-general

# 语言：English
tap English 1 exact; sleep 1
eq C02 "选 English：tray.json 记 en" "$(pref language)" en
tab 0; shot C02-english
for word in Language System "Show Speed in Menu Bar" "Load Models at Launch" "Confirm Quit While Generating"; do sees C02 "界面换成英文：$word" "$word"; done
sleep 5; m="$(menu)"
has C02 "菜单也换成英文" "$m" "Settings…"
has C02 "菜单的状态行是英文" "$m" "Engine running"
tab 1; shot C02-english-models; sees C02 "「模型」页是英文" "models"; sees C02 "来源写 Hugging Face cache" "Hugging Face cache"
tab 3; shot C02-english-memory; sees C02 "「内存」页是英文" "Experts in Memory"
look C02 "英文界面的长相（常规、模型、内存三页）" "C02-english C02-english-models C02-english-memory"

# 语言：跟随系统
tab 0; shot _lang; tap System 1 exact; sleep 1
eq C03 "选跟随系统：tray.json 记 system" "$(pref language)" system
tab 0; shot C03-system
[ "$(shown_lang)" = en ] && sees C03 "跟随系统：系统是英文，界面是英文" "Language" || sees C03 "跟随系统：系统是中文，界面是中文" "语言"

# 语言：中文
tap "中文" 1 exact; sleep 1
eq C04 "选中文：tray.json 记 zh" "$(pref language)" zh
tab 0; shot C04-chinese; sees C04 "界面回到中文" "图标旁显示速度"
sleep 5; has C04 "菜单回到中文" "$(menu)" "设置…"

# 三个开关：各关一次、开一次
flip() { # flip <编号> <中文行名> <英文行名> <tray.json 的键>
  local was="$(pref $4)"; [ -z "$was" ] && was=true
  shot _flip 0.3; toggle "$2" "$3"; local now="$(pref $4)"
  [ "$now" != "$was" ] && [ -n "$now" ] && pass $1 "「$2」拨一下：tray.json 的 $4 从 $was 变成 $now" || fail $1 "「$2」拨一下" "$4 还是「$now」"
  shot $1-off; look $1 "「$2」的开关是$([ "$now" = true ] && print 开 || print 关)着的样子" $1-off
  toggle "$2" "$3"; eq $1 "「$2」再拨回来" "$(pref $4)" "$was"
}
flip C05 图标旁显示速度 "Show Speed in Menu Bar" show_speed
flip C06 启动时加载模型 "Load Models at Launch" autoload_models
flip C07 生成中退出先确认 "Confirm Quit While Generating" confirm_quit
finish

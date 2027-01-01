#!/bin/zsh
# 第 2 章：菜单栏的菜单（不占 GPU）。20-menu.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=20-menu; source ${0:A:h}/lib.sh
ensure || exit 2; close_settings
until_ok 20 eval 'menu | grep -q "引擎运行中\|Engine running"'
m="$(menu)"
has B01 "状态行：引擎运行中、无生成" "$m" "● $(menu_word '引擎运行中 · 无生成' 'Engine running · idle')"
has B02 "内存行：没设上限" "$m" "$(menu_word '无上限' 'no limit')"
for id in Own-0.8B Qwen--Qwen4-35B-A3B-oQ3e-mtp Qwen3.5-0.8B-4bit Qwen3.5-0.8B-hand Qwen3.5-9B-4bit Qwen4-35B-A3B-oQ3e-mtp; do
  has B03 "「模型」子菜单里有 $id，未加载" "$m" "1	$id　$(menu_word 未加载 'not loaded')"
done
has B03 "「模型」子菜单最后是在访达中显示模型目录" "$m" "1	$(menu_word 在访达中显示模型目录 'Show Model Folder in Finder')"
has B04 "「请求」子菜单：还没有请求" "$m" "1	$(menu_word 还没有请求 'No requests yet')"
has B05 "「详情」子菜单：版本" "$m" "$(menu_word '版本　' 'Version  ')$(engine --version)"
has B05 "「详情」子菜单：监听的地址" "$m" "$(menu_word '监听　' 'Listening  ')127.0.0.1:$(port_now)"
has B05 "「详情」子菜单：已运行" "$m" "$(menu_word '已运行　' 'Uptime  ')"
has B06 "有「设置…」和「退出」" "$m" "0	$(menu_word 设置… Settings…)"
has B06 "有「退出螺壳引擎」" "$m" "0	$(menu_word 退出螺壳引擎 'Quit Luoke Engine')"

press_menu "=$(menu_word 设置… Settings…)" >/dev/null; until_ok 10 win && pass B07 "按「设置…」：设置窗口开了" || fail B07 "按「设置…」：设置窗口开了"
close_settings; win && fail B08 "关设置窗口" "还开着" || pass B08 "关设置窗口"

press_menu "=$(menu_word 在访达中显示模型目录 'Show Model Folder in Finder')" >/dev/null; sleep 2
eq B09 "按「在访达中显示模型目录」：访达开了 models" "$(finder_title)" "models"
finder_close; close_settings
finish

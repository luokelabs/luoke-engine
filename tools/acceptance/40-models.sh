#!/bin/zsh
# 第 4 章：设置窗口「模型」页里不用加载的操作（不占 GPU）。40-models.sh <根目录>
# 加载、卸载在 80-gpu.sh，下载在 90-download.sh。
ROOT=${1:?根目录}; CHAPTER=40-models; source ${0:A:h}/lib.sh
M="$B/models"
ensure || exit 2
tab 1; shot D01-models
n=$(ls "$M" | wc -l | tr -d ' ')
sees D01 "页头写着有 $n 个模型" "GB $n 个模型"
for id in Own-0.8B Qwen--Qwen4-35B-A3B-oQ3e-mtp Qwen3.5-0.8B-4bit Qwen3.5-0.8B-hand Qwen3.5-9B-4bit Qwen4-35B-A3B-oQ3e-mtp; do
  has_row $id && pass D02 "有 $id 这一行" || fail D02 "有 $id 这一行" "截图 $LAST 里没认出"
done
eq D03 "三个模型名字下写着 Hugging Face 缓存" "$(rows 'Hugging Face 缓存')" 3
eq D03 "两个模型名字下写着 oMLX" "$(rows oMLX)" 2
sees D04 "下载列表里有清单上还没有的 Qwen4-35B-A3B-oQ4e-mtp，写着大小和许可" "32.8 GB Apache-2.0"
eq D04 "清单上已经在别处找到的那个不在下载列表里（名字只出现一次）" "$(rows Qwen4-35B-A3B-oQ3e-mtp)" 1
look D05 "「模型」页的长相：别处的模型名字下有小字来源、最后一个按钮是放大镜；Own-0.8B 没有小字、最后是红色废纸篓；每行有图钉和加载" D01-models

# 页头的文件夹按钮
hbtn 1; sleep 2; eq D06 "页头的文件夹按钮：访达开了模型目录" "$(finder_title)" models; finder_close

# 放大镜：在访达里显示真的目录（不是模型目录里的链接）
tab 1; shot _m; y=$(row Qwen3.5-0.8B-4bit); rbtn $y 1; sleep 2.5
eq D07 "Hugging Face 缓存里的模型按放大镜：访达开了它的 snapshots 目录" "$(finder_title)" snapshots; finder_close
tab 1; shot _m; y=$(row Qwen--Qwen4-35B-A3B-oQ3e-mtp); rbtn $y 1; sleep 2.5
eq D07 "oMLX 目录里的模型按放大镜：访达开了它上一级的目录" "$(finder_title)" Qwen; finder_close

# 图钉：启动时加载
tab 1; shot _m; y=$(row Qwen3.5-0.8B-hand); rbtn $y 3
has D08 "按一个模型的图钉：tray.json 的 models 里有它" "$(plutil -extract models json -o - "$B/tray.json" 2>/dev/null)" '"Qwen3.5-0.8B-hand"'
hasnt D08 "按图钉不会加载它" "$(loaded)" Qwen3.5-0.8B-hand
shot D08-pinned; look D08 "Qwen3.5-0.8B-hand 那一行的图钉是点上的（珊瑚红、实心）" D08-pinned
y=$(row Qwen3.5-0.8B-hand); rbtn $y 3
hasnt D08 "再按一次：从 models 里拿掉" "$(plutil -extract models json -o - "$B/tray.json" 2>/dev/null)" '"Qwen3.5-0.8B-hand"'

# 别处的模型在源头没了：重开设置窗口后那一行消失
mv "$H/.omlx/models/Qwen3.5-0.8B-hand" "$ROOT/hand.aside"
close_settings; open_settings; sleep 3; tab 1; shot D09-source-gone
has_row Qwen3.5-0.8B-hand && fail D09 "在 oMLX 那边删掉、重开设置：那一行没了" "还在" || pass D09 "在 oMLX 那边删掉、重开设置：那一行没了"
sees D09 "页头的个数少一个" "GB $((n-1)) 个模型"
mv "$ROOT/hand.aside" "$H/.omlx/models/Qwen3.5-0.8B-hand"
close_settings; open_settings; sleep 3; tab 1; shot D09-source-back
has_row Qwen3.5-0.8B-hand && pass D09 "放回去、重开设置：那一行回来了" || fail D09 "放回去、重开设置：那一行回来了"

# 废纸篓：自己目录里的模型
y=$(row Own-0.8B); rbtn $y 1; sleep 1.5
ok D10 "按 Own-0.8B 的废纸篓：目录不在模型目录里了" test ! -e "$M/Own-0.8B"
shot D10-trashed
has_row Own-0.8B && fail D10 "那一行马上没了" "还在" || pass D10 "那一行马上没了"
sees D10 "页头的个数少一个" "GB $((n-1)) 个模型"
untrash Own-0.8B && pass D10 "它在废纸篓里（验完拿回模型目录）" || fail D10 "它在废纸篓里" "~/.Trash 下没有 Own-0.8B"
finish

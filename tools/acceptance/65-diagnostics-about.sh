#!/bin/zsh
# 第 6.5 章：设置窗口「诊断」页和「关于」页（不占 GPU）。65-diagnostics-about.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=65-diagnostics-about; source ${0:A:h}/lib.sh
ensure || exit 2
tab 4; shot G01-diagnostics
for word in 请求 首字 失败 日志 诊断信息; do sees G01 "「诊断」页有「$word」" "$word"; done
look G01 "「诊断」页的长相：页头是 0 token/s；一条平的曲线；请求、首字秒、失败三个数；日志一行（大小和文件夹按钮）；诊断信息一行（复制按钮）" G01-diagnostics
p=($(at 日志)); rbtn $p[2] 1; sleep 2
eq G02 "日志那一行的文件夹按钮：访达开了 logs 目录" "$(finder_title)" logs; finder_close
tab 4; shot _d 0.3; print -n x | pbcopy; p=($(at 诊断信息)); rbtn $p[2] 1; r="$(pbpaste)"; print -n x | pbcopy
has G03 "复制诊断信息：第一行是名字和版本" "$r" "螺壳引擎 $(engine --version)"
has G03 "有引擎的状态" "$r" "引擎运行中"
has G03 "有监听的地址" "$r" "127.0.0.1:$(port_now)"
has G03 "有设置里改过的参数" "$r" "tray.json: "
has G03 "有日志的最后几行" "$r" "engine.log:"
hasnt G03 "不带用户名（引擎目录写成 B）" "$r" "$HOME"
hasnt G03 "不带密钥" "$r" "$(key)"

tab 5; shot H01-about
sees H01 "「关于」页写着版本号" "$(engine --version)"
sees H01 "有「许可」按钮" 许可
look H01 "「关于」页的长相：图标、名字、版本号、许可按钮" H01-about
tap 许可 1 exact; sleep 2
eq H02 "按「许可」：访达开了应用包里的 Resources，选中 LICENSE" "$(finder_title)" Resources; finder_close
finish

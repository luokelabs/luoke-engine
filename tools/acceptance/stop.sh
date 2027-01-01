#!/bin/zsh
# 退出验收用的应用（关设置窗口、从菜单退出）。10-cli.sh 要在应用没开时跑；全部跑完也用它收尾。stop.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=stop; source ${0:A:h}/lib.sh
close_settings; quit_app && print "应用退了" || { print "应用没退掉：pid $(app_pid)"; exit 1; }

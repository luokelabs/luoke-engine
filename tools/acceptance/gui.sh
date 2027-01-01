#!/bin/zsh
# 在验收的机器上跑。gui.sh <根目录> <名字> [超时秒]：标准输入的命令交给图形会话里的 runner 跑（当前目录是根目录），等它跑完，打出它的输出。
# 退出码是那些命令的；runner 没在跑或者超时是 124。
ROOT=${1:?用法：gui.sh <根目录> <名字> [超时秒]}; ROOT=${ROOT:A}; n=${2:?名字}; t=${3:-30}
q=$ROOT/run/q
[ -e $ROOT/run/runner.pid ] && kill -0 $(cat $ROOT/run/runner.pid) 2>/dev/null || { echo "runner 没在跑：open -g -a Terminal $ROOT/run/runner.command"; exit 124; }
rm -f $q/$n.sh $q/$n.out $q/$n.rc $q/$n.ran; { print -r -- "cd $ROOT"; cat; } > $q/$n.tmp; mv $q/$n.tmp $q/$n.sh
for i in $(seq $((t*5))); do [ -e $q/$n.rc ] && break; sleep 0.2; done
cat $q/$n.out 2>/dev/null
[ -e $q/$n.rc ] || { echo "[超时 $t 秒]"; exit 124; }
exit $(cat $q/$n.rc)

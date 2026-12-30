#!/bin/sh
# hold.sh <暂停别的测试用的文件> <命令...>：那个文件不在就建一个，跑完命令删掉自己建的；本来就在的不动。
hold=$1; shift
mine=0
if [ ! -e "$hold" ]; then touch "$hold"; mine=1; fi
nice "$@"
rc=$?
[ "$mine" = 1 ] && rm -f "$hold"
exit $rc

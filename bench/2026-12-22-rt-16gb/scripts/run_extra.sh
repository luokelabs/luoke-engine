#!/bin/sh
# 补的几格：run_extra.sh <阶段>...（guard-after、ballast-<GB>、ballast4-<GB>）。规矩同 run_all.sh。
set -u
cd "$(dirname "$0")/.."
B="/usr/bin/python3 -I scripts/bench16.py"
check() {
    free=$(df -g . | tail -1 | awk '{print $4}')
    if [ "$free" -lt 9 ]; then echo "disk low: $free GiB"; exit 3; fi
    if [ -e STOP ]; then echo "STOP"; exit 4; fi
}
for stage in "$@"; do
    case "$stage" in
        guard-after) for gb in 4 2; do check; $B guard --experts-gb $gb --set-after-load --label r1; done ;;
        ballast-*) check; g=${stage#ballast-}; $B ballast --experts-gb 2 --ballast-gb $g --label "b$(echo $g | tr . p)"; sleep 30 ;;
        ballast4-*) check; g=${stage#ballast4-}; $B ballast --experts-gb 4 --ballast-gb $g --label "b$(echo $g | tr . p)"; sleep 30 ;;
        *) echo "unknown stage $stage"; exit 2 ;;
    esac
done
echo "EXTRA DONE $*"

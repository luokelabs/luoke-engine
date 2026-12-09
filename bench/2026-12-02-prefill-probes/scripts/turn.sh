#!/bin/sh
# turn.sh <not before, epoch seconds> <minutes> <what> -- <command...>
# Wait until the given time, then until no comparison run holds or waits for the GPU lock (lock holder or queued
# `gpu-lock run` whose description has 对比, or a running nightly.py), then run the command under the GPU lock.
set -u
after=$1; mins=$2; what=$3; shift 4
LOCK=/Users/Shared/luoke-gpu/gpu-lock
busy() {
  "$LOCK" status 2>/dev/null | grep -q 对比 && return 0
  ps -axo command | grep -v grep | grep -q -e 'nightly\.py' -e 'gpu-lock run.*对比' && return 0
  return 1
}
while [ "$(date +%s)" -lt "$after" ]; do sleep 60; done
while busy; do sleep 60; done
echo "turn: start $(date '+%m-%d %H:%M:%S')"
exec "$LOCK" run --what "$what" --for "${mins}m" -- "$@"

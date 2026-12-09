#!/bin/sh
# Shared-machine guard. Source it:  . ./guard.sh
# freegb: memory (GB) that can be had without compressing or swapping anyone's pages: free, speculative and purgeable
#   pages plus inactive file cache (min of inactive and file-backed pages).
# swapmb: swap in use (MB).
# ready <GB> (its counters are ready_n, ready_ok, so callers' loop variables survive): wait (up to 45 min) until freegb stayed at least GB for $QUIET samples in a row (every 10 s; default 18 =
#   3 minutes); 1 if it never did.
# watch <pid> <min GB>: in the background, stop <pid> (our own process) if freegb drops under the limit, or if swap
#   grows by more than 128 MB while freegb is under 4 GB (swap that grows while plenty is free is the compressor
#   writing out old pages, not pressure from this run).
freegb() { vm_stat | awk '/Pages free/ {f=$3} /Pages speculative/ {s=$3} /Pages purgeable/ {p=$3} /Pages inactive/ {i=$3}
  /File-backed pages/ {b=$3} END {c = (i < b) ? i : b; printf "%d", (f+s+p+c)*16384/1e9}'; }
swapmb() { sysctl -n vm.swapusage | awk '{v=$6; sub("M","",v); printf "%d", v}'; }
ready() {
  ready_n=0; ready_ok=0
  while [ $ready_n -lt 270 ]; do
    if [ "$(freegb)" -ge "$1" ]; then ready_ok=$((ready_ok + 1)); else ready_ok=0; fi
    [ $ready_ok -ge ${QUIET:-18} ] && return 0
    sleep 10; ready_n=$((ready_n + 1))
  done
  return 1
}
watch() {
  ( s0=$(swapmb)
    while kill -0 $1 2>/dev/null; do
      a=$(freegb); s=$(swapmb)
      if [ "$a" -lt "$2" ] || { [ $((s - s0)) -gt 128 ] && [ "$a" -lt 4 ]; }; then
        echo "guard: stopping $1 (available ${a} GB, swap ${s} MB, was ${s0} MB) $(date +%H:%M:%S)" >> guard.log
        kill $1; sleep 3; kill -9 $1 2>/dev/null; exit 0
      fi
      sleep 1
    done ) &
}

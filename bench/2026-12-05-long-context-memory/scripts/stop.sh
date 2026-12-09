#!/bin/sh
# stop.sh <port>: stop the engine serve.sh started on that port, by its own pid only.
P=$(cat $WORK/run/e$1.pid 2>/dev/null) || exit 0
[ -n "$P" ] && kill $P 2>/dev/null; sleep 2; kill -0 $P 2>/dev/null && kill -9 $P; rm -f $WORK/run/e$1.pid

#!/bin/sh
# serve.sh <port>: start the engine ($ENGINE) on loopback with its own base path under $WORK/run and a random key
# (run/e<port>.key, pid in run/e<port>.pid), then load Qwen3.5-9B-4bit from $MODELS. Extra serve flags in $EXTRA.
B=$WORK/run/e$1; rm -rf $B; mkdir -p $B
KEY=$(LC_ALL=C tr -dc 'a-zA-Z0-9' < /dev/urandom | head -c 24); echo $KEY > $WORK/run/e$1.key; chmod 600 $WORK/run/e$1.key
printf '{"auth": {"api_key": "%s"}}' $KEY > $B/settings.json; chmod 600 $B/settings.json
cd /
nohup nice -n 5 $ENGINE serve --base-path $B --model-dir $MODELS --host 127.0.0.1 --port $1 --memory-guard-gb 0 $EXTRA > $WORK/run/e$1.log 2>&1 &
echo $! > $WORK/run/e$1.pid
sleep 2
curl -s -m 600 -X POST -H "Authorization: Bearer $KEY" http://127.0.0.1:$1/v1/models/Qwen3.5-9B-4bit/load; echo

# m3ultra-plain

48 requests from mail-samples.jsonl; engines: luoke (luoke-engine 0.1.0)

## concurrency 1

| | luoke |
|---|---|
| requests per minute | 35.5 |
| tokens out per second | 106.1 |
| first token, median s | 0.192 |
| per request, median s | 1.609 |
| tokens out, median | 171.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 2

| | luoke |
|---|---|
| requests per minute | 47.7 |
| tokens out per second | 142.4 |
| first token, median s | 0.313 |
| per request, median s | 2.242 |
| tokens out, median | 173.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 4

| | luoke |
|---|---|
| requests per minute | 57.0 |
| tokens out per second | 170.3 |
| first token, median s | 0.559 |
| per request, median s | 3.623 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 6

| | luoke |
|---|---|
| requests per minute | 56.55 |
| tokens out per second | 168.9 |
| first token, median s | 0.834 |
| per request, median s | 5.681 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 8

| | luoke |
|---|---|
| requests per minute | 65.79 |
| tokens out per second | 196.6 |
| first token, median s | 0.968 |
| per request, median s | 6.764 |
| tokens out, median | 173.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

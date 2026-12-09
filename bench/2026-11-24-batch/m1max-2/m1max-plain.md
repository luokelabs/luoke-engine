# m1max-plain

48 requests from mail-samples.jsonl; engines: luoke (luoke-engine 0.1.0)

## concurrency 1

| | luoke |
|---|---|
| requests per minute | 8.45 |
| tokens out per second | 25.2 |
| first token, median s | 1.194 |
| per request, median s | 6.794 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 2

| | luoke |
|---|---|
| requests per minute | 10.26 |
| tokens out per second | 30.6 |
| first token, median s | 1.37 |
| per request, median s | 11.427 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 4

| | luoke |
|---|---|
| requests per minute | 11.76 |
| tokens out per second | 35.1 |
| first token, median s | 2.69 |
| per request, median s | 19.032 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 6

| | luoke |
|---|---|
| requests per minute | 10.89 |
| tokens out per second | 32.5 |
| first token, median s | 4.168 |
| per request, median s | 31.958 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 8

| | luoke |
|---|---|
| requests per minute | 12.52 |
| tokens out per second | 37.1 |
| first token, median s | 4.409 |
| per request, median s | 34.687 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

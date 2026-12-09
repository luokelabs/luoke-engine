# m3ultra-plain

48 requests from mail-samples.jsonl; engines: luoke (luoke-engine 0.1.0)

## concurrency 1

| | luoke |
|---|---|
| requests per minute | 6.21 |
| tokens out per second | 18.6 |
| first token, median s | 0.669 |
| per request, median s | 10.595 |
| tokens out, median | 171.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 2

| | luoke |
|---|---|
| requests per minute | 24.17 |
| tokens out per second | 72.7 |
| first token, median s | 0.382 |
| per request, median s | 2.229 |
| tokens out, median | 174.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 4

| | luoke |
|---|---|
| requests per minute | 63.5 |
| tokens out per second | 189.5 |
| first token, median s | 0.501 |
| per request, median s | 3.413 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 6

| | luoke |
|---|---|
| requests per minute | 67.01 |
| tokens out per second | 200.4 |
| first token, median s | 0.812 |
| per request, median s | 4.962 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 8

| | luoke |
|---|---|
| requests per minute | 70.6 |
| tokens out per second | 210.6 |
| first token, median s | 0.979 |
| per request, median s | 6.199 |
| tokens out, median | 172.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

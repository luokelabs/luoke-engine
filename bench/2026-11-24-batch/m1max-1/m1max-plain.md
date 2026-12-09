# m1max-plain

48 requests from mail-samples.jsonl; engines: luoke (luoke-engine 0.1.0)

## concurrency 1

| | luoke |
|---|---|
| requests per minute | 11.17 |
| tokens out per second | 33.3 |
| first token, median s | 1.107 |
| per request, median s | 5.149 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 2

| | luoke |
|---|---|
| requests per minute | 10.8 |
| tokens out per second | 32.2 |
| first token, median s | 1.677 |
| per request, median s | 10.392 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 4

| | luoke |
|---|---|
| requests per minute | 13.29 |
| tokens out per second | 39.6 |
| first token, median s | 2.415 |
| per request, median s | 16.736 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 6

| | luoke |
|---|---|
| requests per minute | 13.76 |
| tokens out per second | 41.0 |
| first token, median s | 3.507 |
| per request, median s | 24.757 |
| tokens out, median | 174.5 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

## concurrency 8

| | luoke |
|---|---|
| requests per minute | 9.28 |
| tokens out per second | 27.5 |
| first token, median s | 5.483 |
| per request, median s | 44.169 |
| tokens out, median | 174.0 |
| tokens from the prefix cache, median | 881.0 |
| failed | 0 |

# warm-triage

2 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); on (luoke-engine 0.1.4)

## concurrency 1

| | off | on |
|---|---|---|
| requests per minute | 27.35 | 26.5 |
| tokens out per second | 76.6 | 74.0 |
| first token, median s | 0.581 | 0.766 |
| per request, median s | 2.193 | 2.264 |
| tokens out, median | 168.0 | 167.5 |
| tokens from the prefix cache, median | 561.5 | 561.5 |
| failed | 0 | 0 |

identical answers off and on: 1/2

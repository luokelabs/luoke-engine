# triage-c1-r2

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); on (luoke-engine 0.1.4)

## concurrency 1

| | off | on |
|---|---|---|
| requests per minute | 39.2 | 39.38 |
| tokens out per second | 98.8 | 99.1 |
| first token, median s | 0.17 | 0.169 |
| per request, median s | 1.514 | 1.488 |
| tokens out, median | 149.0 | 149.0 |
| tokens from the prefix cache, median | 971.0 | 971.0 |
| failed | 0 | 0 |

identical answers off and on: 15/16

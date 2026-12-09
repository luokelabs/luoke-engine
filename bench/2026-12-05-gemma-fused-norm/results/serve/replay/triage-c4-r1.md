# triage-c4-r1

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); on (luoke-engine 0.1.4)

## concurrency 4

| | off | on |
|---|---|---|
| requests per minute | 51.53 | 52.99 |
| tokens out per second | 129.7 | 133.3 |
| first token, median s | 0.623 | 0.62 |
| per request, median s | 4.075 | 3.897 |
| tokens out, median | 149.0 | 149.0 |
| tokens from the prefix cache, median | 971.0 | 971.0 |
| failed | 0 | 0 |

identical answers off and on: 12/16

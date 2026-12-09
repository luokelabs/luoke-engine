# triage-c4-r2

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); on (luoke-engine 0.1.4)

## concurrency 4

| | off | on |
|---|---|---|
| requests per minute | 51.29 | 53.06 |
| tokens out per second | 129.1 | 133.6 |
| first token, median s | 0.626 | 0.62 |
| per request, median s | 4.101 | 3.952 |
| tokens out, median | 149.0 | 149.0 |
| tokens from the prefix cache, median | 971.0 | 971.0 |
| failed | 0 | 0 |

identical answers off and on: 12/16

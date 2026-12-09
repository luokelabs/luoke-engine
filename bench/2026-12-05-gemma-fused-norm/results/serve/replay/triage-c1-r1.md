# triage-c1-r1

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); on (luoke-engine 0.1.4)

## concurrency 1

| | off | on |
|---|---|---|
| requests per minute | 40.29 | 41.62 |
| tokens out per second | 101.3 | 105.3 |
| first token, median s | 0.169 | 0.168 |
| per request, median s | 1.457 | 1.428 |
| tokens out, median | 149.0 | 150.0 |
| tokens from the prefix cache, median | 971.0 | 971.0 |
| failed | 0 | 0 |

identical answers off and on: 10/16

# triage-c8-r2

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 8

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 83.19 | 82.71 | 83.1 | 81.08 |
| tokens out per second | 206.8 | 208.5 | 207.0 | 204.4 |
| first token, median s | 1.006 | 1.004 | 1.031 | 1.012 |
| per request, median s | 5.411 | 5.41 | 5.43 | 5.46 |
| tokens out, median | 147.0 | 149.0 | 147.0 | 149.0 |
| tokens from the prefix cache, median | 881.0 | 881.0 | 881.0 | 881.0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 12/16

identical answers off and d2: 13/16

identical answers off and d3: 13/16

identical answers d1 and d2: 11/16

identical answers d1 and d3: 13/16

identical answers d2 and d3: 12/16

# triage-c1-r2

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 1

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 48.34 | 47.49 | 44.4 | 40.51 |
| tokens out per second | 120.1 | 119.3 | 110.8 | 102.0 |
| first token, median s | 0.19 | 0.189 | 0.192 | 0.191 |
| per request, median s | 1.24 | 1.288 | 1.345 | 1.445 |
| tokens out, median | 147.0 | 147.0 | 147.0 | 147.0 |
| tokens from the prefix cache, median | 881.0 | 881.0 | 881.0 | 881.0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 12/16

identical answers off and d2: 13/16

identical answers off and d3: 12/16

identical answers d1 and d2: 12/16

identical answers d1 and d3: 12/16

identical answers d2 and d3: 11/16

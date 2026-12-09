# triage-c1-r1

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 1

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 51.72 | 49.41 | 46.31 | 43.38 |
| tokens out per second | 129.7 | 124.0 | 116.5 | 109.2 |
| first token, median s | 0.188 | 0.188 | 0.189 | 0.187 |
| per request, median s | 1.122 | 1.205 | 1.31 | 1.437 |
| tokens out, median | 147.0 | 147.0 | 147.0 | 147.0 |
| tokens from the prefix cache, median | 881.0 | 881.0 | 881.0 | 881.0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 13/16

identical answers off and d2: 14/16

identical answers off and d3: 12/16

identical answers d1 and d2: 13/16

identical answers d1 and d3: 13/16

identical answers d2 and d3: 12/16

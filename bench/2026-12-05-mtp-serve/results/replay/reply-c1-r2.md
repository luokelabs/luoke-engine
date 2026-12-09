# reply-c1-r2

8 requests from reply8.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 1

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 113.37 | 96.37 | 71.05 | 54.7 |
| tokens out per second | 82.2 | 69.9 | 51.7 | 39.7 |
| first token, median s | 0.183 | 0.179 | 0.181 | 0.179 |
| per request, median s | 0.496 | 0.537 | 0.823 | 0.881 |
| tokens out, median | 39.5 | 39.5 | 40.0 | 40.0 |
| tokens from the prefix cache, median | 39.0 | 39.0 | 39.0 | 39.0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 8/8

identical answers off and d2: 6/8

identical answers off and d3: 4/8

identical answers d1 and d2: 6/8

identical answers d1 and d3: 4/8

identical answers d2 and d3: 4/8

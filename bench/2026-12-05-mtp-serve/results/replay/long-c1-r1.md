# long-c1-r1

1 requests from long1.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 1

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 17.97 | 13.46 | 13.53 | 10.96 |
| tokens out per second | 121.9 | 94.7 | 85.0 | 72.1 |
| first token, median s | 0.106 | 0.105 | 0.107 | 0.097 |
| per request, median s | 3.339 | 4.458 | 4.433 | 5.476 |
| tokens out, median | 407 | 422 | 377 | 395 |
| tokens from the prefix cache, median | 0 | 0 | 0 | 0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 0/1

identical answers off and d2: 0/1

identical answers off and d3: 0/1

identical answers d1 and d2: 0/1

identical answers d1 and d3: 0/1

identical answers d2 and d3: 0/1

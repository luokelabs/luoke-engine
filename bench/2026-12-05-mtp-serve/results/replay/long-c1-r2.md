# long-c1-r2

1 requests from long1.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 1

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 17.95 | 13.06 | 13.45 | 10.9 |
| tokens out per second | 121.7 | 91.9 | 84.5 | 71.7 |
| first token, median s | 0.107 | 0.109 | 0.104 | 0.097 |
| per request, median s | 3.343 | 4.594 | 4.462 | 5.507 |
| tokens out, median | 407 | 422 | 377 | 395 |
| tokens from the prefix cache, median | 0 | 0 | 0 | 0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 0/1

identical answers off and d2: 0/1

identical answers off and d3: 0/1

identical answers d1 and d2: 0/1

identical answers d1 and d3: 0/1

identical answers d2 and d3: 0/1

# triage-c8-r1

16 requests from triage16.jsonl; engines: off (luoke-engine 0.1.4); d1 (luoke-engine 0.1.4); d2 (luoke-engine 0.1.4); d3 (luoke-engine 0.1.4)

## concurrency 8

| | off | d1 | d2 | d3 |
|---|---|---|---|---|
| requests per minute | 82.35 | 81.7 | 81.57 | 80.8 |
| tokens out per second | 206.7 | 206.0 | 205.1 | 202.6 |
| first token, median s | 0.911 | 1.009 | 1.011 | 1.017 |
| per request, median s | 5.423 | 5.49 | 5.582 | 5.438 |
| tokens out, median | 149.0 | 149.0 | 149.0 | 148.5 |
| tokens from the prefix cache, median | 881.0 | 881.0 | 881.0 | 881.0 |
| failed | 0 | 0 | 0 | 0 |

identical answers off and d1: 14/16

identical answers off and d2: 12/16

identical answers off and d3: 13/16

identical answers d1 and d2: 13/16

identical answers d1 and d3: 14/16

identical answers d2 and d3: 13/16

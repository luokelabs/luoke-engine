
## Qwen3.5-9B-4bit

### Qwen3.5-9B-4bit: plain reads of the weight files (3 runs)

cold 0.90 s (6.59 GB/s), warm 0.59 s (10.04 GB/s), resident before [0.0, 0.0, 0.0] GiB

### Qwen3.5-9B-4bit: Metal shader cache of a new bundle id (run 0 empty)

| run | cache before (MB) | after (MB) | HTTP (s) | load (s) | graph | first pass | attention | draft cal | first TTFT | second TTFT | plain TTFT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 12.2 | 0.77 | 7.02 | 1.69 | 1.26 | 0.76 | 3.31 | 1.631 | 0.253 | 0.367 |
| 1 | 12.2 | 12.1 | 0.04 | 2.78 | 1.02 | 0.18 | 0.01 | 1.56 | 1.487 | 0.188 | 0.192 |
| 2 | 12.1 | 12.1 | 0.03 | 2.13 | 0.86 | 0.15 | 0.01 | 1.10 | 1.358 | 0.188 | 0.205 |

### Qwen3.5-9B-4bit: warm (3 runs; median, range)

| | median | range |
|---|---|---|
| weights in the file cache before (GiB) | 5.54 | 5.54–5.54 |
| process start -> HTTP answers (s) | 0.03 | 0.03–0.03 |
| load request (s) | 2.09 | 2.09–4.54 |
|   graph: tokenizer + build (s) | 0.83 | 0.83–0.99 |
|   first pass: 2-token generation (s) | 0.15 | 0.15–0.92 |
|   attention warm-up (s) | 0.01 | 0.01–0.48 |
|   draft calibration (s) | 1.10 | 1.10–2.15 |
|   read from disk during load (GB) | 0.00 | 0.00–0.00 |
| process start -> ready (s) | 2.12 | 2.11–4.58 |
| first mail request TTFT (s) | 1.31 | 1.31–1.33 |
| second mail request TTFT (s) | 0.19 | 0.19–0.19 |
| reload in the same process (s) | 2.03 | 2.02–2.04 |
|   graph (s) | 0.80 | 0.80–0.81 |
|   first pass (s) | 0.12 | 0.12–0.12 |
|   attention warm-up (s) | 0.01 | 0.00–0.01 |
|   draft calibration (s) | 1.10 | 1.09–1.10 |
| first request after reload TTFT (s) | 1.28 | 1.28–1.29 |

prompt/cached tokens of the first request: [(1030, 0), (1030, 0), (1030, 0)]
machine at start: [{'loadavg_1m': 13.35, 'gpu_util': 93}, {'loadavg_1m': 10.6, 'gpu_util': 87}, {'loadavg_1m': 9.02, 'gpu_util': 88}]

### Qwen3.5-9B-4bit: cold (3 runs; median, range)

| | median | range |
|---|---|---|
| weights in the file cache before (GiB) | 0.00 | 0.00–0.00 |
| process start -> HTTP answers (s) | 0.03 | 0.03–0.03 |
| load request (s) | 2.62 | 2.61–2.89 |
|   graph: tokenizer + build (s) | 1.12 | 1.11–1.21 |
|   first pass: 2-token generation (s) | 0.39 | 0.39–0.40 |
|   attention warm-up (s) | 0.01 | 0.01–0.01 |
|   draft calibration (s) | 1.10 | 1.10–1.26 |
|   read from disk during load (GB) | 4.72 | 4.71–4.72 |
| process start -> ready (s) | 2.66 | 2.64–2.92 |
| first mail request TTFT (s) | 1.32 | 1.30–1.46 |
| second mail request TTFT (s) | 0.19 | 0.19–0.23 |
| reload in the same process (s) | 2.11 | 2.10–2.25 |
|   graph (s) | 0.88 | 0.87–1.01 |
|   first pass (s) | 0.12 | 0.12–0.13 |
|   attention warm-up (s) | 0.01 | 0.01–0.01 |
|   draft calibration (s) | 1.10 | 1.10–1.11 |
| first request after reload TTFT (s) | 1.31 | 1.30–1.34 |

prompt/cached tokens of the first request: [(1030, 0), (1030, 0), (1030, 0)]
machine at start: [{'loadavg_1m': 7.94, 'gpu_util': 86}, {'loadavg_1m': 7.73, 'gpu_util': 88}, {'loadavg_1m': 8.91, 'gpu_util': 86}]

### Qwen3.5-9B-4bit: first request after a restart, prefix disk tier on / off

| | on | off |
|---|---|---|
| load (s) | 2.296 (2.28–2.36) | 2.348 (2.24–2.35) |
| first request TTFT (s) | 0.685 (0.68–0.70) | 1.410 (1.38–1.41) |
| first request prompt tokens | [1017, 1017, 1017] | [1017, 1017, 1017] |
| first request cached tokens | [881, 881, 881] | [0, 0, 0] |
| second request TTFT (s) | 0.217 (0.22–0.22) | 0.217 (0.22–0.22) |
| second request cached tokens | [881, 881, 881] | [881, 881, 881] |

prefix_disk status: [{'entries': 1, 'bytes': 80386679, 'limit_bytes': 1073741824}, {'entries': 1, 'limit_bytes': 1073741824, 'bytes': 80386679}, None, None, {'limit_bytes': 1073741824, 'entries': 1, 'bytes': 80386679}, {'bytes': 80386679, 'limit_bytes': 1073741824, 'entries': 1}, None]

### Qwen3.5-9B-4bit: the same request twice, prefix cache off (3 runs)

| request | TTFT ms, median | range (s) |
|---|---|---|
| plain_1 | 934 | 0.93–0.93 |
| plain_2 | 928 | 0.93–0.93 |
| schema_1 | 1367 | 1.35–1.37 |
| schema_2 | 925 | 0.92–0.93 |
| schema_other_mail | 926 | 0.92–0.93 |

disk read during the requests (MB): [0.0, 0.0, 0.0]

### Qwen3.5-9B-4bit: TTFT after idle (ms, median of 3)

| setting | 0 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| keep-warm 0 | 191 (0.19–0.22) | 268 (0.24–0.29) | 288 (0.29–0.29) | 286 (0.28–0.30) |
| keep-warm 0 + MLX residency refresh 1 s | 194 (0.19–0.22) | 236 (0.22–0.25) | 236 (0.23–0.24) | 243 (0.24–0.26) |
| keep-warm 2 (default) | 195 (0.19–0.22) | 236 (0.23–0.26) | 240 (0.23–0.24) | 245 (0.23–0.29) |

## gemma-4-26b-a4b-it-8bit

### gemma-4-26b-a4b-it-8bit: plain reads of the weight files (3 runs)

cold 4.54 s (6.16 GB/s), warm 1.84 s (15.20 GB/s), resident before [0.0, 0.0, 0.0] GiB

### gemma-4-26b-a4b-it-8bit: Metal shader cache of a new bundle id (run 0 empty)

| run | cache before (MB) | after (MB) | HTTP (s) | load (s) | graph | first pass | attention | draft cal | first TTFT | second TTFT | plain TTFT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 13.1 | 0.75 | 8.83 | 1.06 | 3.55 | 0.85 | 3.36 | 1.989 | 0.175 | 0.184 |
| 1 | 13.1 | 13.1 | 0.04 | 3.04 | 1.03 | 0.85 | 0.02 | 1.13 | 1.207 | 0.175 | 0.184 |
| 2 | 13.1 | 13.1 | 0.04 | 3.10 | 1.04 | 0.90 | 0.02 | 1.14 | 1.198 | 0.174 | 0.183 |

### gemma-4-26b-a4b-it-8bit: warm (3 runs; median, range)

| | median | range |
|---|---|---|
| weights in the file cache before (GiB) | 26.03 | 26.03–26.03 |
| process start -> HTTP answers (s) | 0.04 | 0.03–0.04 |
| load request (s) | 2.93 | 2.91–5.48 |
|   graph: tokenizer + build (s) | 0.99 | 0.98–1.01 |
|   first pass: 2-token generation (s) | 0.79 | 0.77–2.15 |
|   attention warm-up (s) | 0.02 | 0.02–0.03 |
|   draft calibration (s) | 1.14 | 1.12–2.30 |
|   read from disk during load (GB) | 0.00 | 0.00–0.00 |
| process start -> ready (s) | 2.96 | 2.96–5.52 |
| first mail request TTFT (s) | 1.18 | 1.17–1.61 |
| second mail request TTFT (s) | 0.17 | 0.17–0.18 |
| reload in the same process (s) | 2.52 | 2.51–2.53 |
|   graph (s) | 1.01 | 0.99–1.02 |
|   first pass (s) | 0.38 | 0.38–0.39 |
|   attention warm-up (s) | 0.02 | 0.01–0.02 |
|   draft calibration (s) | 1.11 | 1.11–1.11 |
| first request after reload TTFT (s) | 1.17 | 1.15–1.21 |

prompt/cached tokens of the first request: [(1127, 0), (1127, 0), (1127, 0)]
machine at start: [{'loadavg_1m': 8.68, 'gpu_util': 0}, {'loadavg_1m': 8.64, 'gpu_util': 0}, {'loadavg_1m': 8.48, 'gpu_util': 0}]

### gemma-4-26b-a4b-it-8bit: cold (3 runs; median, range)

| | median | range |
|---|---|---|
| weights in the file cache before (GiB) | 0.00 | 0.00–0.00 |
| process start -> HTTP answers (s) | 0.04 | 0.03–0.04 |
| load request (s) | 6.37 | 6.28–6.39 |
|   graph: tokenizer + build (s) | 1.00 | 0.97–1.04 |
|   first pass: 2-token generation (s) | 4.18 | 4.15–4.24 |
|   attention warm-up (s) | 0.02 | 0.02–0.02 |
|   draft calibration (s) | 1.13 | 1.13–1.14 |
|   read from disk during load (GB) | 24.99 | 24.99–24.99 |
| process start -> ready (s) | 6.40 | 6.32–6.43 |
| first mail request TTFT (s) | 1.18 | 1.15–1.20 |
| second mail request TTFT (s) | 0.17 | 0.17–0.17 |
| reload in the same process (s) | 2.52 | 2.49–2.53 |
|   graph (s) | 0.99 | 0.98–0.99 |
|   first pass (s) | 0.39 | 0.39–0.40 |
|   attention warm-up (s) | 0.02 | 0.01–0.02 |
|   draft calibration (s) | 1.12 | 1.11–1.12 |
| first request after reload TTFT (s) | 1.17 | 1.17–1.19 |

prompt/cached tokens of the first request: [(1127, 0), (1127, 0), (1127, 0)]
machine at start: [{'loadavg_1m': 9.06, 'gpu_util': 88}, {'loadavg_1m': 8.22, 'gpu_util': 89}, {'loadavg_1m': 8.03, 'gpu_util': 89}]

### gemma-4-26b-a4b-it-8bit: first request after a restart, prefix disk tier on / off

| | on | off |
|---|---|---|
| load (s) | 3.066 (3.01–3.44) | 3.035 (2.92–3.22) |
| first request TTFT (s) | 0.867 (0.84–0.89) | 1.209 (1.17–1.28) |
| first request prompt tokens | [1113, 1113, 1113] | [1113, 1113, 1113] |
| first request cached tokens | [971, 971, 971] | [0, 0, 0] |
| second request TTFT (s) | 0.188 (0.19–0.20) | 0.187 (0.18–0.20) |
| second request cached tokens | [971, 971, 971] | [971, 971, 971] |

prefix_disk status: [{'entries': 1, 'limit_bytes': 1073741824, 'bytes': 218753663}, {'entries': 1, 'limit_bytes': 1073741824, 'bytes': 218753663}, None, None, {'limit_bytes': 1073741824, 'entries': 1, 'bytes': 218753663}, {'limit_bytes': 1073741824, 'bytes': 218753663, 'entries': 1}, None]

### gemma-4-26b-a4b-it-8bit: the same request twice, prefix cache off (3 runs)

| request | TTFT ms, median | range (s) |
|---|---|---|
| plain_1 | 640 | 0.64–0.64 |
| plain_2 | 633 | 0.63–0.63 |
| schema_1 | 1148 | 1.14–1.17 |
| schema_2 | 624 | 0.62–0.62 |
| schema_other_mail | 624 | 0.62–0.62 |

disk read during the requests (MB): [0.0, 0.0, 0.0]

### gemma-4-26b-a4b-it-8bit: TTFT after idle (ms, median of 3)

| setting | 0 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| keep-warm 0 | 180 (0.17–0.18) | 404 (0.21–0.43) | 445 (0.44–0.46) | 448 (0.43–0.47) |
| keep-warm 0 + MLX residency refresh 1 s | 180 (0.17–0.18) | 224 (0.22–0.23) | 223 (0.22–0.22) | 221 (0.22–0.22) |
| keep-warm 2 (default) | 179 (0.17–0.19) | 229 (0.22–0.41) | 223 (0.22–0.23) | 226 (0.22–0.23) |

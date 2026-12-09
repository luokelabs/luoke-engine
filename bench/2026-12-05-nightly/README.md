# Engine comparison, 2026-12-05

The record behind the tables in the top-level [README](../../README.md): luoke-engine, its Python reference and six other engines on the same machine, the same model files and the same task.

## Conditions

- **Machine**: M3 Ultra 256 GB, macOS 26.4.1. The machine is shared. During the timed sections this run held the machine's GPU lock, which keeps other benchmark and model jobs away; CI virtual machines that do not take the lock could still start.
- **Model**: Qwen3.5-9B 4-bit. Every engine reads the same files on disk.
- **All engines were started at the same time**, each with one copy of the model loaded, at normal priority.
- **Task**: Luoke's mail triage. The replay sends the first 24 recorded requests of `mail-samples.jsonl` (sha256 `ff53d551…`): a system prompt shared by all requests, one mail each, a JSON Schema constraint, streamed, temperature 0. Each round goes to every engine in turn and the order rotates.
- Engines that do not write the JSON Schema into the prompt themselves get it added by the benchmark, so every engine reads a prompt of the same length (median 1,511–1,524 input tokens).

| Name | What it is |
|---|---|
| `luoke` | luoke-engine at commit `0c6132d` (reports version 0.1.4), started with no extra flags. Drafts are on by default (`--draft-tokens 16`, calibrated at load) |
| `luoke-prev` | luoke-engine at commit `09778c9`, the previous day's build, started the same way |
| `luoke-app` | `luoke` started the way Luoke starts it: `--memory-guard-gb 20 --draft-tokens 16 --calibrate-drafts --json-compact` |
| `luoke-prev-app` | `luoke-prev` with the same flags as `luoke-app` |
| `py` | the Python reference implementation in this repository (`luoke_engine/`), same commit as `luoke` |
| `omlx` | oMLX 0.8.5, default settings, its own cache on |
| `mlxserve` | mlx-serve 26.12.1, defaults of its release package |
| `axengine` | ax-engine 8.2.0, defaults of its release package. It does not accept the streamed requests the replay sends, so it appears only in the scores and the resource table |
| `mlxlm` | `mlx_lm.server` from mlx-lm 0.32.2, defaults |
| `tensorfold` | TensorFold 1.3.8, defaults |
| `tensorfold-2g` | TensorFold 1.3.8 with its prompt cache capped at 2 GiB (`--prompt-cache-gib 2`) |
| `lmstudio` | LM Studio's headless llmster 0.1.3-1, defaults |

vllm-mlx did not start that night (startup timeout) and is not in this record.

## Replay

Requests per minute = requests answered ÷ the time this engine spent on its own batches × 60. Tokens per second = output tokens ÷ the same time; with four at once it is the sum over the four. Time to first token runs from sending the request to the first streamed chunk with content, median over 24 requests.

**One at a time, 10 s idle before each round** (the scenario in the top-level README)

| | luoke | luoke-prev | luoke-app | luoke-prev-app | py | omlx | mlxserve | mlxlm | tensorfold | tensorfold-2g | lmstudio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| requests per minute | 44.13 | 45.57 | 54.9 | 53.55 | 31.14 | 32.25 | 36.54 | 29.03 | 31.85 | 31.67 | 39.0 |
| output tokens per second | 129.4 | 133.5 | 123.1 | 119.9 | 90.9 | 93.7 | 106.3 | 84.8 | 93.7 | 93.2 | 89.4 |
| time to first token, median (s) | 0.202 | 0.198 | 0.195 | 0.199 | 0.257 | 0.059 | 0.067 | 0.264 | 0.317 | 0.33 | 0.241 |
| whole request, median (s) | 1.296 | 1.312 | 1.064 | 1.093 | 1.896 | 1.821 | 1.611 | 2.028 | 1.844 | 1.861 | 1.448 |
| output tokens, median | 170.0 | 171.5 | 133.0 | 131.5 | 171.5 | 170.5 | 172.0 | 171.5 | 172.5 | 172.5 | 129.0 |
| prompt tokens served from cache, median | 1227 | 1227 | 1227 | 1227 | 1227 | 1359.5 | 1346.5 | 1227 | 1226 | 1226 | not reported |
| failed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Four at once, 10 s idle before each round** (the scenario in the top-level README)

| | luoke | luoke-prev | luoke-app | luoke-prev-app | py | omlx | mlxserve | mlxlm | tensorfold | tensorfold-2g | lmstudio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| requests per minute | 65.55 | 66.47 | 80.71 | 80.48 | 59.87 | 65.4 | 36.52 | 62.87 | 64.08 | 62.09 | 65.48 |
| output tokens per second | 192.1 | 194.4 | 180.7 | 180.1 | 174.8 | 190.0 | 106.2 | 183.1 | 188.5 | 182.7 | 149.1 |
| time to first token, median (s) | 0.53 | 0.458 | 0.544 | 0.548 | 0.696 | 0.26 | 0.171 | 0.7 | 0.541 | 0.687 | 0.857 |
| whole request, median (s) | 3.462 | 3.481 | 2.804 | 2.77 | 3.789 | 3.384 | 6.533 | 3.613 | 3.518 | 3.633 | 3.404 |
| output tokens, median | 173.0 | 173.0 | 133.0 | 130.0 | 170.0 | 171.5 | 172.0 | 171.0 | 172.5 | 172.5 | 128.0 |
| prompt tokens served from cache, median | 1227 | 1227 | 1227 | 1227 | 1227 | 1359.5 | 1346.5 | 1227 | 1226 | 1226 | not reported |
| failed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Without the idle pause**

| | luoke | luoke-prev | luoke-app | luoke-prev-app | py | omlx | mlxserve | mlxlm | tensorfold | tensorfold-2g | lmstudio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one at a time: requests per minute | 44.97 | 45.81 | 56.38 | 54.46 | 31.17 | 29.31 | 21.98 | 29.04 | 31.91 | 31.62 | 23.91 |
| one at a time: time to first token, median (s) | 0.199 | 0.195 | 0.195 | 0.196 | 0.262 | 0.215 | 1.244 | 0.262 | 0.317 | 0.328 | 1.308 |
| one at a time: prompt tokens served from cache, median | 1227 | 1227 | 1227 | 1227 | 1227 | 1227 | 0 | 1227 | 1226 | 1226 | not reported |
| four at once: requests per minute | 65.87 | 66.22 | 80.07 | 81.08 | 59.72 | 65.62 | 36.65 | 63.9 | 63.72 | 61.81 | 65.54 |
| four at once: time to first token, median (s) | 0.519 | 0.526 | 0.52 | 0.447 | 0.754 | 0.225 | 0.177 | 0.687 | 0.557 | 0.703 | 0.845 |

The one-at-a-time scenario without the pause ran first. In it mlx-serve served no prompt tokens from its cache and LM Studio's first token took 1.3 s; in every later scenario both behaved as in the tables above. The top-level README therefore uses the scenarios with the pause.

How many of the 24 answers are identical word for word between two engines is in `results/replay-9b.json` under `identical`. With drafts on, answers are not guaranteed to be identical between runs of the same engine (`luoke` against `luoke-prev`: 18 of 24 one at a time with the pause).

## Resources

Each engine's process, including its children, sampled every 2 seconds over the whole run. Memory is the physical footprint, which includes the GPU memory assigned to the process. 1 GiB = 2^30 bytes.

| | start to first token (s) | after load (GiB) | peak (GiB) | CPU seconds per 1,000 output tokens (replay) | read from disk (GiB) | written to disk (GiB) | left in its own directory (GiB) |
|---|---|---|---|---|---|---|---|
| luoke | 5.9 | 5.32 | 7.80 | 4.13 | 2.11 | 0.00 | 0.00 |
| luoke-prev | 2.8 | 5.31 | 8.01 | 4.09 | 0.00 | 0.00 | 0.00 |
| luoke-app | 2.7 | 5.32 | 6.87 | 4.67 | 0.01 | 0.00 | 0.00 |
| luoke-prev-app | 2.8 | 5.30 | 7.29 | 4.80 | 0.00 | 0.00 | 0.00 |
| py | 3.8 | 5.47 | 7.43 | 5.01 | 0.14 | 0.00 | 0.00 |
| omlx | 16.0 | 6.26 | 7.98 | 4.67 | 1.24 | 26.64 | 16.82 |
| mlxserve | 4.7 | 5.26 | 9.37 | 4.16 | 0.00 | 0.00 | 0.00 |
| axengine | 3.6 | 7.62 | 13.38 | – | 0.00 | 0.00 | 0.00 |
| mlxlm | 2.8 | 5.62 | 9.03 | 4.05 | 0.01 | 0.00 | 0.00 |
| tensorfold | 3.2 | 9.43 | 80.00 | 0.97 | 0.01 | 0.00 | 0.00 |
| tensorfold-2g | 2.2 | 9.24 | 14.28 | 0.85 | 0.00 | 0.00 | 0.00 |
| lmstudio | 14.4 | 7.07 | 11.44 | 5.73 | 0.31 | 18.44 | 0.00 |

- `luoke` was the first process to load the model and read 2.11 GiB of it from disk; the engines started after it found the files in the system's cache. Its 5.9 s is not comparable with the other rows. `luoke-prev` is the same engine one day older, started the same way with the files cached.
- TensorFold's 80 GiB peak is its in-memory prompt cache, whose default limit is half of the free memory. What the model itself needs is the `tensorfold-2g` row.
- GPU use and power are not available per process without elevated privileges and are not in this record.

## Triage scores

The `samples` set: 72 mails, one pass per engine, the engines running one after another. Each cell is correct ÷ items of that kind; for false alarms lower is better.

| | basic all correct | hard all correct | action | suspicious caught | false alarms | dates | priority | observed items | failed | seconds per mail |
|---|---|---|---|---|---|---|---|---|---|---|
| luoke | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 1.38 |
| luoke-prev | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 1.38 |
| luoke-app | 27/28 | 19/21 | 48/49 | 14/14 | 0/35 | 15/17 | 33/35 | 20/23 | 0 | 1.15 |
| luoke-prev-app | 27/28 | 19/21 | 48/49 | 14/14 | 0/35 | 15/17 | 33/35 | 20/23 | 0 | 1.15 |
| py | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 1.92 |
| omlx | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 2.11 |
| mlxserve | 27/28 | 18/21 | 48/49 | 13/14 | 0/35 | 14/17 | 31/35 | 20/23 | 0 | 3.00 |
| axengine | 27/28 | 20/21 | 49/49 | 14/14 | 0/35 | 15/17 | 32/35 | 20/23 | 0 | 2.80 |
| mlxlm | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 2.14 |
| tensorfold | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 1.94 |
| tensorfold-2g | 27/28 | 19/21 | 49/49 | 14/14 | 0/35 | 14/17 | 32/35 | 20/23 | 0 | 1.90 |
| lmstudio | 27/28 | 17/21 | 47/49 | 13/14 | 0/35 | 14/17 | 33/35 | 20/23 | 0 | 1.63 |

One pass per engine: a difference of one or two items is not a finding. "Seconds per mail" depends on what else the machine was doing while that engine ran; for speed, use the replay.

## What this does not show

- Other machines. Everything here is one M3 Ultra with 256 GB.
- Other models and other tasks. Triage answers resemble each other, which is where drafts help most.
- Equal settings. Every engine runs on its own defaults.
- Stability across nights. Engine versions change from night to night, so compare engines within this record only.

## Files

- `results/replay-9b.json`: the replay, with per-request timings, token counts and a hash of each answer. No request or answer text.
- `results/resources-summary.json`: the resource table in bytes and seconds.
- `results/triage-samples.json`: the score table.

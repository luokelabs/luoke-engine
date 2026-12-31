# Running Luoke Engine

[English](usage.md) | [简体中文](usage.zh-CN.md)

How to start the engine, talk to it, and use its other commands. The full interface is in [contract.md](contract.md) (HTTP) and [workers.md](workers.md) (worker processes), both in Chinese.

## The menu bar app

The quickest way to a running engine, with no terminal.

1. **Get the app.** Unzip `LuokeEngine-<version>.app.zip` from a release, or build it yourself: `tools/package.sh <output directory>` leaves `LuokeEngine.app` there. The app in a release is signed and notarized (from 0.1.11 on), so macOS only asks you once whether to open it. If it refuses to, as it does with 0.1.10, allow the app under System Settings → Privacy & Security.
2. **Double-click it.** A spiral appears in the menu bar and the engine starts on `127.0.0.1:8000` (another free port if 8000 is taken). Its files live in `~/Library/Application Support/LuokeEngine`: the API key in `settings.json`, the models in `models/`, the log in `logs/`.
3. **Download a model.** Open Settings… from the menu, go to Models, and press the download button next to a Qwen4. It is about 29 GB for the 3-bit one and 33 GB for the 4-bit one; a download that is interrupted resumes where it stopped.
4. **Load it.** Press play on the model's row. Pin it and it loads by itself the next time the app starts.
5. **Connect a client.** On the Server page, copy the address and the API key into any OpenAI-compatible client: the base URL is `http://127.0.0.1:8000/v1`, the model id is the model's name as shown on the Models page.

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/en-dark/window-models.png"><img src="images/app/en-light/window-models.png" width="640" alt="The Models page"></picture>
</p>

The Server and Memory pages change how the engine is started (port, concurrent requests, memory limit, caches, maximum context). A change takes effect when you restart the engine with the button on the Server page: it turns coral while a change is waiting.

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/en-dark/window-server.png"><img src="images/app/en-light/window-server.png" width="400" alt="The Server page"></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="images/app/en-dark/window-memory.png"><img src="images/app/en-light/window-memory.png" width="400" alt="The Memory page"></picture>
</p>

The Diagnostics page shows tokens per second over the last two minutes and has a diagnostics report to copy when something goes wrong.

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/en-dark/window-diagnostics.png"><img src="images/app/en-light/window-diagnostics.png" width="640" alt="The Diagnostics page"></picture>
</p>

Models you already have work too: put an MLX checkpoint of a [supported architecture](../README.md#supported-models) into the model folder (the folder button on the Models page opens it).

## Quick start

From a terminal, on an Apple Silicon Mac with macOS 26.2 or later.

```sh
# 1. Install: Homebrew or Nix puts the released executable on your PATH
brew install luokelabs/tap/luoke-engine
#   or: nix profile install github:luokelabs/nix#luoke-engine
#   or build it: tools/rt_build.sh leaves rt/target/release/luoke-engine (see development.md)

# 2. Chat. The first time, this offers to download the model (28.7 GB), then loads it
luoke-engine run qwen4-3bit
```

```console
$ luoke-engine run qwen4-3bit "Describe Hangzhou in one sentence."
$ luoke-engine models          # what you have and what you can download
$ luoke-engine pull qwen4-4bit # download without chatting
$ luoke-engine rm qwen4-4bit   # move a model to the Trash
```

`run` with a prompt answers once and exits; without one it is a chat, ended by `/bye` or Ctrl-D. A prompt can also come from standard input (`cat notes.txt | luoke-engine run qwen4-3bit`). `--thinking` lets the model think first, `--max-tokens N` caps the answer (2048 by default), `--yes` downloads without asking.

To use the engine from other programs, start the server and leave it running:

```sh
luoke-engine serve             # http://127.0.0.1:8000/v1
luoke-engine key               # the API key to give your client
```

Any OpenAI-compatible client works: the base URL is `http://127.0.0.1:8000/v1`, the model is `qwen4-3bit`. With curl:

```sh
KEY=$(luoke-engine key)
curl -s -X POST -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/models/qwen4-3bit/load
curl -s -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" http://127.0.0.1:8000/v1/chat/completions -d '{
  "model": "qwen4-3bit",
  "messages": [{"role": "user", "content": "Describe Hangzhou in one sentence."}],
  "max_tokens": 128,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

While a server is running (this one or the menu bar app), `luoke-engine run` talks to it, so the model stays loaded between runs. With no server, each `run` loads the model itself and exits when it is done; nothing is left running.

These commands and the menu bar app share one folder, `~/Library/Application Support/LuokeEngine`: the key in `settings.json`, the models in `models/`. A model downloaded in the app is there for the command line and the other way round. The two downloadable models have short names, `qwen4-3bit` (`Qwen4-35B-A3B-oQ3e-mtp`) and `qwen4-4bit` (`Qwen4-35B-A3B-oQ4e-mtp`). Your own MLX checkpoints of a [supported architecture](../README.md#supported-models) go under `models/` and are called by their directory name.

To keep the key and the models somewhere else, give `serve` every path yourself; then it fills in nothing:

```sh
luoke-engine serve --base-path <directory with settings.json> --model-dir <models> \
    --host 127.0.0.1 --port 8080 --memory-guard-gb 0
```

`settings.json` is `{"auth": {"api_key": "..."}}`, mode 0600. For a one-off answer from a model directory anywhere, with timings, use `luoke-engine generate --model-dir <model directory> --user "..."`.

The chat endpoint follows the OpenAI chat completions shape (streaming, `response_format` with a JSON Schema, tools). Every field it accepts is listed in [docs/contract.md](contract.md) §4.

## Commands

```
luoke-engine run <model> [prompt]       # chat, or answer one prompt; offers to download a model you do not have
luoke-engine models                     # the models you have and can download
luoke-engine pull <model>               # download a model
luoke-engine rm <model>                 # move a model to the Trash
luoke-engine key                        # print the API key
luoke-engine serve                      # the server, with the default folder and port 8000
luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G
luoke-engine generate --model-dir <model directory> --user "Describe Hangzhou in one sentence."
luoke-engine score-worker <model directory>      # scoring worker: one request line on stdin, one reply line on stdout, no port
luoke-engine embed-worker <model directory>      # embedding worker (EmbeddingGemma 2; --media accepts images and audio), line-based too
luoke-engine transcribe-worker <model directory> # transcription worker (Qwen3-ASR), line-based too
luoke-engine inspect <model directory>
luoke-engine bench [--model-dir M]               # memory bandwidth, and with a model: prefill, first token, decode speed against the bandwidth ceiling
luoke-engine selftest                            # a small matrix product on the GPU, checked against the expected result
luoke-engine --version
```

The `serve` flags that are part of the interface are listed in [docs/contract.md](contract.md). A few more are not part of it: they are off by default, Luoke's controller does not pass them, and they are meant for programs that start the engine themselves. Details and measurements are in [rt/README.md](../rt/README.md) (in Chinese).

| Flag | What it does |
|---|---|
| `--qwen4-embedding-in-files` | Qwen4's input embedding table stays in the weight files and only the rows of each step's tokens are read: 0.5 GB less memory for Qwen4-35B-A3B, the same tokens. The memory ceiling and `/v1/status` count it out |
| `--prompt-mlx-cache-mb N` | While a step reads prompts, MLX keeps at most N MB of freed buffers for reuse (`0` keeps none): a lower peak while long prompts are read, at a small cost in prompt speed. Decoding steps are not affected |
| `--qwen4-mtp-rows N` | Qwen4's multi-token prediction layer scores N tokens instead of the whole vocabulary (`all`, the default). The tokens given out do not change; decoding is faster on machines where that layer's output is a large part of a step |
| `--keep-alive-s N` | While no request comes, the model reads one token every second, until N seconds after the last request, so that the GPU does not slow down. On an M3 Ultra 256 GB with Qwen4-35B-A3B, a short request 5 or 30 seconds after the last one got its first token in about 110 ms instead of 181–189 ms, for 7% of one processor core during those N seconds; the answers do not change. `0`, the default, computes nothing while idle. Not done for Qwen4 with its experts in files, where it does not help. While it runs, `/v1/status` has a `keep_alive` entry for the model |
| `--prefix-point-spacing N` | Minimum spacing of N tokens (rounded up to 32-token blocks) between prefix-cache snapshot cuts while reading a prompt (`0`, the default, keeps every cut). On 16 GB machines with Qwen4 experts mapped from disk, merging short cuts avoids redundant full-layer disk scans on cold prompts and multi-turn short histories and saves snapshot memory; system prompts shorter than N tokens are not cached separately. Caching on vs off remains identical for a given N |

The first two are for small machines. MLX RT measured them on an M6 32 GB with its own example server (not the engine): Qwen4-35B-A3B with the experts in files and 4 GiB of them kept, one cold prompt of 20,000 tokens, the process peaked at 7.80 GB and decoded 45.6 tokens/s without them, and at 5.87 GB [5.81–5.88] and 45.8 tokens/s with both (a 64 MiB bound and the table in the files). The engine's own check on an M6 is still to do; what it does on an M3 Ultra is in [rt/README.md](../rt/README.md).

The prefix cache is persisted to disk by default: states are written under `<base-path>/prefix-cache/` when they are pushed out of memory, when a model is unloaded and when the engine stops, so a conversation picks up where it was after a restart. Without the flag the limit is derived from the free disk space (and nothing is written when there is too little); `serve --prefix-disk-mb N` sets the limit per model, and `--prefix-disk-mb 0` turns it off and deletes the directory. Treat those states as being as sensitive as the prompts themselves. What is stored, when it is cleared, and what it does and does not protect against: [docs/contract.md](contract.md) §6.

## Features

| | |
|---|---|
| **Batching** | Requests that arrive together are decoded in one batch. Long prompts are read a chunk at a time (`--prefill-step-size`), and the other requests decode between chunks |
| **Prefix cache** | The state at message boundaries is kept in memory, so a shared system prompt is computed once. Persisted to disk by default (`--prefix-disk-mb`), so it survives a restart |
| **Speculative decoding** | Under a JSON constraint, earlier answers to the same task serve as drafts, on by default (`--draft-tokens 16`); Qwen4 also uses its own multi-token prediction layer (`--no-qwen4-mtp` turns it off). See [docs/contract.md](contract.md) §6 and §1 |
| **JSON constraints** | `response_format` with a JSON Schema, enforced during decoding. `--json-compact` drops the whitespace |
| **Tool calls and thinking** | Tool calls for Qwen4; thinking switched per request through `chat_template_kwargs` |
| **Images** | In chat for Qwen4 when the weights include the vision part, with an image feature cache; the vision encoder is read when the first image arrives |
| **Reading probabilities** | `POST /v1/decisions` answers multiple-choice and yes/no questions by reading token probabilities instead of generating text |
| **Workers** | Scoring, embedding (text, images, audio) and transcription as line-based processes that open no port |
| **Neural Engine** | Text embedding can run on the Neural Engine through data-only plugins pinned by hash. See [Backends](#backends) |
| **Memory limits** | A ceiling set by the controller; a model that does not fit is refused with `507`, and so is a prompt that does not fit. Qwen4's experts can stay in files and be memory-mapped (`--qwen4-experts-dir`), which keeps far less in memory |

Luoke's controller (Luoke Core) starts the engine. Scheduling, priorities and the memory guard live in the controller; the engine handles what happens inside a model.

## Backends

Everything runs on the GPU (MLX) by default. The embedding worker can compute text embeddings on the Neural Engine instead, which is off by default:

```
luoke-engine embed-worker <model directory> --backend ane --plugin <plugin directory> --plugin-sha256 <SHA-256 of the manifest>
```

The scoring and transcription workers accept the same flags, check the plugin and load its functions, but still compute on the GPU: their adapters are not connected yet (see [rt/README.md](../rt/README.md), in Chinese).

<details>
<summary>How Neural Engine plugins behave</summary>

- A plugin is a directory of data only: `plugin.json` (the manifest, with a hash for every file), `ane.json` (the functions per bucket and their input shapes) and `model.mlmodelc` (the compiled Core ML model). The code that reads it is compiled into the engine (`rt/src/plugin.rs`, `ane.rs`, `ane_embed.rs`); the engine loads no code from a plugin. The checks before loading are described in [docs/plugins.md](plugins.md). `tools/plugin_manifest.py` generates the manifest.
- It requires macOS 27 or later.
- When the Neural Engine cannot be used (no plugin given, the manifest or a file does not match, the system is too old, the plugin is on the revocation list), the worker stays on the GPU and the `ane` field of its `ready` line gives the reason.
- Functions load in the background. The first time, the system compiles them for the Neural Engine, which takes from a few minutes to over ten; after that they are cached. `ane_functions` in `ping` reports how many are loaded. Requests that arrive before compilation finishes, or that do not fit (text or context too long), go to the GPU.
- The `path` field of every reply says which path served it: `builtin`, or `plugin-name@version`.
- After 3 Neural Engine errors within 10 minutes, the process uses the GPU from then on.
- Results match the GPU path in substance but not bit for bit: embeddings differ by a few ten-thousandths in cosine; scoring picks the same best candidate, with log probabilities a few tenths apart.

</details>

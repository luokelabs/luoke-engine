<div align="center">

# Luoke Engine

**The on-device inference engine behind [Luoke](https://luoke.ai): a single Rust binary on MLX<br>that serves a short list of models fast, and nothing else.**

[![Version](https://img.shields.io/badge/version-0.1.14-blue)](https://github.com/luokelabs/luoke-engine)
[![License](https://img.shields.io/github/license/luokelabs/luoke-engine)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%2026.2%2B%20%C2%B7%20Apple%20Silicon-lightgrey)](docs/development.md)
[![Rust](https://img.shields.io/badge/Rust-1.97-orange?logo=rust&logoColor=white)](rt/rust-toolchain.toml)
[![MLX](https://img.shields.io/badge/built%20on-MLX-black)](https://crates.io/crates/mlx-rt)
[![Last commit](https://img.shields.io/github/last-commit/luokelabs/luoke-engine)](https://github.com/luokelabs/luoke-engine/commits/main)

[English](README.md) · [简体中文](README.zh-CN.md)

[Website](https://luoke.ai) · [Getting started](docs/usage.md) · [Benchmarks](bench/2026-12-05-nightly/) · [Roadmap](docs/roadmap.md) · [Interface](docs/contract.md) · [Issues](https://github.com/luokelabs/luoke-engine/issues)

</div>

The engine listens on loopback only, requires an API key, never goes online, and has no web interface. Its menu bar app can fetch the supported Qwen4 checkpoints from Hugging Face when you ask it to; nothing else is downloaded. Luoke's controller (Luoke Core) starts it and owns scheduling, priorities and the memory guard. The engine handles what happens inside a model: generation, batching, the prefix cache, JSON constraints, tool calls and reading probabilities.

## The menu bar app

`LuokeEngine.app` runs the engine without a terminal. Double-click it and a shell with a gear on its back appears in the menu bar: the engine is serving on `127.0.0.1:8000`, with an API key it generated for you. Everything else is in one settings window, in English or Chinese, light or dark.

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/en-dark/window-models.png"><img src="docs/images/app/en-light/window-models.png" width="640" alt="The Models page: a downloaded Qwen4 that is loaded and pinned, and another one downloading"></picture>
</p>

- **Models.** Download a supported Qwen4 checkpoint from Hugging Face with one click: every file is pinned to a commit and checked against a SHA-256 before the model shows up. Load, unload, pin a model to load at launch, or move it to the Trash.
- **Server.** The port, how many requests run at once, and the address and API key to copy into any OpenAI-compatible client.
- **Memory.** What the engine is using right now, how much of Qwen4's experts stays in memory (the rest is read from files), the prefix cache in memory and on disk, the maximum context.
- **Diagnostics.** Tokens per second over the last two minutes, time to first token, failures, the log, and a diagnostics report to copy (it contains no key and no request or answer text).

| | |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/en-dark/window-diagnostics.png"><img src="docs/images/app/en-light/window-diagnostics.png" width="400" alt="The Diagnostics page: tokens per second and the last two minutes as a chart"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/en-dark/window-memory.png"><img src="docs/images/app/en-light/window-memory.png" width="400" alt="The Memory page: memory in use, the limit and the caches"></picture> |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/en-dark/window-server.png"><img src="docs/images/app/en-light/window-server.png" width="400" alt="The Server page: port, concurrent requests and the API key"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/en-dark/window-general.png"><img src="docs/images/app/en-light/window-general.png" width="400" alt="The General page: language and launch options"></picture> |

The menu shows what is happening without opening the window: the model in memory, the requests in progress with their token counts, and the speed next to the icon. How to get the app and connect a client: [docs/usage.md](docs/usage.md#the-menu-bar-app).

## What it does

- **Batches requests that arrive together**, and reads long prompts a chunk at a time, with the other requests decoding between chunks.
- **Keeps a prefix cache**, so a system prompt shared by many requests is computed once.
- **Decodes speculatively without a draft model**: under a JSON constraint, earlier answers to the same task serve as drafts, and Qwen4 also uses the multi-token prediction layer that ships in its weights.
- **Constrains output to a JSON Schema** during decoding, and supports tool calls, images in chat, and reading answer probabilities without generating text.
- **Runs scoring, embedding and transcription** as worker processes that open no port; text embedding can run on the Neural Engine.
- **Has a contract test suite** that talks HTTP only (`contract/`); the models, batching and prefix cache come from [mlx-rt](https://crates.io/crates/mlx-rt).

## Status

Version **0.1.14** (2027-01-01). Luoke's development builds run on a tagged Luoke Engine release in place of oMLX.

The engine is implemented in `rt/` (Rust, on mlx-rt). Releases up to 0.1.7 were a Swift implementation on mlx-swift; its code is in the git history (commit `c08b7ed` and earlier). The two implementations are compared on the same machines in [bench/2026-12-21-rt-acceptance/](bench/2026-12-21-rt-acceptance/README.md) and [bench/2026-12-22-rt-vs-swift-why/](bench/2026-12-22-rt-vs-swift-why/README.md) (in Chinese).

Qwen4-35B-A3B on an M6 32 GB with only part of the expert weights resident, on the 100 chat prompts of [SiliconBench](https://github.com/WindChimeRan/SiliconBench) (measured with 0.1.9, 2026-12-30):

| | 100 prompts, one at a time | eight at once | median time to first token, eight at once | peak process footprint |
|---|---|---|---|---|
| **Luoke Engine**, 4 GB expert cap | **244.7 s** | **150.9 s** | **1.07 s** | **5.33–7.10 GB** |
| Strata 0.2.44, Compact pack | 260.9 s | 260.5 s | 13.29 s | 8.46–8.52 GB |
| oMLX 0.8.10.dev1, 8.59 GB of experts resident | 272.2 s | 306.7 s | 7.57 s | 16.88–19.82 GB |
| oMLX 0.8.10.dev1, 4.29 GB of experts resident | 542.2 s | 548.1 s | 15.75 s | 14.34–23.73 GB |

This is one machine, one model and one prompt set, with one run per cell. Luoke Engine and oMLX read the same model files; Strata uses its own pack, and answer quality was not compared. On the multi-turn set with tool calls, one at a time, oMLX with 8.59 GB resident is fastest: 535.3 s against 605.3 s for Luoke Engine; four at once it is 742.1 s against 460.1 s. Conditions and every number are in [bench/2026-12-30-capped-experts-siliconbench/](bench/2026-12-30-capped-experts-siliconbench/README.md) (in Chinese).

The Swift implementation of 0.1.7 was compared with oMLX, mlx-serve, mlx_lm.server and LM Studio on an M3 Ultra 256 GB (mail triage, Qwen3.5-9B) in [bench/2026-12-05-nightly/](bench/2026-12-05-nightly/); the current implementation has not been re-measured against that table.

## Supported models

| Architecture | Example | Used for |
|---|---|---|
| Qwen4 (mixture of experts) | Qwen4-35B-A3B | chat: images, thinking, tool calls |
| Qwen3.5 | Qwen3.5-0.8B-Base 4-bit | scoring worker |
| Qwen3-ASR | | transcription worker |
| EmbeddingGemma 2 | | embedding worker: text, images, audio |

Chat is built for Qwen4 only: Qwen3.5 and Gemma 4 chat models load, but their thinking is not separated from the answer, their tool calls are not parsed, and Qwen3.5 takes no images. An architecture that is not recognized is rejected at load. What comes next is in the [roadmap](docs/roadmap.md).

## Getting started

On an Apple Silicon Mac with macOS 26.2 or later, Homebrew or Nix installs the released executable:

```sh
brew install luokelabs/tap/luoke-engine          # or: nix profile install github:luokelabs/nix#luoke-engine
luoke-engine run qwen4-3bit                      # downloads the model the first time (28.7 GB), then chats
luoke-engine serve                               # the OpenAI-compatible server on http://127.0.0.1:8000/v1
```

To build it yourself you also need Xcode with its Metal toolchain, Rust (the version is pinned in `rt/rust-toolchain.toml`) and cmake.

```sh
tools/rt_build.sh          # the first build compiles MLX and takes a few minutes
rt/target/release/luoke-engine generate --model-dir <model directory> --user "Describe Hangzhou in one sentence."
```

A model another tool has downloaded is not downloaded again: what the engine can read in the Hugging Face cache, in oMLX and in Luoke.app is listed by `luoke-engine models` and used by its name ([Models you already have](docs/usage.md#models-you-already-have)).

To use the menu bar app, or to run the engine as a server from a terminal and send chat requests, follow [docs/usage.md](docs/usage.md).

## Documentation

| | |
|---|---|
| [Running the engine](docs/usage.md) | Quick start, commands, features, Neural Engine backend |
| [Developing](docs/development.md) | Building and testing, how correctness is checked, repository layout |
| [Roadmap](docs/roadmap.md) | What is next on the engine side and the model side |
| [Measurements](bench/2026-12-05-nightly/) | The comparison behind the table above; all records are under [bench/](bench/README.md) |
| [Interface](docs/contract.md) | The HTTP contract with the controller; workers are in [docs/workers.md](docs/workers.md) |
| [Optimization records](docs/optimizations/README.md) | 44 records of what was built in the earlier Swift implementation, what was measured and rejected, and why |
| [Model roadmap](docs/models/README.md) | Budgets per memory tier, evaluation, quantization, pruning |

The interface, optimization and model documents are written in Chinese.

## Contributing

- **Report a problem** in an issue. For speed or memory, include the output of `luoke-engine bench --model-dir <model directory>`; it contains no machine name, user name or path ([docs/bench.md](docs/bench.md)).
- **Build and test with the scripts** in `tools/` (`tools/rt_build.sh --check`); see [docs/development.md](docs/development.md).
- **Interface changes** come with their contract tests: the document, the tests in `contract/` and the engine change together.
- **Optimizations** come with a record under `docs/optimizations/`, whether they were kept or rejected. Numbers need their conditions: machine, system, model, commit, command, number of runs, and what else the machine was doing.
- **A change that alters answers** has to keep Luoke Bench scores from dropping; identical text is not required.

Conventions for commits, pull requests and releases are in [CONTRIBUTING.md](CONTRIBUTING.md) (in Chinese).

## License

Apache-2.0, see [LICENSE](LICENSE). The third-party code compiled into the engine and its licences are listed in `THIRD-PARTY-PACKAGES.txt` and `THIRD-PARTY-LICENSES.txt` in each release package (written at packaging time by `tools/rt_third_party.py`); see [NOTICE](NOTICE).

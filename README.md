# luoke-engine

The on-device inference engine behind [Luoke](https://luoke.ai). It is written in Swift on top of MLX and serves only the model architectures it knows. It listens on loopback only, requires an API key, never downloads anything, never goes online, and has no web interface.

Luoke's controller (luoke-core) starts the engine. Scheduling, priorities and the memory guard live in the controller; the engine handles what happens inside a model: generation, batching, the prefix cache, JSON constraints, tool calls and reading probabilities. The interface between the two is written down in [docs/contract.md](docs/contract.md) (HTTP) and [docs/workers.md](docs/workers.md) (line-based worker processes).

Most documents under `docs/` and `bench/` are written in Chinese.

## Status (2026-12-09)

- **Version 0.1.7.** Eight tagged releases since 0.1.0 on 2026-11-17; each one is built, tested and packaged by CI ([release.yml](.github/workflows/release.yml)).
- **Used by Luoke.** Luoke's development builds start a tagged luoke-engine release in place of oMLX.
- **Three chat architectures**: Qwen3.5, Gemma 4 (mixture of experts) and, since December, Qwen4 (mixture of experts). Qwen3-ASR and EmbeddingGemma 2 run in worker processes.
- **Speculative decoding is on by default**: earlier answers serve as drafts, and the engine measures at load time how many draft tokens pay off on this machine ([docs/draft-decoding.md](docs/draft-decoding.md)).
- **44 optimization records** in [docs/optimizations/](docs/optimizations/README.md), covering what was built, what was measured and rejected, and why.
- **Measured on real hardware**: M3 Ultra 256 GB for most numbers, plus M2 16 GB, M3 Pro, M1 Max 64 GB and M6 32 GB for selected ones. Full comparisons against other engines have only been run on the M3 Ultra.

## Measurements (2026-12-05)

One Mac (M3 Ultra 256 GB, macOS 26.4.1), one copy of the model files (Qwen3.5-9B 4-bit), every engine started with its own default settings and loaded at the same time. The task is Luoke's mail triage: 24 recorded requests with a JSON Schema constraint, streamed, sent to each engine in turn with the order rotated, after a 10-second pause before each round.

**Triage replay** (requests answered per minute · median time to first token)

| | one at a time | four at once |
|---|---|---|
| **luoke-engine**, defaults | **44.1** · 0.20 s | 65.6 · 0.53 s |
| **luoke-engine**, as Luoke starts it | **54.9** · 0.20 s | **80.7** · 0.54 s |
| Python reference (mlx-lm) | 31.1 · 0.26 s | 59.9 · 0.70 s |
| oMLX 0.8.5 | 32.3 · **0.06 s** | 65.4 · 0.26 s |
| mlx-serve 26.12.1 | 36.5 · 0.07 s | 36.5 · **0.17 s** |
| mlx_lm.server 0.32.2 | 29.0 · 0.26 s | 62.9 · 0.70 s |
| TensorFold 1.3.8 | 31.9 · 0.32 s | 64.1 · 0.54 s |
| LM Studio (llmster) 0.1.3-1 | 39.0 · 0.24 s | 65.5 · 0.86 s |

"As Luoke starts it" adds compact JSON output (`--json-compact`) and a 20 GiB memory limit. Compact JSON shortens each answer from about 170 to about 133 tokens, which is where most of that row's lead over the defaults row comes from.

**Memory and startup** (engine process including children)

| | resident after load | peak over the night | start to first token |
|---|---|---|---|
| luoke-engine, defaults | 5.32 GiB | 7.80 GiB | 5.9 s (2.8 s) |
| luoke-engine, as Luoke starts it | 5.32 GiB | **6.87 GiB** | 2.7 s |
| Python reference | 5.47 GiB | 7.43 GiB | 3.8 s |
| oMLX 0.8.5 | 6.26 GiB | 7.98 GiB | 16.0 s |
| mlx-serve 26.12.1 | **5.26 GiB** | 9.37 GiB | 4.7 s |
| mlx_lm.server 0.32.2 | 5.62 GiB | 9.03 GiB | 2.8 s |
| TensorFold 1.3.8, prompt cache capped at 2 GiB | 9.24 GiB | 14.28 GiB | **2.2 s** |
| LM Studio (llmster) 0.1.3-1 | 7.07 GiB | 11.44 GiB | 14.4 s |

**Answer quality** (mail triage, 72 sample mails, one pass per engine)

| | basic all correct | hard all correct | action | suspicious mail caught |
|---|---|---|---|---|
| luoke-engine, defaults | 27/28 | 19/21 | 49/49 | 14/14 |
| luoke-engine, as Luoke starts it | 27/28 | 19/21 | 48/49 | 14/14 |
| Python reference, oMLX, mlx_lm.server, TensorFold | 27/28 | 19/21 | 49/49 | 14/14 |
| mlx-serve 26.12.1 | 27/28 | 18/21 | 48/49 | 13/14 |
| LM Studio (llmster) 0.1.3-1 | 27/28 | 17/21 | 47/49 | 13/14 |

What these tables do and do not say:

- **One at a time, the lead comes from speculative decoding.** Triage answers resemble each other, so earlier answers work well as drafts. Tasks whose answers differ from one request to the next gain little.
- **Answers are not guaranteed to be identical word for word** once drafts are on. Scores are what is compared.
- The scores come from one pass each; a difference of one or two items is not a finding.
- This is one machine, one model and one task, with every engine on its defaults. It is not a ranking for other tasks or machines. Machines with 16 GB and 32 GB have been measured with `luoke-engine bench` ([bench/2026-11-27-devices/](bench/2026-11-27-devices/)), not with this comparison.
- luoke-engine was built from commit `0c6132d`. The defaults instance was the first process to load the model that night and read 2.1 GiB of it from disk, hence 5.9 s to its first token. The previous day's build, started the same way with the files already cached like every other engine, took 2.8 s.
- Conditions, every number and the scenarios left out of these tables: [bench/2026-12-05-nightly/](bench/2026-12-05-nightly/). How the numbers are computed: [docs/measurements.md](docs/measurements.md).

## Supported models

| `model_type` in `config.json` | Model | Code |
|---|---|---|
| `qwen3_5` | Qwen3.5, such as Qwen3.5-9B 4-bit: text, plus images in chat when the weights include the vision part | `Sources/LuokeEngine/Models/Qwen35.swift`, `Qwen35Vision.swift`, `ImageInput.swift` |
| `gemma4` | Gemma 4 with mixture of experts, such as gemma-4-26B 8-bit: text, plus images in chat when the weights include the vision part (the vision encoder shares its code with the embedding model) | `Sources/LuokeEngine/Models/Gemma4.swift`, `EmbeddingGemma2Vision.swift`, `ImageInput.swift` |
| `qwen4_moe` | Qwen4 with mixture of experts, such as Qwen4-35B-A3B: text only. Its n-gram table (12.8 GB) stays on disk and is read row by row, so the model sits at 15.5 GiB after load instead of 27.5 GiB | `Sources/LuokeEngine/Models/Qwen4.swift`, `Qwen4Chat.swift` |
| `qwen3_asr` | Qwen3-ASR (transcription worker only) | `Sources/LuokeEngine/Models/Qwen3ASR.swift`, `Sources/LuokeEngine/Audio/LogMel.swift` |
| `embedding_gemma2` | EmbeddingGemma 2: text, images and audio (embedding worker only) | `Sources/LuokeEngine/Models/EmbeddingGemma2*.swift` |

Any other architecture is rejected at load. To add one, write a file that implements `LanguageModel` and register it with one line in `ModelRegistry`.

## What is next

On the engine side, in this order ([docs/optimizations/README.md](docs/optimizations/README.md)):

1. **More dedicated Metal kernels**, chosen from the per-operator profiles ([profiling.md](docs/optimizations/profiling.md)).
2. **Long conversations**: quantized attention caches, context trimming and sliding windows. The pieces exist behind flags that are off by default; what remains is running the score gate on them and deciding the defaults.
3. **Neural Engine**: embedding audio and text already run there through plugins. Next is choosing buckets per chip beyond the two chips measured so far.
4. **Drafts copied from the prompt** for correction and extraction tasks. An offline simulation shows 61%–86% fewer forward passes on those tasks; it is not built yet ([prompt-copy-drafts.md](docs/optimizations/prompt-copy-drafts.md)).
5. **Qwen4 batching on by default.** It is built and reaches 199 tokens per second across 8 concurrent requests (49 for one), but batched answers differ from unbatched ones and their quality has not been evaluated ([qwen4-batching.md](docs/optimizations/qwen4-batching.md)).
6. **Speed on small machines.** Virtual machines with 16 GB and 32 GB only show whether a model fits, because they use the host's GPU. The full comparison has to be repeated on real 16 GB and 32 GB Macs.

On the model side ([docs/models/README.md](docs/models/README.md)), the goal for every memory tier is a model that scores no lower than the current base on Luoke's own tasks and is faster, smaller, or better in the same memory:

- **16 GB tier** (base: Qwen3.5-9B 4-bit). Triage within 10 seconds counts as fast enough, and an M2 with 16 GB is at about 9 seconds. The gap on this tier is quality and memory, not speed.
- **32 GB tier**: make gemma-4-26B fit. Uniform 4-bit (15.35 GB) fails the score gate while 5-bit (18.50 GB) holds, so the target is mixed bit widths that keep the 5-bit scores within 15 GB.
- **M1 with 16 GB, and 8 GB machines**: not fast enough yet. By estimate, the candidates are mixed bit widths averaging 3–3.5 bits and dense models of about 4B parameters.
- Distillation and fine-tuning are paused (2026-11-29). Cheaper routes come first: prompt changes, quantization, and evaluating existing models.

## Build and test

Requires macOS 14 or later, Xcode and its Metal toolchain (from Xcode 26 on it is installed separately: `xcodebuild -downloadComponent MetalToolchain`). The three scripts below check first, and stop with install instructions if something is missing.

```
tools/build.sh          # builds .build/release/luoke-engine: one file with the shader library embedded
tools/test.sh           # unit tests
LUOKE_SANITIZE=address tools/test.sh   # unit tests under AddressSanitizer (or thread); the model-free ones run weekly (sanitizers.yml)
tools/package.sh <dir>  # unsigned packages: luoke-engine-<version>-macos-arm64/ (one executable plus license files) and LuokeEngine.app wrapped around it
```

Dependency versions come from `Package.resolved`. All three scripts pass `--force-resolved-versions`: they use only the recorded versions and stop when `Package.resolved` and `Package.swift` disagree, instead of quietly resolving to something else. So commit `Package.resolved` together with `Package.swift`: after changing a dependency, run `swift package resolve` locally (without that flag) and put the updated `Package.resolved` in the same pull request.

Do not run the products of plain `swift build` or `swift test`, for two reasons:

- **They skip the dependency patches** in `tools/patches/` (applied by `tools/patch_deps.sh`, which all three scripts call). There is currently one, for MLX: without it Qwen3.5-9B answers 500 on long contexts on M5 and later chips (ml-explore/mlx#4832). To upgrade mlx-swift in a patched build directory, first run `git -C .build/checkouts/mlx-swift/Source/Cmlx/mlx checkout -- .` (or delete `.build/checkouts/mlx-swift`); otherwise `swift package resolve` stops on the modified sources.
- **They handle MLX's Metal shaders differently depending on the build system.** The old one (the default up to Swift 6.3) does not compile them, and MLX cannot find its shader library at startup. Swift Build (the default from Swift 6.4) compiles them with fast-math on, so rounding in the kernels differs from MLX built elsewhere (mlx-lm, the Python reference); the last bit is occasionally off, and greedy generation diverges after a few dozen tokens. The scripts compile a separate copy with MLX's own flags (`-fno-fast-math`, `tools/metallib.sh`). `build.sh` and `package.sh` embed it in the executable's read-only `__LUOKE,__metallib` section, and the engine hands it to Metal from memory at startup. That is why the engine is a single file.

CI runs on every pull request and every merge to main: build, self-test, unit tests, contract tests, the model-free Python tests, ruff, shellcheck, and a build of the lab variant ([ci.yml](.github/workflows/ci.yml)). Builds and tests run in disposable self-hosted virtual machines that hold no credentials; models are shared into them read-only. Tests whose model is missing skip themselves on pull requests and fail on main.

A release happens when the version on main (`Sources/LuokeEngine/Version.swift`) has no release yet: [release.yml](.github/workflows/release.yml) builds, tests, packages and creates `v<version>` with a tar of the single executable and a zip of the .app. To release, change the version number in a pull request. Only the job that creates the release holds a token that can write to the repository.

How to write commits and pull requests, how to release, and how to write an optimization record: [CONTRIBUTING.md](CONTRIBUTING.md) (in Chinese).

To measure your own machine and report back: `luoke-engine bench --model-dir <model directory>`. What it measures and the numbers collected so far are in [docs/bench.md](docs/bench.md).

## Commands

```
luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G
luoke-engine generate --model-dir <model directory> --user "Describe Hangzhou in one sentence."
luoke-engine score-worker <model directory>      # scoring worker: one request line on stdin, one reply line on stdout, no port
luoke-engine embed-worker <model directory>      # embedding worker (EmbeddingGemma 2; --media accepts images and audio), line-based too
luoke-engine transcribe-worker <model directory> # transcription worker (Qwen3-ASR), line-based too
luoke-engine inspect <model directory>
luoke-engine bench [--model-dir M]               # memory bandwidth, and with a model: prefill, first token, decode speed against the bandwidth ceiling
luoke-engine profile --model-dir M [--context N] [--reps R] [--json F] [--batch 1,2,4,8]   # per-operator time of one decode step and of batched steps, see docs/optimizations/profiling.md
luoke-engine profile --model-dir M --prefill 2048,8192,16384 [--prefill-step 2048]         # prefill time by category and memory per segment, see docs/optimizations/prefill-probes.md
luoke-engine kv-probe --model-dir M --requests F.jsonl                   # how much answers change when attention caches are stored as integers, see docs/optimizations/kv-cache-quantization.md
luoke-engine experts-probe --model-dir M --requests F.jsonl [--json F]   # mixture-of-experts models: how concentrated expert use is per layer, see docs/models/03-pilot.md
luoke-engine selftest
```

Every `serve` flag is listed in [docs/contract.md](docs/contract.md).

The prefix cache lives in memory by default. `serve --prefix-disk-mb N` also stores the state at the end of the system prompt under `<base-path>/prefix-cache/` (off by default; N is the limit per model), so the first request after a restart does not recompute the system prompt. Treat that state as being as sensitive as the system prompt itself. What is stored, when it is cleared, and what it does and does not protect against: [docs/contract.md](docs/contract.md) §6.

## Backends

Everything runs on the GPU (MLX) by default. The embedding and scoring workers can run on the Neural Engine instead, which is off by default:

```
luoke-engine embed-worker <model directory> --backend ane --plugin <plugin directory> --plugin-sha256 <SHA-256 of the manifest>
luoke-engine score-worker <model directory> --backend ane --plugin <plugin directory> --plugin-sha256 <SHA-256 of the manifest>
```

- A plugin is a directory of data only: `plugin.json` (the manifest, with a hash for every file), `ane.json` (the functions per bucket and their input shapes) and `model.mlmodelc` (the compiled Core ML model). The code that reads it is compiled into the engine (`Sources/LuokeEngine/ANE/`); the engine loads no code from a plugin. The checks before loading are described in [docs/plugins.md](docs/plugins.md). `tools/plugin_manifest.py` generates the manifest.
- It requires macOS 27 or later.
- When the Neural Engine cannot be used (no plugin given, the manifest or a file does not match, the system is too old, the plugin is on the revocation list), the worker stays on the GPU and the `ane` field of its `ready` line gives the reason.
- Functions load in the background. The first time, the system compiles them for the Neural Engine, which takes from a few minutes to over ten; after that they are cached. `ane_functions` in `ping` reports how many are loaded. Requests that arrive before compilation finishes, or that do not fit (text or context too long), go to the GPU.
- The `path` field of every reply says which path served it: `builtin`, or `plugin-name@version`.
- After 3 Neural Engine errors within 10 minutes, the process uses the GPU from then on.
- Results match the GPU path in substance but not bit for bit: embeddings differ by a few ten-thousandths in cosine; scoring picks the same best candidate, with log probabilities a few tenths apart.
- The lab build (`LUOKE_LAB=1 tools/build.sh`) has two more switches: loading without a pinned manifest hash, and using the Neural Engine below macOS 27. Release packages do not contain them.

## How correctness is checked

- **Reference implementation.** `luoke_engine/` is a Python engine on top of mlx-lm. It does not ship; it exists to compare against. Its dependency lock `luoke_engine/requirements.lock` is generated by `tools/build_engine.py --lock`.
- **Layer-by-layer comparison.** `tools/export_reference.py` exports, from the Python engine, the tokens of a fixed prompt, every layer's output, the logits and the generated tokens. With `LUOKE_ENGINE_MODEL_DIR` and `LUOKE_ENGINE_REF` set, `tools/test.sh` checks that every layer matches the Python engine bit for bit. CI runs this whenever the exported directory is shared into the virtual machine next to the model.
- **Contract tests.** `contract/` talks HTTP only, and every implementation has to pass.

  ```
  LUOKE_ENGINE_BIN=<engine command> LUOKE_ENGINE_MODELS=<model directory> LUOKE_ENGINE_MODEL=<model> \
      python3 -m unittest discover -s contract -v
  ```

- **Workers.** `contract/worker_parity.py --kind score|embed|transcribe` sends the same requests to two workers and compares the replies.
- **Two engines, request by request.** `contract/parity.py` sends the same temperature-0 requests to two engines and compares the answers. `contract/decide_parity.py` compares probability readings with `tools/decide_reference.py`.
- **Score gate.** An optimization that changes answers has to keep Luoke's benchmark scores from dropping (`tools/bench_gate.py`); identical text is not required.

## Layout

```
Sources/LuokeEngine/        the engine
  Models/                   the graph of each model architecture
  ANE/                      Neural Engine backend (Core ML): plugin loading, embedding
  Audio/                    audio features (log-mel spectrogram)
  Media/                    image decoding, scaling and tiling; WAV, resampling, audio features
  Server/                   HTTP server, scheduling, chat and probability endpoints
  Worker/                   line-based workers (scoring, prediction, completion; embedding; transcription)
Sources/CXGrammarShim/      C interface to xgrammar (JSON constraints)
Sources/luoke-engine/       command-line entry point
Tests/                      unit tests
contract/                   contract tests and the scripts that compare two engines
bench/                      raw measurement records and the scripts used, by date
luoke_engine/               the Python engine (reference implementation)
tools/                      build, test and reference-export scripts
docs/                       the contract, measurement notes, optimization records, model roadmap
```

## License

Apache-2.0, see LICENSE. Third-party code that is included is listed in NOTICE.

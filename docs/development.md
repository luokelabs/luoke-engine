# Developing Luoke Engine

[English](development.md) | [简体中文](development.zh-CN.md)

How to build and test the engine, how correctness is checked, and where things are. Conventions for commits, pull requests, releases and optimization records are in [CONTRIBUTING.md](../CONTRIBUTING.md) (in Chinese).

The engine's source is in `rt/` (Rust). The models, batching, prefix cache and multi-token prediction come from [mlx-rt](https://crates.io/crates/mlx-rt); the engine itself is the contract layer on top. What is implemented, where it departs from the contract and what is still missing are in [rt/README.md](../rt/README.md) (in Chinese).

## Building and testing

Requires macOS 26.2 or later, Xcode and its Metal toolchain (from Xcode 26 on it is installed separately: `xcodebuild -downloadComponent MetalToolchain`), Rust (the version is pinned in `rt/rust-toolchain.toml`; with rustup it is picked up automatically inside `rt/`), cmake (to build MLX), and access to crates.io.

```
tools/rt_build.sh           # builds rt/target/release/luoke-engine: one file with the shader library embedded. The first build compiles MLX and takes a few minutes
tools/rt_build.sh --check   # also runs cargo fmt --check, clippy (warnings are errors) and the unit tests
tools/package.sh <dir>      # packages without a distribution signature (the .app is ad-hoc signed as a bundle): luoke-engine-<version>-macos-arm64/ (one executable plus license files) and LuokeEngine.app wrapped around it
```

- Dependency versions come from `rt/Cargo.lock`. The scripts pass `--locked` and stop when it disagrees with `rt/Cargo.toml`, instead of quietly resolving to something else. After changing a dependency, put the updated `rt/Cargo.lock` in the same pull request.
- The version number lives in one place, `version` in `rt/Cargo.toml`. `tools/rt_version.sh` checks that `rt/Cargo.lock` agrees; the build, packaging and CI stop when it does not.
- The minimum system version is macOS 26.2: `tools/rt_build.sh` uses 26.2 when `MACOSX_DEPLOYMENT_TARGET` is not set, and `tools/package.sh` accepts nothing else.
- MLX is always built from source, for macOS 26.2: the engine does not turn on MLX RT's `prebuilt` feature and does not use its prebuilt core archives.
- The shader library is compiled by mlx-rt together with MLX, with MLX's own flags, and its bytes are embedded in the executable and handed to Metal from memory at startup. That is why the engine is a single file and the packages contain no separate shader library. Packaging checks that the embedded copy is the one just built, that it sits in a segment that is not writable, that the executable passes its self-test when copied alone into an empty directory, and that a damaged embedded copy does not fall back to an `mlx.metallib` placed beside it (`tools/rt_package.sh`).
- `THIRD-PARTY-PACKAGES.txt` and `THIRD-PARTY-LICENSES.txt` in the packages are written at packaging time by `tools/rt_third_party.py`: the Rust crates compiled in, MLX and the sources it fetches. Packaging stops when a license cannot be identified.

CI ([rt.yml](../.github/workflows/rt.yml)) runs on pull requests and merges to main that touch `rt/`, `contract/`, `tools/` or `luoke_engine/` (not on documentation-only changes or drafts): the version check, the model-free Python tests, ruff, shellcheck, formatting, build, clippy, unit tests, self-test, contract tests and packaging. Builds and tests run in disposable self-hosted virtual machines that hold no credentials; models are shared into them read-only. The contract tests use `Qwen4-35B-A3B-oQ3e-mtp` with its experts memory-mapped, because the virtual machines have 16 GB of memory; when the model is not there, CI only warns.

A release happens when the version on main (`rt/Cargo.toml`) has no release yet: [release.yml](../.github/workflows/release.yml) builds, tests, packages and creates `v<version>` with a tar of the single executable and a zip of the .app. To release, change the version number in a pull request. A release is not made when the contract-test model is missing. Only the job that creates the release holds a token that can write to the repository.

To measure your own machine and report back: `luoke-engine bench --model-dir <model directory>`. What it measures and the numbers collected so far are in [docs/bench.md](bench.md).

## How correctness is checked

- **Contract tests.** `contract/` talks HTTP only and does not care what the engine is written in.

  ```
  LUOKE_ENGINE_BIN=rt/target/release/luoke-engine LUOKE_ENGINE_MODELS=<model directory> LUOKE_ENGINE_MODEL=<model> \
      python3 contract/run.py
  ```

  It ends with a list of how long each test took. `--fast` runs only the quick ones, which is what pull requests do: the tests marked `@harness.slow` (the dozen or so that take ten seconds or more each) are left for main and for releases.

  `LUOKE_ENGINE_SERVE_ARGS` adds `serve` flags to every engine the tests start (for memory-mapped experts: `LUOKE_ENGINE_SERVE_ARGS="--qwen4-experts-dir <directory>"`).
- **Unit tests.** Each module under `rt/src` has its own (`tools/rt_build.sh --check`). Whether the models compute correctly is covered by mlx-rt's own tests.
- **Data races (ThreadSanitizer).** `tools/rt_sanitize.sh thread` runs the unit tests again under ThreadSanitizer, with the engine, Rust's standard library and the dependencies, and the MLX that mlx-rt builds (C++) all instrumented; one report fails the run. It needs a nightly Rust (the date is pinned in the script; the default toolchain is not changed):

  ```
  rustup toolchain install "$(tools/rt_sanitize.sh --toolchain)" --profile minimal --component rust-src
  tools/rt_sanitize.sh thread
  LUOKE_ENGINE_EMBED_MODEL_DIR=<embeddinggemma-2 directory> tools/rt_sanitize.sh thread   # also the tests that need the embedding model: far more evaluation on the GPU
  ```

  The round without a model runs weekly in a virtual machine ([sanitizers.yml](../.github/workflows/sanitizers.yml), which can also be started by hand). Metal is not instrumented, so ThreadSanitizer cannot see that a completion handler runs after the evaluating thread has committed its command buffer; these false positives are suppressed by function name in `tools/tsan-suppressions.txt`, each with its reason. A report in the engine's own code is fixed, not suppressed. After upgrading mlx-rt, run the round with the model: a suppression that no longer matches shows up as a report. Not covered: the HTTP threads of `serve` and chat scheduling are exercised only by the contract tests, which run an engine that is not instrumented.
- **Reference implementation.** `luoke_engine/` is a Python engine on top of mlx-lm. It does not ship; it exists to compare against: `contract/parity.py` sends the same temperature-0 requests to two engines and compares the answers, and `contract/decide_parity.py` compares probability readings with `tools/decide_reference.py`, which uses the message handling of `luoke_engine/`. Its dependency lock `luoke_engine/requirements.lock` is generated by `tools/build_engine.py --lock`.
- **Workers.** `contract/worker_parity.py --kind score|embed|transcribe` sends the same requests to two workers and compares the replies. `--mode same` (the default) is for one implementation against itself: text has to be identical and numbers within a tight tolerance. `--mode cross` is for two implementations, whose half-precision rounding differs: it judges `hit`, near-tie-aware ordering, the size of the score differences, and for embeddings the cosine and largest component difference, with a looser tier for JPEG images (the two decoders differ).
- **Two engines, request by request.** `contract/parity.py` sends the same temperature-0 requests to two engines and compares the answers. `contract/decide_parity.py` checks probability readings three ways: `self` (one implementation against itself, restarted and resumed from the prefix cache, within 0.001), `reference` (a statistical comparison with a stored float32 reference in `contract/decide_reference/`, for two implementations), and `exact` (against `tools/decide_reference.py`, within 0.001). The thresholds of the cross-implementation modes and the numbers behind them are in [bench/2026-12-22-rt-parity-modes](../bench/2026-12-22-rt-parity-modes/README.md).
- **Score gate.** An optimization that changes answers has to keep Luoke Bench scores from dropping (`tools/bench_gate.py`); identical text is not required.
- **Acceptance of the app and the command line.** Every menu item, every control in the settings window and every way of using `run`, `models`, `pull`, `rm`, `key` and `serve` is exercised on a Mac with the packaged app, the way a user would, by one script per chapter (`tools/acceptance/`). A PR runs the chapters it touches; before a release all of them run, and one failing item blocks the release. The items and how to run them are in [docs/acceptance.md](acceptance.md) (in Chinese).

## Repository layout

```
rt/                         the engine (Rust, on mlx-rt)
  src/main.rs               command-line entry point, serve flags, loading and unloading, status
  src/chat.rs, decide.rs    chat and probability endpoints
  src/http.rs               HTTP server and request limits
  src/images.rs, later.rs   images in chat, the vision encoder read on first use
  src/lines.rs              the line protocol shared by the workers
  src/score.rs, embed.rs, transcribe.rs     scoring, embedding and transcription workers
  src/plugin.rs, ane.rs, ane_embed.rs       Neural Engine plugins: checks, loading, the embedding adapter
  src/bench.rs, generate.rs, inspect.rs, selftest.rs   the other subcommands
contract/                   contract tests and the scripts that compare two engines
bench/                      raw measurement records and the scripts used, by date
luoke_engine/               the Python engine (reference implementation)
tools/                      build, packaging, license list, plugin and measurement scripts
docs/                       the contract, measurement notes, model roadmap; optimizations/ records the earlier Swift implementation
```

Releases up to 0.1.7 were a Swift implementation (`Sources/`, on mlx-swift). Its code is in the git history (commit `c08b7ed` and earlier).

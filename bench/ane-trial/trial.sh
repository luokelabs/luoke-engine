#!/bin/bash
# 神经引擎试验：在一台 Apple 芯片的 Mac 上，量转写模型（Qwen3-ASR）和 EmbeddingGemma 2 放在 GPU、神经引擎、CPU 上的
# 用时、结果和功耗，出一页 HTML。说明见同目录的 README.md。
#
#   trial.sh prepare --out <包目录> --py-convert <带 coremltools、torch 的 python> --python-dist <独立的 Python 目录> \
#                    --asr-model <Qwen3-ASR 目录> [--asr-model <另一个>] --eg2-model <embeddinggemma-2 目录> \
#                    [--score-model <Qwen3.5-0.8B-Base-4bit 目录> --score-plugin <ane-qwen35-scorer 插件目录>] \
#                    --text-plugin <ane-embeddinggemma2 插件目录> --mm <合成的图片声音例子目录> \
#                    (--bench <luoke-bench 目录> | --asr-data <有 asr-requests.jsonl、asr-refs.json 的目录>) \
#                    [--vision-sizes 70,280] [--audio-sizes 128,512] [--no-models]
#       在内存大的机器上做一次：编实验室包的引擎和 lk-power、把模型转成 Core ML、备好数据，放进一个包目录。
#   trial.sh setup <包目录>
#       在要量的机器上做一次：用包里的 Python 建两个环境、装依赖（要联网）。
#   trial.sh run <包目录> [--out <结果目录>] [--models <模型目录>] [--power-secs 20] [--idle-secs 15] \
#                [--asr-n 340] [--cpu-n 40] [--only asr,eg2,score] [--keep-cache]
#       量，最后出 <结果目录>/report.html。
#   trial.sh report <结果目录>
#       只重新生成报告。
#   trial.sh pack <包目录> <输出 .tar>
#       打成一个文件拷给别人（不带 Python 环境和结果）。拿到的人解开以后在包目录里跑 ./RUN.sh。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "$(date '+%H:%M:%S') $*"; }
die() { echo "trial.sh：$*" >&2; exit 1; }

cmd=${1:-}
[ -n "$cmd" ] || die "用法见文件开头"
shift

# ---------------------------------------------------------------- prepare
prepare() {
    local out="" pyc="" pydist="" asr_models="" eg2="" plugin="" mm="" bench="" asrdata="" vs="70,280" as="128,512" models=1 score="" splugin=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --out) out=$2; shift ;;
            --py-convert) pyc=$2; shift ;;
            --python-dist) pydist=$2; shift ;;
            --asr-model) asr_models="$asr_models|$2"; shift ;;
            --eg2-model) eg2=$2; shift ;;
            --text-plugin) plugin=$2; shift ;;
            --score-model) score=$2; shift ;;
            --score-plugin) splugin=$2; shift ;;
            --mm) mm=$2; shift ;;
            --bench) bench=$2; shift ;;
            --asr-data) asrdata=$2; shift ;;
            --vision-sizes) vs=$2; shift ;;
            --audio-sizes) as=$2; shift ;;
            --no-models) models=0 ;;
            *) die "prepare 不认识 $1" ;;
        esac
        shift
    done
    [ -n "$out" ] && [ -n "$pyc" ] && [ -n "$pydist" ] && [ -n "$asr_models" ] && [ -n "$eg2" ] && [ -n "$plugin" ] && [ -n "$mm" ] \
        || die "prepare 缺参数（见文件开头）"
    [ -n "$bench" ] || [ -n "$asrdata" ] || die "要 --bench 或 --asr-data"
    local repo
    repo=$(cd "$HERE/../.." && pwd)
    [ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ] || die "仓库有没提交的改动：包里的代码按提交来"
    mkdir -p "$out"/{bin,pkg/asr,pkg/eg2,data,models,tmp}
    out=$(cd "$out" && pwd)
    local stamp="$out/tmp/started"
    touch "$stamp"

    say "代码：$(git -C "$repo" rev-parse --short HEAD)"
    rm -rf "$out/src" && mkdir -p "$out/src"
    git -C "$repo" archive HEAD | tar -x -C "$out/src"
    git -C "$repo" rev-parse HEAD > "$out/src/COMMIT"
    # 测试的人只要试验脚本：别的测试结果和报告（bench/ 下 ane-trial 以外的）不带
    find "$out/src/bench" -mindepth 1 -maxdepth 1 ! -name ane-trial -exec rm -rf {} +

    say "编实验室包的引擎"
    (cd "$out/src" && LUOKE_LAB=1 nice -n 10 tools/build.sh > "$out/tmp/build-engine.log" 2>&1) || die "引擎编不过，看 $out/tmp/build-engine.log"
    cp "$out/src/.build-lab/arm64-apple-macosx/release/luoke-engine" "$out/bin/luoke-engine"
    rm -rf "$out/src/.build-lab"
    say "编 lk-power"
    clang -O2 -mmacosx-version-min=13.0 -o "$out/bin/lk-power" "$out/src/tools/power/lk_power.c" -framework CoreFoundation -lIOReport
    rm -rf "$out/python" && cp -R "$pydist" "$out/python"

    local T="$out/src/tools/ane"
    local jobs=""
    local IFS_SAVE=$IFS
    IFS='|'
    for m in $asr_models; do
        [ -n "$m" ] || continue
        local name
        name=$(basename "$m")
        say "转 ${name}：编码器、解码器 4 段 + 输出层（并行）"
        mkdir -p "$out/pkg/asr/$name/dec" "$out/tmp/$name"
        (TMPDIR="$out/tmp/$name" nice -n 10 "$pyc" "$T/qwen3_asr.py" build-encoder --model "$m" --out "$out/pkg/asr/$name/enc" > "$out/tmp/$name-enc.log" 2>&1) &
        jobs="$jobs $!"
        for part in c0 c1 c2 c3 head; do
            mkdir -p "$out/tmp/$name-$part"
            (TMPDIR="$out/tmp/$name-$part" nice -n 10 "$pyc" "$T/qwen3_asr.py" build-decoder --model "$m" --out "$out/pkg/asr/$name/dec/$part" \
                --int8 channel --part "$part" > "$out/tmp/$name-dec-$part.log" 2>&1) &
            jobs="$jobs $!"
        done
    done
    IFS=$IFS_SAVE
    say "转 EmbeddingGemma 2：图片 ${vs}、声音 ${as}（并行）"
    mkdir -p "$out/tmp/eg2v" "$out/tmp/eg2a"
    (TMPDIR="$out/tmp/eg2v" nice -n 10 "$pyc" "$T/embeddinggemma2_media.py" build-vision --model "$eg2" --sizes "$vs" --out "$out/pkg/eg2/vision" > "$out/tmp/eg2-vision.log" 2>&1) &
    jobs="$jobs $!"
    (TMPDIR="$out/tmp/eg2a" nice -n 10 "$pyc" "$T/embeddinggemma2_media.py" build-audio --model "$eg2" --sizes "$as" --out "$out/pkg/eg2/audio" > "$out/tmp/eg2-audio.log" 2>&1) &
    jobs="$jobs $!"
    local bad=0
    for j in $jobs; do wait "$j" || bad=1; done
    [ $bad = 0 ] || die "有转换失败了，看 $out/tmp/*.log"
    rm -rf "$out/pkg/eg2/text-plugin" && cp -R "$plugin" "$out/pkg/eg2/text-plugin"
    if [ -n "$score" ] && [ -n "$splugin" ]; then
        rm -rf "$out/pkg/score/plugin" && mkdir -p "$out/pkg/score" && cp -R "$splugin" "$out/pkg/score/plugin"
    fi

    say "数据"
    if [ -n "$bench" ]; then
        /usr/bin/python3 "$HERE/make_asr_requests.py" "$bench" "$out/data"
    else
        cp "$asrdata/asr-requests.jsonl" "$asrdata/asr-refs.json" "$out/data/"
    fi
    rm -rf "$out/data/mm" && cp -R "$mm" "$out/data/mm"

    if [ $models = 1 ]; then
        say "模型（APFS 上是克隆，不占空间）"
        IFS='|'
        for m in $asr_models "$eg2" "$score"; do
            [ -n "$m" ] || continue
            rm -rf "$out/models/$(basename "$m")"
            cp -cR "$m" "$out/models/$(basename "$m")" 2>/dev/null || cp -R "$m" "$out/models/$(basename "$m")"
        done
        IFS=$IFS_SAVE
    fi
    clean_compile_cache "$stamp"
    "$out/python/bin/python3" - "$out" "$asr_models" "$(basename "$eg2")" "$vs" "$as" "$([ -n "$score" ] && basename "$score")" <<'PY'
import json, os, platform, subprocess, sys, time
out, asr, eg2, vs, as_, score = sys.argv[1:7]
def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout.strip()
def size(p):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)
man = {"commit": open(os.path.join(out, "src", "COMMIT")).read().strip(), "created": time.strftime("%Y-%m-%d %H:%M"),
       "prepared_on": {"chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "macos": platform.mac_ver()[0]},
       "asr_models": [os.path.basename(m) for m in asr.split("|") if m], "eg2_model": eg2,
       "vision_sizes": [int(x) for x in vs.split(",")], "audio_sizes": [int(x) for x in as_.split(",")], "score_model": score or None,
       "bytes": {d: size(os.path.join(out, d)) for d in ("bin", "pkg", "data", "models", "python") if os.path.isdir(os.path.join(out, d))}}
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(man, ensure_ascii=False, indent=1))
PY
    rm -rf "$out/tmp"
    cp "$out/src/bench/ane-trial/RUN.sh" "$out/RUN.sh" && chmod +x "$out/RUN.sh"
    say "包好了：${out}（拷到别的机器上：trial.sh setup <包目录>，再 trial.sh run <包目录>）"
}

# 神经引擎编译的结果系统存在 ~/Library/Caches/<进程名>/com.apple.e5rt.e5bundlecache 下，大小约等于权重；
# 只删这次跑的时候新建的（比 stamp 新的），别的不动
clean_compile_cache() {
    local stamp=$1
    for c in "$HOME"/Library/Caches/python*/com.apple.e5rt.e5bundlecache "$HOME"/Library/Caches/luoke-engine/com.apple.e5rt.e5bundlecache; do
        [ -d "$c" ] || continue
        find "$c" -mindepth 2 -maxdepth 2 -newer "$stamp" -exec rm -rf {} + 2>/dev/null || true
    done
}

# 删一个目录。引擎另存的插件副本是只读的（目录 0500、文件 0400，见 Plugin.privateCopy），rm -rf 删不动：先改回能写再删。
# 删不掉也只说一句，不算失败
remove_tree() {
    [ -e "$1" ] || return 0
    chmod -R u+rwX "$1" 2>/dev/null
    rm -rf "$1" 2>/dev/null || say "删不掉 ${1}（留着，可以手动删）"
    return 0
}

# run 退出时（正常结束、出错、被中断）：停采样、放锁、删自己建的暂停文件、删这次新建的编译缓存。
# EXIT 的 trap 里 set -e 照样管用：哪一步失败，脚本就在那儿以失败退出，后面的清理也不做了（RUN.sh 跟着在打包之前退出）。
# 所以清理里关掉 set -e，每一步都不让脚本失败；脚本的退出码还是 run 本身的
cleanup() {
    set +e
    [ -n "${R_SAMPLER:-}" ] && kill "$R_SAMPLER" 2>/dev/null
    [ "${R_HOLD:-0}" = 1 ] && rm -f "$TRIAL_HOLD_FILE"
    [ "${R_LOCKED:-0}" = 1 ] && rmdir "$TRIAL_LOCK_DIR" 2>/dev/null
    if [ "${R_KEEP:-1}" = 0 ]; then
        clean_compile_cache "$R_STAMP"
        [ "${R_HAD_PLUGIN_CACHE:-1}" = 0 ] && remove_tree "$R_PLUGIN_CACHE"
    fi
    return 0
}

# ---------------------------------------------------------------- setup
setup() {
    local b=${1:?trial.sh setup <包目录>}
    b=$(cd "$b" && pwd)
    local py="$b/python/bin/python3"
    [ -x "$py" ] || die "包里没有 Python（${py}）"
    for env in coreml mlx; do
        say "建 .venv-$env"
        rm -rf "$b/.venv-$env"
        "$py" -m venv "$b/.venv-$env"
        "$b/.venv-$env/bin/python" -m pip install -q --upgrade pip
        "$b/.venv-$env/bin/python" -m pip install -q -r "$b/src/bench/ane-trial/requirements-$env.txt"
    done
    say "好了：trial.sh run $b"
}

# ---------------------------------------------------------------- run
run() {
    local b="" out="" models="" psecs=20 isecs=15 asr_n=340 cpu_n=40 only="asr,eg2,score" keep=0
    b=${1:?trial.sh run <包目录> …}
    shift
    while [ $# -gt 0 ]; do
        case "$1" in
            --out) out=$2; shift ;;
            --models) models=$2; shift ;;
            --power-secs) psecs=$2; shift ;;
            --idle-secs) isecs=$2; shift ;;
            --asr-n) asr_n=$2; shift ;;
            --cpu-n) cpu_n=$2; shift ;;
            --only) only=$2; shift ;;
            --keep-cache) keep=1 ;;
            *) die "run 不认识 $1" ;;
        esac
        shift
    done
    b=$(cd "$b" && pwd)
    local PYC="$b/.venv-coreml/bin/python" PYM="$b/.venv-mlx/bin/python"
    [ -x "$PYC" ] && [ -x "$PYM" ] || die "先跑 trial.sh setup $b"
    [ "$(uname -m)" = arm64 ] || die "要 Apple 芯片的 Mac"
    local T="$b/src/tools/ane" B="$b/src/bench/ane-trial" ENG="$b/bin/luoke-engine" PWR="$b/bin/lk-power"
    out=${out:-$b/runs/$(date +%Y%m%d-%H%M)}
    mkdir -p "$out/asr" "$out/eg2"
    out=$(cd "$out" && pwd)
    # 下面几个是全局的：退出时的清理（trap）要用，那时 run 的局部变量已经没了
    R_STAMP="$out/.started"
    touch "$R_STAMP"
    R_PLUGIN_CACHE="$HOME/Library/Caches/ai.luoke.engine.lab/plugins"
    R_HAD_PLUGIN_CACHE=0
    [ -d "$R_PLUGIN_CACHE" ] && R_HAD_PLUGIN_CACHE=1
    R_KEEP=$keep

    # 模型：--models 给的目录，没给就用包里的，再没有就用螺壳装在这台机器上的
    find_model() {
        local name=$1
        for d in "$models" "$b/models" "$HOME/Library/Application Support/luoke-core/models"; do
            [ -n "$d" ] && [ -f "$d/$name/config.json" ] && { echo "$d/$name"; return 0; }
        done
        return 1
    }
    "$PYC" "$B/machine_info.py" "$b" > "$out/machine.json"
    say "机器：$(cat "$out/machine.json" | tr -d '\n' | cut -c1-200)"

    export LK_MARKS="$out/marks.jsonl" LK_POWER_SECS="$psecs"
    : > "$LK_MARKS"
    # 多人共用的机器：TRIAL_HOLD_FILE 给了（比如让别的测试停下的暂停文件），量的时候建、量完删（只删自己建的）；
    # TRIAL_LOCK_DIR 给了就拿这把锁，和别的量速度的任务错开
    R_HOLD=0
    R_LOCKED=0
    R_SAMPLER=""
    trap cleanup EXIT
    trap 'exit 130' INT TERM      # 被中断：退出（退出时 EXIT 的 trap 做清理），别接着往下跑
    if [ -n "${TRIAL_LOCK_DIR:-}" ]; then
        until mkdir "$TRIAL_LOCK_DIR" 2>/dev/null; do say "等锁 $TRIAL_LOCK_DIR"; sleep 30; done
        R_LOCKED=1
    fi
    if [ -n "${TRIAL_HOLD_FILE:-}" ] && [ ! -e "$TRIAL_HOLD_FILE" ]; then touch "$TRIAL_HOLD_FILE"; R_HOLD=1; fi
    "$PWR" --out "$out/power.jsonl" &
    R_SAMPLER=$!

    # 安静：没有发布构建、没有别的引擎在跑重活、1 分钟负载低于 LOAD_MAX（默认 4）、GPU 和神经引擎的功耗都低
    quiet() {
        pgrep -f 'tools/(release|internal_build)\.py' >/dev/null && return 1
        pgrep -f 'luoke-engine (profile|bench|kv-probe|generate)' >/dev/null && return 1
        local load
        load=$(sysctl -n vm.loadavg | awk '{print int($2)}')
        [ "$load" -lt "${LOAD_MAX:-4}" ] || return 1
        rm -f "$out/.quiet.jsonl"
        "$PWR" --out "$out/.quiet.jsonl" --for-secs 3
        "$PYC" - "$out/.quiet.jsonl" "${GPU_IDLE_MAX:-5}" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
secs = sum(r["dt"] for r in rows) or 1
gpu = sum(r["mj"]["gpu"] for r in rows) / 1000 / secs
ane = sum(r["mj"]["ane"] for r in rows) / 1000 / secs
sys.exit(0 if gpu < float(sys.argv[2]) and ane < 0.5 else 1)
PY
    }
    wait_quiet() {
        local t0
        t0=$(date +%s)
        until quiet; do
            if [ $(( $(date +%s) - t0 )) -gt "${WAIT_MAX:-7200}" ]; then
                say "等了 $((${WAIT_MAX:-7200} / 60)) 分钟还不安静，照量（报告里记着）"
                echo "{\"label\": \"$1\", \"not_quiet\": true}" >> "$out/notes.jsonl"
                return 0
            fi
            sleep 20
        done
    }
    # 每组之前：等安静，量 isecs 秒空闲功耗
    before() {
        wait_quiet "$1"
        LK_MARK_PREFIX="" "$PYC" "$T/marks.py" start "idle:$1"
        sleep "$isecs"
        LK_MARK_PREFIX="" "$PYC" "$T/marks.py" end "idle:$1"
        say "量 ${1}（1 分钟负载 $(sysctl -n vm.loadavg | awk '{print $2}')）"
    }

    case ",$only," in *,asr,*)
        local asr_list
        asr_list=$("$PYC" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['asr_models']))" "$b/manifest.json")
        for name in $asr_list; do
            local M
            M=$(find_model "$name") || { say "没有模型 ${name}，跳过"; continue; }
            local O="$out/asr/$name" P="$b/pkg/asr/$name"
            mkdir -p "$O"
            local REQ="$b/data/asr-requests.jsonl"
            before "asr-gpu@$name"
            LK_MARK_PREFIX="asr-gpu@$name" "$PYC" "$T/feed_worker.py" --out "$O/gpu.jsonl" --limit "$asr_n" -- \
                "$ENG" transcribe-worker "$M" < "$REQ" 2> "$O/gpu.err"
            before "asr-ane@$name"
            LK_MARK_PREFIX="asr-ane@$name" "$PYC" "$T/qwen3_asr.py" run --model "$M" --encoder "$P/enc" --decoder "$P/dec" --units ane --warmup \
                --requests "$REQ" --limit "$asr_n" --out "$O/ane.jsonl" > "$O/ane.log" 2>&1
            before "asr-cpu@$name"
            LK_MARK_PREFIX="asr-cpu@$name" "$PYC" "$T/qwen3_asr.py" run --model "$M" --encoder "$P/enc" --decoder "$P/dec" --units cpu --warmup \
                --requests "$REQ" --limit "$cpu_n" --out "$O/cpu.jsonl" > "$O/cpu.log" 2>&1
            wait_quiet "asr-micro@$name"
            for u in ane cpu; do
                local reps=30
                [ $u = cpu ] && reps=5
                LK_MARKS="" "$PYC" "$T/qwen3_asr.py" micro --model "$M" --encoder "$P/enc" --decoder "$P/dec" --units $u --reps $reps \
                    --out "$O/micro-$u.json" > /dev/null 2>&1
            done
            "$PYC" "$B/asr_compare.py" --refs "$b/data/asr-refs.json" --base gpu="$O/gpu.jsonl" ane="$O/ane.jsonl" cpu="$O/cpu.jsonl" \
                --out "$O/summary.json" > /dev/null
        done ;;
    esac

    case ",$only," in *,eg2,*)
        local E
        local eg2name
        eg2name=$("$PYC" -c "import json,sys; print(json.load(open(sys.argv[1]))['eg2_model'])" "$b/manifest.json")
        if E=$(find_model "$eg2name"); then
            export LK_EG2_IMAGE_BUDGETS
            LK_EG2_IMAGE_BUDGETS=$("$PYC" -c "import json,sys; print(','.join(str(x) for x in json.load(open(sys.argv[1]))['vision_sizes']))" "$b/manifest.json")
            local V="$b/pkg/eg2/vision" A="$b/pkg/eg2/audio" TP="$b/pkg/eg2/text-plugin" MM="$b/data/mm"
            before "eg2-check"
            LK_MARKS="" "$PYC" "$T/embeddinggemma2_media.py" check --model "$E" --cases "$MM" --vision "$V" --audio "$A" --text-plugin "$TP" \
                --out "$out/eg2/check-ane.json" > "$out/eg2/check-ane.log" 2>&1
            before "eg2-media-ane"
            LK_MARK_PREFIX="eg2-media-ane" "$PYC" "$T/embeddinggemma2_media.py" bench --model "$E" --cases "$MM" --vision "$V" --audio "$A" \
                --text-plugin "$TP" --out "$out/eg2/media-ane.json" > "$out/eg2/media-ane.log" 2>&1
            before "eg2-media-gpu"
            LK_MARK_PREFIX="eg2-media-gpu" "$PYM" "$T/embeddinggemma2_mlx_bench.py" --model "$E" --cases "$MM" --out "$out/eg2/media-gpu.json" \
                > "$out/eg2/media-gpu.log" 2>&1
            before "eg2-text-gpu"
            LK_MARK_PREFIX="eg2-text-gpu" "$PYC" "$T/embed_worker_bench.py" --engine "$ENG" --model "$E" --out "$out/eg2/text-gpu.json" \
                > "$out/eg2/text-gpu.log" 2>&1
            before "eg2-text-ane"
            LK_MARK_PREFIX="eg2-text-ane" "$PYC" "$T/embed_worker_bench.py" --engine "$ENG" --model "$E" --plugin "$TP" --out "$out/eg2/text-ane.json" \
                > "$out/eg2/text-ane.log" 2>&1
        else
            say "没有模型 ${eg2name}，跳过 EmbeddingGemma 2"
        fi ;;
    esac

    case ",$only," in *,score,*)
        local sname S
        sname=$("$PYC" -c "import json,sys; print(json.load(open(sys.argv[1])).get('score_model') or '')" "$b/manifest.json")
        if [ -n "$sname" ] && S=$(find_model "$sname") && [ -d "$b/pkg/score/plugin" ]; then
            mkdir -p "$out/score"
            before "score-gpu"
            LK_MARK_PREFIX="score-gpu" "$PYC" "$T/score_bench.py" --engine "$ENG" --model "$S" --out "$out/score/gpu.json" > "$out/score/gpu.log" 2>&1
            before "score-ane"
            LK_MARK_PREFIX="score-ane" "$PYC" "$T/score_bench.py" --engine "$ENG" --model "$S" --plugin "$b/pkg/score/plugin" \
                --compare "$out/score/gpu.json" --out "$out/score/ane.json" > "$out/score/ane.log" 2>&1
        else
            say "测试包里没有输入法打分模型或插件，跳过"
        fi ;;
    esac

    kill "$R_SAMPLER" 2>/dev/null || true
    wait "$R_SAMPLER" 2>/dev/null || true
    R_SAMPLER=""
    "$PYC" "$B/power_summary.py" --samples "$out/power.jsonl" --marks "$out/marks.jsonl" --out "$out/power-summary.json" > "$out/power-summary.txt"
    report "$out"
}

# 打成一个 tar 给别人：不带在这台机器上建的 Python 环境（.venv-*，换机器要重建）和跑出来的结果（runs/）
pack() {
    local b=${1:?trial.sh pack <包目录> <输出 .tar>} t=${2:?trial.sh pack <包目录> <输出 .tar>}
    b=$(cd "$b" && pwd)
    tar -cf "$t" -C "$(dirname "$b")" --exclude "$(basename "$b")/.venv-coreml" --exclude "$(basename "$b")/.venv-mlx" \
        --exclude "$(basename "$b")/runs" "$(basename "$b")"
    shasum -a 256 "$t" > "$t.sha256"
    say "好了：${t}（$(du -h "$t" | cut -f1)），校验和在 $t.sha256"
}

report() {
    local out=${1:?trial.sh report <结果目录>}
    local py=python3
    [ -x "$HERE/../../../python/bin/python3" ] && py="$HERE/../../../python/bin/python3"
    "$py" "$HERE/report.py" --run "$out" --out "$out/report.html"
    say "报告：$out/report.html"
}

case "$cmd" in
    prepare) prepare "$@" ;;
    setup) setup "$@" ;;
    run) run "$@" ;;
    report) report "$@" ;;
    pack) pack "$@" ;;
    *) die "不认识 ${cmd}（prepare、setup、run、report）" ;;
esac

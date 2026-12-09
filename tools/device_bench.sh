#!/bin/sh
# 在一台 Mac 上量一遍 `luoke-engine bench`，把结果打成一个包交回来。一条命令：
#
#   sh device_bench.sh
#
# 把这个脚本和 luoke-engine（或它的 luoke-engine-*.tar.gz）放在同一个文件夹里再跑。它会：
#   1. 核对 luoke-engine 的 sha256；
#   2. 从 Hugging Face 下模型（公开仓库，不用登录；固定在一个提交上，大文件逐个核 sha256）：
#      内存 8 GB 及以下下 Qwen3.5-0.8B-Base-4bit（0.4 GB），其余下 Qwen3.5-9B-4bit（6 GB）；
#   3. 跑 `luoke-engine bench`（约 2 分钟），同时每秒记一次内存压力和换页；
#      同一个模型量几遍时，第 2 遍起文件名后面加 -2、-3；
#   4. 删掉下的模型，把结果打成 luoke-bench-<芯片>-<内存>GB-<日期>.tar.gz，放在同一个文件夹里。
# 结果里只有芯片、内存、系统版本、机型代号、时刻、负载和量出来的数，没有机器名、用户名、路径。
# 脚本不读这个文件夹以外的东西，不装任何东西，跑完可以把整个文件夹删掉。
# 中途按 Ctrl-C 可以停：下了一半的模型会删掉（带 --keep 时留着，下次接着下）。
#
# 选项：
#   --model <组织/仓库[@提交]>   改量这个 Hugging Face 仓库（可以写几次，一个一个量；不写提交就用 main）
#   --model-dir <目录>           量一个已经在本机的模型目录（可以写几次；不删它）
#   --keep                       跑完不删下的模型
#   --label <名字>               结果包名字里用的标签（默认 芯片-内存GB）
# 环境变量：
#   LUOKE_BENCH_ENGINE_SHA256    luoke-engine 应有的 sha256；写 skip 就不核（自己编的引擎）
set -u

# 签名公证过的那一份（release bench-1127 里的 luoke-engine）
ENGINE_SHA256="${LUOKE_BENCH_ENGINE_SHA256:-bffb70039a9870d7e7dd0322aa6257fbc663cf4b53ceee611b215248598bec06}"
MODEL_SMALL="luokelabs/Qwen3.5-0.8B-Base-4bit@76ddcd734a7263fae2f7382fbe718adb16bd5f59"
MODEL_BASE="luokelabs/Qwen3.5-9B-4bit@4ddb381474ccd32db73e4cf4e36dcbd199a9edb0"
HF="https://huggingface.co"

cd "$(dirname "$0")" || exit 1
here="$(pwd)"

die() { echo "停下：$*" >&2; exit 1; }

# 中断或退出时：停掉每秒采样的后台进程，删掉自己下的、还没量完的模型
sampler=""; cur_model=""; keep=0
cleanup() {
  if [ -n "${sampler}" ]; then kill "${sampler}" 2>/dev/null; wait "${sampler}" 2>/dev/null; sampler=""; fi
  if [ -n "${cur_model}" ] && [ "${keep}" != 1 ]; then rm -rf "${cur_model}"; fi
  cur_model=""
  return 0
}
trap cleanup EXIT
trap 'cleanup; trap - EXIT; echo "停下：被中断了" >&2; exit 130' INT
trap 'cleanup; trap - EXIT; echo "停下：被中断了" >&2; exit 143' TERM

models=""; dirs=""; label=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) [ $# -ge 2 ] || die "--model 后面要写仓库"; models="${models} $2"; shift 2 ;;
    --model-dir) [ $# -ge 2 ] || die "--model-dir 后面要写目录"; dirs="${dirs}|$2"; shift 2 ;;
    --keep) keep=1; shift ;;
    --label) [ $# -ge 2 ] || die "--label 后面要写名字"; label="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) die "不认识的选项 $1（--help 看用法）" ;;
  esac
done

[ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] || die "只在 Apple 芯片的 Mac 上跑"

# ---- 引擎 ----
if [ ! -f luoke-engine ]; then
  pack=""
  for p in luoke-engine-*.tar.gz; do
    [ -f "${p}" ] && { pack="${p}"; break; }
  done
  [ -n "${pack}" ] || die "这个文件夹里没有 luoke-engine，也没有 luoke-engine-*.tar.gz"
  tar -xzf "${pack}" || die "${pack} 解不开"
  [ -f luoke-engine ] || { found="$(find . -maxdepth 3 -type f -name luoke-engine | head -1)"; [ -n "${found}" ] && cp "${found}" luoke-engine; }
  [ -f luoke-engine ] || die "${pack} 里没有 luoke-engine"
fi
chmod +x luoke-engine
engine_sha="$(shasum -a 256 luoke-engine | cut -c1-64)"
if [ "${ENGINE_SHA256}" != "skip" ] && [ "${engine_sha}" != "${ENGINE_SHA256}" ]; then
  die "luoke-engine 的 sha256 是 ${engine_sha}，应该是 ${ENGINE_SHA256}。请重新取一份"
fi
engine_version="$(./luoke-engine --version 2>/dev/null | head -1)"
[ -n "${engine_version}" ] || die "luoke-engine 起不来（系统拦下的话，到「系统设置 › 隐私与安全性」里看一眼）"

# ---- 机器 ----
chip="$(sysctl -n machdep.cpu.brand_string)"
mem_kb=$(( $(sysctl -n hw.memsize) / 1024 ))
mem_gb=$(( mem_kb / 1048576 ))
macos="$(sw_vers -productVersion)"
hw_model="$(sysctl -n hw.model)"
[ -n "${label}" ] || label="$(echo "${chip}" | sed 's/^Apple //' | tr 'A-Z ' 'a-z-')-${mem_gb}gb"
label="$(echo "${label}" | tr -c 'A-Za-z0-9._-' '-' | sed 's/-*$//')"
stamp="$(date '+%Y%m%d-%H%M')"
out="luoke-bench-${label}-${stamp}"
mkdir -p "${out}" || die "建不了 ${out}"

note() { echo "$(date '+%H:%M:%S') $*" | tee -a "${out}/notes.txt"; }
free_gb() { df -g . | tail -1 | awk '{print $4}'; }
pressure() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo "?"; }
swap_mb() { sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/'; }
state() { echo "load1 $(sysctl -n vm.loadavg | awk '{print $2}')，内存压力 $(pressure)，换页 $(swap_mb) MB，剩余磁盘 $(free_gb) GB"; }

power="$(pmset -g batt 2>/dev/null | head -1)"
case "${power}" in *"AC Power"*) power_note="接着电源" ;; *) power_note="没接电源（数会偏低，请接上电源重跑）" ;; esac
lowpower="$(pmset -g 2>/dev/null | awk '/lowpowermode/ {print $2}')"
note "机器：${chip}，${mem_gb} GB，macOS ${macos}，${hw_model}；${power_note}$([ "${lowpower:-0}" = "1" ] && echo "，开着低电量模式（请关掉重跑）")"
note "引擎：${engine_version}，sha256 ${engine_sha}"

if [ -z "${models}" ] && [ -z "${dirs}" ]; then
  if [ "${mem_gb}" -le 8 ]; then models="${MODEL_SMALL}"; else models="${MODEL_BASE}"; fi
fi

# ---- 下模型：固定在一个提交上，带 sha256 的大文件逐个核 ----
field() { plutil -extract "$2" raw -o - "$1" 2>/dev/null; }
fetch() {   # fetch <仓库> <提交> <目录>
  f_repo="$1"; f_rev="$2"; f_dir="$3"
  mkdir -p "${f_dir}"
  curl -fsSL --retry 3 -o "${f_dir}/.index.json" "${HF}/api/models/${f_repo}/revision/${f_rev}?blobs=true" || return 1
  f_n="$(field "${f_dir}/.index.json" siblings)"
  [ -n "${f_n}" ] && [ "${f_n}" -gt 1 ] 2>/dev/null || { echo "${f_repo} 是空的" >&2; return 1; }
  f_sha="$(field "${f_dir}/.index.json" sha)"
  f_i=0; f_total=0
  while [ "${f_i}" -lt "${f_n}" ]; do
    f_size="$(field "${f_dir}/.index.json" "siblings.${f_i}.size")"; f_total=$(( f_total + ${f_size:-0} )); f_i=$(( f_i + 1 ))
  done
  f_need=$(( f_total / 1073741824 + 2 ))
  [ "$(free_gb)" -ge "${f_need}" ] || { echo "磁盘只剩 $(free_gb) GB，要 ${f_need} GB" >&2; return 1; }
  f_i=0
  while [ "${f_i}" -lt "${f_n}" ]; do
    f_name="$(field "${f_dir}/.index.json" "siblings.${f_i}.rfilename")"
    f_want="$(field "${f_dir}/.index.json" "siblings.${f_i}.lfs.sha256")"
    f_i=$(( f_i + 1 ))
    case "${f_name}" in ""|/*|*..*) echo "文件名不对：${f_name}" >&2; return 1 ;; esac
    mkdir -p "${f_dir}/$(dirname "${f_name}")"
    f_size="$(field "${f_dir}/.index.json" "siblings.$(( f_i - 1 )).size")"
    echo "  下载 ${f_name}（$(( ${f_size:-0} / 1048576 )) MB）"
    curl -fsSL --retry 5 -C - -o "${f_dir}/${f_name}" "${HF}/${f_repo}/resolve/${f_sha}/${f_name}" || return 1
    if [ -n "${f_want}" ]; then
      f_got="$(shasum -a 256 "${f_dir}/${f_name}" | cut -c1-64)"
      [ "${f_got}" = "${f_want}" ] || { echo "${f_name} 的 sha256 不对" >&2; return 1; }
    fi
  done
  rm -f "${f_dir}/.index.json"
  echo "${f_sha}" > "${f_dir}/.revision"
}

# ---- 量一个模型目录 ----
bench() {   # bench <名字> <目录>
  b_name="$1"; b_dir="$2"
  b_n=2      # 同一个名字量第 2 遍起，文件名后面加 -2、-3，不盖掉前一遍
  while [ -e "${out}/bench-${b_name}.txt" ]; do b_name="$1-${b_n}"; b_n=$(( b_n + 1 )); done
  sleep 20      # 下载、解压完歇一会儿再量
  b_kb="$(du -sk "${b_dir}" 2>/dev/null | awk '{print $1}')"
  b_level="$(pressure)"
  if [ $(( ${b_kb:-0} * 2 )) -gt "${mem_kb}" ]; then
    note "提醒：${b_name} 的权重有 $(( ${b_kb:-0} / 1048576 )) GB，超过内存（${mem_gb} GB）的一半，量出来可能偏慢。请先关掉别的应用"
  fi
  if [ "${b_level}" != "1" ] && [ "${b_level}" != "?" ]; then
    note "提醒：开始前内存压力已经是 ${b_level} 级（正常是 1 级），量出来可能偏慢。请先关掉别的应用"
  fi
  : > "${out}/samples-${b_name}.txt"
  ( while :; do echo "$(date '+%H:%M:%S') $(pressure) $(swap_mb)" >> "${out}/samples-${b_name}.txt"; sleep 1; done ) &
  sampler=$!
  note "${b_name} bench 开始（$(state)）"
  ./luoke-engine bench --model-dir "${b_dir}" > "${out}/bench-${b_name}.txt" 2> "${out}/bench-${b_name}.err"
  b_rc=$?
  kill "${sampler}" 2>/dev/null; wait "${sampler}" 2>/dev/null; sampler=""
  b_peak="$(awk '{ if ($2 > p) p = $2; if ($3 > s) s = $3 } END { printf "内存压力最高 %s，换页最高 %s MB", p + 0, s + 0 }' "${out}/samples-${b_name}.txt")"
  note "${b_name} bench 结束，退出码 ${b_rc}（$(state)；跑的时候${b_peak}）"
  [ -s "${out}/bench-${b_name}.err" ] || rm -f "${out}/bench-${b_name}.err"
  [ "${b_rc}" -eq 0 ] || failed=$(( failed + 1 ))
}

failed=0
old_ifs="${IFS}"; IFS="|"
for d in ${dirs}; do
  IFS="${old_ifs}"
  [ -n "${d}" ] || continue
  [ -d "${d}" ] || { note "${d##*/}：目录不在，跳过"; failed=$(( failed + 1 )); continue; }
  bench "$(basename "${d}")" "${d}"
done
IFS="${old_ifs}"

for spec in ${models}; do
  repo="${spec%@*}"; rev="main"; [ "${spec}" != "${repo}" ] && rev="${spec##*@}"
  name="$(basename "${repo}")"; dir="model-${name}"      # 相对路径：引擎报错时不带出家目录
  cur_model="${dir}"
  note "${name} 下载开始（${repo}，$(state)）"
  if ! fetch "${repo}" "${rev}" "${dir}" 2>> "${out}/fetch.err"; then
    note "${name} 下载没成：$(tail -1 "${out}/fetch.err" 2>/dev/null)"
    failed=$(( failed + 1 )); [ "${keep}" = 1 ] || rm -rf "${dir}"; cur_model=""; continue
  fi
  note "${name} 下载完，$(du -sh "${dir}" | cut -f1 | tr -d ' ')，提交 $(cut -c1-10 "${dir}/.revision")"
  bench "${name}" "${dir}"
  [ "${keep}" = 1 ] || rm -rf "${dir}"
  cur_model=""
done
[ -s "${out}/fetch.err" ] || rm -f "${out}/fetch.err"

note "跑完了，${failed} 项没成"

# 交回去的文件里不留家目录（--model-dir 写的绝对路径、引擎和 curl 的报错里可能有）
for f in "${out}"/*; do
  [ -f "${f}" ] || continue
  if grep -qF "${HOME}" "${f}" 2>/dev/null; then
    awk -v home="${HOME}" '{ while ((i = index($0, home)) > 0) $0 = substr($0, 1, i - 1) "~" substr($0, i + length(home)); print }' "${f}" > "${f}.tmp" && mv "${f}.tmp" "${f}"
  fi
done

echo
if tar -czf "${out}.tar.gz" "${out}"; then
  rm -rf "${out}"
  echo "结果在：${here}/${out}.tar.gz"
  echo "把这个文件发回来就行。这个文件夹里别的东西都可以删。"
else
  rm -f "${out}.tar.gz"
  echo "没打成包。结果留在 ${here}/${out} 这个文件夹里，请把整个文件夹发回来。" >&2
  exit 1
fi
[ "${failed}" -eq 0 ]

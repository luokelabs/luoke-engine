#!/bin/zsh
# 在验收的机器上跑。fixtures.sh <根目录>：在 <根目录>/home 搭一个假的家目录，Hugging Face 缓存、oMLX、螺壳.app、
# 引擎自己的模型目录里各放几个模型。验收时命令行和应用都带 HOME=<根目录>/home 起，碰不到这台机器上真的模型目录。
# 真权重从这台机器上现成的目录克隆（cp -c，APFS 上不占盘），用环境变量说在哪：
#   ACCEPT_QWEN35        一个 Qwen3.5 的 MLX 模型目录（几 GB 的那种）
#   ACCEPT_QWEN4         一个和下载清单对不上的 Qwen4（自己量化的、别的仓库的）
#   ACCEPT_QWEN4_LISTED  和下载清单对得上的 Qwen4-35B-A3B-oQ3e-mtp（引擎下载的那一份；只有 README 不同也算）
#   ACCEPT_OTHER_KINDS   可以不给：放着嵌入、转写模型的目录（只为了证明这两类不列）
#   ACCEPT_PORT          引擎的端口，默认 8431（8000 可能有别的引擎占着）
# 另外现下一个 0.6 GB 的 Qwen3.5-0.8B（要联网，用 uvx 跑 hf download）：Hugging Face 缓存的真布局靠它。
set -e
ROOT=${1:?用法：fixtures.sh <根目录>}; ROOT=${ROOT:A}; H=$ROOT/home
Q35=${ACCEPT_QWEN35:?要 ACCEPT_QWEN35}; Q4=${ACCEPT_QWEN4:?要 ACCEPT_QWEN4}; Q4L=${ACCEPT_QWEN4_LISTED:?要 ACCEPT_QWEN4_LISTED}
PORT=${ACCEPT_PORT:-8431}
[ -e "$H" ] && { echo "$H 已经在了：先删掉再搭"; exit 1; }
for d in "$Q35" "$Q4" "$Q4L"; do [ -e "$d/config.json" ] || { echo "没有 $d/config.json"; exit 1; }; done

hub=$H/.cache/huggingface/hub; omlx=$H/.omlx; luoke="$H/Library/Application Support/luoke-core/models"
own="$H/Library/Application Support/LuokeEngine"
mkdir -p "$hub" "$omlx/models/half-there" "$H/omlx-elsewhere/Qwen" "$luoke" "$own/models"

# Hugging Face 缓存：一个真的用 hf 下的（blobs 加快照里的链接），两个克隆成快照的样子
HF_HOME=$H/.cache/huggingface HF_HUB_DISABLE_TELEMETRY=1 zsh -lc "uvx --from huggingface_hub hf download mlx-community/Qwen3.5-0.8B-4bit" > "$ROOT/hf-download.log" 2>&1 || true
small=("$hub"/models--mlx-community--Qwen3.5-0.8B-4bit/snapshots/*(N[1]))
[ -n "$small" ] || { echo "0.8B 没下成，见 $ROOT/hf-download.log"; exit 1; }
for pair in "Qwen3.5-9B-4bit:$Q35" "Qwen4-35B-A3B-oQ3e-mtp:$Q4L"; do
  repo=$hub/models--mlx-community--${pair%%:*}; mkdir -p "$repo/snapshots" "$repo/refs"
  cp -c -R "${pair#*:}" "$repo/snapshots/rev1"; printf rev1 > "$repo/refs/main"
done

# oMLX：设置指到别处（里面一个带组织子目录的 Qwen4），~/.omlx/models 里手放一个 0.8B 和一个残缺的目录
cp -c -R "$Q4" "$H/omlx-elsewhere/Qwen/Qwen4-35B-A3B-oQ3e-mtp"
rm -rf "$H/omlx-elsewhere/Qwen/Qwen4-35B-A3B-oQ3e-mtp/__pycache__"
mkdir -p "$omlx/models/Qwen3.5-0.8B-hand"; cp -c -L "$small"/* "$omlx/models/Qwen3.5-0.8B-hand/"
cp "$Q35/config.json" "$omlx/models/half-there/"
printf '{"version":"1.0","model":{"model_dirs":["%s"],"model_dir":"%s"}}\n' "$H/omlx-elsewhere" "$H/omlx-elsewhere" > "$omlx/settings.json"

# 螺壳.app：一个和 Hugging Face 缓存里重名的 9B，加嵌入、转写的目录
cp -c -R "$Q35" "$luoke/Qwen3.5-9B-4bit"
if [ -n "${ACCEPT_OTHER_KINDS:-}" ]; then
  for d in "$ACCEPT_OTHER_KINDS"/*(N/); do [ -e "$d/config.json" ] && [ ! -e "$luoke/${d:t}" ] && cp -c -R "$d" "$luoke/${d:t}"; done
fi

# 引擎自己的：两个真的目录（一个给窗口里的废纸篓，一个给命令行的 rm），端口换掉
for name in Own-0.8B Own-rm; do mkdir -p "$own/models/$name"; cp -c -L "$small"/* "$own/models/$name/"; done
printf '{"language":"zh","engine":{"port":%s}}\n' "$PORT" > "$own/tray.json"
echo "搭好了：HOME=$H，端口 $PORT"; df -h "$ROOT" | tail -1

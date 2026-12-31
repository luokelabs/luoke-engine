#!/bin/bash
# 把一个发过的版本同步到公开仓库：导出源码到公开 main，再把签好名、公证过的安装包挂到公开仓库的 v<版本> release。
#   tools/public_release.sh [--dry-run] <版本> [<提交>]
# 平时由 .github/workflows/public.yml 跑。先查完再推，哪一步不过就停，停下时公开仓库还没动过：
#   1. 这个仓库里有 v<版本> 的正式 release，是发行工作流建的（手工建的不签名，也就不公开）。
#      签好的四个文件（signed- 开头，出版的机器签名、公证过以后传回来的）齐、哈希对；没有就等 WAIT 分钟，还没有就停，不拿没签名的顶上。
#      两个程序要是我们的 Developer ID 签的（tools/code_signature.py）、.app 上钉着公证凭证。
#   2. 安装包里没有不能公开的东西（词表里的名字、编译机的本机路径）。
#   3. 源码、发布说明没有命中（tools/public_sync.py，和别的组件用的是同一份脚本）。
# 过了才推公开 main，在那个导出提交上建 release。做过的部分重跑会跳过，中间断了直接重跑。
# 两边的发布说明末尾都列签好的包的校验和（## SHA-256）：公开仓库的建 release 时就带着，这个仓库的最后补上。
# <提交> 默认是 tag v<版本>。tag 上有命中、后来在 main 上清掉了的，给清掉以后的提交；它和 tag 之间，编进程序的文件不能变，
# 不然公开的源码和安装包对不上。
# 要的环境变量：
#   LUOKE_LEAK_PATTERNS   词表文件（人名、机器名，一行一个正则）
#   GH_TOKEN              读这个仓库的 release、推它的 public 分支（不给就用本机的 gh 和 git 登录）
#   PUBLIC_TOKEN          推公开仓库、建 release（同上；--dry-run 用不着）
#   WAIT                  签好的包还没到时最多等几分钟，默认 0
#   LUOKE_TEAM            签名的团队号，默认是螺壳发行用的那个
set -euo pipefail
cd "$(dirname "$0")/.."
stop() { echo "停：$*" >&2; exit 1; }

dry=
[ "${1:-}" = --dry-run ] && { dry=1; shift; }
ver="${1:-}"
[[ "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || stop "版本号要写成 主.次.修订"
tag="v$ver"
rev="$(git rev-parse -q --verify "${2:-refs/tags/$tag}^{commit}")" || stop "没有 ${2:-$tag} 这个提交"
[ -s "${LUOKE_LEAK_PATTERNS:-}" ] || stop "没有词表（LUOKE_LEAK_PATTERNS）：不查泄漏就不公开"

url="$(git remote get-url origin)"
private="$(echo "$url" | sed -E 's#\.git$##; s#^.*[:/]([^/:]+/[^/]+)$#\1#')"
public="${private%-*}"
[ "$public" != "$private" ] || stop "origin（${private}）不像私有仓库"
public_url="${PUBLIC_URL:-https://github.com/$public.git}"      # 试跑时可以换成本机的一个仓库

# 令牌只给对应的那个地址用，经环境变量交给 git，不写进配置文件，也不出现在命令行上
n=0
give() {
  export "GIT_CONFIG_KEY_$n=http.$1.extraheader" "GIT_CONFIG_VALUE_$n=Authorization: Basic $(printf 'x-access-token:%s' "$2" | base64 | tr -d '\n')"
  n=$((n + 1)); export GIT_CONFIG_COUNT=$n
}
[ -z "${GH_TOKEN:-}" ] || [[ "$url" != https://github.com/* ]] || give "$url" "$GH_TOKEN"
[ -z "${PUBLIC_TOKEN:-}" ] || give "https://github.com/$public.git" "$PUBLIC_TOKEN"
gh_public() { GH_TOKEN="${PUBLIC_TOKEN:-${GH_TOKEN:-}}" gh "$@"; }

if [ "$rev" != "$(git rev-parse "$tag^{commit}")" ]; then
  git merge-base --is-ancestor "$tag" "$rev" || stop "${rev:0:7} 不在 $tag 后面"
  git diff --quiet "$tag" "$rev" -- rt LICENSE NOTICE tools/licenses tools/package.sh tools/rt_build.sh tools/rt_package.sh tools/rt_metallib.py tools/rt_third_party.py tools/third_party.py \
    || stop "$tag 到 ${rev:0:7} 之间改了编进安装包的文件：公开的源码会和安装包对不上，出一个新版本"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo "== 安装包"
[ "$(gh release view "$tag" -R "$private" --json isDraft,isPrerelease -q '.isDraft or .isPrerelease')" = false ] || stop "$tag 是草稿或者预发布"
[ "$(gh release view "$tag" -R "$private" --json author -q .author.login)" = "github-actions[bot]" ] || stop "$tag 是手工建的，不签名、不公开：出一个新版本，用发行工作流发"
mkdir "$work/assets" "$work/unpacked"
flat="luoke-engine-$ver-macos-arm64.tar.gz"
app="LuokeEngine-$ver.app.zip"
until="$((SECONDS + ${WAIT:-0} * 60))"
while :; do
  have="$(gh release view "$tag" -R "$private" --json assets -q '.assets[].name' || true)"      # 一次没连上不算，下一轮再看
  missing=
  for f in "$flat" "$flat.sha256" "$app" "$app.sha256"; do grep -qxF "signed-$f" <<< "$have" || missing="$missing signed-$f"; done
  [ -n "$missing" ] || break
  [ "$SECONDS" -lt "$until" ] || stop "签好的包没到（少${missing}）：看出版的机器签名那一步，签好传上来以后重跑"
  echo "等签好的包（少${missing}）"
  sleep 30
done
for f in "$flat" "$flat.sha256" "$app" "$app.sha256"; do
  gh release download "$tag" -R "$private" -p "signed-$f" -O "$work/assets/$f"      # .sha256 里写的是没有 signed- 的名字
done
(cd "$work/assets" && shasum -a 256 -c "$flat.sha256" "$app.sha256")
tar -xzf "$work/assets/$flat" -C "$work/unpacked"
unzip -q "$work/assets/$app" -d "$work/unpacked"
team="${LUOKE_TEAM:-NJQ5W3T9K5}"
signed="$(python3 -B tools/code_signature.py "$work/unpacked/${flat%.tar.gz}/luoke-engine" "$work/unpacked/LuokeEngine.app/Contents/MacOS/luoke-engine")" \
  || stop "signed- 开头的包没有 Developer ID 签名"
[ "$signed" = "$team"$'\n'"$team" ] || stop "安装包不是团队 $team 签的（$(tr '\n' ' ' <<< "$signed")）"
[ -s "$work/unpacked/LuokeEngine.app/Contents/CodeResources" ] || stop ".app 上没有钉公证凭证"
echo "签名：团队 ${team}，.app 钉着公证凭证"
PYTHONPATH=tools python3 -B - "$work/unpacked" "$LUOKE_LEAK_PATTERNS" <<'PY'
import re
import sys

import public_sync

# 第三方许可文本里有作者自己的邮箱，照原样带着，不查
hits, notes = public_sync.scan_dir(sys.argv[1], public_sync.load_patterns(sys.argv[2]), skip=re.compile(r"/THIRD-PARTY-(PACKAGES|LICENSES)\.txt$"))
for path, _, why, line in notes:
    print(f"  提示 {path}: [{why}] {line}")
for path, n, why, line in hits:
    print(f"  {path}:{n}: [{why}] {line}")
if hits:
    sys.exit(f"停：安装包里有 {len(hits)} 处不能公开的。二进制里的本机路径是编它的那台机器留下的：用发行工作流出的包没有这个")
print("安装包：0 命中")
PY

echo "== 发布说明"
prev="$(gh_public release list -R "$public" --limit 50 --json tagName -q '.[].tagName' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | grep -vxF "$tag" | sort -V | tail -1 || true)"
{
  echo "Luoke Engine $ver for macOS 26.2 or later on Apple silicon."
  echo
  echo "- \`$app\`: the menu bar app."
  echo "- \`$flat\`: the same engine as a single command-line executable, with its licence files."
  echo
  echo "Both are signed with a Developer ID and notarized by Apple. See [docs/usage.md](https://github.com/$public/blob/$tag/docs/usage.md) to get started."
  if [ -n "$prev" ]; then
    # 只列引擎和契约的改动，去掉 PR 号：号是私有仓库的，在公开仓库里会链到别的地方
    git log --first-parent --reverse --format='%s%x09%b%x00' "$prev..$rev" | tr '\n\0' ' \n' | while IFS=$'\t' read -r title body; do
      title="${title# }"
      case "$title" in "Merge pull request #"*) title="${body%%  *}" ;; esac
      echo "$title" | sed -nE '/^(rt|契约)[：:]/{s/ *\(#[0-9]+\) *$//; s/ *$//; s/^/- /; p;}'
    done > "$work/changes"
    if [ -s "$work/changes" ]; then echo; echo "Changes since ${prev#v} (in Chinese):"; echo; cat "$work/changes"; fi
  fi
  echo; echo "## SHA-256"; echo; echo '```'; cat "$work/assets/$flat.sha256" "$work/assets/$app.sha256"; echo '```'
} > "$work/notes.md"
cat "$work/notes.md"
PYTHONPATH=tools python3 -B - "$work/notes.md" "$LUOKE_LEAK_PATTERNS" <<'PY'
import sys

import public_sync

with open(sys.argv[1], "rb") as f:
    hits = public_sync.scan({"发布说明": (f.read(), 0o644)}, public_sync.load_patterns(sys.argv[2]))
for _, n, why, line in hits:
    print(f"  第 {n} 行: [{why}] {line}")
if hits:
    sys.exit(f"停：发布说明里有 {len(hits)} 行不能公开的")
PY

echo "== 源码"
sync=(python3 -B tools/public_sync.py sync --rev "$rev" --patterns "$LUOKE_LEAK_PATTERNS" --public-url "$public_url" --public-push-url "$public_url" --message "luoke-engine $ver")
if [ -n "$dry" ]; then
  "${sync[@]}" --dry-run
  echo "--dry-run：什么都没推"
  exit 0
fi
"${sync[@]}" --push
head="$(git ls-remote "$public_url" refs/heads/main | cut -f1)"

echo "== release"
if gh_public release view "$tag" -R "$public" >/dev/null 2>&1; then
  echo "公开仓库已经有 ${tag}，不动它"
else
  gh_public release create "$tag" -R "$public" --target "$head" --title "Luoke Engine $ver" --notes-file "$work/notes.md" "$work/assets"/*
fi

echo "== 这个仓库的发布说明"
gh release view "$tag" -R "$private" --json body -q .body > "$work/private-notes.md"
if grep -qxF '## SHA-256' "$work/private-notes.md"; then
  echo "已经有校验和，不动它"
else
  # 这边签好的包叫 signed-<名字>，.sha256 里写的是不带前缀的名字
  { echo; echo "## SHA-256"; echo; echo "签好名、公证过的两份："; echo; echo '```'; sed 's/  /  signed-/' "$work/assets/$flat.sha256" "$work/assets/$app.sha256"; echo '```'; } >> "$work/private-notes.md"
  gh release edit "$tag" -R "$private" --notes-file "$work/private-notes.md" >/dev/null \
    || stop "公开的都发好了，但这个仓库 $tag 的发布说明没写上校验和：重跑"
  echo "写上了签好的包的校验和"
fi

# 出 beta 时从私有仓库的 public 分支取导出提交，落后了那边会找不到
[ "$(git ls-remote origin refs/heads/public | cut -f1)" = "$head" ] \
  || stop "公开的都发好了，但这个仓库的 public 分支没跟上：git fetch $public_url main && git push origin $head:refs/heads/public"
echo "好了：$public $tag → ${head:0:7}"

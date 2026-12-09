#!/bin/sh
# 打引擎包 LuokeEngine.app（没签名；签名、公证在出版流程里做）。
#   tools/package.sh <输出目录>
# LUOKE_LAB=1 打实验室包 LuokeEngineLab.app（多几个开关，见 docs/plugins.md）。正式包打完会核一遍：里面查不到那几个开关。
# 出两样，里面是同一个可执行文件（着色器库嵌在里面，见 Sources/LuokeEngine/EmbeddedMetallib.swift）：
#   <输出目录>/luoke-engine-<版本>-macos-arm64/     单独用的：一个文件，拷到哪儿都能跑；也可以原样放进别的 .app（Contents/Helpers/）
#       luoke-engine
#       LICENSE、NOTICE、THIRD-PARTY-PACKAGES.txt、THIRD-PARTY-LICENSES.txt   编进去的第三方 Swift 包，连它们带的别人的代码（tools/third_party.py）
#   <输出目录>/LuokeEngine.app                      同一个文件套一层 .app（主控现在按这个名字和 bundle id 认引擎）
#       Contents/MacOS/luoke-engine、Contents/Resources/ 下同样的四个许可文件
set -eu
cd "$(dirname "$0")/.."
tools/metallib.sh --check
OUT="${1:?用法：tools/package.sh <输出目录>}"
VERSION="$(sed -n 's/^public let engineVersion = "\(.*\)"$/\1/p' Sources/LuokeEngine/Version.swift)"
[ -n "$VERSION" ] || { echo "读不到版本号"; exit 1; }
LAB_FLAGS="--plugin-unpinned --ane-below-minimum-os --device-cpu --ane-profile"
# 依赖只用 Package.resolved 里记的版本（--force-resolved-versions）：它和 Package.swift 对不上就停下，不悄悄换版本。
if [ "${LUOKE_LAB:-}" = "1" ]; then
    NAME=LuokeEngineLab; ID=ai.luoke.engine.lab; FLAT="luoke-engine-lab-$VERSION-macos-arm64"
    LUOKE_BUILD_PATH=.build-lab
    set -- --force-resolved-versions --build-path .build-lab -Xswiftc -DLUOKE_LAB
else
    NAME=LuokeEngine; ID=ai.luoke.engine; FLAT="luoke-engine-$VERSION-macos-arm64"
    LUOKE_BUILD_PATH=.build
    set -- --force-resolved-versions
fi
export LUOKE_BUILD_PATH      # tools/patch_deps.sh、tools/metallib.sh 靠它知道依赖的源码在哪个构建目录下
swift package resolve "$@"
tools/patch_deps.sh
BIN="$(swift build -c release "$@" --show-bin-path)"
mkdir -p "$BIN"
tools/metallib.sh "$BIN/embed.metallib"
swift build -c release "$@" -Xlinker -sectcreate -Xlinker __LUOKE -Xlinker __metallib -Xlinker "$BIN/embed.metallib" \
    -Xlinker -segprot -Xlinker __LUOKE -Xlinker r -Xlinker r
DIR="$OUT/$FLAT"
APP="$OUT/$NAME.app"
rm -rf "$DIR" "$APP"
mkdir -p "$DIR" "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/luoke-engine" "$DIR/luoke-engine"
strip -x "$DIR/luoke-engine"
# 嵌着的着色器库要和刚编的那份一样大（strip 不能动它）
[ "$(otool -l "$DIR/luoke-engine" | awk '/sectname __metallib/{f=1} f&&/ size /{print $2; exit}')" = "$(printf '0x%016x' "$(stat -f %z "$BIN/embed.metallib")")" ] \
    || { echo "可执行文件里嵌的着色器库不对"; exit 1; }
# 嵌着着色器库的那一段只读
otool -l "$DIR/luoke-engine" | awk '/segname __LUOKE/{f=1} f&&/maxprot/{m=$2} f&&/initprot/{print m, $2; exit}' | grep -qx '0x00000001 0x00000001' \
    || { echo "__LUOKE 段不是只读的"; exit 1; }
# 实验室的开关只许在实验室包里
for flag in $LAB_FLAGS; do
    if strings -a "$DIR/luoke-engine" | grep -q -e "$flag"; then
        [ "$NAME" = LuokeEngineLab ] || { echo "正式包里有实验室的开关 $flag"; exit 1; }
    else
        [ "$NAME" = LuokeEngine ] || { echo "实验室包里没有 $flag"; exit 1; }
    fi
done
cp LICENSE NOTICE "$DIR/"
# 编进去的第三方 Swift 包：清单和许可全文（哪个包认不出许可、表里点名的文件不在或对不上，就不出包）
python3 tools/third_party.py "$(dirname "$(dirname "$BIN")")" "$DIR" >/dev/null
# 单独一个文件、旁边什么都没有，能不能用：拷到空目录里跑自检（要 GPU 上算对）
ALONE="$(mktemp -d)"
trap 'rm -rf "$ALONE"' EXIT
cp "$DIR/luoke-engine" "$ALONE/"
"$ALONE/luoke-engine" selftest >/dev/null || { echo "单独一个文件时自检没过"; exit 1; }
# 插了库（DYLD_INSERT_LIBRARIES；这里还没签名、没开 hardened runtime，系统照办）以后，第 0 个映像是插进来的库：
# 引擎也得找到自己嵌着的那份
cc -arch arm64 -dynamiclib -o "$ALONE/inserted.dylib" -x c /dev/null
DYLD_INSERT_LIBRARIES="$ALONE/inserted.dylib" "$ALONE/luoke-engine" selftest >/dev/null || { echo "插了库以后自检没过"; exit 1; }
# 嵌着的那份坏了、旁边放一份好的 mlx.metallib：要起不来，不许退回去用旁边的（插不插库都一样）
BAD="$ALONE/bad"
mkdir "$BAD"
cp "$DIR/luoke-engine" "$BAD/luoke-engine"
cp "$BIN/embed.metallib" "$BAD/mlx.metallib"
OFFSET="$(otool -l "$BAD/luoke-engine" | awk '/sectname __metallib/{f=1} f&&/ offset /{print $2; exit}')"
dd if=/dev/zero of="$BAD/luoke-engine" bs=1 seek="$OFFSET" count=4096 conv=notrunc 2>/dev/null
codesign -f -s - "$BAD/luoke-engine" 2>/dev/null     # 改了字节要重签：不签的话系统直接杀掉进程，下面的检查就不算数了
"$BAD/luoke-engine" --version >/dev/null || { echo "改坏的那份连 --version 都跑不了，下面的检查不算数"; exit 1; }
if "$BAD/luoke-engine" selftest >/dev/null 2>&1; then echo "嵌着的着色器库坏了，却用了旁边的 mlx.metallib"; exit 1; fi
if DYLD_INSERT_LIBRARIES="$ALONE/inserted.dylib" "$BAD/luoke-engine" selftest >/dev/null 2>&1; then
    echo "插了库、嵌着的着色器库坏了，却用了旁边的 mlx.metallib"; exit 1
fi
# 套 .app 的那一份
cp "$DIR/luoke-engine" "$APP/Contents/MacOS/luoke-engine"
cp "$DIR/LICENSE" "$DIR/NOTICE" "$DIR/THIRD-PARTY-PACKAGES.txt" "$DIR/THIRD-PARTY-LICENSES.txt" "$APP/Contents/Resources/"
[ -z "$(find "$OUT/$FLAT" "$APP" -name '*.metallib')" ] || { echo "包里不该再有单独的着色器库"; exit 1; }
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>$ID</string>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleExecutable</key><string>luoke-engine</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
PLIST
plutil -lint "$APP/Contents/Info.plist" >/dev/null
# 包能不能用：在包里跑自检（要 GPU 上算对）
"$APP/Contents/MacOS/luoke-engine" selftest >/dev/null || { echo "包里的引擎自检没过"; exit 1; }
echo "${DIR}/luoke-engine（${VERSION}，$(du -sh "$DIR/luoke-engine" | cut -f1 | tr -d " ")）"
echo "${APP}"

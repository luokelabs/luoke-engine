#!/bin/sh
# 打引擎包（没有发行签名；发行签名、公证在出版流程里做）。tools/package.sh <输出目录> 调的就是这个脚本。
#   tools/rt_package.sh <输出目录>
# 出两样，里面是同一次编出来的可执行文件（着色器库由 mlx-rt 嵌在里面）；.app 里那一份按包重签过临时签名，只有签名和单独那一份不同：
#   <输出目录>/luoke-engine-<版本>-macos-arm64/     单独用的：一个文件，拷到哪儿都能跑；也可以原样放进别的 .app（Contents/Helpers/）
#       luoke-engine
#       LICENSE、NOTICE、THIRD-PARTY-PACKAGES.txt、THIRD-PARTY-LICENSES.txt   编进去的 Rust 包、MLX 和它另取的源码（tools/rt_third_party.py）
#   <输出目录>/LuokeEngine.app                      同一个文件套一层 .app（主控按这个名字和 bundle id ai.luoke.engine 认引擎）
#       Contents/MacOS/luoke-engine、Contents/Resources/ 下同样的四个许可文件
# 要 Rust、cmake、Xcode 和它的 Metal 工具链，能取 crates.io 上的包（tools/rt_build.sh）。
set -eu
cd "$(dirname "$0")/.."
OUT="${1:?用法：tools/package.sh <输出目录>}"
VERSION="$(tools/rt_version.sh)"
NAME=LuokeEngine; ID=ai.luoke.engine; FLAT="luoke-engine-$VERSION-macos-arm64"
BIN="$(tools/rt_build.sh | tail -1)"
[ -x "$BIN" ] || { echo "没编出 $BIN"; exit 1; }
DIR="$OUT/$FLAT"
APP="$OUT/$NAME.app"
rm -rf "$DIR" "$APP"
mkdir -p "$DIR" "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$DIR/luoke-engine"
strip -x "$DIR/luoke-engine"
[ "$("$DIR/luoke-engine" --version)" = "$VERSION" ] || { echo "--version 打的不是 $VERSION"; exit 1; }
# 只连系统自带的库：包里只有这一个文件，别处的动态库带不过去
OTHER="$(otool -L "$DIR/luoke-engine" | tail -n +2 | awk '{print $1}' | grep -v -e '^/usr/lib/' -e '^/System/Library/' || true)"
[ -z "$OTHER" ] || { echo "连了系统以外的动态库：$OTHER"; exit 1; }
# 嵌着的着色器库：就是这次编 MLX 时编出来的那份 mlx.metallib（strip 没动它），整个在一个不可写的段里（tools/rt_metallib.py）。
# 它是 mlx-rt 用 include_bytes! 放进来的常量，和代码在同一个只读的段里，不是链接时另加的段；构建目录里可能留着以前编的几份，
# 都交给脚本，它要其中恰好一份在可执行文件里。
set -- rt/target/release/build/mlx-rt-sys-*/out/lib/mlx.metallib
[ -f "$1" ] || { echo "rt/target 下找不到编出来的 mlx.metallib"; exit 1; }
EMBEDDED="$(python3 tools/rt_metallib.py "$DIR/luoke-engine" "$@")" || { echo "可执行文件里嵌的着色器库不对"; exit 1; }
OFFSET="${EMBEDDED%% *}"
METALLIB="${EMBEDDED#* * }"
cp LICENSE NOTICE "$DIR/"
# 编进去的第三方代码：清单和许可全文（哪个认不出许可、表里点名的文件不在或对不上，就不出包）
python3 tools/rt_third_party.py rt/target "$DIR" >/dev/null
# 单独一个文件、旁边什么都没有，能不能用：拷到空目录里跑自检（要 GPU 上算对；嵌着的着色器库用不了时自检失败）
ALONE="$(mktemp -d)"
trap 'rm -rf "$ALONE"' EXIT
cp "$DIR/luoke-engine" "$ALONE/"
(cd "$ALONE" && ./luoke-engine selftest >/dev/null) || { echo "单独一个文件时自检没过"; exit 1; }
# 嵌着的那份坏了、旁边放一份好的 mlx.metallib（可执行文件旁边和 Resources/ 下，MLX 找文件时看的两处）：要起不来，不许退回去用旁边的。
# 交给了字节以后 MLX 只用它，建不成库就报错，不再找文件（mlx-rt 给 MLX 打的补丁）；这里核的是这一条没有变。
BAD="$ALONE/bad"
mkdir -p "$BAD/Resources"
cp "$DIR/luoke-engine" "$BAD/luoke-engine"
cp "$METALLIB" "$BAD/mlx.metallib"
cp "$METALLIB" "$BAD/Resources/mlx.metallib"
dd if=/dev/zero of="$BAD/luoke-engine" bs=1 seek="$OFFSET" count=4096 conv=notrunc 2>/dev/null
codesign -f -s - "$BAD/luoke-engine" 2>/dev/null     # 改了字节要重签：不签的话系统直接杀掉进程，下面的检查就不算数了
"$BAD/luoke-engine" --version >/dev/null || { echo "改坏的那份连 --version 都跑不了，下面的检查不算数"; exit 1; }
if (cd "$BAD" && ./luoke-engine selftest >/dev/null 2>&1); then echo "嵌着的着色器库坏了，却用了旁边的 mlx.metallib"; exit 1; fi
# 以前的包（底下是 mlx-swift 的那一版）还有一项这里不用：「插了库（DYLD_INSERT_LIBRARIES）以后自检」。那一版起来时按映像的序号
# 到自己的 Mach-O 里找嵌着的那一段，插进来的库会占掉第 0 个；这里嵌着的是程序里的一个常量，直接拿地址，不按映像找，没有这个问题。
# 套 .app 的那一份
cp "$DIR/luoke-engine" "$APP/Contents/MacOS/luoke-engine"
cp "$DIR/LICENSE" "$DIR/NOTICE" "$DIR/THIRD-PARTY-PACKAGES.txt" "$DIR/THIRD-PARTY-LICENSES.txt" "$APP/Contents/Resources/"
# 访达里的图标（rt/assets/AppIcon.icns，矢量源是 rt/assets/app-icon.svg）
cp rt/assets/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
# 应用的强调色（品牌的珊瑚红，rt/assets/Assets.xcassets）：设置窗口里的开关、进度条、选中的那一段跟着它；用户在系统设置里自己选了强调色的照用户的
xcrun actool rt/assets/Assets.xcassets --compile "$APP/Contents/Resources" --platform macosx --minimum-deployment-target 26.2 \
  --output-partial-info-plist "$OUT/.assets-info.plist" >/dev/null
rm -f "$OUT/.assets-info.plist"
[ -f "$APP/Contents/Resources/Assets.car" ] || { echo "没编出 Assets.car"; exit 1; }
[ -z "$(find "$DIR" "$APP" -name '*.metallib')" ] || { echo "包里不该有单独的着色器库"; exit 1; }
# 最低系统版本照可执行文件自己记的写（编的时候 MACOSX_DEPLOYMENT_TARGET 定的）。包的最低系统版本定在 macOS 26.2：
# 编的时候设成了别的（tools/rt_build.sh 没设时用的就是 26.2），不出包。
MINOS="$(otool -l "$DIR/luoke-engine" | awk '/LC_BUILD_VERSION/{f=1} f&&/ minos /{print $2; exit}')"
[ -n "$MINOS" ] || { echo "读不到可执行文件的最低系统版本"; exit 1; }
[ "$MINOS" = 26.2 ] || { echo "可执行文件的最低系统版本是 $MINOS，包要的是 26.2（不要设 MACOSX_DEPLOYMENT_TARGET，或者设成 26.2）"; exit 1; }
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>$ID</string>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleExecutable</key><string>luoke-engine</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>NSAccentColorName</key><string>AccentColor</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>$MINOS</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
PLIST
plutil -lint "$APP/Contents/Info.plist" >/dev/null
# 按包签一遍临时签名（ad hoc，不要证书）：可执行文件带的只是链接器给的签名，不管 Info.plist 和 Resources/，原样套进 .app
# 以后整个包验不过（codesign --verify --strict 报「code has no resources but signature indicates they must be present」）。
# 这不是发行签名：没有团队标识，系统门禁照样拦；出版流程用发行证书重签时会把它换掉。
codesign --force --sign - "$APP" 2>/dev/null || { echo "给 $APP 做临时签名没成"; exit 1; }
codesign --verify --deep --strict "$APP" || { echo "$APP 验签没过"; exit 1; }
[ "$("$APP/Contents/MacOS/luoke-engine" --version)" = "$VERSION" ] || { echo "包里的引擎 --version 打的不是 $VERSION"; exit 1; }
# 重签只许动签名：.app 里那一份和单独那一份，从加载命令后面到签名数据前面（代码和数据都在这一段）要逐位相同。
# 契约测试是对着单独那一份跑的，靠这一条才算也测了 .app 里的。文件头的加载命令里有两处长度跟着签名变，不比。
sigoff() { otool -l "$1" | awk '/LC_CODE_SIGNATURE/{f=1} f&&/ dataoff /{print $2; exit}'; }
SIGOFF="$(sigoff "$DIR/luoke-engine")"
HEAD="$(otool -h "$DIR/luoke-engine" | awk 'END{print 32+$7}')"
[ -n "$SIGOFF" ] && [ "$HEAD" -gt 32 ] && [ "$SIGOFF" -gt "$HEAD" ] || { echo "读不到可执行文件的签名位置"; exit 1; }
[ "$(sigoff "$APP/Contents/MacOS/luoke-engine")" = "$SIGOFF" ] || { echo "重签以后签名数据的位置变了"; exit 1; }
CHANGED="$(cmp -l "$DIR/luoke-engine" "$APP/Contents/MacOS/luoke-engine" 2>/dev/null | awk -v h="$HEAD" -v s="$SIGOFF" '$1>h && $1<=s{n++} END{print n+0}')"
[ "$CHANGED" = 0 ] || { echo ".app 里的可执行文件和单独那一份在签名以外有 $CHANGED 个字节不同"; exit 1; }
# 包能不能用：在包里跑自检（要 GPU 上算对）
"$APP/Contents/MacOS/luoke-engine" selftest >/dev/null || { echo "包里的引擎自检没过"; exit 1; }
echo "${DIR}/luoke-engine（${VERSION}，$(du -sh "$DIR/luoke-engine" | cut -f1 | tr -d " ")，最低 macOS ${MINOS}）"
echo "${APP}"

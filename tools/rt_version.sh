#!/bin/sh
# 版本号只有一处：rt/Cargo.toml 的 version（发版流程读的就是它；--version、/v1/status 的 version 是编的时候从它来的）。
# rt/Cargo.lock 里 luoke-engine-rt 那一条是 cargo 跟着写的，要和它一样，不一样就停下。一样时打印版本号。
set -eu
cd "$(dirname "$0")/.."
VERSION="$(awk '/^\[/ {section = $0} section == "[package]" && /^version = / {gsub(/"/, "", $3); print $3; exit}' rt/Cargo.toml)"
LOCK="$(awk '/^name = "luoke-engine-rt"$/ {f=1; next} f && /^version = / {gsub(/"/, "", $3); print $3; exit}' rt/Cargo.lock)"
echo "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || { echo "读不到 rt/Cargo.toml 的版本号（要 主.次.修订）" >&2; exit 1; }
if [ "$LOCK" != "$VERSION" ]; then
    echo "版本号对不上：rt/Cargo.toml 是 $VERSION，rt/Cargo.lock 是 ${LOCK:-读不到}。改版本号时两处一起改。" >&2
    exit 1
fi
echo "$VERSION"

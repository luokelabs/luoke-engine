#!/bin/zsh
# 第 1 章：命令行（不占 GPU、不开应用）。10-cli.sh <根目录>
ROOT=${1:?根目录}; CHAPTER=10-cli; source ${0:A:h}/lib.sh
M="$B/models"
[ -z "$(app_pid)" ] || ! kill -0 $(app_pid) 2>/dev/null || { print "应用还开着：这一章要在应用没开时跑"; exit 2; }

v="$(engine --version)"
[[ "$v" =~ '^[0-9]+\.[0-9]+\.[0-9]+$' ]] && pass A01 "--version 打出版本号" || fail A01 "--version 打出版本号" "$v"
u="$(engine --help 2>&1)"; rc=$?
for word in "run <model>" "models " "pull <model>" "rm <model>" "key " "serve [--port" "inspect <model directory>"; do
  has A02 "用法里有 ${word%% *}" "$u" "luoke-engine $word"
done
engine nonsense >/dev/null 2>&1; eq A03 "不认识的命令：退出码 2" $? 2

# ---- models：四处的模型怎么列 ----
t="$(engine models)"; eq A04 "models 退出码 0" $? 0
line() { print -r -- "$t" | grep -E -- "$1" | head -1 | tr -s ' '; }
has A05 "清单里的 Qwen4 在 Hugging Face 缓存里找到：用清单的名字，ready" "$(line '^qwen4-3bit')" "qwen4-3bit Qwen4-35B-A3B-oQ3e-mtp 28.7 GB ready (Hugging Face cache)"
has A05 "清单里没有的那个：not downloaded" "$(line '^qwen4-4bit')" "Qwen4-35B-A3B-oQ4e-mtp 32.8 GB not downloaded"
has A06 "自己目录里的：ready，没有来源" "$(line ' Own-0.8B ')" "Own-0.8B 0.6 GB ready"
hasnt A06 "自己目录里的不写来源" "$(line ' Own-0.8B ')" "("
has A07 "oMLX 设置指着的目录里、和清单对不上的 Qwen4：带组织的名字" "$(line 'Qwen--Qwen4')" "Qwen--Qwen4-35B-A3B-oQ3e-mtp 28.7 GB ready (oMLX)"
has A07 "~/.omlx/models 里手放的（设置指到别处时也看）" "$(line '0.8B-hand')" "Qwen3.5-0.8B-hand 0.6 GB ready (oMLX)"
has A08 "Hugging Face 缓存里真下的" "$(line '0.8B-4bit')" "Qwen3.5-0.8B-4bit 0.6 GB ready (Hugging Face cache)"
has A08 "Hugging Face 缓存和螺壳.app 里重名的只列一个" "$(line '9B-4bit')" "ready (Hugging Face cache)"
eq A08 "重名的 9B 只有一行" "$(print -r -- "$t" | grep -c 'Qwen3.5-9B-4bit')" 1
hasnt A09 "残缺的目录不列" "$t" "half-there"
hasnt A09 "嵌入的模型不列" "$t" "embedding"
hasnt A09 "转写的模型不列" "$t" "ASR"
eq A10 "模型目录里是 5 个链接" "$(find "$M" -maxdepth 1 -type l | wc -l | tr -d ' ')" 5
eq A10 "清单里的 Qwen4 的链接指到 Hugging Face 的快照" "$(readlink "$M/Qwen4-35B-A3B-oQ3e-mtp")" "$H/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ3e-mtp/snapshots/rev1"
eq A10 "带组织的那个指到 oMLX 设置的目录" "$(readlink "$M/Qwen--Qwen4-35B-A3B-oQ3e-mtp")" "$H/omlx-elsewhere/Qwen/Qwen4-35B-A3B-oQ3e-mtp"
ok A10 "自己的还是真目录" test -d "$M/Own-0.8B" -a ! -L "$M/Own-0.8B"

# ---- inspect ----
has A11 "inspect Qwen4（没有对话模板文件）：usable: chat" "$(engine inspect "$H/omlx-elsewhere/Qwen/Qwen4-35B-A3B-oQ3e-mtp" 2>&1 | head -1)" "usable: chat"
has A11 "inspect Qwen3.5：usable: chat" "$(engine inspect "$M/Qwen3.5-0.8B-4bit" 2>&1 | head -1)" "usable: chat"
i="$(engine inspect "$H/.omlx/models/half-there" 2>&1)"; rc=$?
has A12 "inspect 残缺目录：说没有权重文件" "$i" ".safetensors"
[ $rc -ne 0 ] && pass A12 "inspect 残缺目录：退出码不是 0" || fail A12 "inspect 残缺目录：退出码不是 0" "$rc"

# ---- rm ----
r="$(engine rm qwen4-3bit 2>&1)"; rc=$?
eq A13 "rm 别处的模型（短名）：退出码 1" $rc 1
has A13 "说在谁的目录里、去那边删" "$r" "is in the Hugging Face cache"
r="$(engine rm Qwen3.5-0.8B-hand 2>&1)"; eq A13 "rm 别处的模型（目录名）：退出码 1" $? 1
has A13 "说在 oMLX 的目录里" "$r" "is in oMLX's model folder"
eq A13 "两个链接都还在" "$(find "$M" -maxdepth 1 -type l | wc -l | tr -d ' ')" 5
r="$(engine rm nosuch 2>&1)"; eq A14 "rm 没有的名字：退出码 1" $? 1
has A14 "说没有这个模型" "$r" "there is no model called nosuch"
r="$(engine rm qwen4-4bit 2>&1)"; eq A14 "rm 还没下载的：退出码 1" $? 1
has A14 "说没下载" "$r" "is not downloaded"
r="$(engine rm Own-rm 2>&1)"; eq A15 "rm 自己的模型：退出码 0" $? 0
has A15 "说移到了废纸篓" "$r" "Moved Own-rm to the Trash"
ok A15 "目录不在模型目录里了" test ! -e "$M/Own-rm"
# 废纸篓是登录用户真的那一个，和 HOME 无关：记下来，收尾时删
untrash Own-rm && pass A15 "在废纸篓里（验完拿回模型目录）" || fail A15 "在废纸篓里" "~/.Trash 下没有 Own-rm"

# ---- key ----
k="$(engine key)"; eq A16 "key：64 个字符" ${#k} 64
eq A16 "再问一次还是同一个" "$(engine key)" "$k"

# ---- 源头删了：链接和专家文件跟着没 ----
mkdir -p "$B/experts/Qwen3.5-0.8B-hand" "$B/experts/Own-0.8B"; touch "$B/experts/Qwen3.5-0.8B-hand/f" "$B/experts/Own-0.8B/f"
mv "$H/.omlx/models/Qwen3.5-0.8B-hand" "$ROOT/hand.aside"
hasnt A17 "在 oMLX 那边删掉以后 models 不再列它" "$(engine models)" "Qwen3.5-0.8B-hand"
ok A17 "链接没了" test ! -L "$M/Qwen3.5-0.8B-hand"
ok A17 "它的专家文件删了" test ! -e "$B/experts/Qwen3.5-0.8B-hand"
ok A17 "别的模型的专家文件没动" test -e "$B/experts/Own-0.8B/f"
rm -rf "$B/experts/Own-0.8B"; mv "$ROOT/hand.aside" "$H/.omlx/models/Qwen3.5-0.8B-hand"
has A17 "放回去以后又列出来" "$(engine models)" "Qwen3.5-0.8B-hand"

# ---- pull 不下载的几种 ----
r="$(engine pull nosuch 2>&1)"; eq A18 "pull 没有的名字：退出码 1" $? 1
has A18 "说没有这个模型" "$r" "there is no model called nosuch"
r="$(engine pull qwen4-3bit 2>&1)"; eq A19 "pull 别处已经有的：退出码 0，不下载" $? 0
has A19 "说已经在这台 Mac 上、在哪" "$r" "is already on this Mac, in the Hugging Face cache"
has A19 "pull 自己目录里已有的" "$(engine pull Own-0.8B 2>&1)" "is already downloaded"

# ---- run 不加载模型的几种（加载和对话在 80-gpu.sh）----
r="$(engine run 2>&1)"; eq A22 "run 不带模型：退出码 2" $? 2
has A22 "打出 run 的用法" "$r" "run <model> [prompt] [--yes] [--thinking] [--max-tokens N]"
r="$(engine run Own-0.8B hi --max-tokens 0 2>&1)"; eq A22 "run --max-tokens 0：退出码 2" $? 2
r="$(engine run nosuch hi 2>&1 </dev/null)"; eq A23 "run 没有的名字：退出码 1" $? 1
has A23 "说没有这个模型" "$r" "there is no model called nosuch"
r="$(engine run qwen4-4bit hi 2>&1 </dev/null)"; eq A24 "run 清单上还没下载的、不在终端里、没带 --yes：退出码 1，不下载" $? 1
has A24 "说没下载、多大、什么许可" "$r" "is not downloaded: 32.8 GB, Apache-2.0"
has A24 "说怎么下" "$r" "luoke-engine pull qwen4-4bit"
ok A24 "没有开始下载" test ! -e "$M/.downloads/Qwen4-35B-A3B-oQ4e-mtp"

# ---- serve 不带目录参数 ----
P=$(( $(pref engine.port) + 2 ))
HOME=$H $ENGINE serve --port $P > $RUN/serve.log 2>&1 &
sp=$!
until_ok 20 eval "curl -s -m 2 -H 'Authorization: Bearer $k' http://127.0.0.1:$P/v1/status | grep -q object" \
  && pass A20 "serve --port：起来了，带密钥问得到状态" || fail A20 "serve --port：起来了" "$(tail -3 $RUN/serve.log)"
has A20 "启动时打出地址" "$(cat $RUN/serve.log)" "on http://127.0.0.1:$P"
eq A20 "不带密钥问：401" "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P/v1/status)" 401
has A20 "状态里的版本和 --version 一样" "$(curl -s -m 2 -H "Authorization: Bearer $k" http://127.0.0.1:$P/v1/status)" "\"version\":\"$v\""
kill -INT $sp; until_ok 10 eval "! kill -0 $sp 2>/dev/null" && pass A21 "Ctrl-C 停得下来" || { fail A21 "Ctrl-C 停得下来"; kill $sp; }
finish

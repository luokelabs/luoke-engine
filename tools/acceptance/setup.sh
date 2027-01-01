#!/bin/zsh
# 在验收的机器上跑一次。setup.sh <根目录>：编三个小工具到 <根目录>/bin，建 <根目录>/run，生成图形会话里跑的 runner。
# 根目录下应该已经有 src/（这个仓库）和 out/（tools/package.sh 打出来的包）。
set -e
ROOT=${1:?用法：setup.sh <根目录>}; ROOT=${ROOT:A}; here=${0:A:h}
mkdir -p $ROOT/bin $ROOT/run/q $ROOT/run/shots $ROOT/run/results
for tool in clk see ax; do swiftc -O $here/$tool.swift -o $ROOT/bin/$tool 2>&1 | grep -E "error" -A3 || true; [ -x $ROOT/bin/$tool ] || { echo "没编出 $tool"; exit 1; }; done
# 图形会话的终端里跑的那一个：ssh 进来的 shell 不在图形会话里，发不了点击、截不了图。排在 run/q 下的 *.sh 一个个跑
cat > $ROOT/run/runner.command <<RUNNER
#!/bin/zsh
cd $ROOT/run; echo \$\$ > runner.pid
while [ ! -e q/STOP ]; do
  for f in q/*.sh(N); do zsh "\$f" > "\${f%.sh}.out" 2>&1; echo \$? > "\${f%.sh}.rc"; mv "\$f" "\${f%.sh}.ran"; done
  sleep 0.3
done
rm -f q/STOP runner.pid; exit
RUNNER
chmod +x $ROOT/run/runner.command
echo "好了。在图形会话里起 runner：open -g -a Terminal $ROOT/run/runner.command"

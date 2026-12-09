#!/bin/sh
# Second part: MLX patched (env-gated) so quantized matmul can skip the split-k kernel / lower the row limit on NAX.
set -u
cd ~/lk-kpaths
Q=src/.build/checkouts/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp
E=src/.build/arm64-apple-macosx/release/luoke-engine
chmod u+w $Q
/usr/bin/python3 qpatch.py $Q || exit 1   # 改的内容就是 mlx-qmm-nax-probe.patch
rm -f $E
sh build.sh > build2.log 2>&1; [ -x $E ] || { tail -20 build2.log; exit 1; }
R="--small-batch-bench --batch 1,4,6,8,12,13,16,17,24,32,33,34,48,64 --reps 5"
{ date; pmset -g | grep lowpowermode; uptime; } > results/env2.txt
for round in 1 2; do
  $E profile $R > results/sbb2-default-$round.txt 2>&1
  LUOKE_QMM_NAX_NO_SPLITK=1 $E profile $R > results/sbb2-nosplitk-$round.txt 2>&1
  LUOKE_QMM_NAX_NO_SPLITK=1 LUOKE_QMV_LIMIT=13 $E profile $R > results/sbb2-nosplitk-limit13-$round.txt 2>&1
  LUOKE_QMM_NAX_NO_SPLITK=1 LUOKE_QMV_LIMIT=6 $E profile $R > results/sbb2-nosplitk-limit6-$round.txt 2>&1
done
{ date; pmset -g | grep lowpowermode; uptime; } >> results/env2.txt
echo done > results/DONE2

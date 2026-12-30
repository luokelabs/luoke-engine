# Qwen4 专家留在硬盘上时，按层读提示词的分批写法，M6 32 GB

记录在 [docs/optimizations/qwen4-prefill-overlap.md](../../docs/optimizations/qwen4-prefill-overlap.md)。

- 机器：M6 32 GB；模型 Qwen4-35B-A3B-oQ3e-mtp，每层 48 个槽位。
- 每一轮都拿着机器锁量，没有别的 GPU 活。

## results/

每次跑一个 `.log`（`testExpertSlotsEndToEnd` 打出来的几行：读提示词、生成、时间线各段的秒数、进程实占）和一个 `.tokens`（每条请求生成的 token 编号，没有文字）；
带 `.tokens.margins` 的是每个位置前两名 logit 的差。

- `a19-*`：原来的写法，分段计时；`-sync` 是每段末尾等 GPU；`cold` 是冷读。
- `a20-*`：`v1`、`v2`、`v3` 是开关 1、2、3；`-long` 是长提示词。
- `a21-*`：`v3` 机器空着和冷读；`full` 是专家全在内存里。
- `a23-*`：`v7`、`v15` 机器空着和冷读。

## scripts/

脚本里的 `$WORK` 是放模型、请求文件和日志的目录。

- `e2e2.sh`：跑一次，环境变量原样带进去。`round19.sh`–`round23.sh`：各轮的跑法。`hog.py`：占住内存。
- `sim_short.py`：拿录下来的每层挑中的专家，离线模拟短的新 token 段上猜专家提前读（盖住多少、白读多少）。

# rt/ 内存上限下的长提示词，换了 mlx-rt 以后（#598）

M3 Ultra 256 GB，Qwen4-35B-A3B oQ3e（带预测层），专家全在内存，`serve` 的默认设置。提示词是合成的邮件清单。
每一格一个新起的引擎进程（`peak_bytes` 是进程起来以后的最高值）：加载，发一条短请求（`--cold` 时不发），上限用契约 §7 的接口
定在「这时占着的 + 若干 GiB」，同一条长提示词发两遍，再发一条短请求。结论和表在 [rt/README.md](../../rt/README.md) 的「还没做的」里内存上限那一条。

## scripts/

- `ceiling.py`：上面的量法。`--mails` 是提示词里几封邮件（380 封 18,978 个 token，1530 封 79,752 个），`--over` 是上限比占着的高几 GiB，
  `--kind` 是这条长提示词怎么发：一次答完（默认）、流式、`/v1/decisions`、前面带一张图。
- `speed.py`：不设上限，一条长提示词出 400 个 token，3 遍，读和出字每秒几个 token（粗看）。
- `common.py`：起引擎、发请求的公用部分。

## results/

每行一格：`requests` 里是两遍各自的结果（`status`、用了几秒、那时 `peak_bytes` 比上限高几 GiB，负的是低），`short_after` 是最后那条短请求，
`dropped` 是日志里缓存让地方的那几行。流式的 `200 then 507` 是头已经发了、接着一块错误。

- `table.jsonl`：先发过短请求的。`cold.jsonl`：不发的。
- `main.jsonl`：mlx-rt 钉在 58bef43 的构建（main）重跑的 4 格。
- `kinds.jsonl`：流式、`/v1/decisions`、带图片各三个上限（「+0.7」读之前拒，「+1.0」读到一半拒，「+1.5」答完）。
- `speed.jsonl`：`speed.py` 的输出，这个分支和 main（mlx-rt 钉在 58bef43）各两次，交替着跑。

pass-cost table (ms): 1:9.5, 2:11.8, 3:13.7, 4:16.2, 5:18.7, 6:22.0, 8:26.7, 12:40.7, 16:42.1, 24:43.3, 32:42.9

## fixed
| | requests | tokens | passes one at a time | passes with drafts | fewer passes | drafted accepted/offered | est. time vs one at a time (same table) | est. time vs pipelined one at a time (7.97 ms), leaving the draft path when nothing to verify |
|---|---|---|---|---|---|---|---|---|
| tool call | 55 | 1871 | 1816 | 1062 | 41.5% | 754/1302 | -19.9% | -9.9% |
| final answer | 24 | 922 | 898 | 874 | 2.7% | 24/106 | +1.7% | +4.7% |
| free-text reply | 24 | 1196 | 1172 | 1098 | 6.3% | 74/189 | -0.5% | +3.6% |
| all | 103 | 3989 | 3886 | 3034 | 21.9% | 852/1597 | -9.1% | -2.5% |

## calibrated
| | requests | tokens | passes one at a time | passes with drafts | fewer passes | drafted accepted/offered | est. time vs one at a time (same table) | est. time vs pipelined one at a time (7.97 ms), leaving the draft path when nothing to verify |
|---|---|---|---|---|---|---|---|---|
| tool call | 55 | 1871 | 1816 | 1055 | 41.9% | 761/1014 | -27.9% | -19.5% |
| final answer | 24 | 922 | 898 | 873 | 2.8% | 25/148 | +2.7% | +5.9% |
| free-text reply | 24 | 1196 | 1172 | 1099 | 6.2% | 73/265 | +0.9% | +5.3% |
| all | 103 | 3989 | 3886 | 3027 | 22.1% | 859/1427 | -12.1% | -6.1% |

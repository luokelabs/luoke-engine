pass-cost table (ms): 1:9.5, 2:11.8, 3:13.7, 4:16.2, 5:18.7, 6:22.0, 8:26.7, 12:40.7, 16:42.1, 24:43.3, 32:42.9

## fixed
| | requests | tokens | passes one at a time | passes with drafts | fewer passes | drafted accepted/offered | est. time vs one at a time (same table) | est. time vs pipelined one at a time (7.97 ms), leaving the draft path when nothing to verify |
|---|---|---|---|---|---|---|---|---|
| tool call | 55 | 1871 | 1816 | 998 | 45.0% | 818/1275 | -24.4% | -15.6% |
| final answer | 24 | 922 | 898 | 875 | 2.6% | 23/86 | +0.8% | +3.1% |
| free-text reply | 24 | 1196 | 1172 | 1098 | 6.3% | 74/189 | -0.5% | +3.6% |
| all | 103 | 3989 | 3886 | 2971 | 23.5% | 915/1550 | -11.4% | -5.5% |

## calibrated
| | requests | tokens | passes one at a time | passes with drafts | fewer passes | drafted accepted/offered | est. time vs one at a time (same table) | est. time vs pipelined one at a time (7.97 ms), leaving the draft path when nothing to verify |
|---|---|---|---|---|---|---|---|---|
| tool call | 55 | 1871 | 1816 | 1029 | 43.3% | 787/1095 | -27.6% | -19.5% |
| final answer | 24 | 922 | 898 | 874 | 2.7% | 24/104 | +1.4% | +3.7% |
| free-text reply | 24 | 1196 | 1172 | 1099 | 6.2% | 73/265 | +0.9% | +5.3% |
| all | 103 | 3989 | 3886 | 3002 | 22.7% | 884/1464 | -12.3% | -6.6% |

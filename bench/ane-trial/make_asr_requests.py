"""把 luoke-bench ime/voice 的音频做成转写工作进程的请求（一行一条），另存一份答案。

    python3 make_asr_requests.py <luoke-bench 目录> [<输出目录>]      出 asr-requests.jsonl、asr-refs.json

要 macOS 的 afconvert（把 flac 转成 16 kHz 单声道 PCM16）。四部分：aishell、cv（普通话）、ascend（中英混说，不指定语言）、
features（功能句，没有参考答案）。
"""
import base64, json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "ime", "voice"))
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
import common, struct, subprocess, tempfile  # noqa: E401,E402


def to_pcm(src):
    """flac → 16 kHz 单声道 PCM16。自己读 WAV 的 data 块：afconvert 出的是扩展格式的头，老的 wave 模块不认。"""
    with tempfile.TemporaryDirectory(prefix="lk-asr-") as tmp:
        out = os.path.join(tmp, "a.wav")
        subprocess.run(["/usr/bin/afconvert", src, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", out], check=True, stdout=subprocess.DEVNULL)
        raw = open(out, "rb").read()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    i, fmt = 12, None
    while i + 8 <= len(raw):
        tag, n = raw[i:i + 4], struct.unpack("<I", raw[i + 4:i + 8])[0]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", raw[i + 8:i + 24])
        if tag == b"data":
            assert fmt and fmt[1] == 1 and fmt[2] == 16000 and fmt[5] == 16, fmt
            return raw[i + 8:i + 8 + n]
        i += 8 + n + (n & 1)
    raise ValueError("没有 data 块：" + src)

out, refs = [], []
for part, language in (("aishell", "Chinese"), ("cv", "Chinese"), ("ascend", ""), ("features", "Chinese")):
    ids = sorted(f[:-5] for f in os.listdir(os.path.join(common.AUDIO, part)) if f.endswith(".flac"))
    answers = {}
    try:
        answers = {r["id"]: r.get("ref", "") for r in common.read_set(part if part != "features" else "features_audio")}
    except Exception:
        pass
    for i in ids:
        pcm = to_pcm(common.audio_path(part, i))
        out.append({"op": "transcribe", "audio": base64.b64encode(pcm).decode(), "language": language, "max_tokens": 512})
        refs.append({"part": part, "id": i, "ref": answers.get(i, ""), "secs": round(len(pcm) / 32000, 2)})
open(os.path.join(OUT, "asr-requests.jsonl"), "w").write("\n".join(json.dumps(r) for r in out) + "\n")
json.dump(refs, open(os.path.join(OUT, "asr-refs.json"), "w"), ensure_ascii=False)
print(len(out), "条，共", round(sum(r["secs"] for r in refs)), "秒")

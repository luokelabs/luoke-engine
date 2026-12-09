"""多模态嵌入的对照数据：合成的图片和声音，照 embed_worker --media 的做法算，把处理器的输出和最后的向量都存下来。
EmbeddingGemma 2 那几项（tools/ane/embeddinggemma2_media.py、embeddinggemma2_mlx_bench.py）用的就是这份：
图片、声音的预处理结果（pixel_values、input_features……）和 MLX 算出的向量。

    python make_mm_cases.py <模型目录> <embed_worker.py 所在目录> <输出目录>

要 luoke-core 原来的 Python 嵌入进程（luoke_core/worker 下的 embed_worker.py、mediaops.py）、mlx、mlx-vlm（≥ 0.7.8）、Pillow，
和 macOS 的 say。用 oMLX 自带的 Python 跑过（2026-11-13）。数据是合成的，测试包里直接带一份生成好的，换机器不用重跑。
"""
import base64, io, json, math, os, struct, subprocess, sys
import numpy as np
import mlx.core as mx
from PIL import Image, ImageDraw

model_dir, worker_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, worker_dir)
import embed_worker, mediaops  # noqa: E402


def picture(w, h, mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) * 7 + seed * 40) % 256], -1).astype(np.uint8)
    base = (base.astype(np.int16) + rng.integers(-12, 12, base.shape)).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(base, "RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([w // 5, h // 4, w // 2, h // 2], fill=(250, 240, 30))
    d.ellipse([w // 2, h // 3, w - w // 8, h - h // 6], outline=(10, 10, 10), width=max(1, w // 60))
    d.text((w // 10, h // 10), "LUOKE %d" % seed, fill=(255, 255, 255))
    return im.convert(mode)


def encoded(im, fmt, **kw):
    b = io.BytesIO(); im.save(b, fmt, **kw); return b.getvalue()


images = [
    ("png-768x768", encoded(picture(768, 768, seed=1), "PNG"), 280),
    ("png-1000x600", encoded(picture(1000, 600, seed=2), "PNG"), 280),
    ("png-333x517", encoded(picture(333, 517, seed=3), "PNG"), 280),
    ("png-64x48", encoded(picture(64, 48, seed=4), "PNG"), 280),
    ("png-gray-640x480", encoded(picture(640, 480, "L", seed=5), "PNG"), 280),
    ("png-rgba-500x500", encoded(picture(500, 500, "RGBA", seed=6), "PNG"), 280),
    ("png-2000x300", encoded(picture(2000, 300, seed=7), "PNG"), 280),
    ("jpeg-1280x720", encoded(picture(1280, 720, seed=8), "JPEG", quality=90), 280),
    ("png-1000x600-b70", encoded(picture(1000, 600, seed=2), "PNG"), 70),
    ("png-1600x1200-b560", encoded(picture(1600, 1200, seed=9), "PNG"), 560),
]


def speech(text, voice):
    f = os.path.join(out, "_tmp.wav")
    subprocess.run(["say", "-v", voice, "-o", f, "--data-format=LEI16@16000", text], check=True)
    raw = open(f, "rb").read(); os.remove(f)
    return raw


def tone(secs, rate=16000, channels=1):
    n = int(secs * rate)
    samples = [int(9000 * math.sin(i * 2 * math.pi * 440 / rate) * (0.5 + 0.5 * math.sin(i / 3000))) for i in range(n)]
    data = b"".join(struct.pack("<h", s) * channels for s in samples)
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * 2 * channels, 2 * channels, 16)
            + b"data" + struct.pack("<I", len(data)) + data)


audios = [
    ("say-en", speech("The quarterly report is due on Friday.", "Samantha")),
    ("say-zh", speech("今天下午三点开会，请大家准时参加。", "Tingting")),
    ("tone-1s", tone(1.0)),
    ("tone-0.3s", tone(0.3)),
    ("tone-44k-stereo", tone(2.0, 44100, 2)),
]

model, tok, processor, source = embed_worker.load_media_model(model_dir)
print("module", source, flush=True)
cases = []


def save(name, kind, payload_b64, inputs, vector, extra):
    arrays = {k: mx.array(np.asarray(v)) for k, v in inputs.items()}
    arrays["vector"] = mx.array(np.asarray(vector, dtype=np.float32))
    mx.save_safetensors(os.path.join(out, name + ".safetensors"), arrays)
    cases.append(dict(name=name, kind=kind, data=payload_b64, **extra))
    print(name, {k: tuple(np.asarray(v).shape) for k, v in inputs.items()}, flush=True)


for name, raw, budget in images:
    b64 = base64.b64encode(raw).decode()
    processor.image_processor.max_soft_tokens = budget
    conv = [[{"role": "user", "content": [{"type": "image", "url": mediaops.image_url(b64)}]}]]
    inputs = processor.apply_chat_template(conv, tokenize=True, return_dict=True, return_tensors="mlx")
    emb = model(**inputs).text_embeds.astype(mx.float16)
    mx.eval(emb)
    if name == "png-768x768":
        print("image prompt:", repr(processor.apply_chat_template(conv, tokenize=False)[:1])[:300], np.asarray(inputs["input_ids"])[0][:12].tolist(), flush=True)
    save(name, "image", b64, {k: np.asarray(v) for k, v in inputs.items()}, np.asarray(emb.astype(mx.float32))[0], {"budget": budget})

rate = int(getattr(processor.feature_extractor, "sampling_rate", 16000))
for name, raw in audios:
    b64 = base64.b64encode(raw).decode()
    wave = embed_worker.decode_audio(b64, rate, 30)
    conv = [[{"role": "user", "content": [{"type": "audio", "audio": wave}]}]]
    inputs = processor.apply_chat_template(conv, tokenize=True, return_dict=True, return_tensors="mlx")
    emb = model(**inputs).text_embeds.astype(mx.float16)
    mx.eval(emb)
    d = {k: np.asarray(v) for k, v in inputs.items()}
    d["waveform"] = np.asarray(wave, dtype=np.float32)
    save(name, "audio", b64, d, np.asarray(emb.astype(mx.float32))[0], {})

# 一批两条不同大小的图、两条不同长度的声音：补位以后的结果
vecs, errs = embed_worker.embed_inputs(model, tok, processor,
                                       [{"image": cases[0]["data"], "budget": 280}, {"text": "task: search result | query: 一张图"}, {"image": cases[3]["data"], "budget": 280},
                                        {"audio": cases[len(images)]["data"]}, {"audio": cases[len(images) + 3]["data"]}, {"image": "AAAA"}, {"audio": "AAAA"}],
                                       2048, 8, 2, 30)
mx.save_safetensors(os.path.join(out, "mixed.safetensors"), {"v%d" % i: mx.array(np.asarray(v, dtype=np.float32)) for i, v in enumerate(vecs) if v is not None})
json.dump({"cases": cases, "mixed_errors": errs}, open(os.path.join(out, "cases.json"), "w"))
print("mixed errors", errs)

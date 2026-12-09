#!/usr/bin/env python3
"""#142 的第 1–3 项，在一台机器上跑一遍：带宽和单条、并成一批的一步、分拣请求几条同时的重放（不带草稿、带草稿）。
    python3 m142.py <luoke-engine> <模型的上一级目录> <luoke-bench 的检出> <结果放哪> <标签>
只读模型，引擎只听回环地址，起的进程按 PID 停。"""
import http.client, json, os, re, secrets, shutil, socket, subprocess, sys, tempfile, time

BIN, MODELS, BENCH, OUT, LABEL = sys.argv[1:6]
MODEL = "Qwen3.5-9B-4bit"
os.makedirs(OUT, exist_ok=True)


def load() -> str:
    gpu = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
    m = re.search(r'"Device Utilization %"=(\d+)', gpu)
    return f"load1 {os.getloadavg()[0]:.1f}, GPU {m.group(1) if m else '?'}%"


def note(text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with open(os.path.join(OUT, "notes.txt"), "a") as f:
        f.write(line + "\n")


def run(name: str, cmd: list, timeout: int = 3600) -> None:
    note(f"{name} 开始（{load()}）")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    with open(os.path.join(OUT, name + ".txt"), "w") as f:
        f.write(p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr.strip() else ""))
    note(f"{name} 结束，退出码 {p.returncode}（{load()}）")


def watch(stop) -> None:
    """每两秒记一次整机 GPU 占用和 CPU 最高的几个别的进程（outside.jsonl），事后看有没有别的东西在抢。"""
    import threading

    def loop():
        me = os.getpid()
        while not stop.wait(2):
            gpu = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
            m = re.search(r'"Device Utilization %"=(\d+)', gpu)
            ps = subprocess.run(["/bin/ps", "-Ao", "pid=,pcpu=,comm=", "-r"], capture_output=True, text=True).stdout.splitlines()[:8]
            top = []
            for line in ps:
                a = line.split(None, 2)
                if len(a) == 3 and int(a[0]) != me and "luoke-engine" not in a[2] and float(a[1]) >= 50:
                    top.append([a[2].rsplit("/", 1)[-1][:40], round(float(a[1]))])
            with open(os.path.join(OUT, "outside.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "gpu": int(m.group(1)) if m else None, "outside": top}, ensure_ascii=False) + "\n")
    threading.Thread(target=loop, daemon=True).start()


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def serve_and_replay(name: str, extra: list, concurrency: str) -> None:
    base = tempfile.mkdtemp(prefix="m142-")
    key, port = secrets.token_hex(16), free_port()
    fd = os.open(os.path.join(base, "settings.json"), os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"auth": {"api_key": key}}, f)
    log = open(os.path.join(OUT, f"engine-{name}.log"), "w")
    proc = subprocess.Popen([BIN, "serve", "--base-path", base, "--model-dir", MODELS, "--host", "127.0.0.1", "--port", str(port),
                             "--memory-guard-gb", "0"] + extra, stdout=log, stderr=subprocess.STDOUT, cwd="/")
    try:
        h = {"Authorization": "Bearer " + key}
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.request("GET", "/v1/models", headers=h)
                if c.getresponse().status == 200:
                    break
            except OSError:
                time.sleep(0.5)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=900); c.request("POST", f"/v1/models/{MODEL}/load", headers=h)
        r = c.getresponse(); r.read()
        if r.status != 200:
            raise RuntimeError(f"加载没成 HTTP {r.status}")
        run(f"replay-{name}", [sys.executable, "-I", os.path.join(BENCH, "engine", "replay.py"), "--payloads",
                               os.path.join(BENCH, "engine", "payloads", "mail-samples.jsonl"), "--label", f"{LABEL}-{name}", "--limit", "48",
                               "--concurrency", concurrency, "--warmup", "2", "--out", OUT,
                               "--arm", f"luoke=http://127.0.0.1:{port},model={MODEL},key={key}"], timeout=7200)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30); c.request("GET", "/v1/status", headers=h)
        with open(os.path.join(OUT, f"status-{name}.json"), "wb") as f:
            f.write(c.getresponse().read())
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        shutil.rmtree(base, ignore_errors=True)
    # 空白占几成、草稿停了几次：从引擎的日志里数（只有个数）
    out = blank = stopped = 0
    for line in open(os.path.join(OUT, f"engine-{name}.log"), errors="replace"):
        m = re.search(r" out=(\d+) blank=(\d+) ", line)
        if m:
            out += int(m.group(1)); blank += int(m.group(2))
        if "draft: stopped after" in line:
            stopped += 1
    note(f"{name}：日志里 out={out} blank={blank}（{100 * blank / out:.1f}%）" if out else f"{name}：日志里没有 out=")
    if stopped:
        note(f"{name}：停下草稿、并进批 {stopped} 次")


note(f"机器：{subprocess.run(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()}，"
     f"{int(subprocess.run(['/usr/sbin/sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout) // 2**30} GB，"
     f"macOS {subprocess.run(['/usr/bin/sw_vers', '-productVersion'], capture_output=True, text=True).stdout.strip()}；{LABEL}")
import threading
_stop = threading.Event()
watch(_stop)
ONLY = os.environ.get("M142_ONLY", "").split(",") if os.environ.get("M142_ONLY") else None
M = os.path.join(MODELS, MODEL)
if ONLY:
    for name in ONLY:
        if name == "plain":
            serve_and_replay(os.environ.get("M142_NAME", "plain"), [], os.environ.get("M142_CONC", "1,2,4,6,8"))
        elif name == "draft16":
            serve_and_replay(os.environ.get("M142_NAME", "draft16"), ["--draft-tokens", "16"], os.environ.get("M142_CONC", "1,8"))
    note("补跑完了")
    sys.exit(0)
run("bench", [BIN, "bench", "--model-dir", M, "--json"])
run("profile-batch", [BIN, "profile", "--model-dir", M, "--context", "1024", "--batch", "1,2,3,4,6,8", "--json", os.path.join(OUT, "profile-batch.json")])
run("profile-marks4", [BIN, "profile", "--model-dir", M, "--context", "1024", "--batch", "1", "--marks-batch", "4", "--json", os.path.join(OUT, "profile-marks4.json")])
serve_and_replay("plain", [], "1,2,4,6,8")
serve_and_replay("draft16", ["--draft-tokens", "16"], "1,8")
note("都跑完了")

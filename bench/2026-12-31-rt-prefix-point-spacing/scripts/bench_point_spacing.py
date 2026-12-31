#!/usr/bin/env python3
"""
Benchmark --prefix-point-spacing on Qwen4-35B-A3B with memory-mapped experts.
Records only timing, token counts, memory footprint, and reply SHA-256 hashes
(never prompt/reply text).
"""
import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, key: str, payload=None, timeout: float = 300.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(base_url: str, key: str, model: str, messages: list, max_tokens: int = 32):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    first_token_at = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks.append(content)
    t1 = time.perf_counter()
    text = "".join(chunks)
    ttft_ms = (first_token_at - t0) * 1000.0 if first_token_at is not None else (t1 - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    gen_ms = (t1 - first_token_at) * 1000.0 if first_token_at is not None else 0.0
    return {
        "client_ttft_ms": round(ttft_ms, 1),
        "client_total_ms": round(total_ms, 1),
        "client_gen_ms": round(gen_ms, 1),
        "usage": usage or {},
        "reply_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "reply_chars": len(text),
    }


def rss_mib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 1)
    except Exception:
        return 0.0


def build_workloads(run_tag: str) -> list:
    # Deterministic synthetic prompts; run_tag keeps each cold workload unique if needed.
    # W1: Short single-turn cold (~55 tokens)
    w1_msgs = [
        {
            "role": "user",
            "content": (
                f"[case {run_tag}-w1] Explain in two brief sentences how virtual memory "
                "page tables map virtual addresses to physical frames on modern CPUs."
            ),
        }
    ]

    # W2 & W3: ~256-token system prompt + short user (~45 tokens), then follow-up reusing system
    sys_256 = (
        f"[profile {run_tag}-s256] You are a concise systems engineering assistant. "
        "Always answer accurately, directly, and in plain prose without markdown lists. "
        "When explaining storage systems, distinguish sequential bandwidth from random latency, "
        "and mention how operating system page caches interact with memory-mapped files under tight RAM budgets. "
        "When explaining GPU inference, separate prompt prefill from token decoding, and explain why "
        "large Mixture-of-Experts models read far more weight bytes per prefill pass than dense models of "
        "similar active parameter count. Keep every answer factual, bounded, and strictly under forty words. "
        "Do not add preambles, disclaimers, or closing remarks. Focus on concrete hardware mechanics such as "
        "cache eviction, unified memory pressure, block alignment, and prefix snapshot reuse across turns. "
        "Check every statement for numerical consistency before writing the final sentence."
    )
    w2_msgs = [
        {"role": "system", "content": sys_256},
        {
            "role": "user",
            "content": (
                "Why does splitting a single prompt prefill into three small passes hurt latency "
                "when model expert weights exceed available file cache?"
            ),
        },
    ]
    w3_msgs = [
        {"role": "system", "content": sys_256},
        {
            "role": "user",
            "content": (
                "How does skipping intermediate snapshot cuts reduce disk traffic during cold prefill "
                "without changing numerical outputs?"
            ),
        },
    ]

    # W4: Multi-turn short history cold (~330 tokens total, multiple turn boundaries)
    w4_msgs = [
        {
            "role": "system",
            "content": (
                f"[profile {run_tag}-w4] You are a concise systems assistant. "
                "Answer in one short sentence without lists or preambles."
            ),
        },
        {"role": "user", "content": "What is a memory-mapped file?"},
        {
            "role": "assistant",
            "content": "A memory-mapped file maps file bytes directly into a process's virtual address space so the OS pages them in on demand.",
        },
        {"role": "user", "content": "What happens when free RAM is smaller than the mapped file?"},
        {
            "role": "assistant",
            "content": "The OS evicts older file pages as newer ones are touched, so sequential passes re-read evicted pages from disk.",
        },
        {"role": "user", "content": "Why do short turns create extra prefix checkpoints?"},
        {
            "role": "assistant",
            "content": "The batcher stops prefill at every message boundary to save reusable prefix states.",
        },
        {
            "role": "user",
            "content": "Summarize in one sentence the trade-off between checkpoint frequency and cold prefill latency.",
        },
    ]

    # W5a & W5b: Long system (~600 tokens) + short user, then reuse
    sys_600 = (
        f"[profile {run_tag}-s600] "
        + " ".join(
            [
                f"Guideline {i}: When analyzing Apple Silicon unified memory inference with disk-mapped Mixture-of-Experts weights, "
                "account for resident shared tensors, fixed expert cache pools, OS page cache eviction, NVMe sequential read throughput, "
                "and prefix snapshot granularity across multi-turn conversations."
                for i in range(1, 16)
            ]
        )
        + " Keep every reply strictly concise and factual."
    )
    w5a_msgs = [
        {"role": "system", "content": sys_600},
        {"role": "user", "content": "State the primary bottleneck during cold prefill on a 16 GB machine."},
    ]
    w5b_msgs = [
        {"role": "system", "content": sys_600},
        {"role": "user", "content": "State the primary benefit of keeping a snapshot after a 600-token system prompt."},
    ]

    # W6: Decode throughput check (128 output tokens)
    w6_msgs = [
        {
            "role": "user",
            "content": (
                f"[case {run_tag}-w6] Write a clear four-sentence technical paragraph explaining how "
                "prefix caching works in autoregressive language model serving."
            ),
        }
    ]

    return [
        ("W1_short_cold", w1_msgs, 32),
        ("W2_sys256_cold", w2_msgs, 32),
        ("W3_sys256_reuse", w3_msgs, 32),
        ("W4_multiturn_cold", w4_msgs, 32),
        ("W5a_sys600_cold", w5a_msgs, 32),
        ("W5b_sys600_reuse", w5b_msgs, 32),
        ("W6_decode128", w6_msgs, 128),
    ]


def run_one_server(
    bin_path: str,
    model_dir: str,
    model_id: str,
    experts_dir: str,
    spacing: int,
    prefix_cache_mb: int,
    experts_gb: float,
    extra_args: list,
    workloads: list,
):
    tmp_base = tempfile.mkdtemp(prefix="luoke-spacing-bench-")
    os.chmod(tmp_base, 0o700)
    key = secrets.token_hex(16)
    settings_path = os.path.join(tmp_base, "settings.json")
    fd = os.open(settings_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"auth": {"api_key": key}}, f)
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        bin_path,
        "serve",
        "--base-path",
        tmp_base,
        "--model-dir",
        model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--qwen4-experts-dir",
        experts_dir,
        "--qwen4-experts-gb",
        str(experts_gb),
        "--qwen4-embedding-in-files",
        "--prefix-cache-mb",
        str(prefix_cache_mb),
        "--prefix-disk-mb",
        "0",
        "--prefix-point-spacing",
        str(spacing),
    ] + extra_args

    log_path = os.path.join(tmp_base, "engine.log")
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    try:
        # Wait for /v1/status
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                err_txt = open(log_path, "r", errors="replace").read()[-1000:]
                raise RuntimeError(f"Engine exited early ({proc.returncode}): {err_txt}")
            try:
                http_json(f"{base_url}/v1/status", key, timeout=2.0)
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Engine failed to start in 60s")

        # Load model
        t_load0 = time.perf_counter()
        http_json(f"{base_url}/v1/models/{model_id}/load", key, payload={}, timeout=300.0)
        load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

        # Tiny warmup (12 tokens, < 32 so leaves no prefix cache) to compile Metal pipelines
        stream_chat(
            base_url,
            key,
            model_id,
            [{"role": "user", "content": "Hi"}],
            max_tokens=4,
        )

        # Query seq baseline
        metrics_before = http_json(f"{base_url}/v1/metrics", key)
        last_seq = metrics_before.get("seq", 0)
        peak_rss_mib = rss_mib(proc.pid)

        results = {}
        for name, msgs, max_tok in workloads:
            r = stream_chat(base_url, key, model_id, msgs, max_tokens=max_tok)
            m = http_json(f"{base_url}/v1/metrics?since={last_seq}", key)
            reqs = m.get("requests") or []
            srv = reqs[-1] if reqs else {}
            if reqs:
                last_seq = m.get("seq", last_seq)
            cur_rss = rss_mib(proc.pid)
            if cur_rss > peak_rss_mib:
                peak_rss_mib = cur_rss

            comp = srv.get("completion_tokens") or r["usage"].get("completion_tokens") or 0
            srv_first = srv.get("first_ms")
            srv_total = srv.get("total_ms")
            decode_tok_s = None
            if srv_first is not None and srv_total is not None and comp > 1 and srv_total > srv_first:
                decode_tok_s = round((comp - 1) / ((srv_total - srv_first) / 1000.0), 2)
            elif r["client_gen_ms"] > 0 and comp > 1:
                decode_tok_s = round((comp - 1) / (r["client_gen_ms"] / 1000.0), 2)

            results[name] = {
                "prompt_tokens": srv.get("prompt_tokens", r["usage"].get("prompt_tokens")),
                "cached_tokens": srv.get("cached_tokens", (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                "completion_tokens": comp,
                "server_first_ms": srv_first,
                "server_total_ms": srv_total,
                "client_ttft_ms": r["client_ttft_ms"],
                "decode_tok_s": decode_tok_s,
                "reply_sha256": r["reply_sha256"],
                "rss_mib": cur_rss,
            }

        status_end = http_json(f"{base_url}/v1/status", key)
        mem_end = status_end.get("memory") or {}
        return {
            "spacing": spacing,
            "prefix_cache_mb": prefix_cache_mb,
            "load_ms": load_ms,
            "peak_rss_mib": peak_rss_mib,
            "end_memory": mem_end,
            "workloads": results,
        }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        shutil.rmtree(tmp_base, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts-dir", required=True)
    ap.add_argument("--experts-gb", type=float, default=4.0)
    ap.add_argument("--spacings", default="0,256,512")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity-check", action="store_true")
    args = ap.parse_args()

    spacings = [int(x) for x in args.spacings.split(",") if x.strip()]
    workloads = build_workloads("bench")
    runs_data = []

    # Alternate order across runs to reduce thermal/page-cache bias
    for r in range(args.runs):
        order = spacings if r % 2 == 0 else list(reversed(spacings))
        for sp in order:
            print(f"[run {r+1}/{args.runs}] spacing={sp} cache=512MB ...", flush=True)
            res = run_one_server(
                args.bin,
                args.model_dir,
                args.model,
                args.experts_dir,
                spacing=sp,
                prefix_cache_mb=512,
                experts_gb=args.experts_gb,
                extra_args=[],
                workloads=workloads,
            )
            res["run"] = r + 1
            runs_data.append(res)
            summary_str = " | ".join(
                f"{k}: {v['server_first_ms']}ms (cached={v['cached_tokens']})"
                for k, v in res["workloads"].items()
                if k != "W6_decode128"
            )
            w6 = res["workloads"]["W6_decode128"]
            print(
                f"  -> {summary_str} | W6 decode={w6['decode_tok_s']} tok/s | peak_rss={res['peak_rss_mib']} MiB",
                flush=True,
            )

    parity_data = []
    if args.parity_check:
        for sp in spacings:
            print(f"[parity] spacing={sp} cache=0MB ...", flush=True)
            res = run_one_server(
                args.bin,
                args.model_dir,
                args.model,
                args.experts_dir,
                spacing=sp,
                prefix_cache_mb=0,
                experts_gb=args.experts_gb,
                extra_args=[],
                workloads=workloads,
            )
            parity_data.append(res)

    # Aggregate summary
    agg = {}
    for sp in spacings:
        subset = [x for x in runs_data if x["spacing"] == sp]
        sp_agg = {
            "peak_rss_mib_median": round(statistics.median(x["peak_rss_mib"] for x in subset), 1),
            "workloads": {},
        }
        for name, _, _ in workloads:
            firsts = [x["workloads"][name]["server_first_ms"] for x in subset]
            decodes = [x["workloads"][name]["decode_tok_s"] for x in subset if x["workloads"][name]["decode_tok_s"] is not None]
            cached = [x["workloads"][name]["cached_tokens"] for x in subset]
            prompt = subset[0]["workloads"][name]["prompt_tokens"]
            hashes = sorted(set(x["workloads"][name]["reply_sha256"] for x in subset))
            sp_agg["workloads"][name] = {
                "prompt_tokens": prompt,
                "cached_tokens": cached[0],
                "first_ms_median": round(statistics.median(firsts), 1),
                "first_ms_min": min(firsts),
                "first_ms_max": max(firsts),
                "decode_tok_s_median": round(statistics.median(decodes), 2) if decodes else None,
                "reply_hashes": hashes,
            }
        agg[str(sp)] = sp_agg

    # Check exact parity (cache=512 vs cache=0 for each spacing)
    parity_summary = {}
    for p in parity_data:
        sp = str(p["spacing"])
        matches = {}
        for name, _, _ in workloads:
            h_nocache = p["workloads"][name]["reply_sha256"]
            h_cached = agg[sp]["workloads"][name]["reply_hashes"]
            matches[name] = (len(h_cached) == 1 and h_cached[0] == h_nocache)
        parity_summary[sp] = {
            "all_exact_match": all(matches.values()),
            "per_workload": matches,
        }

    # Also check cross-spacing parity (spacing=256/512 vs spacing=0)
    cross_spacing_match = {}
    for sp in spacings:
        if sp == 0:
            continue
        matches = {}
        for name, _, _ in workloads:
            h0 = agg["0"]["workloads"][name]["reply_hashes"]
            hs = agg[str(sp)]["workloads"][name]["reply_hashes"]
            matches[name] = (h0 == hs)
        cross_spacing_match[str(sp)] = {
            "all_exact_match_vs_0": all(matches.values()),
            "per_workload": matches,
        }

    out_obj = {
        "model": args.model,
        "experts_gb": args.experts_gb,
        "spacings": spacings,
        "runs_per_spacing": args.runs,
        "summary": agg,
        "parity_cache_on_vs_off": parity_summary,
        "cross_spacing_vs_0": cross_spacing_match,
        "raw_runs": runs_data,
        "raw_parity_nocache": parity_data,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY (median first_ms [min-max], cached_tokens) ===")
    header = f"{'Workload':<18} {'Prompt':>6} | " + " | ".join(f"{'sp=' + str(sp):<24}" for sp in spacings)
    print(header)
    print("-" * len(header))
    for name, _, _ in workloads:
        prompt = agg[str(spacings[0])]["workloads"][name]["prompt_tokens"]
        cols = []
        for sp in spacings:
            w = agg[str(sp)]["workloads"][name]
            cols.append(f"{w['first_ms_median']:6.1f}ms [{w['first_ms_min']}-{w['first_ms_max']}] c={w['cached_tokens']}")
        print(f"{name:<18} {prompt:>6} | " + " | ".join(f"{c:<24}" for c in cols))
    print("\n=== DECODE (W6_decode128 median tok/s) & PEAK RSS ===")
    for sp in spacings:
        w6 = agg[str(sp)]["workloads"]["W6_decode128"]
        print(f"spacing={sp}: decode={w6['decode_tok_s_median']} tok/s, peak_rss={agg[str(sp)]['peak_rss_mib_median']} MiB")
    if parity_summary:
        print("\n=== PARITY (cache=512MB vs cache=0MB, temperature=0) ===")
        for sp, ps in parity_summary.items():
            print(f"spacing={sp}: all_exact_match={ps['all_exact_match']} {ps['per_workload']}")
    print("\n=== CROSS-SPACING PARITY (vs spacing=0) ===")
    for sp, cs in cross_spacing_match.items():
        print(f"spacing={sp} vs 0: all_exact_match={cs['all_exact_match_vs_0']} {cs['per_workload']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Normalized cross-engine benchmark runner for HeteroAccel M0-M2.

Uses identical model, prompt, context length, output length, greedy decoding,
warmup count, and measured repetitions across:
  - hydroxl_metal     (./build/adaptive-gpu infer --backend hydroxl_metal)
  - hydroxl_cpu       (./build/adaptive-gpu infer --backend hydroxl_cpu)
  - metal             (./build/adaptive-gpu infer --backend metal)
  - llama_standalone  (./build/llama-standalone/bin/llama-cli)
  - sparecore         (optional, if built and verified)

Records prefill tok/s, decode tok/s, TTFT ms, ms/tok, mean/median/stddev/min/max,
peak RSS (/usr/bin/time -l), swap delta (sysctl vm.swapusage), and greedy parity.
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(ROOT / "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf")
DEFAULT_PROMPT = "Explain heterogeneous Mixture-of-Experts inference."


def swap_used_bytes() -> int:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", out)
        if not m:
            return 0
        val = float(m.group(1))
        unit = m.group(2)
        mult = {"M": 1024**2, "G": 1024**3, "T": 1024**4}[unit]
        return int(val * mult)
    except Exception:
        return 0


def parse_time_l(stderr_text: str) -> dict:
    rss = 0
    footprint = 0
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if m:
        rss = int(m.group(1))
    m2 = re.search(r"(\d+)\s+peak memory footprint", stderr_text)
    if m2:
        footprint = int(m2.group(1))
    return {"max_rss_bytes": rss, "peak_footprint_bytes": footprint}


def parse_adaptive_gpu(stdout: str) -> dict:
    res = {}
    m = re.search(r"Backend:\s+(\S+)\s*(?:\([^)]*\))?\s*\|\s*gpu_used=(true|false)", stdout)
    if m:
        res["actual_backend"] = m.group(1)
        res["gpu_used"] = (m.group(2) == "true")
    m = re.search(r"Load time:\s+([0-9.]+)\s*ms", stdout)
    if m:
        res["load_ms"] = float(m.group(1))
    m = re.search(r"Prompt:\s+(\d+)\s*tok\s*\(([0-9.]+)\s*ms,\s*([0-9.]+)\s*tok/s\)", stdout)
    if m:
        res["prompt_tokens"] = int(m.group(1))
        res["prompt_ms"] = float(m.group(2))
        res["prefill_tps"] = float(m.group(3))
    m = re.search(r"TTFT:\s+([0-9.]+)\s*ms", stdout)
    if m:
        res["ttft_ms"] = float(m.group(1))
    m = re.search(r"Tokens:\s+(\d+)\s*tok", stdout)
    if m:
        res["output_tokens"] = int(m.group(1))
    m = re.search(r"Speed:\s+([0-9.]+)\s*tok/s\s*\(gen=([0-9.]+)\s*ms\)", stdout)
    if m:
        res["decode_tps"] = float(m.group(1))
        res["gen_ms"] = float(m.group(2))
        if res["decode_tps"] > 0:
            res["ms_per_token"] = 1000.0 / res["decode_tps"]
    m = re.search(r"GPU HW time:\s+([0-9.]+)\s*ms\s*\(prefill=([0-9.]+)\s*ms,\s*decode=([0-9.]+)\s*ms\)\s*\|\s*Host sync=([0-9.]+)\s*ms", stdout)
    if m:
        res["gpu_hw_ms"] = float(m.group(1))
        res["prefill_gpu_hw_ms"] = float(m.group(2))
        res["decode_gpu_hw_ms"] = float(m.group(3))
        res["host_sync_ms"] = float(m.group(4))
    m = re.search(r"pressure=(\S+)", stdout)
    if m:
        res["pressure"] = m.group(1)
    # Extract generated text between dashed lines
    parts = stdout.split("---------------------------------------------")
    if len(parts) >= 3:
        res["generated_text"] = parts[1].strip()
    return res


def parse_llama_cli(stdout: str, stderr: str) -> dict:
    combined = stdout + "\n" + stderr
    res = {"actual_backend": "llama_standalone", "gpu_used": True}
    # Handle newer llama-cli summary line: "[ Prompt: 123.4 t/s | Generation: 90.2 t/s ]"
    m = re.search(r"Prompt:\s+([0-9.]+)\s*t/s\s*\|\s*Generation:\s+([0-9.]+)\s*t/s", combined)
    if m:
        res["prefill_tps"] = float(m.group(1))
        res["decode_tps"] = float(m.group(2))
        if res["decode_tps"] > 0:
            res["ms_per_token"] = 1000.0 / res["decode_tps"]
    # Also handle classic llama_perf_context_print lines
    m_pp = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(([0-9.]+)\s*tokens per second\)", combined)
    if m_pp:
        res["prompt_ms"] = float(m_pp.group(1))
        res["prompt_tokens"] = int(m_pp.group(2))
        res["prefill_tps"] = float(m_pp.group(3))
        res["ttft_ms"] = float(m_pp.group(1))
    m_tg = re.search(r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(([0-9.]+)\s*tokens per second\)", combined)
    if m_tg:
        res["gen_ms"] = float(m_tg.group(1))
        res["output_tokens"] = int(m_tg.group(2))
        res["decode_tps"] = float(m_tg.group(3))
        res["ms_per_token"] = (float(m_tg.group(1)) / max(1, int(m_tg.group(2))))
    m_ld = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", combined)
    if m_ld:
        res["load_ms"] = float(m_ld.group(1))
    # Extract clean generated text
    txt = stdout.strip()
    if "[ Prompt:" in txt:
        txt = txt.split("[ Prompt:")[0].strip()
    res["generated_text"] = txt
    return res


def summarize(samples: list, key: str) -> dict:
    vals = [s[key] for s in samples if key in s and isinstance(s[key], (int, float))]
    if not vals:
        return {}
    return {
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "stddev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def run_cmd(cmd: list, log_path: Path, timeout_s: int = 300) -> tuple:
    sw0 = swap_used_bytes()
    t0 = time.monotonic()
    proc = subprocess.run(
        ["/usr/bin/time", "-l"] + cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    wall = time.monotonic() - t0
    sw1 = swap_used_bytes()
    log_path.write_text(
        f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nWALL_S: {wall:.4f}\n"
        f"SWAP_DELTA_B: {sw1 - sw0}\n\n=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n"
    )
    return proc.returncode, proc.stdout, proc.stderr, wall, sw1 - sw0


def build_cmd(backend: str, model: str, prompt: str, n_ctx: int, max_tokens: int) -> list:
    adaptive = str(ROOT / "build/adaptive-gpu")
    llama_cli = str(ROOT / "build/llama-standalone/bin/llama-cli")
    if backend in ("hydroxl_metal", "metal", "hydroxl_cpu"):
        return [
            adaptive, "infer",
            "--model", model,
            "--backend", backend,
            "--raw", "--greedy",
            "--n-ctx", str(n_ctx),
            "--max-tokens", str(max_tokens),
            "--prompt", prompt,
        ]
    if backend == "llama_standalone":
        return [
            llama_cli,
            "-m", model,
            "-ngl", "99",
            "-c", str(n_ctx),
            "-n", str(max_tokens),
            "--temp", "0",
            "--top-k", "1",
            "-no-cnv",
            "-st",
            "--no-display-prompt",
            "-p", prompt,
        ]
    raise ValueError(f"Unsupported backend: {backend}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--backends", default="hydroxl_metal,metal,llama_standalone,hydroxl_cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "prompt": args.prompt,
        "n_ctx": args.n_ctx,
        "max_tokens": args.max_tokens,
        "warmup": args.warmup,
        "runs": args.runs,
        "greedy": True,
        "backends": {},
        "prior_user_baselines_preserved": {
            "hydroxl_benchmark_llm_legacy": {"best_tok_s": 57.1013, "runs": [50.1504, 57.1013], "note": "Bugged path ran CPU-only (ignored --gpu-layers 99)"},
            "sparecore_m5pro_default": {"tok_s": 87.2},
            "sparecore_m5pro_combined_faster_kernels": {"tok_s": 92.2},
            "llama_cpp_metal_user_report": {"tok_s": 92.5},
        },
    }

    ref_text = None
    for b in backends:
        print(f"\n=== Benchmarking {b} (warmup={args.warmup}, runs={args.runs}, max_tokens={args.max_tokens}) ===", flush=True)
        cmd = build_cmd(b, args.model, args.prompt, args.n_ctx, args.max_tokens)
        warm_samples = []
        warmup_samples = []
        for r in range(args.warmup + args.runs):
            is_warm = (r >= args.warmup)
            tag = f"{b}_run{r - args.warmup + 1}" if is_warm else f"{b}_warmup{r + 1}"
            rc, stdout, stderr, wall, sw_delta = run_cmd(cmd, log_dir / f"{tag}.log")
            tinfo = parse_time_l(stderr)
            parsed = parse_llama_cli(stdout, stderr) if b == "llama_standalone" else parse_adaptive_gpu(stdout)
            parsed.update({
                "rc": rc,
                "wall_s": round(wall, 4),
                "swap_delta_bytes": sw_delta,
                "max_rss_bytes": tinfo["max_rss_bytes"],
                "peak_footprint_bytes": tinfo["peak_footprint_bytes"],
            })
            print(
                f"  [{tag}] rc={rc} backend={parsed.get('actual_backend','?')} "
                f"pp={parsed.get('prefill_tps',0):.2f} tg={parsed.get('decode_tps',0):.2f} tok/s "
                f"ttft={parsed.get('ttft_ms',0):.1f}ms rss={parsed['max_rss_bytes']/1e9:.2f}GB "
                f"swap_d={sw_delta/1e6:+.1f}MB",
                flush=True,
            )
            if is_warm:
                warm_samples.append(parsed)
            else:
                warmup_samples.append(parsed)

        summary = {
            k: summarize(warm_samples, k)
            for k in ("prefill_tps", "decode_tps", "ttft_ms", "ms_per_token", "gen_ms", "load_ms",
                      "gpu_hw_ms", "prefill_gpu_hw_ms", "decode_gpu_hw_ms", "host_sync_ms",
                      "max_rss_bytes", "peak_footprint_bytes", "swap_delta_bytes")
        }
        sample_txt = warm_samples[0].get("generated_text", "") if warm_samples else ""
        if b == "llama_standalone" and sample_txt:
            ref_text = sample_txt
        report["backends"][b] = {
            "command": " ".join(cmd),
            "warmup": warmup_samples,
            "samples": warm_samples,
            "summary": summary,
            "sample_text_prefix": sample_txt[:200],
        }

    # Record greedy prefix parity against llama_standalone if present
    if ref_text:
        for b, data in report["backends"].items():
            txt = data["samples"][0].get("generated_text", "") if data["samples"] else ""
            common = 0
            for c1, c2 in zip(txt, ref_text):
                if c1 != c2:
                    break
                common += 1
            data["parity_vs_llama_prefix_chars"] = common
            data["parity_exact_match"] = (txt == ref_text and len(txt) > 0)

    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved normalized benchmark JSON: {out_path}")


if __name__ == "__main__":
    main()

"""E6-a: does latency follow RNGD's compiled buckets? Fine sweeps of prompt length and image size.

RNGD runs only shapes compiled into the FXB (2B FXB: prefill attention 128/256/512/1024/2048/4096/8192 tokens,
vision encoder 256/1024/2304/3136/4096/... patches, decode attention buckets by context length), so an input is
padded up to the next bucket. If so, TTFT is a staircase in prompt tokens and image patches, while on a GPU
(vLLM, dynamic shapes) it grows smoothly. Sweeps (cells interleaved in random order every repetition):
  text  : text-only prompts of exactly N tokens (random single-token words, never repeated between requests),
          N on a coarse grid plus +-1..8 tokens around every bucket edge; 24 output tokens (TPOT vs context)
  image : one random-noise image (fresh per request: the server caches images by content) of side 256..1024 px
          in 32 px steps plus conveyor-frame rectangles; 8 output tokens
Server-side TTFT comes from /metrics deltas (furiosa-llm or vLLM metric names), client TTFT from streaming.

  conc  : (--conc N ...) N concurrent text requests of --conc-tokens tokens: does the scheduler batch them?

Usage: python -m bench.e6_buckets --tag 2b [--sweeps text image] [--reps 5] [--port 8000] [--no-monitor]
       python -m bench.e6_buckets --tag 8b1card --sweeps text --edges 128 256 384 512 640 768 1024 2048 \
              --monitor-devices 3 --conc 1 2 4 8 16      (Qwen3-8B-FP8 on one card; set QWEN_PROCESSOR)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from agent.vlm_client import VLMClient, encode_image
from bench.tokens import count_tokens, single_token_words

EDGES = [128, 256, 512, 1024, 2048]


def text_targets(edges: list[int]) -> list[int]:
    return sorted(set(range(64, 2241, 64)) | {e + d for e in edges for d in (-8, -4, -2, -1, 0, 1, 2, 4, 8)})


IMAGE_SIZES = [(s, s) for s in range(256, 1025, 32)] + [(1024, 512), (1024, 576), (960, 480), (896, 448), (768, 384)]
TTFT = ("furiosa_llm_time_to_first_token_seconds", "vllm:time_to_first_token_seconds")
ITL = ("furiosa_llm_inter_token_latency_seconds", "vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds")
TASK = " Now count from 1 to 60, separated by commas."


def scrape(port: int) -> dict[str, float]:
    """Sum of `<metric>_sum` / `_count` over label sets, for the TTFT and inter-token metrics."""
    text = urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=10).read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^([\w:]+?)(_sum|_count)(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if m and m.group(1) in TTFT + ITL:
            key = ("ttft" if m.group(1) in TTFT else "itl") + m.group(2)
            out[key] = out.get(key, 0.0) + float(m.group(4))
    return out


def delta_mean(before: dict, after: dict, name: str) -> float | None:
    n = after.get(name + "_count", 0) - before.get(name + "_count", 0)
    return (after.get(name + "_sum", 0) - before.get(name + "_sum", 0)) / n if n else None


class TextPrompts:
    """Messages of an exact token count: system + filler words + TASK."""

    def __init__(self, rng: random.Random):
        self.rng, self.words = rng, single_token_words()
        self.overhead = count_tokens(self._messages(0))

    def _messages(self, k: int) -> list[dict]:
        filler = "".join(" " + self.rng.choice(self.words) for _ in range(k))
        return [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Ignore these words:" + filler + "." + TASK}]

    def make(self, n: int) -> tuple[list[dict], int]:
        """Adjust the word count until the prompt is exactly n tokens (word boundaries shift the count by ~1)."""
        k = max(0, n - self.overhead)
        for _ in range(4):
            msgs = self._messages(k)
            got = count_tokens(msgs)
            if got == n or (k == 0 and got > n):
                break
            k = max(0, k + n - got)
        return msgs, got


def noise_image(w: int, h: int, rng: np.random.Generator) -> Image.Image:
    """Smooth random colour field (PNG stays small, every request is a different image)."""
    small = rng.integers(0, 256, (max(2, h // 32), max(2, w // 32), 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.BILINEAR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sweeps", nargs="+", default=["text", "image"], choices=["text", "image"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-monitor", action="store_true", help="no furiosa-smi power sampling (GPU / mock)")
    ap.add_argument("--limit", type=int, default=0, help="cells per sweep, 0 = all (rehearsal)")
    ap.add_argument("--edges", type=int, nargs="+", default=EDGES, help="prefill bucket edges to probe finely")
    ap.add_argument("--monitor-devices", type=int, nargs="+", help="furiosa-smi device indices to sample (default all)")
    ap.add_argument("--conc", type=int, nargs="*", default=[], help="concurrency levels for the conc sweep")
    ap.add_argument("--conc-tokens", type=int, default=600)
    ap.add_argument("--conc-rounds", type=int, default=8)
    args = ap.parse_args()

    rng, nrng = random.Random(0), np.random.default_rng(0)
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    text = TextPrompts(rng)
    cells = []
    if "text" in args.sweeps:
        text_n = text_targets(args.edges)
        cells += [("text", n) for n in (text_n[: args.limit] if args.limit else text_n)]
    if "image" in args.sweeps:
        cells += [("image", wh) for wh in (IMAGE_SIZES[: args.limit] if args.limit else IMAGE_SIZES)]

    def request(kind: str, cell) -> dict:
        if kind == "text":
            msgs, n_tok = text.make(cell)
            max_tokens, w, h = 24, None, None
        else:
            w, h = cell
            msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": encode_image(noise_image(w, h, nrng))}},
                {"type": "text", "text": "Name the main colour of this image in one word."}]}]
            n_tok, max_tokens = count_tokens(msgs), 8
        before = scrape(args.port)
        r = client.chat(msgs, max_tokens=max_tokens)
        after = scrape(args.port)
        return {"sweep": kind, "target": cell if kind == "text" else None, "w": w, "h": h,
                "patches": (w // 16) * (h // 16) if w else None, "prompt_tokens": n_tok,
                "usage_prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "ttft_s": r.ttft_s, "tpot_s": r.tpot_s, "e2e_s": r.e2e_s,
                "server_ttft_s": delta_mean(before, after, "ttft"), "server_itl_s": delta_mean(before, after, "itl"),
                "t0": r.t_sent, "t1": r.t_end}

    out_dir = Path("results/e6")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"e6_buckets_{args.tag}_{stamp}.jsonl"
    if args.no_monitor:
        mon_ctx = nullcontext(None)
    else:
        from bench.npu_monitor import NpuMonitor
        mon_ctx = NpuMonitor(out_dir / f"e6_buckets_{args.tag}_{stamp}_npu.jsonl", device_ids=args.monitor_devices)
    print(f"{args.tag}: {len(cells)} cells x {args.reps} reps, text overhead {text.overhead} tokens", flush=True)
    with path.open("w") as f, mon_ctx as mon:
        for kind, cell in cells[: args.warmup]:
            request(kind, cell)
        t_start = time.time()
        for rep in range(args.reps):
            order = cells[:]
            rng.shuffle(order)
            for kind, cell in order:
                rec = request(kind, cell) | {"tag": args.tag, "rep": rep}
                if mon is not None:
                    w = mon.window(rec["t0"], rec["t1"])
                    rec |= {"npu_power_w": w["power_w"], "npu_pe_util": w["pe_util"]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(f"rep {rep + 1}/{args.reps} done, {time.time() - t_start:.0f} s", flush=True)
        if args.conc:
            conc_sweep(args, text, client, f, mon)
    print("saved", path)


def conc_sweep(args, text: TextPrompts, client: VLMClient, f, mon) -> None:
    """N concurrent text requests (all different) per round: wall time, per-request TTFT/TPOT, requests/s."""
    from concurrent.futures import ThreadPoolExecutor
    import statistics as st
    n_max = max(args.conc)
    # every request gets its own random prompt (no reuse, so no prefix-cache hits)
    prompts = [text.make(args.conc_tokens)[0] for _ in range(n_max + sum(args.conc) * args.conc_rounds)]
    with ThreadPoolExecutor(max_workers=n_max) as pool:
        list(pool.map(lambda m: client.chat(m, max_tokens=24), prompts[:n_max]))   # warm-up
        print(f"{'N':>3s} {'wall p50':>8s} {'ttft p50':>8s} {'tpot p50':>8s} {'req/s':>6s}", flush=True)
        k = n_max
        for n in args.conc:
            walls, reqs = [], []
            for rnd in range(args.conc_rounds):
                batch, k = prompts[k:k + n], k + n
                t0 = time.perf_counter()
                rs = list(pool.map(lambda m: client.chat(m, max_tokens=24), batch))
                t1 = time.perf_counter()
                walls.append(t1 - t0)
                rr = [{"ttft_s": r.ttft_s, "tpot_s": r.tpot_s, "e2e_s": r.e2e_s, "completion_tokens": r.completion_tokens} for r in rs]
                reqs += rr
                rec = {"sweep": "conc", "tag": args.tag, "conc": n, "round": rnd, "prompt_tokens": args.conc_tokens,
                       "wall_s": t1 - t0, "requests": rr}
                if mon is not None:
                    w = mon.window(t0, t1)
                    rec |= {"npu_power_w": w["power_w"], "npu_pe_util": w["pe_util"]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(f"{n:3d} {st.median(walls):8.3f} {st.median(r['ttft_s'] for r in reqs):8.3f} "
                  f"{st.median(r['tpot_s'] for r in reqs) * 1e3:7.1f}m {n / st.median(walls):6.1f}", flush=True)


if __name__ == "__main__":
    main()

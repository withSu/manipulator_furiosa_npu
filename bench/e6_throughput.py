"""E6 throughput: inspection requests per second at a given client concurrency, on the cached crops. On SDK 2026.3 a
Qwen3-VL server ran concurrent requests one at a time; SDK 2026.4 can serve a one-card model on several cards as
data-parallel replicas behind one endpoint (serve/serve.sh 2b4 = 2B on all four cards), so throughput should grow
with concurrency up to the number of replicas while the per-request latency stays put.
Each level sends the same items in the same order (configuration and prompt as in bench/e6_record.py).
SDK 2026.4 reuses both the prefix cache and the vision embedding of an image it has seen (content-derived media IDs),
so without --salt every level after the first measures repeated images. --salt gives every request its own query
image (corner pixel nudged, as in bench/e6_record.py) while the reference stays shared, as on a real line.
--monitor samples RNGD power (bench/npu_monitor.py) and adds the mean power and energy per request to each level.

Usage: python -m bench.e6_throughput --tag 2b4-dp4 --prompt B --config align --conc 1 2 4 8 --requests 160
       python -m bench.e6_throughput --tag 4b4-dp4-salt --prompt A --config align_v --layout textfirst --salt --monitor
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from agent.vlm_client import VLMClient, encode_image
from bench.e2_anomaly import PROMPTS, parse, to_square
from bench.e6_record import CONFIGS, OUTPUT, cached_items, messages, salted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt", default="B", choices=list(PROMPTS))
    ap.add_argument("--config", default="align")
    ap.add_argument("--categories", nargs="+", default=["bagel", "carrot", "potato"])
    ap.add_argument("--conc", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=160, help="requests per concurrency level")
    ap.add_argument("--layout", default="imgfirst", choices=["imgfirst", "textfirst"])
    ap.add_argument("--salt", action="store_true", help="a query image the server has never seen for every request")
    ap.add_argument("--monitor", action="store_true", help="sample RNGD power per level (furiosa-smi)")
    ap.add_argument("--monitor-devices", type=int, nargs="+", help="furiosa-smi device indices (default all)")
    args = ap.parse_args()

    base, _, suffix = args.config.partition("_")
    ref_res, q_res = CONFIGS[base]
    schema = OUTPUT[suffix] if suffix else PROMPTS[args.prompt][0]
    pool = []   # (category, reference URL, query image)
    for cat in args.categories:
        items, ref = cached_items(cat)
        ref_url = encode_image(to_square(ref, ref_res)) if ref_res else None
        pool += [(cat, ref_url, to_square(it["crop"], q_res)) for it in items]
    sent = 0   # requests built so far: with --salt, the k-th use of an item gets salt k (unique per item up to 255 uses)

    def build(n: int) -> list:
        """The next n requests, pre-encoded so the clients only time the request itself."""
        nonlocal sent
        out = []
        for i in range(sent, sent + n):
            cat, ref_url, img = pool[i % len(pool)]
            img = salted(img, i // len(pool) + 1) if args.salt else img
            out.append(messages(cat, args.prompt, ref_url, encode_image(img), args.layout))
        sent += n
        return out

    fixed = None if args.salt else build(args.requests)
    local = threading.local()

    def one(msgs):
        if not hasattr(local, "client"):
            local.client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
        t0 = time.perf_counter()
        r = local.client.chat(msgs, json_schema=schema, max_tokens=64, t_start=t0)
        return {"e2e_s": r.e2e_s, "ttft_s": r.ttft_s, "completion_tokens": r.completion_tokens, "ok": parse(r.text) is not None
                or r.text.strip() in ("true", "false")}

    one(fixed[0] if fixed else build(1)[0])   # warm-up
    stamp = time.strftime('%Y%m%d-%H%M%S')
    path = Path("results/e6") / f"e6_throughput_{args.tag}_{stamp}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.monitor:
        from bench.npu_monitor import NpuMonitor
        mon_ctx = NpuMonitor(path.with_name(f"e6_throughput_{args.tag}_{stamp}_npu.jsonl"), device_ids=args.monitor_devices)
    else:
        mon_ctx = nullcontext(None)
    with path.open("w") as f, mon_ctx as mon:
        for n in args.conc:
            reqs = fixed or build(args.requests)
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as ex:
                rows = list(ex.map(one, reqs))
            t1 = time.perf_counter()
            wall = t1 - t0
            e2e = sorted(r["e2e_s"] for r in rows)
            rec = {"tag": args.tag, "prompt": args.prompt, "config": args.config, "layout": args.layout,
                   "salt": args.salt, "conc": n, "requests": len(rows), "wall_s": wall, "req_per_s": len(rows) / wall,
                   "e2e_p50": st.median(e2e), "e2e_p95": st.quantiles(e2e, n=20)[18],
                   "out_p50": st.median(r["completion_tokens"] for r in rows), "failed": sum(not r["ok"] for r in rows)}
            if mon:
                w = mon.window(t0, t1)
                rec |= {"power_w": w["power_w"], "pe_util": w["pe_util"], "j_per_req": w["energy_j"] / len(rows)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            power = f"  {rec['power_w']:5.0f} W  {rec['j_per_req']:5.2f} J/req" if mon else ""
            print(f"{args.tag} conc={n:2d} {rec['req_per_s']:6.2f} req/s  e2e p50 {rec['e2e_p50'] * 1e3:5.0f} ms  "
                  f"p95 {rec['e2e_p95'] * 1e3:5.0f} ms  failed {rec['failed']}{power}", flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

"""Branch 2 (NPU session 4, GPU night run; 2026-11-02): with [system][question][reference] cached, what does the query
image alone cost? Prompt A, bagel / carrot / potato, configurations base / align / align_v, prompt layouts imgfirst
(reference, query, question) and textfirst (question, reference, query), prefix caching on / off. Every request has its
own query image (--salt), so the cache can hold only what items share: the system prompt, the reference and (textfirst)
the question.
Also the query-size probe (32B, textfirst, cache on: align_v with a 512 / 448 / 384 / 320 / 256 px query) and the
image-only prefill staircase of NPU session 5.
Usage: python -m analysis.e6_session4 [--gpu results/gpu_g4_night]
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from collections import defaultdict

from analysis.e6_session3 import CATS, bal_acc

CONFIGS = ["base", "align", "align_v"]
QSIZE = ["align_v", "q448_v", "q384_v", "q320_v", "fit256_v"]


def rows(pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(pattern, recursive=True)):
        if not p.endswith("_npu.jsonl"):
            out += [json.loads(line) for line in open(p)]
    return out


def cell(rs: list[dict]) -> dict:
    ok = [r for r in rs if r.get("pred_defective") is not None]
    e2e = sorted(r["e2e_s"] for r in ok)
    return {"n": len(rs), "fail": len(rs) - len(ok), "tok": st.median(r["prompt_tokens"] for r in rs),
            "e2e": st.median(e2e), "p95": st.quantiles(e2e, n=20)[18], "ttft": st.median(r["ttft_s"] for r in ok),
            "out": st.median(r["completion_tokens"] for r in ok),
            **{c: bal_acc([r for r in ok if r["category"] == c], lambda r: r["is_defect"])[0] for c in CATS}}


HEAD = f"{'':34s} {'n':>4s} {'fail':>4s} {'tok':>4s} {'e2e':>5s} {'p95':>5s} {'ttft':>5s} {'out':>3s}  " + \
       "  ".join(f"{c:>6s}" for c in CATS)


def line(key: str, c: dict) -> str:
    return (f"{key:34s} {c['n']:4d} {c['fail']:4d} {c['tok']:4.0f} {c['e2e'] * 1e3:5.0f} {c['p95'] * 1e3:5.0f} "
            f"{c['ttft'] * 1e3:5.0f} {c['out']:3.0f}  " + "  ".join(f"{c[x]:6.3f}" for x in CATS))


def branch2(title: str, tags: dict[str, str]) -> dict:
    """tags: label -> results glob. Returns {(label, cache, layout, config): cell}."""
    print(f"\n## {title} (latency in ms, medians; accuracy = balanced accuracy per category)")
    print(HEAD)
    cells = {}
    for label, pattern in tags.items():
        for cache in ("on", "off"):
            rs = rows(pattern.format(cache=cache))
            if not rs:
                continue
            by = defaultdict(list)
            for r in rs:
                by[(r["layout"], r["config"])].append(r)
            for lay in ("imgfirst", "textfirst"):
                for c in CONFIGS:
                    if (lay, c) in by:
                        cells[(label, cache, lay, c)] = cell(by[(lay, c)])
                        print(line(f"{label} cache {cache:3s} {lay:9s} {c}", cells[(label, cache, lay, c)]))
    print("\nprefix cache gain (TTFT off - on, ms) / textfirst gain (TTFT imgfirst - textfirst, cache on, ms)")
    for label in tags:
        for c in CONFIGS:
            g = [cells[(label, "off", lay, c)]["ttft"] - cells[(label, "on", lay, c)]["ttft"]
                 for lay in ("imgfirst", "textfirst") if (label, "off", lay, c) in cells and (label, "on", lay, c) in cells]
            t = (cells[(label, "on", "imgfirst", c)]["ttft"] - cells[(label, "on", "textfirst", c)]["ttft"]
                 if (label, "on", "imgfirst", c) in cells and (label, "on", "textfirst", c) in cells else None)
            if g:
                print(f"  {label:10s} {c:8s} cache: " + " / ".join(f"{x * 1e3:+5.0f}" for x in g) + " (imgfirst / textfirst)"
                      + (f"   textfirst: {t * 1e3:+5.0f}" if t is not None else ""))
    return cells


def qsize(title: str, pattern: str) -> None:
    rs = rows(pattern)
    if not rs:
        return
    print(f"\n## {title}")
    print(HEAD)
    by = defaultdict(list)
    for r in rs:
        by[r["config"]].append(r)
    for c in QSIZE:
        if c in by:
            print(line(f"{c} (query {by[c][0]['query_res']} px)", cell(by[c])))


def staircase(pattern: str) -> None:
    by = defaultdict(list)
    for r in rows(pattern):
        if r["sweep"] == "image" and r.get("server_ttft_s"):
            by[r["prompt_tokens"]].append(r["server_ttft_s"])
    if by:
        print("\n## 32B image-only prefill staircase, NPU session 5 (prompt tokens: server TTFT ms)")
        print("  " + " ".join(f"{k}:{st.median(v) * 1e3:.0f}" for k, v in sorted(by.items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="results/gpu_g4_night", help="unpacked GPU night results")
    args = ap.parse_args()
    branch2("Branch 2, RNGD (32B on 4 cards, 4B on 1 card, SDK 2026.4)",
            {"npu-32b": "results/e6/e6_record_32b4-b2-cache{cache}_A_*.jsonl",
             "npu-4b": "results/e6/e6_record_4b4-b2-cache{cache}_A_*.jsonl"})
    branch2("Branch 2, GPU (RTX PRO 6000, vLLM)",
            {"gpu-32b": args.gpu + "/**/e6_record_gpu-32b-b2-cache{cache}_A_*.jsonl",
             "gpu-4b": args.gpu + "/**/e6_record_gpu-4b-b2-cache{cache}_A_*.jsonl"})
    qsize("Query size, RNGD 32B, textfirst, cache on", "results/e6/e6_record_32b4-qsize_A_*.jsonl")
    staircase("results/e6/e6_buckets_32b4-img_*.jsonl")


if __name__ == "__main__":
    main()

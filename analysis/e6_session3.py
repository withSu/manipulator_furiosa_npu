"""NPU session 3 (SDK 2026.4, 2026-11-02) summary: per-config accuracy and latency, 2026.4 vs 2026.3, robustness
(low light, motion blur) against the clean crops, line rules in natural language, prefill staircase, throughput.

Rule scoring: under "only holes" an item breaks the rule iff its truth is hole; under "only contamination" iff it is
contamination. "combined" items (several defect kinds, kinds not labelled) are left out of the rule scores.
Prefix caching hits on SDK 2026.4 (it never did on 2026.3): an item's second and later requests with an identical
prompt (align / align_v / align_b differ only in the output schema) skip the prefill, so 2026.4 latency is reported
on each item's first request only ("first"), which is what a conveyor sees: every item is new.
Usage: python -m analysis.e6_session3 [--stamp 20261102]
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from collections import defaultdict

CATS = ["bagel", "carrot", "potato"]
RULES = {"Ahole": {"hole"}, "Acontam": {"contamination"}}


def load(pattern: str) -> list[dict]:
    """Records in request order, each marked "first" if it is the first request for its item in its file."""
    rows = []
    for p in sorted(glob.glob(pattern)):
        if p.endswith("_npu.jsonl") or "-probe" in p:
            continue
        seen = set()
        for line in open(p):
            r = json.loads(line)
            r["first"] = (r["category"], r["file"]) not in seen
            seen.add((r["category"], r["file"]))
            rows.append(r)
    return rows


def first(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["first"]]


def bal_acc(rows: list[dict], positive) -> tuple[float, float, float]:
    pos = [r for r in rows if positive(r)]
    neg = [r for r in rows if not positive(r)]
    tpr = sum(r["pred_defective"] is True for r in pos) / max(len(pos), 1)
    tnr = sum(r["pred_defective"] is False for r in neg) / max(len(neg), 1)
    return (tpr + tnr) / 2, tpr, tnr


def cell(rows: list[dict], positive=lambda r: r["is_defect"]) -> dict:
    ok = [r for r in rows if r.get("pred_defective") is not None]
    e2e = sorted(r["e2e_s"] for r in ok)
    acc = {c: bal_acc([r for r in ok if r["category"] == c], positive)[0] for c in CATS}
    return {"n": len(rows), "fail": len(rows) - len(ok), "e2e_p50": st.median(e2e), "e2e_p95": st.quantiles(e2e, n=20)[18],
            "ttft_p50": st.median(r["ttft_s"] for r in ok), "out": st.median(r["completion_tokens"] for r in ok), **acc}


def show(title: str, cells: dict) -> None:
    print(f"\n## {title}")
    print(f"{'':28s} {'n':>4s} {'fail':>4s} {'e2e p50':>8s} {'p95':>6s} {'ttft':>6s} {'out':>4s}  " + "  ".join(f"{c:>6s}" for c in CATS))
    for k, c in cells.items():
        print(f"{k:28s} {c['n']:4d} {c['fail']:4d} {c['e2e_p50'] * 1e3:8.0f} {c['e2e_p95'] * 1e3:6.0f} {c['ttft_p50'] * 1e3:6.0f} "
              f"{c['out']:4.0f}  " + "  ".join(f"{c[x]:6.3f}" for x in CATS))


def stair(path: str) -> str:
    by = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r["sweep"] == "text" and r.get("server_ttft_s"):
            by[r["prompt_tokens"]].append(r["server_ttft_s"])
    return " ".join(f"{k}:{st.median(v) * 1e3:.0f}" for k, v in sorted(by.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="20261102")
    args = ap.parse_args()
    s = args.stamp
    old32 = load("results/e6/e6_record_32b-s2_A_*.jsonl")
    new32 = load(f"results/e6/e6_record_32b4_A_{s}-*.jsonl")
    cells = {}
    for cfg in ["base", "align", "align_v", "align_b"]:
        cells[f"32B {cfg} 2026.3"] = cell([r for r in old32 if r["config"] == cfg])
        cells[f"32B {cfg} 2026.4 all"] = cell([r for r in new32 if r["config"] == cfg])
        cells[f"32B {cfg} 2026.4 first"] = cell(first([r for r in new32 if r["config"] == cfg]))
    show("32B, 2026.3 (session 2) vs 2026.4 (all requests / first request per item; accuracy on all)", cells)
    for model, pat, prompt in [("2B", "2b4-1card", "B"), ("4B", "4b4-1card", "A")]:
        rows = load(f"results/e6/e6_record_{pat}_{prompt}_{s}-*.jsonl")
        show(f"{model} 2026.4 one card, first request per item (prompt {prompt})",
             {f"{model} {cfg} first": cell(first([r for r in rows if r["config"] == cfg]))
              for cfg in sorted({r["config"] for r in rows})})

    cells = {}
    for cfg in ["align", "align_v"]:
        cells[f"clean {cfg}"] = cell([r for r in new32 if r["config"] == cfg])
        for cond in ["dim", "blur20", "blur35"]:
            cells[f"{cond} {cfg}"] = cell([r for r in load(f"results/e6/e6_record_32b4-{cond}_A_{s}-*.jsonl")
                                           if r["config"] == cfg])
    show("32B robustness (2026.4, balanced accuracy per category)", cells)

    cells = {"any defect (prompt A)": cell([r for r in new32 if r["config"] == "align_v"])}
    for rule, kinds in RULES.items():
        rows = [r for r in load(f"results/e6/e6_record_32b4-rule_{rule}_{s}-*.jsonl") if r["truth"] != "combined"]
        cells[f"rule {rule}"] = cell(rows, positive=lambda r, k=kinds: r["truth"] in k)
        cells[f"  {rule} scored as any defect"] = cell(rows)
    show("32B line rules (align_v; combined items left out of the rule rows)", cells)

    for model, pat in [("2B", "2b4-1card"), ("4B", "4b4-1card")]:
        cells = {}
        for prompt in ["A", "B"]:
            rows = load(f"results/e6/e6_record_{pat}_{prompt}_{s}-*.jsonl")
            for cfg in sorted({r["config"] for r in rows}):
                cells[f"{model} {prompt} {cfg}"] = cell([r for r in rows if r["config"] == cfg])
        if cells:
            show(f"{model} on one card (2026.4)", cells)

    print("\n## prefill staircase, server TTFT ms by prompt tokens (text only)")
    for label, pat in [("32B 2026.3", "results/e6/e6_buckets_32b_20261029-092656.jsonl"),
                       ("32B 2026.4", f"results/e6/e6_buckets_32b4_{s}-*.jsonl"),
                       ("2B 2026.4 1 card", f"results/e6/e6_buckets_2b4-1card_{s}-*.jsonl"),
                       ("4B 2026.4 1 card", f"results/e6/e6_buckets_4b4-1card_{s}-*.jsonl")]:
        for p in sorted(glob.glob(pat)):
            if not p.endswith("_npu.jsonl"):
                print(f"{label}: {stair(p)}")

    print("\n## throughput")
    for p in sorted(glob.glob(f"results/e6/e6_throughput_*_{s}-*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            print(f"{r['tag']:12s} conc={r['conc']:2d} {r['req_per_s']:6.2f} req/s  e2e p50 {r['e2e_p50'] * 1e3:4.0f} "
                  f"p95 {r['e2e_p95'] * 1e3:4.0f} ms  failed {r['failed']}")


if __name__ == "__main__":
    main()

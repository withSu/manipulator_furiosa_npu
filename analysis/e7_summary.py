"""Branch 1 / E7 summary: the mixed ten-category line (bench/e7_record.py, bench/e7_loop.py; 2026-11-02).

Recordings: action accuracy per model, condition and configuration, recall per target action, and for the full output
the split of errors into perception (item name, defect verdict) and rule application (the action the rule gives for
the model's own item and verdict differs from the action it answered).
Closed loop: success per belt speed (an item counts when its outcome is the one its target wants; an item to let pass
counts even when the arm was too busy to act), the success on the items to act on (pick / sweep), the share of items
to let pass that were acted on, and the do-nothing baseline (the share of items to let pass on the same belts).
Usage: python -m analysis.e7_summary [--gpu results/gpu_g4_night]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from collections import defaultdict

from bench.e7_rules import CATEGORIES, RULES

WANT = {"pick": "picked", "sweep": "swept", "ignore": "passed"}
ACTIONS = ["pick", "sweep", "ignore"]
CONDITIONS = ["clean", "blur20", "blur35", "short"]


def load(pattern: str) -> list[dict]:
    return [json.loads(line) for p in sorted(glob.glob(pattern, recursive=True)) for line in open(p)]


def record_cell(rs: list[dict]) -> dict:
    ok = [r for r in rs if r.get("action")]
    c = {"n": len(rs), "fail": len(rs) - len(ok), "acc": sum(r["action"] == r["target"] for r in ok) / len(ok),
         "e2e": st.median(r["e2e_s"] for r in ok), "ttft": st.median(r["ttft_s"] for r in ok),
         "tok": st.median(r["prompt_tokens"] for r in ok), "out": st.median(r["completion_tokens"] for r in ok)}
    for a in ACTIONS:
        t = [r for r in ok if r["target"] == a]
        c[a] = sum(r["action"] == a for r in t) / max(len(t), 1)
    full = [r for r in ok if r["out"] == "full" and r.get("pred_item")]
    if full:
        rule = RULES[full[0]["rule"]][0]
        c["item"] = sum(r["pred_item"] == r["category"] for r in full) / len(full)
        pos = [r for r in full if r["is_defect"]]
        neg = [r for r in full if not r["is_defect"]]
        c["defect"] = (sum(r["pred_defective"] is True for r in pos) / max(len(pos), 1)
                       + sum(r["pred_defective"] is False for r in neg) / max(len(neg), 1)) / 2
        c["follows"] = sum(r["action"] == rule(r["pred_item"], bool(r["pred_defective"])) for r in full) / len(full)
        c["percept_ok"] = sum(rule(r["pred_item"], bool(r["pred_defective"])) == r["target"] for r in full) / len(full)
    return c


def recordings(title: str, pattern: str) -> dict:
    rs = load(pattern)
    if not rs:
        return {}
    by = defaultdict(list)
    for r in rs:
        by[(r["tag"], r["condition"], r["config"])].append(r)
    print(f"\n## {title}")
    print(f"{'':34s} {'n':>4s} {'fail':>4s} {'tok':>4s} {'out':>3s} {'e2e':>5s} {'ttft':>5s}  {'acc':>5s}  "
          f"{'pick':>5s} {'sweep':>5s} {'ign':>5s}   item  defect  rule(own)  rule(truth)")
    cells = {}
    for k in sorted(by, key=lambda k: (k[0], CONDITIONS.index(k[1]), k[2])):
        c = cells[k] = record_cell(by[k])
        extra = (f"  {c['item']:5.3f}  {c['defect']:5.3f}   {c['follows']:5.3f}      {c['percept_ok']:5.3f}"
                 if "item" in c else "")
        print(f"{' '.join(k):34s} {c['n']:4d} {c['fail']:4d} {c['tok']:4.0f} {c['out']:3.0f} {c['e2e'] * 1e3:5.0f} "
              f"{c['ttft'] * 1e3:5.0f}  {c['acc']:5.3f}  {c['pick']:5.3f} {c['sweep']:5.3f} {c['ignore']:5.3f}" + extra)
    print("  item / defect: item name accuracy, defect balanced accuracy (full output). rule(own): the answered action is"
          " the rule's action for the model's own item and verdict; rule(truth): that action is the target")
    toks = sorted({(k[2], c["tok"]) for k, c in cells.items()})
    print("  prompt tokens per configuration (all categories):", ", ".join(f"{a} {b:.0f}" for a, b in toks))
    clean = [k for k in cells if k[1] == "clean" and k[2].endswith("_act")]
    if clean:
        print("\n  action accuracy per category, clean, act output")
        print(f"  {'':16s} " + " ".join(f"{c[:6]:>6s}" for c in CATEGORIES))
        for k in sorted(clean):
            rows = [r for r in by[k] if r.get("action")]
            print(f"  {k[0] + ' ' + k[2]:16s} " + " ".join(
                f"{sum(r['action'] == r['target'] for r in rows if r['category'] == c) / max(sum(r['category'] == c for r in rows), 1):6.2f}"
                for c in CATEGORIES))
    return cells


def loop_cell(eps: list[dict]) -> dict:
    objs = [o for e in eps for o in e["objects"]]
    act = [o for o in objs if o["target"] != "ignore"]
    ign = [o for o in objs if o["target"] == "ignore"]
    return {"eps": len(eps), "success": st.mean(e["success"] for e in eps),
            "act_ok": sum(o["outcome"] == WANT[o["target"]] for o in act) / max(len(act), 1),
            "false_act": sum(o["outcome"] != "passed" for o in ign) / max(len(ign), 1),
            "idle": len(ign) / max(len(objs), 1),
            "unreach": sum(o.get("skipped") == "unreachable" for o in objs) / max(len(objs), 1),
            "lat": st.median(o["latency_s"] for o in objs)}


def closed_loop(title: str, pattern: str) -> dict:
    eps = load(pattern)
    if not eps:
        return {}
    by = defaultdict(list)
    for e in eps:
        m = re.match(r"(.*?)(?:-(clean|blur20|blur35|short))?-v[\d.]+$", e["tag"])
        by[(m.group(1), m.group(2) or "-", e["config"], e["speed"])].append(e)
    print(f"\n## {title}  (success / on items to act on / items to let pass that were acted on; do-nothing baseline)")
    series = defaultdict(dict)
    for k in sorted(by):
        series[k[:3]][k[3]] = loop_cell(by[k])
    speeds = sorted({k[3] for k in by})
    print(f"{'':30s} " + " ".join(f"{v:>16.2f}" for v in speeds))
    for s, cells in series.items():
        print(f"{' '.join(s):30s} " + " ".join(
            f"{cells[v]['success']:5.2f}/{cells[v]['act_ok']:4.2f}/{cells[v]['false_act']:4.2f}" if v in cells else f"{'':16s}"
            for v in speeds))
    for rule in ("R1", "R2"):
        idle = [c["idle"] for s, cells in series.items() if s[2].startswith(rule) for c in cells.values()]
        if idle:
            print(f"  do-nothing baseline {rule}: {st.mean(idle):.2f}")
    return series


def plot(series: dict, out: str) -> None:
    """Success and success on the items to act on per belt speed, one column per rule; model = colour, device = line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"):
        font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    ink, muted, grid = "#28272a", "#77766f", "#e1e0d9"
    lines = [("32b4", "full", "NPU 32B · 품목+불량+행동 (0.64 s)", "#2a78d6", "-"),
             ("gpu-32b", "full", "GPU 32B · 품목+불량+행동 (1.05 s)", "#2a78d6", "--"),
             ("4b4", "act", "NPU 4B · 행동만 (0.16 s)", "#eb6834", "-"),
             ("gpu-4b", "act", "GPU 4B · 행동만 (0.11 s)", "#eb6834", "--"),
             ("oracle", "oracle0.16", "정답 판정 · 지연 0.16 s", "#52514e", ":"),
             ("oracle", "oracle1", "정답 판정 · 지연 1.0 s", "#a3a29c", ":")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
    for col, rule in enumerate(("R1", "R2")):
        for row, (metric, ylabel) in enumerate([("success", "성공률 (전체 물건)"), ("act_ok", "처리 대상 물건의 성공률")]):
            ax = axes[row][col]
            for tag, out_, label, colour, ls in lines:
                cfg = f"{rule}-{out_}" if tag == "oracle" else f"{rule}_{out_}"
                cells = series.get((tag, "-" if tag == "oracle" else "clean", cfg))
                if not cells:
                    continue
                xs = sorted(cells)
                ax.plot(xs, [cells[v][metric] for v in xs], ls, color=colour, lw=2 if tag != "oracle" else 1.6,
                        marker="o" if tag != "oracle" else None, ms=4, label=label)
            if metric == "success":
                idle = [c["idle"] for s, cs in series.items() if s[2].startswith(rule) for c in cs.values()]
                if idle:
                    ax.axhline(st.mean(idle), color=muted, lw=1, ls="--")
                    ax.text(0.10, st.mean(idle) - 0.015, "아무것도 안 할 때", color=muted, ha="left", va="top", fontsize=9)
                ax.set_title(f"규칙 {rule}", color=ink)
                ax.set_ylim(0.3, 1.0)
            else:
                ax.set_xlabel("벨트 속도 (m/s)", color=muted)
                ax.set_ylim(0, 1.0)
            if col == 0:
                ax.set_ylabel(ylabel, color=muted)
            ax.grid(color=grid, lw=0.6)
            ax.tick_params(colors=muted)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("혼합 라인(10종): 지연 0.6 s 아래는 로봇 팔이 정하고, 1 s 근처(GPU 32B 전체 출력)는 0.30 m/s부터 무너진다",
                 color=ink, fontsize=11.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=150)
    print("saved", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="results/gpu_g4_night")
    ap.add_argument("--plot", help="figure path, e.g. results/fig_e7_loop.png")
    args = ap.parse_args()
    recordings("E7 recordings, RNGD (32B on 4 cards, 4B on 1 card)", "results/e7/e7_record_*.jsonl")
    recordings("E7 recordings, GPU (RTX PRO 6000, vLLM)", args.gpu + "/**/e7_record_gpu-*.jsonl")
    series = closed_loop("E7 closed loop, RNGD recordings", "results/e7/e7loop_*b4-*.jsonl")
    series |= closed_loop("E7 closed loop, oracle", "results/e7/e7loop_oracle-*.jsonl")
    series |= closed_loop("E7 closed loop, GPU recordings", "results/e7/e7loop_gpu-*.jsonl")
    if args.plot:
        plot(series, args.plot)


if __name__ == "__main__":
    main()

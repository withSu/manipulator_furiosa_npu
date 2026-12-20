"""E7 two-stage requests (bench/e7_twostage.py, sessions 7 / 7b, 2026-12-03) against the single-stage E7 recordings
(session 5). Variants: two = both stages 512 px; s384 = stage 1 at 384 px; b384 = both stages 384 px, same photo.

Recordings: action accuracy, recall per target action, latency, item accuracy and the stage-2 defect balanced accuracy
(items whose stage-1 name was right and whose rule needed the verdict); the drift check repeats single-stage R1 requests
on the same SDK to show the session-5 latencies still hold.
Closed loop: success on the items to act on per belt speed, and the paired difference (same seeds) between the
two-stage record and each single-stage record of the same model, mean +- 95% interval over episodes.
Usage: python -m analysis.e7_twostage [--plot results/fig_e7_twostage.png]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from collections import defaultdict

from analysis.e7_summary import WANT, load, record_cell

MODELS = {"4b4": "4B, 1 card", "32b4": "32B, 4 cards"}


def latest(pattern: str) -> list[dict]:
    files = sorted(glob.glob(pattern))
    return [json.loads(line) for line in open(files[-1])] if files else []


def bal(rows: list[dict], key: str) -> float:
    pos = [r for r in rows if r["is_defect"]]
    neg = [r for r in rows if not r["is_defect"]]
    return (sum(r[key] is True for r in pos) / max(len(pos), 1) + sum(r[key] is False for r in neg) / max(len(neg), 1)) / 2


def recordings() -> None:
    print("## Recordings, clean crops (single stage: session 5; two-stage: session 7)")
    print(f"{'':26s} {'n':>4s} {'fail':>4s} {'e2e':>5s} {'p95':>5s}  {'acc':>5s}  {'pick':>5s} {'sweep':>5s} {'ign':>5s}"
          f"   item  defect  stage2")
    for m, name in MODELS.items():
        print(f"{name}")
        single = latest(f"results/e7/e7_record_{m}_clean_*.jsonl")
        for tag, rows in [("single", single), ("two", latest(f"results/e7/e7_two_{m}_clean_*.jsonl")),
                          ("two s384", latest(f"results/e7/e7_two_{m}-s384_clean_*.jsonl")),
                          ("two b384", latest(f"results/e7/e7_two_{m}-b384_clean_*.jsonl"))]:
            for cfg in sorted({r["config"] for r in rows}):
                rs = [r for r in rows if r["config"] == cfg]
                c = record_cell(rs)
                ok = [r for r in rs if r.get("action")]
                p95 = sorted(r["e2e_s"] for r in ok)[int(len(ok) * 0.95)]
                extra = ""
                if tag != "single":
                    asked = [r for r in ok if r["stage2"] and r["pred_item"] == r["category"]]
                    both = sorted(r["e2e_s"] for r in ok if r["stage2"])
                    extra = (f"  {sum(r['pred_item'] == r['category'] for r in ok) / len(ok):5.3f}  "
                             f"{bal(asked, 'pred_defective'):5.3f}   {sum(r['stage2'] for r in ok) / len(ok):4.2f}"
                             f"   stage 1 {st.median(r['e2e1_s'] for r in ok) * 1e3:.0f} ms, both stages "
                             f"{st.median(both) * 1e3:.0f} / p95 {both[int(len(both) * 0.95)] * 1e3:.0f} ms")
                elif "item" in c:
                    extra = f"  {c['item']:5.3f}  {c['defect']:5.3f}"
                print(f"  {tag + ' ' + cfg:24s} {c['n']:4d} {c['fail']:4d} {c['e2e'] * 1e3:5.0f} {p95 * 1e3:5.0f}  "
                      f"{c['acc']:5.3f}  {c['pick']:5.3f} {c['sweep']:5.3f} {c['ignore']:5.3f}" + extra)
        drift = latest(f"results/e7/e7_record_{m}-drift_clean_*.jsonl")
        if drift:
            old = {(r["config"], r["file"], r["category"]): r for r in single if r.get("action")}
            for cfg in sorted({r["config"] for r in drift}):
                pairs = [(r, old[(cfg, r["file"], r["category"])]) for r in drift
                         if r["config"] == cfg and r.get("action") and (cfg, r["file"], r["category"]) in old]
                if pairs:
                    print(f"  drift {cfg}: e2e p50 now {st.median(a['e2e_s'] for a, _ in pairs) * 1e3:.0f} ms vs session 5 "
                          f"{st.median(b['e2e_s'] for _, b in pairs) * 1e3:.0f} ms on the same {len(pairs)} items, "
                          f"same action {sum(a['action'] == b['action'] for a, b in pairs)}/{len(pairs)}")
    print("  item: stage-1 item accuracy (full output: the answered item). defect: balanced accuracy of the defect verdict"
          " (two-stage: items asked stage 2 with the right reference). stage2: share of items that needed stage 2")


def episodes(pattern: str) -> dict:
    """(model, kind, config, speed) -> {seed: episode}"""
    out = defaultdict(dict)
    for e in load(pattern):
        mt = re.match(r"(4b4|32b4)(?:-(s384|b384))?(-two)?-clean-v[\d.]+$", e["tag"])
        if mt:
            kind = ("two " + mt.group(2) if mt.group(2) else "two") if mt.group(3) else "single"
            out[(mt.group(1), kind, e["config"], e["speed"])][e["seed"]] = e
    return out


def act_ok(e: dict) -> float:
    act = [o for o in e["objects"] if o["target"] != "ignore"]
    return sum(o["outcome"] == WANT[o["target"]] for o in act) / max(len(act), 1)


def false_act(e: dict) -> float:
    ign = [o for o in e["objects"] if o["target"] == "ignore"]
    return sum(o["outcome"] != "passed" for o in ign) / max(len(ign), 1)


METRICS = {"act_ok": ("success on the items to act on (pick / sweep)", act_ok),
           "success": ("success on all items (items to let pass count when they pass)", lambda e: e["success"]),
           "false_act": ("items to let pass that were acted on (lower is better)", false_act)}


def closed_loop() -> dict:
    eps = episodes("results/e7/e7loop_*b4*-clean-v*.jsonl")
    speeds = sorted({k[3] for k in eps})
    series = defaultdict(dict)
    for metric, (title, f) in METRICS.items():
        print(f"\n## Closed loop: {title}, 20 episodes x 8 items per speed")
        print(f"{'':30s} " + " ".join(f"{v:>6.2f}" for v in speeds))
        for key in sorted({k[:3] for k in eps}):
            for v in speeds:
                if (*key, v) in eps:
                    series[(*key, metric)][v] = st.mean(f(e) for e in eps[(*key, v)].values())
            cells = series[(*key, metric)]
            print(f"{' '.join(key):30s} " + " ".join(f"{cells[v]:6.2f}" if v in cells else f"{'':6s}" for v in speeds))
        print(f"\n   paired difference, two-stage minus single-stage (same seeds), %p, mean +- 95% interval")
        for m in MODELS:
            for kind in ("two", "two s384", "two b384"):
                for rule in ("R1", "R2"):
                    for out_ in ("act", "full"):
                        a, b = (m, kind, f"{rule}_two"), (m, "single", f"{rule}_{out_}")
                        cells = []
                        for v in speeds:
                            ea, eb = eps.get((*a, v), {}), eps.get((*b, v), {})
                            d = [f(ea[s]) - f(eb[s]) for s in sorted(ea.keys() & eb.keys())]
                            cells.append(f"{100 * st.mean(d):+4.0f}±{196 * st.stdev(d) / len(d) ** 0.5:2.0f}"
                                         if len(d) > 1 else f"{'':7s}")
                        if any(c.strip() for c in cells):
                            print(f"  {m} {kind:7s} {rule}_two - {rule}_{out_:4s} " + " ".join(f"{c:>8s}" for c in cells))
    return series


def plot(series: dict, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"):
        font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    ink, muted, grid = "#28272a", "#77766f", "#e1e0d9"
    lines = [("32b4", "single", "full", "32B · 한 번에 품목+불량+행동 (0.64 s)", "#2a78d6", "--"),
             ("32b4", "two b384", "two", "32B · 2단계, 두 단계 384 px (0.53 s)", "#2a78d6", "-"),
             ("4b4", "single", "act", "4B · 한 번에 행동만 (0.16 s)", "#eb6834", "--"),
             ("4b4", "two b384", "two", "4B · 2단계, 두 단계 384 px (0.20 s)", "#eb6834", "-")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
    for col, rule in enumerate(("R1", "R2")):
        for row, (metric, ylabel) in enumerate([("success", "성공률 (전체 물건)"),
                                                ("false_act", "통과 대상을 잘못 건드린 비율")]):
            ax = axes[row][col]
            for m, kind, out_, label, colour, ls in lines:
                cells = series.get((m, kind, f"{rule}_{out_}", metric))
                if cells:
                    xs = sorted(cells)
                    ax.plot(xs, [cells[v] for v in xs], ls, color=colour, lw=2, marker="o", ms=4, label=label)
            if row == 0:
                ax.set_title(f"규칙 {rule}", color=ink)
                ax.set_ylim(0.4, 1.0)
            else:
                ax.set_xlabel("벨트 속도 (m/s)", color=muted)
                ax.set_ylim(0, 0.45)
            if col == 0:
                ax.set_ylabel(ylabel, color=muted)
            ax.grid(color=grid, lw=0.6)
            ax.tick_params(colors=muted)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("혼합 라인: VLM에는 품목과 불량만 묻고 행동은 코드가 정하면, 통과 대상을 잘못 건드리는 일이 준다",
                 color=ink, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=150)
    print("saved", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", help="figure path, e.g. results/fig_e7_twostage.png")
    args = ap.parse_args()
    recordings()
    series = closed_loop()
    if args.plot:
        plot(series, args.plot)


if __name__ == "__main__":
    main()

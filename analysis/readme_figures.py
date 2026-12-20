"""The four README figures, recomputed from the raw records in results/.

  docs/figures/crossover.png      response time vs answer length, 32B on RNGD x4 vs one GPU (the NPU-GPU crossover)
  docs/figures/staircase.png      prefill time vs prompt length: RNGD's compiled buckets vs the GPU's smooth line
  docs/figures/latency_budget.png closed loop with ground-truth verdicts delivered after a fixed latency (the arm's knee)
  docs/figures/closed_loop.png    closed loop with the recorded NPU / GPU verdicts and latencies (32B long vs 4B short)

Usage: python -m analysis.readme_figures [out_dir]
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from analysis.e7_summary import closed_loop
from analysis.plot_e6_staircase import stair

NPU, GPU = "#1f5fbf", "#e07b26"
INK, MUTED, GRID = "#1d1d1f", "#5b6b82", "#e4e3dd"
KNEE = "#d62f2f"

# 32B, same bucket-aligned request (reference 256 px, query 512 px), 467 items, every request cold
NPU_32B = "results/e6/derived/e6_record_32b4_A_20261102-121356_cold.jsonl"          # RNGD x4, SDK 2026.4
GPU_32B = "results/gpu_g4/results/e6/e6_record_gpu_32b_tp1_pc-off_A_20261029-123553.jsonl"  # RTX PRO 6000, vLLM
ANSWERS = [("align_b", "true / false"), ("align_v", "verdict only"), ("align", "full answer")]


def style(plt) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
        "axes.titlesize": 14, "axes.titlecolor": INK, "legend.frameon": False,
    })


def medians(path: str) -> dict[str, dict[str, float]]:
    by = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r.get("e2e_s") is not None:
            by[r["config"]].append(r)
    return {c: {"e2e": st.median(r["e2e_s"] for r in rs), "ttft": st.median(r["ttft_s"] for r in rs),
                "tpot": st.median(r["tpot_s"] for r in rs if r.get("tpot_s")),
                "out": st.median(r["completion_tokens"] for r in rs)} for c, rs in by.items()}


def crossover(plt, out: Path) -> None:
    npu, gpu = medians(NPU_32B), medians(GPU_32B)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    xs = list(range(0, 21))
    lines = {}
    for name, m, col, ls in (("NPU  (RNGD x4)", npu, NPU, "-"), ("GPU  (RTX PRO 6000 x1)", gpu, GPU, "--")):
        ttft, tpot = m["align"]["ttft"], m["align"]["tpot"]
        lines[name] = (ttft, tpot)
        ax.plot(xs, [ttft + n * tpot for n in xs], ls, color=col, lw=2.5,
                label=f"{name}: first token {ttft:.2f} s + {tpot * 1e3:.0f} ms/token")
        for cfg, _ in ANSWERS:
            ax.plot(m[cfg]["out"], m[cfg]["e2e"], "o", color=col, ms=9, mec="white", mew=2, zorder=5)
    (t_n, p_n), (t_g, p_g) = lines.values()
    x_cross = (t_n - t_g) / (p_g - p_n)
    ax.axvline(x_cross, color=MUTED, lw=1, ls=":")
    ax.text(x_cross + 0.3, 0.06, f"crossover ≈ {x_cross:.0f} tokens", color=INK, fontsize=12)
    for cfg, label in ANSWERS:
        n, g = npu[cfg], gpu[cfg]
        faster = "GPU" if g["e2e"] < n["e2e"] else "NPU"
        ratio = max(n["e2e"], g["e2e"]) / min(n["e2e"], g["e2e"])
        y = max(n["e2e"], g["e2e"]) + 0.05
        ax.text(n["out"], y, f"{label}\n{n['e2e']:.2f} vs {g['e2e']:.2f} s\n{faster} {ratio:.2f}x faster",
                ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("answer length (output tokens)")
    ax.set_ylabel("response time (s, median of 467 requests)")
    ax.set_title("Qwen3-VL-32B: the GPU starts first, the NPU generates faster")
    ax.legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "crossover.png", dpi=150)
    plt.close(fig)
    print(f"crossover: NPU {t_n:.3f} s + {p_n * 1e3:.1f} ms/tok, GPU {t_g:.3f} s + {p_g * 1e3:.1f} ms/tok, x = {x_cross:.1f}")


def staircase(plt, out: Path) -> None:
    def merged(pattern: str) -> tuple[list[int], list[float]]:
        by = defaultdict(list)
        for p in sorted(glob.glob(pattern)):
            if p.endswith("_npu.jsonl"):
                continue
            for line in open(p):
                r = json.loads(line)
                if r.get("sweep") == "text" and r.get("server_ttft_s") and r["prompt_tokens"] <= 1300:
                    by[r["prompt_tokens"]].append(r["server_ttft_s"])
        xs = sorted(by)
        return xs, [st.median(by[k]) * 1e3 for k in xs]

    series = [("RNGD x4, SDK 2026.3", merged("results/e6/e6_buckets_32b_2026*.jsonl"), NPU, "-"),
              ("RNGD x4, SDK 2026.4", merged("results/e6/e6_buckets_32b4_2026*.jsonl"), "#7fa6e3", "-"),
              ("GPU (vLLM)", stair(glob.glob("results/gpu_g4/results/e6/e6_buckets_gpu_32b_*.jsonl")[0]), GPU, "--")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for name, (xs, ys), col, ls in series:
        ax.plot(xs, ys, ls, color=col, lw=2.2, marker="o", ms=4, label=name, drawstyle="steps-post" if ls == "-" else "default")
    for tok, label, dx, ha in ((632, "original request\n632 tokens", 8, "left"), (440, "bucket-aligned\n440 tokens", -8, "right")):
        ax.axvline(tok, color=MUTED, lw=1, ls=":")
        ax.text(tok + dx, 620, label, color=INK, fontsize=11, va="top", ha=ha)
    ax.set_xlim(0, 1300)
    ax.set_ylim(0, 1000)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("time to first token (ms, server)")
    ax.set_title("Qwen3-VL-32B prefill: RNGD runs in compiled buckets, the GPU does not")
    ax.legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "staircase.png", dpi=150)
    plt.close(fig)


def quiet(pattern: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return closed_loop("", pattern)


def latency_budget(plt, out: Path) -> None:
    s = quiet("results/e7/e7loop_oracle-*.jsonl")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    shades = {"0.16": "#0b3a75", "0.4": "#3f78c8", "0.64": "#e8a33a", "1": KNEE}
    for lat, col in shades.items():
        cells = s[("oracle", "-", f"R2-oracle{lat}")]
        xs = sorted(cells)
        ax.plot(xs, [cells[v]["act_ok"] for v in xs], "-o", color=col, lw=2.5, ms=6, label=f"verdict after {float(lat):.2f} s")
    ax.set_xlabel("belt speed (m/s)")
    ax.set_ylabel("items to pick/sweep handled correctly")
    ax.set_ylim(0, 1.05)
    ax.set_title("Ground-truth verdicts, delayed: the line tolerates about 0.6 s")
    ax.legend(loc="lower left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "latency_budget.png", dpi=150)
    plt.close(fig)


def closed_loop_fig(plt, out: Path, rule: str = "R2") -> None:
    s = quiet("results/e7/e7loop_*b4-*.jsonl") | quiet("results/e7/e7loop_gpu-*.jsonl")
    npu_lat = {k: medians_e7(k) for k in ("32b4", "4b4")}
    panels = [("32B, long answer (item + defect + action, ~20 tokens)",
               [("32b4", "full", "NPU"), ("gpu-32b", "full", "GPU")]),
              ("4B, short answer (action only, ~7 tokens)",
               [("4b4", "act", "NPU"), ("gpu-4b", "act", "GPU")])]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, (title, runs) in zip(axes, panels):
        vals = {}
        for tag, out_, dev in runs:
            cells = s[(tag, "clean", f"{rule}_{out_}")]
            xs = sorted(cells)
            vals[dev] = {v: cells[v]["act_ok"] for v in xs}
            lat = npu_lat.get(tag) or medians_e7(tag)
            ax.plot(xs, [cells[v]["act_ok"] for v in xs], "-" if dev == "NPU" else "--", color=NPU if dev == "NPU" else GPU,
                    lw=2.8, marker="o", ms=7, label=f"{dev}  ({lat[f'{rule}_{out_}']:.2f} s per verdict)")
        ax.axvline(0.30, color=KNEE, lw=1, alpha=0.4)
        d = (vals["NPU"][0.3] - vals["GPU"][0.3]) * 100
        ax.text(0.31, 0.93, f"at 0.30 m/s: NPU {d:+.0f} pp", color=INK, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("belt speed (m/s)")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left", fontsize=11)
    axes[0].set_ylabel("items to pick/sweep handled correctly")
    fig.suptitle("Mixed 10-item line, MuJoCo + Franka Panda, rule R2: the device matters only past the 0.6 s knee",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "closed_loop.png", dpi=150)
    plt.close(fig)


def medians_e7(tag: str) -> dict[str, float]:
    """Median verdict latency per config of the clean E7 recording behind a closed-loop tag."""
    pat = {"32b4": "results/e7/e7_record_32b4_clean_*.jsonl", "4b4": "results/e7/e7_record_4b4_clean_*.jsonl",
           "gpu-32b": "results/gpu_g4_night/results/e7/e7_record_gpu-32b_clean_*.jsonl",
           "gpu-4b": "results/gpu_g4_night/results/e7/e7_record_gpu-4b_clean_*.jsonl"}[tag]
    by = defaultdict(list)
    for line in open(sorted(glob.glob(pat))[0]):
        r = json.loads(line)
        if r.get("e2e_s") is not None:
            by[r["config"]].append(r["e2e_s"])
    return {c: st.median(v) for c, v in by.items()}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    crossover(plt, out)
    staircase(plt, out)
    latency_budget(plt, out)
    closed_loop_fig(plt, out)
    print("saved", *sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

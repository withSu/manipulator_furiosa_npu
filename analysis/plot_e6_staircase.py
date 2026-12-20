"""Figure: 32B prefill staircase (text-only prompts, server TTFT p50) on RNGD with SDK 2026.3 and 2026.4 and on the
GPU, with the request sizes of base and align marked. Usage: python -m analysis.plot_e6_staircase results/fig_e6_staircase.png
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from collections import defaultdict


def stair(path: str) -> tuple[list[int], list[float]]:
    by = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r.get("sweep") == "text" and r.get("server_ttft_s"):
            by[r["prompt_tokens"]].append(r["server_ttft_s"])
    xs = sorted(k for k in by if k <= 1300)
    return xs, [st.median(by[k]) * 1e3 for k in xs]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"):
        font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    ink, muted, grid = "#28272a", "#77766f", "#e1e0d9"
    lines = [("results/e6/e6_buckets_32b_20261029-092656.jsonl", "NPU · SDK 2026.3", "#9aa4b5", "-"),
             ("results/e6/e6_buckets_32b4_20261102-122533.jsonl", "NPU · SDK 2026.4", "#2a78d6", "-"),
             ("results/gpu_g4/results/e6/e6_buckets_gpu_32b_tp1_pc-off_20261029-122640.jsonl", "GPU (RTX PRO 6000, vLLM)",
              "#eb6834", "--")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for path, label, colour, ls in lines:
        xs, ys = stair(path)
        ax.plot(xs, ys, ls, color=colour, lw=2, drawstyle="steps-post" if "NPU" in label else "default", label=label)
    for x, name in ((440, "align 440"), (632, "base 632")):
        ax.axvline(x, color=muted, lw=1, ls=":")
        ax.text(x + 8, 600, name, color=muted, fontsize=10)
    ax.set_xlabel("프롬프트 토큰 수", color=muted)
    ax.set_ylabel("첫 토큰 시간 (ms)", color=muted)
    ax.set_xlim(0, 1300)
    ax.set_ylim(0, 650)
    ax.grid(color=grid, lw=0.6)
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("32B: NPU는 버킷 경계에서 계단처럼 뛰고, GPU는 길이에 따라 완만하게 는다", color=ink)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=150)
    print("saved", sys.argv[1])


if __name__ == "__main__":
    main()

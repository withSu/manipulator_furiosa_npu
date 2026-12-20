"""E7 closed loop on the mixed line: MuJoCo + Panda (fast profile), actions from the oracle or replayed from a
bench/e7_record.py recording (CPU only). Items are drawn only from the recorded ones.

Usage: python -m bench.e7_loop --tag oracle --policy oracle --rule R1 --latency 0.4 --speeds 0.1 0.2 --episodes 4
       python -m bench.e7_loop --tag 32b4 --policy replay --record results/e7/e7_record_32b4_clean_*.jsonl \
           --config R1_act --speeds 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.5 --episodes 20
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import sim  # noqa: F401  (offscreen rendering)
from runtime.action_loop import oracle_actions, run_episode
from sim.arm import PandaArm
from sim.mixed import load_pools, MixedConveyorSim


class RecordedActions:
    """Actions and latencies recorded per (category, dataset file) for one configuration."""

    def __init__(self, path: str, config: str):
        self.rows = {}
        for line in open(path):
            r = json.loads(line)
            if r["config"] == config and r.get("action") and "error" not in r:
                self.rows[(r["category"], r["file"])] = r
        if not self.rows:
            raise ValueError(f"no rows for {config} in {path}")

    def items(self) -> dict[str, set[str]]:
        out = defaultdict(set)
        for c, f in self.rows:
            out[c].add(f)
        return out

    def __call__(self, sim, oid: int, crop):
        r = self.rows[(sim.objs[oid].color, sim.samples[oid].file)]
        return r["action"], {"latency_s": r["e2e_s"], "ttft_s": r["ttft_s"], "pred_item": r.get("pred_item"),
                             "prompt_tokens": r["prompt_tokens"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--policy", choices=["oracle", "replay"], default="replay")
    ap.add_argument("--record")
    ap.add_argument("--config", default="R1_act")
    ap.add_argument("--rule", help="oracle only (replay: the config's rule)")
    ap.add_argument("--latency", type=float, default=0.4, help="oracle: fixed latency (s)")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--n-objects", type=int, default=8)
    ap.add_argument("--spacing", type=float, default=0.25)
    ap.add_argument("--defect-rate", type=float, default=0.5)
    ap.add_argument("--arm", choices=["std", "fast"], default="fast")
    args = ap.parse_args()
    if args.policy == "replay":
        insp = RecordedActions(args.record, args.config)
        pools, rule = load_pools(items=insp.items()), args.config.partition("_")[0]
        latency = lambda info: info["latency_s"]
    else:   # with --record: the recorded items only, so the oracle sees the same belts as the replays (same seeds)
        insp, rule = oracle_actions, args.rule or "R1"
        pools = load_pools(items=RecordedActions(args.record, args.config).items()) if args.record else load_pools()
        latency = lambda info: args.latency
    name = args.config if args.policy == "replay" else f"{rule}-oracle{args.latency:g}"
    out = Path("results/e7") / f"e7loop_{args.tag}_{name}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for v in args.speeds:
            ok = n = 0
            for ep in range(args.episodes):
                s = MixedConveyorSim(speed=v, pools=pools, rule=rule, n_objects=args.n_objects, spacing=args.spacing,
                                     seed=ep, defect_rate=args.defect_rate)
                t0 = time.time()
                r = run_episode(s, PandaArm(s, fast=args.arm == "fast"), insp, latency)
                rec = {"tag": args.tag, "policy": args.policy, "record": args.record, "config": name, "rule": rule,
                       "speed": v, "episode": ep, "seed": ep, "arm": args.arm, "wall_s": time.time() - t0, **r}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                ok += round(r["success"] * r["n"])
                n += r["n"]
            print(f"v={v:.3f} m/s success={ok / n:.3f} ({ok}/{n})", flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()

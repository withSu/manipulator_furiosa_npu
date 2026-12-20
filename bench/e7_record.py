"""E7: action units on a mixed line of the ten MVTec 3D-AD categories (sim/mixed.py). For each item and each
configuration (line rule x output form) the VLM chooses pick / sweep / ignore; verdicts and latencies are recorded
for the offline closed loop (bench/e7_loop.py), as bench/e6_record.py does for E6.

Request (one layout for every category, so every request falls into the same prefill bucket on RNGD):
  [system] [line rule + question] [inspection crop 512 px, 256 image tokens]
The system prompt and the rule are identical for all items, so on SDK 2026.4 the prefix cache holds them and only the
image is computed per item; each configuration gets its own query image (corner pixel, --salt) so that an item's
configurations never hit each other in the cache.
Outputs: act  = {"action": "pick" | "sweep" | "ignore"}                       (~6 tokens)
         full = {"item": <one of the ten names>, "defective": bool, "action": ...}   (~17 tokens)
Crops: cache/crops_mix/<condition>/<category>/ (clean, blur20 / blur35 = 1/60 s exposure at 0.20 / 0.35 m/s, short =
1/500 s at 0.50 m/s), N good + N defective items per category, cut around the item's segmentation mask.

Usage: python -m bench.e7_record --render-only [--per-class 30]
       python -m bench.e7_record --tag 32b4 --configs R1_act R1_full R2_act R2_full [--condition clean] [--salt]
       [--query-res 384]   (inspection crop side in px, default 512; session 8, 2026-12-07: single-stage at 384 px)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from PIL import Image

from agent.vlm_client import VLMClient, encode_image
from bench.e2_anomaly import to_square
from bench.e6_buckets import delta_mean, scrape
from bench.e6_record import salted
from bench.tokens import count_tokens

CACHE = Path("cache/crops_mix")
CONDITIONS = {"clean": 0.0, "blur20": 0.20 / 60, "blur35": 0.35 / 60, "short": 0.50 / 500}   # blur length in m
SYSTEM = "You are the vision system of a robot arm on a mixed sorting line. Answer in JSON only."


def parse(text: str) -> dict:
    """The JSON object in the answer (bench/e2_anomaly.parse wants a verdict field, which the act form lacks)."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def schema(out: str) -> dict:
    from bench.e7_rules import CATEGORIES, NAMES
    act = {"type": "string", "enum": ["pick", "sweep", "ignore"]}
    if out == "act":
        return {"type": "object", "properties": {"action": act}, "required": ["action"], "additionalProperties": False}
    return {"type": "object", "properties": {"item": {"type": "string", "enum": [NAMES[c] for c in CATEGORIES]},
                                              "defective": {"type": "boolean"}, "action": act},
            "required": ["item", "defective", "action"], "additionalProperties": False}


def question(rule: str, out: str) -> str:
    from bench.e7_rules import RULES
    ask = ("Give only the action for the item in the image." if out == "act" else
           "Name the item in the image, say whether it is defective (cuts, holes, cracks, contamination, bends or "
           "other damage), then give the action.")
    return f"Line rule: {RULES[rule][1]} What should the robot do with the item in the image? {ask} Actions: pick, sweep, ignore."


def messages(rule: str, out: str, query_url: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": question(rule, out)},
                                         {"type": "image_url", "image_url": {"url": query_url}}]}]


def render_cache(per_class: int, conditions: list[str], seed: int = 0) -> None:
    """N good + N defective items per category (fixed seed), each rendered alone under the inspection camera."""
    from bench.e6_conditions import PX_PER_M, motion_blur
    from sim.anomaly import INSPECT_RENDER, X_INSPECT, ProductPool
    from bench.e7_rules import CATEGORIES
    from sim.mixed import MixedConveyorSim, load_pools
    rng = random.Random(seed)
    pools = load_pools()
    for cat in CATEGORIES:
        p = pools[cat]
        pick = rng.sample(p.good, min(per_class, len(p.good))) + rng.sample(p.defective, min(per_class, len(p.defective)))
        items = [{"file": s.file, "truth": s.truth} for s in pick]
        for cond in conditions:
            (CACHE / cond / cat).mkdir(parents=True, exist_ok=True)
        for s in pick:
            dst = [CACHE / cond / cat / s.file.replace("/", "__") for cond in conditions]
            if all(d.exists() for d in dst):
                continue
            one = ProductPool(category=cat, good=[s], defective=[s])
            sim = MixedConveyorSim(speed=0.0, pools={cat: one}, n_objects=1, seed=0)
            sim.place_object(0, X_INSPECT, 0.0)
            sim.step(0.05)
            img = sim.inspect_image(INSPECT_RENDER)
            box, _ = sim.item_box(INSPECT_RENDER)
            for cond, d in zip(conditions, dst):
                blur_px = CONDITIONS[cond] * PX_PER_M
                im = motion_blur(img, blur_px) if blur_px >= 1 else img
                (im.crop(box) if box else im).save(d)
        for cond in conditions:
            (CACHE / cond / cat / "manifest.json").write_text(json.dumps(items, indent=0))
        print(f"{cat}: {len(items)} items x {conditions}", flush=True)


def main() -> None:
    from bench.e7_rules import CATEGORIES, NAMES, RULES
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag")
    ap.add_argument("--configs", nargs="+", default=["R1_act", "R1_full", "R2_act", "R2_full"])
    ap.add_argument("--condition", default="clean", choices=list(CONDITIONS))
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--limit", type=int, default=0, help="items per category, 0 = all (rehearsal)")
    ap.add_argument("--salt", action="store_true")
    ap.add_argument("--query-res", type=int, default=512, help="inspection crop side in px")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--per-class", type=int, default=30)
    args = ap.parse_args()
    if args.render_only:
        render_cache(args.per_class, list(CONDITIONS))
        return
    if not args.tag:
        ap.error("--tag")
    for c in args.configs:
        rule, _, out = c.partition("_")
        if rule not in RULES or out not in ("act", "full"):
            ap.error(f"bad config {c}")
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    name_to_cat = {v: k for k, v in NAMES.items()}
    path = Path("results/e7") / f"e7_record_{args.tag}_{args.condition}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    todo = []
    for cat in args.categories:
        items = json.loads((CACHE / args.condition / cat / "manifest.json").read_text())
        todo += [(cat, it) for it in (items[: args.limit] if args.limit else items)]
    rng.shuffle(todo)                                     # categories mixed, as on the belt
    n_tok: dict[str, int] = {}
    with path.open("w") as f:
        for cat, it in todo:
            crop = Image.open(CACHE / args.condition / cat / it["file"].replace("/", "__")).convert("RGB")
            order = args.configs[:]
            rng.shuffle(order)
            for c in order:
                rule, _, out = c.partition("_")
                salt = args.configs.index(c) + 1 if args.salt else 0
                if c not in n_tok:
                    n_tok[c] = count_tokens(messages(rule, out, encode_image(to_square(crop, args.query_res))))
                defective = it["truth"] != "good"
                rec = {"tag": args.tag, "category": cat, "file": it["file"], "truth": it["truth"], "is_defect": defective,
                       "config": c, "rule": rule, "out": out, "condition": args.condition, "salt": salt, "query_res": args.query_res,
                       "target": RULES[rule][0](cat, defective), "prompt_tokens": n_tok[c]}
                before = scrape(args.port)
                t0 = time.perf_counter()
                msgs = messages(rule, out, encode_image(salted(to_square(crop, args.query_res), salt)))
                try:
                    r = client.chat(msgs, json_schema=schema(out), max_tokens=64, t_start=t0)
                except Exception as e:
                    f.write(json.dumps({**rec, "action": None, "error": repr(e)[:300]}) + "\n")
                    continue
                after = scrape(args.port)
                ans = parse(r.text)
                rec |= {"action": ans.get("action"), "pred_item": name_to_cat.get(ans.get("item")),
                        "pred_defective": ans.get("defective"), "completion_tokens": r.completion_tokens,
                        "e2e_s": r.e2e_s, "ttft_s": r.ttft_s, "tpot_s": r.tpot_s, "encode_s": r.encode_s,
                        "server_ttft_s": delta_mean(before, after, "ttft"), "raw": r.text}
                f.write(json.dumps(rec) + "\n")
            f.flush()
    rows = [json.loads(line) for line in path.open()]
    for c in args.configs:
        rs = [r for r in rows if r["config"] == c and r.get("action")]
        if not rs:
            print(f"{args.tag} {c}: all requests failed")
            continue
        acc = sum(r["action"] == r["target"] for r in rs) / len(rs)
        e2e = sorted(r["e2e_s"] for r in rs)
        print(f"{args.tag} {args.condition} {c:8s} tokens={n_tok.get(c, 0)} action acc={acc:.3f} n={len(rs)} "
              f"e2e p50={e2e[len(e2e) // 2]:.3f}s out p50={sorted(r['completion_tokens'] for r in rs)[len(rs) // 2]}",
              flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

"""E7 two-stage requests (2026-12-03): ask the VLM only what it can see, let code apply the line rule.

The single-stage E7 requests (bench/e7_record.py) ask for the action. The act form drops the rule's condition (R1:
every food item swept, food accuracy exactly 0.50) and the full form judges defects without a reference (balanced
accuracy 0.52-0.60). Here the VLM answers perception only and the rule is code:
  stage 1  [system][question: which of the ten items?][inspection crop 512 px]       -> {"item": <name>}
  stage 2  only when the rule's action depends on the verdict for the stage-1 item (R1: food, R2: cable gland, dowel):
           E6 prompt A, textfirst: [system][question][good reference of that item 256 px][inspection crop 512 px]
           -> {"defective": bool}, the align_v request of E6 (512-token bucket; on SDK 2026.4 the prefix up to the
           reference is cached per category, so only the inspection image is computed per item)
  action   = RULES[rule](stage-1 item, stage-2 verdict)
Both stages get the same salted inspection image, as a line would send the same photo twice. --item-res 384 sends stage 1
a smaller copy (one prefill bucket lower; naming the item needs less detail than judging a defect); --query-res 384 does
the same for stage 2 (E6: a 384 px query keeps the accuracy). Each variant needs its own --salt (or a fresh server):
two runs whose stage-2 requests are identical hit the prefix cache (session 7; those runs are not included here).
Stage 2 does not depend on the rule, so each item is asked stage 1 once and stage 2 at most once; per rule the record's
latency is stage 1 plus stage 2 when that rule needs it. Records keep bench/e7_record.py's fields with config R1_two /
R2_two, so bench/e7_loop.py replays them unchanged.
References: the middle train/good scan of each category, cropped with its XYZ map as in E6 (--refs-only renders
cache/crops_mix/references/ without a server).
Usage: python -m bench.e7_twostage --refs-only
       python -m bench.e7_twostage --tag 4b4 [--limit 2]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from PIL import Image

from agent.vlm_client import VLMClient, encode_image
from bench.e2_anomaly import to_square
from bench.e6_buckets import delta_mean, scrape
from bench.e6_record import VERDICT_ONLY, salted
from bench.e6_record import messages as defect_messages
from bench.e7_record import CACHE, SYSTEM, parse
from bench.e7_rules import CATEGORIES, NAMES, RULES
from bench.tokens import count_tokens

REFS = CACHE / "references"
MVTEC_ROOT = Path(os.environ.get("MVTEC3D_ROOT", "data/mvtec3d"))  # = sim.anomaly.MVTEC_ROOT (importing sim may re-exec)
ITEM = {"type": "object", "properties": {"item": {"type": "string", "enum": [NAMES[c] for c in CATEGORIES]}},
        "required": ["item"], "additionalProperties": False}
SALT = 5                                              # e7_record uses 1-4 for its configurations


def needs_verdict(rule: str, category: str) -> bool:
    act = RULES[rule][0]
    return act(category, True) != act(category, False)


def render_refs() -> None:
    from bench.e2_anomaly import object_crop_xyz
    REFS.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES:
        if not (REFS / f"{cat}.png").exists():
            scans = sorted((MVTEC_ROOT / cat / "train" / "good" / "rgb").glob("*.png"))
            object_crop_xyz(scans[len(scans) // 2]).save(REFS / f"{cat}.png")
        print(cat, "reference", REFS / f"{cat}.png", flush=True)


def item_messages(query_url: str) -> list[dict]:
    names = ", ".join(NAMES[c] for c in CATEGORIES)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": f"Which item is in the image? It is one of: {names}."},
                                         {"type": "image_url", "image_url": {"url": query_url}}]}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag")
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--limit", type=int, default=0, help="items per category, 0 = all (rehearsal)")
    ap.add_argument("--item-res", type=int, default=512, help="stage-1 image size")
    ap.add_argument("--query-res", type=int, default=512, help="stage-2 inspection image size")
    ap.add_argument("--salt", type=int, default=SALT, help="corner-pixel nudge, distinct per variant")
    ap.add_argument("--refs-only", action="store_true")
    args = ap.parse_args()
    if args.refs_only:
        render_refs()
        return
    if not args.tag:
        ap.error("--tag")
    missing = [c for c in CATEGORIES if not (REFS / f"{c}.png").exists()]
    if missing:
        ap.error(f"no reference for {missing} (run --refs-only)")
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    name_to_cat = {v: k for k, v in NAMES.items()}
    ref_urls = {c: encode_image(to_square(Image.open(REFS / f"{c}.png").convert("RGB"), 256)) for c in CATEGORIES}
    path = Path("results/e7") / f"e7_two_{args.tag}_{args.condition}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    todo = []
    for cat in args.categories:
        items = json.loads((CACHE / args.condition / cat / "manifest.json").read_text())
        todo += [(cat, it) for it in (items[: args.limit] if args.limit else items)]
    rng.shuffle(todo)                                     # categories mixed, as on the belt (same order as e7_record)
    tok1, tok2 = 0, {}
    with path.open("w") as f:
        for cat, it in todo:
            crop = Image.open(CACHE / args.condition / cat / it["file"].replace("/", "__")).convert("RGB")
            query = encode_image(salted(to_square(crop, args.query_res), args.salt))
            query1 = (query if args.item_res == args.query_res else
                      encode_image(salted(to_square(crop, args.item_res), args.salt)))
            defective = it["truth"] != "good"
            base = {"tag": args.tag, "category": cat, "file": it["file"], "truth": it["truth"], "is_defect": defective,
                    "out": "two", "condition": args.condition, "salt": args.salt, "item_res": args.item_res,
                    "query_res": args.query_res}
            tok1 = tok1 or count_tokens(item_messages(query1))
            before = scrape(args.port)
            t0 = time.perf_counter()
            try:
                r1 = client.chat(item_messages(query1), json_schema=ITEM, max_tokens=16, t_start=t0)
            except Exception as e:
                for rule in args.rules:
                    f.write(json.dumps({**base, "config": f"{rule}_two", "rule": rule, "action": None,
                                        "error": "stage 1 " + repr(e)[:300]}) + "\n")
                continue
            pred = name_to_cat.get(parse(r1.text).get("item"))
            s1 = {"pred_item": pred, "e2e1_s": r1.e2e_s, "ttft_s": r1.ttft_s, "tpot_s": r1.tpot_s,
                  "completion1_tokens": r1.completion_tokens, "server_ttft1_s": delta_mean(before, scrape(args.port), "ttft"),
                  "raw1": r1.text}
            r2, err2, s2 = None, None, {}
            if pred and any(needs_verdict(rule, pred) for rule in args.rules):
                msgs = defect_messages(pred, "A", ref_urls[pred], query, layout="textfirst")
                tok2.setdefault(pred, count_tokens(msgs))
                before = scrape(args.port)
                t0 = time.perf_counter()
                try:
                    r2 = client.chat(msgs, json_schema=VERDICT_ONLY, max_tokens=16, t_start=t0)
                    s2 = {"pred_defective": parse(r2.text).get("defective"), "e2e2_s": r2.e2e_s, "ttft2_s": r2.ttft_s,
                          "completion2_tokens": r2.completion_tokens, "prompt2_tokens": tok2[pred],
                          "server_ttft2_s": delta_mean(before, scrape(args.port), "ttft"), "raw2": r2.text}
                except Exception as e:
                    err2 = "stage 2 " + repr(e)[:300]
            for rule in args.rules:
                rec = {**base, "config": f"{rule}_two", "rule": rule, "target": RULES[rule][0](cat, defective),
                       "prompt_tokens": tok1, **s1, **s2}
                need = pred is not None and needs_verdict(rule, pred)
                if pred is None or (need and r2 is None):
                    rec |= {"action": None, "error": err2 or "stage 1 answer has no item"}
                else:
                    verdict = bool(s2.get("pred_defective")) if need else False
                    rec |= {"action": RULES[rule][0](pred, verdict), "stage2": need,
                            "e2e_s": r1.e2e_s + (r2.e2e_s if need else 0.0),
                            "completion_tokens": r1.completion_tokens + (r2.completion_tokens if need else 0)}
                f.write(json.dumps(rec) + "\n")
            f.flush()
    rows = [json.loads(line) for line in path.open()]
    for rule in args.rules:
        rs = [r for r in rows if r["rule"] == rule and r.get("action")]
        if not rs:
            print(f"{args.tag} {rule}_two: all requests failed")
            continue
        acc = sum(r["action"] == r["target"] for r in rs) / len(rs)
        item = sum(r["pred_item"] == r["category"] for r in rs) / len(rs)
        e2e = sorted(r["e2e_s"] for r in rs)
        print(f"{args.tag} {args.condition} {rule}_two tokens={tok1}/{max(tok2.values(), default=0)} action acc={acc:.3f} "
              f"item acc={item:.3f} stage2={sum(r['stage2'] for r in rs) / len(rs):.2f} n={len(rs)} "
              f"e2e p50={e2e[len(e2e) // 2]:.3f}s p95={e2e[int(len(e2e) * 0.95)]:.3f}s", flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

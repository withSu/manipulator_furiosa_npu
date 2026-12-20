"""E2-AD-sim: the static defect benchmark on *rendered* inspection crops, to measure the sim-to-real gap.

Each test item is placed alone under the inspection camera of sim/anomaly.py, rendered and cropped exactly as in
the closed loop, and judged with the E2-AD messages. The reference image (shot 1) is either the real photo crop
(as in E2-AD and the first closed-loop runs) or the same known-good train item rendered by the inspection camera
(what a real line would use: a reference taken with its own camera).

Usage: python -m bench.e2_anomaly_sim --tag 2b --category carrot --prompt B --refs real rendered --limit 60
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image

from agent.vlm_client import VLMClient, encode_image
from bench.e2_anomaly import (PROMPTS, auroc, display, is_defective, object_crop_xyz, parse, question,
                              system_prompt, to_square)
from sim.anomaly import MVTEC_ROOT, X_INSPECT, AnomalyConveyorSim, ProductPool, ProductSample, load_sample


def render_crop(sample: ProductSample, category: str) -> Image.Image:
    """Render one item alone under the inspection camera and return the closed loop's crop."""
    pool = ProductPool(category=category, good=[sample], defective=[sample])
    sim = AnomalyConveyorSim(speed=0.0, pool=pool, n_objects=1, seed=0, defect_rate=0.0)
    sim.place_object(0, X_INSPECT, 0.0)
    sim.step(0.05)
    crop, _ = sim.inspect_crop()
    return crop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--prompt", default="B", choices=list(PROMPTS))
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--refs", nargs="+", default=["real", "rendered"], choices=["real", "rendered", "none"])
    ap.add_argument("--limit", type=int, default=60, help="items per class (good / defective), 0 = all")
    args = ap.parse_args()

    root = MVTEC_ROOT / args.category
    pool = ProductPool.load(root)
    rng = random.Random(0)
    goods, bads = list(pool.good), list(pool.defective)
    rng.shuffle(goods)
    rng.shuffle(bads)
    if args.limit:
        goods, bads = goods[: args.limit], bads[: args.limit]
    t0 = time.perf_counter()
    items = [(s, render_crop(s, args.category)) for s in goods + bads]
    refs_path = sorted((root / "train" / "good" / "rgb").glob("*.png"))[len(list((root / "train" / "good" / "rgb").glob("*.png"))) // 2]
    ref_imgs = {"real": object_crop_xyz(refs_path),
                "rendered": render_crop(load_sample(refs_path, "good", root), args.category)}
    print(f"{args.category}: {len(goods)} good + {len(bads)} defective rendered in {time.perf_counter() - t0:.0f} s", flush=True)
    out_dir = Path("results/e2ad_sim")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_imgs["rendered"].save(out_dir / f"ref_rendered_{args.category}.png")
    items[0][1].save(out_dir / f"example_{args.category}_{items[0][0].truth}.png")
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    path = out_dir / f"e2ads_{args.tag}_{args.category}_{args.prompt}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with path.open("w") as f:
        for ref in args.refs:
            rows = []
            for s, crop in items:
                content: list[dict] = []
                if ref != "none":
                    content += [{"type": "text", "text": f"Reference: a good {display(args.category)} with no defects."},
                                {"type": "image_url", "image_url": {"url": encode_image(to_square(ref_imgs[ref], args.res))}},
                                {"type": "text", "text": "Image to inspect:"}]
                content += [{"type": "image_url", "image_url": {"url": encode_image(to_square(crop, args.res))}},
                            {"type": "text", "text": question(args.category, args.prompt)}]
                r = client.chat([{"role": "system", "content": system_prompt(args.category)}, {"role": "user", "content": content}],
                                json_schema=PROMPTS[args.prompt][0], max_tokens=64)
                ans = parse(r.text)
                rec = {"tag": args.tag, "category": args.category, "prompt": args.prompt, "ref": ref, "res": args.res,
                       "file": s.file, "truth": s.truth, "is_defect": s.defective,
                       "pred_defective": is_defective(ans) if ans else None, "score": ans.get("score") if ans else None,
                       "e2e_s": r.e2e_s}
                f.write(json.dumps(rec) + "\n")
                rows.append(rec)
            pos = [r for r in rows if r["is_defect"]]
            neg = [r for r in rows if not r["is_defect"]]
            tpr = sum(r["pred_defective"] is True for r in pos) / max(len(pos), 1)
            tnr = sum(r["pred_defective"] is False for r in neg) / max(len(neg), 1)
            print(f"{args.tag} {args.category} prompt={args.prompt} ref={ref:8s} recall={tpr:.2f} spec={tnr:.2f} "
                  f"bal_acc={(tpr + tnr) / 2:.3f} AUROC={auroc([r['score'] or 0 for r in pos], [r['score'] or 0 for r in neg]):.3f}",
                  flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

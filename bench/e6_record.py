"""E6-b: record each input/output configuration's verdict and latency for every item of a category, on the rendered
inspection crops of the closed loop. The closed loop is then replayed offline (runtime/replay.RecordedInspector).

Configurations move the request across RNGD buckets without changing the query image (counts for carrot B / bagel A):
  base     reference 512 px + query 512 px                    624 / 634 tokens -> 1024-token prefill bucket
  fit512   reference 352 px + query 512 px                    489 / 499 tokens -> 512 bucket
  align    reference 256 px + query 512 px                    reference exactly on the 256-patch vision bucket
  noref    query 512 px only                                   353 / 362 tokens
  fit256   reference 256 px + query 256 px                    240 / 250 tokens -> 256 bucket (query detail lost)
  q448 / q384 / q320   reference 256 px + a smaller query: where does the query image stop costing time (SDK 2026.4)
  *_v      prompt A only: the grammar ends after the verdict (the first field), so greedy decoding gives the same
           verdict with ~12 fewer output tokens
  *_b      prompt A only: the output is constrained to a bare JSON boolean (`true` = defective), ~1 output token;
           the prompt is unchanged, so the verdict may differ from the object answer
For each item the configurations run back to back in random order (host load drifts). Rendered crops are cached
under cache/crops/ with the reference and a manifest (`--render-only` fills it without a server); recording
reads only the cache, so it also runs on a GPU machine without MuJoCo or the dataset. `--crops` points at another
cache with the same layout, e.g. the low-light / motion-blur crops of bench/e6_conditions.py.

Usage: python -m bench.e6_record --tag 2b --prompt B --categories carrot bagel --configs base fit512 align noref fit256
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image

from agent.vlm_client import VLMClient, encode_image
from bench.e2_anomaly import PROMPTS, display, is_defective, parse, question, system_prompt, to_square
from bench.e6_buckets import delta_mean, scrape
from bench.tokens import count_tokens

CONFIGS = {"base": (512, 512), "fit512": (352, 512), "align": (256, 512), "noref": (None, 512), "fit256": (256, 256),
           "q448": (256, 448), "q384": (256, 384), "q320": (256, 320)}   # q*: smaller query images (2026-11-02)
CACHE = Path("cache/crops")
# without additionalProperties=false the server's grammar lets the model keep writing fields after the verdict
# (session 1 _v runs: 18 output tokens, same as the full schema)
VERDICT_ONLY = {"type": "object", "properties": {"defective": {"type": "boolean"}}, "required": ["defective"],
                "additionalProperties": False}
OUTPUT = {"v": VERDICT_ONLY, "b": {"type": "boolean"}}   # config suffix -> response schema (none: the prompt's own)


def set_cache(path: Path) -> None:
    global CACHE
    CACHE = path


def crop_path(category: str, file: str) -> Path:
    return CACHE / category / file.replace("/", "__")


def render_cache(category: str) -> None:
    """Render every pool item's inspection crop (only the ones not cached yet), the real-photo reference and a
    manifest, so recording needs neither MuJoCo nor the dataset (the same cache runs on a GPU machine)."""
    from bench.e2_anomaly import object_crop_xyz
    from bench.e2_anomaly_sim import render_crop
    from sim.anomaly import MVTEC_ROOT, ProductPool
    pool = ProductPool.load(MVTEC_ROOT / category)
    (CACHE / category).mkdir(parents=True, exist_ok=True)
    for s in pool.good + pool.defective:
        if not crop_path(category, s.file).exists():
            render_crop(s, category).save(crop_path(category, s.file))
    refs = sorted((MVTEC_ROOT / category / "train" / "good" / "rgb").glob("*.png"))
    object_crop_xyz(refs[len(refs) // 2]).save(CACHE / category / "reference.png")
    (CACHE / category / "manifest.json").write_text(json.dumps(
        [{"file": s.file, "truth": s.truth} for s in pool.good + pool.defective], indent=0))


def cached_items(category: str) -> tuple[list[dict], Image.Image]:
    """([{file, truth, crop}], reference image) from the render cache."""
    items = json.loads((CACHE / category / "manifest.json").read_text())
    for it in items:
        it["crop"] = Image.open(crop_path(category, it["file"])).convert("RGB")
    return items, Image.open(CACHE / category / "reference.png").convert("RGB")


def messages(category: str, prompt: str, ref_url: str | None, query_url: str, layout: str = "imgfirst") -> list[dict]:
    """imgfirst: reference, query, then the question (sessions 1-3). textfirst: the question first, so on SDK 2026.4
    the prefix cache covers system prompt + question + reference and only the query image is computed per item."""
    ref: list[dict] = []
    if ref_url:
        ref = [{"type": "text", "text": f"Reference: a good {display(category)} with no defects."},
               {"type": "image_url", "image_url": {"url": ref_url}}, {"type": "text", "text": "Image to inspect:"}]
    q = [{"type": "text", "text": question(category, prompt)}]
    img = [{"type": "image_url", "image_url": {"url": query_url}}]
    content = q + ref + img if layout == "textfirst" else ref + img + q
    return [{"role": "system", "content": system_prompt(category)}, {"role": "user", "content": content}]


def salted(img: Image.Image, k: int) -> Image.Image:
    """The query with its corner pixel nudged by k: an image the server has never seen (its cache is keyed by image
    content), so every configuration of an item is measured cold while the verdict cannot notice."""
    if not k:
        return img
    img = img.copy()
    r, g, b = img.getpixel((0, 0))[:3]
    img.putpixel((0, 0), ((r + k) % 256, g, b))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt", default="B", choices=list(PROMPTS))
    ap.add_argument("--categories", nargs="+", default=["carrot", "bagel"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--limit", type=int, default=0, help="items per category, 0 = all (rehearsal)")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--crops", default=str(CACHE), help="crop cache to read (bench/e6_conditions.py writes others)")
    ap.add_argument("--layouts", nargs="+", default=["imgfirst"], choices=["imgfirst", "textfirst"])
    ap.add_argument("--salt", action="store_true",
                    help="a distinct query image per layout/configuration, so no request hits the prefix cache "
                         "of an earlier request for the same item (SDK 2026.4)")
    ap.add_argument("--no-schema", action="store_true",
                    help="no structured output (2026.4 speculative decoding refuses it); the answer is parsed from text")
    args = ap.parse_args()
    verdict_first = next(iter(PROMPTS[args.prompt][0]["properties"])) == "defective"
    for c in args.configs:
        base, _, v = c.partition("_")
        if base not in CONFIGS or (v and v not in OUTPUT) or (v and not verdict_first):
            ap.error(f"bad config {c} (*_v / *_b need a prompt whose verdict is the first field, e.g. A)")
    if args.crops != str(CACHE):
        if args.render_only:
            ap.error("--render-only writes cache/crops; render other caches with bench/e6_conditions.py")
        set_cache(Path(args.crops))

    missing = [c for c in args.categories if not (CACHE / c / "manifest.json").exists()]
    if missing and args.crops != "cache/crops":
        ap.error(f"{args.crops} has no manifest for {missing}")
    if args.render_only or missing:
        for cat in args.categories:
            render_cache(cat)
    if args.render_only:
        print("cached:", {c: len(json.loads((CACHE / c / "manifest.json").read_text())) for c in args.categories})
        return
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    out_dir = Path("results/e6")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"e6_record_{args.tag}_{args.prompt}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    rng = random.Random(0)
    with path.open("w") as f:
        for cat in args.categories:
            todo, ref = cached_items(cat)
            ref_urls = {r: encode_image(to_square(ref, r)) for r, _ in CONFIGS.values() if r}
            todo = todo[: args.limit] if args.limit else todo
            n_tok: dict[str, int] = {}
            runs = [(lay, c) for lay in args.layouts for c in args.configs]   # one key per layout/configuration
            label = lambda lay, c: c if len(args.layouts) == 1 else f"{lay}:{c}"
            stats: dict[str, list[dict]] = {label(*k): [] for k in runs}
            errors: dict[str, int] = {}
            t_cat = time.time()
            for it in todo:
                order = runs[:]
                rng.shuffle(order)
                for lay, c in order:
                    key = label(lay, c)
                    salt = runs.index((lay, c)) + 1 if args.salt else 0
                    ref_res, q_res = CONFIGS[c.split("_")[0]]
                    if key not in n_tok:   # constant per configuration; counted outside the timed section
                        n_tok[key] = count_tokens(messages(cat, args.prompt, ref_urls.get(ref_res),
                                                           encode_image(to_square(it["crop"], q_res)), lay))
                    suffix = c.partition("_")[2]
                    schema = OUTPUT[suffix] if suffix else PROMPTS[args.prompt][0]
                    rec = {"tag": args.tag, "category": cat, "prompt": args.prompt, "config": c, "ref_res": ref_res,
                           "query_res": q_res, "file": it["file"], "truth": it["truth"], "is_defect": it["truth"] != "good",
                           "prompt_tokens": n_tok[key], "crops": args.crops, "layout": lay, "salt": salt,
                           "schema": not args.no_schema}
                    before = scrape(args.port)
                    t0 = time.perf_counter()   # e2e includes the client-side resize + PNG encoding of the query
                    msgs = messages(cat, args.prompt, ref_urls.get(ref_res),
                                    encode_image(salted(to_square(it["crop"], q_res), salt)), lay)
                    try:
                        r = client.chat(msgs, json_schema=None if args.no_schema else schema, max_tokens=64, t_start=t0)
                    except Exception as e:   # e.g. a schema the server rejects: keep the other configurations going
                        f.write(json.dumps({**rec, "pred_defective": None, "error": repr(e)[:300]}) + "\n")
                        errors[key] = errors.get(key, 0) + 1
                        continue
                    after = scrape(args.port)
                    if suffix == "b":
                        ans = {"defective": r.text.strip() == "true"} if r.text.strip() in ("true", "false") else None
                    else:
                        ans = parse(r.text)
                    rec |= {"pred_defective": is_defective(ans) if ans else None, "score": ans.get("score") if ans else None,
                            "completion_tokens": r.completion_tokens, "e2e_s": r.e2e_s, "ttft_s": r.ttft_s,
                            "tpot_s": r.tpot_s, "encode_s": r.encode_s,
                            "server_ttft_s": delta_mean(before, after, "ttft"), "raw": r.text}
                    f.write(json.dumps(rec) + "\n")
                    stats[key].append(rec)
                f.flush()
            for c, rows in stats.items():
                if not rows:
                    print(f"{args.tag} {cat:7s} {c:9s} all {errors.get(c, 0)} requests failed", flush=True)
                    continue
                pos = [r for r in rows if r["is_defect"]]
                neg = [r for r in rows if not r["is_defect"]]
                tpr = sum(r["pred_defective"] is True for r in pos) / max(len(pos), 1)
                tnr = sum(r["pred_defective"] is False for r in neg) / max(len(neg), 1)
                e2e = sorted(r["e2e_s"] for r in rows)
                print(f"{args.tag} {cat:7s} {c:9s} tokens={n_tok.get(c, 0):4d} bal_acc={(tpr + tnr) / 2:.3f} "
                      f"recall={tpr:.2f} spec={tnr:.2f} e2e p50={e2e[len(e2e) // 2]:.3f}s "
                      f"out p50={sorted(r['completion_tokens'] for r in rows)[len(rows) // 2]}"
                      + (f" errors={errors[c]}" if c in errors else ""), flush=True)
            print(f"{cat}: {len(todo)} items in {time.time() - t_cat:.0f} s", flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

"""E2-AD: zero-shot / one-shot defect detection on MVTec 3D-AD RGB images with Qwen3-VL on RNGD (step 0
of the anomaly-sorting extension).

Each test image is cropped to the object (bounding box of the valid XYZ points, i.e. what an inspection
camera would frame), then resized so its longer side is `--res` pixels and padded to a square. --res 64
reproduces the scale a 5 cm object has in the current conveyor top camera (1.28 px/mm).

shot=0 : the test image only.  shot=1 : a known-good reference image of the same category first.
The model answers {"defective": bool, "score": 0-100, "defect": ...}; score gives an AUROC.

Usage: python -m bench.e2_anomaly --port 8000 --tag 32b --data data/mvtec3d/potato
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from agent.prompt import COMPACT
from agent.vlm_client import VLMClient, encode_image, image_tokens

DEFECT_TYPES = ["none", "cut", "hole", "contamination", "crack", "other"]
_SCORE = {"type": "integer", "minimum": 0, "maximum": 100}
_DEFECT = {"type": "string", "enum": DEFECT_TYPES}
_VERDICT = {"type": "string", "enum": ["good", "defective"]}
SYSTEM = "You are a quality inspector on a food sorting line. Answer in JSON only."
SYSTEM_OTHER = "You are a quality inspector on a production line. Answer in JSON only."
FOOD = {"bagel", "carrot", "cookie", "peach", "potato"}          # MVTec 3D-AD food categories
DISPLAY = {"cable_gland": "cable gland"}
PLURAL = {"potato": "potatoes", "peach": "peaches"}


def system_prompt(category: str) -> str:
    return SYSTEM if category in FOOD else SYSTEM_OTHER


def display(category: str) -> str:
    return DISPLAY.get(category, category)


def plural(category: str) -> str:
    return PLURAL.get(category, display(category) + "s")

# Prompt variants (2026-10-23 probe: 2B answered "defective" for every image with A; B and C fix that).
#   A: yes/no question, verdict field first.
#   B: name the defect, then score, then verdict (the score is informative -> AUROC).
#   C: "good or defective?" with the base-rate hint that most items are good (score is near-constant).
#   Ahole / Acontam: prompt A's schema with a line rule in natural language (E6, 2026-11): only holes, or only
#   contamination, count as defects; the same items are judged under a different rule without retraining.
PROMPTS = {
    "A": ({"type": "object", "properties": {"defective": {"type": "boolean"}, "score": _SCORE, "defect": _DEFECT},
           "required": ["defective", "score", "defect"]},
          "Is this {c} defective? Defects include cuts, holes, contamination (foreign material on the surface), "
          "cracks or other damage; normal shape and colour variation is not a defect. Give defective (true/false), "
          "score = how likely it is defective from 0 to 100, and the defect type."),
    "B": ({"type": "object", "properties": {"defect": _DEFECT, "score": _SCORE, "verdict": _VERDICT},
           "required": ["defect", "score", "verdict"]},
          "Inspect this {c}. First name the most visible defect type (none if there is no defect; normal shape, "
          "colour and small natural spots are not defects), then score how likely it is defective from 0 to 100, "
          "then give the verdict good or defective."),
    "C": ({"type": "object", "properties": {"verdict": _VERDICT, "score": _SCORE}, "required": ["verdict", "score"]},
          "Is this {c} good or defective? Most {p} on this line are good. Only cuts, holes or foreign material "
          "count as defects."),
    "Ahole": ({"type": "object", "properties": {"defective": {"type": "boolean"}, "score": _SCORE, "defect": _DEFECT},
               "required": ["defective", "score", "defect"]},
              "Does this {c} break this line's rule? Rule: only holes count as defects; cracks, cuts, contamination "
              "and normal shape or colour variation are accepted. Give defective (true/false) under this rule, "
              "score = how likely it breaks the rule from 0 to 100, and the defect type you see."),
    "Acontam": ({"type": "object", "properties": {"defective": {"type": "boolean"}, "score": _SCORE, "defect": _DEFECT},
                 "required": ["defective", "score", "defect"]},
                "Does this {c} break this line's rule? Rule: only contamination (foreign material on the surface) "
                "counts as a defect; cracks, cuts, holes and normal shape or colour variation are accepted. Give "
                "defective (true/false) under this rule, score = how likely it breaks the rule from 0 to 100, and the "
                "defect type you see."),
}


def question(category: str, prompt: str = "B") -> str:
    """Same wording for every category (for potato it is identical to the 2026-10-23 runs)."""
    return PROMPTS[prompt][1].format(c=display(category), p=plural(category)) + COMPACT


def is_defective(ans: dict) -> bool | None:
    """Verdict from any prompt variant's answer."""
    if "verdict" in ans:
        return ans["verdict"] == "defective"
    return ans.get("defective")


def object_crop(rgb_path: Path, margin: float = 0.08) -> Image.Image:
    """Crop to the object by colour: MVTec 3D-AD potatoes lie on a near-black background, so the object is
    every pixel brighter than 50 with red clearly above blue. The box spans the 0.5–99.5th percentile of those
    pixels plus `margin`. Used for every image so all crops share one method (the Hugging Face mirror lacks
    the XYZ scan for most validation/train images; an earlier XYZ-only crop left those uncropped)."""
    img = Image.open(rgb_path).convert("RGB")
    a = np.asarray(img).astype(int)
    mask = (a.max(axis=2) > 50) & (a[..., 0] > a[..., 2] + 15)
    if mask.sum() < 500:
        return img
    ys, xs = np.nonzero(mask)
    y0, y1 = np.percentile(ys, 0.5), np.percentile(ys, 99.5) + 1
    x0, x1 = np.percentile(xs, 0.5), np.percentile(xs, 99.5) + 1
    my, mx = (y1 - y0) * margin, (x1 - x0) * margin
    return img.crop((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(img.width, int(x1 + mx)), min(img.height, int(y1 + my))))


def object_crop_xyz(rgb_path: Path, margin: float = 0.08, height_mm: float = 4.0) -> Image.Image:
    """Crop to the object using the organized XYZ scan; fall back to the full image.

    The table is scanned too (≈90 % of points are valid), so a plane z = a·x + b·y + c is fitted to the
    points in the outer 8 % border of the image (background) and the object is every point more than
    `height_mm` above it (closer to the sensor). The box spans the 1st–99th percentile of those points."""
    img = Image.open(rgb_path).convert("RGB")
    xyz_path = rgb_path.parent.parent / "xyz" / (rgb_path.stem + ".tiff")
    try:
        import tifffile  # optional, faster and handles float32 3-channel tiffs
        xyz = tifffile.imread(xyz_path)
    except Exception:
        try:
            xyz = np.array(Image.open(xyz_path))
        except Exception:
            return img
    if xyz.ndim != 3 or xyz.shape[2] < 3:
        return img
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    valid = np.isfinite(Z) & (Z != 0)
    h, w = Z.shape
    b = max(4, int(0.08 * min(h, w)))
    border = np.zeros_like(valid)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = True
    bg = valid & border
    if bg.sum() < 100:
        return img
    A = np.c_[X[bg], Y[bg], np.ones(int(bg.sum()))]
    coef, *_ = np.linalg.lstsq(A, Z[bg], rcond=None)
    above = valid & ((coef[0] * X + coef[1] * Y + coef[2] - Z) > height_mm / 1000)
    if above.sum() < 100:
        return img
    ys, xs = np.nonzero(above)
    sy, sx = img.height / h, img.width / w
    y0, y1 = np.percentile(ys, 1) * sy, (np.percentile(ys, 99) + 1) * sy
    x0, x1 = np.percentile(xs, 1) * sx, (np.percentile(xs, 99) + 1) * sx
    my, mx = (y1 - y0) * margin, (x1 - x0) * margin
    return img.crop((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(img.width, int(x1 + mx)), min(img.height, int(y1 + my))))


def to_square(img: Image.Image, side: int) -> Image.Image:
    """Resize so the longer side is `side`, pad to side x side with the image's border colour."""
    s = side / max(img.size)
    im = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    corner = im.getpixel((0, 0))
    out = Image.new("RGB", (side, side), corner)
    out.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return out


def load_split(root: Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    """(test samples [(rgb path, defect type or 'good')], reference pool [train/good rgb paths])."""
    test = [(p, d.name) for d in sorted((root / "test").iterdir()) if d.is_dir() for p in sorted((d / "rgb").glob("*.png"))]
    test += [(p, "good") for p in sorted((root / "validation" / "good" / "rgb").glob("*.png"))]
    refs = sorted((root / "train" / "good" / "rgb").glob("*.png"))
    return test, refs


def auroc(scores_pos: list[float], scores_neg: list[float]) -> float:
    if not scores_pos or not scores_neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in scores_pos for n in scores_neg)
    return wins / (len(scores_pos) * len(scores_neg))


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        return d if isinstance(d, dict) and ("defective" in d or "verdict" in d) else None
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True, help="category root with train/ validation/ test/")
    ap.add_argument("--category", default=None, help="name used in the prompt (default: folder name)")
    ap.add_argument("--res", type=int, nargs="+", default=[64, 224, 448, 896])
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--prompts", nargs="+", default=["B", "C"], choices=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=0, help="max test samples (0 = all)")
    ap.add_argument("--exemplars", action="store_true",
                    help="hold out the first test image of each defect type as labelled examples; shot >= 2 shows them "
                         "after the good reference (the held-out images are removed from every condition)")
    ap.add_argument("--crop", choices=["color", "xyz"], default="color",
                    help="color: potato-tuned colour mask (the HF potato mirror lacks most XYZ scans); xyz: table-plane "
                         "height mask, works for every category of the full dataset")
    args = ap.parse_args()

    root = Path(args.data)
    category = args.category or root.name
    crop_fn = object_crop_xyz if args.crop == "xyz" else object_crop
    test, refs = load_split(root)
    exemplars: dict[str, Image.Image] = {}
    if args.exemplars:
        for p, t in list(test):
            if t != "good" and t not in exemplars:
                exemplars[t] = crop_fn(p)
                test.remove((p, t))
    if args.limit:
        random.Random(0).shuffle(test)
        test = test[: args.limit]
    ref_img = crop_fn(refs[len(refs) // 2])
    crops = {p: crop_fn(p) for p, _ in test}
    client = VLMClient(base_url=f"http://localhost:{args.port}/v1")
    out_dir = Path("results/e2ad")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"e2ad_{args.tag}_{category}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    n_good = sum(t == "good" for _, t in test)
    print(f"{category}: {len(test)} test images ({n_good} good, {len(test) - n_good} defective), refs {len(refs)}", flush=True)

    with path.open("w") as f:
        for prompt, shot, res in ((pr, s, r) for pr in args.prompts for s in args.shots for r in args.res):
            schema = PROMPTS[prompt][0]
            rows = []
            for p, dtype in test:
                content: list[dict] = []
                n_refs = 0
                if shot:
                    content += [{"type": "text", "text": f"Reference: a good {display(category)} with no defects."},
                                {"type": "image_url", "image_url": {"url": encode_image(to_square(ref_img, res))}}]
                    n_refs = 1
                if shot >= 2 and exemplars:
                    content.append({"type": "text", "text": f"Examples of defective {plural(category)}:"})
                    for t, im in exemplars.items():
                        label = "several defects" if t == "combined" else t
                        content += [{"type": "text", "text": f"{label}:"},
                                    {"type": "image_url", "image_url": {"url": encode_image(to_square(im, res))}}]
                    n_refs += len(exemplars)
                if n_refs:
                    content.append({"type": "text", "text": "Image to inspect:"})
                content += [{"type": "image_url", "image_url": {"url": encode_image(to_square(crops[p], res))}},
                            {"type": "text", "text": question(category, prompt)}]
                t0 = time.perf_counter()
                r = client.chat([{"role": "system", "content": system_prompt(category)}, {"role": "user", "content": content}],
                                json_schema=schema, max_tokens=64, t_start=t0)
                ans = parse(r.text)
                rec = {"tag": args.tag, "model": client.model, "category": category, "prompt": prompt, "shot": shot,
                       "res": res, "file": str(p.relative_to(root)), "truth": dtype, "is_defect": dtype != "good",
                       "pred_defective": is_defective(ans) if ans else None,
                       "score": ans.get("score") if ans else None, "pred_type": ans.get("defect") if ans else None,
                       "json_ok": ans is not None, "image_tokens": image_tokens(res, res) * (1 + n_refs),
                       "exemplars": bool(exemplars),
                       "loadavg": os.getloadavg()[0], **r.to_dict()}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(rec)
            pos = [r for r in rows if r["is_defect"]]
            neg = [r for r in rows if not r["is_defect"]]
            tpr = sum(r["pred_defective"] is True for r in pos) / max(len(pos), 1)
            tnr = sum(r["pred_defective"] is False for r in neg) / max(len(neg), 1)
            auc = auroc([r["score"] or 0 for r in pos], [r["score"] or 0 for r in neg])
            by_type = {t: sum(r["pred_defective"] is True for r in pos if r["truth"] == t) /
                       max(sum(r["truth"] == t for r in pos), 1) for t in sorted({r["truth"] for r in pos})}
            e2e = sorted(r["e2e_s"] for r in rows)
            print(f"prompt={prompt} shot={shot} res={res:4d} img_tok={rows[0]['image_tokens']:5d} TPR={tpr:.2f} TNR={tnr:.2f} "
                  f"bal_acc={(tpr + tnr) / 2:.3f} AUROC={auc:.3f} recall/type={ {k: round(v, 2) for k, v in by_type.items()} } "
                  f"e2e_p50={e2e[len(e2e) // 2]:.2f}s json_ok={sum(r['json_ok'] for r in rows)}/{len(rows)}", flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()

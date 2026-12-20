"""E6 robustness inputs: the inspection crops of cache/crops under low light and motion blur. Each item is rendered
alone under the inspection camera exactly as in bench/e2_anomaly_sim.render_crop; the degradation is applied to the
full 1024 px inspection render, and the crop box comes from the clean render, so only the pixels the VLM sees change,
not the framing. Output: cache/crops_<cond>/<category>/ with the same manifest and the same clean real-photo reference
(a line keeps its reference image), for `python -m bench.e6_record --crops cache/crops_<cond>`.
  dim     a camera model on the clean render: a tenth of the light (100 photons at white instead of ~1000), Poisson
          shot noise, an 8-bit read-out of the dark image, then auto-exposure gain x10 in linear light, so dark detail
          is quantised away and the noise is amplified, as on a real camera in dim light. (Scaling the MuJoCo lights
          does not work here: the scanned items are not darkened in proportion.)
  blur20  motion blur of a 1/60 s exposure at 0.20 m/s (3.3 mm along the belt)
  blur35  the same at 0.35 m/s (5.8 mm)
Usage: python -m bench.e6_conditions --conditions dim blur20 blur35 --categories bagel carrot potato [--limit N]
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from bench.e6_record import CACHE, crop_path
from sim.anomaly import INSPECT_HALF, INSPECT_RENDER, MVTEC_ROOT, X_INSPECT, AnomalyConveyorSim, ProductPool

EXPOSURE_S = 1 / 60
PX_PER_M = INSPECT_RENDER / (2 * INSPECT_HALF)    # inspection render scale at the item top (~5.7 px/mm)
CONDITIONS = {"dim": {"light": 0.1, "photons": 1000}, "blur20": {"speed": 0.20}, "blur35": {"speed": 0.35}}


def crop_box(img: Image.Image, margin: float = 0.08) -> tuple[int, int, int, int] | None:
    """The box AnomalyConveyorSim.inspect_crop cuts: item mask bounding box + 8 % margin."""
    a = np.asarray(img).astype(int)
    mask = (a[..., 0] > 80) & (a[..., 0] > a[..., 2] + 25)
    if mask.sum() < 30:
        return None
    rows, cols = np.nonzero(mask)
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    my, mx = (y1 - y0) * margin, (x1 - x0) * margin
    return max(0, int(x0 - mx)), max(0, int(y0 - my)), min(img.width, int(x1 + mx)), min(img.height, int(y1 + my))


def motion_blur(img: Image.Image, length_px: float) -> Image.Image:
    """Box blur along image x, which is the belt direction (the inspection camera's x axis is world x)."""
    n = max(1, int(round(length_px)))
    a = np.asarray(img).astype(np.float32)
    pad = np.pad(a, ((0, 0), (n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0), (0, 0))), axis=1)
    return Image.fromarray(np.clip((c[:, n:] - c[:, :-n]) / n + 0.5, 0, 255).astype(np.uint8))


def render(sample, category: str, cond: str | None) -> Image.Image:
    pool = ProductPool(category=category, good=[sample], defective=[sample])
    sim = AnomalyConveyorSim(speed=0.0, pool=pool, n_objects=1, seed=0, defect_rate=0.0)
    sim.place_object(0, X_INSPECT, 0.0)
    sim.step(0.05)
    clean = sim.inspect_image(INSPECT_RENDER)
    box = crop_box(clean)
    p = CONDITIONS.get(cond, {})
    img = clean
    if "light" in p:
        rng = np.random.default_rng(zlib.crc32(sample.file.encode()))
        lin = (np.asarray(clean).astype(np.float64) / 255) ** 2.2              # sRGB -> linear light
        n = p["light"] * p["photons"]                                          # photons at white in dim light
        dark = rng.poisson(lin * n) / p["photons"]                             # shot noise, still dark
        raw = np.round(255 * np.clip(dark, 0, 1) ** (1 / 2.2))                 # 8-bit read-out of the dark frame
        lit = np.clip((raw / 255) ** 2.2 / p["light"], 0, 1)                   # auto-exposure gain in linear light
        img = Image.fromarray(np.round(255 * lit ** (1 / 2.2)).astype(np.uint8))
    if "speed" in p:
        img = motion_blur(img, p["speed"] * EXPOSURE_S * PX_PER_M)
    return img.crop(box) if box else img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS) + ["clean"])
    ap.add_argument("--categories", nargs="+", default=["bagel", "carrot", "potato"])
    ap.add_argument("--limit", type=int, default=0, help="items per category, 0 = all (check renders)")
    args = ap.parse_args()
    for cat in args.categories:
        pool = ProductPool.load(MVTEC_ROOT / cat)
        by_file = {s.file: s for s in pool.good + pool.defective}
        items = json.loads((CACHE / cat / "manifest.json").read_text())
        items = items[: args.limit] if args.limit else items
        for cond in args.conditions:
            out = Path(f"{CACHE}_{cond}") / cat
            out.mkdir(parents=True, exist_ok=True)
            for it in items:
                dst = out / crop_path(cat, it["file"]).name
                if not dst.exists():
                    render(by_file[it["file"]], cat, None if cond == "clean" else cond).save(dst)
            shutil.copy(CACHE / cat / "reference.png", out / "reference.png")
            (out / "manifest.json").write_text(json.dumps(items, indent=0))
            print(f"{cat} {cond}: {len(items)} crops -> {out}", flush=True)


if __name__ == "__main__":
    main()

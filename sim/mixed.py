"""Mixed product line (E7): the ten MVTec 3D-AD categories on one belt and a line rule in natural language that maps
each item to an action unit: pick it into the robot-side parts bin, sweep it into the reject bin, or let it pass
(the proposal's pick / sweep / ignore). The rules use what a VLM sees well (the kind of item) and, for some kinds,
the defect verdict; fine defect kinds are avoided (they failed as rules on 2026-11-02).

Differences to sim/anomaly.AnomalyConveyorSim:
- items are drawn from several categories (uniformly), good or defective with `defect_rate`
- the inspection crop is cut around the item's segmentation mask: the colour mask of the food crops misses grey,
  black or white parts (cable gland, tire, foam)
- the robot-side bin is back (PICK_BIN), and item heights are kept for the grasp and push heights
"""
from __future__ import annotations

import random

import mujoco
import numpy as np
from PIL import Image

from sim.anomaly import CAM_INSPECT, INSPECT_RENDER, MVTEC_ROOT, AnomalyConveyorSim, ProductPool, ProductSample
from sim.config import BELT_TOP_Z, BIN_HALF, BIN_POS, OBJ_PREFIX, SPAWN_X
from bench.e7_rules import CATEGORIES, FOOD, NAMES, RULES  # noqa: F401
from sim.scene import ObjInfo

SPAWN_Y_HALF = 0.03


def load_pools(categories=CATEGORIES, items: dict[str, set[str]] | None = None) -> dict[str, ProductPool]:
    """One pool per category; `items` (category -> dataset files) keeps only the recorded ones."""
    pools = {}
    for c in categories:
        p = ProductPool.load(MVTEC_ROOT / c)
        if items is not None:
            keep = items.get(c, set())
            p.good = [s for s in p.good if s.file in keep]
            p.defective = [s for s in p.defective if s.file in keep]
        pools[c] = p
    return pools


class MixedConveyorSim(AnomalyConveyorSim):
    PICK_BIN = True

    def __init__(self, *, speed: float, pools: dict[str, ProductPool], rule: str = "R1", n_objects: int = 8,
                 spacing: float = 0.25, seed: int = 0, defect_rate: float = 0.5, categories: list[str] | None = None,
                 **kw):
        self.pools, self.rule = pools, rule
        self.categories = categories or sorted(pools)
        self._seg_renderers: dict[int, mujoco.Renderer] = {}
        super().__init__(speed=speed, pool=ProductPool(category="mixed"), n_objects=n_objects, spacing=spacing,
                         seed=seed, defect_rate=defect_rate, **kw)
        self.instruction_text = RULES[rule][1]
        m = self.model
        self._skin = {o.oid: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{o.name}_skin") for o in self.objs}

    def _make_objects(self, rng: random.Random, n: int, spacing: float, rule):
        goods = {c: rng.sample(self.pools[c].good, len(self.pools[c].good)) for c in self.categories}
        bads = {c: rng.sample(self.pools[c].defective, len(self.pools[c].defective)) for c in self.categories}
        to_action = RULES[self.rule][0]
        objs, spawn = [], []
        for i in range(n):
            c = rng.choice(self.categories)
            bad = rng.random() < self.defect_rate
            stack = (bads if bad else goods)[c] or (goods if bad else bads)[c]
            s: ProductSample = stack.pop()
            self.samples.append(s)
            objs.append(ObjInfo(i, f"{OBJ_PREFIX}{i}", c, s.truth, s.defective, to_action(c, s.defective)))
            spawn.append((SPAWN_X - i * spacing, rng.uniform(-SPAWN_Y_HALF, SPAWN_Y_HALF)))
        return objs, spawn

    def _add_extras(self, spec: mujoco.MjSpec, wb) -> None:
        super()._add_extras(spec, wb)
        # a 4 cm block under the 1 cm pick-bin floor: a 1 cm dowel slipping out of the gripper from 40 cm fell through
        # the thin floor in one physics step (probe 2026-11-02)
        wb.add_geom(name="bin_floor_block", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[BIN_POS[0], BIN_POS[1], -0.03],
                    size=[BIN_HALF[0], BIN_HALF[1], 0.04], rgba=[0.4, 0.33, 0.26, 1])

    def height(self, oid: int) -> float:
        return float(self.samples[oid].size[2])

    def half_y(self, oid: int) -> float:
        """Half-width across the belt of the item's contact box (sim/anomaly.py: 90 % of the scan footprint)."""
        return float(self.samples[oid].size[1]) / 2 * 0.9

    # --- inspection crop from the segmentation mask ------------------------------------------------
    def _segment(self, res: int) -> np.ndarray:
        r = self._seg_renderers.get(res)
        if r is None:
            r = self._seg_renderers[res] = mujoco.Renderer(self.model, height=res, width=res)
            r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=CAM_INSPECT)
        return r.render()

    def inspect_crop(self, render_res: int = INSPECT_RENDER, margin: float = 0.08) -> tuple[Image.Image, tuple[float, float] | None]:
        """Crop around the item that fills most of the inspection view (same margin as the colour-mask crop)."""
        img = self.inspect_image(render_res)
        box, mask = self.item_box(render_res, margin)
        if box is None:
            return img, None
        rows, cols = np.nonzero(mask)
        xy = self.inspect_pixel_to_world(cols.mean() + 0.5, rows.mean() + 0.5, render_res, BELT_TOP_Z + 0.02)
        return img.crop(box), xy

    def item_box(self, render_res: int = INSPECT_RENDER, margin: float = 0.08):
        seg = self._segment(render_res)
        geom = seg[..., 0] * (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) - (seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM))
        best, mask = 0, None
        for gid in self._skin.values():
            mk = geom == gid
            n = int(mk.sum())
            if n > best:
                best, mask = n, mk
        if best < 30:
            return None, None
        rows, cols = np.nonzero(mask)
        y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        my, mx = (y1 - y0) * margin, (x1 - x0) * margin
        return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(render_res, int(x1 + mx)), min(render_res, int(y1 + my))), mask

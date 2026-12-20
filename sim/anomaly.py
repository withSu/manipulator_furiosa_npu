"""Anomaly-sorting variant of the MuJoCo conveyor: real MVTec 3D-AD products (food categories: bagel, carrot,
cookie, peach, potato), an inspection camera and a reject bin on the far side of the belt.

Each item is one MVTec 3D-AD scan (test good / validation good / test defects): its organized XYZ map gives
the top-surface mesh (heights above the fitted table plane) and its RGB image is the texture, so the inspection
camera sees the real defect. Physics uses an invisible box collider fitted to the scan's footprint and height.
Defective items must be swept into the reject bin, good ones must pass (instruction "anomaly").

Data: MVTec 3D-AD (CC BY-NC-SA 4.0, MVTec Software GmbH), full dataset at MVTEC_ROOT.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import tifffile
from PIL import Image

from sim.config import BELT_HALF_W, BELT_TOP_Z, OBJ_HALF, OBJ_PREFIX, PASS_X, SPAWN_X
from sim.scene import FRICTION, ConveyorSim, ObjInfo

MVTEC_ROOT = Path(os.environ.get("MVTEC3D_ROOT", "data/mvtec3d"))  # MVTec 3D-AD root (see README: data)
DATA_ROOT = MVTEC_ROOT / "potato"                         # default category
CAM_INSPECT = "inspect"
X_INSPECT = 0.10                     # inspection camera centre on the belt (trigger line)
INSPECT_HALF = 0.09                  # half-extent of the inspection field of view at the potato top (m)
INSPECT_FOVY_DEG = 20.0
INSPECT_TOP_Z = BELT_TOP_Z + 0.04    # nominal potato top height used for the camera footprint
CAM_INSPECT_POS = (X_INSPECT, 0.0, INSPECT_TOP_Z + INSPECT_HALF / math.tan(math.radians(INSPECT_FOVY_DEG / 2)))
INSPECT_RENDER = 1024                # inspection render size: ~5.7 px/mm, above the texture's native ~4.5 px/mm
SPAWN_Y_HALF = 0.035                 # potatoes stay inside the inspection field across the belt
MASS = {"potato": 0.15, "peach": 0.15, "bagel": 0.10, "carrot": 0.07, "cookie": 0.03,   # kg, rough real values
        "cable_gland": 0.10, "dowel": 0.10, "foam": 0.05, "rope": 0.05, "tire": 0.10}   # parts: 0.1 kg keeps the
# simulated grasp stable (at their real 10-50 g the fingers flung 15 of 15 off the belt, probe 2026-11-02)
GRID_N = 56                          # mesh resolution along the longer side of the scan's bounding box
GRID_MIN_SHORT = 32                  # ... and at least this many cells across the shorter side
# Push 6 mm below the cube push height: potatoes are 3-5 cm tall, and at the cube height the closed fingers
# rode over the top edge (probe 2026-10-23: 5/24 swept -> 24/24 at <= 0.15 m/s; ~50 % at 0.2 m/s). The food
# items are 2-5 cm tall, so the same height is used for all of them.
PRODUCT_PUSH_Z = BELT_TOP_Z + 0.009
POTATO_PUSH_Z = PRODUCT_PUSH_Z
HOLE_FILL_MAX = 0.02                 # fill interior holes up to 2 % of the object area (missing depth, small defects);
                                     # larger ones are real geometry (the bagel's centre) and stay open
# Reject bin along the far side. Until 2026-10-30 it spanned x 0.215-0.735 (the workspace is 0.25-0.70): items pushed
# near the downstream end drifted past it with the belt while falling (bagel oracle 0.30 m/s: 24 of 24 pushes on the
# floor). Now x 0.15-1.05, so a push anywhere in the workspace lands in it up to ~0.6 m/s of drift.
REJECT_POS = (0.60, BELT_HALF_W + 0.13, 0.0)     # reject bin centre (far side)
REJECT_HALF = (0.45, 0.09, 0.06)                  # inner half-extents; rim stays below the belt top
# An item pushed off the far edge is "swept" once its centre is inside the reject bin (footprint, below the rim) and
# "floor" (wrong, like "dropped") once it is down outside it (items are <= 5 cm tall, so their centre is below
# LANDED_Z on the ground; items stacked in the bin sit higher, hence the rim for those).
# Until 2026-10-29 any push off the far edge counted as swept (bagel align_b 0.2 m/s: 5 of 16 landed on the floor).
REJECT_RIM_Z = REJECT_POS[2] + 0.01 + 2 * REJECT_HALF[2]
LANDED_Z = 0.07


@dataclass
class ProductSample:
    file: str                        # rgb path relative to the dataset root
    truth: str                       # good | cut | hole | contamination | combined
    texture: np.ndarray              # HxWx3 uint8: the RGB crop over the object's bounding box
    verts: np.ndarray                # (n, 3) local coordinates, z = 0 at the belt
    faces: np.ndarray                # (m, 3) int
    uv: np.ndarray                   # (n, 2) texture coordinates
    size: tuple[float, float, float] # extent along x, y and height (m)
    rgba: tuple[float, float, float, float] = (0.7, 0.55, 0.3, 1.0)   # mean skin colour (ellipsoid body)

    @property
    def defective(self) -> bool:
        return self.truth != "good"


def _heights(xyz: np.ndarray) -> np.ndarray:
    """Height above the table plane fitted to the outer 8 % border of the scan (NaN where invalid)."""
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    valid = np.isfinite(Z) & (Z != 0)
    h, w = Z.shape
    b = max(4, int(0.08 * min(h, w)))
    border = np.zeros_like(valid)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = True
    bg = valid & border
    coef, *_ = np.linalg.lstsq(np.c_[X[bg], Y[bg], np.ones(int(bg.sum()))], Z[bg], rcond=None)
    hgt = coef[0] * X + coef[1] * Y + coef[2] - Z
    hgt[~valid] = np.nan
    return hgt


def _flood(seed_cells, allowed: np.ndarray) -> np.ndarray:
    """Cells of `allowed` 4-connected to any seed cell."""
    h, w = allowed.shape
    out = np.zeros_like(allowed)
    stack = list(seed_cells)
    while stack:
        i, j = stack.pop()
        if 0 <= i < h and 0 <= j < w and allowed[i, j] and not out[i, j]:
            out[i, j] = True
            stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    return out


def _fill_holes(mask: np.ndarray, max_frac: float = HOLE_FILL_MAX) -> np.ndarray:
    """Mask with its small interior holes filled. Background = cells reachable from the border without crossing
    the mask; each remaining hole component is filled only if its area is at most max_frac of the object's."""
    h, w = mask.shape
    border = [(i, j) for i in range(h) for j in (0, w - 1)] + [(i, j) for i in (0, h - 1) for j in range(w)]
    holes = ~mask & ~_flood(border, ~mask)
    out = mask.copy()
    limit = max_frac * mask.sum()
    seen = np.zeros_like(mask)
    for i, j in zip(*np.nonzero(holes)):
        if seen[i, j]:
            continue
        comp = _flood([(i, j)], holes)
        seen |= comp
        if comp.sum() <= limit:
            out |= comp
    return out


def load_sample(rgb_path: Path, truth: str, root: Path = DATA_ROOT, grid_n: int = GRID_N) -> ProductSample:
    xyz = tifffile.imread(rgb_path.parent.parent / "xyz" / (rgb_path.stem + ".tiff")).astype(np.float64)
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    hgt = _heights(xyz)
    obj = np.nan_to_num(hgt, nan=0.0) > 0.003
    ys, xs = np.nonzero(obj)
    r0, r1 = int(np.percentile(ys, 0.5)), int(np.percentile(ys, 99.5)) + 1
    c0, c1 = int(np.percentile(xs, 0.5)), int(np.percentile(xs, 99.5)) + 1
    # at least GRID_N cells along the long side and GRID_MIN_SHORT across the short side (a carrot is ~4:1; with the
    # long-side rule alone it got ~14 cells across and visibly jagged edges)
    step = max(1, min(max(r1 - r0, c1 - c0) // grid_n, min(r1 - r0, c1 - c0) // GRID_MIN_SHORT))
    rows, cols = np.arange(r0, r1, step), np.arange(c0, c1, step)
    X, Y = xyz[..., 0].copy(), xyz[..., 1].copy()
    sub_obj = _fill_holes(obj[np.ix_(rows, cols)])
    # grid nodes added by hole filling (missing depth inside the object, e.g. at a hole defect) take the
    # median height and the XY of their neighbours so the surface stays closed
    for i, j in zip(*np.nonzero(sub_obj & ~obj[np.ix_(rows, cols)])):
        r, c = rows[i], cols[j]
        win = (slice(max(r - 3 * step, 0), r + 3 * step + 1), slice(max(c - 3 * step, 0), c + 3 * step + 1))
        ok = obj[win]
        if ok.any():
            hgt[r, c] = np.nanmedian(hgt[win][ok])
            X[r, c], Y[r, c] = np.nanmedian(X[win][ok]), np.nanmedian(Y[win][ok])
        else:
            hgt[r, c] = 0.0
    xc, yc = np.nanmedian(X[obj]), np.nanmedian(Y[obj])
    idx = -np.ones(sub_obj.shape, int)
    verts, uv = [], []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if sub_obj[i, j]:
                idx[i, j] = len(verts)
                # scan X grows with columns and Y with rows (image down); sim +y is image up
                verts.append((X[r, c] - xc, -(Y[r, c] - yc), max(float(hgt[r, c]), 0.0)))
                uv.append(((c - c0) / max(c1 - c0 - 1, 1), (r - r0) / max(r1 - r0 - 1, 1)))
    faces = []
    for i in range(len(rows) - 1):
        for j in range(len(cols) - 1):
            a, b, cc, d = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            if min(a, b, cc, d) >= 0:   # counter-clockwise seen from +z: normals point up
                faces += [(a, cc, d), (a, d, b)]
    verts = np.array(verts)
    verts[:, :2] -= (verts[:, :2].min(0) + verts[:, :2].max(0)) / 2      # centre the footprint on the body origin
    uv = list(uv)
    # Skirt: close the scanned top surface down to the belt along its boundary so oblique views see a solid
    # potato. A directed edge whose reverse is not used by any face lies on the boundary (interior on its left).
    directed = {(f[k], f[(k + 1) % 3]) for f in faces for k in range(3)}
    base: dict[int, int] = {}
    verts_l = verts.tolist()
    for a, b in [e for e in directed if (e[1], e[0]) not in directed]:
        for v in (a, b):
            if v not in base:
                base[v] = len(verts_l)
                verts_l.append([verts_l[v][0], verts_l[v][1], 0.0])
                uv.append(uv[v])
        faces += [(a, base[a], base[b]), (a, base[b], b)]           # outward normals
    verts = np.array(verts_l)
    tex = rgb[r0:r1, c0:c1].copy()
    skin = rgb[obj]
    size = (float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1])), float(np.percentile(verts[:, 2], 99)))
    return ProductSample(str(rgb_path.relative_to(root)), truth, tex, verts, np.array(faces), np.array(uv), size,
                         (*(skin.mean(0) / 255 * 0.9).tolist(), 1.0))


@dataclass
class ProductPool:
    category: str = "potato"
    good: list[ProductSample] = field(default_factory=list)
    defective: list[ProductSample] = field(default_factory=list)

    @classmethod
    def load(cls, root: Path = DATA_ROOT) -> "ProductPool":
        """Test good + defects and validation good of one category, keeping only images whose XYZ scan exists
        (all of them in the full dataset; the old Hugging Face potato mirror lacked most validation scans)."""
        pool = cls(category=root.name)
        dirs = [(d, d.name) for d in sorted((root / "test").iterdir()) if d.is_dir()] + [(root / "validation" / "good", "good")]
        for d, truth in dirs:
            for p in sorted((d / "rgb").glob("*.png")):
                if (d / "xyz" / (p.stem + ".tiff")).exists():
                    (pool.good if truth == "good" else pool.defective).append(load_sample(p, truth, root))
        return pool


PotatoSample, PotatoPool = ProductSample, ProductPool       # names used by the potato experiments


class AnomalyConveyorSim(ConveyorSim):
    """ConveyorSim with MVTec products, an inspection camera over X_INSPECT and a reject bin on the far side."""

    PICK_BIN = False   # defects are only swept; the robot-side pick bin was unused (removed 2026-10-30)

    def __init__(self, *, speed: float, pool: ProductPool, n_objects: int = 8, spacing: float = 0.25,
                 seed: int = 0, defect_rate: float = 0.5, **kw):
        self.pool, self.defect_rate = pool, defect_rate
        self.samples: list[ProductSample] = []
        super().__init__(speed=speed, instruction="anomaly", n_objects=n_objects, spacing=spacing, seed=seed, **kw)
        from bench.e2_anomaly import plural   # display name for the overlay ("potatoes", "bagels", ...)
        self.instruction_text = f"Sweep defective {plural(pool.category)} into the reject bin, let good ones pass."
        m = self.model
        self._cam_inspect = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM_INSPECT)

    def _make_objects(self, rng: random.Random, n: int, spacing: float, rule):
        goods, bads = rng.sample(self.pool.good, len(self.pool.good)), rng.sample(self.pool.defective, len(self.pool.defective))
        objs, spawn = [], []
        for i in range(n):
            s = bads.pop() if rng.random() < self.defect_rate else goods.pop()
            self.samples.append(s)
            c = self.pool.category
            objs.append(ObjInfo(i, f"{OBJ_PREFIX}{i}", c, s.truth, s.defective, rule(c, s.truth, s.defective)))
            spawn.append((SPAWN_X - i * spacing, rng.uniform(-SPAWN_Y_HALF, SPAWN_Y_HALF)))
        return objs, spawn

    def _add_objects(self, spec: mujoco.MjSpec, wb, spawn) -> list[float]:
        rest = []
        for o, s, (x, y) in zip(self.objs, self.samples, spawn):
            h = s.size[2]
            tex = spec.add_texture(name=f"{o.name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                                   width=s.texture.shape[1], height=s.texture.shape[0], nchannel=3)
            tex.data = s.texture.tobytes()
            spec.add_material(name=f"{o.name}_mat", textures=["", f"{o.name}_tex"], specular=0.0, shininess=0.0,
                              emission=0.35)
            mesh = spec.add_mesh(name=f"{o.name}_mesh")
            mesh.uservert = (s.verts - [0, 0, h / 2]).ravel().tolist()     # body origin at the ellipsoid centre
            mesh.userface = s.faces.ravel().tolist()
            mesh.usertexcoord = s.uv.ravel().tolist()
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            body = wb.add_body(name=o.name, pos=[x, y, BELT_TOP_Z + h / 2])
            body.add_freejoint()
            # Invisible box for contacts: a flat base rides the belt without rolling (an ellipsoid whose width
            # ~ height rolled sideways by several cm) and gives the pusher a stable face. The mesh is the visual.
            body.add_geom(name=f"{o.name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[s.size[0] / 2 * 0.9, s.size[1] / 2 * 0.9, h / 2], rgba=[*s.rgba[:3], 0.0],
                          mass=MASS.get(o.color, 0.1), friction=FRICTION, condim=4)   # o.color = category
            body.add_geom(name=f"{o.name}_skin", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{o.name}_mesh",
                          material=f"{o.name}_mat", contype=0, conaffinity=0, mass=0.0, pos=[0, 0, 0.0005])
            rest.append(BELT_TOP_Z + h / 2)
        return rest

    def _add_extras(self, spec: mujoco.MjSpec, wb) -> None:
        box = mujoco.mjtGeom.mjGEOM_BOX
        bx, by, bz = REJECT_POS
        hx, hy, hz = REJECT_HALF
        t = 0.005
        rgba = [0.75, 0.2, 0.15, 1]
        wb.add_geom(name="reject_floor", type=box, pos=[bx, by, bz + t], size=[hx + 2 * t, hy + 2 * t, t], rgba=rgba)
        for sgn, tag in ((1, "p"), (-1, "n")):
            wb.add_geom(name=f"reject_wall_x{tag}", type=box, pos=[bx + sgn * (hx + t), by, bz + 2 * t + hz],
                        size=[t, hy + 2 * t, hz], rgba=rgba)
            wb.add_geom(name=f"reject_wall_y{tag}", type=box, pos=[bx, by + sgn * (hy + t), bz + 2 * t + hz],
                        size=[hx, t, hz], rgba=rgba)
        wb.add_camera(name=CAM_INSPECT, pos=list(CAM_INSPECT_POS), xyaxes=[1, 0, 0, 0, 1, 0], fovy=INSPECT_FOVY_DEG)

    def update_outcomes(self) -> None:
        """ConveyorSim.update_outcomes, except that a push off the far edge succeeds only into the reject bin."""
        edge = BELT_HALF_W + OBJ_HALF
        bx, by, _ = REJECT_POS
        hx, hy, _ = REJECT_HALF
        for o in self.on_belt():
            x, y, z = self.obj_pos(o.oid)
            if self._in_bin(x, y, z):
                ev = "picked"
            elif y > edge:
                inside = abs(x - bx) <= hx and abs(y - by) <= hy
                at_rest = z < BELT_TOP_Z - 0.03 and float(np.linalg.norm(self.obj_vel(o.oid))) < 0.02
                if inside and (z < REJECT_RIM_Z or at_rest):   # at rest: e.g. leaning on a wall inside the bin
                    ev = "swept"
                elif not inside and (z < LANDED_Z or at_rest):  # at rest: e.g. lodged on the bin's end wall
                    ev = "floor"
                else:
                    continue                     # still falling
            elif y < -edge or z < BELT_TOP_Z - 0.05:
                ev = "dropped"
            elif x > PASS_X:
                ev = "passed"
            else:
                continue
            o.outcome = ev
            self._events.append({"t": self.time, "oid": o.oid, "event": ev})

    # --- inspection camera ----------------------------------------------------------------------
    def inspect_image(self, res: int) -> Image.Image:
        return self.render(CAM_INSPECT, res, res)

    def inspect_crop(self, render_res: int = INSPECT_RENDER, margin: float = 0.08) -> tuple[Image.Image, tuple[float, float] | None]:
        """Render the inspection camera at `render_res`, return (crop around the potato, its world xy).
        The crop mirrors bench/e2_anomaly.object_crop (object bounding box + 8 % margin) so the VLM input
        has the same framing as the static benchmark; the caller resizes it to the experiment's resolution."""
        img = self.inspect_image(render_res)
        a = np.asarray(img).astype(int)
        mask = (a[..., 0] > 80) & (a[..., 0] > a[..., 2] + 25)
        if mask.sum() < 30:
            return img, None
        rows, cols = np.nonzero(mask)
        y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        my, mx = (y1 - y0) * margin, (x1 - x0) * margin
        crop = img.crop((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(img.width, int(x1 + mx)), min(img.height, int(y1 + my))))
        xy = self.inspect_pixel_to_world(cols.mean() + 0.5, rows.mean() + 0.5, render_res, BELT_TOP_Z + 0.02)
        return crop, xy

    def in_inspection(self, oid: int) -> bool:
        x, y, _ = self.obj_pos(oid)
        return abs(x - X_INSPECT) <= INSPECT_HALF - self.samples[oid].size[0] / 2 and abs(y) <= INSPECT_HALF

    def inspect_pixel_to_world(self, px: float, py: float, res: int, z: float) -> tuple[float, float]:
        pos = self.data.cam_xpos[self._cam_inspect]
        rot = self.data.cam_xmat[self._cam_inspect].reshape(3, 3)
        f = (res / 2) / math.tan(math.radians(self.model.cam_fovy[self._cam_inspect]) / 2)
        d = rot @ np.array([(px - res / 2) / f, -(py - res / 2) / f, -1.0])
        p = pos + (z - pos[2]) / d[2] * d
        return float(p[0]), float(p[1])

    def localize(self, img: Image.Image) -> tuple[float, float] | None:
        """World xy of the potato in an inspection image: centroid of skin-coloured pixels (not the dark belt)."""
        a = np.asarray(img).astype(int)
        mask = (a[..., 0] > 80) & (a[..., 0] > a[..., 2] + 25)
        if mask.sum() < 30:
            return None
        rows, cols = np.nonzero(mask)
        return self.inspect_pixel_to_world(cols.mean() + 0.5, rows.mean() + 0.5, img.width, BELT_TOP_Z + 0.02)


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    pool = PotatoPool.load()
    print(f"pool: {len(pool.good)} good, {len(pool.defective)} defective, loaded in {time.perf_counter() - t0:.1f} s")
    s = pool.defective[0]
    print(f"sample {s.file}: verts {len(s.verts)} faces {len(s.faces)} size {np.round(s.size, 3)} texture {s.texture.shape}")
    sim = AnomalyConveyorSim(speed=0.1, pool=pool, seed=0)
    print("objects:", [(o.oid, o.shape, o.target) for o in sim.objs], "rest z", np.round(sim._rest_z, 3))
    out = Path("results")
    # bring the first potato under the inspection camera and the second into the workspace
    sim.place_object(0, X_INSPECT, 0.02)
    sim.place_object(1, 0.45, -0.02)
    sim.step(0.05)
    for res in (256, 512, 896):
        sim.inspect_image(res).save(out / f"anomaly_inspect_{res}.png")
    crop, xy = sim.inspect_crop()
    crop.save(out / "anomaly_inspect_crop.png")
    print(f"inspect_crop: {crop.size} at {None if xy is None else tuple(round(v, 3) for v in xy)}")
    hole = next(i for i, s in enumerate(pool.defective) if s.truth == "hole")
    print("hole sample faces:", len(pool.defective[hole].faces), "(holes filled)")
    sim.render("top").save(out / "anomaly_top.png")
    sim.render("demo", 1280, 720).save(out / "anomaly_demo.png")
    loc = sim.localize(sim.inspect_image(512))
    p = sim.obj_pos(0)
    print(f"localize: true ({p[0]:.3f},{p[1]:+.3f}) est {None if loc is None else tuple(round(v, 3) for v in loc)}")
    sim.step(3.0)
    print("after 3 s at 0.1 m/s:", [tuple(np.round(sim.obj_pos(i), 3)) for i in (0, 1)], "(should move +0.3 in x, stay on the belt)")

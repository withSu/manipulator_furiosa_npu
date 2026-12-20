"""MuJoCo conveyor scene: sliding belt, Franka Panda, bin, objects and two cameras.

World frame: x along the belt (objects move toward +x), y across the belt (+y = far side from the
robot), z up. Objects ride the belt by friction; the belt is a long box on a slide joint driven by
a velocity servo (ctrl = m/s). The top camera looks straight down over the view footprint; pixel
<-> world conversion uses its pinhole model (image row 0 is the top, +y world is up in the image).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image

from sim.config import (
    BELT_ACT, BELT_HALF_L, BELT_HALF_W, BELT_JOINT, BELT_TOP_Z, BELT_X0, BIN_HALF, BIN_POS,
    CAM_DEMO, CAM_TOP, CAM_TOP_FOVY_DEG, CAM_TOP_POS, COLORS, DAMAGE_RGBA, HOME_QPOS, IMG_H, IMG_W,
    INSTRUCTIONS, OBJ_HALF, OBJ_HEIGHT_HALF, OBJ_MASS, OBJ_PREFIX, PANDA_PREFIX, PANDA_XML,
    PANDA_BASE_POS, PASS_X, SHAPES, SPAWN_X, TCP_OFFSET, TIMESTEP, VIEW_X0, VIEW_X1, WANT,
)

FRICTION = (1.0, 0.005, 0.0001)      # sliding, torsional, rolling (condim 4 -> torsional active)
BIN_WALL = 0.01                      # wall / floor thickness (m)
BIN_STACK_SLACK = 0.05               # objects stacked above the rim still count as "in the bin"
BELT_WRAP = 1.0                      # shift the (uniform) belt box back by this much once it slid this far
CAM_DEMO_POS = (1.7, 0.9, 1.2)      # far side, downstream, elevated: belt runs diagonally, arm and bin behind it
CAM_DEMO_LOOKAT = (0.4, -0.15, 0.15)
CAM_DEMO_FOVY_DEG = 40.0
BELT_RGBA = [0.25, 0.25, 0.25, 1]
OFF_W, OFF_H = 1920, 1080            # offscreen framebuffer (max render size)


@dataclass
class ObjInfo:
    oid: int
    name: str                 # body name f"{OBJ_PREFIX}{oid}"
    color: str
    shape: str
    damaged: bool
    target: str               # pick | sweep | ignore (ground truth under the instruction)
    attempts: int = 0         # VLM-directed actions that targeted it (filled by the loop)
    outcome: str | None = None  # picked | swept | passed | dropped (set by update_outcomes)

    @property
    def label(self) -> str:
        return f"{'damaged ' if self.damaged else ''}{self.color} {self.shape}"


def look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """MuJoCo camera xyaxes (x right, y up; looks along -z) for a camera at pos looking at target."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, np.asarray(up, float))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return [*right, *cam_up]


class ConveyorSim:
    PICK_BIN = True   # the robot-side bin that pick() drops into

    def __init__(self, *, speed: float, instruction: str = "color", n_objects: int = 8,
                 spacing: float = 0.25, seed: int = 0, img_w: int = IMG_W, img_h: int = IMG_H):
        self.speed = speed
        self.instruction = instruction
        self.instruction_text, rule = INSTRUCTIONS[instruction]
        self.img_w, self.img_h = img_w, img_h
        self.spacing = spacing
        rng = random.Random(seed)   # same draw order as env/conveyor.py -> same object sequence per seed
        self.objs, spawn = self._make_objects(rng, n_objects, spacing, rule)
        self._spawn = spawn
        self._rest_z: list[float] = []   # body z when resting on the belt, filled by _add_objects
        self.model = self._build(spawn)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._belt_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, BELT_ACT)
        self._belt_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, BELT_JOINT)]
        self._cam_top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM_TOP)
        self._key_home = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        self._obj_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o.name) for o in self.objs]
        self._obj_qadr = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in self._obj_body]
        self._obj_dofadr = [int(m.jnt_dofadr[m.body_jntadr[b]]) for b in self._obj_body]
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._events: list[dict] = []
        self.reset()

    # --- scene --------------------------------------------------------------------------------
    def _make_objects(self, rng: random.Random, n: int, spacing: float, rule) -> tuple[list[ObjInfo], list[tuple[float, float]]]:
        """Object identities and spawn xy. Subclasses (sim/anomaly.py) override this and _add_objects."""
        objs, spawn = [], []
        for i in range(n):
            color, shape, damaged = rng.choice(list(COLORS)), rng.choice(SHAPES), rng.random() < 0.25
            y = rng.uniform(-0.08, 0.08)
            objs.append(ObjInfo(i, f"{OBJ_PREFIX}{i}", color, shape, damaged, rule(color, shape, damaged)))
            spawn.append((SPAWN_X - i * spacing, y))
        return objs, spawn

    def _add_objects(self, spec: mujoco.MjSpec, wb, spawn: list[tuple[float, float]]) -> list[float]:
        """Add one free body per object; return each body's resting z on the belt."""
        box = mujoco.mjtGeom.mjGEOM_BOX
        z0 = BELT_TOP_Z + OBJ_HEIGHT_HALF
        for o, (x, y) in zip(self.objs, spawn):
            body = wb.add_body(name=o.name, pos=[x, y, z0])
            body.add_freejoint()
            if o.shape == "box":
                body.add_geom(name=f"{o.name}_geom", type=box, size=[OBJ_HALF, OBJ_HALF, OBJ_HEIGHT_HALF],
                              rgba=list(COLORS[o.color]), mass=OBJ_MASS, friction=FRICTION, condim=4)
            else:
                body.add_geom(name=f"{o.name}_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                              size=[OBJ_HALF, OBJ_HEIGHT_HALF], rgba=list(COLORS[o.color]), mass=OBJ_MASS,
                              friction=FRICTION, condim=4)
            if o.damaged:   # thin dark "crack" bar across the top face, visual only
                body.add_geom(name=f"{o.name}_crack", type=box, pos=[0, 0, OBJ_HEIGHT_HALF + 0.001],
                              quat=[math.cos(0.3), 0, 0, math.sin(0.3)], size=[OBJ_HALF * 0.85, 0.003, 0.001],
                              material="crack", contype=0, conaffinity=0, mass=0.0)
        return [z0] * len(self.objs)

    def _add_extras(self, spec: mujoco.MjSpec, wb) -> None:
        """Hook for extra static scene elements (reject bin, inspection camera, ...)."""

    def _build(self, spawn: list[tuple[float, float]]) -> mujoco.MjModel:
        spec = mujoco.MjSpec()
        spec.modelname = "conveyor"
        spec.option.timestep = TIMESTEP
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # same as panda.xml
        spec.visual.global_.offwidth = max(OFF_W, self.img_w)
        spec.visual.global_.offheight = max(OFF_H, self.img_h)
        # lighting without shadows (no shadow acne on the VLM image, ~3x faster) and soft enough not to saturate
        hl = spec.visual.headlight
        hl.ambient, hl.diffuse, hl.specular = [0.2] * 3, [0.2] * 3, [0.05] * 3
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.55, 0.65, 0.8], rgb2=[0.92, 0.94, 0.97], width=256, height=256)
        spec.add_material(name="crack", rgba=list(DAMAGE_RGBA), specular=0.0, shininess=0.0)  # a flat top face would
        wb = spec.worldbody                                                                      # otherwise glint grey
        wb.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                     diffuse=[0.45] * 3, specular=[0.15] * 3, castshadow=False)
        wb.add_light(pos=[1.5, 1.5, 2.5], dir=[-0.5, -0.5, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                     diffuse=[0.25] * 3, specular=[0.1] * 3, castshadow=False)
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], rgba=[0.78, 0.78, 0.78, 1])
        box = mujoco.mjtGeom.mjGEOM_BOX
        # visual-only support under the belt (narrower than the belt so falling objects clear it) and a static
        # upstream belt extension 2 mm below the sliding belt's top, which hides the end of the sliding box as
        # step() wraps it back by BELT_WRAP
        wb.add_geom(name="belt_frame", type=box, pos=[0.4, 0, (BELT_TOP_Z - 0.02) / 2],
                    size=[0.8, BELT_HALF_W - 0.03, (BELT_TOP_Z - 0.02) / 2], rgba=[0.45, 0.47, 0.5, 1],
                    contype=0, conaffinity=0)
        x_end = BELT_X0 - BELT_HALF_L                       # upstream end of the sliding belt at reset
        wb.add_geom(name="belt_upstream", type=box, pos=[x_end - BELT_WRAP / 2, 0, BELT_TOP_Z - 0.012],
                    size=[BELT_WRAP / 2 + 0.6, BELT_HALF_W, 0.01], rgba=BELT_RGBA, contype=0, conaffinity=0)
        belt = wb.add_body(name="belt", pos=[BELT_X0, 0, BELT_TOP_Z - 0.01])
        belt.add_joint(name=BELT_JOINT, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
        belt.add_geom(name="belt_geom", type=box, size=[BELT_HALF_L, BELT_HALF_W, 0.01],
                      rgba=BELT_RGBA, friction=FRICTION, condim=4)
        act = spec.add_actuator(name=BELT_ACT, target=BELT_JOINT, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                dyntype=mujoco.mjtDyn.mjDYN_NONE, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                                biastype=mujoco.mjtBias.mjBIAS_AFFINE)
        act.gainprm[0] = 1000
        act.biasprm[2] = -1000                                   # force = 1000 * (ctrl - qvel): velocity servo
        # Panda with a TCP site on the hand (invisible so the VLM camera never sees a marker)
        panda = mujoco.MjSpec.from_file(str(PANDA_XML))
        panda.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005] * 3, rgba=[0, 1, 0, 0])
        spec.attach(panda, prefix=PANDA_PREFIX, frame=wb.add_frame(pos=list(PANDA_BASE_POS)))
        # bin: floor + 4 walls around the inner half-extents BIN_HALF
        if self.PICK_BIN:
            bx, by, bz = BIN_POS
            hx, hy, hz = BIN_HALF
            t = BIN_WALL / 2
            rgba_bin = [0.4, 0.33, 0.26, 1]
            wb.add_geom(name="bin_floor", type=box, pos=[bx, by, bz + t], size=[hx + 2 * t, hy + 2 * t, t],
                        rgba=rgba_bin)
            for sgn, tag in ((1, "p"), (-1, "n")):
                wb.add_geom(name=f"bin_wall_x{tag}", type=box, pos=[bx + sgn * (hx + t), by, bz + 2 * t + hz],
                            size=[t, hy + 2 * t, hz], rgba=rgba_bin)
                wb.add_geom(name=f"bin_wall_y{tag}", type=box, pos=[bx, by + sgn * (hy + t), bz + 2 * t + hz],
                            size=[hx, t, hz], rgba=rgba_bin)
        # cameras
        wb.add_camera(name=CAM_TOP, pos=list(CAM_TOP_POS), xyaxes=[1, 0, 0, 0, 1, 0], fovy=CAM_TOP_FOVY_DEG)
        wb.add_camera(name=CAM_DEMO, pos=list(CAM_DEMO_POS), xyaxes=look_at_xyaxes(CAM_DEMO_POS, CAM_DEMO_LOOKAT),
                      fovy=CAM_DEMO_FOVY_DEG)
        self._add_extras(spec, wb)
        # objects: free bodies resting on the belt
        self._rest_z = self._add_objects(spec, wb, spawn)
        # keyframe: belt at 0, arm at HOME_QPOS, gripper open, objects at their spawn poses
        # (qpos order = body tree order: belt, panda joints, then the objects added above)
        qpos = [0.0, *HOME_QPOS, 0.04, 0.04]
        for (x, y), z in zip(spawn, self._rest_z):
            qpos += [x, y, z, 1, 0, 0, 0]
        spec.add_key(name="home", qpos=qpos, ctrl=[0.0, *HOME_QPOS, 255.0])
        return spec.compile()

    def reset(self) -> None:
        """Back to the "home" keyframe with the belt servo set to `speed`; clears outcomes and events."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._key_home)
        self.data.ctrl[self._belt_act] = self.speed
        mujoco.mj_forward(self.model, self.data)
        for o in self.objs:
            o.attempts, o.outcome = 0, None
        self._events = []

    def place_object(self, oid: int, x: float, y: float, z: float | None = None) -> None:
        """Teleport an object (upright, at rest) to (x, y) resting on the belt unless z is given; clears its outcome."""
        q, d = self._obj_qadr[oid], self._obj_dofadr[oid]
        self.data.qpos[q:q + 7] = [x, y, self._rest_z[oid] if z is None else z, 1, 0, 0, 0]
        self.data.qvel[d:d + 6] = 0
        self.objs[oid].outcome = None
        mujoco.mj_forward(self.model, self.data)

    # --- stepping ----------------------------------------------------------------------------
    @property
    def time(self) -> float:
        return float(self.data.time)

    def step(self, dt: float) -> None:
        """Advance physics by dt (rounded to whole TIMESTEPs). Leaves data.ctrl as the caller set it."""
        self.data.ctrl[self._belt_act] = self.speed
        for _ in range(int(round(dt / TIMESTEP))):
            mujoco.mj_step(self.model, self.data)
        # The belt box is uniform, so sliding it back by BELT_WRAP is invisible to the objects riding it
        # (contacts are recomputed from geometry every step) and keeps it under the view and the bin.
        if self.data.qpos[self._belt_qadr] > BELT_WRAP:
            self.data.qpos[self._belt_qadr] -= BELT_WRAP

    # --- rendering ---------------------------------------------------------------------------
    def render(self, camera: str = CAM_TOP, w: int | None = None, h: int | None = None) -> Image.Image:
        w, h = w or self.img_w, h or self.img_h
        r = self._renderers.get((w, h))
        if r is None:
            r = self._renderers[(w, h)] = mujoco.Renderer(self.model, height=h, width=w)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.update_scene(self.data, camera=camera)
        return Image.fromarray(r.render())

    # --- state -------------------------------------------------------------------------------
    def obj_pos(self, oid: int) -> np.ndarray:
        return self.data.xpos[self._obj_body[oid]].copy()

    def obj_vel(self, oid: int) -> np.ndarray:
        d = self._obj_dofadr[oid]
        return self.data.qvel[d:d + 3].copy()   # free joint: linear dofs are in the world frame

    def on_belt(self) -> list[ObjInfo]:
        return [o for o in self.objs if o.outcome is None]

    def visible(self) -> list[ObjInfo]:
        return [o for o in self.on_belt() if VIEW_X0 <= self.obj_pos(o.oid)[0] <= VIEW_X1]

    @property
    def done(self) -> bool:
        return not self.on_belt()

    def time_to_first_visible(self) -> float:
        """Seconds until the next unresolved object enters the view (0 if one is visible, inf if the belt stands)."""
        xs = [self.obj_pos(o.oid)[0] for o in self.on_belt()]
        if not xs or max(xs) >= VIEW_X0:
            return 0.0
        return (VIEW_X0 - max(xs)) / self.speed if self.speed > 0 else math.inf

    def _in_bin(self, x: float, y: float, z: float) -> bool:
        bx, by, bz = BIN_POS
        hx, hy, hz = BIN_HALF
        return abs(x - bx) <= hx and abs(y - by) <= hy and bz <= z <= bz + BIN_WALL + 2 * hz + BIN_STACK_SLACK

    def update_outcomes(self) -> None:
        """Classify unresolved objects (see config "outcomes"); an outcome never changes once set."""
        edge = BELT_HALF_W + OBJ_HALF
        for o in self.on_belt():
            x, y, z = self.obj_pos(o.oid)
            if self._in_bin(x, y, z):
                ev = "picked"
            elif y > edge:                       # off the far edge (any z): swept
                ev = "swept"
            elif y < -edge or z < BELT_TOP_Z - 0.05:   # robot side, or fell anywhere else
                ev = "dropped"
            elif x > PASS_X:
                ev = "passed"
            else:
                continue
            o.outcome = ev
            self._events.append({"t": self.time, "oid": o.oid, "event": ev})

    def events(self) -> list[dict]:
        return self._events

    def score(self) -> dict:
        ok = [o.outcome == WANT[o.target] for o in self.objs]
        return {
            "n": len(self.objs),
            "success": sum(ok) / max(len(ok), 1),
            "missed": sum(o.target != "ignore" and o.outcome == "passed" for o in self.objs),
            "wrong": sum(o.outcome not in (None, "passed", WANT[o.target]) for o in self.objs),
        }

    # --- top camera pinhole model -----------------------------------------------------------------
    def _cam(self) -> tuple[np.ndarray, np.ndarray, float]:
        """(position, rotation with camera axes as columns, focal length in pixels) of CAM_TOP."""
        pos = self.data.cam_xpos[self._cam_top]
        rot = self.data.cam_xmat[self._cam_top].reshape(3, 3)
        f = (self.img_h / 2) / math.tan(math.radians(self.model.cam_fovy[self._cam_top]) / 2)
        return pos, rot, f

    def pixel_to_world(self, px: float, py: float, z: float = BELT_TOP_Z + OBJ_HEIGHT_HALF) -> tuple[float, float]:
        """Intersect the ray through image pixel (px, py) (row 0 = top) with the horizontal plane at z."""
        pos, rot, f = self._cam()
        d = rot @ np.array([(px - self.img_w / 2) / f, -(py - self.img_h / 2) / f, -1.0])
        p = pos + (z - pos[2]) / d[2] * d
        return float(p[0]), float(p[1])

    def world_to_pixel(self, x: float, y: float, z: float = BELT_TOP_Z + OBJ_HEIGHT_HALF) -> tuple[float, float]:
        pos, rot, f = self._cam()
        pc = rot.T @ (np.array([x, y, z]) - pos)   # camera frame: looks along -z, +y up
        depth = -pc[2]
        return float(self.img_w / 2 + f * pc[0] / depth), float(self.img_h / 2 - f * pc[1] / depth)


# --- self-test ------------------------------------------------------------------------------------
def _color_class(rgb) -> str:
    """Nearest named colour by chroma (channel ratios); 'dark' / 'grey' for the crack bar / belt / floor."""
    v = np.asarray(rgb, float)
    if v.max() < 60:
        return "dark"
    if v.max() - v.min() < 40:
        return "grey"
    v = v / v.max()
    best = min(COLORS, key=lambda c: np.abs(v - np.array(COLORS[c][:3]) / max(COLORS[c][:3])).sum())
    return best


def _main() -> None:
    import time
    from pathlib import Path

    out = Path("results")
    out.mkdir(exist_ok=True)
    sim = ConveyorSim(speed=0.1)
    print(f"model: nq={sim.model.nq} nu={sim.model.nu} ngeom={sim.model.ngeom} objects={len(sim.objs)}")
    print("instruction:", sim.instruction_text)
    for o in sim.objs:
        print(f"  {o.name}: {o.label:22s} target={o.target:6s} pos={np.round(sim.obj_pos(o.oid), 3)}")
    assert all(np.allclose(sim.obj_pos(o.oid)[:2], sim._spawn[o.oid]) for o in sim.objs), "keyframe qpos order"

    # renders
    t0 = time.perf_counter()
    top = sim.render(CAM_TOP)
    t1 = time.perf_counter()
    demo = sim.render(CAM_DEMO, 1280, 720)
    t2 = time.perf_counter()
    top.save(out / "sim_scene_top.png")
    demo.save(out / "sim_scene_demo.png")
    for _ in range(3):
        sim.render(CAM_TOP)
    t3 = time.perf_counter()
    print(f"render: top {top.size} first {1e3 * (t1 - t0):.0f} ms, demo {demo.size} first {1e3 * (t2 - t1):.0f} ms, "
          f"top warm {1e3 * (t3 - t2) / 3:.1f} ms/frame")

    # belt transport: 6 s at 0.1 m/s -> 0.6 m
    p0 = {o.oid: sim.obj_pos(o.oid) for o in sim.objs}
    q_arm0 = sim.data.qpos[1:8].copy()
    t0 = time.perf_counter()
    sim.step(6.0)
    print(f"step 6 s: {time.perf_counter() - t0:.2f} s wall, sim.time={sim.time:.3f}")
    for o in sim.objs:
        p = sim.obj_pos(o.oid)
        dx = p[0] - p0[o.oid][0]
        print(f"  {o.name}: dx={dx:.3f} y={p[1]:+.3f} z={p[2]:.4f} v={np.round(sim.obj_vel(o.oid), 3)}")
        assert 0.54 <= dx <= 0.63, f"{o.name} moved {dx:.3f} m, expected ~0.6"
        assert abs(p[1]) < BELT_HALF_W and abs(p[2] - (BELT_TOP_Z + OBJ_HEIGHT_HALF)) < 0.005, f"{o.name} left the belt"
    assert np.abs(sim.data.qpos[1:8] - q_arm0).max() < 0.02, "arm drifted from HOME_QPOS"

    # pixel convention: world_to_pixel(centre) must hit the object's colour in the rendered frame
    img = np.asarray(sim.render(CAM_TOP))
    vis = sim.visible()
    assert vis, "no visible object after 6 s"
    for o in vis:
        x, y, z = sim.obj_pos(o.oid)
        px, py = sim.world_to_pixel(x, y, z)
        cls = _color_class(img[int(py), int(px)])
        ok = cls == o.color or (o.damaged and cls == "dark")
        print(f"  {o.name} {o.label}: world=({x:.3f},{y:+.3f}) -> px=({px:.1f},{py:.1f}) pixel={img[int(py), int(px)]} -> {cls}")
        assert ok, f"{o.name}: expected {o.color}, pixel class {cls}"
    # stronger check with a single object: colour centroid vs projection, at two off-centre spots
    one = ConveyorSim(speed=0.0, n_objects=1, seed=3)
    for (x, y) in ((0.2, 0.1), (0.65, -0.1)):
        one.place_object(0, x, y)
        im = np.asarray(one.render(CAM_TOP))
        mask = np.array([[_color_class(im[r, c]) == one.objs[0].color for c in range(0, im.shape[1], 2)]
                         for r in range(0, im.shape[0], 2)])
        rows, cols = np.nonzero(mask)
        cy, cx = 2 * rows.mean() + 0.5, 2 * cols.mean() + 0.5
        px, py = one.world_to_pixel(x, y, BELT_TOP_Z + 2 * OBJ_HEIGHT_HALF)   # top face = what the camera sees
        print(f"  single {one.objs[0].label} at ({x},{y}): centroid=({cx:.1f},{cy:.1f}) projected=({px:.1f},{py:.1f})")
        assert math.hypot(px - cx, py - cy) < 8, "projection off the colour centroid: pixel convention wrong"
    # round trip
    for p in ((0.1, -0.15), (0.4, 0.0), (0.75, 0.18)):
        q = sim.pixel_to_world(*sim.world_to_pixel(*p))
        err = math.dist(p, q)
        assert err < 0.002, f"round trip error {err}"
    print("  pixel<->world round trip < 2 mm OK")

    # outcomes: pass the first object, drop one on each side, put one in the bin
    fast = ConveyorSim(speed=0.3, seed=1)
    fast.step(5.0)   # 1.5 m: exercises the belt wrap once
    dx = fast.obj_pos(0)[0] - fast._spawn[0][0]
    assert 1.40 <= dx <= 1.55, f"belt wrap broke transport: dx={dx:.3f}"
    fast.update_outcomes()
    assert fast.objs[0].outcome == "passed" and fast.objs[1].outcome == "passed", [o.outcome for o in fast.objs]
    fast.place_object(2, 0.4, 0.3, 0.025)          # far side on the floor
    fast.place_object(3, 0.4, -0.3, 0.025)         # robot side on the floor
    fast.place_object(4, BIN_POS[0], BIN_POS[1], BIN_POS[2] + BIN_WALL + OBJ_HEIGHT_HALF)
    fast.update_outcomes()
    got = [o.outcome for o in fast.objs[:5]]
    assert got == ["passed", "passed", "swept", "dropped", "picked"], got
    print("  outcomes:", got, "events:", len(fast.events()), "score:", fast.score(),
          f"time_to_first_visible={fast.time_to_first_visible():.2f}s")
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    _main()

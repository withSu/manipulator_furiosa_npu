"""Kinematic stand-in for sim.scene.ConveyorSim / sim.arm.PandaArm with the same interface, no MuJoCo.

Used by `python -m bench.e3_mujoco --mock` and the runtime.mujoco_loop self-test so the loop can be
exercised before / without the physics modules. Objects ride the belt at exactly `speed`; the arm is a
point TCP moving at TCP_SPEED whose pick / sweep succeed when the targeted object is within MOCK_TOL of
the TCP at contact time. Not a physics model: no slip, no grasp dynamics, no drops.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from sim.config import (BELT_HALF_W, BELT_TOP_Z, BIN_DROP_Z, BIN_HALF, BIN_POS, CAM_DEMO, CAM_TOP, COLORS, GRASP_Z,
                        HOME_TCP, HOVER_Z, IMG_H, IMG_W, INSTRUCTIONS, OBJ_HALF, OBJ_HEIGHT_HALF, OBJ_PREFIX, PASS_X,
                        SHAPES, SPAWN_X, SWEEP_PUSH, SWEEP_Z, TCP_SPEED, VIEW_X0, VIEW_X1, VIEW_Y0, VIEW_Y1, WANT)

MOCK_TOL = 0.02        # m: TCP must be within 2 cm of the object centre at contact (2.5D model's TOL)
T_GRIPPER = 0.3        # s: gripper close / open settle time (PandaArm.gripper default)
OBJ_Z = BELT_TOP_Z + OBJ_HEIGHT_HALF


@dataclass
class MockObj:
    """Public fields of sim.scene.ObjInfo plus the mock's own pose."""
    oid: int
    name: str
    color: str
    shape: str
    damaged: bool
    target: str
    attempts: int = 0
    outcome: str | None = None
    x: float = 0.0
    y: float = 0.0
    z: float = OBJ_Z
    riding: bool = True   # moves with the belt; False once the arm has put it in the bin / off the belt


class MockConveyorSim:
    def __init__(self, *, speed: float, instruction: str = "color", n_objects: int = 8, spacing: float = 0.25,
                 seed: int = 0, img_w: int = IMG_W, img_h: int = IMG_H) -> None:
        self.speed, self.instruction, self.spacing = speed, instruction, spacing
        self.instruction_text, rule = INSTRUCTIONS[instruction]
        self.img_w, self.img_h = img_w, img_h
        self.model = self.data = None  # no MuJoCo here
        self.tcp_xyz: np.ndarray | None = None  # set by MockPandaArm for rendering
        self._t = 0.0
        self._events: list[dict] = []
        rng = random.Random(seed)
        self.objs: list[MockObj] = []
        for i in range(n_objects):
            c, s, dmg = rng.choice(list(COLORS)), rng.choice(SHAPES), rng.random() < 0.25
            self.objs.append(MockObj(i, f"{OBJ_PREFIX}{i}", c, s, dmg, rule(c, s, dmg),
                                     x=SPAWN_X - i * spacing, y=rng.uniform(-0.08, 0.08)))

    # --- time ------------------------------------------------------------------------------
    @property
    def time(self) -> float:
        return self._t

    def step(self, dt: float) -> None:
        if dt <= 0:
            return
        self._t += dt
        for o in self.objs:
            if o.outcome is None and o.riding:
                o.x += self.speed * dt

    # --- state -----------------------------------------------------------------------------
    def obj_pos(self, oid: int) -> np.ndarray:
        o = self.objs[oid]
        return np.array([o.x, o.y, o.z])

    def obj_vel(self, oid: int) -> np.ndarray:
        o = self.objs[oid]
        return np.array([self.speed if o.riding and o.outcome is None else 0.0, 0.0, 0.0])

    def on_belt(self) -> list[MockObj]:
        return [o for o in self.objs if o.outcome is None]

    def visible(self) -> list[MockObj]:
        return [o for o in self.on_belt() if VIEW_X0 <= o.x <= VIEW_X1]

    @property
    def done(self) -> bool:
        return not self.on_belt()

    def time_to_first_visible(self) -> float:
        if self.visible():
            return 0.0
        upstream = [o.x for o in self.on_belt() if o.x < VIEW_X0]
        if not upstream:
            return 0.0
        return math.inf if self.speed <= 0 else (VIEW_X0 - max(upstream)) / self.speed

    def update_outcomes(self) -> None:
        for o in self.on_belt():
            in_bin = (abs(o.x - BIN_POS[0]) <= BIN_HALF[0] and abs(o.y - BIN_POS[1]) <= BIN_HALF[1]
                      and BIN_POS[2] <= o.z <= BIN_POS[2] + 2 * BIN_HALF[2])
            if in_bin:
                ev = "picked"
            elif abs(o.y) > BELT_HALF_W + OBJ_HALF or o.z < BELT_TOP_Z - 0.05:
                ev = "swept"
            elif o.x > PASS_X:
                ev = "passed"
            else:
                continue
            o.outcome = ev
            self._events.append({"t": self._t, "oid": o.oid, "event": ev})

    def events(self) -> list[dict]:
        return list(self._events)

    def score(self) -> dict:
        ok = [o.outcome == WANT[o.target] for o in self.objs]
        return {
            "n": len(self.objs),
            "success": sum(ok) / len(ok),
            "missed": sum(o.target != "ignore" and o.outcome == "passed" for o in self.objs),
            "wrong": sum(o.outcome not in (None, "passed", WANT[o.target]) for o in self.objs),
        }

    # --- camera ------------------------------------------------------------------------------
    # Linear top-down mapping of the view footprint; image row 0 = far side (+y), like CAM_TOP.
    def world_to_pixel(self, x: float, y: float, z: float = OBJ_Z) -> tuple[float, float]:
        return ((x - VIEW_X0) / (VIEW_X1 - VIEW_X0) * self.img_w, (VIEW_Y1 - y) / (VIEW_Y1 - VIEW_Y0) * self.img_h)

    def pixel_to_world(self, px: float, py: float, z: float = OBJ_Z) -> tuple[float, float]:
        return (VIEW_X0 + px / self.img_w * (VIEW_X1 - VIEW_X0), VIEW_Y1 - py / self.img_h * (VIEW_Y1 - VIEW_Y0))

    def render(self, camera: str = CAM_TOP, w: int | None = None, h: int | None = None) -> Image.Image:
        w, h = w or self.img_w, h or self.img_h
        sx, sy = w / self.img_w, h / self.img_h
        px = lambda x, y: tuple(a * b for a, b in zip(self.world_to_pixel(x, y), (sx, sy)))  # noqa: E731
        img = Image.new("RGB", (w, h), (205, 205, 205))
        d = ImageDraw.Draw(img)
        _, y0 = px(0, BELT_HALF_W)
        _, y1 = px(0, -BELT_HALF_W)
        d.rectangle([0, y0, w, y1], fill=(62, 62, 62))
        x = VIEW_X0 - 0.05 + (self._t * self.speed) % 0.05  # belt slats move with the belt
        while x < VIEW_X1:
            lx, _ = px(x, 0)
            d.line([lx, y0, lx, y1], fill=(78, 78, 78), width=2)
            x += 0.05
        r = OBJ_HALF / (VIEW_X1 - VIEW_X0) * w
        rgb = {k: tuple(int(c * 255) for c in v[:3]) for k, v in COLORS.items()}
        for o in self.visible():
            cx, cy = px(o.x, o.y)
            box = [cx - r, cy - r, cx + r, cy + r]
            (d.rectangle if o.shape == "box" else d.ellipse)(box, fill=rgb[o.color], outline=(0, 0, 0), width=2)
            if o.damaged:
                d.rectangle([cx - r * 0.8, cy - r * 0.15, cx + r * 0.8, cy + r * 0.15], fill=(20, 20, 20))
        if self.tcp_xyz is not None:  # TCP marker (the real top camera sees the hand)
            ax, ay = px(float(self.tcp_xyz[0]), float(self.tcp_xyz[1]))
            d.ellipse([ax - r * 0.6, ay - r * 0.6, ax + r * 0.6, ay + r * 0.6], outline=(250, 250, 250), width=3)
        if camera == CAM_DEMO:
            d.text((8, 6), f"mock sim  t={self._t:6.2f}s", fill=(0, 0, 0))
        return img


class MockPandaArm:
    """Point TCP at TCP_SPEED; mirrors PandaArm's waypoint sequence and return shapes."""

    def __init__(self, sim: MockConveyorSim) -> None:
        self.sim = sim
        self._tcp = np.array(HOME_TCP, float)
        self._held: MockObj | None = None
        sim.tcp_xyz = self._tcp

    def tcp_pos(self) -> np.ndarray:
        return self._tcp.copy()

    def _set_tcp(self, xyz: np.ndarray) -> None:
        self._tcp = np.asarray(xyz, float)
        self.sim.tcp_xyz = self._tcp
        if self._held is not None:
            self._held.x, self._held.y, self._held.z = float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.005

    def move_to(self, xyz, *, timeout: float = 4.0, tol: float = 0.004) -> bool:
        xyz = np.asarray(xyz, float)
        dt = float(np.linalg.norm(xyz - self._tcp)) / TCP_SPEED
        self.sim.step(min(dt, timeout))
        self._set_tcp(xyz)
        return dt <= timeout

    def _goto(self, xy, t0: float, z: float, moving: bool) -> None:
        """Move to (xy advanced by the belt since t0 if moving, z); interception time by fixed point."""
        def target(t: float) -> np.ndarray:
            return np.array([xy[0] + (self.sim.speed * (t - t0) if moving else 0.0), xy[1], z])
        dt = 0.0
        for _ in range(6):
            dt = float(np.linalg.norm(target(self.sim.time + dt) - self._tcp)) / TCP_SPEED
        self.sim.step(dt)
        self._set_tcp(target(self.sim.time))

    def gripper(self, open_: bool, settle: float = T_GRIPPER) -> None:
        self.sim.step(settle)
        if not open_ and self._held is None:
            cands = [o for o in self.sim.on_belt() if o.riding and math.hypot(o.x - self._tcp[0], o.y - self._tcp[1]) <= MOCK_TOL
                     and abs(self._tcp[2] - GRASP_Z) < 0.01]
            self._held = min(cands, key=lambda o: math.hypot(o.x - self._tcp[0], o.y - self._tcp[1]), default=None)
            if self._held is not None:
                self._held.riding = False
        elif open_ and self._held is not None:
            o, self._held = self._held, None
            if abs(o.x - BIN_POS[0]) <= BIN_HALF[0] and abs(o.y - BIN_POS[1]) <= BIN_HALF[1]:
                o.z = BIN_POS[2] + 0.01 + OBJ_HEIGHT_HALF           # lands on the bin floor
            elif abs(o.y) <= BELT_HALF_W:
                o.z, o.riding = OBJ_Z, True                          # back on the belt
            else:
                o.z = OBJ_HEIGHT_HALF                                # on the floor beside the belt

    def home(self) -> None:
        self.move_to(HOME_TCP)

    def is_grasping(self) -> bool:
        return self._held is not None

    def pick(self, xy, *, moving: bool = True) -> dict:
        t0 = self.sim.time
        self._goto(xy, t0, HOVER_Z, moving)
        self._goto(xy, t0, GRASP_Z, moving)
        t_reach = self.sim.time - t0
        self.gripper(False)
        self.move_to((self._tcp[0], self._tcp[1], HOVER_Z))
        ok = self.is_grasping()
        self.move_to((BIN_POS[0], BIN_POS[1], BIN_DROP_Z))
        self.gripper(True)
        self.home()
        return {"ok": ok, "t_reach": t_reach, "t_total": self.sim.time - t0, "released_over_bin": ok}

    def sweep(self, xy, *, moving: bool = True) -> dict:
        t0 = self.sim.time
        start = (xy[0], xy[1] - OBJ_HALF - 0.04)
        self._goto(start, t0, HOVER_Z, moving)
        self._goto(start, t0, SWEEP_Z, moving)
        t_reach = self.sim.time - t0
        end_y = xy[1] + SWEEP_PUSH
        hit = [o for o in self.sim.on_belt() if o.riding and abs(o.x - self._tcp[0]) <= MOCK_TOL and start[1] <= o.y <= end_y]
        self._goto((xy[0], end_y), t0, SWEEP_Z, moving)
        for o in hit:  # pushed ahead of the TCP, off the far edge of the belt
            o.y, o.z, o.riding = end_y + OBJ_HALF, OBJ_HEIGHT_HALF, False
        self.move_to((self._tcp[0], self._tcp[1], HOVER_Z))
        self.home()
        return {"t_reach": t_reach, "t_total": self.sim.time - t0}

    def hold(self, dt: float) -> None:
        self.sim.step(dt)

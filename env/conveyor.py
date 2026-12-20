"""2.5D kinematic conveyor environment (E2/E3).

World frame (meters): the belt runs along +x. The top-down camera sees x in [0, VIEW_LEN],
y in [-VIEW_W/2, VIEW_W/2]; the arm can only act on objects inside the workspace
x in [WS_X0, WS_X1]. Physics is kinematic: objects move at the belt speed, the arm is a
point that moves at a fixed speed, and a pick/sweep succeeds if an object centre is within
TOL of the gripper at contact time and inside the workspace.

The clock only advances through `advance(dt)` and `execute(...)`, so inference latency is
injected explicitly by the caller (see runtime/loop.py) and results are reproducible.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

# --- geometry (m) and arm timing (s) ---------------------------------------------------
VIEW_LEN, VIEW_W = 0.80, 0.40
BELT_W = 0.30
WS_X0, WS_X1 = 0.30, 0.70
HOME = (0.50, 0.28)          # arm rest position, beside the belt
ARM_SPEED = 0.5              # m/s
T_GRASP, T_PLACE, T_SWEEP = 0.3, 0.8, 0.4
TOL = 0.02                   # gripper must be within 2 cm of the object centre
OBJ_HALF = 0.03
SPAWN_X = -0.05

COLORS = {"red": (215, 45, 45), "blue": (45, 85, 215), "green": (45, 165, 75), "yellow": (230, 195, 40)}
SHAPES = ("box", "cylinder")


@dataclass
class Obj:
    oid: int
    color: str
    shape: str
    damaged: bool
    x: float
    y: float
    target: str = "ignore"        # ground-truth action under the episode's instruction
    outcome: str | None = None    # picked / swept / passed

    @property
    def name(self) -> str:
        return f"{'damaged ' if self.damaged else ''}{self.color} {self.shape}"


# instruction text -> rule(obj) -> action
INSTRUCTIONS = {
    "color": ("Pick the red objects, sweep the blue objects, ignore everything else.",
              lambda o: {"red": "pick", "blue": "sweep"}.get(o.color, "ignore")),
    "shape": ("Pick every box, ignore cylinders.",
              lambda o: "pick" if o.shape == "box" else "ignore"),
    "damage": ("Sweep damaged products off the belt, pick the intact boxes, ignore the rest.",
               lambda o: "sweep" if o.damaged else ("pick" if o.shape == "box" else "ignore")),
}


@dataclass
class Decision:
    action: str                       # pick | sweep | ignore
    point_px: tuple[float, float]     # in image pixels
    label: str = ""


@dataclass
class ConveyorEnv:
    speed: float                      # belt speed (m/s)
    instruction: str = "color"
    spacing: float = 0.25             # distance between consecutive objects (m)
    n_objects: int = 8
    seed: int = 0
    img_w: int = 1024
    img_h: int = 512
    t: float = 0.0
    arm: tuple[float, float] = HOME
    objs: list[Obj] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        text, rule = INSTRUCTIONS[self.instruction]
        self.instruction_text = text
        for i in range(self.n_objects):
            o = Obj(i, rng.choice(list(COLORS)), rng.choice(SHAPES), rng.random() < 0.25,
                    SPAWN_X - i * self.spacing, rng.uniform(-0.08, 0.08))
            o.target = rule(o)
            self.objs.append(o)

    # --- coordinates ---------------------------------------------------------------------
    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return x / VIEW_LEN * self.img_w, (y + VIEW_W / 2) / VIEW_W * self.img_h

    def to_world(self, px: float, py: float) -> tuple[float, float]:
        return px / self.img_w * VIEW_LEN, py / self.img_h * VIEW_W - VIEW_W / 2

    # --- state -----------------------------------------------------------------------------
    def on_belt(self) -> list[Obj]:
        return [o for o in self.objs if o.outcome is None]

    def visible(self) -> list[Obj]:
        return [o for o in self.on_belt() if 0.0 <= o.x <= VIEW_LEN]

    @property
    def done(self) -> bool:
        return not self.on_belt()

    def advance(self, dt: float) -> None:
        """Move the belt by dt seconds; objects past the end of the view are 'passed'."""
        self.t += dt
        for o in self.on_belt():
            o.x += self.speed * dt
            if o.x > VIEW_LEN:
                o.outcome = "passed"
                self.events.append({"t": self.t, "oid": o.oid, "event": "passed"})

    def time_to_first_visible(self) -> float:
        """Seconds until the next object enters the view (0 if one is visible)."""
        xs = [o.x for o in self.on_belt()]
        if not xs or max(xs) >= 0.0:
            return 0.0
        return -max(xs) / self.speed

    # --- action units ------------------------------------------------------------------------
    def execute(self, d: Decision, t_obs: float, compensate: bool) -> dict:
        """Run one action unit for a decision made from the frame captured at t_obs."""
        if d.action == "ignore":
            return {"action": "ignore", "skipped": True}
        gx, gy = self.to_world(*d.point_px)
        if compensate:
            # The belt speed is known: estimate where the object is now, wait if it has not
            # reached the workspace yet, then aim at the interception point.
            x_now = gx + self.speed * (self.t - t_obs)
            arrive = x_now + self.speed * math.dist(self.arm, (WS_X0, gy)) / ARM_SPEED
            if arrive < WS_X0:
                self.advance((WS_X0 - arrive) / self.speed)
                x_now = gx + self.speed * (self.t - t_obs)
            gx = x_now
            for _ in range(4):  # fixed point of gx = x_now + v * reach(gx)
                gx = x_now + self.speed * math.dist(self.arm, (gx, gy)) / ARM_SPEED
        if not WS_X0 <= gx <= WS_X1:  # unreachable: the controller does not move
            return {"action": d.action, "skipped": True, "goal": (gx, gy)}
        reach = math.dist(self.arm, (gx, gy)) / ARM_SPEED
        self.advance(reach)
        self.arm = (gx, gy)
        cands = [o for o in self.on_belt() if math.dist((o.x, o.y), (gx, gy)) <= TOL]
        hit = min(cands, key=lambda o: math.dist((o.x, o.y), (gx, gy)), default=None)
        if d.action == "pick":
            self.advance(T_GRASP)
            if hit is not None and hit.outcome is None:
                hit.outcome = "picked"
            self.advance(T_PLACE)
            self.arm = HOME
        else:  # sweep
            if hit is not None and hit.outcome is None:
                hit.outcome = "swept"
            self.advance(T_SWEEP)
        ev = {"t": self.t, "action": d.action, "skipped": False, "goal": (gx, gy),
              "oid": hit.oid if hit else None, "reach_s": reach}
        self.events.append(ev)
        return ev

    # --- scoring -------------------------------------------------------------------------------
    def score(self) -> dict:
        want = {"pick": "picked", "sweep": "swept", "ignore": "passed"}
        ok = [o.outcome == want[o.target] for o in self.objs]
        return {
            "n": len(self.objs),
            "success": sum(ok) / len(ok),
            "missed": sum(o.target != "ignore" and o.outcome == "passed" for o in self.objs),
            "wrong": sum(o.outcome not in (None, "passed", want[o.target]) for o in self.objs),
        }

    # --- rendering ------------------------------------------------------------------------------
    def render(self) -> Image.Image:
        w, h = self.img_w, self.img_h
        img = Image.new("RGB", (w, h), (205, 205, 205))
        d = ImageDraw.Draw(img)
        _, y0 = self.to_px(0, -BELT_W / 2)
        _, y1 = self.to_px(0, BELT_W / 2)
        d.rectangle([0, y0, w, y1], fill=(62, 62, 62))
        phase = (self.t * self.speed) % 0.05  # belt slats move with the belt
        x = -0.05 + phase
        while x < VIEW_LEN:
            px, _ = self.to_px(x, 0)
            d.line([px, y0, px, y1], fill=(78, 78, 78), width=2)
            x += 0.05
        r = OBJ_HALF / VIEW_LEN * w
        for o in self.visible():
            cx, cy = self.to_px(o.x, o.y)
            box = [cx - r, cy - r, cx + r, cy + r]
            (d.rectangle if o.shape == "box" else d.ellipse)(box, fill=COLORS[o.color], outline=(0, 0, 0), width=2)
            if o.damaged:  # crack marks
                d.line([cx - r * 0.7, cy - r * 0.6, cx, cy + r * 0.1, cx + r * 0.5, cy - r * 0.2, cx + r * 0.8, cy + r * 0.6],
                       fill=(25, 25, 25), width=max(2, int(r * 0.12)))
        ax, ay = self.to_px(*self.arm)
        d.ellipse([ax - r * 0.6, ay - r * 0.6, ax + r * 0.6, ay + r * 0.6], outline=(250, 250, 250), width=3)
        return img


def oracle_decisions(env: ConveyorEnv) -> list[Decision]:
    """Perfect perception: ground-truth action and centre for every visible object."""
    return [Decision(o.target, env.to_px(o.x, o.y), o.name) for o in env.visible()]

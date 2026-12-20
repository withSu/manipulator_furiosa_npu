"""Inspection loop with action units for the mixed line (sim/mixed.py): camera trigger -> VLM action -> pick, sweep or
let pass. Same timing model as runtime/inspect_loop.run_episode in pipeline mode: every item is photographed once at
X_INSPECT, the answer arrives `latency` seconds of simulated time later (one request at a time, FIFO), and the arm
serves the most urgent pending action while the camera and the NPU keep working.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable

from runtime.mujoco_loop import reach_estimate, time_cap
from sim.anomaly import PRODUCT_PUSH_Z, X_INSPECT
from sim.config import BELT_TOP_Z, CAMERA_FPS, CONTROL_DT, OBJ_HALF, WS_X0, WS_X1

if TYPE_CHECKING:
    from sim.arm import PandaArm
    from sim.mixed import MixedConveyorSim

ACTIONS = ("pick", "sweep", "ignore")


def oracle_actions(sim: "MixedConveyorSim", oid: int, crop) -> tuple[str, dict]:
    """The rule's ground truth, no inference time."""
    return sim.objs[oid].target, {"latency_s": 0.0}


def grasp_z(h: float) -> float:
    """TCP height for a grasp around an item of height h: mid-height, fingertips >= 3 mm above the belt."""
    return BELT_TOP_Z + max(h / 2 + 0.005, 0.012)


@dataclass
class Decision:
    oid: int
    category: str
    t_cap: float
    x_cap: float
    y_cap: float
    action: str | None
    latency_s: float
    t_ready: float
    acted: bool = False
    skipped: str | None = None
    t_exec: float | None = None
    ok: bool | None = None
    info: dict | None = None


def run_episode(sim: "MixedConveyorSim", arm: "PandaArm", inspector, latency: Callable[[dict], float], *,
                compensate: bool = True, video=None) -> dict:
    decisions: dict[int, Decision] = {}
    npu_free = 0.0

    def inspect(oid: int) -> None:
        nonlocal npu_free
        t0 = time.perf_counter()
        crop, xy = sim.inspect_crop()
        t_pre = time.perf_counter() - t0
        x, y = xy if xy is not None else (float(sim.obj_pos(oid)[0]), float(sim.obj_pos(oid)[1]))
        action, info = inspector(sim, oid, crop)
        lat = latency(info)
        start = max(sim.time, npu_free)
        decisions[oid] = Decision(oid, sim.objs[oid].color, sim.time, x, y, action, lat, start + lat,
                                  info={k: info[k] for k in info if k not in ("latency_s", "raw")} | {"t_preprocess": t_pre})
        npu_free = start + lat
        if video is not None:
            video.on_inspect(sim, oid, crop, action, start + lat)

    def due() -> list[int]:
        return [o.oid for o in sim.on_belt() if o.oid not in decisions and sim.obj_pos(o.oid)[0] >= X_INSPECT]

    def on_tick() -> None:
        for oid in due():
            inspect(oid)
        if video is not None:
            video.tick(sim)

    arm.on_tick = on_tick

    def hold(dt: float) -> None:
        if dt > 0:
            getattr(arm, "idle", arm.hold)(dt)

    cap = time_cap(sim)
    sim.update_outcomes()
    t_prev = -1.0
    while not sim.done and sim.time <= cap:
        if sim.time <= t_prev:
            hold(1 / CAMERA_FPS)
        t_prev = sim.time
        for oid in due():
            inspect(oid)
        sim.update_outcomes()
        now = sim.time
        todo = []
        for d in decisions.values():
            if d.acted or d.skipped or d.action not in ("pick", "sweep") or d.t_ready > now \
                    or sim.objs[d.oid].outcome is not None:
                continue
            todo.append((d.x_cap + (sim.speed * (now - d.t_cap) if compensate else 0.0), d))
        if not todo:
            hold(1 / CAMERA_FPS)
            continue
        x_est, d = max(todo, key=lambda t: t[0])            # most urgent: furthest downstream
        t_arm = reach_estimate(arm, (max(x_est, WS_X0), d.y_cap))
        hit_x = x_est + (sim.speed * t_arm if compensate else 0.0)
        push_s = getattr(arm, "push_s", 0.0) if d.action == "sweep" else 0.0
        if hit_x > WS_X1 or hit_x + sim.speed * push_s > getattr(arm, "push_x_max", math.inf):
            d.skipped = "unreachable"
            continue
        if hit_x < WS_X0 - 1e-3 and compensate and sim.speed > 0:
            hold(min(max((WS_X0 - hit_x) / sim.speed, CONTROL_DT), 0.1))
            continue
        if video is not None:
            video.on_action(sim, d.oid, d.action)
        if d.action == "pick":
            res = arm.pick((x_est, d.y_cap), moving=compensate, grasp_z=grasp_z(sim.height(d.oid)))
            d.ok = bool(res["ok"])
        else:
            res = arm.sweep((x_est, d.y_cap), moving=compensate, push_z=PRODUCT_PUSH_Z,
                            half_y=max(OBJ_HALF, sim.half_y(d.oid)))
        d.acted, d.t_exec = True, float(res["t_total"])
        sim.update_outcomes()
    arm.on_tick = None

    conf = {f"{t}->{a}": 0 for t in ACTIONS for a in (*ACTIONS, "none")}
    for d in decisions.values():
        conf[f"{sim.objs[d.oid].target}->{d.action if d.action in ACTIONS else 'none'}"] += 1
    return {**sim.score(), "confusion": conf, "sim_time": sim.time, "timed_out": not sim.done,
            "calls": sum(d.info is not None for d in decisions.values()),
            "objects": [{**asdict(d), "outcome": sim.objs[d.oid].outcome, "target": sim.objs[d.oid].target,
                         "file": sim.samples[d.oid].file}
                        for d in sorted(decisions.values(), key=lambda d: d.oid)]}

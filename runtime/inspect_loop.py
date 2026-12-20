"""Inspection-line loop for the anomaly sim (sim/anomaly.py): camera trigger -> VLM verdict -> sweep defects.

Every potato is photographed once, when it crosses the inspection line X_INSPECT. The verdict comes back
`latency` seconds of simulated time later; the arm sweeps potatoes judged defective into the reject bin.

pipeline=True  : camera and NPU work while the arm moves (captures happen inside the arm's control ticks and
                 the NPU serves one request at a time, FIFO) -- a real inspection station.
pipeline=False : the agent loop of runtime/mujoco_loop.py: it only looks when the arm is idle and waits for
                 each answer; a potato that crossed the line while the arm was busy is captured only if it
                 is still inside the inspection field, otherwise it is never inspected (it passes).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable, Protocol

from PIL import Image

from runtime.loop import make_latency  # noqa: F401  re-exported for the bench
from runtime.mujoco_loop import reach_estimate, time_cap
from sim.anomaly import POTATO_PUSH_Z, X_INSPECT
from sim.config import CAM_DEMO, CAMERA_FPS, CONTROL_DT, WS_X0, WS_X1

if TYPE_CHECKING:
    from sim.anomaly import AnomalyConveyorSim
    from sim.arm import PandaArm

VIDEO_FPS = 4


class Inspector(Protocol):
    def __call__(self, sim: "AnomalyConveyorSim", oid: int, crop: Image.Image) -> tuple[bool | None, dict]: ...


def oracle_inspector(sim: "AnomalyConveyorSim", oid: int, crop: Image.Image) -> tuple[bool | None, dict]:
    """Perfect perception (E5-style): the ground truth, zero inference time of its own."""
    return sim.objs[oid].damaged, {"latency_s": 0.0}


@dataclass
class Verdict:
    oid: int
    truth: str
    t_cap: float
    x_cap: float
    y_cap: float
    defective: bool | None
    latency_s: float
    t_ready: float
    acted: bool = False
    skipped: str | None = None
    t_exec: float | None = None
    info: dict | None = None


class _Recorder:
    """Demo video in simulated time; the overlay's small image slot shows the last inspection crop."""

    def __init__(self, sim: "AnomalyConveyorSim", video, model_name: str) -> None:
        from sim.overlay import StepInfo, compose_frame

        self.sim, self.video, self.model = sim, video, model_name
        self.StepInfo, self.compose = StepInfo, compose_frame
        self.period = 1.0 / (getattr(video, "fps", None) or VIDEO_FPS)
        self.crop: Image.Image | None = None
        self.state: dict = {"action": None, "target_label": None, "t_preprocess": None, "t_infer": None, "t_exec": None}
        self._last = -math.inf

    def tick(self) -> None:
        if self.sim.time - self._last >= self.period - 1e-9:
            self.snap()

    def snap(self, repeat: int = 1) -> None:
        sc = self.sim.score()
        info = self.StepInfo(instruction=self.sim.instruction_text, **self.state, success=round(sc["success"] * sc["n"]),
                             total=sc["n"], sim_time=self.sim.time, belt_speed=self.sim.speed, model_name=self.model)
        frame = self.compose(self.sim.render(CAM_DEMO), self.crop, info)
        self._last = self.sim.time
        for _ in range(repeat):
            self.video.add(frame)


def run_episode(sim: "AnomalyConveyorSim", arm: "PandaArm", inspector: Inspector, latency: Callable[[dict], float], *,
                compensate: bool = True, pipeline: bool = True, video=None, model_name: str = "") -> dict:
    verdicts: dict[int, Verdict] = {}
    npu_free = 0.0
    rec = _Recorder(sim, video, model_name) if video is not None else None

    def inspect(oid: int) -> Verdict:
        nonlocal npu_free
        t0 = time.perf_counter()
        crop, xy = sim.inspect_crop()
        t_pre = time.perf_counter() - t0
        x, y = xy if xy is not None else (float(sim.obj_pos(oid)[0]), float(sim.obj_pos(oid)[1]))
        defective, info = inspector(sim, oid, crop)
        lat = latency(info)
        start = max(sim.time, npu_free) if pipeline else sim.time
        v = Verdict(oid, sim.objs[oid].shape, sim.time, x, y, defective, lat, start + lat,
                    info={k: info[k] for k in info if k not in ("latency_s", "raw")} | {"t_preprocess": t_pre})
        npu_free = v.t_ready
        verdicts[oid] = v
        if rec:
            rec.crop = crop
            rec.state.update(action=None, target_label="VLM 추론 중 · inference", t_preprocess=t_pre, t_infer=lat, t_exec=None)
            rec.snap()
        return v

    def due() -> list[int]:
        """Unresolved, uninspected potatoes that have reached the trigger line."""
        return [o.oid for o in sim.on_belt() if o.oid not in verdicts and sim.obj_pos(o.oid)[0] >= X_INSPECT]

    def on_tick() -> None:
        if pipeline:
            for oid in due():
                inspect(oid)
        if rec:
            rec.tick()

    arm.on_tick = on_tick

    def hold(dt: float) -> None:
        if dt > 0:
            getattr(arm, "idle", arm.hold)(dt)   # fast arm: drifts back to its rest pose while waiting

    cap = time_cap(sim)
    sim.update_outcomes()
    t_prev = -1.0
    while not sim.done and sim.time <= cap:
        if sim.time <= t_prev:                              # safety: every iteration must advance time
            hold(1 / CAMERA_FPS)
        t_prev = sim.time
        for oid in due():
            if pipeline or sim.in_inspection(oid):
                inspect(oid)
                if not pipeline:
                    hold(verdicts[oid].latency_s)     # serial: the loop waits for the answer
            else:
                verdicts[oid] = Verdict(oid, sim.objs[oid].shape, sim.time, math.nan, math.nan, None, 0.0, sim.time,
                                        skipped="not_inspected")   # it left the field while the arm was busy
        sim.update_outcomes()
        now = sim.time
        todo = []
        for v in verdicts.values():
            if v.acted or v.skipped or not v.defective or v.t_ready > now or sim.objs[v.oid].outcome is not None:
                continue
            x_est = v.x_cap + (sim.speed * (now - v.t_cap) if compensate else 0.0)
            todo.append((x_est, v))
        if not todo:
            hold(1 / CAMERA_FPS)
            continue
        x_est, v = max(todo, key=lambda t: t[0])           # most urgent: furthest downstream
        t_arm = reach_estimate(arm, (max(x_est, WS_X0), v.y_cap))
        hit_x = x_est + (sim.speed * t_arm if compensate else 0.0)
        if hit_x > WS_X1 or hit_x + sim.speed * getattr(arm, "push_s", 0.0) > getattr(arm, "push_x_max", math.inf):
            v.skipped = "unreachable"                       # it will leave the workspace before the arm arrives
                                                            # (fast arm: or before the push is over)
            continue
        if hit_x < WS_X0 - 1e-3 and compensate and sim.speed > 0:
            # wait in slices of 20-100 ms so captures keep happening; a slice shorter than one physics step
            # would not advance time at all and the loop would spin forever
            hold(min(max((WS_X0 - hit_x) / sim.speed, CONTROL_DT), 0.1))
            continue
        if rec:
            rec.state.update(action="sweep", target_label=f"#{v.oid} defective", t_exec=None)
        res = arm.sweep((x_est, v.y_cap), moving=compensate, push_z=POTATO_PUSH_Z)
        v.acted, v.t_exec = True, float(res["t_total"])
        sim.update_outcomes()
        if rec:
            rec.state["t_exec"] = v.t_exec
            rec.snap(repeat=max(1, round(1 / rec.period)))
    arm.on_tick = None

    cls = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "none": 0}
    for v in verdicts.values():
        if v.defective is None:
            cls["none"] += 1
        else:
            truth = sim.objs[v.oid].damaged
            cls[("t" if v.defective == truth else "f") + ("p" if v.defective else "n")] += 1
    return {**sim.score(), **cls, "sim_time": sim.time, "timed_out": not sim.done,
            "calls": sum(v.info is not None for v in verdicts.values()),
            "objects": [{**asdict(v), "outcome": sim.objs[v.oid].outcome, "target": sim.objs[v.oid].target}
                        for v in sorted(verdicts.values(), key=lambda v: v.oid)]}

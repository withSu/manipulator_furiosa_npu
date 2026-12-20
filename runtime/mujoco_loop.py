"""Agent loop on the MuJoCo conveyor (sim.scene.ConveyorSim + sim.arm.PandaArm); mirror of runtime/loop.py.

    observe (t_obs) -> policy -> arm.hold(latency) -> pick/sweep the most urgent target -> repeat

Simulated time only advances through the arm (hold / pick / sweep step the physics), so the belt keeps
moving while the VLM "thinks" and while the arm executes. The arm's measured t_reach / t_total replace
the 2.5D model's fixed 0.3 / 0.8 / 0.4 s action constants. Latency specs are those of runtime/loop.py
(`make_latency` is re-exported): measured | fixed:<s> | add:<s> | sample:<e1 jsonl>[@res].
"""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Callable, Protocol

from PIL import Image

from env.conveyor import Decision
from runtime.loop import make_latency  # noqa: F401  re-exported so the bench uses one latency factory
from sim.config import CAM_DEMO, CAM_TOP, CAMERA_FPS, GRASP_Z, HOVER_Z, OBJ_HALF, TCP_SPEED, WS_X0, WS_X1

if TYPE_CHECKING:
    from sim.arm import PandaArm
    from sim.overlay import VideoWriter
    from sim.scene import ConveyorSim, ObjInfo

MATCH_R = OBJ_HALF + 0.03  # m: a decision point is matched to the nearest unresolved object within this radius
IDLE_HOLD_MAX = 0.5        # s: longest single hold while the view is empty
# Preferred x for grasping. Probe 2026-10-21: cylinders picked at the upstream workspace edge (x = 0.25, arm
# stretched 0.2 m from its base) were dropped during the carry 6/6 times, at x >= 0.45 0/12; boxes never dropped.
PICK_X_PREF = 0.42
VIDEO_FPS = 4              # demo-video frame rate (sim seconds per frame = 1 / VIDEO_FPS)


class Policy(Protocol):
    def __call__(self, sim: "ConveyorSim", img: Image.Image) -> tuple[list[Decision], dict]: ...


def oracle_policy(sim: "ConveyorSim", img: Image.Image) -> tuple[list[Decision], dict]:
    """Perfect perception: ground-truth action and centre pixel for every visible object."""
    out = []
    for o in sim.visible():
        x, y = sim.obj_pos(o.oid)[:2]
        px, py = sim.world_to_pixel(float(x), float(y))
        out.append(Decision(o.target, (float(px), float(py)), o.name))
    return out, {"latency_s": 0.0}


def positions_xy(sim: "ConveyorSim") -> dict[int, tuple[float, float]]:
    """World xy of every unresolved object, keyed by oid (snapshot taken when a frame is captured)."""
    return {o.oid: tuple(float(v) for v in sim.obj_pos(o.oid)[:2]) for o in sim.on_belt()}


def match_decisions(sim: "ConveyorSim", decisions: list[Decision],
                    at_obs: dict[int, tuple[float, float]]) -> list[tuple[Decision, tuple[float, float], "ObjInfo | None"]]:
    """(decision, world xy at t_obs, nearest object within MATCH_R or None = spurious) per actionable decision.
    `at_obs` holds the object positions when the frame was captured: the belt has moved since, and an
    object may even have been resolved meanwhile (the caller skips those; they are not spurious)."""
    objs = {o.oid: o for o in sim.objs}
    out = []
    for d in decisions:
        if d.action == "ignore":
            continue
        wx, wy = (float(v) for v in sim.pixel_to_world(*d.point_px))
        best, best_dist = None, MATCH_R
        for oid, (ox, oy) in at_obs.items():
            dist = math.hypot(ox - wx, oy - wy)
            if dist <= best_dist:
                best, best_dist = objs[oid], dist
        out.append((d, (wx, wy), best))
    return out


def reach_estimate(arm: "PandaArm", xy: tuple[float, float]) -> float:
    """Lower bound on the arm's time to reach (xy, GRASP_Z): straight line to the hover point, then down,
    at TCP_SPEED. The real motion is slower (IK, two segments), so a wait based on this never lets the
    gripper arrive before the object does."""
    tcp = arm.tcp_pos()
    v, hover = getattr(arm, "speed", TCP_SPEED), getattr(arm, "hover_z", HOVER_Z)   # the arm's sweep profile
    return ((math.dist((float(tcp[0]), float(tcp[1]), float(tcp[2])), (xy[0], xy[1], hover)) + max(hover - GRASP_Z, 0.0)) / v
            + getattr(arm, "reach_overhead", 0.0))


def actionable(sim: "ConveyorSim", arm: "PandaArm", retries: int) -> list["ObjInfo"]:
    """Visible objects the arm could still act on: attempts left and not past the workspace by the time the
    gripper could get there. Used only to decide *when* to observe (a real cell would use a cheap presence
    sensor for this); what to do with an object always comes from the policy."""
    out = []
    for o in sim.visible():
        if o.attempts >= 1 + retries:
            continue
        x, y = (float(v) for v in sim.obj_pos(o.oid)[:2])
        if x + sim.speed * reach_estimate(arm, (max(x, WS_X0), y)) <= WS_X1:
            out.append(o)
    return out


def next_object_dt(sim: "ConveyorSim") -> float:
    """Seconds until the next unresolved object that is still upstream of the view enters it (inf if none)."""
    xs = [float(sim.obj_pos(o.oid)[0]) for o in sim.on_belt()]
    upstream = [x for x in xs if x < 0.0]
    if not upstream or sim.speed <= 0:
        return math.inf
    return -max(upstream) / sim.speed


def time_cap(sim: "ConveyorSim") -> float:
    """Sim time after which an episode is abandoned (every object should have passed long before)."""
    n, spacing = len(sim.objs), getattr(sim, "spacing", 0.25)
    if sim.speed <= 0:
        return 60.0 + 30.0 * n
    return (n * spacing + 1.5) / sim.speed + 60.0


def _py(v):
    """numpy scalar -> python scalar for JSON."""
    return v.item() if hasattr(v, "item") else v


class _Recorder:
    """Demo video via sim.overlay, running in simulated time: the arm's per-tick hook adds a frame every
    1/fps of sim time (covering waits, the VLM "thinking" hold and the arm's own motion), plus event
    frames at each observation, decision and completed action."""

    def __init__(self, sim: "ConveyorSim", arm: "PandaArm", video: "VideoWriter", policy: Policy) -> None:
        from sim.overlay import StepInfo, compose_frame  # lazy: only needed with --video

        self.sim, self.video = sim, video
        self.StepInfo, self.compose = StepInfo, compose_frame
        self.period = 1.0 / (getattr(video, "fps", None) or VIDEO_FPS)
        client = getattr(policy, "client", None)
        self.model = getattr(client, "model", None) or getattr(policy, "__name__", type(policy).__name__).replace("_policy", "")
        self.top: Image.Image | None = None
        self.state: dict = {"action": None, "target_label": None, "t_preprocess": None, "t_infer": None, "t_exec": None}
        self._last = -math.inf
        arm.on_tick = self._on_tick

    def _on_tick(self) -> None:
        if self.sim.time - self._last >= self.period - 1e-9:
            self.snap()

    def snap(self, repeat: int = 1) -> None:
        sc = self.sim.score()
        info = self.StepInfo(instruction=self.sim.instruction_text, **self.state,
                             success=round(sc["success"] * sc["n"]), total=sc["n"], sim_time=self.sim.time,
                             belt_speed=self.sim.speed, model_name=self.model)
        frame = self.compose(self.sim.render(CAM_DEMO), self.top, info)
        self._last = self.sim.time
        for _ in range(repeat):
            self.video.add(frame)

    def observe(self, top: Image.Image, t_pre: float) -> None:
        self.top = top
        self.state.update(action=None, target_label=None, t_preprocess=t_pre, t_infer=None, t_exec=None)
        self.snap()

    def thinking(self, t_infer: float) -> None:
        """Shown while the belt keeps moving during the (simulated) inference time."""
        self.state.update(action=None, target_label="VLM 추론 중 · inference", t_infer=t_infer)
        self.snap()

    def decide(self, action: str, label: str | None, t_infer: float) -> None:
        self.state.update(action=action, target_label=label, t_infer=t_infer)
        self.snap()

    def executed(self, t_exec: float | None) -> None:
        self.state["t_exec"] = t_exec
        self.snap(repeat=max(1, round(1 / self.period)))


def run_episode(sim: "ConveyorSim", arm: "PandaArm", policy: Policy, latency: Callable[[dict], float], *,
                compensate: bool, retries: int = 1, video: "VideoWriter | None" = None) -> dict:
    """Run until every object has an outcome (or the safety cap). One arm action per observation: the most
    urgent (largest x) matched decision whose object has been targeted fewer than 1 + retries times, i.e.
    the proposal's "one call per object, one retry on failure". The policy is only queried while some
    visible object is still actionable (see `actionable`).
    compensate=True: aim at the observed point advanced by speed * (now - t_obs), wait for objects that are
    still upstream of the workspace, and let the arm track the belt during the action (moving=True)."""
    rec = _Recorder(sim, arm, video, policy) if video is not None else None

    def hold(dt: float) -> None:
        if dt > 0:
            arm.hold(dt)

    cap = time_cap(sim)
    steps: list[dict] = []
    n_actions = 0
    sim.update_outcomes()
    while not sim.done and sim.time <= cap:
        cands = {o.oid for o in actionable(sim, arm, retries)}
        if not cands:
            # Nothing the arm could still act on (view empty, or only objects already attempted / about to
            # leave the workspace): wait for the next object instead of querying the policy every frame.
            hold(min(max(next_object_dt(sim), 0.0) + 1 / CAMERA_FPS, IDLE_HOLD_MAX))
            sim.update_outcomes()
            continue
        t_obs = sim.time
        at_obs = positions_xy(sim)
        t0 = time.perf_counter()
        img = sim.render(CAM_TOP)
        t_pre = time.perf_counter() - t0
        if rec:
            rec.observe(img, t_pre)
        decisions, info = policy(sim, img)
        lat = latency(info)
        if rec:
            rec.thinking(lat)
        hold(lat)  # the belt keeps moving while the VLM thinks
        sim.update_outcomes()

        matched = match_decisions(sim, decisions, at_obs)
        todo = sorted((m for m in matched if m[2] is not None and m[2].oid in cands and m[2].outcome is None),
                      key=lambda m: -m[1][0])
        step = {"t_obs": t_obs, "latency_s": lat, "n_dec": len(decisions), "spurious": sum(m[2] is None for m in matched),
                "acted": 0, "action": None, "oid": None, "t_reach": None, "t_total": None, "ok": None, "skipped": None,
                **{k: v for k, v in info.items() if k != "latency_s"}}
        if rec:
            rec.decide(todo[0][0].action if todo else "ignore", todo[0][0].label if todo else None, lat)
        # Objects the policy was asked about but left alone (ignore, or no decision pointing at them) have
        # used one of their 1 + retries queries, so they are not re-queried every frame; objects with a
        # pending pick/sweep that is not executed this round are not charged and come up again.
        actionable_oids = {m[2].oid for m in todo}
        for o in sim.objs:
            if o.oid in cands and o.oid not in actionable_oids:
                o.attempts += 1
        if todo:
            d, (gx, gy), obj = todo[0]
            hit_x = gx  # where the gripper is expected to meet the object
            if compensate:
                # The belt speed is known: estimate where the object is now and, if it is still upstream, wait
                # so that it reaches the aim point just as the arm can get there (2.5D execute() logic). Picks
                # aim at PICK_X_PREF when the object can still be caught there, otherwise at the earliest point.
                gx += sim.speed * (sim.time - t_obs)
                x_aim = WS_X0
                if d.action == "pick" and gx + sim.speed * reach_estimate(arm, (PICK_X_PREF, gy)) <= PICK_X_PREF:
                    x_aim = PICK_X_PREF
                t_arm = reach_estimate(arm, (x_aim, gy))
                if sim.speed > 0:
                    wait = (x_aim - gx) / sim.speed - t_arm
                    if wait > 0:
                        hold(wait)
                        gx = todo[0][1][0] + sim.speed * (sim.time - t_obs)
                hit_x = gx + sim.speed * t_arm
            step.update(action=d.action, oid=obj.oid, goal=[gx, gy], hit_x=hit_x, n_cands=len(cands))
            if WS_X0 - 1e-6 <= hit_x <= WS_X1:
                obj.attempts += 1
                res = arm.pick((gx, gy), moving=compensate) if d.action == "pick" else arm.sweep((gx, gy), moving=compensate)
                sim.update_outcomes()
                n_actions += 1
                step.update(acted=1, t_reach=_py(res.get("t_reach")), t_total=_py(res.get("t_total")),
                            ok=_py(res.get("ok")), outcome=obj.outcome)
                if rec:
                    rec.executed(step["t_total"])
            else:
                step["skipped"] = "unreachable"  # outside [WS_X0, WS_X1]: the controller does not move
        if not step["acted"]:
            hold(1 / CAMERA_FPS)  # nothing executed: wait for the next camera frame
        sim.update_outcomes()
        steps.append(step)
    return {**sim.score(), "steps": len(steps), "calls": len(steps), "actions": n_actions,
            "sim_time": sim.time, "timed_out": not sim.done, "step_log": steps}


if __name__ == "__main__":
    # Self-test on the kinematic stand-in (bench/_mock_sim.py): oracle decisions + fixed latency.
    from bench._mock_sim import MockConveyorSim, MockPandaArm

    results = {}
    for speed, comp, lat in ((0.05, True, 0.5), (0.2, True, 0.5), (0.2, False, 0.5), (0.1, True, 0.0)):
        sim = MockConveyorSim(speed=speed, seed=0)
        res = run_episode(sim, MockPandaArm(sim), oracle_policy, make_latency(f"fixed:{lat}"), compensate=comp, retries=1)
        log = res.pop("step_log")
        tt = [s["t_total"] for s in log if s["acted"]]
        results[(speed, comp, lat)] = res
        print(f"v={speed} comp={comp} lat={lat}: {res}  t_total mean={sum(tt) / max(len(tt), 1):.2f}s")
    assert all(not r["timed_out"] for r in results.values()), "episode hit the safety cap"
    assert results[(0.05, True, 0.5)]["success"] == 1.0, "slow belt + compensation must sort everything"
    assert results[(0.2, True, 0.5)]["success"] >= results[(0.2, False, 0.5)]["success"], "compensation must not hurt"
    print("OK")

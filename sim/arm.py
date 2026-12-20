"""Franka Panda controller for the MuJoCo conveyor scene.

The arm is driven through its 7 joint position servos. Every CONTROL_DT tick: solve differential IK
(mink, daqp) for the current TCP target, integrate the *commanded* configuration, write its joint values to
data.ctrl and advance the physics by one tick, so the belt and the objects keep moving while the arm moves.
The commanded TCP displacement per tick is limited to TCP_SPEED * CONTROL_DT. The servos are a heavily
over-damped PD (kp 4500 / kv 450 -> 0.1 s lag), so the reference leads a moving target by that lag and
gravity is compensated through data.qfrc_applied, as the real Panda does internally. The menagerie gripper
actuator is scaled up GRIP_FORCE_SCALE times (stock: ~1.2 N per finger on a 5 cm object, which slips), and the
contact model is switched to the elliptic friction cone with impratio 3 (in the direction of MuJoCo's grasping
advice; with the default pyramidal cone a gripped cylinder creeps sideways and is squeezed out at lift-off, while
impratio 10 makes a pushed cube tip over instead of sliding off the belt).

Self-test: `python -m sim.arm` (needs sim.scene.ConveyorSim).
"""
from __future__ import annotations

import math
from typing import Callable, Protocol

import mink
import mujoco
import numpy as np

from sim.config import (ARM_ACTS, ARM_JOINTS, BELT_HALF_W, BELT_TOP_Z, BIN_HALF, BIN_POS, BIN_DROP_Z, CONTROL_DT,
                        FINGER_JOINTS, GRASP_Z, GRIPPER_ACT, HOME_TCP, HOVER_Z, OBJ_HALF, OBJ_PREFIX,
                        PANDA_PREFIX, SWEEP_PUSH, SWEEP_Z, TCP_SITE, TCP_SPEED)

R_DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)   # tool pointing down, fingers across the belt
SWEEP_Y_MAX = BELT_HALF_W + 0.03     # farthest TCP y reachable at SWEEP_Z with the tool down (push end is clamped)
GRIP_SETTLE = 0.3                    # s to let the fingers close on the object before lifting
CARRY_SPEED = 0.3                    # TCP speed limit while carrying an object to the bin (m/s)
# 4x stock (~5 N per finger). Probe 2026-10-21: with 8x or more, cylinders are squeezed out between the flat pads
# during the carry (1-5 of 9 picks succeed); 4x + CARRY_SPEED 0.3 held 9/9 and still sweeps a cube at 0.2 m/s.
GRIP_FORCE_SCALE = 4.0               # x stock actuator8 gain (stock ~1.2 N per finger slips; real hand: up to 70 N)
GRASP_IMPRATIO = 3.0                 # opt.impratio with the elliptic cone: holds a cylinder, pushed boxes still slide (10 tips them)
VIA_TOL = 0.02                       # convergence tolerance for fly-through waypoints (hover, lift, over bin)
PUSH_Z = SWEEP_Z - 0.01              # push 1 cm below SWEEP_Z (fingertips 6 mm above the belt): the contact resultant
                                     # stays below the cube's centre, so it slides/rolls off instead of tipping back
STALL_WINDOW, STALL_EPS = 0.2, 5e-4  # _goto gives up when the commanded TCP moves < 0.5 mm in 0.2 s (unreachable)
FINGER_BODIES = (PANDA_PREFIX + "left_finger", PANDA_PREFIX + "right_finger")
# Fast sweep profile (PandaArm(fast=True), 2026-10-30): the standard sweep returns to HOME_TCP 30 cm above the belt
# at 0.5 m/s and converges to 4 mm at every waypoint (~4 s per item, the closed loop's bottleneck). The fast profile
# waits low beside the belt and does not return there between sweeps (idle() drifts back), moves at 1.5 m/s (the
# real Panda allows 1.7 m/s at the TCP) within the Panda's joint speed limits, pushes at 0.5 m/s across the belt on
# top of the belt speed, and uses 1 cm waypoints: ~1.7-2.0 s per sweep. Tried and dropped: a 0.8 m/s push and
# velocity feed-forward on the servo reference (the hand then led the item by ~5 cm and rode over it).
FAST_SPEED = 1.5
FAST_PUSH_SPEED = 0.5
FAST_HOVER_Z = BELT_TOP_Z + 0.07                       # clears the 2-5 cm food items on the belt
READY_TCP = (0.47, -BELT_HALF_W - 0.06, FAST_HOVER_Z)  # rest pose beside the belt, mid-workspace
FAST_TOL = 0.01
PANDA_QD_MAX = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)   # rad/s, Franka datasheet
# Reach planning for the fast profile (runtime/inspect_loop): measured approach+descent = 0.27 s + 0.64 s/m, i.e.
# the straight-line estimate at FAST_SPEED + 0.14 s (median) / 0.41 s (p90); and the push must end within reach
# (x <= 0.80 m with the base at x = 0.45, y = -0.55), not merely start inside the workspace.
FAST_REACH_OVERHEAD = 0.35
FAST_PUSH_X_MAX = 0.80
FAST_CARRY_SPEED = 0.3                 # fast profile carry speed: as CARRY_SPEED (0.6 dropped 8 of 9 cookies and peaches)
FAST_RELEASE_Z = 0.10                  # fast profile: TCP height above the bin floor when letting go

Target = Callable[[], np.ndarray]    # TCP position target evaluated at every tick (moving targets)


class ConveyorSimLike(Protocol):
    model: mujoco.MjModel
    data: mujoco.MjData
    speed: float
    @property
    def time(self) -> float: ...
    def step(self, dt: float) -> None: ...


class PandaArm:
    def __init__(self, sim: ConveyorSimLike, fast: bool = False) -> None:
        self.sim = sim
        self.fast = fast   # sweep profile; pick() and home() are the same in both
        self.speed, self.hover_z = (FAST_SPEED, FAST_HOVER_Z) if fast else (TCP_SPEED, HOVER_Z)
        self.reach_overhead = FAST_REACH_OVERHEAD if fast else 0.0       # used by runtime.mujoco_loop.reach_estimate
        self.push_s = SWEEP_PUSH / FAST_PUSH_SPEED if fast else 0.0       # push duration, for the reach check
        self.push_x_max = FAST_PUSH_X_MAX if fast else math.inf
        m, d = sim.model, sim.data
        self.conf = mink.Configuration(m)
        self.conf.update(d.qpos)
        self.task = mink.FrameTask(TCP_SITE, "site", position_cost=1.0, orientation_cost=0.5)
        self.posture = mink.PostureTask(m, cost=1e-2)
        self.posture.set_target_from_configuration(self.conf)
        self.limits = [mink.ConfigurationLimit(m)]
        if fast:
            self.limits.append(mink.VelocityLimit(m, dict(zip(ARM_JOINTS, PANDA_QD_MAX))))
        self._tcp = m.site(TCP_SITE).id
        self._arm_acts = np.array([m.actuator(n).id for n in ARM_ACTS])
        self._arm_qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self._arm_dofs = np.array([m.joint(n).dofadr[0] for n in ARM_JOINTS])
        self._finger_qadr = np.array([m.joint(n).qposadr[0] for n in FINGER_JOINTS])
        self._grip_act = m.actuator(GRIPPER_ACT).id
        m.actuator_gainprm[self._grip_act, 0] *= GRIP_FORCE_SCALE     # ctrl 255 still maps to 0.04 m (open)
        m.actuator_biasprm[self._grip_act, 1:3] *= GRIP_FORCE_SCALE
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC                   # grasp-friendly contact model (see module doc)
        m.opt.impratio = max(float(m.opt.impratio), GRASP_IMPRATIO)
        self.on_tick: Callable[[], None] | None = None                # called after every CONTROL_DT step (video)
        kp, kv = -m.actuator_biasprm[self._arm_acts[0], 1], -m.actuator_biasprm[self._arm_acts[0], 2]
        self._servo_lag = kv / kp if kp > 0 else 0.0
        self._finger_geoms = [{g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == b} for b in FINGER_BODIES]
        self._obj_geoms = {g for g in range(m.ngeom) if _is_object_body(m.body(m.geom_bodyid[g]).name)}

    # --- state -----------------------------------------------------------------------------------
    def tcp_pos(self) -> np.ndarray:
        return self.sim.data.site_xpos[self._tcp].copy()

    def _cmd_tcp(self) -> np.ndarray:
        return self.conf.get_transform_frame_to_world(TCP_SITE, "site").translation()

    def is_grasping(self) -> bool:
        q = self.sim.data.qpos[self._finger_qadr]
        if not np.all((q > 0.005) & (q < 0.035)):
            return False
        touched = [False, False]
        d = self.sim.data
        for c in d.contact[: d.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            if pair & self._obj_geoms:
                for i in range(2):
                    touched[i] |= bool(pair & self._finger_geoms[i])
        return touched[0] and touched[1]

    # --- low-level motion ------------------------------------------------------------------------
    def _tick(self, target: np.ndarray, vel: np.ndarray | None = None, speed: float = TCP_SPEED) -> None:
        """One control period: IK towards `target` (speed-limited), servo command, physics step.

        With `vel` (target riding on the belt) the reference leads by the servo lag and the belt-following part
        of the step is always granted; only the leftover speed budget is spent closing the distance."""
        cur = self._cmd_tcp()
        if vel is None:
            step = _clip(target - cur, speed * CONTROL_DT)
        else:
            along = vel * CONTROL_DT
            budget = math.sqrt(max(speed ** 2 - float(vel @ vel), 0.0)) * CONTROL_DT
            step = along + _clip(target + vel * self._servo_lag - cur - along, budget)
        self.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R_DOWN), cur + step))
        v = mink.solve_ik(self.conf, [self.task, self.posture], CONTROL_DT, "daqp", damping=1e-3, limits=self.limits)
        self.conf.integrate_inplace(v, CONTROL_DT)
        d = self.sim.data
        d.ctrl[self._arm_acts] = self.conf.q[self._arm_qadr]
        d.qfrc_applied[self._arm_dofs] = d.qfrc_bias[self._arm_dofs]   # gravity compensation
        self.sim.step(CONTROL_DT)
        if self.on_tick is not None:
            self.on_tick()

    def _goto(self, target: Target, vel: np.ndarray | None, timeout: float, tol: float,
              speed: float = TCP_SPEED) -> bool:
        """Tick towards the (possibly moving) target until the TCP is within tol; False on timeout or stall."""
        t0 = stall_t = self.sim.time
        stall_ref = self._cmd_tcp()
        while self.sim.time - t0 < timeout - 1e-9:
            tgt = target()
            self._tick(tgt, vel, speed)
            if np.linalg.norm(self.tcp_pos() - tgt) <= tol:
                return True
            if self.sim.time - stall_t >= STALL_WINDOW:
                cmd = self._cmd_tcp()
                if np.linalg.norm(cmd - stall_ref) < STALL_EPS:
                    return False
                stall_ref, stall_t = cmd, self.sim.time
        return False

    def _track(self, target: Target, vel: np.ndarray | None, duration: float) -> None:
        """Keep following `target` for `duration` seconds (used while the gripper closes)."""
        t0 = self.sim.time
        while self.sim.time - t0 < duration - 1e-9:
            self._tick(target(), vel)

    def _belt_target(self, xy, z: float, moving: bool) -> tuple[Target, np.ndarray]:
        """Target that rides with the belt: xy is the object position at call time."""
        x0, y0 = float(xy[0]), float(xy[1])
        t0 = self.sim.time
        vx = self.sim.speed if moving else 0.0
        vel = np.array([vx, 0.0, 0.0])
        return (lambda: np.array([x0 + vx * (self.sim.time - t0), y0, z])), vel

    # --- public primitives -----------------------------------------------------------------------
    def move_to(self, xyz, *, timeout: float = 4.0, tol: float = 0.004, speed: float = TCP_SPEED) -> bool:
        goal = np.asarray(xyz, float)
        return self._goto(lambda: goal, None, timeout, tol, speed)

    def gripper(self, open_: bool, settle: float = 0.3) -> None:
        self.sim.data.ctrl[self._grip_act] = 255 if open_ else 0
        self.hold(settle)

    def home(self) -> None:
        self.move_to(HOME_TCP)

    def hold(self, dt: float) -> None:
        """Keep the current ctrl and let the world run for dt seconds."""
        n, rem = divmod(dt, CONTROL_DT)
        for _ in range(int(n) + (rem > 1e-9)):
            self.sim.step(min(CONTROL_DT, dt))
            dt -= CONTROL_DT
            if self.on_tick is not None:
                self.on_tick()

    # --- action units ----------------------------------------------------------------------------
    def pick(self, xy, *, moving: bool = True, grasp_z: float | None = None) -> dict:
        """Hover -> descend -> close -> lift -> carry to the bin -> open -> home. xy = object position now.
        grasp_z: TCP height at the grasp (default: the 5 cm cubes'); flat scanned items need it lower. Fast profile:
        moves at its own speed, carries at FAST_CARRY_SPEED and does not return home (idle() drifts back)."""
        t0 = self.sim.time
        d = self.sim.data
        v = self.speed
        d.ctrl[self._grip_act] = 255                       # fingers open while approaching
        hover, vel = self._belt_target(xy, HOVER_Z, moving)
        grasp, _ = self._belt_target(xy, GRASP_Z if grasp_z is None else grasp_z, moving)
        self._goto(hover, vel, 4.0, VIA_TOL, v)
        self._goto(grasp, vel, 2.0, 0.004, min(v, TCP_SPEED))
        t_reach = self.sim.time - t0
        d.ctrl[self._grip_act] = 0
        self._track(grasp, vel, GRIP_SETTLE)               # close while riding with the object
        self._goto(hover, vel, 2.0, VIA_TOL, min(v, TCP_SPEED))   # lift
        ok = self.is_grasping()
        released = False
        if ok:
            # carry slower: at TCP_SPEED a gripped cylinder is squeezed out between the flat pads
            self.move_to((BIN_POS[0], BIN_POS[1], BIN_DROP_Z), tol=VIA_TOL / 2,
                         speed=FAST_CARRY_SPEED if self.fast else CARRY_SPEED)
            if self.fast:   # lower into the bin first: dropped from BIN_DROP_Z a 1 cm dowel fell through the bin floor
                self.move_to((BIN_POS[0], BIN_POS[1], BIN_POS[2] + FAST_RELEASE_Z), tol=VIA_TOL / 2, speed=FAST_CARRY_SPEED)
            p = self.tcp_pos()
            over_bin = abs(p[0] - BIN_POS[0]) <= BIN_HALF[0] and abs(p[1] - BIN_POS[1]) <= BIN_HALF[1]
            released = self.is_grasping() and over_bin
            self.gripper(True, settle=0.15 if self.fast else 0.3)
            if self.fast:   # back out above the walls before idle() heads for READY_TCP
                self.move_to((BIN_POS[0], BIN_POS[1], BIN_DROP_Z), tol=VIA_TOL, speed=self.speed)
        if not self.fast:
            self.home()
        return {"ok": ok, "t_reach": t_reach, "t_total": self.sim.time - t0, "released_over_bin": released}

    def sweep(self, xy, *, moving: bool = True, push_z: float = PUSH_Z, half_y: float = OBJ_HALF) -> dict:
        """Approach from the robot side -> descend -> push across the belt -> lift -> home (fast profile: no return).
        push_z: TCP height during the push. Lower objects need it lower (potatoes: PUSH_Z - 0.006, see
        sim/anomaly.py), otherwise the fingers ride over the top edge. half_y: the item's half-width across the belt
        (wide items, e.g. a tire, need the fingers to come down further out)."""
        t0 = self.sim.time
        d = self.sim.data
        v, tol = self.speed, FAST_TOL if self.fast else 0.004
        d.ctrl[self._grip_act] = 0                         # closed fingers form the pusher
        y_start = float(xy[1]) - half_y - 0.04
        y_end = min(float(xy[1]) + SWEEP_PUSH, SWEEP_Y_MAX)
        # fast: the arm may come from the far side (no return trip), so stop 2 cm further on the robot side, at 1 cm
        # tolerance, and descend diagonally: an early descent would land the fingers on the item and ride over it
        y_app = y_start - 0.02 if self.fast else y_start
        approach, vel = self._belt_target((xy[0], y_app), self.hover_z, moving)
        contact, _ = self._belt_target((xy[0], y_start), push_z, moving)
        push, _ = self._belt_target((xy[0], y_end), push_z, moving)
        self._goto(approach, vel, 4.0, tol if self.fast else VIA_TOL, v)
        self._goto(contact, vel, 2.0, tol, v)
        t_reach = self.sim.time - t0
        # _tick spends the belt-following part first and only the rest closes the distance, so the fast profile gives
        # the push its own 0.5 m/s across the belt on top of the belt speed (the standard one stalls at >= 0.5 m/s)
        vp = math.hypot(FAST_PUSH_SPEED, float(vel @ vel) ** 0.5) if self.fast else v
        self._goto(push, vel, (y_end - y_start) / (FAST_PUSH_SPEED if self.fast else v) + (0.5 if self.fast else 1.0),
                   tol, vp)
        p = self._cmd_tcp()                                # lift straight up from where the IK actually got to
        self.move_to((p[0], p[1], self.hover_z), timeout=2.0, tol=VIA_TOL, speed=v)
        if not self.fast:   # fast: no return trip; the next sweep starts from here, idle() drifts back to READY_TCP
            d.ctrl[self._grip_act] = 255                   # re-open on the way home
            self.home()
        return {"t_reach": t_reach, "t_total": self.sim.time - t0}

    def idle(self, dt: float) -> None:
        """Wait dt seconds between actions: the fast profile heads back to READY_TCP meanwhile (an interrupted
        return costs nothing), the standard one holds still at HOME_TCP."""
        if not self.fast:
            self.hold(dt)
            return
        goal = np.asarray(READY_TCP, float)
        t0 = self.sim.time
        while self.sim.time - t0 < dt - 1e-9:
            self._tick(goal, None, self.speed)


def _clip(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v * (max_norm / n) if n > max_norm else v


def _is_object_body(name: str) -> bool:
    return name.startswith(OBJ_PREFIX) and name[len(OBJ_PREFIX):].isdigit()


# --- self-test -----------------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path

    from sim.config import BELT_TOP_Z, CAM_DEMO
    from sim.scene import ConveyorSim

    def _make(speed: float, xy, shape: str = "box"):
        """One-object scene whose object has the wanted shape, placed at xy on the belt."""
        seed = next(s for s in range(50) if ConveyorSim(speed=speed, n_objects=1, seed=s).objs[0].shape == shape)
        sim = ConveyorSim(speed=speed, n_objects=1, seed=seed)
        sim.place_object(0, *xy)
        return sim, f"ConveyorSim seed={seed} {sim.objs[0].label}"

    def _in_bin(p) -> bool:
        return (abs(p[0] - BIN_POS[0]) <= BIN_HALF[0] and abs(p[1] - BIN_POS[1]) <= BIN_HALF[1]
                and p[2] < BIN_HALF[2] * 2 + 0.02)

    def _off_belt(p) -> bool:
        return abs(p[1]) > BELT_HALF_W + OBJ_HALF or p[2] < BELT_TOP_Z - 0.05

    def _grip_force(sim, arm) -> float:
        """Sum of finger-object contact normal forces (N)."""
        m, d, f, total = sim.model, sim.data, np.zeros(6), 0.0
        fingers = arm._finger_geoms[0] | arm._finger_geoms[1]
        for i in range(d.ncon):
            pair = {int(d.contact[i].geom1), int(d.contact[i].geom2)}
            if pair & arm._obj_geoms and pair & fingers:
                mujoco.mj_contactForce(m, d, i, f)
                total += f[0]
        return total

    class _Probe:
        """on_tick hook: records the peak grip force and saves one demo frame of the lifted grasp / the push."""

        def __init__(self, sim, arm, name: str | None) -> None:
            self.sim, self.arm, self.name, self.fmax, self.saved = sim, arm, name, 0.0, False

        def __call__(self) -> None:
            self.fmax = max(self.fmax, _grip_force(self.sim, self.arm))
            if self.name and not self.saved:
                z = self.arm.tcp_pos()[2]
                lifted = self.arm.is_grasping() and z > HOVER_Z - 0.02
                pushing = self.name.startswith("sweep") and z < SWEEP_Z + 0.01 and self.sim.obj_pos(0)[1] > 0.06
                if lifted or pushing:
                    try:
                        Path("results").mkdir(exist_ok=True)
                        self.sim.render(CAM_DEMO, 960, 540).save(f"results/sim_arm_{self.name}.png")
                    except Exception as e:  # rendering is optional here
                        print(f"  (render skipped: {e})")
                    self.saved = True

    def run_pick(speed: float, moving: bool, shape: str = "box", snap: str | None = None) -> tuple[bool, str]:
        x0 = 0.45 if speed == 0 else 0.30                 # moving objects start upstream, still in reach when grasped
        sim, kind = _make(speed, (x0, 0.0), shape)
        arm = PandaArm(sim)
        arm.home()                                        # as in the loop: the arm waits at HOME_TCP ...
        sim.place_object(0, x0, 0.0)                      # ... and the object enters the workspace afterwards
        probe = arm.on_tick = _Probe(sim, arm, snap)
        wall = time.perf_counter()
        res = arm.pick(sim.obj_pos(0)[:2], moving=moving)
        wall = time.perf_counter() - wall
        p = sim.obj_pos(0)
        ok = bool(res["ok"] and res["released_over_bin"] and _in_bin(p))
        line = (f"pick  v={speed:.2f} track={str(moving):5s} {kind:34s} ok={ok!s:5s} grasp={res['ok']!s:5s} "
                f"in_bin={_in_bin(p)!s:5s} t_reach={res['t_reach']:.2f}s t_total={res['t_total']:.2f}s "
                f"grip_max={probe.fmax:4.1f}N obj_end={np.round(p, 3)} wall={wall:.1f}s")
        return ok, line

    def run_sweep(speed: float, moving: bool, snap: str | None = None) -> tuple[bool, str]:
        x0 = 0.45 if speed == 0 else 0.30
        sim, kind = _make(speed, (x0, 0.0))
        arm = PandaArm(sim)
        arm.home()
        sim.place_object(0, x0, 0.0)
        arm.on_tick = _Probe(sim, arm, snap)
        wall = time.perf_counter()
        res = arm.sweep(sim.obj_pos(0)[:2], moving=moving)
        wall = time.perf_counter() - wall
        sim.step(1.0)                                     # let it fall
        p = sim.obj_pos(0)
        ok = bool(_off_belt(p) and p[1] > 0)
        line = (f"sweep v={speed:.2f} track={str(moving):5s} {kind:34s} ok={ok!s:5s} "
                f"t_reach={res['t_reach']:.2f}s t_total={res['t_total']:.2f}s obj_end={np.round(p, 3)} wall={wall:.1f}s")
        return ok, line

    failures: list[str] = []
    print("== required: pick / sweep at speed 0 and 0.1 (tracking) ==")
    for speed, moving in ((0.0, False), (0.1, True)):
        ok, line = run_pick(speed, moving, snap=f"pick_v{speed:g}")
        print(line)
        if not ok:
            failures.append(f"pick v={speed}")
        ok, line = run_sweep(speed, moving, snap=f"sweep_v{speed:g}")
        print(line)
        if not ok:
            failures.append(f"sweep v={speed}")
    print("== informative: no tracking at 0.1, faster belts, cylinder ==")
    for speed, moving, shape in ((0.1, False, "box"), (0.2, True, "box"), (0.25, True, "box"),
                                 (0.0, False, "cylinder"), (0.1, True, "cylinder")):
        print(run_pick(speed, moving, shape)[1])
    for speed in (0.2, 0.25):
        print(run_sweep(speed, True)[1])
    print("SELFTEST", "PASS" if not failures else f"FAIL: {failures}")
    sys.exit(1 if failures else 0)

"""Agent loop with explicit simulated time (E3/E5).

    observe (t_obs) -> policy -> advance(latency) -> execute action units -> repeat

`latency` decides how much simulated time the inference takes:
  measured     : the policy's own wall-clock latency (real NPU / CPU call)
  fixed:<s>    : constant injected latency (E5); the policy's own time is ignored
  add:<s>      : measured + constant
  sample:<path>[@<res>]: draw from the e2e_s values of an E1 JSONL file (e.g. CPU results), optionally only
                 rows at one resolution, with a fixed seed
"""
from __future__ import annotations

import json
import random
from typing import Callable, Protocol

from PIL import Image

from env.conveyor import ConveyorEnv, Decision, oracle_decisions

FRAME_DT = 1 / 30  # camera frame period: minimum time between two observations


class Policy(Protocol):
    def __call__(self, env: ConveyorEnv, img: Image.Image) -> tuple[list[Decision], dict]: ...


def oracle_policy(env: ConveyorEnv, img: Image.Image) -> tuple[list[Decision], dict]:
    return oracle_decisions(env), {"latency_s": 0.0}


def make_latency(spec: str, seed: int = 0) -> Callable[[dict], float]:
    kind, _, arg = spec.partition(":")
    if kind == "measured":
        return lambda info: info["latency_s"]
    if kind == "fixed":
        return lambda info: float(arg)
    if kind == "add":
        return lambda info: info["latency_s"] + float(arg)
    if kind == "sample":  # sample:<path>[@<res>] -- optionally only rows measured at that resolution
        path, _, res = arg.partition("@")
        rows = [json.loads(line) for line in open(path)]
        values = [r["e2e_s"] for r in rows if not res or r.get("res") == int(res)]
        rng = random.Random(seed)
        return lambda info: rng.choice(values)
    raise ValueError(spec)


def run_episode(env: ConveyorEnv, policy: Policy, latency: Callable[[dict], float], *,
                compensate: bool, act_on: str = "all") -> dict:
    """act_on='all': execute every actionable decision from one frame (most urgent first);
    act_on='first': execute only the most urgent one, then observe again.
    Terminates because every step advances simulated time and objects leave the view."""
    steps = []
    while not env.done:
        wait = env.time_to_first_visible()
        if wait > 0:  # empty view: nothing to decide on yet
            env.advance(wait + 1e-3)
        t_obs = env.t
        img = env.render()
        decisions, info = policy(env, img)
        lat = latency(info)
        env.advance(lat)
        todo = sorted((d for d in decisions if d.action != "ignore"), key=lambda d: -d.point_px[0])
        if act_on == "first":
            todo = todo[:1]
        acted = [env.execute(d, t_obs, compensate) for d in todo]
        n_acted = sum(not a.get("skipped") for a in acted)
        if n_acted == 0:
            env.advance(FRAME_DT)  # nothing executed: wait for the next camera frame
        steps.append({"t_obs": t_obs, "latency_s": lat, "n_dec": len(decisions), "acted": n_acted,
                      **{k: v for k, v in info.items() if k != "latency_s"}})
    return {**env.score(), "steps": len(steps), "sim_time": env.t, "step_log": steps}

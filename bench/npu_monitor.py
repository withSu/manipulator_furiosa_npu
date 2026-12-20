"""Background sampler for RNGD power, PE utilization and DRAM usage (furiosa-smi Python API).

    with NpuMonitor("results/x_npu.jsonl") as mon:
        ...
    stats = mon.window(t0, t1)   # mean power / util over a perf_counter window
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import furiosa_smi_py as smi


def _v(x):
    return x() if callable(x) else x


class NpuMonitor:
    def __init__(self, path: str | Path, interval: float = 0.1, device_ids: list[int] | None = None):
        self.device_ids = device_ids
        self.path = Path(path)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _sample(devs, obs) -> dict:
        npus = []
        for d in devs:
            util = [_v(u.pe_usage_percentage) for u in obs.get_core_utilization(d)]
            blocks = _v(d.memory_utilization().dram().memory)
            npus.append({
                "power_w": d.power_consumption(),
                "pe_util": util,
                "dram_used": sum(_v(b.in_use_bytes) for b in blocks),
            })
        return {"t": time.perf_counter(), "wall": time.time(), "npu": npus}

    def _run(self) -> None:
        # furiosa-smi handles are thread-bound ("unsendable"), so create them in the sampling thread.
        smi.init()
        devs = smi.list_devices()
        if self.device_ids is not None:
            devs = [devs[i] for i in self.device_ids]
        obs = smi.create_default_observer()
        with self.path.open("a") as f:
            while not self._stop.is_set():
                s = self._sample(devs, obs)
                self.samples.append(s)
                f.write(json.dumps(s) + "\n")
                self._stop.wait(self.interval)

    def __enter__(self) -> NpuMonitor:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def window(self, t0: float, t1: float) -> dict:
        """Mean total power (W), mean PE utilization (%) across all cards, and energy (J) in [t0, t1]."""
        ss = [s for s in self.samples if t0 <= s["t"] <= t1]
        if not ss:  # window shorter than the sampling interval: take the nearest sample
            ss = [min(self.samples, key=lambda s: abs(s["t"] - (t0 + t1) / 2))] if self.samples else []
        if not ss:
            return {"power_w": None, "pe_util": None, "energy_j": None}
        power = sum(sum(n["power_w"] for n in s["npu"]) for s in ss) / len(ss)
        util = sum(sum(sum(n["pe_util"]) / len(n["pe_util"]) for n in s["npu"]) / len(s["npu"]) for s in ss) / len(ss)
        return {"power_w": power, "pe_util": util, "energy_j": power * (t1 - t0)}

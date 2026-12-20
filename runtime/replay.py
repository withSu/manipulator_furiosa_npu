"""Replay inspectors for runtime/inspect_loop.py: the closed loop runs offline (CPU only) on verdicts and
latencies recorded on the NPU, so NPU time is spent only on measurement.

RecordedInspector : per-item answers recorded by bench/e6_record.py on the rendered inspection crops, looked up by
                    the sample's dataset file. Latency = that request's recorded e2e time.
EpisodeInspector  : the verdicts and latencies of one live closed-loop episode (results/e3ad/*.jsonl), by object
                    id. Re-running the episode with them must reproduce the live outcome exactly (simulated time
                    advances only by the recorded latency), which checks that replay is equivalent to live runs.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


class RecordedInspector:
    def __init__(self, path: str | Path, config: str, category: str):
        self.config = config
        self.rows: dict[str, dict] = {}      # file paths are relative to the category root, so filter by category
        for line in open(path):
            r = json.loads(line)
            if r["config"] == config and r["category"] == category and "error" not in r:
                self.rows[r["file"]] = r
        if not self.rows:
            raise ValueError(f"no rows for config {config!r} and category {category!r} in {path}")

    def __call__(self, sim, oid: int, crop: Image.Image) -> tuple[bool | None, dict]:
        r = self.rows[sim.samples[oid].file]
        return r["pred_defective"], {"latency_s": r["e2e_s"], "ttft_s": r["ttft_s"], "score": r["score"],
                                     "prompt_tokens": r["prompt_tokens"], "replay": self.config}


class EpisodeInspector:
    def __init__(self, episode: dict):
        self.objects = {o["oid"]: o for o in episode["objects"] if o["info"] is not None}

    def __call__(self, sim, oid: int, crop: Image.Image) -> tuple[bool | None, dict]:
        o = self.objects[oid]
        return o["defective"], {"latency_s": o["latency_s"]}

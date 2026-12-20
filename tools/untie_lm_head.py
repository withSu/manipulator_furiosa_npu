"""Make a local copy of a tied-embedding Qwen3-VL checkpoint with an explicit `lm_head.weight`.

SDK 2026.3's weight loader expects `lm_head.weight` in the safetensors index (it only knows the 32B,
which has an untied head) and panics on Qwen3-VL-2B/4B, whose head is tied to the input embedding.
The original weights are symlinked; only the head (a copy of embed_tokens) and the configs are written.

Usage: python tools/untie_lm_head.py Qwen/Qwen3-VL-2B-Instruct artifacts/qwen3-vl-2b-untied
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

EMBED = "model.language_model.embed_tokens.weight"


def main(repo: str, out: str) -> None:
    src = Path(snapshot_download(repo))
    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=True)

    for f in src.iterdir():
        if f.name not in ("config.json", "model.safetensors.index.json") and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f.resolve())

    cfg = json.loads((src / "config.json").read_text())
    cfg["tie_word_embeddings"] = False
    cfg.setdefault("text_config", {})["tie_word_embeddings"] = False
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))

    weight_map: dict[str, str] = {}
    for shard in sorted(src.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                weight_map[k] = shard.name
            if EMBED in f.keys():
                save_file({"lm_head.weight": f.get_tensor(EMBED).clone()}, dst / "lm_head.safetensors")
    weight_map["lm_head.weight"] = "lm_head.safetensors"
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    print(f"wrote {dst} ({len(weight_map)} tensors, lm_head copied from {EMBED})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

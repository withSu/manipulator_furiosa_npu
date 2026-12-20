"""Cold-request versions of SDK 2026.4 recordings for the closed-loop replay. On 2026.4 the prefix cache hits when an
item's later configurations repeat its prompt (align / align_v / align_b differ only in the output schema), so those
requests skip the prefill. A conveyor never repeats an item, so each later request gets the cold prefill instead:
e2e := e2e - TTFT + (median TTFT of the first requests of that configuration in the same file). First requests are
kept as recorded. Originals are kept as e2e_s_raw / ttft_s_raw.

Usage: python tools/e6_cold_records.py results/e6/e6_record_32b4_A_*.jsonl ...   -> results/e6/derived/<name>_cold.jsonl
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    out_dir = Path("results/e6/derived")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, sys.argv[1:]):
        rows = [json.loads(line) for line in path.open()]
        seen, first_ttft = set(), defaultdict(list)
        for r in rows:
            r["first"] = (r["category"], r["file"]) not in seen
            seen.add((r["category"], r["file"]))
            if r["first"] and r.get("ttft_s") is not None:
                first_ttft[r["config"]].append(r["ttft_s"])
        cold = {c: st.median(v) for c, v in first_ttft.items()}
        n = 0
        for r in rows:
            if not r["first"] and r.get("e2e_s") is not None:
                r["e2e_s_raw"], r["ttft_s_raw"] = r["e2e_s"], r["ttft_s"]
                r["e2e_s"] = r["e2e_s"] - r["ttft_s"] + cold[r["config"]]
                r["ttft_s"] = cold[r["config"]]
                n += 1
        dst = out_dir / f"{path.stem}_cold.jsonl"
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{dst}: {n} of {len(rows)} requests set to the cold TTFT", {c: round(v * 1e3) for c, v in cold.items()})


if __name__ == "__main__":
    main()

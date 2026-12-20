#!/usr/bin/env bash
# Launch furiosa-llm serve for one experiment configuration (all 4 RNGD cards unless DEVICES says otherwise).
# usage: serve/serve.sh <model> [port] [extra furiosa-llm serve args...]   (DEVICES=npu:3 to pick cards)
#   SDK 2026.3 (driver 2026.3): 2b | 32b | 8b        SDK 2026.4 (driver 2026.4, from 2026-11-02): 2b4 | 4b4 | 32b4
#   e.g. serve/serve.sh 2b 8000 --no-enable-prefix-caching
#        DEVICES=npu:0 serve/serve.sh 2b4 8000          (one card)
#        serve/serve.sh 2b4 8000                         (one-card model on all four cards = 4 data-parallel replicas)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional: VENV=/path/to/venv

MODEL=${1:?model: 2b|32b|8b|2b4|4b4|32b4}
DEVICES=${DEVICES:-npu:0,npu:1,npu:2,npu:3}
PORT=${2:-8000}
shift $(( $# >= 2 ? 2 : 1 ))

case "$MODEL" in
  # SDK 2026.3: 2B only compiles with tp=32, and its loader needs an explicit lm_head
  # (tools/untie_lm_head.py builds the local checkpoint).
  2b)   ARGS=(./artifacts/qwen3-vl-2b-untied --fxb artifacts/qwen3-vl-2b-tp32.fxb --served-model-name qwen3-vl-2b) ;;
  32b)  ARGS=(furiosa-ai/Qwen3-VL-32B-Instruct --revision v2026.3 --served-model-name qwen3-vl-32b) ;;
  # text-only, one card (tp=8): the only 2026.3 build we can run on a single RNGD (E6 1-card probe)
  8b)   ARGS=(furiosa-ai/Qwen3-8B-FP8 --revision v2026.3 --served-model-name qwen3-8b-fp8) ;;
  # SDK 2026.4 hub builds: 2B and 4B fit one card, 32B needs all four
  2b4)  ARGS=(furiosa-ai/Qwen3-VL-2B-Instruct --revision v2026.4 --served-model-name qwen3-vl-2b) ;;
  4b4)  ARGS=(furiosa-ai/Qwen3-VL-4B-Instruct --revision v2026.4 --served-model-name qwen3-vl-4b) ;;
  32b4) ARGS=(furiosa-ai/Qwen3-VL-32B-Instruct --revision v2026.4 --served-model-name qwen3-vl-32b) ;;
  *)    echo "unknown model: $MODEL" >&2; exit 1 ;;
esac

LOG=logs/serve_${MODEL}_p${PORT}_$(date +%Y%m%d-%H%M%S).log
echo "logging to $LOG"
furiosa-llm serve "${ARGS[@]}" --port "$PORT" --devices "$DEVICES" "$@" 2>&1 | tee "$LOG"

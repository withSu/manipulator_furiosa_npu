#!/usr/bin/env bash
# The NPU sessions 4 and 5 (night of 2026-11-02) on a GPU machine with vLLM, identical requests:
#   branch 2: prompt layout (imgfirst / textfirst) x prefix caching on / off, 3 categories (bench/e6_record.py --salt)
#   branch 1: mixed ten-category line, rules R1 / R2 x act / full on clean crops, R1_act on blur20 / blur35 / short
#             (bench/e7_record.py --salt, prefix caching on)
# Run inside the unpacked bundle (gpu/make_bundle_night.sh):  tar xzf night_gpu_bundle.tar.gz && cd night_gpu && bash gpu/run_gpu_night.sh
# Env: MODELS="32b 4b"  PORT=8000  VENV=$HOME/e6gpu-venv  GPU_UTIL=0.9  LIMIT=0 (items per category, rehearsal)
# Results: results/e6/*.jsonl, results/e7/*.jsonl, logs/; pack: tar czf night_gpu_results.tar.gz results logs
set -u
cd "$(dirname "$0")/.."
MODELS=${MODELS:-"32b 4b"}
PORT=${PORT:-8000}
VENV=${VENV:-$HOME/e6gpu-venv}
GPU_UTIL=${GPU_UTIL:-0.9}
LIMIT=${LIMIT:-0}
LIM=(); [ "$LIMIT" -gt 0 ] && LIM=(--limit "$LIMIT")
mkdir -p logs results/e6 results/e7
LOG=logs/gpu_night_$(date +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
say() { echo "=== $(date +%H:%M:%S) $*"; }

say "host $(hostname)"; nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
if [ ! -x "$VENV/bin/python" ]; then
  say "creating $VENV and installing vLLM (several minutes)"
  if command -v uv > /dev/null; then
    uv venv -q "$VENV" && uv pip install -q --python "$VENV/bin/python" vllm openai pillow numpy
  else
    python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip && "$VENV/bin/pip" install -q vllm openai pillow numpy
  fi
fi
PY=$VENV/bin/python
export PATH="$VENV/bin:$PATH"   # FlashInfer JIT-compiles kernels with the venv's `ninja` on first use
$PY -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())'
export QWEN_PROCESSOR=Qwen/Qwen3-VL-2B-Instruct
declare -A HF=([4b]=Qwen/Qwen3-VL-4B-Instruct [32b]=Qwen/Qwen3-VL-32B-Instruct)

serve() {   # $1 = model, $2 = on|off (prefix caching)
  local m=$1 pc=$2 X=()
  [ "$pc" = off ] && X=(--no-enable-prefix-caching)
  SLOG=logs/vllm_${m}_pc-${pc}_$(date +%Y%m%d-%H%M%S).log
  say "starting vLLM $m (prefix caching $pc), log $SLOG"
  "$VENV/bin/vllm" serve "${HF[$m]}" --port "$PORT" --served-model-name "qwen3-vl-$m" --max-model-len 8192 \
      --limit-mm-per-prompt '{"image": 2}' --gpu-memory-utilization "$GPU_UTIL" "${X[@]}" > "$SLOG" 2>&1 &
  SPID=$!
  for _ in $(seq 1 1800); do curl -s "localhost:$PORT/v1/models" > /dev/null && return 0; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  say "vLLM $m failed:"; tail -20 "$SLOG"; return 1
}
stop() { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 3; }

B2=(--prompt A --categories bagel carrot potato --configs base align align_v --layouts imgfirst textfirst --salt)
for m in $MODELS; do
  for pc in on off; do
    serve "$m" "$pc" || continue
    say "$m branch 2, prefix caching $pc"
    $PY -m bench.e6_record --port "$PORT" --tag "gpu-$m-b2-cache$pc" "${B2[@]}" "${LIM[@]}"
    if [ "$pc" = on ]; then
      say "$m branch 1 clean"
      $PY -m bench.e7_record --port "$PORT" --tag "gpu-$m" --condition clean --configs R1_act R1_full R2_act R2_full --salt "${LIM[@]}"
      for c in blur20 blur35 short; do
        say "$m branch 1 $c"
        $PY -m bench.e7_record --port "$PORT" --tag "gpu-$m" --condition "$c" --configs R1_act --salt "${LIM[@]}"
      done
    fi
    stop
  done
done
say "all done; pack results: tar czf night_gpu_results.tar.gz results logs"

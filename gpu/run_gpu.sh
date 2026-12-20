#!/usr/bin/env bash
# E6 on a GPU machine: the same bucket sweep and per-item recordings as the NPU runs (bench/e6_buckets.py, bench/e6_record.py), served by
# vLLM instead of furiosa-llm, so NPU and GPU are compared on identical requests.
#
# Run inside the unpacked bundle (gpu/make_bundle.sh on the NPU server builds it):
#   tar xzf e6_gpu_bundle.tar.gz && cd e6_gpu && bash gpu/run_gpu.sh
# Env: MODELS="2b 32b"  TP=<GPUs per model, default 1>  GPU_UTIL=0.9  VLLM_ARGS=""  PREFIX=off|on (vLLM prefix caching; default off because it
#      never hits on the NPU)  PORT=8000  VENV=$HOME/e6gpu-venv
# Results: results/e6/*.jsonl (+ *_gpu_power.csv), logs/; pack them with: tar czf e6_gpu_results.tar.gz results logs
set -u
cd "$(dirname "$0")/.."
MODELS=${MODELS:-"2b 32b"}
TP=${TP:-1}
PREFIX=${PREFIX:-off}
PORT=${PORT:-8000}
VENV=${VENV:-$HOME/e6gpu-venv}
GPU_UTIL=${GPU_UTIL:-0.9}   # vLLM --gpu-memory-utilization (32B BF16 on 80 GB needs ~0.92+)
VLLM_ARGS=${VLLM_ARGS:-}    # extra `vllm serve` arguments
mkdir -p logs results/e6
LOG=logs/gpu_session_$(date +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
say() { echo "=== $(date +%H:%M:%S) $*"; }

say "host $(hostname)"; nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
if [ ! -x "$VENV/bin/python" ]; then
  say "creating $VENV and installing vLLM (several minutes)"
  if command -v uv > /dev/null; then   # Colab ships uv; its python3 often lacks ensurepip for `-m venv`
    uv venv -q "$VENV" && uv pip install -q --python "$VENV/bin/python" vllm openai pillow numpy
  else
    python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip && "$VENV/bin/pip" install -q vllm openai pillow numpy
  fi
fi
PY=$VENV/bin/python
export PATH="$VENV/bin:$PATH"   # FlashInfer JIT-compiles kernels with the venv's `ninja` on first use
$PY -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())'
export QWEN_PROCESSOR=Qwen/Qwen3-VL-2B-Instruct

declare -A HF=([2b]=Qwen/Qwen3-VL-2B-Instruct [32b]=Qwen/Qwen3-VL-32B-Instruct)
declare -A PROMPT=([2b]=B [32b]=A)
declare -A CONFIGS=([2b]="base fit512 align noref fit256" [32b]="base base_v base_b fit512 fit512_v fit512_b align align_v align_b noref fit256")
PC=(); [ "$PREFIX" = off ] && PC=(--no-enable-prefix-caching)

for m in $MODELS; do
  tag=gpu_${m}_tp${TP}_pc-${PREFIX}
  SLOG=logs/vllm_${m}_$(date +%Y%m%d-%H%M%S).log
  say "starting vLLM $m (${HF[$m]}, tp=$TP, prefix caching $PREFIX), log $SLOG"
  "$VENV/bin/vllm" serve "${HF[$m]}" --port "$PORT" --served-model-name "qwen3-vl-$m" --tensor-parallel-size "$TP" \
      --max-model-len 8192 --limit-mm-per-prompt '{"image": 2}' --gpu-memory-utilization "$GPU_UTIL" "${PC[@]}" \
      $VLLM_ARGS > "$SLOG" 2>&1 &
  SPID=$!
  for _ in $(seq 1 1800); do curl -s "localhost:$PORT/v1/models" > /dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  if ! curl -s "localhost:$PORT/v1/models" > /dev/null; then say "vLLM $m failed:"; tail -20 "$SLOG"; continue; fi
  nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -lms 100 \
      > "results/e6/${tag}_gpu_power.csv" &
  NPID=$!
  say "bucket sweep"
  $PY -m bench.e6_buckets --tag "$tag" --port "$PORT" --no-monitor
  say "recordings"
  $PY -m bench.e6_record --tag "$tag" --port "$PORT" --prompt "${PROMPT[$m]}" --categories carrot bagel potato \
      --configs ${CONFIGS[$m]}
  kill $NPID $SPID; wait $SPID 2>/dev/null
  say "$m done"
done
say "all done; pack results: tar czf e6_gpu_results.tar.gz results logs"

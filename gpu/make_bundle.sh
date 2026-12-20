#!/usr/bin/env bash
# Pack what gpu/run_gpu.sh needs (client + E6 scripts + rendered crop cache, no MuJoCo or dataset) into
# dist/e6_gpu_bundle.tar.gz. Run bench/e6_record.py --render-only first if cache/crops is missing.
set -eu
cd "$(dirname "$0")/.."
for c in carrot bagel potato; do [ -f cache/crops/$c/manifest.json ] || { echo "missing cache/crops/$c (render first)"; exit 1; }; done
STAGE=$(mktemp -d)
mkdir -p "$STAGE/e6_gpu/agent" "$STAGE/e6_gpu/bench" "$STAGE/e6_gpu/gpu" dist
cp agent/__init__.py agent/prompt.py agent/vlm_client.py "$STAGE/e6_gpu/agent/"
cp bench/__init__.py bench/e2_anomaly.py bench/e6_buckets.py bench/e6_record.py bench/tokens.py bench/mock_server.py "$STAGE/e6_gpu/bench/"
cp gpu/run_gpu.sh "$STAGE/e6_gpu/gpu/"
cp -r --parents cache/crops/carrot cache/crops/bagel cache/crops/potato "$STAGE/e6_gpu/"
tar czf dist/e6_gpu_bundle.tar.gz -C "$STAGE" e6_gpu
rm -r "$STAGE"
ls -lh dist/e6_gpu_bundle.tar.gz

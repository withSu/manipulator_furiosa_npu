#!/usr/bin/env bash
# Pack what gpu/run_gpu_night.sh needs (client, E6/E7 recorders, rendered crops; no MuJoCo or dataset) into
# dist/night_gpu_bundle.tar.gz. Needs cache/crops (bench/e6_record.py --render-only) and cache/crops_mix
# (bench/e7_record.py --render-only).
set -eu
cd "$(dirname "$0")/.."
for c in carrot bagel potato; do [ -f cache/crops/$c/manifest.json ] || { echo "missing cache/crops/$c"; exit 1; }; done
for c in clean blur20 blur35 short; do [ -f cache/crops_mix/$c/tire/manifest.json ] || { echo "missing cache/crops_mix/$c"; exit 1; }; done
STAGE=$(mktemp -d)
mkdir -p "$STAGE/night_gpu/agent" "$STAGE/night_gpu/bench" "$STAGE/night_gpu/gpu" dist
cp agent/__init__.py agent/prompt.py agent/vlm_client.py "$STAGE/night_gpu/agent/"
cp bench/__init__.py bench/e2_anomaly.py bench/e6_buckets.py bench/e6_record.py bench/e7_record.py bench/e7_rules.py \
   bench/tokens.py bench/mock_server.py "$STAGE/night_gpu/bench/"
cp gpu/run_gpu_night.sh "$STAGE/night_gpu/gpu/"
cp -r --parents cache/crops/carrot cache/crops/bagel cache/crops/potato cache/crops_mix "$STAGE/night_gpu/"
tar czf dist/night_gpu_bundle.tar.gz -C "$STAGE" night_gpu
rm -r "$STAGE"
ls -lh dist/night_gpu_bundle.tar.gz

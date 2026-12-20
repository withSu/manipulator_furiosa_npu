#!/usr/bin/env bash
# Stop our furiosa-llm server and wait until the NPUs are released.
# Matches only the server's python process; a plain `pkill -f "furiosa-llm serve ..."` also matches
# (and kills) the calling shell whose command line contains the same text.
set -u
PAT='^[^ ]*python[0-9.]* [^ ]*furiosa-llm serve'
pkill -INT -f "$PAT" || { echo "no server running"; exit 0; }
for _ in $(seq 1 60); do
  pgrep -f "$PAT" >/dev/null || { echo "server stopped"; furiosa-smi status | grep -E 'npu[0-9]'; exit 0; }
  sleep 1
done
echo "server still running after 60 s; sending SIGTERM"
pkill -TERM -f "$PAT"

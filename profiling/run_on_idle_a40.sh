#!/usr/bin/env bash
# Pin a command to one idle A40 for its entire lifetime.
set -euo pipefail
if (( $# == 0 )); then
  echo "Usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi

deadline=$((SECONDS + ${A40_WAIT_SECONDS:-300}))
while :; do
  devices=$(nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.free \
    --format=csv,noheader,nounits)
  while IFS=, read -r -u "$query_fd" uuid name utilization free; do
    if [[ "${name// /}" != NVIDIAA40 || "${utilization// /}" != 0 ]]; then
      continue
    fi
    if [[ -n "${A40_UUID:-}" && "$uuid" != "$A40_UUID" ]]; then
      continue
    fi
    exec {lock_fd}>"${TMPDIR:-/tmp}/gunrock-a40-${UID}-${uuid}.lock"
    if flock -n "$lock_fd" && [[ $(nvidia-smi -i "$uuid" \
      --query-gpu=utilization.gpu --format=csv,noheader,nounits) == 0 ]]; then
      echo "Selected A40 $uuid (${free// /} MiB free)" >&2
      export CUDA_VISIBLE_DEVICES="$uuid"
      exec "$@"
    fi
    exec {lock_fd}>&-
  done {query_fd}< <(sort -t, -k4,4nr <<< "$devices")
  if (( SECONDS >= deadline )); then
    echo "No eligible A40 reached 0% utilization before the deadline" >&2
    exit 1
  fi
  sleep 5
done

#!/usr/bin/env bash
TOTAL=${TOTAL:-4000}
BATCH=${BATCH:-50}
RETRIES=${RETRIES:-2}

mkdir -p logs
for start in $(seq 0 "$BATCH" $((TOTAL - 1))); do
    for attempt in $(seq 1 $((RETRIES + 1))); do
        echo "batch $start (attempt $attempt)"
        if START=$start COUNT=$BATCH \
           systemd-run --user --scope -p MemoryMax=10G -q \
           /usr/bin/time -v uv run blenderproc run generate.py \
           > "logs/batch_${start}.log" 2>&1; then
            break
        fi
        echo "  batch $start failed, see logs/batch_${start}.log"
    done
done
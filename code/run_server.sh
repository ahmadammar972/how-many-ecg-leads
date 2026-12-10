#!/usr/bin/env bash
# Start or resume the training queue on Linux. Finished runs (runs/*.npz) are skipped.
# Stop after the current job: touch STOP     Progress: tail -f runs/queue.log
cd "$(dirname "$0")"
PY="${PY:-python3}"
rm -f runs/*.tmp.npz
nohup "$PY" -u queue_runs.py >> runs/queue.log 2>&1 &
echo "queue started, pid $!"

#!/usr/bin/env bash
# Lead-dropout and masked-inference ablation: 2 architectures x 2 modes x 2 seeds, 20 epochs. Resumable.
cd "$(dirname "$0")"; PY="${PY:-python3}"; mkdir -p runs_ablation
for a in resnet inception; do for m in dropout plain; do for k in 0 1; do
  [ -f runs_ablation/${a}__${m}__s${k}.npz ] || "$PY" -u ablation.py $a $m $k 20 > runs_ablation/${a}__${m}__s${k}.log 2>&1
  echo "$(date '+%F %T') $a $m $k exit $?"
done; done; done; echo ALL DONE

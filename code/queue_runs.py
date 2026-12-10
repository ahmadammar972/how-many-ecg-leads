"""Runs every training job in priority order, one at a time. Resumable: finished jobs are skipped. Create a file named STOP to end after the current job."""
import os, subprocess, sys, time
RUNS = os.environ.get('RUNS', 'runs'); os.makedirs(RUNS, exist_ok=True)
EPOCHS = '20'
PRI = ['12', 'I_II_V2', 'I_II_V2_V5', 'I_II_V2_V6', 'I_II_III_V2', 'I_II_V1']
REST = ['6limb', '6chest', 'I_II', 'I_V2', 'II', 'I']
jobs = [('resnet', s, k) for sets in (PRI, REST) for k in (0, 1) for s in sets] + [('inception', s, k) for sets in (PRI, REST) for k in (0, 1) for s in sets]
fail = 0
for a, s, k in jobs:
    if os.path.exists('STOP'): print('STOP file found'); break
    if os.path.exists(f'{RUNS}/{a}__{s}__s{k}.npz'): continue
    with open(f'{RUNS}/{a}__{s}__s{k}.log', 'w') as f: r = subprocess.run([sys.executable, '-u', 'train.py', a, s, str(k), EPOCHS], stdout=f, stderr=subprocess.STDOUT)
    print(time.strftime('%F %T'), a, s, k, 'exit', r.returncode, flush=True)
    fail = fail + 1 if r.returncode else 0
    if fail >= 3: print('three failures in a row, stopping'); break
else: print('ALL DONE', flush=True)

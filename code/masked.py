"""Masked inference: each saved 12-lead network ($RUNS/<arch>__12__s<seed>.pt) tested on every lead set with the missing leads
set to zero after normalization. Writes $RUNS/masked__<arch>__s<seed>.npz with test__<set> predictions."""
import os, sys
import numpy as np, pandas as pd, torch
from train import LEADS, SETS, DEV, ARCH, predict
from ablation import MAIN
RUNS = os.environ.get('RUNS', 'runs')
fold = pd.read_csv('data/ptbxl_meta.csv').fold.values; Y = pd.read_csv('data/ptbxl_y.csv')
X = np.load('data/ptbxl_x.npy', mmap_mode='r')
tr = np.asarray(X[np.where(fold <= 8)[0]], np.float32) / 1000
mu, sd = tr.mean((0, 2), keepdims=True, dtype=np.float64).astype(np.float32), tr.std((0, 2), keepdims=True, dtype=np.float64).astype(np.float32); del tr
te = torch.from_numpy((np.asarray(X[np.where(fold == 10)[0]], np.float32) / 1000 - mu) / sd)
for a in ('resnet', 'inception'):
    for k in (0, 1):
        net = ARCH[a](12, Y.shape[1]).to(DEV); net.load_state_dict(torch.load(f'{RUNS}/{a}__12__s{k}.pt', map_location=DEV))
        R = {'test__' + s: predict(net, te * torch.tensor([float(l in SETS[s]) for l in LEADS])[None, :, None]) for s in MAIN}
        np.savez_compressed(f'{RUNS}/masked__{a}__s{k}.npz', **R); print('done', a, k)

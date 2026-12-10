"""Lead-dropout and masked-inference ablations (same architectures, data, optimizer, schedule, crops and test-time averaging as train.py).
usage: ablation.py <arch> <mode> <seed> [epochs]      mode: plain | dropout      writes runs_ablation/<arch>__<mode>__s<seed>.npz and .pt
Fixed before any test result was seen:
  input     all 12 leads, per-lead z-score with training-fold mean/SD; a missing lead is set to zero after normalization
  plain     ordinary 12-lead training (as train.py); tested on every lead set with the missing leads zeroed (masked inference)
  dropout   per training example, one of the nine main lead sets is drawn with equal probability (1/9 each) and the leads
            outside it are zeroed; a new draw for every example in every batch
  selection plain: best superclass macro-AUC on fold 9 with 12 leads; dropout: best mean of that AUC over the nine sets
  test      every one of the nine lead sets, by zeroing the missing leads of the same network"""
import sys, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F, torch.nn as nn
from sklearn.metrics import roc_auc_score
from train import LEADS, SETS, CROP, STRIDE, BS, LR, WD, DEV, ARCH, predict
MAIN = ['12', '6limb', '6chest', 'I_II_III_V2', 'I_II_V2', 'I_II', 'I_V2', 'II', 'I']
MASK = torch.stack([torch.tensor([float(l in SETS[s]) for l in LEADS]) for s in MAIN])  # 9 x 12

def main(arch, mode, seed, epochs):
    os.makedirs('runs_ablation', exist_ok=True); out = f'runs_ablation/{arch}__{mode}__s{seed}'
    if os.path.exists(out + '.npz'): return print('exists', out)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Y = pd.read_csv('data/ptbxl_y.csv'); fold = pd.read_csv('data/ptbxl_meta.csv').fold.values
    X = np.load('data/ptbxl_x.npy', mmap_mode='r')
    def load(m): return np.ascontiguousarray(X[np.where(m)[0]]).astype(np.float32) / 1000
    tr, va, te = load(fold <= 8), load(fold == 9), load(fold == 10)
    mu, sd = tr.mean((0, 2), keepdims=True, dtype=np.float64).astype(np.float32), tr.std((0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    P = np.load('data/ptbdb_x.npy'); Pm = P - P.mean(2, keepdims=True)
    tr -= mu; tr /= sd; T = lambda a: torch.from_numpy((a - mu) / sd)
    tr = torch.from_numpy(tr).to(DEV); va, te, P, Pm = T(va), T(te), T(P), T(Pm)
    yt = torch.from_numpy(Y.values[fold <= 8].astype(np.float32)).to(DEV); yv = Y.values[fold == 9]
    mask = MASK.to(DEV)
    net = ARCH[arch](12, Y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD); steps = len(tr) // BS
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps * epochs)
    masked = lambda A, k: A * MASK[k][None, :, None]
    best, bw, hist, t0 = -1, None, [], time.time()
    for ep in range(epochs):
        net.train(); pm = rng.permutation(len(tr)); tot = 0.
        for b in range(steps):
            i = torch.from_numpy(pm[b * BS:(b + 1) * BS]).to(DEV); s = torch.from_numpy(rng.integers(0, 1000 - CROP + 1, BS)).to(DEV)
            x = tr[i].gather(2, (s[:, None] + torch.arange(CROP, device=DEV))[:, None].expand(-1, 12, -1))
            if mode == 'dropout': x = x * mask[torch.from_numpy(rng.integers(0, len(MAIN), BS)).to(DEV)][:, :, None]
            loss = F.binary_cross_entropy_with_logits(net(x), yt[i]); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
        ks = range(len(MAIN)) if mode == 'dropout' else [0]
        a = np.mean([roc_auc_score(yv[:, :5], predict(net, masked(va, k))[:, :5]) for k in ks]); hist.append((tot / steps, a))
        if a > best: best, bw, bep = a, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1
        print(f'{arch} {mode} s{seed} ep{ep+1}/{epochs} loss {tot/steps:.4f} val {a:.4f} {time.time()-t0:.0f}s', flush=True)
    net.load_state_dict(bw); torch.save(bw, out + '.pt')
    R = {}
    for k, s in enumerate(MAIN):
        R['test__' + s] = predict(net, masked(te, k)); R['ptb_raw__' + s] = predict(net, masked(P, k)); R['ptb_mean__' + s] = predict(net, masked(Pm, k))
    np.savez_compressed(out + '.tmp.npz', hist=np.array(hist), best_epoch=bep, epochs=epochs, seconds=time.time() - t0, **R)
    os.replace(out + '.tmp.npz', out + '.npz'); print('DONE', out, 'device', DEV, 'best epoch', bep, f'val {best:.4f}', flush=True)
if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', 8)))
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 20)

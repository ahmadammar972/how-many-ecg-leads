"""Re-run of the reduced-lead networks (documented re-implementation; the original training code was not available).
usage: train.py <arch> <leadset> <seed> [epochs]      writes runs/<arch>__<set>__s<seed>.npz (resumable: skips if present)
Fixed before any test result was seen:
  input     PTB-XL 100 Hz in mV, per-lead z-score with training-fold mean/SD (no per-record mean removal, as in the paper)
  training  folds 1-8, one random 2.5 s crop per record and epoch; BCE over 44 labels; AdamW, weight decay 1e-2;
            one-cycle LR, max 3e-3; batch 128; gradient clipping 1.0; no augmentation other than the crop
  selection weights of the epoch with the best superclass macro-AUC on fold 9
  test time 7 windows of 2.5 s, stride 1.25 s; sigmoid probabilities averaged over the 10 s
PTB Diagnostic is predicted twice by the same weights: raw, and with each record's per-lead mean removed.
Output folder: $RUNS (default runs). If data/chapman/chapman_x.npy exists, Chapman is predicted too and the weights are saved (.pt)."""
import sys, os, time, ctypes
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
SETS = {'12': LEADS, '6limb': LEADS[:6], '6chest': LEADS[6:], 'I_II_III_V2': ['I','II','III','V2'], 'I_II_V2': ['I','II','V2'],
        'I_II': ['I','II'], 'I_V2': ['I','V2'], 'II': ['II'], 'I': ['I'],
        'I_II_V2_V5': ['I','II','V2','V5'], 'I_II_V2_V6': ['I','II','V2','V6'], 'I_II_V1': ['I','II','V1']}
CROP, STRIDE, BS, LR, WD = 250, 125, 128, 3e-3, 1e-2
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # GPU if present; CPU path unchanged

class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c1 = nn.Conv1d(i, o, 7, st, 3, bias=False); s.b1 = nn.BatchNorm1d(o)
        s.c2 = nn.Conv1d(o, o, 7, 1, 3, bias=False); s.b2 = nn.BatchNorm1d(o)
        s.sc = nn.Sequential(nn.Conv1d(i, o, 1, st, bias=False), nn.BatchNorm1d(o)) if (i != o or st > 1) else nn.Identity()
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sc(x))
class ResNet(nn.Module):
    """stem, four residual blocks 64-128-256-256, concatenated average and max pooling"""
    def __init__(s, c, n):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(c, 64, 15, 1, 7, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        s.body = nn.Sequential(Block(64, 64, 1), Block(64, 128, 2), Block(128, 256, 2), Block(256, 256, 2))
        s.drop = nn.Dropout(0.2); s.fc = nn.Linear(512, n)
    def forward(s, x):
        x = s.body(s.stem(x)); return s.fc(s.drop(torch.cat([x.mean(-1), x.amax(-1)], 1)))
class Inc(nn.Module):
    def __init__(s, i, nf=32, ks=(39, 19, 9)):
        super().__init__()
        s.bt = nn.Conv1d(i, nf, 1, bias=False) if i > 1 else nn.Identity(); j = nf if i > 1 else 1
        s.cs = nn.ModuleList([nn.Conv1d(j, nf, k, padding=k // 2, bias=False) for k in ks])
        s.mp = nn.Conv1d(i, nf, 1, bias=False); s.bn = nn.BatchNorm1d(4 * nf)
    def forward(s, x):
        b = s.bt(x); return F.relu(s.bn(torch.cat([c(b) for c in s.cs] + [s.mp(F.max_pool1d(x, 3, 1, 1))], 1)))
class InceptionTime(nn.Module):
    """six inception modules (32 filters, kernels 39/19/9), residual connection every three, average pooling"""
    def __init__(s, c, n):
        super().__init__()
        s.m = nn.ModuleList([Inc(c if k == 0 else 128) for k in range(6)])
        s.r = nn.ModuleList([nn.Sequential(nn.Conv1d(i, 128, 1, bias=False), nn.BatchNorm1d(128)) for i in (c, 128)]); s.fc = nn.Linear(128, n)
    def forward(s, x):
        r = x
        for k, m in enumerate(s.m):
            x = m(x)
            if k % 3 == 2: x = F.relu(x + s.r[k // 3](r)); r = x
        return s.fc(x.mean(-1))
ARCH = {'resnet': ResNet, 'inception': InceptionTime}

def predict(net, X):
    net.eval(); out = []
    with torch.inference_mode():
        for i in range(0, len(X), 256):
            x = X[i:i + 256].to(DEV); w = x.unfold(2, CROP, STRIDE); n, c, k, t = w.shape
            out.append(torch.sigmoid(net(w.permute(0, 2, 1, 3).reshape(n * k, c, t))).view(n, k, -1).mean(1).cpu())
    return torch.cat(out).numpy()

def main(arch, lset, seed, epochs):
    RUNS = os.environ.get('RUNS', 'runs'); os.makedirs(RUNS, exist_ok=True); out = f'{RUNS}/{arch}__{lset}__s{seed}.npz'
    if os.path.exists(out): return print('exists', out)
    if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # keep system and display awake (Modern Standby ignores system-only requests)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ix = [LEADS.index(l) for l in SETS[lset]]
    Y = pd.read_csv('data/ptbxl_y.csv'); fold = pd.read_csv('data/ptbxl_meta.csv').fold.values
    X = np.load('data/ptbxl_x.npy', mmap_mode='r')
    def load(m): return np.ascontiguousarray(X[np.where(m)[0]][:, ix]).astype(np.float32) / 1000
    tr, va, te = load(fold <= 8), load(fold == 9), load(fold == 10)
    mu, sd = tr.mean((0, 2), keepdims=True, dtype=np.float64).astype(np.float32), tr.std((0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    P = np.load('data/ptbdb_x.npy')[:, ix]; Pm = P - P.mean(2, keepdims=True)
    tr -= mu; tr /= sd; T = lambda a: torch.from_numpy((a - mu) / sd)
    tr = torch.from_numpy(tr).to(DEV); va, te, P, Pm = T(va), T(te), T(P), T(Pm)
    yt = torch.from_numpy(Y.values[fold <= 8].astype(np.float32)).to(DEV); yv = Y.values[fold == 9]
    net = ARCH[arch](len(ix), Y.shape[1]).to(DEV); npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD); steps = len(tr) // BS
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps * epochs)
    best, bw, hist, t0 = -1, None, [], time.time()
    for ep in range(epochs):
        net.train(); pm = rng.permutation(len(tr)); tot = 0.
        for b in range(steps):
            i = torch.from_numpy(pm[b * BS:(b + 1) * BS]).to(DEV); s = torch.from_numpy(rng.integers(0, 1000 - CROP + 1, BS)).to(DEV)
            x = tr[i].gather(2, (s[:, None] + torch.arange(CROP, device=DEV))[:, None].expand(-1, len(ix), -1))
            loss = F.binary_cross_entropy_with_logits(net(x), yt[i]); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
        pv = predict(net, va); a = roc_auc_score(yv[:, :5], pv[:, :5]); hist.append((tot / steps, a))
        if a > best: best, bw, bep = a, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1
        print(f'{arch} {lset} s{seed} ep{ep+1}/{epochs} loss {tot/steps:.4f} val {a:.4f} {time.time()-t0:.0f}s', flush=True)
    net.load_state_dict(bw); extra = {}
    if os.path.exists('data/chapman/chapman_x.npy'):
        C = np.load('data/chapman/chapman_x.npy', mmap_mode='r'); ok = np.isfinite(C).all((1, 2))
        extra = {'chapman': predict(net, T(np.ascontiguousarray(C[ok][:, ix]))), 'chapman_ok': ok}
        torch.save(bw, out[:-4] + '.pt')
    np.savez_compressed(out + '.tmp.npz', test=predict(net, te), val=predict(net, va), ptb_raw=predict(net, P), ptb_mean=predict(net, Pm), **extra,
                        hist=np.array(hist), best_epoch=bep, epochs=epochs, params=npar, seconds=time.time() - t0)
    os.replace(out + '.tmp.npz', out); print('DONE', out, 'device', DEV, 'best epoch', bep, f'val {best:.4f}', 'params', npar, flush=True)
if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', 8)))
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 30)

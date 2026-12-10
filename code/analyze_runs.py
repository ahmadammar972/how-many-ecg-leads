"""Analysis fixed before results: AUC per seed, averaged over the two seeds (no ensembling); patient-level paired bootstrap
(PTB-XL 1,000 replicates, PTB Diagnostic 2,000); non-inferiority margin 0.02 on the upper 95% bound of the loss."""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
Y = pd.read_csv('data/ptbxl_y.csv'); M = pd.read_csv('data/ptbxl_meta.csv'); t = (M.fold == 10).values
y, pid, lab = Y.values[t].astype(bool), M.patient.values[t], list(Y.columns); pt = pd.read_csv('data/ptbdb_meta.csv')
R = {}
for f in glob.glob(os.environ.get('RUNS', 'runs') + '/*__s?.npz'):
    a, s, k = re.match(r'(\w+?)__(.+)__s(\d)', os.path.basename(f)).groups(); R[a, s, int(k)] = dict(np.load(f))
def auc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
def boots(p, B, seed):
    r = np.random.default_rng(seed); u, inv = np.unique(p, return_inverse=True); ix = [np.where(inv == i)[0] for i in range(len(u))]
    return [np.arange(len(p))] + [np.concatenate([ix[j] for j in r.integers(0, len(u), len(u))]) for _ in range(B)]
BX, BP = boots(pid, 1000, 1), boots(pt.patient.values, 2000, 2)
sup = [0, 1, 2, 3, 4]; want = {'LVH': lab.index('sub:LVH'), 'STD': lab.index('form:STD_'), 'IMI': lab.index('sub:IMI'), 'AMI': lab.index('sub:AMI')}
ci = lambda v: (float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5])))
fmt = lambda c: f'{c[0]:.3f} ({c[1]:.3f} to {c[2]:.3f})'
out = {}
for a in ('resnet', 'inception'):
    S = {s for (x, s, k) in R if x == a and (a, s, 0) in R and (a, s, 1) in R}
    D = {}
    for s in S:
        P = [R[a, s, k] for k in (0, 1)]
        D[s] = {'super_seeds': [float(np.mean([auc(y[:, j], p['test'][:, j]) for j in sup])) for p in P]}
        D[s]['super'] = np.mean([[np.mean([auc(y[b, j], p['test'][b, j]) for j in sup]) for b in BX] for p in P], 0)
        for n, j in want.items(): D[s][n] = np.mean([[auc(y[b, j], p['test'][b, j]) for b in BX] for p in P], 0)
        mi = pt.mi.values; mc = lab.index('super:NORM')
        for kind in ('ptb_raw', 'ptb_mean'):
            D[s][kind] = np.mean([[auc(mi[b], p[kind][b, lab.index('super:MI')]) for b in BP] for p in P], 0)
    print(f'\n=== {a}: {len(S)} lead sets with both seeds')
    for s in sorted(S, key=lambda s: -D[s]['super'][0]):
        e = {'super': ci(D[s]['super']), 'seeds': D[s]['super_seeds'], 'ptb_raw': ci(D[s]['ptb_raw']), 'ptb_mean': ci(D[s]['ptb_mean'])}
        line = f"{s:12s} super {fmt(e['super'])} seeds {e['seeds'][0]:.3f}/{e['seeds'][1]:.3f}"
        if '12' in D and s != '12':
            for n in ('super', *want): e['loss_' + n] = ci(D['12'][n] - D[s][n])
            line += f" | loss {fmt(e['loss_super'])}{' NI' if e['loss_super'][2] < .02 else ''} LVH {fmt(e['loss_LVH'])} STD {fmt(e['loss_STD'])}"
        line += f" | PTB raw {fmt(e['ptb_raw'])} mean-removed {fmt(e['ptb_mean'])}"
        if 'I_II_V2' in D and s in ('I_II_V2_V5', 'I_II_V2_V6', 'I_II_III_V2', 'I_II_V1'):
            for n in ('super', 'LVH', 'STD'): e['gain_vs_I_II_V2_' + n] = ci(D[s][n] - D['I_II_V2'][n])
            line += f"\n{'':12s} gain over I,II,V2: super {fmt(e['gain_vs_I_II_V2_super'])} LVH {fmt(e['gain_vs_I_II_V2_LVH'])} STD {fmt(e['gain_vs_I_II_V2_STD'])}"
        print(line); out[f'{a}/{s}'] = e
json.dump(out, open('results.json', 'w'), indent=1)

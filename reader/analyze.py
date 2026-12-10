"""Patient-level paired bootstrap for the round-6 reader runs (same score/AUC as paired_impair.py)."""
import json, sys
import numpy as np
from scipy.stats import rankdata
F = sys.argv[1]
O = 'C:/ti/ecg_build/'
lab = json.load(open(O + 'ptbxl/labels.json'))
files = {'clean': [O + 'bench_ptbxl.jsonl', F + '/clean.jsonl'], 'noise': [O + 'bench_ptbxl_noise.jsonl', F + '/noise.jsonl'],
         'drop': [O + 'bench_ptbxl_noisedrop.jsonl', F + '/drop.jsonl'], 'fs250': [F + '/fs250.jsonl'], 'skip8': [F + '/skip8.jsonl']}
D = {}
for c, fs in files.items():
    for f in fs:
        for l in open(f):
            r = json.loads(l)
            D.setdefault((c, r['set']), {})[r['id']] = r
ids = [k for k, v in lab.items() if v['superclasses'] and k in D['clean', '12']]
y = np.array([lab[k]['superclasses'] != ['NORM'] for k in ids])


def score(r):
    if 'error' in r or r.get('overall') == 'uninterpretable' or not r.get('sev'):
        return 1.0
    v = r['sev']
    return max(v.get('critical', 0), v.get('abnormal', 0), 0.5 * max(v.get('minor', 0), 1 - v.get('normal', 0)))


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


for k in D:
    assert all(i in D[k] for i in ids), k
S = {k: np.array([score(D[k][i]) for i in ids]) for k in D}
pid = np.array([lab[k]['patient'] for k in ids]); pats = np.unique(pid)
idx = {p: np.where(pid == p)[0] for p in pats}
rng = np.random.default_rng(20261207)
boots = [np.concatenate([idx[p] for p in rng.choice(pats, len(pats))]) for _ in range(1000)]
B = {k: np.array([auc(y[b], S[k][b]) for b in boots]) for k in S}
A = {k: auc(y, S[k]) for k in S}
print('n', len(ids), 'patients', len(pats))
for k in sorted(A):
    r = D[k]
    st = np.array([r[i].get('overall', 'uninterpretable') in ('abnormal', 'critical', 'uninterpretable') for i in ids])
    sc = np.array([r[i].get('overall', 'uninterpretable') != 'normal' for i in ids])
    print(k, f'{A[k]:.3f} ({np.percentile(B[k],2.5):.3f}-{np.percentile(B[k],97.5):.3f})', f'screen {sc[y].mean():.2f}/{(~sc[~y]).mean():.2f} strict {st[y].mean():.2f}/{(~st[~y]).mean():.2f}')


def diff(a, b):
    d = B[a] - B[b]
    print(a, '-', b, f'{A[a]-A[b]:+.3f} ({np.percentile(d,2.5):+.3f} to {np.percentile(d,97.5):+.3f})')


print('--- paired')
c = 'clean'
diff((c, 'I_II_V1'), (c, '12')); diff((c, 'I_II_V1'), (c, 'I_II_V2')); diff((c, 'I_II_V1'), (c, 'I_II'))
diff(('noise', 'I_II_V1'), (c, 'I_II_V1'))
diff(('drop', '12'), ('noise', 'I_II_V1')); diff(('drop', '12'), ('noise', 'I_II_V2')); diff(('drop', '12'), ('noise', '12'))
diff(('noise', '12'), ('noise', 'I_II_V1'))
diff(('drop', 'I_II_V1'), ('noise', 'I_II_V1')); diff(('drop', 'I_II_V2'), ('noise', 'I_II_V2')); diff(('drop', 'II'), ('noise', 'II'))
diff(('drop', '12'), ('drop', 'I_II_V1')); diff(('drop', '12'), ('drop', 'I_II_V2'))
for s in ('12', 'I_II_V1', 'I_II_V2', 'II'):
    diff(('skip8', s), ('fs250', s))
print('--- bundle branch, detected as')
for code in ('CLBBB', 'CRBBB'):
    for s in ('12', 'I_II_V1', 'I_II_V2'):
        kk = [k for k in ids if code in lab[k]['codes']]
        n = {'L': 0, 'R': 0}
        for k in kk:
            names = [d['name'] for d in D[c, s][k].get('dx', []) if d['mu'] >= 0.45]
            n['L'] += any(x.startswith('Left bundle') for x in names); n['R'] += any(x.startswith('Right bundle') for x in names)
        print(code, s, len(kk), n)

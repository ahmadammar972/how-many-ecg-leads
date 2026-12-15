"""Every deep-network number in the paper, from $RUNS (default runs_final), runs_ablation and the Chapman headers.
Statistics as in the paper: AUC per seed, averaged over the two seeds; paired cluster bootstrap that resamples patients
(PTB-XL 1,000 replicates, PTB Diagnostic 2,000; Chapman resamples records, 2,000); a replicate is a vector of multiplicities,
so the same replicates are shared by every model and lead set. Two-sided bootstrap p per label, Benjamini-Hochberg over 44 labels.
Writes paper_numbers.json and prints a report."""
import glob, json, os, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
RUNS = os.environ.get('RUNS', 'runs_final')
MAIN = ['12', '6limb', '6chest', 'I_II_III_V2', 'I_II_V2', 'I_II', 'I_V2', 'II', 'I']
EXTRA = ['I_II_V2_V5', 'I_II_V2_V6', 'I_II_V1']
ARCHS = ('resnet', 'inception')
Y = pd.read_csv('data/ptbxl_y.csv'); M = pd.read_csv('data/ptbxl_meta.csv'); t = (M.fold == 10).values
y, pid, lab = Y.values[t].astype(bool), M.patient.values[t], list(Y.columns); L = lab.index
pt = pd.read_csv('data/ptbdb_meta.csv')

def weights(groups, B, seed):
    """replicate 0 = original data; others draw clusters with replacement (same draws as analyze_runs.boots)"""
    r = np.random.default_rng(seed); u, inv = np.unique(groups, return_inverse=True)
    W = np.ones((B + 1, len(groups)))
    for b in range(1, B + 1): W[b] = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[inv]
    return W
def wauc(W, yy, s, chunk=40):
    """AUC on every replicate, `chunk` replicates at a time; ties count one half"""
    o = np.argsort(s, kind='mergesort'); s, yy = s[o], yy[o]
    _, start = np.unique(s, return_index=True)
    return np.concatenate([_wauc(W[i:i + chunk][:, o].astype(float), yy, start) for i in range(0, len(W), chunk)])
def _wauc(W, yy, start):
    neg, pos = W * ~yy, W * yy
    gn = np.add.reduceat(neg, start, axis=1); gp = np.add.reduceat(pos, start, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    return (gp * (below + 0.5 * gn)).sum(1) / (pos.sum(1) * neg.sum(1))
POOL = ThreadPoolExecutor(int(os.environ.get('THREADS', os.cpu_count() // 2)))
def waucs(jobs):
    return np.array(list(POOL.map(lambda j: wauc(*j), jobs)))
WX, WP = weights(pid, 1000, 1), weights(pt.patient.values, 2000, 2)
ci = lambda v: [round(float(v[0]), 4), round(float(np.percentile(v[1:], 2.5)), 4), round(float(np.percentile(v[1:], 97.5)), 4)]
def pval(d):
    b = d[1:]; return max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / len(b))
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(q, 1); return out

R = {}
for f in glob.glob(f'{RUNS}/*__s?.npz'):
    a, s, k = re.match(r'(\w+?)__(.+)__s(\d)', os.path.basename(f)).groups()
    if a in ARCHS: R[a, s, int(k)] = dict(np.load(f))
SETS = [s for s in MAIN + EXTRA if all((a, s, k) in R for a in ARCHS for k in (0, 1))]
print('lead sets with both seeds and both architectures:', SETS)
groups = {g: [j for j, c in enumerate(lab) if c.startswith(g + ':')] for g in ('super', 'sub', 'rhythm')}
normal, abnormal = M.norm_only.values[t], (M.has_super.values & ~M.norm_only.values)[t]
det = normal | abnormal

# per-label bootstrap AUCs, averaged over seeds: A[a][s] has shape (labels, B+1)
def per_label(preds, W=WX, yy=y):
    return np.mean([waucs([(W, yy[:, j], p[:, j]) for j in range(yy.shape[1])]) for p in preds], 0)
A = {a: {s: per_label([R[a, s, k]['test'] for k in (0, 1)]) for s in SETS} for a in ARCHS}
def detection(preds):
    return np.mean([wauc(WX[:, det], abnormal[det], 1 - p[det, L('super:NORM')]) for p in preds], 0)
out = {'labels': lab, 'n_test': {c: int(y[:, j].sum()) for j, c in enumerate(lab)}}
nanmean = lambda X: np.nanmean(X, 0)
for a in ARCHS:
    o = out[a] = {}
    for s in SETS:
        e = o[s] = {}
        sup = A[a][s][groups['super']].mean(0)
        e['super'] = ci(sup); e['seeds'] = [round(float(np.mean([wauc(WX[:1], y[:, j], R[a, s, k]['test'][:, j])[0] for j in groups['super']])), 4) for k in (0, 1)]
        for g in ('sub', 'rhythm'): e[g] = ci(nanmean(A[a][s][groups[g]]))
        e['detect'] = ci(detection([R[a, s, k]['test'] for k in (0, 1)]))
        e['label_auc'] = [round(float(v), 4) for v in A[a][s][:, 0]]
        if s != '12':
            d = A[a]['12'] - A[a][s]
            e['loss_super'] = ci(d[groups['super']].mean(0)); e['loss_sub'] = ci(nanmean(d[groups['sub']])); e['loss_rhythm'] = ci(nanmean(d[groups['rhythm']]))
            p = [pval(d[j]) for j in range(len(lab))]; q = bh(p)
            e['label_loss'] = [ci(d[j]) for j in range(len(lab))]; e['label_p'] = [float(v) for v in p]; e['label_q'] = [float(v) for v in q]
            e['n_sig_raw'] = int(sum(v < .05 and d[j][0] > 0 for j, v in enumerate(p))); e['n_sig_fdr'] = int(sum(v < .05 and d[j][0] > 0 for j, v in enumerate(q)))
            e['n_noninf'] = int(sum(c[2] < .02 for c in e['label_loss']))
        if s in EXTRA + ['I_II_III_V2']:
            d = A[a][s] - A[a]['I_II_V2']
            e['gain_vs_I_II_V2'] = {'super': ci(d[groups['super']].mean(0)), 'p_super': pval(d[groups['super']].mean(0)),
                                     'LVH': ci(d[L('sub:LVH')]), 'STD': ci(d[L('form:STD_')])}
        # PTB Diagnostic, MI vs healthy, raw and per-record mean removed; anterior vs inferior MI
        mi = pt.mi.values; ai = pt.terr.isin(['ant', 'inf']).values
        for kind in ('ptb_raw', 'ptb_mean'):
            e[kind] = ci(np.mean([wauc(WP, mi, R[a, s, k][kind][:, L('super:MI')]) for k in (0, 1)], 0))
            sc = [R[a, s, k][kind][:, L('sub:AMI')] - R[a, s, k][kind][:, L('sub:IMI')] for k in (0, 1)]
            e[kind + '_ant_vs_inf'] = ci(np.mean([wauc(WP[:, ai], (pt.terr.values == 'ant')[ai], v[ai]) for v in sc], 0))

# ---------------- lead dropout and masked inference
for a in ARCHS:
    for mode, pat in (('dropout', 'runs_ablation/{a}__dropout__s{k}.npz'), ('masked', RUNS + '/masked__{a}__s{k}.npz')):
        fs = [pat.format(a=a, k=k) for k in (0, 1)]
        if not all(map(os.path.exists, fs)): print('missing', fs); continue
        D = [dict(np.load(f)) for f in fs]; o = out[a][mode] = {}
        S = {s: per_label([d['test__' + s] for d in D])[groups['super']].mean(0) for s in MAIN}
        for s in MAIN: o[s] = {'super': ci(S[s])} | ({'loss_super': ci(S['12'] - S[s])} if s != '12' else {})
        r = [out[a][s]['loss_super'][0] for s in MAIN[1:]]; m = [o[s]['loss_super'][0] for s in MAIN[1:]]
        o['corr_with_retrained'] = float(np.corrcoef(r, m)[0, 1]); o['max_abs_diff'] = float(np.max(np.abs(np.subtract(r, m))))

# ---------------- Chapman: 20 conditions, one SNOMED-CT code each (AF and flutter merged), fixed before testing
CH = [('AF or flutter', ['rhythm:AFIB', 'rhythm:AFLT'], ['164889003', '164890007']), ('Sinus tachycardia', ['rhythm:STACH'], ['427084000']),
      ('Sinus bradycardia', ['rhythm:SBRAD'], ['426177001']), ('Sinus arrhythmia', ['rhythm:SARRH'], ['427393009']),
      ('Sinus rhythm', ['rhythm:SR'], ['426783006']), ('Paced rhythm', ['rhythm:PACE'], ['10370003']),
      ('First-degree AV block', ['form:1AVB'], ['270492004']), ('Left anterior fascicular block', ['form:LAFB'], ['445118002']),
      ('Premature ventricular complex', ['form:PVC'], ['427172004']), ('Premature atrial complex', ['form:PAC'], ['284470004']),
      ('Long QT', ['form:LNGQT'], ['111975006']), ('Abnormal Q wave', ['form:QWAVE'], ['164917005']),
      ('ST depression', ['form:STD_'], ['429622005']), ('T-wave inversion', ['form:INVT'], ['59931005']),
      ('Low QRS voltage', ['form:LVOLT'], ['251146004']), ('Complete LBBB', ['sub:CLBBB'], ['733534002']),
      ('Complete RBBB', ['sub:CRBBB'], ['713427006']), ('Incomplete RBBB', ['sub:IRBBB'], ['713426002']),
      ('LV hypertrophy', ['sub:LVH'], ['164873001']), ('Nonspecific intraventricular conduction delay', ['sub:IVCD'], ['698252002'])]
if os.path.exists('data/chapman/chapman_headers.csv') and ('resnet', '12', 0) in R and 'chapman' in R['resnet', '12', 0]:
    H = pd.read_csv('data/chapman/chapman_headers.csv'); ok = R['resnet', '12', 0]['chapman_ok']; H = H[ok].reset_index(drop=True)
    dx = H.dx.fillna('').str.split(',').map(set)
    yc = np.stack([dx.map(lambda d: bool(d & set(c))).values for _, _, c in CH], 1)
    ycn = dx.map(lambda d: d == {'426783006'}).values
    rr = np.random.default_rng(3); WC = np.vstack([np.ones(len(H), np.uint8)] + [np.bincount(rr.integers(0, len(H), len(H)), minlength=len(H)).astype(np.uint8) for _ in range(2000)])
    yx = np.stack([y[:, [L(c) for c in cols]].any(1) for _, cols, _ in CH], 1)
    score = lambda p, cols: p[:, [L(c) for c in cols]].max(1)
    out['chapman_conditions'] = [{'name': n, 'ptbxl': cols, 'snomed': c, 'n_chapman': int(yc[:, i].sum()), 'n_ptbxl_test': int(yx[:, i].sum())} for i, (n, cols, c) in enumerate(CH)]
    out['chapman_n'] = int(len(H)); out['chapman_normal'] = int(ycn.sum())
    for a in ARCHS:
        C = {}
        for s in SETS:
            P = [R[a, s, k]['chapman'] for k in (0, 1)]
            C[s] = np.mean([waucs([(WC, yc[:, i], score(p, cols)) for i, (_, cols, _) in enumerate(CH)]) for p in P], 0)
            e = out[a][s]; e['chapman'] = ci(C[s].mean(0)); e['chapman_label_auc'] = [round(float(v), 4) for v in C[s][:, 0]]
            e['chapman_detect'] = ci(np.mean([wauc(WC, ~ycn, 1 - p[:, L('super:NORM')]) for p in P], 0))
            e['ptbxl_20'] = round(float(np.mean([np.mean([wauc(WX[:1], yx[:, i], score(R[a, s, k]['test'], cols))[0] for i, (_, cols, _) in enumerate(CH)]) for k in (0, 1)])), 4)
            if s != '12': e['chapman_loss'] = ci(C['12'].mean(0) - C[s].mean(0))
json.dump(out, open('paper_numbers.json', 'w'))

# ---------------- report
f3 = lambda c: f'{c[0]:.3f} ({c[1]:.3f} to {c[2]:.3f})'
for a in ARCHS:
    print(f'\n######## {a}')
    for s in SETS:
        e = out[a][s]; line = f"{s:11s} super {f3(e['super'])} seeds {e['seeds']} rhythm {e['rhythm'][0]:.3f} det {f3(e['detect'])}"
        if s != '12': line += f"\n{'':11s} loss {f3(e['loss_super'])}{' NI' if e['loss_super'][2] < .02 else ''} sub {f3(e['loss_sub'])} sigFDR {e['n_sig_fdr']} sigraw {e['n_sig_raw']} NIlabels {e['n_noninf']}"
        line += f"\n{'':11s} PTB raw {f3(e['ptb_raw'])} mean {f3(e['ptb_mean'])} ant/inf raw {f3(e['ptb_raw_ant_vs_inf'])} mean {f3(e['ptb_mean_ant_vs_inf'])}"
        if 'chapman' in e: line += f"\n{'':11s} Chapman {f3(e['chapman'])} det {f3(e['chapman_detect'])} PTB-XL same 20 {e['ptbxl_20']:.3f}" + (f" loss {f3(e['chapman_loss'])}" if s != '12' else '')
        if 'gain_vs_I_II_V2' in e: g = e['gain_vs_I_II_V2']; line += f"\n{'':11s} gain vs I,II,V2 super {f3(g['super'])} p {g['p_super']:.3f} LVH {f3(g['LVH'])} STD {f3(g['STD'])}"
        print(line)
    for mode in ('dropout', 'masked'):
        if mode in out[a]:
            o = out[a][mode]; print(f"{mode}: 12-lead {f3(o['12']['super'])}; r={o['corr_with_retrained']:.3f} maxdiff={o['max_abs_diff']:.3f}; " + '; '.join(f"{s} {f3(o[s]['loss_super'])}" for s in MAIN[1:]))
print('\nper-label loss (mean of the two networks; * = q<0.05 for both)')
rows = ['sub:AMI', 'sub:IMI', 'sub:LMI', 'super:MI', 'form:QWAVE', 'sub:ISCI', 'form:STD_', 'sub:LVH', 'sub:IRBBB', 'form:LAFB', 'sub:CRBBB', 'sub:CLBBB', 'form:1AVB', 'rhythm:AFIB', 'rhythm:STACH', 'rhythm:SARRH', 'form:PAC']
for c in rows:
    j = L(c); cells = []
    for s in MAIN[1:]:
        m = np.mean([out[a][s]['label_loss'][j][0] for a in ARCHS]); sig = all(out[a][s]['label_q'][j] < .05 and out[a][s]['label_loss'][j][0] > 0 for a in ARCHS)
        cells.append(f"{m:6.3f}{'*' if sig else ' '}")
    print(f"{c:13s} n={out['n_test'][c]:3d} " + ' '.join(cells))
for c in ('rhythm:SARRH', 'form:PAC'): print(c, '12-lead AUC', [out[a]['12']['label_auc'][L(c)] for a in ARCHS])
for c in ('sub:IMI', 'form:LAFB', 'sub:LMI'):
    print(c, 'loss CI on I / II:', [(a, out[a]['I']['label_loss'][L(c)], out[a]['II']['label_loss'][L(c)]) for a in ARCHS])
if 'chapman_conditions' in out:
    print('\nChapman conditions'); [print(' ', d) for d in out['chapman_conditions']]
    for a in ARCHS:
        i = [d['name'] for d in out['chapman_conditions']]
        print(a, 'LAFB on II / I', out[a]['II']['chapman_label_auc'][i.index('Left anterior fascicular block')], out[a]['I']['chapman_label_auc'][i.index('Left anterior fascicular block')],
              '| IRBBB 12 / II', out[a]['12']['chapman_label_auc'][i.index('Incomplete RBBB')], out[a]['II']['chapman_label_auc'][i.index('Incomplete RBBB')])

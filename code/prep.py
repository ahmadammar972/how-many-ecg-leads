"""Download PTB-XL (100 Hz) and the first 10 s of the PTB Diagnostic MI/healthy records; build arrays and labels.
Counts are checked against the paper (44 labels; 368 MI / 80 healthy records)."""
import ast, os, re, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.signal import resample_poly
B = 'https://physionet-open.s3.amazonaws.com/'
def get(u, rng=None):
    for k in range(6):
        try:
            h = {'User-Agent': 'python'}
            if rng: h['Range'] = f'bytes=0-{rng-1}'
            return urllib.request.urlopen(urllib.request.Request(B + u, headers=h), timeout=60).read()
        except Exception as e:
            err = e; time.sleep(1 + 2 * k)
    raise RuntimeError(f'{u}: {err}')
LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']

# ---------------- PTB-XL
os.makedirs('data', exist_ok=True)
for f, u in (('ptbxl_database.csv', 'ptb-xl/1.0.3/ptbxl_database.csv'), ('scp_statements.csv', 'ptb-xl/1.0.3/scp_statements.csv'), ('ptbdb_RECORDS', 'ptbdb/1.0.0/RECORDS')):
    if not os.path.exists('data/' + f): open('data/' + f, 'wb').write(get(u))
df = pd.read_csv('data/ptbxl_database.csv'); scp = pd.read_csv('data/scp_statements.csv', index_col=0)
N = len(df)
if not os.path.exists('data/ptbxl_x.npy'):
    X = np.zeros((N, 12, 1000), np.int16)
    def one(i):
        a = np.frombuffer(get('ptb-xl/1.0.3/' + df.filename_lr[i] + '.dat'), '<i2')
        assert a.size == 12000, df.filename_lr[i]
        X[i] = a.reshape(1000, 12).T
    t = time.time()
    with ThreadPoolExecutor(48) as ex:
        for k, _ in enumerate(ex.map(one, range(N))):
            if k % 4000 == 0: print('ptbxl', k, int(time.time() - t), 's', flush=True)
    np.save('data/ptbxl_x.npy', X)
codes = df.scp_codes.map(ast.literal_eval)
diag = scp[scp.diagnostic == 1]
sup = codes.map(lambda c: {diag.diagnostic_class[k] for k in c if k in diag.index})
sub = codes.map(lambda c: {diag.diagnostic_subclass[k] for k in c if k in diag.index})
rhy = [k for k in scp.index[scp.rhythm == 1]]
cols = {}
for k in ['NORM', 'MI', 'STTC', 'CD', 'HYP']: cols['super:' + k] = sup.map(lambda s: k in s)
for k in sorted(set(diag.diagnostic_subclass)):
    v = sub.map(lambda s: k in s)
    if v.sum() >= 50: cols['sub:' + k] = v
for k in rhy:
    v = codes.map(lambda c: k in c)
    if v.sum() >= 50: cols['rhythm:' + k] = v
for k in ['1AVB', 'LAFB', 'PVC', 'PAC', 'QWAVE', 'LNGQT', 'INVT', 'STD_', 'LVOLT']: cols['form:' + k] = codes.map(lambda c: k in c)
Y = pd.DataFrame(cols).astype(np.uint8)
Y.to_csv('data/ptbxl_y.csv', index=False)
meta = pd.DataFrame({'ecg_id': df.ecg_id, 'patient': df.patient_id.astype(int), 'fold': df.strat_fold,
                     'norm_only': [s == {'NORM'} for s in sup], 'has_super': [len(s) > 0 for s in sup]})
meta.to_csv('data/ptbxl_meta.csv', index=False)
g = Y.columns.str.split(':').str[0]
print('labels', Y.shape[1], g.value_counts().to_dict(), 'test', (meta.fold == 10).sum(), meta.patient[meta.fold == 10].nunique())
t10 = (meta.fold == 10).values
print({k: int(Y[k][t10].sum()) for k in ['super:MI', 'form:STD_', 'form:LAFB', 'sub:LVH', 'sub:IMI', 'sub:AMI'] if k in Y})

# ---------------- PTB Diagnostic
recs = open('data/ptbdb_RECORDS').read().split()
with ThreadPoolExecutor(24) as ex: hea = list(ex.map(lambda r: get(f'ptbdb/1.0.0/{r}.hea').decode('latin1'), recs))
rows = []
for r, h in zip(recs, hea):
    f = lambda p: (re.search(p, h) or [None, ''])[1].strip()
    d = f(r'Reason for admission:(.*)'); loc = f(r'Acute infarction \(localization\):(.*)')
    rows.append((r, r.split('/')[0], d, loc))
pt = pd.DataFrame(rows, columns=['rec', 'patient', 'dx', 'loc'])
hdr = dict(zip(recs, hea))
pt['mi'] = pt.dx.str.contains('Myocardial infarction', case=False); pt['healthy'] = pt.dx.str.contains('Healthy control', case=False)
pt = pt[pt.mi | pt.healthy].reset_index(drop=True)
L = pt['loc'].str.lower()
pt['terr'] = np.where(pt.mi & L.str.startswith('antero') | pt.mi & L.str.startswith('anterior'), 'ant', np.where(pt.mi & L.str.startswith('infer'), 'inf', ''))
print('PTB MI', pt.mi.sum(), pt.patient[pt.mi].nunique(), 'healthy', pt.healthy.sum(), pt.patient[pt.healthy].nunique(), pt.terr.value_counts().to_dict())
print(L[pt.mi].value_counts().to_dict())
def two(i):
    h = hdr[pt.rec[i]].splitlines(); n = int(h[0].split()[1])
    sig = [l.split() for l in h[1:n + 1]]; d = [s for s in sig if s[0].endswith('.dat')]
    assert len(d) == 12 and h[0].split()[2] == '1000' and [s[-1].lower() for s in d] == [l.lower() for l in LEADS], pt.rec[i]
    gain = np.array([float(re.match(r'[\d.]+', s[2])[0]) for s in d])
    a = np.frombuffer(get(f'ptbdb/1.0.0/{pt.rec[i]}.dat', 10000 * 24), '<i2').reshape(-1, 12).T / gain[:, None]
    return resample_poly(a, 1, 10, axis=1, padtype='mean').astype(np.float32)
with ThreadPoolExecutor(24) as ex: P = np.stack(list(ex.map(two, range(len(pt)))))
np.save('data/ptbdb_x.npy', P); pt.to_csv('data/ptbdb_meta.csv', index=False)
hm = P[pt.healthy].mean(axis=(0, 2)); print('healthy mean offset mV', dict(zip(LEADS, hm.round(2))), P.shape)
X = np.load('data/ptbxl_x.npy', mmap_mode='r')[t10 & meta.norm_only.values]; print('PTB-XL normal offset mV', dict(zip(LEADS, (X.mean(axis=(0, 2)) / 1000).round(3))))

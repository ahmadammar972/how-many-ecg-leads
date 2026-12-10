"""Download Chapman-Shaoxing-Ningbo (PhysioNet ecg-arrhythmia 1.0.0): headers first (step 'hea'), then signals (step 'sig').
Signals: 12 x 5000 at 500 Hz, divided by the header gain to mV, resampled to 100 Hz as for PTB Diagnostic."""
import os, sys, io, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, scipy.io
from scipy.signal import resample_poly
B = 'https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/'
D = 'data/chapman/'
def get(u):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(B + u, headers={'User-Agent': 'python'}), timeout=60).read()
        except Exception as e: err = e; time.sleep(1 + 2 * k)
    raise RuntimeError(f'{u}: {err}')
recs = sorted(l.split()[1][:-4] for l in open(D + 'SHA256SUMS.txt') if l.split()[1].endswith('.hea'))
if sys.argv[1] == 'hea':
    import pickle
    if os.path.exists(D + 'headers.pkl'): H = pickle.load(open(D + 'headers.pkl', 'rb'))
    else:
        with ThreadPoolExecutor(48) as ex: H = list(ex.map(lambda r: get(r + '.hea').decode('latin1'), recs))
        pickle.dump(H, open(D + 'headers.pkl', 'wb'))
    rows = []
    for r, h in zip(recs, H):
        dx = re.search(r'#Dx:\s*(.*)', h); age = re.search(r'#Age:\s*(.*)', h); sex = re.search(r'#Sex:\s*(.*)', h)
        g = [(l.split() + ['', '', ''])[2] for l in h.splitlines()[1:13]]
        rows.append((os.path.basename(r), r, dx[1].strip() if dx else '', age[1].strip() if age else '', sex[1].strip() if sex else '', ';'.join(g), h.splitlines()[0]))
    pd.DataFrame(rows, columns=['rec', 'path', 'dx', 'age', 'sex', 'gains', 'line0']).to_csv(D + 'chapman_headers.csv', index=False)
    print(len(rows), 'headers')
else:
    M = pd.read_csv(D + 'chapman_headers.csv')
    X = np.full((len(M), 12, 1000), np.nan, np.float32)
    def one(i):
        try:
            v = scipy.io.loadmat(io.BytesIO(get(M.path[i] + '.mat')))['val'].astype(np.float64)
            g = np.array([float(re.match(r'[\d.]+', s)[0]) for s in M.gains[i].split(';')])
            if v.shape != (12, 5000): return f'{M.rec[i]} shape {v.shape}'
            X[i] = resample_poly(v / g[:, None], 1, 5, axis=1, padtype='mean')
        except Exception as e: return f'{M.rec[i]} {e}'
    t = time.time()
    with ThreadPoolExecutor(48) as ex: bad = [b for b in ex.map(one, range(len(M))) if b]
    print('failed', bad, int(time.time() - t), 's')
    np.save(D + 'chapman_x.npy', X)

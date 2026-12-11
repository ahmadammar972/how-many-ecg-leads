# How Many ECG Leads Are Enough? Code, results, and online material

This repository accompanies the paper *How Many ECG Leads Are Enough? Deep Networks, Interpretable Templates, and a Training-Free Reader, From Benchmark to Wearable Patch* by A. Mousa and K. Elgazzar (Ontario Tech University). The paper is submitted to the IEEE Journal of Biomedical and Health Informatics.

The paper cites tables and figures numbered S1–S14 and S1–S6. They are in [`online_material/Online_Material.pdf`](online_material/Online_Material.pdf).

## Contents

| Folder | What it holds |
|---|---|
| [`online_material/`](online_material/) | Extended tables and figures (Tables S1–S14, Figs. S1–S6), with their LaTeX source |
| [`code/`](code/) | Data preparation, training, ablations and statistics for the deep networks (PyTorch) |
| [`results/`](results/) | Every deep-network number in the paper (`paper_numbers.json`, `paper_numbers_report.txt`) and all training logs |
| [`reader/`](reader/) | Lead-set benchmark of the rule-based reader: per-record outputs (JSON lines), the analysis script and its output |
| [`demo/`](demo/) | The patch and phone app: screenshots of the simulator recordings and of PTB-XL playback |

Test-set predictions of all 56 network runs (48 retrained, 8 ablation) and 4 masked-inference outputs are attached to the [v1.0 release](../../releases/tag/v1.0) as `predictions.zip`. Each `.npz` file holds sigmoid outputs for the 44 labels on the PTB-XL test fold, PTB Diagnostic (raw and mean-removed) and Chapman.

## Reproducing the deep-network results

Developed with Python 3, PyTorch 2, NumPy 2, pandas, SciPy and scikit-learn (see `requirements.txt`). A GPU is used automatically if present; each run takes a few minutes on a GPU and about 25 min on an 8-core CPU.

```bash
pip install -r requirements.txt
cd code
python prep.py                                   # PTB-XL + PTB Diagnostic from PhysioNet into data/
python prep_chapman.py hea && python prep_chapman.py sig   # Chapman-Shaoxing-Ningbo
bash run_server.sh                               # 2 networks x 12 lead sets x 2 seeds (resumable)
bash run_ablation.sh                             # lead dropout and plain 12-lead networks
python masked.py                                 # masked inference with the 12-lead networks
RUNS=runs python analyze_paper.py                # every number in the paper -> paper_numbers.json
python make_figures.py figures                   # figures with network results
```

To check the statistics without training, unzip `predictions.zip` into `code/runs_final` and `code/runs_ablation`, run the two `prep` scripts for the labels, then run `analyze_paper.py`.

**Protocol, fixed before any test result was seen:**
- **Data:** PTB-XL folds 1–8 for training, 9 for validation, 10 for testing. Inputs are at 100 Hz in mV, with each lead z-scored using training-fold statistics.
- **Training:** one random 2.5 s crop per record per epoch, binary cross-entropy over 44 labels, AdamW (weight decay 0.01), a one-cycle learning rate (maximum 3e-3), batch size 128, gradient clipping 1.0, 20 epochs. The checkpoint with the best superclass macro-AUC on fold 9 is kept.
- **Testing:** seven 2.5 s windows at a 1.25 s stride, averaged over each record.
- **Statistics:** two seeds per network. Paired patient-level bootstrap with 1,000 replicates for PTB-XL, 2,000 for PTB Diagnostic and 200 for Chapman (by record). Non-inferiority margin 0.02; Benjamini–Hochberg correction across the 44 labels.

## Rule-based reader and patch

The reader runs inside the authors' Flutter app (`ecg_ble`). [`reader/leadset_bench_test.dart`](reader/leadset_bench_test.dart) is the benchmark harness used for Table III and Tables S11–S14; it needs the app's source, which is not part of this release. [`reader/analyze.py`](reader/analyze.py) recomputes every reader AUC and paired bootstrap interval from the included JSON-lines outputs:

| File | Condition |
|---|---|
| `clean` | PTB-XL as recorded |
| `noise` | with the patch's measured noise added |
| `drop` | noise plus 13% packet loss |
| `fs250` | 250 samples/s |
| `skip8` | the firmware's 7-of-8 sampling |

The Gaussian-template models (GaussScore, GaussLinear, GaussBoost) are not part of this release.

## Data

All datasets are public on PhysioNet and are downloaded by the prep scripts rather than redistributed:

- PTB-XL v1.0.3
- PTB Diagnostic ECG Database
- Chapman-Shaoxing-Ningbo (ecg-arrhythmia v1.0.0)
- LUDB v1.0.1

No person was recorded for this work. The patch recordings come from an ECG patient simulator.

## License

The code is under the MIT License (see `LICENSE`). The datasets keep their own PhysioNet licenses.

"""Redraw the figures that contain deep-network results, from paper_numbers.json.
GaussBoost and GaussLinear values are not recomputed here: they are copied from the paper's Table II and Table S2."""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
OUT = sys.argv[1] if len(sys.argv) > 1 else '../submission/figures'
N = json.load(open('paper_numbers.json'))
SETS = ['6limb', '6chest', 'I_II_III_V2', 'I_II_V2', 'I_II', 'I_V2', 'II', 'I']
XT = ['6 limb\nI–aVF', '6 chest\nV1–V6', '4 leads\nI, II, III, V2', '3 leads\nI, II, V2', '2 leads\nI, II', '2 leads\nI, V2', '1 lead\nII', '1 lead\nI']
HEAD = ['6 limb', '6 chest', 'I, II, III, V2', 'I, II, V2', 'I, II', 'I, V2', 'II', 'I']
# from the paper (Gaussian-template models were not rerun): loss and 95% CI
GB = [(.033, .028, .039), (.027, .022, .032), (.025, .021, .030), (.028, .023, .033), (.043, .037, .049), (.075, .067, .084), (.084, .075, .094), (.098, .089, .108)]
GB1 = [(.028, .023, .033), (.029, .023, .034), (.017, .014, .021), (.019, .016, .023), (.032, .027, .038), (.068, .060, .077), (.078, .068, .086), (.090, .081, .099)]
GL = [.875 - v for v in (.850, .853, .847, .844, .837, .809, .793, .794)]
C = {'resnet': '#1f5fbf', 'inception': '#7fa8e0', 'gb': '#12a36b', 'gl': '#8fd6b4'}

def bars(ax, x, c, color, marker, filled=True, label=None):
    ax.errorbar(x, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt=marker, color=color, mfc=color if filled else 'white', ms=4.5, lw=1.6, capsize=0, label=label)
def frame(ax):
    ax.axhline(.02, ls='--', c='k', lw=.8); ax.text(7.45, .0215, 'non-inferiority margin 0.02', ha='right', va='bottom', fontsize=7)
    ax.set_xticks(range(8)); ax.set_xticklabels(XT, fontsize=7); ax.set_ylabel('Superclass macro-AUC lost vs 12 leads'); ax.set_ylim(0, .12)
    ax.grid(axis='y', lw=.4, alpha=.5)

# Fig. S5: loss by lead set
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, s in enumerate(SETS):
    bars(ax, i - .27, N['resnet'][s]['loss_super'], C['resnet'], 'o', label='ResNet' if i == 0 else None)
    bars(ax, i - .09, N['inception'][s]['loss_super'], C['inception'], 's', label='InceptionTime' if i == 0 else None)
    bars(ax, i + .09, GB[i], C['gb'], '^', label='GaussBoost' if i == 0 else None)
    ax.plot(i + .27, GL[i], 'D', color=C['gl'], ms=4.5, label='GaussLinear (point estimate)' if i == 0 else None)
frame(ax); ax.legend(ncol=4, frameon=False, loc='upper left', fontsize=7); fig.tight_layout(); fig.savefig(f'{OUT}/fig2_auc_loss_by_lead_set.pdf'); plt.close(fig)

# Fig. S1: lead-information ablation
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, s in enumerate(SETS):
    bars(ax, i - .3, N['resnet'][s]['loss_super'], C['resnet'], 'o', True, 'ResNet, retrained per lead set' if i == 0 else None)
    bars(ax, i - .18, N['resnet']['dropout'][s]['loss_super'], C['resnet'], 'o', False, 'ResNet, one model, lead dropout' if i == 0 else None)
    bars(ax, i - .06, N['inception'][s]['loss_super'], C['inception'], 's', True, 'InceptionTime, retrained per lead set' if i == 0 else None)
    bars(ax, i + .06, N['inception']['dropout'][s]['loss_super'], C['inception'], 's', False, 'InceptionTime, one model, lead dropout' if i == 0 else None)
    bars(ax, i + .18, GB[i], C['gb'], '^', True, 'GaussBoost, retrained per lead set' if i == 0 else None)
    bars(ax, i + .3, GB1[i], C['gb'], '^', False, 'GaussBoost, one model, masked' if i == 0 else None)
frame(ax); ax.legend(ncol=3, frameon=False, loc='upper left', fontsize=6.5); fig.tight_layout(); fig.savefig(f'{OUT}/fig3_lead_ablation.pdf'); plt.close(fig)

# Fig. 4: per-diagnosis loss, mean of the two networks; bold if significant for both after BH correction
ROWS = [('sub:AMI', 'Anterior MI'), ('sub:IMI', 'Inferior MI'), ('sub:LMI', 'Lateral MI'), ('super:MI', 'MI (superclass)'), ('form:QWAVE', 'Pathological Q waves'),
        ('sub:ISCI', 'Inferior ischemia'), ('form:STD_', 'ST depression'), ('sub:LVH', 'LV hypertrophy'), ('sub:IRBBB', 'Incomplete RBBB'),
        ('form:LAFB', 'Left anterior fasc. block'), ('sub:CRBBB', 'Complete RBBB'), ('sub:CLBBB', 'Complete LBBB'), ('form:1AVB', '1st-degree AV block'),
        ('rhythm:AFIB', 'Atrial fibrillation'), ('rhythm:STACH', 'Sinus tachycardia')]
lab = N['labels']; V = np.zeros((len(ROWS), 8)); B = np.zeros_like(V, bool)
for r, (c, _) in enumerate(ROWS):
    j = lab.index(c)
    for k, s in enumerate(SETS):
        V[r, k] = np.mean([N[a][s]['label_loss'][j][0] for a in ('resnet', 'inception')])
        B[r, k] = all(N[a][s]['label_q'][j] < .05 and N[a][s]['label_loss'][j][0] > 0 for a in ('resnet', 'inception'))
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.imshow(np.clip(V, 0, .25), cmap='Reds', vmin=0, vmax=.3, aspect='auto')
for r in range(len(ROWS)):
    for k in range(8):
        v = V[r, k]; t = '0' if round(v, 2) <= 0 else f'{v:.2f}'
        ax.text(k, r, t, ha='center', va='center', fontsize=7, fontweight='bold' if B[r, k] else 'normal', color='white' if v > .15 else 'black')
ax.set_xticks(range(8)); ax.set_xticklabels(HEAD, fontsize=7); ax.xaxis.tick_top(); ax.set_xlabel('Leads kept'); ax.xaxis.set_label_position('top')
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([f"{n} (n={N['n_test'][c]})" for c, n in ROWS], fontsize=7)
ax.set_xticks(np.arange(-.5, 8), minor=True); ax.set_yticks(np.arange(-.5, len(ROWS)), minor=True)
ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='both', length=0)
for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(); fig.savefig(f'{OUT}/fig4_per_diagnosis_loss.pdf'); plt.close(fig)
print('figures written to', OUT)

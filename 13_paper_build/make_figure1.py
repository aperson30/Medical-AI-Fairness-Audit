#!/usr/bin/env python3
"""Figure 1 (Round 2): recall at the argmax decision moves; discrimination does not.

Every plotted value is READ from the output of the executed notebook, code/14_round2/O_stats.json (analysis O v2; CLIP ViT-L/14, primary cohort,
5 seeds); nothing is typed in by hand. Left: class recall at the argmax decision rule
(Section 2 of that notebook's printed tables). Right: sensitivity at a fixed 20%
false-positive rate, one-vs-rest (Section 4). Under each method: overall dark-skin
accuracy and AUC (Section 2), the aggregates an audit would normally report.
"""
import json, re, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import os
ROOTP = next(p for p in ('code/14_round2', '14_round2', '../14_round2') if os.path.exists(os.path.join(p, 'O_stats.json')))
OS = json.load(open(os.path.join(ROOTP, 'O_stats.json')))
os.makedirs('figures', exist_ok=True)
def g(arm, met): return OS[f'clip|{arm}|{met}']          # [estimate, lo, hi]

ARMS = [('R0 ERM, released budget', 'ERM\nreleased'),
        ('R1 Group DRO tone-only, released budget', 'DRO tone\nreleased'),
        ('T0 ERM', 'ERM\nconverged'),
        ('T1 class-weighted ERM', 'class-wt\nERM conv.'),
        ('T3 Group DRO tone-only', 'DRO tone\nconverged'),
        ('T4 Group DRO tone x class', 'DRO tone$\\times$\nclass conv.'),
        ('SMOTE_PLACEHOLDER1', ''),
        ('SMOTE_PLACEHOLDER2', '')]
ARMS = ARMS[:6] + [('S1 SMOTE as released', 'SMOTE\nas released'), ('S3 SMOTE within cell (LR engine)', 'SMOTE\nwithin cell')]
# R[a] = [nn, lo, hi, b, lo, hi, m, lo, hi, auc, overall]; O[a] = [b_rec, b_auc, b_sens, m_rec, m_auc, m_sens] (old layout, rebuilt from O)
R, O = {}, {}
for a, _ in ARMS:
    R[a] = [*g(a, 'nn'), *g(a, 'b'), *g(a, 'm'), g(a, 'macro_auc')[0], g(a, 'overall')[0]]
    O[a] = [g(a, 'b')[0], g(a, 'b_auc')[0], g(a, 'b_sens')[0], g(a, 'm')[0], g(a, 'm_auc')[0], g(a, 'm_sens')[0]]

COL = {'nn': '#7f8c8d', 'b': '#c0392b', 'm': '#1f4e8c'}
x = np.arange(len(ARMS)); w = 0.26
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.6})
fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=300, gridspec_kw=dict(width_ratios=[1.12, 1]))

for k, (key, lab, idx) in enumerate([('nn', 'Non-neoplastic', 0), ('b', 'Benign', 3), ('m', 'Malignant', 6)]):
    v = [R[a][idx] for a, _ in ARMS]
    axL.bar(x + (k - 1) * w, v, w, color=COL[key], label=lab, edgecolor='none')
    axL.errorbar(x + (k - 1) * w, v, yerr=[[R[a][idx] - R[a][idx + 1] for a, _ in ARMS], [R[a][idx + 2] - R[a][idx] for a, _ in ARMS]], fmt='none', ecolor='#222', elinewidth=0.5, capsize=0.8)
axL.set_xticks(x); axL.set_xticklabels([l for _, l in ARMS], fontsize=5.2)
axL.set_ylim(0, 1.2); axL.set_yticks([0, .2, .4, .6, .8, 1.0]); axL.set_ylabel('Class recall at the argmax decision', fontsize=6.6)
axL.set_title('(a) What the decision rule returns', fontsize=7.2, loc='left', pad=4)
for xi, (a, _) in zip(x, ARMS):
    axL.text(xi, -0.26, f'{R[a][10]:.2f}\n{R[a][9]:.2f}', ha='center', va='top', fontsize=5.4, color='#222')
axL.text(-0.55, -0.26, 'overall acc.\nAUC', ha='right', va='top', fontsize=5.4, color='#222')
axL.legend(fontsize=6, frameon=False, loc='upper left', ncol=3, handlelength=1, columnspacing=0.9, borderaxespad=0.1)
axL.spines[['top', 'right']].set_visible(False)

for k, (key, lab, idx) in enumerate([('b', 'Benign', 2), ('m', 'Malignant', 5)]):
    v = [O[a][idx] for a, _ in ARMS]
    axR.bar(x + (k - 0.5) * 0.36, v, 0.36, color=COL[key], label=lab, edgecolor='none')
    met = 'b_sens' if key == 'b' else 'm_sens'
    axR.errorbar(x + (k - 0.5) * 0.36, v, yerr=[[g(a, met)[0] - g(a, met)[1] for a, _ in ARMS], [g(a, met)[2] - g(a, met)[0] for a, _ in ARMS]], fmt='none', ecolor='#222', elinewidth=0.5, capsize=0.8)
axR.set_xticks(x); axR.set_xticklabels([l for _, l in ARMS], fontsize=4.3)
axR.set_ylim(0, 1.2); axR.set_yticks([0, .2, .4, .6, .8, 1.0]); axR.set_ylabel('Sensitivity at a fixed 20% false-positive rate', fontsize=6.6)
axR.set_title('(b) Discrimination at a matched operating point', fontsize=7.2, loc='left', pad=4)
axR.legend(fontsize=6, frameon=False, loc='upper left', ncol=2, handlelength=1, borderaxespad=0.1)
axR.spines[['top', 'right']].set_visible(False)

fig.tight_layout(w_pad=1.6)
fig.subplots_adjust(bottom=0.30)
fig.savefig('figures/Figure1.png', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.04)
fig.savefig('Figure1.png', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.04)
print('wrote figures/Figure1.png and Figure1.png')
for a, l in ARMS: print(f"{a[:44]:44s} recalls nn/b/m {R[a][0]:.3f}/{R[a][3]:.3f}/{R[a][6]:.3f} | overall {R[a][10]:.3f} AUC {R[a][9]:.3f} | sens@FPR20 b/m {O[a][2]:.3f}/{O[a][5]:.3f}")

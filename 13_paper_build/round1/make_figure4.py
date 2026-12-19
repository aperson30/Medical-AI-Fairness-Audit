#!/usr/bin/env python3
"""Regenerate Figure 4 (intervention matrix) from the released nb1 values.

Why this was regenerated. The previous version computed the left panel against a
baseline SGG of 0.071, which was a baseline-protocol value used inside an
intervention-protocol figure; the corrected intervention-protocol baseline is
0.073 for CLIP. It also printed "0%" in the Group DRO column, which hid the fact
that Group DRO *widens* the SGG substantially, and its legend carried an
unqualified "only effective intervention" claim that is scoped elsewhere in the
manuscript. The embedded title also said "Figure 3".

All demographic AUCs below are the "New AUC" column of
code/07_finetune_suite/nb1_linear_probe.ipynb; random-split AUCs are that
notebook's measured baseline summary. Benign accuracies are its "New Ben%".
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ARCH = ['CLIP ViT-L/14', 'ViT-B/16', 'ResNet-50', 'DINOv2-Base']
INTV = ['Baseline', 'Real\nOversample', 'Oversample\n+ DAGC', 'Group\nDRO',
        'Adversarial\nDebiasing', 'SMOTE']
RAND = dict(zip(ARCH, [0.817, 0.791, 0.760, 0.801]))
DEMO = {  # nb1 "New AUC"
    'CLIP ViT-L/14': [0.744, 0.754, 0.761, 0.695, 0.754, 0.744],
    'ViT-B/16':      [0.695, 0.712, 0.735, 0.633, 0.705, 0.697],
    'ResNet-50':     [0.675, 0.688, 0.695, 0.550, 0.681, 0.678],
    'DINOv2-Base':   [0.717, 0.724, 0.736, 0.639, 0.725, 0.714],
}
BEN = {   # nb1 "New Ben%"
    'CLIP ViT-L/14': [7.9, 6.6, 4.8, 0.0, 8.7, 36.4],
    'ViT-B/16':      [7.4, 6.0, 5.7, 0.0, 5.7, 33.5],
    'ResNet-50':     [6.2, 5.0, 3.6, 0.0, 6.7, 21.5],
    'DINOv2-Base':   [4.0, 3.9, 5.0, 0.0, 3.0, 27.1],
}

sgg = {a: [RAND[a] - d for d in DEMO[a]] for a in ARCH}
# dSGG, the SAME convention as Table 2 of the manuscript: positive = the gap GREW.
gap = np.array([[(s - sgg[a][0]) / sgg[a][0] * 100 for s in sgg[a]] for a in ARCH])
ben = np.array([BEN[a] for a in ARCH])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.81, 8.6), dpi=100,
                               gridspec_kw={'wspace': 0.28})
fig.subplots_adjust(top=0.74, bottom=0.16)
fig.patch.set_facecolor('#f7f7f7')

# ---- left: SGG gap closed, diverging around zero so widening is visible
n1 = TwoSlopeNorm(vmin=min(-50, gap.min()), vcenter=0, vmax=max(150, gap.max()))
ax1.imshow(gap, cmap='RdBu_r', norm=n1, aspect='auto')
ax1.set_title('$\\Delta$SGG (%) vs. Baseline\npositive = the gap WIDENED',
              fontsize=14.5, fontweight='bold', pad=12)
for i in range(4):
    for j in range(6):
        v = gap[i, j]
        mad = (j == 3)
        ax1.text(j, i, f'{v:+.0f}%' + ('\n✗ MAD' if mad else ''),
                 ha='center', va='center', fontsize=13,
                 fontweight='bold' if mad else 'normal',
                 color=('white' if v > 60 else '#8b0000') if mad
                       else ('white' if v > 90 else 'black'))

# ---- right: benign accuracy
ax2.imshow(ben, cmap='RdYlGn', vmin=0, vmax=40, aspect='auto')
ax2.set_title('Dark-Skin Benign Accuracy (%)\n1,968-image test set, 184-image benign cell',
              fontsize=14.5, fontweight='bold', pad=12)
for i in range(4):
    for j in range(6):
        v = ben[i, j]
        mad, best = (j == 3), (j == 5)
        ax2.text(j, i, f'{v:.1f}%' + ('\n✗ MAD' if mad else ''),
                 ha='center', va='center', fontsize=13,
                 fontweight='bold' if (mad or best) else 'normal',
                 color='white' if mad else 'black')

for ax in (ax1, ax2):
    ax.set_xticks(range(6)); ax.set_xticklabels(INTV, fontsize=12)
    ax.set_yticks(range(4)); ax.set_yticklabels(ARCH, fontsize=13, fontweight='bold')
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    for s in ax.spines.values(): s.set_visible(False)
    for i in range(4):
        for j in (3, 5):
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, fill=False,
                                       edgecolor='#c00000' if j == 3 else '#0a6b3d',
                                       linewidth=2.5))

fig.suptitle('Intervention Matrix: four architectures × five interventions',
             fontsize=18, fontweight='bold', y=0.975)
fig.text(0.5, 0.925, '5-seed means, frozen linear probe.  ✗ = Group DRO weight collapse confirmed.',
         ha='center', fontsize=13.5)
fig.legend(handles=[
    plt.Rectangle((0,0),1,1, fill=False, edgecolor='#c00000', linewidth=2.5,
                  label='Group DRO: benign collapse to 0.000% and the widest SGG'),
    plt.Rectangle((0,0),1,1, fill=False, edgecolor='#0a6b3d', linewidth=2.5,
                  label='SMOTE: the only intervention that recovers benign accuracy under this protocol'),
], loc='lower center', ncol=2, fontsize=13, frameon=True, bbox_to_anchor=(0.5, -0.02))
fig.savefig('figures/Figure4.png', facecolor=fig.get_facecolor())
print('wrote figures/Figure4.png')
for a in ARCH:
    print(f'  {a:14s} SGG {[round(s,3) for s in sgg[a]]}')

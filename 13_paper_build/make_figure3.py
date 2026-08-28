#!/usr/bin/env python3
"""Regenerate Figure 3 from the values reported in the manuscript.

Sources, all in the manuscript or supplement:
  Skin tone (Fitzpatrick17k) : Table 1 -- CLIP 0.071, ResNet-50 0.084 (5-seed means)
  Age (NIH ChestX-ray14)     : Table S2 -- CLIP 0.022, ResNet-50 0.022
  Sex (NIH ChestX-ray14)     : Section III-B -- CLIP 0.001, ResNet-50 0.017
The Fed-ISIC2019 "institution" group is removed: the released notebook shows the
mirror exposes one client id, so that split fell back to a random split.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

AXES  = ['Skin Tone\n(Fitzpatrick17k)', 'Age\n(NIH ChestX-ray14)', 'Sex\n(NIH ChestX-ray14)']
CLIP  = [0.071, 0.022, 0.001]
RES   = [0.084, 0.022, 0.017]
SIG   = ['sig', 'n.s.', 'n.s.']

BLUE, ORANGE = '#1f77b4', '#ff7f0e'
fig, ax = plt.subplots(figsize=(16.29, 8.825), dpi=200)
x = np.arange(len(AXES)); w = 0.36

ax.axvspan(-0.5, 0.5, color='#fdeaea', zorder=0)
b1 = ax.bar(x - w/2, CLIP, w, label='CLIP ViT-L/14', color=BLUE, zorder=3)
b2 = ax.bar(x + w/2, RES,  w, label='ResNet50',      color=ORANGE, zorder=3)

for bars, vals, col in ((b1, CLIP, BLUE), (b2, RES, ORANGE)):
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.0016, f'{v:.3f}',
                ha='center', va='bottom', fontsize=17, fontweight='bold', color=col, zorder=4)

top = max(max(CLIP), max(RES))
for i, s in enumerate(SIG):
    y = max(CLIP[i], RES[i]) + 0.010
    if s == 'sig':
        ax.text(i, y, '★ bootstrap 95% CI excludes 0', ha='center', fontsize=15,
                color='darkgreen', style='italic', zorder=4)
    else:
        ax.text(i, y, 'n.s.', ha='center', fontsize=15, color='grey', zorder=4)

ax.text(0, top*1.30, 'Largest gap\n(primary concern)', ha='center', fontsize=16,
        color='#b22222', style='italic', zorder=4)

ax.set_xticks(x); ax.set_xticklabels(AXES, fontsize=18)
ax.set_xlabel('Demographic Axis', fontsize=20, labelpad=12)
ax.set_ylabel('Source Generalization Gap (SGG)\nAUC(random) − AUC(demographic-aware)', fontsize=18)
ax.set_title('Source Generalization Gap Across Demographic Axes and Model Architectures\n'
             'Higher SGG = standard evaluation more overestimates real-world performance',
             fontsize=21, fontweight='bold', pad=18)
ax.set_ylim(0, top*1.45); ax.set_xlim(-0.5, len(AXES)-0.5)
ax.tick_params(axis='y', labelsize=16)
ax.grid(axis='y', linestyle='--', alpha=0.45, zorder=1)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.legend(fontsize=18, loc='upper right', frameon=True)
fig.tight_layout()
fig.savefig('figures/Figure3.png')
print('wrote figures/Figure3.png')

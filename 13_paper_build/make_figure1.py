#!/usr/bin/env python3
"""Regenerate Figure 1: the resolution mismatch.

Why this replaces the previous Figure 1. The old figure was a pipeline diagram of
the MAD Risk Score audit. That contribution is now reported as a negative result,
so the paper's first visual advertised the part of the work its argument does not
rest on. The figure below carries the thesis instead: the same runs, read at group
resolution and at cell resolution, give opposite verdicts.

Every value is the CLIP ViT-L/14 row of the held-out-pool protocol, taken verbatim
from Supplementary Table S8 (released notebook F2_heldout_pool_all_architectures):

    Baseline           demo AUC 0.734   benign 3.7%   non-neo 99.1%   malignant 21.6%
    Oversample + DAGC  demo AUC 0.614   benign 86.0%  non-neo 17.9%   malignant  3.9%

One protocol throughout, so no denominator is mixed inside the figure. This is the
configuration described in the Abstract and Section III-D, and it is the case the
title refers to.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ---- measured values (Supplementary Table S8, CLIP ViT-L/14) -----------------
AUC_BASE, AUC_INT = 0.734, 0.614
BEN_BASE, BEN_INT = 3.7, 86.0
NON_BASE, NON_INT = 99.1, 17.9
MAL_BASE, MAL_INT = 21.6, 3.9

INK   = '#1a1a1a'
GREY  = '#8a8a8a'
GOOD  = '#1b7a3d'
BAD   = '#b3121d'
PANEL = '#f4f4f4'
EDGE  = '#d0d0d0'

fig = plt.figure(figsize=(14.6, 4.35), dpi=200)
fig.patch.set_facecolor('white')

# =============================== TOP PANEL ====================================
ax1 = fig.add_axes([0.010, 0.03, 0.450, 0.945])
ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis('off')
ax1.add_patch(FancyBboxPatch((0.05, 0.15), 9.9, 9.7,
              boxstyle='round,pad=0.02,rounding_size=0.25',
              facecolor=PANEL, edgecolor=EDGE, linewidth=1.0))

ax1.text(0.45, 8.85, 'GROUP RESOLUTION', fontsize=12.5, fontweight='bold',
         color=INK, va='center')
ax1.text(0.45, 7.95, 'what a fairness audit reports for the dark-skin group',
         fontsize=9.8, color=GREY, va='center', style='italic')

# left metric: the number the fairness literature reports
ax1.text(1.65, 6.15, 'Minority-group\nbenign accuracy', fontsize=9.6, color=INK,
         ha='center', va='center', linespacing=1.45)
ax1.text(1.65, 4.15, f'{BEN_BASE}%', fontsize=17, color=GREY, ha='center', va='center')
ax1.annotate('', xy=(1.65, 2.62), xytext=(1.65, 3.42),
             arrowprops=dict(arrowstyle='-|>', color=GOOD, lw=2.1))
ax1.text(1.65, 1.85, f'{BEN_INT}%', fontsize=23, fontweight='bold',
         color=GOOD, ha='center', va='center')
ax1.text(1.65, 0.72, '23x improvement', fontsize=9.4, fontweight='bold',
         color=GOOD, ha='center', va='center')

# right metric: the aggregate
ax1.text(5.0, 6.15, 'Demographically-aware\nAUC', fontsize=9.6, color=INK,
         ha='center', va='center', linespacing=1.45)
ax1.text(5.0, 4.15, f'{AUC_BASE:.3f}', fontsize=17, color=GREY, ha='center', va='center')
ax1.annotate('', xy=(5.0, 2.62), xytext=(5.0, 3.42),
             arrowprops=dict(arrowstyle='-|>', color=GREY, lw=2.1))
ax1.text(5.0, 1.85, f'{AUC_INT:.3f}', fontsize=23, color=INK, ha='center', va='center')
ax1.text(5.0, 0.72, 'modest decline', fontsize=9.4, color=GREY,
         ha='center', va='center')

ax1.plot([6.95, 6.95], [0.85, 6.9], color=EDGE, lw=1.3)

# verdict
ax1.text(8.5, 5.35, 'AUDIT\nVERDICT', fontsize=9.6, color=INK, ha='center',
         va='center', linespacing=1.45, fontweight='bold')
ax1.add_patch(FancyBboxPatch((7.4, 2.35), 2.2, 1.5,
              boxstyle='round,pad=0.02,rounding_size=0.18',
              facecolor='#e3f2e8', edgecolor=GOOD, linewidth=1.6))
ax1.text(8.5, 3.1, 'BEST RESULT', fontsize=11.8, fontweight='bold',
         color=GOOD, ha='center', va='center')
ax1.text(8.5, 1.42, 'largest fairness gain\nof any intervention\ntested',
         fontsize=8.6, color=GREY, ha='center', va='center', linespacing=1.4)

# =============================== ARROW ========================================
axm = fig.add_axes([0.462, 0.03, 0.076, 0.945]); axm.set_xlim(0, 1)
axm.set_ylim(0, 1); axm.axis('off')
axm.annotate('', xy=(0.93, 0.5), xytext=(0.07, 0.5),
             arrowprops=dict(arrowstyle='-|>', color=INK, lw=2.4))
axm.text(0.5, 0.575, 'the same\nruns, one\nresolution\nfiner', fontsize=8.0, color=INK,
         ha='center', va='bottom', style='italic', linespacing=1.35)

# ============================== BOTTOM PANEL ==================================
ax2 = fig.add_axes([0.540, 0.03, 0.450, 0.945])
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis('off')
ax2.add_patch(FancyBboxPatch((0.05, 0.15), 9.9, 9.7,
              boxstyle='round,pad=0.02,rounding_size=0.25',
              facecolor=PANEL, edgecolor=EDGE, linewidth=1.0))

ax2.text(0.45, 9.1, 'CELL RESOLUTION', fontsize=12.5, fontweight='bold',
         color=INK, va='center')
ax2.text(0.45, 8.3, 'per-class accuracy inside that same group',
         fontsize=9.8, color=GREY, va='center', style='italic')

cells = [('Non-neoplastic', NON_BASE, NON_INT),
         ('Benign',         BEN_BASE, BEN_INT),
         ('Malignant',      MAL_BASE, MAL_INT)]
xs = [1.9, 5.0, 8.1]
BASE_Y, H = 2.75, 4.05

for (name, b, a), x in zip(cells, xs):
    ax2.text(x, 7.85, name, fontsize=10.4, fontweight='bold', color=INK,
             ha='center', va='center')
    # before / after bars
    for dx, val, col, lab in ((-0.62, b, GREY, 'before'), (0.62, a, GOOD if a > b else BAD, 'after')):
        h = H * val / 100.0
        ax2.add_patch(plt.Rectangle((x + dx - 0.38, BASE_Y), 0.76, h,
                      facecolor=col, edgecolor='none', alpha=0.95))
        ax2.text(x + dx, BASE_Y + h + 0.34, f'{val:.1f}%', fontsize=9.9,
                 fontweight='bold' if lab == 'after' else 'normal',
                 color=col if lab == 'after' else GREY, ha='center', va='bottom')
        ax2.text(x + dx, BASE_Y - 0.42, lab, fontsize=8.3, color=GREY,
                 ha='center', va='center')
    ax2.plot([x - 1.35, x + 1.35], [BASE_Y, BASE_Y], color=EDGE, lw=1.1)

# the punchline
ax2.add_patch(FancyBboxPatch((6.78, 0.55), 2.66, 1.15,
              boxstyle='round,pad=0.02,rounding_size=0.16',
              facecolor='#fbe9ea', edgecolor=BAD, linewidth=1.6))
ax2.text(8.11, 1.12, 'the class the audit\ncannot see', fontsize=9.0,
         fontweight='bold', color=BAD, ha='center', va='center', linespacing=1.4)

ax2.text(3.35, 1.12,
         'Detection of the class that determines whether\n'
         'a cancer is found falls from 21.6% to 3.9%, and no\n'
         'group-level instrument on the left records it.',
         fontsize=9.0, color=INK, ha='center', va='center', linespacing=1.55)

fig.savefig('figures/Figure1.png', dpi=200, facecolor='white',
            bbox_inches='tight', pad_inches=0.05)
print('figures/Figure1.png written')

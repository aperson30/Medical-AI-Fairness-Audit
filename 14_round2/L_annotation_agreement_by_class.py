# ============================================================
# Analysis L - Skin-tone annotation agreement BY DIAGNOSTIC CLASS (Round 2, R2.8)
#
# THE REVIEWER'S POINT (R2.8)
#   The ~45% disagreement in the manuscript is computed over ALL images called dark (FST V-VI) by either
#   annotator. It is not a measurement of disagreement inside the dark-skin BENIGN cell, yet the
#   manuscript applies that percentage to the benign cell the risk score reads. R2 asks for agreement
#   reported separately by diagnostic class, and for the cell itself.
#
# WHAT THIS NOTEBOOK MEASURES (Fitzpatrick17k, the two independent annotations
#   fitzpatrick_scale [the annotator scale used throughout the paper] and fitzpatrick_centaur)
#   1. Reproduces the pooled figures first (positive control): 15,230 rated by both, binary kappa 0.663,
#      2,540 dark by either, 1,387 by both, 730 annotator-only, 423 centaur-only (45.4% disputed).
#   2. The same quantities WITHIN each diagnostic class (non-neoplastic, benign, malignant), each with a
#      2,000-draw bootstrap 95% CI over images: n, dark-by-either, dark-by-both, % disputed, binary kappa,
#      six-level kappa (unweighted and quadratic), exact agreement.
#   3. The cell the experiments use: images the annotator scale calls dark AND benign. What fraction of
#      them does the second annotation also call dark (Wilson CI), and how many benign images does the
#      second annotation call dark that the annotator scale does not?
#   4. Is the disputed fraction in the benign class different from the other classes? (Fisher exact.)
#   SCIN is NOT run here: it uses a different (Monk, ordinal) scale and is reported separately as
#   ordinal agreement; it is not the same binary rate and must not be presented as reproducing it.
#
# ENVIRONMENT  Kaggle, CPU is enough. Attach Fitzpatrick17k only. No images are read.
# RUNTIME      ~2 min
# OUTPUT       L_annotation_by_class.csv, L_annotation_summary.json, L_summary.txt
# ============================================================

#### CELL 1
import os, math, json, warnings
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score
warnings.filterwarnings('ignore')

SEARCH_ROOTS = ['/kaggle/input', 'data', '.']
def find_csv(*must_have):
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root): continue
        for r, _, fs in os.walk(root):
            for f in fs:
                if not f.lower().endswith('.csv'): continue
                p = os.path.join(r, f)
                try: cols = set(pd.read_csv(p, nrows=1).columns)
                except Exception: continue
                if all(c in cols for c in must_have): return p
    return None

csv_path = find_csv('fitzpatrick_scale', 'fitzpatrick_centaur', 'three_partition_label')
assert csv_path, 'Fitzpatrick17k CSV with fitzpatrick_centaur not found - attach the dataset'
print('CSV:', csv_path)
df = pd.read_csv(csv_path)
df = df[df['three_partition_label'].isin(['non-neoplastic', 'benign', 'malignant'])].copy()
print('rows with a 3-class label:', len(df))
both = df[(df['fitzpatrick_scale'] > 0) & (df['fitzpatrick_centaur'] > 0)].copy()
both['a'] = both['fitzpatrick_scale'].astype(int); both['b'] = both['fitzpatrick_centaur'].astype(int)
both['dark_a'] = (both.a >= 5).astype(int); both['dark_b'] = (both.b >= 5).astype(int)
print('rated by both annotators:', len(both))

#### CELL 2   (statistics)
rng = np.random.RandomState(0); NBOOT = 2000

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)

def kappa_bin(x, y):
    """Cohen's kappa for two binary vectors, from the 2x2 counts (fast, bootstrappable)."""
    n = len(x)
    if n == 0: return float('nan')
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return float('nan') if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)

def disputed_frac(x, y):
    either = (x == 1) | (y == 1)
    return float(((x != y) & either).sum() / either.sum()) if either.sum() else float('nan')

def boot(fn, *arrs):
    n = len(arrs[0]); vals = []
    for _ in range(NBOOT):
        ix = rng.randint(0, n, n)
        v = fn(*[a[ix] for a in arrs])
        if not (isinstance(v, float) and math.isnan(v)): vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float('nan'), float('nan'))

def summarise(sub, label):
    xa, xb = sub.dark_a.values, sub.dark_b.values
    either = int(((xa == 1) | (xb == 1)).sum()); dboth = int(((xa == 1) & (xb == 1)).sum())
    a_only = int(((xa == 1) & (xb == 0)).sum()); b_only = int(((xa == 0) & (xb == 1)).sum())
    ci_k = boot(kappa_bin, xa, xb); ci_d = boot(disputed_frac, xa, xb)
    k6 = cohen_kappa_score(sub.a.values, sub.b.values)
    k6q = cohen_kappa_score(sub.a.values, sub.b.values, weights='quadratic')
    ci_k6 = boot(lambda p, q: cohen_kappa_score(p, q), sub.a.values, sub.b.values) if len(sub) < 3000 else (float('nan'), float('nan'))
    return dict(group=label, n_rated_both=len(sub), dark_by_either=either, dark_by_both=dboth,
                annotator_only=a_only, centaur_only=b_only,
                disputed_pct=100 * (either - dboth) / either if either else float('nan'),
                disputed_ci_lo=100 * ci_d[0], disputed_ci_hi=100 * ci_d[1],
                kappa_binary=kappa_bin(xa, xb), kappa_binary_ci_lo=ci_k[0], kappa_binary_ci_hi=ci_k[1],
                kappa_6level=float(k6), kappa_6level_quadratic=float(k6q),
                exact_agree_6level=float((sub.a.values == sub.b.values).mean()),
                within1_6level=float((np.abs(sub.a.values - sub.b.values) <= 1).mean()))

#### CELL 3   (run + print so every number can be READ)
lines = []
def P(s=''):
    print(s); lines.append(s)

rows = [summarise(both, 'ALL classes (pooled)')]
for cls in ['non-neoplastic', 'benign', 'malignant']:
    rows.append(summarise(both[both.three_partition_label == cls], cls))
res = pd.DataFrame(rows); res.to_csv('L_annotation_by_class.csv', index=False)

P('=== 1. POSITIVE CONTROL: pooled figures must match the manuscript ===')
r0 = rows[0]
P(f"rated by both {r0['n_rated_both']} [15230] | binary kappa {r0['kappa_binary']:.3f} [0.663] | dark by either {r0['dark_by_either']} [2540]"
  f" | both {r0['dark_by_both']} [1387] | annotator-only {r0['annotator_only']} [730] | centaur-only {r0['centaur_only']} [423]"
  f" | disputed {r0['disputed_pct']:.1f}% [45.4]")
assert r0['n_rated_both'] == 15230 and r0['dark_by_either'] == 2540 and r0['dark_by_both'] == 1387, 'pooled figures do not reproduce'

P('\n=== 2. BY DIAGNOSTIC CLASS (the quantity R2.8 asks for) ===')
for r in rows:
    P(f"{r['group']:22s} n={r['n_rated_both']:5d} | dark by either {r['dark_by_either']:4d} both {r['dark_by_both']:4d} "
      f"(annotator-only {r['annotator_only']}, centaur-only {r['centaur_only']}) | disputed {r['disputed_pct']:.1f}% "
      f"[{r['disputed_ci_lo']:.1f}, {r['disputed_ci_hi']:.1f}] | binary kappa {r['kappa_binary']:.3f} "
      f"[{r['kappa_binary_ci_lo']:.3f}, {r['kappa_binary_ci_hi']:.3f}] | 6-level kappa {r['kappa_6level']:.3f} "
      f"(quadratic {r['kappa_6level_quadratic']:.3f}), exact {r['exact_agree_6level']:.3f}, within-1 {r['within1_6level']:.3f}")

P('\n=== 3. THE CELL THE EXPERIMENTS USE: annotator-dark (FST V-VI) AND benign ===')
ben_all = df[df.three_partition_label == 'benign']
cell_all = ben_all[ben_all.fitzpatrick_scale >= 5]
P(f"annotator-dark benign images in the 3-class dataset: {len(cell_all)} (the experiments' cell; paper: 203)")
cell = both[(both.three_partition_label == 'benign') & (both.dark_a == 1)]
k_ret = int((cell.dark_b == 1).sum()); n_c = len(cell); lo, hi = wilson(k_ret, n_c)
P(f"  of those, rated by the second annotation: {n_c}; also called dark by the second annotation: {k_ret} "
  f"({100 * k_ret / n_c:.1f}%, Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}])")
P(f"  i.e. the second annotation REMOVES {n_c - k_ret} of {n_c} ({100 * (n_c - k_ret) / n_c:.1f}%) from the cell")
cen_only = both[(both.three_partition_label == 'benign') & (both.dark_a == 0) & (both.dark_b == 1)]
P(f"  benign images the second annotation calls dark but the annotator scale does not: {len(cen_only)}")
P(f"  benign cell size under the second annotation: {int(((both.three_partition_label=='benign') & (both.dark_b==1)).sum())} "
  f"(rated-by-both subset); under consensus (dark by both): {k_ret}")
unrated = int(len(cell_all) - n_c)
P(f"  annotator-dark benign images with no second rating: {unrated}")

P('\n=== 4. Is disputed membership different in the benign class? (Fisher exact, dark-by-either images) ===')
d_either = both[(both.dark_a == 1) | (both.dark_b == 1)].copy()
d_either['disputed'] = (d_either.dark_a != d_either.dark_b).astype(int)
for cls in ['benign', 'malignant', 'non-neoplastic']:
    inn = d_either[d_either.three_partition_label == cls]; out = d_either[d_either.three_partition_label != cls]
    tab = [[int(inn.disputed.sum()), int((1 - inn.disputed).sum())], [int(out.disputed.sum()), int((1 - out.disputed).sum())]]
    odds, p = fisher_exact(tab)
    P(f"  {cls:15s} vs the other two classes: disputed {tab[0][0]}/{sum(tab[0])} vs {tab[1][0]}/{sum(tab[1])} | OR {odds:.2f}, p = {p:.3g}")

json.dump(dict(by_class=rows, cell=dict(annotator_dark_benign_total=int(len(cell_all)), rated_by_both=int(n_c),
          also_dark_by_second=k_ret, wilson_lo=lo, wilson_hi=hi, second_only=int(len(cen_only)), unrated=unrated)),
          open('L_annotation_summary.json', 'w'), indent=2, default=float)
open('L_summary.txt', 'w').write('\n'.join(lines))
P('\nSaved L_annotation_by_class.csv, L_annotation_summary.json, L_summary.txt. Paste this whole output back.')

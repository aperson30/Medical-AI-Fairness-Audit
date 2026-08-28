# ============================================================
# Analysis J - PAD-UFES-20 under the clinically correct SCC mapping
#
# WHY THIS RUNS
#   The paper maps actinic keratosis (ACK) and squamous cell carcinoma (SCC)
#   to the non-neoplastic class to fit a three-class scheme. SCC is a
#   malignancy, so that assignment is clinically wrong. This notebook re-runs
#   PAD-UFES-20 with SCC mapped to malignant and reports both runs side by
#   side, from the same embeddings, in one process.
#
# WHAT IS AND IS NOT AT STAKE (asserted, not assumed, in CELL 4)
#   The benign minority cell is {NEV, SEK} under BOTH mappings. So
#   mu_cosine, n_minority, MAD_base, MAD_W and n_c/N_g are all invariant.
#   The prediction cannot move. Only the three-class training target moves,
#   so only the OBSERVED Group DRO outcome can move. That is what is tested.
#
# ENVIRONMENT   Kaggle, GPU T4, Internet ON
# DATASET       PAD-UFES-20  (e.g. mahdavi1202/skin-cancer, or any mirror
#               carrying metadata.csv with img_id / diagnostic / fitspatrick)
# RUNTIME       ~12-20 min, dominated by encoding 2,298 images once
# OUTPUT        J_pad_scc_relabel_results.csv  +  printed comparison table
# ============================================================

# ── CELL 1: imports and configuration ────────────────────────
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                       'transformers', 'torch', 'scikit-learn', '-q'])

import os, math, json, warnings, numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor
warnings.filterwarnings('ignore')

SEEDS        = [42, 0, 1, 7, 99]
DRO_ETA      = 0.1
EPOCHS       = 100
LR           = 1e-2
WD           = 1e-4
COLLAPSE_THR = 0.01      # minority group weight below this = weight collapse
TAU_BASE     = 0.086
TAU_W        = 0.131
BATCH        = 64

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}")


# ── CELL 2: locate the cohort ────────────────────────────────
def find_pad():
    """Return (csv_path, image_root). Searches Kaggle input for a metadata
    table that actually carries a diagnosis column AND a Fitzpatrick column;
    a CSV missing either is the wrong file and is skipped rather than used."""
    roots = []
    for base in ['/kaggle/input', '.', '..']:
        if os.path.isdir(base):
            for r, dirs, files in os.walk(base):
                if any(f.lower().endswith('.csv') for f in files):
                    roots.append(r)
    for r in roots:
        for f in os.listdir(r):
            if not f.lower().endswith('.csv'):
                continue
            p = os.path.join(r, f)
            try:
                head = pd.read_csv(p, nrows=5)
            except Exception:
                continue
            cols = [c.lower() for c in head.columns]
            has_dx  = any('diagn' in c or c == 'dx' for c in cols)
            has_fst = any(k in c for c in cols for k in ('fitzpatrick', 'fitspatrick', 'fst'))
            has_img = any(k in c for c in cols for k in ('img_id', 'img', 'image', 'file'))
            if has_dx and has_fst and has_img:
                return p, r
    raise FileNotFoundError(
        "PAD-UFES-20 metadata not found. Attach the dataset; the notebook "
        "needs a CSV with a diagnosis column, a Fitzpatrick column and an image-id column.")

CSV, IMG_ROOT = find_pad()
print(f"metadata: {CSV}\nimage root: {IMG_ROOT}")

df = pd.read_csv(CSV)
col = {c.lower(): c for c in df.columns}
def pick(keys):
    for k in keys:
        for lc, orig in col.items():
            if k in lc:
                return orig
    raise KeyError(keys)
C_IMG = pick(['img_id', 'image', 'file'])
C_DX  = pick(['diagn', 'dx'])
C_FST = pick(['fitspatrick', 'fitzpatrick', 'fst'])
print(f"columns -> img={C_IMG}  dx={C_DX}  fst={C_FST}")
print(df[C_DX].value_counts().to_string())


# ── CELL 3: the two label maps ───────────────────────────────
PAPER = {'NEV': 'benign', 'SEK': 'benign',
         'MEL': 'malignant', 'BCC': 'malignant',
         'ACK': 'non-neoplastic', 'SCC': 'non-neoplastic'}

# SCC is a squamous cell carcinoma and belongs with the malignancies.
# ACK (actinic keratosis) is a precursor lesion, not itself a malignancy,
# and stays where it is. Changing only the assignment that is wrong keeps
# the comparison a test of that assignment and nothing else.
CORRECTED = dict(PAPER, SCC='malignant')

CLASSES = ['benign', 'malignant', 'non-neoplastic']
CIDX = {c: i for i, c in enumerate(CLASSES)}


# ── CELL 4: build the cohort, and PROVE the invariance claim ─
d = df.copy()
d['dx'] = d[C_DX].astype(str).str.upper().str.strip()
d = d[d['dx'].isin(PAPER)].copy()

fst = pd.to_numeric(d[C_FST], errors='coerce')
d['skin'] = np.where(fst.isna(), 'unknown', np.where(fst <= 3, 'light', 'dark'))
d = d[d['skin'].isin(['light', 'dark'])].copy()

# resolve image paths once
index = {}
for r, _, files in os.walk(IMG_ROOT):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            index[f] = os.path.join(r, f)
            index[os.path.splitext(f)[0]] = os.path.join(r, f)

def resolve(name):
    name = str(name)
    if name in index:
        return index[name]
    for e in ('.jpg', '.jpeg', '.png', '.JPG', '.PNG'):
        if name + e in index:
            return index[name + e]
    return None

d['path'] = d[C_IMG].map(resolve)
missing = d['path'].isna().sum()
d = d[d['path'].notna()].copy()
print(f"resolved {len(d)} images ({missing} metadata rows had no file on disk)")

d['y_paper'] = d['dx'].map(PAPER).map(CIDX)
d['y_corr']  = d['dx'].map(CORRECTED).map(CIDX)

dark = d[d['skin'] == 'dark']
ben_paper = set(dark.loc[dark['y_paper'] == CIDX['benign'], 'path'])
ben_corr  = set(dark.loc[dark['y_corr']  == CIDX['benign'], 'path'])

# HARD ASSERTION. If this ever fails, the invariance argument in the paper
# is wrong and the run must stop rather than produce a comforting number.
assert ben_paper == ben_corr, (
    "benign minority cell is NOT invariant to the SCC mapping -- the paper's "
    f"invariance claim is false ({len(ben_paper)} vs {len(ben_corr)} images)")
print(f"\nOK  benign minority cell identical under both mappings: {len(ben_paper)} images")

n_dark   = len(dark)
n_benign = len(ben_paper)
nc_ng    = n_benign / n_dark
n_maj    = int((d['skin'] == 'light').sum())
n_min    = int(n_dark)
ratio    = n_maj / n_min
print(f"    dark (FST V-VI) = {n_dark}   light (FST I-IV) = {n_maj}   ratio = {ratio:.1f}")
print(f"    n_c/N_g = {nc_ng:.3f}")
n_scc = int((d['dx'] == 'SCC').sum())
print(f"    SCC images that change class: {n_scc} "
      f"({int((dark['dx'] == 'SCC').sum())} of them in the dark group)")


# ── CELL 5: encode every image ONCE ──────────────────────────
print("\nloading CLIP ViT-L/14 ...")
model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(device).eval()
proc  = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')

@torch.no_grad()
def encode(paths):
    out = []
    for i in range(0, len(paths), BATCH):
        imgs = []
        for p in paths[i:i + BATCH]:
            try:
                imgs.append(Image.open(p).convert('RGB'))
            except Exception:
                imgs.append(Image.new('RGB', (224, 224)))
        px = proc(images=imgs, return_tensors='pt')['pixel_values'].to(device)
        f = model.get_image_features(pixel_values=px)
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        if (i // BATCH) % 10 == 0:
            print(f"  {min(i + BATCH, len(paths))}/{len(paths)}", flush=True)
    return np.vstack(out).astype(np.float64)

paths = d['path'].tolist()
X = encode(paths)
print(f"embeddings: {X.shape}")

is_dark = (d['skin'] == 'dark').to_numpy()
y_paper = d['y_paper'].to_numpy()
y_corr  = d['y_corr'].to_numpy()


# ── CELL 6: the score (identical inputs under both mappings) ─
def mean_pairwise_cosine(E):
    if len(E) < 2:
        return float('nan')
    S = E @ E.T
    iu = np.triu_indices(len(E), k=1)
    return float(S[iu].mean())

mask_ben = is_dark & (y_paper == CIDX['benign'])
mu = mean_pairwise_cosine(X[mask_ben])
n  = int(mask_ben.sum())
mad_base = (1 - mu) / math.log(1 + n)
mad_w    = mad_base * math.log(1 + ratio)
print(f"\nmu_cosine = {mu:.4f}   n = {n}")
print(f"MAD_base  = {mad_base:.4f}  (tau = {TAU_BASE})  -> "
      f"{'ELEVATED' if mad_base > TAU_BASE else 'LOW_RISK'}")
print(f"MAD_W     = {mad_w:.4f}  (tau = {TAU_W})  -> "
      f"{'ELEVATED' if mad_w > TAU_W else 'LOW_RISK'}")

# same numbers computed off the corrected labels, to close the loop
mask_ben_c = is_dark & (y_corr == CIDX['benign'])
assert np.array_equal(mask_ben, mask_ben_c), "benign mask differs between mappings"
print("score inputs verified identical under the corrected mapping")


# ── CELL 7: Group DRO probe (pure NumPy, Sagawa et al.) ──────
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def fit_group_dro(Xtr, ytr, gtr, seed, k, epochs=EPOCHS, lr=LR, wd=WD, eta=DRO_ETA):
    """Online Group DRO: q_g <- q_g * exp(eta * loss_g), renormalised.
    Returns (W, b, q). Adam, full-batch, fixed budget."""
    rng = np.random.default_rng(seed)
    D = Xtr.shape[1]
    W = rng.normal(0, 0.01, (D, k)); b = np.zeros(k)
    groups = np.unique(gtr)
    q = np.ones(len(groups)) / len(groups)
    mW = vW = np.zeros_like(W); mb = vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    Y = np.eye(k)[ytr]
    for t in range(1, epochs + 1):
        P = softmax(Xtr @ W + b)
        losses = np.zeros(len(groups))
        gW = np.zeros_like(W); gb = np.zeros_like(b)
        for gi, g in enumerate(groups):
            m = gtr == g
            if not m.any():
                continue
            losses[gi] = -np.log(np.clip(P[m][np.arange(m.sum()), ytr[m]], 1e-12, None)).mean()
            R = (P[m] - Y[m]) / m.sum()
            gW += q[gi] * (Xtr[m].T @ R)
            gb += q[gi] * R.sum(axis=0)
        q = q * np.exp(eta * losses)
        q = q / q.sum()
        gW += wd * W
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b, q, groups


# ── CELL 8: run both mappings on the SAME splits ─────────────
# Mapping-independent stratification key, built once.
STRAT = (d['dx'].astype(str) + '_' + d['skin'].astype(str)).to_numpy()
_vc = pd.Series(STRAT).value_counts()
STRAT = np.where(pd.Series(STRAT).map(_vc).to_numpy() >= 2, STRAT, 'rare')

def run(y, tag):
    rows = []
    for seed in SEEDS:
        idx = np.arange(len(X))
        # Stratify on the RAW diagnosis code crossed with skin group, not on the
        # remapped label. The raw code does not depend on which mapping is in
        # force, so both runs receive byte-identical train/test partitions at a
        # given seed and the only thing that differs between them is the target.
        tr, te = train_test_split(idx, test_size=0.25, random_state=seed,
                                  stratify=STRAT)

        g = is_dark.astype(int)          # 0 = light, 1 = dark  (demographic groups)
        W, b, q, groups = fit_group_dro(X[tr], y[tr], g[tr], seed, k=len(CLASSES))
        q_dark = float(q[list(groups).index(1)])

        P = softmax(X[te] @ W + b)
        pred = P.argmax(1)
        cell = is_dark[te] & (y[te] == CIDX['benign'])
        ben_acc = float((pred[cell] == CIDX['benign']).mean()) if cell.any() else float('nan')
        # per-class accuracy over the dark group, so a degenerate predictor is visible
        dk = is_dark[te]
        per_class = {c: (float((pred[dk & (y[te] == CIDX[c])] == CIDX[c]).mean())
                         if (dk & (y[te] == CIDX[c])).any() else float('nan'))
                     for c in CLASSES}
        ppr = {c: float((pred[dk] == CIDX[c]).mean()) for c in CLASSES}
        try:
            auc = float(roc_auc_score(np.eye(len(CLASSES))[y[te]], P,
                                      average='macro', multi_class='ovr'))
        except Exception:
            auc = float('nan')
        rows.append(dict(mapping=tag, seed=seed, q_dark=q_dark,
                         weight_collapse=q_dark < COLLAPSE_THR,
                         dark_benign_acc=ben_acc, n_test_cell=int(cell.sum()),
                         macro_auc=auc,
                         **{f'dark_acc_{c}': per_class[c] for c in CLASSES},
                         **{f'pred_rate_{c}': ppr[c] for c in CLASSES}))
        print(f"  [{tag}] seed {seed:>2}  q_dark={q_dark:.4f}  "
              f"dark benign acc={ben_acc:.3f}  n={int(cell.sum())}", flush=True)
    return rows

# Confirm the two runs will see identical partitions before spending compute.
for _s in SEEDS:
    _a = train_test_split(np.arange(len(X)), test_size=0.25, random_state=_s, stratify=STRAT)
    _b = train_test_split(np.arange(len(X)), test_size=0.25, random_state=_s, stratify=STRAT)
    assert np.array_equal(_a[0], _b[0]) and np.array_equal(_a[1], _b[1]), \
        f"split is not reproducible at seed {_s}; the two mappings would not be comparable"
print("\nsplits verified reproducible and mapping-independent across all seeds")

print("\n=== Group DRO, paper mapping (SCC -> non-neoplastic) ===")
rows = run(y_paper, 'paper')
print("\n=== Group DRO, corrected mapping (SCC -> malignant) ===")
rows += run(y_corr, 'corrected')

R = pd.DataFrame(rows)


# ── CELL 9: comparison and self-checks ───────────────────────
print("\n" + "=" * 66)
print("RESULT")
print("=" * 66)
for tag in ['paper', 'corrected']:
    s = R[R.mapping == tag]
    print(f"\n{tag:>9}:  weight collapse {int(s.weight_collapse.sum())}/{len(s)} seeds"
          f"   dark benign acc {s.dark_benign_acc.mean() * 100:.1f}% "
          f"+/- {s.dark_benign_acc.std() * 100:.1f}%"
          f"   macro AUC {s.macro_auc.mean():.3f}")
    print("           dark per-class acc: " + "  ".join(
        f"{c}={s[f'dark_acc_{c}'].mean():.3f}" for c in CLASSES))
    print("           dark predicted rate: " + "  ".join(
        f"{c}={s[f'pred_rate_{c}'].mean():.3f}" for c in CLASSES))

a = R[R.mapping == 'paper']; c = R[R.mapping == 'corrected']
same_collapse = int(a.weight_collapse.sum()) == int(c.weight_collapse.sum())
print(f"\nprediction (invariant by construction): MAD_W = {mad_w:.3f} > tau_W = {TAU_W} -> ELEVATED")
print(f"observation reproduces under correct labels: {same_collapse}")
if not same_collapse:
    print("  !! the observed outcome DOES depend on the SCC mapping. "
          "The paper must report the corrected run as the primary result.")

# guard against the degenerate-predictor artefact that invalidated the NIH run
for tag in ['paper', 'corrected']:
    s = R[R.mapping == tag]
    for cls in CLASSES:
        if s[f'pred_rate_{cls}'].mean() > 0.95:
            print(f"  !! [{tag}] model predicts '{cls}' for >95% of the dark group; "
                  "per-class accuracy is not interpretable here")

R.to_csv('J_pad_scc_relabel_results.csv', index=False)
summary = dict(mu_cosine=mu, n_minority=n, mad_base=mad_base, mad_w=mad_w,
               n_dark=n_dark, n_light=n_maj, ratio=ratio, nc_ng=nc_ng,
               n_scc_total=n_scc, benign_cell_invariant=True,
               observation_reproduces=bool(same_collapse))
with open('J_pad_scc_relabel_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print("\nwrote J_pad_scc_relabel_results.csv and J_pad_scc_relabel_summary.json")

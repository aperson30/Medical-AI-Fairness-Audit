# ============================================================
# Analysis K - Is the 0.000% collapse a property of Group DRO,
#              or of the group specification it was run with?
#
# THE QUESTION
#   The 0.000% result in this paper (nb1_linear_probe) defines groups by skin
#   tone ALONE:
#       groups = np.concatenate([np.zeros(len(base_train_y)), np.ones(n_dro)])
#   Sagawa et al., the reference this paper cites for the method and for
#   eta = 0.01, define groups as the product of label and attribute in every
#   experiment. Under an attribute-only partition there is no group
#   corresponding to "dark benign", so the objective contains no term that can
#   protect that cell, and the reported outcome may be what the algorithm is
#   specified to do rather than a failure of it.
#
#   Notebook F2 uses the standard tone x class construction and does NOT
#   collapse (benign 0.76-0.86, malignant ABOVE the ERM baseline on 4/4).
#   But F2 also changes the pool (40 unique benign vs 19), the pool
#   composition, the appended row count and the test set. Group specification
#   is therefore CONFOUNDED with pool construction in the existing evidence.
#
# THE DESIGN
#   A 2 x 2 that decomposes the confound. One engine, one feature set, one
#   seed list; only the cohort and the group vector vary.
#
#                        | groups = tone (2)      | groups = tone x class (6)
#     -------------------+------------------------+--------------------------
#     PRIMARY cohort     | the paper's 0.000%     | ** UNKNOWN - the cell     
#     (pool 162/19/19,   | (expected to           |    that decides the       
#      test 1968/184)    |  reproduce)            |    paper's claim **       
#     -------------------+------------------------+--------------------------
#     HELD-OUT cohort    | ** UNKNOWN **          | F2's released result      
#     (pool 40 benign,   |                        | (expected to reproduce)   
#      test ~2128/163)   |                        |                           
#
#   Two cells are already known and act as positive controls: if they do not
#   reproduce, the engine is wrong and nothing else in the table is readable.
#   The two unknown cells separate "group specification" from "pool size".
#
#   Every cell also gets an ERM arm, which the paper currently lacks. Without
#   it "Group DRO drives benign to zero" cannot be distinguished from "an
#   argmax probe on a 9.4%-prevalence cell returns near-zero for everyone".
#
# ENGINE
#   The pure-NumPy probe from F2, unchanged, at F2's settings (full batch,
#   100 epochs, lr 1e-2, wd 1e-4, eta 0.01). Using the engine that produced
#   the released Table S8 numbers is what makes the two control cells
#   meaningful. A minibatch variant is run as a separate robustness check
#   (CELL 8) because minibatching introduces an empty-group effect that
#   full-batch training does not have.
#
# ENVIRONMENT   Kaggle, GPU T4 (extraction only), Internet ON
# DATASET       Fitzpatrick17k
# RUNTIME       ~10 min if featcache/ from F2 is present, else ~45 min
#               (extraction dominates; the 120 probe fits take ~2 min)
# OUTPUT        K_group_spec_results.csv, K_group_spec_summary.json
# ============================================================

# ── CELL 1: imports, config ──────────────────────────────────
import os, json, warnings, numpy as np, pandas as pd
from PIL import Image
warnings.filterwarnings('ignore')

try:
    import torch; HAS_TORCH = True
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAS_TORCH = False; DEVICE = 'cpu'

CFG = dict(
    SEEDS   = [42, 0, 1, 7, 99],
    EPOCHS  = 100, LR = 1e-2, WD = 1e-4, DRO_ETA = 0.01,   # == F2 / Table S8
    MODELS  = ['clip', 'vit', 'resnet50', 'dinov2'],
    POOL_NONNEO = 162, POOL_BENIGN = 19, POOL_MALIG = 19,  # == primary protocol
    POOL_FRAC   = 0.20,                                    # == F2 held-out protocol
    COLLAPSE    = 0.01,                                    # paper's criterion
)
LABEL_MAP    = {'non-neoplastic': 0, 'benign': 1, 'malignant': 2}
CLASS_LABELS = ['non-neoplastic', 'benign', 'malignant']
BENIGN, MALIG, NONNEO = 1, 2, 0
MODEL_IDS = {'clip': 'openai/clip-vit-large-patch14',
             'vit': 'google/vit-base-patch16-224',
             'resnet50': None,
             'dinov2': 'facebook/dinov2-base'}
MODEL_LABELS = {'clip': 'CLIP ViT-L/14', 'vit': 'ViT-B/16',
                'resnet50': 'ResNet-50', 'dinov2': 'DINOv2-Base'}
print(f'device={DEVICE}'); print(json.dumps({k: v for k, v in CFG.items()}, indent=2))


# ── CELL 2: probe engine (verbatim from F2, so the controls mean something) ──
def _softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)

def _onehot(y, k): return np.eye(k)[y]

class _Adam:
    def __init__(s, shapes, lr, wd):
        s.lr, s.wd, s.t = lr, wd, 0
        s.m = [np.zeros(sh) for sh in shapes]; s.v = [np.zeros(sh) for sh in shapes]
    def step(s, params, grads):
        s.t += 1; out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            s.m[i] = 0.9 * s.m[i] + 0.1 * g
            s.v[i] = 0.999 * s.v[i] + 0.001 * g * g
            mh = s.m[i] / (1 - 0.9 ** s.t); vh = s.v[i] / (1 - 0.999 ** s.t)
            out.append(p - s.lr * mh / (np.sqrt(vh) + 1e-8))
        return out

def _init(d, k, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.01, (d, k)), np.zeros(k)

def _grads(X, P, Y1, w=None):
    R = (P - Y1) if w is None else (P - Y1) * w[:, None]
    if w is None: R = R / len(X)
    return X.T @ R, R.sum(0)

def fit_erm(X, y, seed, k=3, epochs=None, lr=None, wd=None):
    """ERM control. Same optimiser and budget as the DRO arms."""
    epochs = epochs or CFG['EPOCHS']; lr = lr or CFG['LR']; wd = wd or CFG['WD']
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = _Adam([W.shape, b.shape], lr, wd)
    for _ in range(epochs):
        P = _softmax(X @ W + b)
        gW, gb = _grads(X, P, Y1)
        W, b = opt.step([W, b], [gW + wd * W, gb])
    return W, b, None

def fit_group_dro(X, y, g, seed, k=3, epochs=None, lr=None, wd=None, eta=None):
    """Sagawa et al. online Group DRO: q_g <- q_g * exp(eta * loss_g), renormalised.
    Full batch, so every group is present in every update. Returns the probe and
    the trajectory of the MINIMUM group weight."""
    epochs = epochs or CFG['EPOCHS']; lr = lr or CFG['LR']
    wd = wd or CFG['WD']; eta = CFG['DRO_ETA'] if eta is None else eta
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = _Adam([W.shape, b.shape], lr, wd)
    G = int(g.max()) + 1
    masks = [g == i for i in range(G)]
    sizes = np.array([m.sum() for m in masks], dtype=float)
    q = np.ones(G) / G
    traj = []
    for _ in range(epochs):
        P = _softmax(X @ W + b)
        li = -np.log(np.clip(P[np.arange(len(X)), y], 1e-12, None))
        gl = np.array([li[m].mean() if s > 0 else 0.0 for m, s in zip(masks, sizes)])
        q = q * np.exp(eta * gl); q = q / q.sum()
        w = np.zeros(len(X))
        for i, m in enumerate(masks):
            if sizes[i] > 0: w[m] = q[i] / sizes[i]
        gW, gb = _grads(X, P, Y1, w)
        W, b = opt.step([W, b], [gW + wd * W, gb])
        traj.append(float(q.min()))
    return W, b, np.array(traj)

def per_class_acc(P, y):
    pred = P.argmax(1)
    return {c: (float((pred[y == i] == i).mean()) if (y == i).any() else float('nan'))
            for c, i in LABEL_MAP.items()}


# ── CELL 3: self-tests. Abort rather than emit a comforting number ──
def _selftest():
    rng = np.random.default_rng(0); n, d = 900, 48
    X = rng.normal(size=(n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = rng.normal(size=(d, 3)); y = (X @ w).argmax(1)
    tone = (rng.random(n) < 0.25).astype(int)
    g2, g6 = tone, tone * 3 + y

    W, b, t = fit_erm(X, y, 0, epochs=60)
    acc = (_softmax(X @ W + b).argmax(1) == y).mean()
    assert acc > 0.7, f'ERM cannot fit a separable problem (acc={acc:.2f})'
    assert t is None, 'ERM must not return a weight trajectory'

    _, _, t2 = fit_group_dro(X, y, g2, 0, epochs=60)
    _, _, t6 = fit_group_dro(X, y, g6, 0, epochs=60)
    assert len(np.unique(g2)) == 2 and len(np.unique(g6)) == 6
    assert not np.allclose(t2[-1], t6[-1]), \
        'two-group and six-group runs gave identical weight trajectories: ' \
        'the group vector is not reaching the optimiser'
    assert abs(t2[-1] - 0.5) < 0.5 and t6[-1] <= 1/6 + 1e-9, 'weights are not a simplex'

    # determinism: same seed must give the same answer
    _, _, a = fit_group_dro(X, y, g6, 3, epochs=30)
    _, _, bb = fit_group_dro(X, y, g6, 3, epochs=30)
    assert np.allclose(a, bb), 'runs are not deterministic at a fixed seed'
    print(f'  self-test OK (ERM acc={acc:.3f}; min-wt 2grp={t2[-1]:.4f} 6grp={t6[-1]:.4f})')
_selftest()


# ── CELL 4: data (mirrors F2 exactly, so featcache/ is reusable) ──
def find_file(keys):
    for r, _d, fs in os.walk('/kaggle/input'):
        for f in fs:
            if f.lower().endswith('.csv') and all(k in (r + '/' + f).lower() for k in keys):
                return os.path.join(r, f)
    return None

def load_fitzpatrick():
    csv = find_file(['fitzpatrick'])
    assert csv, 'Fitzpatrick17k CSV not found under /kaggle/input - attach the dataset.'
    print('CSV:', csv)
    df = pd.read_csv(csv)
    df = df[df['fitzpatrick_scale'] > 0].copy()
    idx = {}
    for r, _d, fs in os.walk(os.path.dirname(csv)):
        for f in fs:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                idx[f.rsplit('.', 1)[0]] = os.path.join(r, f)
    df['local_path'] = df['md5hash'].map(idx)
    df = df[df['local_path'].notna()].copy()
    df['label_int'] = df['three_partition_label'].map(LABEL_MAP)
    df = df[df['label_int'].notna()].copy()
    df['label_int'] = df['label_int'].astype(int)
    print(f'images with files: {len(df)}')
    return df.reset_index(drop=True)

def get_backbone(name):
    import torch.nn as nn
    mid = MODEL_IDS[name]
    if name == 'clip':
        from transformers import CLIPModel, CLIPProcessor
        return CLIPModel.from_pretrained(mid).to(DEVICE).eval(), CLIPProcessor.from_pretrained(mid)
    if name == 'vit':
        from transformers import ViTModel, ViTImageProcessor
        return ViTModel.from_pretrained(mid).to(DEVICE).eval(), ViTImageProcessor.from_pretrained(mid)
    if name == 'resnet50':
        import torchvision.models as tvm
        from torchvision import transforms
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Identity()
        p = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        return m.to(DEVICE).eval(), p
    if name == 'dinov2':
        from transformers import AutoModel, AutoImageProcessor
        return AutoModel.from_pretrained(mid).to(DEVICE).eval(), AutoImageProcessor.from_pretrained(mid)
    raise ValueError(name)

def extract(paths, name, backbone, proc, batch=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            if i % (batch * 40) == 0 and i: print(f'    {i}/{len(paths)}', flush=True)
            imgs = []
            for p in paths[i:i + batch]:
                try: imgs.append(Image.open(p).convert('RGB'))
                except Exception: imgs.append(Image.new('RGB', (224, 224)))
            if name == 'resnet50':
                f = backbone(torch.stack([proc(im) for im in imgs]).to(DEVICE))
            elif name == 'clip':
                inp = {k: v.to(DEVICE) for k, v in proc(images=imgs, return_tensors='pt').items()}
                f = backbone.visual_projection(backbone.vision_model(**inp).pooler_output)
            else:
                inp = {k: v.to(DEVICE) for k, v in proc(images=imgs, return_tensors='pt').items()}
                f = backbone(**inp).last_hidden_state[:, 0, :]
            f = f / (f.norm(dim=-1, keepdim=True) + 1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
    return np.vstack(out) if out else np.zeros((0, 768), dtype=np.float32)

def cached_features(tag, name, paths, cache='featcache'):
    """Identical to F2's, and it writes to the same directory. If F2 has already
    run in this session the 'train' slice is reused rather than re-extracted."""
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f'{name}__{tag}.npy')
    if os.path.exists(f):
        print(f'    cached: {name}/{tag}'); return np.load(f)
    bb, pr = get_backbone(name)
    X = extract(list(paths), name, bb, pr)
    np.save(f, X); del bb
    if HAS_TORCH:
        import gc; gc.collect(); torch.cuda.empty_cache()
    return X

df       = load_fitzpatrick()
train_df = df[df.fitzpatrick_scale <= 2].reset_index(drop=True)   # light, FST I-II
dark_df  = df[df.fitzpatrick_scale >= 5].reset_index(drop=True)   # dark,  FST V-VI
print(f'light train {len(train_df)} | dark total {len(dark_df)} '
      f'(benign {(dark_df.label_int == BENIGN).sum()})')
assert len(dark_df) > 0 and (dark_df.label_int == BENIGN).sum() >= CFG['POOL_BENIGN']


# ── CELL 5: the two cohort constructions ─────────────────────
def cohort_primary(seed):
    """The paper's primary protocol: a 200-image CLASS-STRATIFIED dark pool
    (162 non-neoplastic / 19 benign / 19 malignant) joins training; the
    remaining dark images are the test set (n=1968, benign cell 184)."""
    rng = np.random.RandomState(seed); take = []
    for cls, k in [(NONNEO, CFG['POOL_NONNEO']), (BENIGN, CFG['POOL_BENIGN']),
                   (MALIG, CFG['POOL_MALIG'])]:
        c = np.where(dark_df.label_int.values == cls)[0]
        assert len(c) >= k, f'dark class {cls}: {len(c)} available, {k} required'
        take.append(rng.choice(c, k, replace=False))
    pool = np.concatenate(take)
    test = np.setdiff1d(np.arange(len(dark_df)), pool)
    return pool, test

def cohort_heldout(seed):
    """F2's held-out-pool protocol: 20% of the dark BENIGN cell only (n=40)
    joins training; everything else dark is test."""
    rng = np.random.RandomState(seed)
    ben = np.where(dark_df.label_int.values == BENIGN)[0]
    ben = rng.permutation(ben)
    n_pool = max(1, int(len(ben) * CFG['POOL_FRAC']))
    pool = ben[:n_pool]
    test = np.setdiff1d(np.arange(len(dark_df)), pool)
    return pool, test

COHORTS = {'primary': cohort_primary, 'heldout': cohort_heldout}

# Guard: a cohort that does not reproduce the paper's published test-set sizes is
# the wrong cohort, and every number below it would be unreadable. Abort instead.
_p, _t = cohort_primary(42)
_ph, _th = cohort_heldout(42)
_yd = dark_df.label_int.values
print(f"  primary: pool {len(_p)} (benign {(_yd[_p]==BENIGN).sum()})  "
      f"test {len(_t)} (benign {(_yd[_t]==BENIGN).sum()})   [paper: 200/19, 1968/184]")
print(f"  heldout: pool {len(_ph)} (benign {(_yd[_ph]==BENIGN).sum()})  "
      f"test {len(_th)} (benign {(_yd[_th]==BENIGN).sum()})   [F2: 40/40, ~2128/163]")
assert (_yd[_p] == BENIGN).sum() == CFG['POOL_BENIGN'], 'primary pool benign count is wrong'
assert (_yd[_t] == BENIGN).sum() == 184, \
    f"primary test benign cell is {(_yd[_t]==BENIGN).sum()}, the paper reports 184"
assert (_yd[_th] == BENIGN).sum() == 163, \
    f"held-out test benign cell is {(_yd[_th]==BENIGN).sum()}, F2 reports 163"
print('  cohort guard passed: both protocols reproduce their published cell sizes')


# ── CELL 6: run the 2 x 2 (+ ERM in every cell) ──────────────
rows = []
for name in CFG['MODELS']:
    print('=' * 66); print(MODEL_LABELS[name]); print('=' * 66)
    Xl = cached_features('train',   name, train_df.local_path).astype(np.float64)
    Xd = cached_features('darkall', name, dark_df.local_path).astype(np.float64)
    yl = train_df.label_int.values
    yd = dark_df.label_int.values

    for cname, cfn in COHORTS.items():
        for sd in CFG['SEEDS']:
            pool, test = cfn(sd)
            assert len(np.intersect1d(pool, test)) == 0, 'pool/test overlap'
            Xa = np.vstack([Xl, Xd[pool]])
            ya = np.concatenate([yl, yd[pool]])
            tone = np.concatenate([np.zeros(len(Xl), int), np.ones(len(pool), int)])
            Xt, yt = Xd[test], yd[test]

            g2 = tone                 # the paper's construction: attribute only
            g6 = tone * 3 + ya        # the standard construction: attribute x class

            arms = {'ERM':          (fit_erm,       None),
                    'DRO_2group':   (fit_group_dro, g2),
                    'DRO_6group':   (fit_group_dro, g6)}
            for arm, (fn, g) in arms.items():
                W, b, traj = fn(Xa, ya, sd) if g is None else fn(Xa, ya, g, sd)
                Pt = _softmax(Xt @ W + b)          # computed once, reused
                acc = per_class_acc(Pt, yt)
                pred = Pt.argmax(1)
                ngrp = 0 if g is None else int(g.max()) + 1
                rows.append(dict(
                    arch=name, cohort=cname, seed=sd, arm=arm, n_groups=ngrp,
                    uniform_weight=(np.nan if ngrp == 0 else 1.0 / ngrp),
                    min_weight=(np.nan if traj is None else float(traj[-1])),
                    collapsed=(False if traj is None else bool(traj[-1] < CFG['COLLAPSE'])),
                    n_test=len(yt), n_test_benign=int((yt == BENIGN).sum()),
                    n_pool_benign=int((yd[pool] == BENIGN).sum()),
                    **{f'acc_{c}': acc[c] for c in CLASS_LABELS},
                    **{f'predrate_{c}': float((pred == i).mean())
                       for c, i in LABEL_MAP.items()}))
            r2 = rows[-2]; r6 = rows[-1]; re_ = rows[-3]
            print(f"  {cname:8s} seed {sd:>2} | ERM ben={re_['acc_benign']:.3f} "
                  f"mal={re_['acc_malignant']:.3f} | 2grp ben={r2['acc_benign']:.3f} "
                  f"mal={r2['acc_malignant']:.3f} | 6grp ben={r6['acc_benign']:.3f} "
                  f"mal={r6['acc_malignant']:.3f}", flush=True)

R = pd.DataFrame(rows)
R.to_csv('K_group_spec_results.csv', index=False)


# ── CELL 7: the 2 x 2, the controls, and the verdict ─────────
def cell(cohort, arm, col):
    s = R[(R.cohort == cohort) & (R.arm == arm)][col]
    return float(s.mean()) if len(s) else float('nan')

print('\n' + '=' * 78)
print('2 x 2 DECOMPOSITION  (cross-architecture, cross-seed means)')
print('=' * 78)
hdr = f"{'cohort':10s} {'arm':12s} {'benign':>8s} {'malig':>8s} {'non-neo':>8s} {'min_wt':>8s} {'collapse':>9s}"
print(hdr); print('-' * len(hdr))
for cohort in ['primary', 'heldout']:
    for arm in ['ERM', 'DRO_2group', 'DRO_6group']:
        sub = R[(R.cohort == cohort) & (R.arm == arm)]
        if not len(sub): continue
        print(f"{cohort:10s} {arm:12s} {sub.acc_benign.mean():8.3f} "
              f"{sub.acc_malignant.mean():8.3f} {sub['acc_non-neoplastic'].mean():8.3f} "
              f"{sub.min_weight.mean():8.4f} {int(sub.collapsed.sum()):>4d}/{len(sub):<4d}")
    print()

print('CONTROL CELLS (these must reproduce, or the table is unreadable)')
c1 = cell('primary', 'DRO_2group', 'acc_benign')
c2 = cell('heldout', 'DRO_6group', 'acc_benign')
print(f"  primary/2-group  benign = {c1:.3f}   (paper reports 0.000)      "
      f"{'OK' if c1 < 0.05 else '** DOES NOT REPRODUCE **'}")
print(f"  heldout/6-group  benign = {c2:.3f}   (Table S8 reports 0.76-0.86) "
      f"{'OK' if c2 > 0.60 else '** DOES NOT REPRODUCE **'}")

print('\nDECOMPOSITION')
d_spec = cell('primary', 'DRO_6group', 'acc_benign') - cell('primary', 'DRO_2group', 'acc_benign')
d_pool = cell('heldout', 'DRO_2group', 'acc_benign') - cell('primary', 'DRO_2group', 'acc_benign')
print(f"  effect of GROUP SPEC alone (primary cohort, 2grp -> 6grp): {d_spec:+.3f} benign")
print(f"  effect of POOL alone       (2-group, primary -> heldout):  {d_pool:+.3f} benign")

print('\nVERDICT')
p6 = cell('primary', 'DRO_6group', 'acc_benign')
p6m, pem = cell('primary', 'DRO_6group', 'acc_malignant'), cell('primary', 'ERM', 'acc_malignant')
if not (c1 < 0.05 and c2 > 0.60):
    print('  Controls did not reproduce. Resolve that before reading anything else.')
elif p6 < 0.05:
    print('  The collapse SURVIVES the standard tone x class specification on the')
    print('  primary cohort. The paper\'s headline claim is a property of Group DRO,')
    print('  not of the group partition, and it now rests on much stronger ground.')
    print('  Report the 2 x 2 as a robustness table and keep the current framing.')
else:
    print(f'  The collapse does NOT survive. Six-group Group DRO on the primary cohort')
    print(f'  gives benign = {p6:.3f} and malignant = {p6m:.3f} against ERM\'s {pem:.3f}.')
    print('  The finding is then about GROUP SPECIFICATION: Group DRO does not protect')
    print('  a class inside a protected group unless that class is in the group')
    print('  definition. That is a real, actionable result with a one-line remedy,')
    print('  but the title, abstract and all four contributions must be rewritten,')
    print('  and contribution (ii)\'s "only intervention tested" claim is false.')

json.dump(dict(primary_2group_benign=c1, heldout_6group_benign=c2,
               primary_6group_benign=p6, primary_6group_malignant=p6m,
               primary_erm_malignant=pem, effect_group_spec=d_spec,
               effect_pool=d_pool), open('K_group_spec_summary.json', 'w'), indent=2)
print('\nwrote K_group_spec_results.csv and K_group_spec_summary.json')


# ── CELL 8: robustness check on the empty-group-batch effect ──
# Full-batch training (above) always sees every group. The paper's primary runs
# are MINIBATCH (nb1: GDRO_BATCH_SIZE=64), where the 200-image dark pool is 2.5%
# of 7,955 training rows, so roughly one batch in five contains no dark example.
# In those batches the minority group's loss is recorded as 0, its factor is
# exp(0)=1 while the majority's exceeds 1, and after normalisation the minority
# weight falls because the group was ABSENT rather than easy. This cell measures
# how much of the 2-group weight decay that accounts for.
def fit_dro_minibatch(X, y, g, seed, k=3, epochs=20, batch=64, lr=1e-2, wd=1e-4,
                      eta=0.01, group_balanced=False):
    rng = np.random.default_rng(seed)
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = _Adam([W.shape, b.shape], lr, wd)
    G = int(g.max()) + 1; gidx = [np.where(g == i)[0] for i in range(G)]
    q = np.ones(G) / G; traj = []; empty = 0; total = 0
    per = max(1, batch // G); n = len(X)
    for _ in range(epochs):
        if group_balanced:
            batches = [np.concatenate([rng.choice(ix, per, replace=len(ix) < per)
                                       for ix in gidx if len(ix)]) for _ in range(max(1, n // batch))]
        else:
            perm = rng.permutation(n); batches = [perm[s:s + batch] for s in range(0, n, batch)]
        for j in batches:
            P = _softmax(X[j] @ W + b)
            li = -np.log(np.clip(P[np.arange(len(j)), y[j]], 1e-12, None))
            gl = np.zeros(G); present = np.zeros(G, bool)
            for gg in range(G):
                m = g[j] == gg
                if m.any(): gl[gg] = li[m].mean(); present[gg] = True
            total += G; empty += int((~present).sum())
            q[present] *= np.exp(eta * gl[present]); q /= q.sum()
            w = np.zeros(len(j))
            for gg in range(G):
                m = g[j] == gg
                if m.any(): w[m] = q[gg] / m.sum()
            gW, gb = _grads(X[j], P, Y1[j], w)
            W, b = opt.step([W, b], [gW + wd * W, gb])
        traj.append(float(q.min()))
    return W, b, np.array(traj), empty / max(1, total)

print('\n' + '=' * 78)
print('MINIBATCH ROBUSTNESS CHECK (primary cohort, 2-group, CLIP)')
print('=' * 78)
try:
    Xl = cached_features('train', 'clip', train_df.local_path).astype(np.float64)
    Xd = cached_features('darkall', 'clip', dark_df.local_path).astype(np.float64)
    for sd in CFG['SEEDS'][:3]:
        pool, test = cohort_primary(sd)
        Xa = np.vstack([Xl, Xd[pool]]); ya = np.concatenate([train_df.label_int.values, dark_df.label_int.values[pool]])
        tone = np.concatenate([np.zeros(len(Xl), int), np.ones(len(pool), int)])
        for bal in (False, True):
            W, b, tr, frac = fit_dro_minibatch(Xa, ya, tone, sd, group_balanced=bal)
            acc = per_class_acc(_softmax(Xd[test] @ W + b), dark_df.label_int.values[test])
            print(f"  seed {sd:>2} balanced={str(bal):5s} min_wt={tr[-1]:.5f} "
                  f"benign={acc['benign']:.3f} malig={acc['malignant']:.3f} "
                  f"| empty-group updates: {frac:.1%}")
except Exception as e:
    print('  skipped:', e)

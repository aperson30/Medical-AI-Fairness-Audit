# ============================================================
# Analysis M - FINAL primary-cohort matrix with the R2.9 statistics (Round 2)
#   Merges the arms of G and H that the revised paper reports, so every reported number comes from ONE run,
#   and computes the measurements Reviewer 2 asked for (R2.9): complete confusion matrices, class
#   denominators, class recall with bootstrap CIs, paired differences between methods, the decision rule,
#   and a matched-operating-point analysis that separates a shifted decision from lost discrimination.
#
# DECISION RULE: the predicted class is argmax of the softmax / predict_proba. No threshold is tuned.
#   Operating-point metrics (recall at argmax) are reported SEPARATELY from AUC, and a matched operating
#   point is added: sensitivity for benign and for malignant at a fixed 20% false-positive rate (one-vs-rest).
#
# ARMS (primary cohort: 200-image class-stratified dark pool 162/19/19, test 1968 with 184 benign; 5 seeds)
#   A1  LR baseline, light only                      A2  LR + real oversample (200 rows)
#   A3  DAGC, sample-weighted LR (nb1 definition)    A4  DAGC, per-group gradient clipping (numpy)
#   A5  SMOTE on combined arrays (as released)       A6  SMOTE within the dark-benign cell (numpy ERM probe)
#   A0  ERM numpy, light + pool  (matched control for A4 and A6)
#   B1  ERM torch, released budget (lr 1e-4, 20 epochs)     B2  Group DRO tone-only, released budget (= the paper's)
#   B3  ERM torch, converged (lr 1e-3, 60 epochs)           B4  Group DRO tone-only, converged
#   B5  Group DRO tone x class, converged                   B6  Group DRO tone x class, released budget
#   Within an engine, arms differ only in the stated factor (same rows, linear model, init seed, optimiser).
#
# ENVIRONMENT  Kaggle, GPU T4, Internet ON. Attach Fitzpatrick17k. If the F3 notebook output is attached
#              (or featcache/ uploaded) features are reused; otherwise they are extracted (~45 min).
#              Use Save Version -> Save & Run All so outputs persist.
# RUNTIME      ~80 min fresh, ~35 min with cache
# OUTPUT       M_results.csv, M_confusion.json, M_predictions.npz, M_stats.json, M_summary.txt
# ============================================================

#### CELL 1
import os, sys, math, json, warnings, subprocess
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

def _pip(pkg, mod=None):
    try:
        __import__(mod or pkg); return True
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=False)
        try:
            __import__(mod or pkg); return True
        except ImportError:
            return False

assert _pip('imbalanced-learn', 'imblearn'), 'imbalanced-learn required'
import torch, torch.nn as nn
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE)

#### CELL 2
CLASS_LABELS = ['non-neoplastic', 'benign', 'malignant']
LABEL_MAP = {c: i for i, c in enumerate(CLASS_LABELS)}

def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)

def auc_ovr(P, y):
    if len(np.unique(y)) < 2: return float('nan')
    try: return roc_auc_score(y, P, multi_class='ovr', average='macro', labels=[0, 1, 2])
    except Exception: return float('nan')

def recalls(P, y):
    pred = P.argmax(1)
    return {CLASS_LABELS[c]: (float((pred[y == c] == c).mean()) if (y == c).any() else float('nan'))
            for c in range(3)}

def confusion(P, y):
    pred = P.argmax(1); M = np.zeros((3, 3), int)
    for t, p in zip(y, pred): M[t, p] += 1
    return M

#### CELL 3
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def _onehot(y, k):
    o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1.0; return o

class Adam:
    def __init__(self, shapes, lr=1e-2, wd=1e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, b1, b2, eps
        self.m = [np.zeros(s) for s in shapes]; self.v = [np.zeros(s) for s in shapes]; self.t = 0
    def step(self, params, grads):
        self.t += 1; out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mh = self.m[i] / (1 - self.b1 ** self.t); vh = self.v[i] / (1 - self.b2 ** self.t)
            out.append(p - self.lr * mh / (np.sqrt(vh) + self.eps))
        return out

def _init(d, k, seed):
    rng = np.random.RandomState(seed); bound = 1.0 / np.sqrt(d)
    return rng.uniform(-bound, bound, (d, k)), rng.uniform(-bound, bound, (k,))

def _ce(P, Y1): return -np.log(np.clip((P * Y1).sum(axis=1), 1e-12, None))

def _grads(X, P, Y1, w=None):
    D = P - Y1
    D = D / len(X) if w is None else D * w[:, None]
    return X.T @ D, D.sum(axis=0)

def predict_proba(W, b, X): return _softmax(X @ W + b)

def fit_erm(X, y, seed, k=3, epochs=100, lr=1e-2, wd=1e-4):
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = Adam([W.shape, b.shape], lr, wd)
    for _ in range(epochs):
        gW, gb = _grads(X, _softmax(X @ W + b), Y1)
        W, b = opt.step([W, b], [gW, gb])
    return W, b

def fit_group_dro(X, y, g, seed, k=3, epochs=100, lr=1e-2, wd=1e-4, eta=0.01):
    """Online Group DRO, q_g <- q_g * exp(eta * loss_g), renormalised, full batch.
    Groups are remapped to contiguous POPULATED ids, so G is the populated count."""
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = Adam([W.shape, b.shape], lr, wd)
    ids, gi = np.unique(g, return_inverse=True); G = len(ids)
    masks = [gi == i for i in range(G)]
    sizes = np.array([m.sum() for m in masks], dtype=float)
    assert (sizes > 0).all()
    q = np.ones(G) / G
    for _ in range(epochs):
        P = _softmax(X @ W + b); li = _ce(P, Y1)
        gl = np.array([li[m].mean() for m in masks])
        q = q * np.exp(eta * gl); q = q / q.sum()
        w = np.zeros(len(X))
        for i, m in enumerate(masks): w[m] = q[i] / sizes[i]
        gW, gb = _grads(X, P, Y1, w)
        W, b = opt.step([W, b], [gW, gb])
    info = dict(group_ids=[int(i) for i in ids], sizes=[int(s) for s in sizes],
                final_weights=[float(x) for x in q], n_populated=int(G),
                q_min=float(q.min()), collapse_002_over_G=bool(q.min() <= 0.02 / G))
    return W, b, info

def fit_dagc_clip(X, y, g, seed, k=3, epochs=100, lr=1e-2, wd=1e-4, clip_norm=1.0):
    """Per-group GRADIENT CLIPPING (F2/F3 definition)."""
    W, b = _init(X.shape[1], k, seed); Y1 = _onehot(y, k)
    opt = Adam([W.shape, b.shape], lr, wd)
    masks = [g == i for i in np.unique(g)]
    for _ in range(epochs):
        P = _softmax(X @ W + b); tW = np.zeros_like(W); tb = np.zeros_like(b)
        for m in masks:
            gW, gb = _grads(X[m], P[m], Y1[m])
            nrm = np.sqrt((gW ** 2).sum() + (gb ** 2).sum())
            sc = min(1.0, clip_norm / (nrm + 1e-8))
            tW += gW * sc; tb += gb * sc
        W, b = opt.step([W, b], [tW, tb])
    return W, b

def smote_within_cell(Xpool, n_new, seed, k=5):
    """SMOTE restricted to ONE demographic-class cell: seed row + one of its k nearest same-cell
    neighbours, random convex combination, L2-normalised."""
    rng = np.random.RandomState(seed)
    X = np.asarray(Xpool, dtype=np.float64); n = len(X)
    kk = min(k, n - 1); assert kk >= 1
    S = X @ X.T; np.fill_diagonal(S, -np.inf)
    nbr = np.argsort(-S, axis=1)[:, :kk]
    out = np.empty((n_new, X.shape[1]))
    for i in range(n_new):
        a = rng.randint(n); b = nbr[a, rng.randint(kk)]
        out[i] = X[a] + rng.random_sample() * (X[b] - X[a])
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
    return out.astype(np.float32)

#### CELL 3b (torch trainer)
# ── CELL 3: ONE torch trainer ──
def train_torch(Xtr, ytr, gtr, Xte, yte, seed, objective, sampling, update, lr, epochs, bs=64, eta=0.01):
    """objective: 'erm' (batch-mean cross-entropy) | 'dro' (Group DRO, q_g <- q_g * exp(eta * loss_g)).
       sampling : 'random' (shuffled minibatches) | 'balanced' (every batch holds bs//G rows per group).
       update   : 'asran' (nb1: absent group gets loss 0, all weights renormalised) |
                  'present' (only groups present in the batch are updated and renormalised among
                  themselves, preserving the total mass of the present groups, so an absent group's
                  weight is untouched)."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    ids, gi = np.unique(gtr, return_inverse=True); G = len(ids)
    X = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    Y = torch.tensor(ytr, dtype=torch.long, device=DEVICE)
    Gt = torch.tensor(gi, dtype=torch.long, device=DEVICE)
    model = nn.Linear(X.shape[1], 3).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr); crit = nn.CrossEntropyLoss(reduction='none')
    q = torch.ones(G, device=DEVICE) / G
    n = len(X); idx_by_g = [np.where(gi == i)[0] for i in range(G)]
    absent_batches = 0; n_batches = 0
    for ep in range(epochs):
        if sampling == 'balanced':
            per = max(1, bs // G); steps = int(math.ceil(n / bs))
            batches = [np.concatenate([rng.choice(idx_by_g[i], per, replace=True) for i in range(G)]) for _ in range(steps)]
        else:
            perm = rng.permutation(n); batches = [perm[i:i + bs] for i in range(0, n, bs)]
        for bi in batches:
            bt = torch.as_tensor(bi, device=DEVICE)
            losses = crit(model(X[bt]), Y[bt])
            if objective == 'erm':
                loss = losses.mean()
            else:
                gb = Gt[bt]; gl = torch.zeros(G, device=DEVICE); present = torch.zeros(G, dtype=torch.bool, device=DEVICE)
                for g in range(G):
                    m = gb == g
                    if m.any(): gl[g] = losses[m].mean(); present[g] = True
                n_batches += 1; absent_batches += int((~present).any())
                with torch.no_grad():
                    if update == 'present':
                        mass = q[present].sum()
                        q[present] = q[present] * torch.exp(eta * gl[present])
                        q[present] = q[present] * (mass / q[present].sum())
                    else:
                        q = q * torch.exp(eta * gl); q = q / q.sum()
                loss = (q * gl).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        Ptr = torch.softmax(model(X), 1); tr_ce = float(-torch.log(Ptr[torch.arange(n), Y].clamp_min(1e-12)).mean())
        tr_acc = float((Ptr.argmax(1) == Y).float().mean())
        P = torch.softmax(model(torch.tensor(Xte, dtype=torch.float32, device=DEVICE)), 1).cpu().numpy()
    info = dict(train_ce=tr_ce, train_acc=tr_acc, frac_test_pred_nonneo=float((P.argmax(1) == 0).mean()),
                frac_batches_absent=(absent_batches / n_batches) if n_batches else float('nan'))
    if objective == 'dro':
        qq = q.cpu().numpy(); info.update(final_weights=[float(v) for v in qq], q_min=float(qq.min()), n_groups=int(G),
                                           collapse_002_over_G=bool(qq.min() <= 0.02 / G))
    return P, info

def _selftest_h():
    rng = np.random.RandomState(0); D = 32
    Xa = rng.randn(900, D); Xa /= np.linalg.norm(Xa, axis=1, keepdims=True)
    ya = rng.randint(0, 3, 900); tone = np.zeros(900, int); tone[:20] = 1          # ~2% dark
    Xt = Xa[:50]; yt = ya[:50]
    out = {}
    for name, kw_ in dict(erm=dict(objective='erm', sampling='random', update='asran'),
                          asran=dict(objective='dro', sampling='random', update='asran'),
                          present=dict(objective='dro', sampling='random', update='present'),
                          balanced=dict(objective='dro', sampling='balanced', update='asran')).items():
        P, info = train_torch(Xa, ya, tone, Xt, yt, 1, lr=1e-3, epochs=4, **kw_); out[name] = info
        assert P.shape == (50, 3) and np.allclose(P.sum(1), 1, atol=1e-4)
    assert out['balanced']['frac_batches_absent'] == 0.0
    assert out['asran']['frac_batches_absent'] > 0.0
    for k in ('asran', 'present', 'balanced'): assert abs(sum(out[k]['final_weights']) - 1) < 1e-5, (k, out[k]['final_weights'])
    assert out['asran']['final_weights'] != out['present']['final_weights'], 'present-only update is still a no-op'
    print('  self-test OK | present-only weights differ from as-released:',
          [round(v, 4) for v in out['present']['final_weights']], 'vs', [round(v, 4) for v in out['asran']['final_weights']])
_selftest_h()

#### CELL 4
CFG = dict(SEEDS=[42, 0, 1, 7, 99], N_OVERSAMPLE=200, POOL=(162, 19, 19), EPOCHS=100, LR=1e-2, WD=1e-4,
           ETA=0.01, SMOTE_BUDGET=1000, DAGC_CLIP=1.0, MODELS=['clip', 'vit', 'resnet50', 'dinov2'])

def find_file(patterns, root='/kaggle/input', ext='.csv'):
    for r, _d, fs in os.walk(root):
        for f in fs:
            if f.endswith(ext) and any(p in f.lower() for p in patterns): return os.path.join(r, f)
    return None

csv = find_file(['fitzpatrick']); assert csv, 'attach the Fitzpatrick17k dataset'
df = pd.read_csv(csv); df = df[df['fitzpatrick_scale'] > 0].copy()
idx = {}
for r, _d, fs in os.walk(os.path.dirname(csv)):
    for f in fs:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')): idx[f.rsplit('.', 1)[0]] = os.path.join(r, f)
df['local_path'] = df['md5hash'].map(idx); df = df[df['local_path'].notna()].copy()
df['label_int'] = df['three_partition_label'].map(LABEL_MAP)
df = df[df['label_int'].notna()].copy(); df['label_int'] = df['label_int'].astype(int)
df = df.reset_index(drop=True)
train_df = df[df.fitzpatrick_scale <= 2].reset_index(drop=True)
dark = df[df.fitzpatrick_scale >= 5].reset_index(drop=True)
# F3's split, reproduced so the cache order matches exactly
dark_ben = dark[dark.label_int == 1].sample(frac=1, random_state=42).reset_index(drop=True)
dark_oth = dark[dark.label_int != 1].reset_index(drop=True)
n_pool40 = max(1, int(len(dark_ben) * 0.20))
f3_pool_df = dark_ben.iloc[:n_pool40].copy()
f3_test_df = pd.concat([dark_ben.iloc[n_pool40:], dark_oth], ignore_index=True)
dark_all_df = pd.concat([f3_pool_df, f3_test_df], ignore_index=True)     # order == cache order
assert len(f3_pool_df) == 40 and int((f3_test_df.label_int == 1).sum()) == 163
assert len(dark_all_df) == 2168 and int((dark_all_df.label_int == 1).sum()) == 203
y_light = train_df.label_int.values; y_dark = dark_all_df.label_int.values
print(f'light train {len(train_df)} | dark total {len(dark_all_df)} (benign {(y_dark==1).sum()})')

MODEL_IDS = {'clip': 'openai/clip-vit-large-patch14', 'vit': 'google/vit-base-patch16-224',
             'resnet50': 'torchvision', 'dinov2': 'facebook/dinov2-base'}

def get_backbone(name):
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
        p = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        return m.to(DEVICE).eval(), p
    if name == 'dinov2':
        from transformers import AutoModel, AutoImageProcessor
        return AutoModel.from_pretrained(mid).to(DEVICE).eval(), AutoImageProcessor.from_pretrained(mid)
    raise ValueError(name)

def extract(paths, name, backbone, proc, batch=32):
    from PIL import Image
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
    """Same file names and image order as F3. Uses the cache if present, otherwise extracts."""
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f'{name}__{tag}.npy')
    if os.path.exists(f):
        print(f'    cached: {name}/{tag}'); return np.load(f)
    bb, pr = get_backbone(name)
    X = extract(list(paths), name, bb, pr); np.save(f, X); del bb
    import gc; gc.collect()
    if DEVICE == 'cuda': torch.cuda.empty_cache()
    return X

def load_feats(name):
    Xl = cached_features('train', name, train_df.local_path)
    Xp = cached_features('pool', name, f3_pool_df.local_path)
    Xt = cached_features('test', name, f3_test_df.local_path)
    Xd = np.vstack([Xp, Xt]); assert len(Xl) == len(train_df) and len(Xd) == len(dark_all_df)
    return Xl, Xd

def primary_split(seed):
    """Class-stratified 200-image dark pool (162/19/19); the remainder is the test set."""
    rng = np.random.RandomState(seed); take = []
    for cls, k in zip((0, 1, 2), CFG['POOL']):
        c = np.where(y_dark == cls)[0]; take.append(rng.choice(c, k, replace=False))
    pool = np.concatenate(take); test = np.setdiff1d(np.arange(len(y_dark)), pool)
    return pool, test

_p, _t = primary_split(42)
assert int((y_dark[_t] == 1).sum()) == 184 and len(_t) == 1968, 'primary cohort sizes differ from the paper'
print('  cohort guard passed: primary pool 200 / test 1968 / test benign 184')

#### CELL 4b
def smote_nb1(Xc, yc, seed):
    from imblearn.over_sampling import SMOTE
    k = max(1, min(5, int(np.bincount(yc).min()) - 1))
    sf, sy = SMOTE(random_state=seed, k_neighbors=k).fit_resample(Xc, yc)
    sf = sf / np.maximum(np.linalg.norm(sf, axis=1, keepdims=True), 1e-8)
    return sf, sy


#### CELL 5
# ── CELL 5: run ──
BUDGET = dict(rel=dict(lr=1e-4, epochs=20), conv=dict(lr=1e-3, epochs=60))
TORCH_ARMS = [('B1 ERM torch, released budget',            dict(objective='erm', groups='tone', budget='rel')),
              ('B2 Group DRO tone-only, released budget',  dict(objective='dro', groups='tone', budget='rel')),
              ('B3 ERM torch, converged',                  dict(objective='erm', groups='tone', budget='conv')),
              ('B4 Group DRO tone-only, converged',        dict(objective='dro', groups='tone', budget='conv')),
              ('B5 Group DRO tone x class, converged',     dict(objective='dro', groups='tc',   budget='conv')),
              ('B6 Group DRO tone x class, released budget', dict(objective='dro', groups='tc', budget='rel'))]
ARM_ORDER = ['A1 LR baseline (light only)', 'A2 LR + real oversample', 'A3 DAGC sample-weighted LR (nb1)',
             'A4 DAGC gradient clipping (numpy)', 'A5 SMOTE combined arrays (as released)',
             'A6 SMOTE within dark-benign cell (numpy)', 'A0 ERM numpy (light + pool)'] + [a for a, _ in TORCH_ARMS]
rows, conf_log, preds, ytests = [], [], {}, {}
kw = dict(epochs=CFG['EPOCHS'], lr=CFG['LR'], wd=CFG['WD'])

def record(name, arm, sd, P, yte, extra=None):
    rc = recalls(P, yte); pred = P.argmax(1); M = confusion(P, yte)
    row = dict(model=name, arm=arm, seed=sd, demo_auc=auc_ovr(P, yte), overall_acc_dark=float((pred == yte).mean()),
               recall_nonneo=rc['non-neoplastic'], recall_benign=rc['benign'], recall_malignant=rc['malignant'],
               frac_test_pred_nonneo=float((pred == 0).mean()))
    row.update(extra or {})
    rows.append(row)
    conf_log.append(dict(model=name, arm=arm, seed=sd, confusion=M.tolist(), support=M.sum(1).tolist()))
    preds[f'{name}|{arm}|{sd}'] = P.astype(np.float32)

for name in CFG['MODELS']:
    print('=' * 66); print(name); print('=' * 66)
    Xl, Xd = load_feats(name)
    for sd in CFG['SEEDS']:
        pool, test = primary_split(sd); Xpo, ypo = Xd[pool], y_dark[pool]; Xte, yte = Xd[test], y_dark[test]
        ytests[sd] = yte
        rng = np.random.RandomState(sd)
        io = rng.choice(len(Xpo), CFG['N_OVERSAMPLE'], replace=True)
        Xos, yos = np.vstack([Xl, Xpo[io]]), np.concatenate([y_light, ypo[io]])
        Xfull, yfull = np.vstack([Xl, Xpo]), np.concatenate([y_light, ypo])
        tone_os = np.concatenate([np.zeros(len(Xl), int), np.ones(len(Xos) - len(Xl), int)])
        tone_f = np.concatenate([np.zeros(len(Xl), int), np.ones(len(Xpo), int)])
        lr_ = lambda: LogisticRegression(max_iter=1000, C=1.0, random_state=sd)
        record(name, ARM_ORDER[0], sd, lr_().fit(Xl, y_light).predict_proba(Xte), yte)
        record(name, ARM_ORDER[1], sd, lr_().fit(Xos, yos).predict_proba(Xte), yte)
        n_base = len(Xl); n_add = len(Xos) - n_base
        w = np.concatenate([np.full(n_base, (n_base + n_add) / (2 * n_base)), np.full(n_add, (n_base + n_add) / (2 * n_add))])
        record(name, ARM_ORDER[2], sd, lr_().fit(Xos, yos, sample_weight=w).predict_proba(Xte), yte)
        W, b = fit_dagc_clip(Xos, yos, tone_os, sd, clip_norm=CFG['DAGC_CLIP'], **kw)
        record(name, ARM_ORDER[3], sd, predict_proba(W, b, Xte), yte)
        sf, sy = smote_nb1(Xos, yos, sd)
        record(name, ARM_ORDER[4], sd, lr_().fit(sf, sy).predict_proba(Xte), yte, dict(smote_rows_after=len(sf)))
        Z = smote_within_cell(Xpo[ypo == 1], CFG['SMOTE_BUDGET'], sd)
        Xs, ys = np.vstack([Xfull, Z]), np.concatenate([yfull, np.ones(len(Z), int)])
        W, b = fit_erm(Xs, ys, sd, **kw)
        record(name, ARM_ORDER[5], sd, predict_proba(W, b, Xte), yte, dict(n_pool_benign=int((ypo == 1).sum()), n_synthetic=len(Z)))
        W, b = fit_erm(Xfull, yfull, sd, **kw)
        record(name, ARM_ORDER[6], sd, predict_proba(W, b, Xte), yte)
        gdefs = dict(tone=tone_f, tc=tone_f * 3 + yfull)
        for arm, spec in TORCH_ARMS:
            P, info = train_torch(Xfull, yfull, gdefs[spec['groups']], Xte, yte, sd, spec['objective'], 'random', 'asran', **BUDGET[spec['budget']])
            record(name, arm, sd, P, yte, {k: v for k, v in info.items() if k != 'final_weights'})
    s = pd.DataFrame([r for r in rows if r['model'] == name])
    print(s.groupby('arm', sort=False)[['demo_auc', 'overall_acc_dark', 'recall_nonneo', 'recall_benign', 'recall_malignant', 'frac_test_pred_nonneo']].mean().round(3).to_string())

res = pd.DataFrame(rows); res.to_csv('M_results.csv', index=False)
json.dump(conf_log, open('M_confusion.json', 'w'))
np.savez_compressed('M_predictions.npz', **{f'ytest_seed{k}': v for k, v in ytests.items()}, **{k.replace('|', '__'): v for k, v in preds.items()})
print('saved M_results.csv, M_confusion.json, M_predictions.npz')

#### CELL 6
# ── CELL 6: R2.9 statistics (printed so every number can be READ) ──
from sklearn.metrics import roc_curve
lines = []
def P_(s=''):
    print(s); lines.append(s)
NB = 1000; brng = np.random.RandomState(123)
SEEDS = CFG['SEEDS']
# one set of bootstrap image-weights per seed, SHARED by every arm -> paired differences are paired
Wb = {sd: brng.multinomial(len(ytests[sd]), np.full(len(ytests[sd]), 1.0 / len(ytests[sd])), size=NB).astype(np.float32) for sd in SEEDS}
CLS = {'non-neoplastic': 0, 'benign': 1, 'malignant': 2}

def recall_boot(name, arm, c):
    """Bootstrap distribution of class recall: resample test images within each seed, average over seeds."""
    out = np.zeros(NB)
    for sd in SEEDS:
        y = ytests[sd]; pred = preds[f'{name}|{arm}|{sd}'].argmax(1)
        num = Wb[sd] @ ((pred == c) & (y == c)).astype(np.float32); den = Wb[sd] @ (y == c).astype(np.float32)
        out += num / np.maximum(den, 1)
    return out / len(SEEDS)

def ci(v): return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

stats_out = {}
P_('DECISION RULE: predicted class = argmax of the softmax / predict_proba (no tuned threshold). Recalls below are at that operating point;')
P_('AUC and fixed-FPR sensitivity are reported separately. CIs: bootstrap over test images (within seed), averaged over 5 seeds; 1000 draws.\n')

P_('=== 1. CONFUSION MATRICES (mean over 5 seeds; rows = true class, cols = predicted; classes: non-neoplastic, benign, malignant) ===')
cl = pd.DataFrame(conf_log)
for name in CFG['MODELS']:
    P_(f'--- {name} ---')
    for arm in ARM_ORDER:
        sub = cl[(cl.model == name) & (cl.arm == arm)]
        M = np.mean([np.array(c) for c in sub.confusion], axis=0); sup = np.mean([np.array(c) for c in sub.support], axis=0)
        P_(f"{arm:46s} support {sup.round(1).tolist()} | " + ' / '.join('[' + ' '.join(f'{v:7.1f}' for v in r) + ']' for r in M))

P_('\n=== 2. CLASS RECALL with 95% CI, plus AUC (discrimination) and overall dark-skin accuracy ===')
for name in CFG['MODELS']:
    P_(f'--- {name} ---')
    for arm in ARM_ORDER:
        s = res[(res.model == name) & (res.arm == arm)]
        parts = []
        for cn, c in CLS.items():
            v = recall_boot(name, arm, c); lo, hi = ci(v)
            parts.append(f"{cn[:6]} {s['recall_' + ('nonneo' if c == 0 else cn)].mean():.3f} [{lo:.3f},{hi:.3f}]")
        P_(f"{arm:46s} " + ' | '.join(parts) + f" | AUC {s.demo_auc.mean():.3f} | overall {s.overall_acc_dark.mean():.3f}")
        stats_out[f'{name}|{arm}'] = dict(auc=float(s.demo_auc.mean()), overall=float(s.overall_acc_dark.mean()))

CONTRASTS = [('B2 Group DRO tone-only, released budget', 'B1 ERM torch, released budget', 'released Group DRO minus matched ERM (released budget)'),
             ('B4 Group DRO tone-only, converged', 'B3 ERM torch, converged', 'Group DRO tone-only minus ERM (converged)'),
             ('B5 Group DRO tone x class, converged', 'B4 Group DRO tone-only, converged', 'tone x class minus tone-only (converged)'),
             ('B5 Group DRO tone x class, converged', 'B3 ERM torch, converged', 'tone x class minus ERM (converged)'),
             ('B6 Group DRO tone x class, released budget', 'B1 ERM torch, released budget', 'tone x class minus ERM (released budget)'),
             ('A5 SMOTE combined arrays (as released)', 'A1 LR baseline (light only)', 'SMOTE as released minus LR baseline'),
             ('A6 SMOTE within dark-benign cell (numpy)', 'A0 ERM numpy (light + pool)', 'SMOTE within cell minus matched ERM'),
             ('A6 SMOTE within dark-benign cell (numpy)', 'A5 SMOTE combined arrays (as released)', 'SMOTE within cell minus SMOTE as released'),
             ('A4 DAGC gradient clipping (numpy)', 'A0 ERM numpy (light + pool)', 'DAGC clipping minus matched ERM'),
             ('A3 DAGC sample-weighted LR (nb1)', 'A1 LR baseline (light only)', 'DAGC sample-weighted minus LR baseline'),
             ('A2 LR + real oversample', 'A1 LR baseline (light only)', 'real oversample minus LR baseline')]
P_('\n=== 3. PAIRED DIFFERENCES in class recall (first minus second; paired bootstrap over the same test images; 95% CI) ===')
for name in CFG['MODELS']:
    P_(f'--- {name} ---')
    for a, b, lab in CONTRASTS:
        parts = []
        for cn in ('non-neoplastic', 'benign', 'malignant'):
            d = recall_boot(name, a, CLS[cn]) - recall_boot(name, b, CLS[cn]); lo, hi = ci(d)
            parts.append(f"{cn[:6]} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
            stats_out[f'{name}|{lab}|{cn}'] = dict(diff=float(d.mean()), lo=lo, hi=hi)
        P_(f"{lab:58s} " + ' | '.join(parts))

P_('\n=== 4. MATCHED OPERATING POINT: one-vs-rest AUC and sensitivity at a fixed 20% false-positive rate (mean over seeds) ===')
P_('A change in argmax recall with unchanged AUC / fixed-FPR sensitivity is a shifted decision; a change in both is lost or gained discrimination.')
def sens_at_fpr(y_bin, score, fpr0=0.20):
    fpr, tpr, _ = roc_curve(y_bin, score); return float(np.interp(fpr0, fpr, tpr))
for name in CFG['MODELS']:
    P_(f'--- {name} ---')
    for arm in ARM_ORDER:
        vals = {c: [] for c in ('benign', 'malignant')}; aucs = {c: [] for c in vals}; rec = {c: [] for c in vals}
        for sd in SEEDS:
            y = ytests[sd]; Pm = preds[f'{name}|{arm}|{sd}']
            for cn in vals:
                c = CLS[cn]; yb = (y == c).astype(int)
                vals[cn].append(sens_at_fpr(yb, Pm[:, c])); aucs[cn].append(roc_auc_score(yb, Pm[:, c]))
                rec[cn].append(float(((Pm.argmax(1) == c) & (y == c)).sum() / (y == c).sum()))
        P_(f"{arm:46s} " + ' | '.join(f"{cn[:6]}: argmax recall {np.mean(rec[cn]):.3f}, OvR-AUC {np.mean(aucs[cn]):.3f}, sens@FPR20 {np.mean(vals[cn]):.3f}" for cn in vals))
        for cn in vals: stats_out[f'{name}|{arm}|{cn}|opt'] = dict(recall=float(np.mean(rec[cn])), auc=float(np.mean(aucs[cn])), sens_fpr20=float(np.mean(vals[cn])))

json.dump(stats_out, open('M_stats.json', 'w'), indent=1)
open('M_summary.txt', 'w').write('\n'.join(lines))
P_('\nSaved M_stats.json, M_summary.txt. Paste this whole output back.')

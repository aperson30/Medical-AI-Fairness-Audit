# ============================================================
# Analysis N - Budget sensitivity of the matched controls (Round 2, robustness)
#
# WHY. Every "converged" statement in the manuscript rests on one setting (Adam, lr 1e-3, 60 epochs). A reviewer can fairly ask
# whether that setting is special. This notebook repeats the three matched arms (ERM, Group DRO over tone, Group DRO over
# tone x class) over a grid of training budgets and reports, at each budget, what the manuscript's three claims need:
#   (1) is tone-only Group DRO ~ ERM once the probe is trained?           (benign/malignant recall, overall accuracy)
#   (2) does tone x class change the outcome at every budget?            (paired difference per seed)
#   (3) is the change a shift of the decision rule, not better discrimination?  (sensitivity at a fixed 20% FPR)
# It also reports final training cross-entropy and the fraction of test images predicted non-neoplastic, so the budget at which a
# probe stops returning a single class is visible, and a fully converged scikit-learn logistic regression as an external reference
# for what "converged" means on these features.
#
# DESIGN. Primary cohort (200-image class-stratified dark pool 162/19/19; test 1968 = 1595 / 184 / 189), 5 seeds, 4 backbones.
# One torch trainer (the one used in analysis H and M). Budgets (lr, epochs), minibatch 64, Adam, eta 0.01:
#     (1e-4, 20) released | (1e-4, 100) | (1e-3, 20) | (1e-3, 60) converged | (1e-2, 60)
# ENVIRONMENT Kaggle, GPU T4. Attach Fitzpatrick17k; attach the F3/M notebook output (or upload featcache/) to skip extraction.
# RUNTIME ~45 min with cache (5 budgets x 3 arms x 5 seeds x 4 backbones = 300 fits), ~90 min without.
# OUTPUT  N_results.csv, N_summary.txt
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

#### CELL 5
# ── CELL 5: run ──
from sklearn.metrics import roc_curve
BUDGETS = [('released (lr 1e-4, 20 ep)', 1e-4, 20), ('lr 1e-4, 100 ep', 1e-4, 100), ('lr 1e-3, 20 ep', 1e-3, 20),
           ('converged (lr 1e-3, 60 ep)', 1e-3, 60), ('lr 1e-2, 60 ep', 1e-2, 60)]
ARMSN = [('ERM', dict(objective='erm', groups='tone')), ('DRO tone-only', dict(objective='dro', groups='tone')),
         ('DRO tone x class', dict(objective='dro', groups='tc'))]
def sens_at_fpr(y_bin, score, fpr0=0.20):
    fpr, tpr, _ = roc_curve(y_bin, score); return float(np.interp(fpr0, fpr, tpr))
rows = []
for name in CFG['MODELS']:
    print('=' * 66); print(name); print('=' * 66)
    Xl, Xd = load_feats(name)
    for sd in CFG['SEEDS']:
        pool, test = primary_split(sd); Xpo, ypo = Xd[pool], y_dark[pool]; Xte, yte = Xd[test], y_dark[test]
        Xfull, yfull = np.vstack([Xl, Xpo]), np.concatenate([y_light, ypo])
        tone_f = np.concatenate([np.zeros(len(Xl), int), np.ones(len(Xpo), int)]); gdefs = dict(tone=tone_f, tc=tone_f * 3 + yfull)
        # fully converged reference: scikit-learn logistic regression, light + pool, same rows as the torch arms
        P = LogisticRegression(max_iter=5000, C=1.0, random_state=sd).fit(Xfull, yfull).predict_proba(Xte)
        pred = P.argmax(1); rc = recalls(P, yte)
        rows.append(dict(model=name, budget='sklearn LR (lbfgs, fully converged)', arm='ERM (reference)', seed=sd, overall=float((pred == yte).mean()),
                         nn=rc['non-neoplastic'], b=rc['benign'], m=rc['malignant'], pred_nonneo=float((pred == 0).mean()), train_ce=np.nan,
                         b_sens=sens_at_fpr((yte == 1).astype(int), P[:, 1]), m_sens=sens_at_fpr((yte == 2).astype(int), P[:, 2]), auc=auc_ovr(P, yte)))
        for bname, lr_, ep in BUDGETS:
            for aname, spec in ARMSN:
                P, info = train_torch(Xfull, yfull, gdefs[spec['groups']], Xte, yte, sd, spec['objective'], 'random', 'asran', lr=lr_, epochs=ep)
                pred = P.argmax(1); rc = recalls(P, yte)
                rows.append(dict(model=name, budget=bname, arm=aname, seed=sd, overall=float((pred == yte).mean()), nn=rc['non-neoplastic'], b=rc['benign'],
                                 m=rc['malignant'], pred_nonneo=float((pred == 0).mean()), train_ce=info['train_ce'],
                                 b_sens=sens_at_fpr((yte == 1).astype(int), P[:, 1]), m_sens=sens_at_fpr((yte == 2).astype(int), P[:, 2]), auc=auc_ovr(P, yte)))
    print(f'  done {name}', flush=True)
res = pd.DataFrame(rows); res.to_csv('N_results.csv', index=False)
print('saved N_results.csv')

#### CELL 6
# ── CELL 6: numbers to READ ──
lines = []
def P_(s=''):
    print(s); lines.append(s)
res = pd.read_csv('N_results.csv')
order = ['sklearn LR (lbfgs, fully converged)'] + [b for b, _, _ in BUDGETS]
P_('=== A. Mean over 5 seeds, per backbone and budget (recalls at argmax; sens@FPR20 = one-vs-rest sensitivity at a fixed 20% FPR) ===')
for name in CFG['MODELS']:
    P_(name)
    for b in order:
        for a in (['ERM (reference)'] if b.startswith('sklearn') else [x for x, _ in ARMSN]):
            s = res[(res.model == name) & (res.budget == b) & (res.arm == a)]
            P_(f"  {b[:34]:34s} {a:17s} nn {s.nn.mean():.3f} | benign {s.b.mean():.3f}+/-{s.b.std():.3f} | malig {s.m.mean():.3f} | overall {s.overall.mean():.3f} | "
               f"pred_nonneo {s.pred_nonneo.mean():.3f} | train_ce {s.train_ce.mean():.3f} | benign sens@FPR20 {s.b_sens.mean():.3f} | malig sens@FPR20 {s.m_sens.mean():.3f}")
    P_()
P_('=== B. The three claims at every budget (paired by seed; mean difference and its SD across the 5 seeds) ===')
for name in CFG['MODELS']:
    P_(name)
    for b, _, _ in BUDGETS:
        g = lambda a: res[(res.model == name) & (res.budget == b) & (res.arm == a)].sort_values('seed')
        e, t, c = g('ERM'), g('DRO tone-only'), g('DRO tone x class')
        d1b, d1m = (t.b.values - e.b.values), (t.m.values - e.m.values)
        d2b, d2m, d2n = (c.b.values - t.b.values), (c.m.values - t.m.values), (c.nn.values - t.nn.values)
        d3 = (c.b_sens.values - t.b_sens.values)
        P_(f"  {b[:30]:30s} (1) tone-only - ERM: benign {d1b.mean():+.3f} (sd {d1b.std(ddof=1):.3f}), malig {d1m.mean():+.3f} | (2) tone x class - tone-only: benign {d2b.mean():+.3f} (sd {d2b.std(ddof=1):.3f}), "
           f"malig {d2m.mean():+.3f}, nonneo {d2n.mean():+.3f} | (3) benign sens@FPR20 change {d3.mean():+.3f} (sd {d3.std(ddof=1):.3f})")
    P_()
open('N_summary.txt', 'w').write('\n'.join(lines))
P_('Saved N_summary.txt. Paste this whole output back.')

"""Parse the executed Round-2 notebooks (code/14_round2) into dictionaries.

Everything the manuscript quotes about the Round-2 experiments is READ from the
printed output of an executed notebook, never typed in. This module is the single
place those outputs are parsed; verify_round2.py compares the manuscript against it.
"""
import json, os, re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '14_round2')

def _stdout(nbname):
    nb = json.load(open(os.path.join(ROOT, nbname)))
    return ''.join(''.join(o.get('text', [])) for c in nb['cells'] if c['cell_type'] == 'code'
                   for o in c.get('outputs', []) if o.get('output_type') == 'stream')

def _models(sec):
    return {m.group(1): m.group(2) for m in re.finditer(r'--- (\w+) ---\n(.*?)(?=\n--- |\n=== |\Z)', sec, re.S)}

# ------------------------------------------------------------------ M
def load_M(nb='M_final_matrix_R29_statistics.ipynb'):
    t = _stdout(nb); s = t[t.find('DECISION RULE'):]
    i1, i2, i3, i4 = s.find('=== 1.'), s.find('=== 2.'), s.find('=== 3.'), s.find('=== 4.')
    out = dict(recall={}, opt={}, paired={}, confusion={})
    for mod, body in _models(s[i2:i3]).items():
        for line in body.strip().split('\n'):
            m = re.match(r'(.+?)\s{2,}non-ne ([\d.]+) \[([\d.]+),([\d.]+)\] \| benign ([\d.]+) \[([\d.]+),([\d.]+)\] \| malign ([\d.]+) \[([\d.]+),([\d.]+)\] \| AUC ([\d.]+) \| overall ([\d.]+)', line)
            if m:
                v = [float(x) for x in m.groups()[1:]]
                out['recall'][(mod, m.group(1).strip())] = dict(nn=v[0], nn_lo=v[1], nn_hi=v[2], b=v[3], b_lo=v[4], b_hi=v[5],
                                                                 m=v[6], m_lo=v[7], m_hi=v[8], auc=v[9], overall=v[10])
    for mod, body in _models(s[i4:]).items():
        for line in body.strip().split('\n'):
            m = re.match(r'(.+?)\s{2,}benign: argmax recall ([\d.]+), OvR-AUC ([\d.]+), sens@FPR20 ([\d.]+) \| malign: argmax recall ([\d.]+), OvR-AUC ([\d.]+), sens@FPR20 ([\d.]+)', line)
            if m:
                out['opt'][(mod, m.group(1).strip())] = dict(b_rec=float(m.group(2)), b_auc=float(m.group(3)), b_sens=float(m.group(4)),
                                                              m_rec=float(m.group(5)), m_auc=float(m.group(6)), m_sens=float(m.group(7)))
    for mod, body in _models(s[i3:i4]).items():
        for line in body.strip().split('\n'):
            m = re.match(r'(.+?)\s{2,}non-ne ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] \| benign ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] \| malign ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]', line)
            if m:
                v = [float(x) for x in m.groups()[1:]]
                out['paired'][(mod, m.group(1).strip())] = dict(nn=v[0], nn_lo=v[1], nn_hi=v[2], b=v[3], b_lo=v[4], b_hi=v[5], m=v[6], m_lo=v[7], m_hi=v[8])
    for mod, body in _models(s[i1:i2]).items():
        for line in body.strip().split('\n'):
            m = re.match(r'(.+?)\s{2,}support \[([\d., ]+)\] \| (.*)', line)
            if m:
                rows = re.findall(r'\[([^\]]+)\]', m.group(3))
                out['confusion'][(mod, m.group(1).strip())] = dict(support=[float(x) for x in m.group(2).split(',')],
                                                                    matrix=[[float(x) for x in r.split()] for r in rows])
    return out

# ------------------------------------------------------------------ H
def load_H(nb='analysis-h.ipynb'):
    t = _stdout(nb); out = {}
    cur = None
    for line in t.split('\n'):
        if line.strip() in ('clip', 'vit', 'resnet50', 'dinov2'): cur = line.strip(); continue
        m = re.match(r'\s+(E\d .+?)\s{2,}AUC ([\d.]+) \| overall ([\d.]+) \| nonneo ([\d.]+) \| benign ([\d.]+)\+/-([\d.]+) \| malig ([\d.]+) \| pred_nonneo ([\d.]+) \| train_ce ([\d.]+) train_acc ([\d.]+)(.*)', line)
        if m and cur:
            d = dict(auc=float(m.group(2)), overall=float(m.group(3)), nn=float(m.group(4)), b=float(m.group(5)), m=float(m.group(7)),
                     pred_nonneo=float(m.group(8)), train_ce=float(m.group(9)), train_acc=float(m.group(10)))
            q = re.search(r'collapse\(0\.02/G\) (\d)/5, q_min ([\d.]+)', m.group(11))
            if q: d.update(collapse=int(q.group(1)), q_min=float(q.group(2)))
            out[(cur, m.group(1).strip())] = d
    return out


# ------------------------------------------------------------------ G (NumPy full-batch engine, primary cohort)
def load_G(nb='analysis-g-primary-intervention-matrix.ipynb'):
    t = _stdout(nb); blk = t[t.index('=== PRIMARY cohort'):t.index('=== HELDOUT cohort')]; out = {}; cur = None
    for line in blk.split('\n'):
        if line.strip() in ('clip', 'vit', 'resnet50', 'dinov2'): cur = line.strip(); continue
        m = re.match(r'\s+(M[0-6]) (.+?)\s{2,}AUC ([\d.]+) \| overall ([\d.]+) \| benign ([\d.]+)\+/-([\d.]+) \| nonneo ([\d.]+) \| malig ([\d.]+)', line)
        if m and cur: out[(cur, m.group(1))] = dict(label=m.group(2), auc=float(m.group(3)), overall=float(m.group(4)), b=float(m.group(5)), nn=float(m.group(7)), m=float(m.group(8)))
    return out

# ------------------------------------------------------------------ F3
def load_F3(nb='F3_heldout_pool_populated_groups.ipynb'):
    t = _stdout(nb); out = {}
    k = t.find('=== C. Per-row summary'); k2 = t.find('=== D.')
    cur = None
    for line in t[k:k2].split('\n'):
        if line.strip() in ('CLIP ViT-L/14', 'ViT-B/16', 'ResNet-50', 'DINOv2-Base'): cur = line.strip(); continue
        m = re.match(r'\s+(.+?)\s{2,}AUC ([\d.]+)\+/-([\d.]+) \| overall-acc ([\d.]+) \| benign ([\d.]+)\+/-([\d.]+) \| nonneo ([\d.]+) \| malig ([\d.]+)(.*)', line)
        if m and cur:
            d = dict(auc=float(m.group(2)), auc_sd=float(m.group(3)), overall=float(m.group(4)), b=float(m.group(5)), b_sd=float(m.group(6)),
                     nn=float(m.group(7)), m=float(m.group(8)))
            q = re.search(r'collapse\(0\.02/G_pop\) (\d)/5, q_min_pop ([\d.]+)', m.group(9))
            if q: d.update(collapse=int(q.group(1)), q_min_pop=float(q.group(2)))
            out[(cur, m.group(1).strip())] = d
    sel = {}
    k3 = t.find('=== D.')
    for line in t[k3:].split('\n'):
        m = re.match(r'\s+(max [\w ()-]+?)\s+-> (.+?)\s+\(([\d.]+)\)', line)
        if m: sel[m.group(1).strip()] = (m.group(2).strip(), float(m.group(3)))
    out['selection'] = sel
    # populated-group weights (section B of the notebook output)
    w = {}
    kb = t.find('=== B.'); kc = t.find('=== C.')
    for line in t[kb:kc].split('\n'):
        m = re.match(r'(CLIP ViT-L/14|ViT-B/16|ResNet-50|DINOv2-Base)\s+(DRO [\w .]+?)\s+ids=\[([\d, ]+)\] sizes=\[([\d, ]+)\] weights=\[([\d., ]+)\] G_pop=(\d) collapse\(0\.02/G\)=(\w+)', line)
        if m:
            w[(m.group(1), m.group(2).strip())] = dict(ids=[int(x) for x in m.group(3).split(',')], sizes=[int(x) for x in m.group(4).split(',')],
                                                      weights=[float(x) for x in m.group(5).split(',')], G=int(m.group(6)), collapse=m.group(7) == 'True')
    out['weights'] = w
    return out

# ------------------------------------------------------------------ L
def load_L(nb='analysis-l-skin-tone-annotation-agreement-by-dia.ipynb'):
    import glob
    cand = [os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith(('analysis-l', 'L_annotation')) and f.endswith('.ipynb')]
    assert cand, 'annotation notebook (L) not found in 14_round2'
    nbj = json.load(open(cand[0]))
    t = ''.join(''.join(o.get('text', [])) for c in nbj['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'stream')
    out = {}
    for m in re.finditer(r'^(ALL classes \(pooled\)|non-neoplastic|benign|malignant)\s+n=\s*(\d+) \| dark by either\s+(\d+) both\s+(\d+) \(annotator-only (\d+), centaur-only (\d+)\) \| disputed ([\d.]+)% \[([\d.]+), ([\d.]+)\] \| binary kappa ([\d.]+) \[([\d.]+), ([\d.]+)\] \| 6-level kappa ([\d.]+) \(quadratic ([\d.]+)\), exact ([\d.]+), within-1 ([\d.]+)', t, re.M):
        g = m.groups()
        out[g[0]] = dict(n=int(g[1]), either=int(g[2]), both=int(g[3]), a_only=int(g[4]), c_only=int(g[5]), disputed=float(g[6]), d_lo=float(g[7]), d_hi=float(g[8]),
                         kappa=float(g[9]), k_lo=float(g[10]), k_hi=float(g[11]), k6=float(g[12]), k6q=float(g[13]), exact=float(g[14]), within1=float(g[15]))
    m = re.search(r'of those, rated by the second annotation: (\d+); also called dark by the second annotation: (\d+) \(([\d.]+)%, Wilson 95% \[([\d.]+), ([\d.]+)\]\)', t)
    out['cell'] = dict(rated=int(m.group(1)), retained=int(m.group(2)), pct=float(m.group(3)), lo=float(m.group(4)), hi=float(m.group(5)))
    m = re.search(r'REMOVES (\d+) of (\d+) \(([\d.]+)%\) from the cell', t); out['cell'].update(removed=int(m.group(1)))
    m = re.search(r'second annotation calls dark but the annotator scale does not: (\d+)', t); out['cell']['added'] = int(m.group(1))
    m = re.search(r'benign\s+vs the other two classes: disputed \d+/\d+ vs \d+/\d+ \| OR ([\d.]+), p = ([\d.e-]+)', t)
    out['fisher_benign'] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r'annotator-dark benign images in the 3-class dataset: (\d+)', t); out['cell']['total'] = int(m.group(1))
    m = re.search(r'malignant\s+vs the other two classes: disputed \d+/\d+ vs \d+/\d+ \| OR ([\d.]+), p = ([\d.e-]+)', t); out['fisher_malignant'] = (float(m.group(1)), float(m.group(2)))
    return out


# ------------------------------------------------------------------ O (Analysis O v2: the single source for Table 3 / Figure 1 / S19-S21)
def load_O(path='O_stats.json'):
    """O_stats.json keys are 'model|arm|metric' -> [estimate, lo, hi] (arm = a method, or 'A minus B' for a paired difference).
    Intervals are two-level bootstrap with ONE image resample shared across seeds and arms."""
    d = json.load(open(os.path.join(ROOT, path)))
    out = dict(arm={}, paired={})
    for k, v in d.items():
        mod, arm, met = k.split('|')
        tgt = out['paired'] if ' minus ' in arm else out['arm']
        tgt.setdefault((mod, arm), {})[met] = tuple(v)
    return out

def load_O_clipping(nb='O_discrimination_and_controls.ipynb'):
    """Section D of analysis O: fraction of group gradients above the clip norm and the mean raw gradient norms (light, dark)."""
    t = _stdout(nb); k = t.find('=== D.'); out = {}
    for m in re.finditer(r'^\s+(clip|vit|resnet50|dinov2)\s+fraction clipped ([\d.]+) \| mean raw gradient norm per group \(light, dark\): ([\d.]+), ([\d.]+)', t[k:], re.M):
        out[m.group(1)] = dict(frac=float(m.group(2)), light=float(m.group(3)), dark=float(m.group(4)))
    return out

def load_O_confusion(nb='O_discrimination_and_controls.ipynb'):
    """Section E of analysis O: mean confusion matrices (rows true non-neo/benign/malig) and supports, per model and arm."""
    t = _stdout(nb); k = t.find('=== E.'); out = {}; cur = None
    for line in t[k:].split('\n'):
        if line.strip() in ('clip', 'vit', 'resnet50', 'dinov2'): cur = line.strip(); continue
        m = re.match(r'\s+(.+?)\s{2,}support \[([\d., ]+)\] \| (.*)', line)
        if m and cur:
            rows = re.findall(r'\[([^\]]+)\]', m.group(3))
            out[(cur, m.group(1).strip())] = dict(support=[float(x) for x in m.group(2).split(',')], matrix=[[float(x) for x in r.split()] for r in rows])
    return out

if __name__ == '__main__':
    M = load_M(); H = load_H(); F = load_F3(); L = load_L()
    print('M recall', len(M['recall']), 'opt', len(M['opt']), 'paired', len(M['paired']), 'confusion', len(M['confusion']))
    print('H', len(H), 'F3', len(F), 'L', list(L)[:6])

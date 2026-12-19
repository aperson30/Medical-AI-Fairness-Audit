#!/usr/bin/env python3
"""Round-2 verification harness for Access-2026-24838.

Usage:   python3 verify_round2.py [path/to/paper.tex]      (default: ../../paper_round2.tex)
         python3 verify_round2.py --selftest               (plants defects, proves they are caught)

What it does
  1. Re-derives every Round-2 number quoted in the manuscript from the PRINTED OUTPUT of the executed
     notebooks in code/14_round2 (parsed by round2_sources.py) and fails on any mismatch.
  2. Regenerates the expected cell strings of the main results table and fails on any typo.
  3. Structure: balanced braces, every \\ref has a \\label, every \\cite resolves, no uncited bibitem,
     abstract <= 250 words, retired phrases absent.
  Values carried over unchanged from Round 1 (baseline table, SCIN) are checked by the Round-1 harness
  (verify.py) and are only presence-checked here.
Exit code 0 = all checks pass.
"""
import re, sys, os, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round2_sources as R

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, '..', '..', 'paper_round2.tex')
fails, warns, checked = [], [], [0]

def fail(m): fails.append(m)
def warn(m): warns.append(m)

def f3(x): return f'{x:.3f}'
def sgn(x): return f'{x:+.3f}'

def run(path):
    tex = open(path).read()
    flat = re.sub(r'\s+', ' ', tex)
    body = tex[:tex.index('\\begin{thebibliography}')] if '\\begin{thebibliography}' in tex else tex

    def need(desc, lit):
        checked[0] += 1
        if lit not in flat: fail(f'{desc}: expected {lit!r} in the manuscript')

    def need_re(desc, pat):
        checked[0] += 1
        if not re.search(pat, flat): fail(f'{desc}: pattern {pat!r} not found')

    O, H, F = R.load_O(), R.load_H(), R.load_F3()
    try: L = R.load_L()
    except AssertionError: L = None; warn('annotation notebook (L) not found in code/14_round2: annotation numbers NOT verified')

    # Round-2 source of record for the primary cohort is analysis O v2 (one shared image resample across seeds and arms);
    # analysis M (independent per-seed resamples, intervals ~2.3x too narrow) is superseded and is no longer read.
    def _est(d, k): return d[k][0]
    def rc(mod, arm):
        a = O['arm'][(mod, arm)]
        return dict(nn=a['nn'][0], nn_lo=a['nn'][1], nn_hi=a['nn'][2], b=a['b'][0], b_lo=a['b'][1], b_hi=a['b'][2],
                    m=a['m'][0], m_lo=a['m'][1], m_hi=a['m'][2], auc=a['macro_auc'][0], overall=a['overall'][0])
    def op(mod, arm):
        a = O['arm'][(mod, arm)]
        return dict(b_rec=a['b'][0], b_auc=a['b_auc'][0], b_sens=a['b_sens'][0], b_sens_lo=a['b_sens'][1], b_sens_hi=a['b_sens'][2],
                    m_rec=a['m'][0], m_auc=a['m_auc'][0], m_sens=a['m_sens'][0])
    PLAB = {'Group DRO tone-only minus ERM (converged)': 'tone-only DRO minus ERM',
            'tone x class minus tone-only (converged)': 'tone x class DRO minus tone-only DRO',
            'tone x class minus ERM (converged)': 'tone x class DRO minus ERM',
            'SMOTE within cell minus SMOTE as released': 'SMOTE within cell minus SMOTE as released (same engine)',
            'SMOTE within cell minus matched ERM': 'SMOTE within cell (NumPy) minus ERM on the same rows',
            'DAGC sample-weighted minus LR baseline': 'sample-weighted DAGC minus LR on the same rows',
            'DAGC clipping minus matched ERM': 'gradient-clipping DAGC minus ERM on the same rows',
            'class-weighted ERM minus ERM': 'class-weighted ERM minus ERM',
            'tone x class DRO minus class-weighted ERM': 'tone x class DRO minus class-weighted ERM',
            'tone x class DRO minus tone x class-weighted ERM': 'tone x class DRO minus tone x class-weighted ERM'}
    def pd_(mod, lab):
        p = O['paired'][(mod, PLAB.get(lab, lab))]
        return dict(nn=p['nn'][0], nn_lo=p['nn'][1], nn_hi=p['nn'][2], b=p['b'][0], b_lo=p['b'][1], b_hi=p['b'][2],
                    m=p['m'][0], m_lo=p['m'][1], m_hi=p['m'][2], bs=p['b_sens'][0], bs_lo=p['b_sens'][1], bs_hi=p['b_sens'][2],
                    ba=p['b_auc'][0], ba_lo=p['b_auc'][1], ba_hi=p['b_auc'][2])
    A = dict(base='A1 LR, light only', os='S0 LR on resampled rows', dagcw='S2 sample-weighted DAGC',
             dagcc='N1 gradient-clipping DAGC', smote='S1 SMOTE as released',
             smotec='N3 SMOTE within cell (NumPy)', smotelr='S3 SMOTE within cell (LR engine)', erm_np='N2 ERM on pool rows',
             erm_rel='R0 ERM, released budget', dro_rel='R1 Group DRO tone-only, released budget',
             erm_conv='T0 ERM', dro_conv='T3 Group DRO tone-only', tc_conv='T4 Group DRO tone x class',
             cw='T1 class-weighted ERM', tcw='T2 tone x class-weighted ERM')
    MODS = ['clip', 'vit', 'resnet50', 'dinov2']

    # ---- Table 3 (primary results, CLIP): every cell regenerated from the notebook output
    rows = [('LR baseline, light only', 'base'), ('LR + real oversample', 'os'), ('DAGC, sample-weighted', 'dagcw'),
            ('SMOTE as released', 'smote'), ('SMOTE within cell (LR engine)', 'smotelr'), ('ERM, NumPy, light + pool', 'erm_np'),
            ('DAGC, gradient clipping', 'dagcc'), ('SMOTE within cell (NumPy)', 'smotec'), ('ERM, released budget', 'erm_rel'),
            ('Group DRO tone, released budget', 'dro_rel'), ('ERM, converged', 'erm_conv'), ('Class-weighted ERM, converged', 'cw'),
            ('Group DRO tone, converged', 'dro_conv'), ('Group DRO tone $\\times$ class, converged', 'tc_conv')]
    for label, key in rows:
        r, o = rc('clip', A[key]), op('clip', A[key])
        m = re.search(re.escape(label) + r' &(.*?)\\\\', tex, re.S)
        if not m: fail(f'Table 3 row missing: {label}'); continue
        row = re.sub(r'\s+', ' ', m.group(1)); checked[0] += 1
        exp = [f"{f3(r['nn'])} [{f3(r['nn_lo'])}, {f3(r['nn_hi'])}]", f"{f3(r['b'])} [{f3(r['b_lo'])}, {f3(r['b_hi'])}]",
               f"{f3(r['m'])} [{f3(r['m_lo'])}, {f3(r['m_hi'])}]", f3(r['auc']), f3(r['overall']), f"{f3(o['b_sens'])} [{f3(o['b_sens_lo'])}, {f3(o['b_sens_hi'])}]", f3(o['m_sens'])]
        for e in exp:
            if e not in row: fail(f'Table 3 [{label}]: expected cell {e!r} not in row {row!r}')

    # ---- Abstract and headline results
    e, c, t = rc('clip', A['erm_conv']), rc('clip', A['tc_conv']), rc('clip', A['dro_conv'])
    need('abstract overall accuracy released', f3(rc('clip', A['dro_rel'])['overall']))
    need('abstract AUC released', f3(rc('clip', A['dro_rel'])['auc']))
    need('abstract baseline AUC', f3(rc('clip', A['base'])['auc']))
    need('abstract benign tone-only -> tone x class', f"benign recall from {f3(t['b'])} to {f3(c['b'])}")
    need('abstract malignant', f"malignant recall from {f3(t['m'])} to {f3(c['m'])}")
    need('abstract non-neoplastic', f"non-neoplastic recall fell from {f3(t['nn'])} to {f3(c['nn'])}")
    need('abstract sens@FPR20', f"({f3(op('clip', A['erm_conv'])['b_sens'])} for ERM, {f3(op('clip', A['tc_conv'])['b_sens'])})")


    # every occurrence of a repeated headline claim must carry the same values (not just one occurrence)
    def need_all(desc, start, expected_end, kind):
        """Every 'KIND recall from START to X' with START equal to the tone-only value must end at the tone x class value."""
        hits = re.findall(kind + r' recall (?:fell |rises )?from \$?' + re.escape(start) + r'\$? to \$?([0-9]\.[0-9]{3})', flat); checked[0] += 1
        if not hits: fail(f'{desc}: no occurrence found'); return
        for h in hits:
            if h != expected_end: fail(f'{desc}: an occurrence ends at {h}, expected {expected_end}')
    need_all('benign tone-only -> tone x class (all occurrences)', f3(t['b']), f3(c['b']), 'benign')
    need_all('malignant tone-only -> tone x class (all occurrences)', f3(t['m']), f3(c['m']), 'malignant')
    need_all('non-neoplastic tone-only -> tone x class (all occurrences)', f3(t['nn']), f3(c['nn']), 'non-neoplastic')

    # ---- Section III-B: released run == ERM
    for mod in MODS:
        for key in ('erm_rel', 'dro_rel'):
            assert rc(mod, A[key])['b'] <= 0.0005, f'{mod} {key}: benign recall is not ~0 in the notebook output'
    need('released overall acc range', f"${f3(min(rc(m, A['erm_rel'])['overall'] for m in MODS))}$ to ${f3(max(rc(m, A['erm_rel'])['overall'] for m in MODS))}$")
    mx = max(max(rc(m, A[k])['m'] for m in MODS) for k in ('erm_rel',))
    need('ERM released malignant max', f'at most ${f3(mx)}$')
    need('ERM converged CLIP recalls', f"${f3(e['nn'])}$, ${f3(e['b'])}$ and ${f3(e['m'])}$")
    need('ERM converged overall/AUC', f"overall accuracy ${f3(e['overall'])}$ and AUC ${f3(e['auc'])}$")
    need('DRO tone converged recalls', f"${f3(t['nn'])}$, ${f3(t['b'])}$ and ${f3(t['m'])}$")
    qs = [H[(m, 'E2 DRO tone-only, as released')]['q_min'] for m in MODS]
    need('released minority weight range', f"${min(qs):.4f}$ to ${max(qs):.4f}$")
    need_re('converged weights collapse', r'collapse to below \$10\^\{-4\}\$ in five of five seeds')
    for m in MODS: assert H[(m, 'E7 DRO tone-only, converged')]['collapse'] == 5 and H[(m, 'E7 DRO tone-only, converged')]['q_min'] < 1e-4
    tl = [H[(m, 'E1 ERM, nb1 budget')]['train_ce'] for m in MODS] + [H[(m, 'E2 DRO tone-only, as released')]['train_ce'] for m in MODS]
    ta = [H[(m, 'E1 ERM, nb1 budget')]['train_acc'] for m in MODS]
    need('train loss range', f"${min(tl):.2f}$ to ${max(tl):.2f}$")
    need('train acc range', f"${min(ta):.3f}$ to ${max(ta):.3f}$")
    bd = [pd_(m, 'Group DRO tone-only minus ERM (converged)')['b'] for m in MODS]
    need('paired benign tone-only vs ERM range', f"${sgn(min(bd))}$ to ${sgn(max(bd))}$")
    md = max(abs(pd_(m, 'Group DRO tone-only minus ERM (converged)')['m']) for m in MODS)
    need('paired malignant at most', f"at most ${f3(md)}$ in absolute value")


    # ---- absent-group control (H arms E3 and E4) and the one-in-five absent-batch fraction (G)
    e3 = [H[(m, 'E3 DRO tone-only, present-only update')] for m in MODS]; e4 = [H[(m, 'E4 DRO tone-only, balanced batches')] for m in MODS]
    assert all(x['collapse'] == 0 for x in e3 + e4), 'present-only / balanced runs collapse in the notebook output'
    need('present-only weight range', f"${min(x['q_min'] for x in e3):.3f}$ to ${max(x['q_min'] for x in e3):.3f}$")
    need('balanced weight range', f"${min(x['q_min'] for x in e4):.3f}$ to ${max(x['q_min'] for x in e4):.3f}$")
    assert max(x['b'] for x in e3 + e4) == 0.0, 'benign recall is not exactly 0 in E3/E4'
    need('malignant at most', f"malignant recall is at most ${max(x['m'] for x in e3 + e4):.3f}$")
    gt = R._stdout('analysis-g-primary-intervention-matrix.ipynb')
    fr = set(re.findall(r'batches with absent group ([0-9.]+)', gt))
    assert fr == {'0.20', '0.00'}, f'absent-batch fractions in G output are {fr}'
    need('absent fraction', 'about one minibatch in five')


    # ---- NumPy full-batch engine (analysis G), balanced batches at the converged budget (H E9)
    G = R.load_G()
    need('numpy engine CLIP tone-only vs ERM', f"CLIP benign recall ${f3(G[('clip', 'M2')]['b'])}$ against ${f3(G[('clip', 'M1')]['b'])}$")
    diffs = [G[(m, 'M1')]['b'] - G[(m, 'M2')]['b'] for m in MODS]
    need('numpy engine range', f"${min(diffs):.3f}$ to ${max(diffs):.3f}$ lower across the four architectures")
    need('numpy tone x class', f"CLIP benign recall ${f3(G[('clip', 'M2')]['b'])}$ to ${f3(G[('clip', 'M3')]['b'])}$, non-neoplastic recall ${f3(G[('clip', 'M2')]['nn'])}$ to ${f3(G[('clip', 'M3')]['nn'])}$")
    e9 = [H[(m, 'E9 DRO tone-only, balanced, converged')] for m in MODS]
    assert all(x['collapse'] == 5 for x in e9), 'balanced converged runs do not collapse in the notebook output'
    need('E9 weights', f"mean final weight at most ${max(x['q_min'] for x in e9):.4f}$")
    need('E9 CLIP recall', f"CLIP benign recall ${f3(e9[0]['b'])}$ against ${f3(H[('clip', 'E6 ERM, converged')]['b'])}$")
    if L:
        assert 0.0005 < L['fisher_malignant'][1] < 0.002, L['fisher_malignant']
        need('fisher malignant', f"odds ratio ${L['fisher_malignant'][0]:.2f}$, $p \\approx 0.001$")

    # ---- Section III-C: group definition
    p = pd_('clip', 'tone x class minus tone-only (converged)')
    need('paired nn', f"${sgn(p['nn'])}$ (95\\% interval $[{sgn(p['nn_lo'])}, {sgn(p['nn_hi'])}]$)".replace('$-0', '$-0'))
    need('paired benign', f"${sgn(p['b'])}$ ($[{sgn(p['b_lo'])}, {sgn(p['b_hi'])}]$)")
    need('paired malignant', f"${sgn(p['m'])}$ ($[{sgn(p['m_lo'])}, {sgn(p['m_hi'])}]$)")
    pb = [pd_(m, 'tone x class minus tone-only (converged)') for m in MODS]
    need('benign range across archs', f"${sgn(min(x['b'] for x in pb))}$ to ${sgn(max(x['b'] for x in pb))}$")
    need('malignant range across archs', f"${sgn(min(x['m'] for x in pb))}$ to ${sgn(max(x['m'] for x in pb))}$")
    need('nn drop range', f"${f3(-max(x['nn'] for x in pb))}$ to ${f3(-min(x['nn'] for x in pb))}$")
    ov_t = [rc(m, A['dro_conv'])['overall'] for m in MODS]; ov_c = [rc(m, A['tc_conv'])['overall'] for m in MODS]
    need('overall tone-only range', f"{f3(min(ov_t))}$--${f3(max(ov_t))}")
    need('overall tone x class range', f"{f3(min(ov_c))}$--${f3(max(ov_c))}")
    tr = H[('clip', 'E5 DRO tone x class, nb1 budget')]
    need('tone x class released budget', f"benign recall of ${f3(tr['b'])}$ against ${f3(rc('clip', A['erm_rel'])['b'])}$ and malignant recall of ${f3(tr['m'])}$ against ${f3(rc('clip', A['erm_rel'])['m'])}$")

    # ---- Section II interventions: the gradient-clipping DAGC arm never clipped (analysis O, section D)
    CL = R.load_O_clipping(); assert set(CL) == set(MODS), CL
    assert all(x['frac'] == 0.0 for x in CL.values()), 'gradient clipping was active in some run; the manuscript says it never was'
    nrm = [v for x in CL.values() for v in (x['light'], x['dark'])]
    need('DAGC never clipped', f"(fraction of clipped group gradients ${CL['clip']['frac']:.3f}$ on all four architectures; mean raw group gradient norms ${min(nrm):.3f}$ to ${max(nrm):.3f}$)")

    # ---- Section III-C addendum: class-weighted ERM control (analysis O arm T1)
    cwa = rc('clip', A['cw']); cwo = op('clip', A['cw']); cwp = pd_('clip', 'class-weighted ERM minus ERM'); dcw = pd_('clip', 'tone x class DRO minus class-weighted ERM')
    need('class-weighted recalls', f"dark-skin recall of ${f3(cwa['nn'])}$, ${f3(cwa['b'])}$ and ${f3(cwa['m'])}$ for non-neoplastic, benign and malignant, overall accuracy ${f3(cwa['overall'])}$ and benign sensitivity at a $20\\%$ false-positive rate of ${f3(cwo['b_sens'])}$")
    need('class-weighted paired vs ERM', f"${sgn(cwp['nn'])}$ ($[{sgn(cwp['nn_lo'])}, {sgn(cwp['nn_hi'])}]$), ${sgn(cwp['b'])}$ ($[{sgn(cwp['b_lo'])}, {sgn(cwp['b_hi'])}]$) and ${sgn(cwp['m'])}$ ($[{sgn(cwp['m_lo'])}, {sgn(cwp['m_hi'])}]$)")
    dall = [pd_(m, 'tone x class DRO minus class-weighted ERM')['b'] for m in MODS]
    need('DRO minus class-weighted', f"adds ${sgn(dcw['b'])}$ ($[{sgn(dcw['b_lo'])}, {sgn(dcw['b_hi'])}]$) in benign recall and gives up ${f3(-dcw['m'])}$ ($[{sgn(dcw['m_lo'])}, {sgn(dcw['m_hi'])}]$) in malignant recall; on the other architectures the benign difference is ${sgn(min(dall))}$ to ${sgn(max(dall))}$ across all four")
    # tone x class DRO against ERM at the matched operating point
    te = pd_('clip', 'tone x class DRO minus ERM'); tea = [pd_(m, 'tone x class DRO minus ERM')['ba'] for m in MODS]
    assert all(x < 0 for x in tea) and te['ba_hi'] < 0, 'benign AUC difference vs ERM is not negative on every architecture'
    need('DRO vs ERM discrimination', f"differs by ${sgn(te['bs'])}$ ($[{sgn(te['bs_lo'])}, {sgn(te['bs_hi'])}]$) and benign one-vs-rest AUC by ${sgn(te['ba'])}$ ($[{sgn(te['ba_lo'])}, {sgn(te['ba_hi'])}]$) on CLIP, and the AUC difference is negative on all four architectures (${sgn(min(tea))}$ to ${sgn(max(tea))}$)")

    # ---- Section III-D: shift vs discrimination
    bs_t = [op(m, A['dro_conv'])['b_sens'] for m in MODS]; bs_c = [op(m, A['tc_conv'])['b_sens'] for m in MODS]
    need('sens@FPR20 benign range tone-only', f"${f3(min(bs_t))}$--${f3(max(bs_t))}$")
    need('sens@FPR20 benign range tone x class', f"${f3(min(bs_c))}$--${f3(max(bs_c))}$")
    need('ERM benign sens CLIP', f"and ${f3(op('clip', A['erm_conv'])['b_sens'])}$ for ERM")
    aucs = [op('clip', A[k])['b_auc'] for k in ('erm_conv', 'dro_conv', 'tc_conv')]
    need('benign OvR AUC range', f"(${f3(min(aucs))}$ to ${f3(max(aucs))}$ on CLIP)")
    ms = [op('clip', A[k])['m_sens'] for k in ('dro_conv', 'tc_conv', 'erm_conv')]
    need('malignant sens', f"${f3(ms[0])}$, ${f3(ms[1])}$ and ${f3(ms[2])}$")
    need('overall accuracy fall', f"(${f3(e['overall'])}$ to ${f3(c['overall'])}$)")

    # ---- Section III-E: interventions
    sm, sc, bs = rc('clip', A['smote']), rc('clip', A['smotec']), rc('clip', A['base'])
    need('SMOTE benign', f"from ${f3(bs['b'])}$ to ${f3(sm['b'])}$ and malignant recall from ${f3(bs['m'])}$ to ${f3(sm['m'])}$")
    need('SMOTE nn', f"from ${f3(bs['nn'])}$ to ${f3(sm['nn'])}$")
    s3 = rc('clip', A['smotelr'])
    need('SMOTE within cell', f"benign recall to ${f3(s3['b'])}$ but leaves malignant recall at ${f3(s3['m'])}$ in the same scikit-learn engine")
    need('SMOTE within cell NumPy', f"benign recall to ${f3(sc['b'])}$ and leaves malignant recall at ${f3(sc['m'])}$")
    pw = pd_('clip', 'SMOTE within cell minus SMOTE as released'); pm = pd_('clip', 'SMOTE within cell minus matched ERM')
    need('SMOTE paired vs as released', f"${sgn(pw['m'])}$ ($[{sgn(pw['m_lo'])}, {sgn(pw['m_hi'])}]$)")
    need('SMOTE paired vs ERM', f"${sgn(pm['m'])}$ ($[{sgn(pm['m_lo'])}, {sgn(pm['m_hi'])}]$)")
    oth = [pd_(m, 'SMOTE within cell minus SMOTE as released')['m'] for m in ('vit', 'resnet50', 'dinov2')]
    sm_all = [pd_(m, 'SMOTE within cell minus SMOTE as released')['m'] for m in MODS]
    need('SMOTE intro range', f"by {-max(sm_all):.2f} to {-min(sm_all):.2f}")
    need('SMOTE other archs', f"${sgn(max(oth))}$ to ${sgn(min(oth))}$")
    dw = pd_('clip', 'DAGC sample-weighted minus LR baseline'); dc = pd_('clip', 'DAGC clipping minus matched ERM')
    need('DAGC sw', f"from ${f3(rc('clip', A['os'])['b'])}$ (the same rows without weights) to ${f3(rc('clip', A['dagcw'])['b'])}$ (paired difference ${sgn(dw['b'])}$, $[{sgn(dw['b_lo'])}, {sgn(dw['b_hi'])}]$)")
    need('DAGC clip', f"from ${f3(rc('clip', A['erm_np'])['b'])}$ to ${f3(rc('clip', A['dagcc'])['b'])}$ relative to its matched ERM (${sgn(dc['b'])}$, $[{sgn(dc['b_lo'])}, {sgn(dc['b_hi'])}]$)")
    need('real oversample', f"benign recall from ${f3(bs['b'])}$ to ${f3(rc('clip', A['os'])['b'])}$, a difference within the intervals")
    d0, d1 = F[('CLIP ViT-L/14', 'Baseline')], F[('CLIP ViT-L/14', 'Oversample + DAGC')]
    need('F3 DAGC benign', f"from ${f3(d0['b'])}$ to ${f3(d1['b'])}$")
    need('F3 DAGC malignant', f"malignant recall falls from ${f3(d0['m'])}$ to ${f3(d1['m'])}$")
    need('F3 DAGC nn', f"non-neoplastic recall from ${f3(d0['nn'])}$ to ${f3(d1['nn'])}$")
    need('F3 DAGC overall/AUC', f"overall dark-skin accuracy from ${f3(d0['overall'])}$ to ${f3(d1['overall'])}$ and AUC from ${f3(d0['auc'])}$ to ${f3(d1['auc'])}$")
    sel = F['selection']
    need('F3 selection AUC', f"adversarial debiasing (${f3(sel['max demo AUC'][1])}$)")
    need('F3 selection benign', f"Group DRO is first at ${f3(sel['max benign recall (cell)'][1])}$")
    need('F3 selection malignant', f"SMOTE as released (${f3(sel['max malignant recall'][1])}$)")
    need('F3 selection overall', f"selects the baseline (${f3(sel['max overall dark-skin accuracy'][1])}$)")

    # ---- Section III-F: annotation
    if L:
        pooled = L['ALL classes (pooled)']; ben = L['benign']; mal = L['malignant']; nn = L['non-neoplastic']
        need('pooled kappa', f"$\\kappa = {f3(pooled['kappa'])}$ (95\\% interval $[{f3(pooled['k_lo'])}, {f3(pooled['k_hi'])}]$)")
        need('disputed benign', f"${ben['disputed']:.1f}\\%$ of images called dark by either annotator are disputed among benign images ($\\kappa = {f3(ben['kappa'])}$)")
        need('disputed malignant', f"${mal['disputed']:.1f}\\%$ among malignant images ($\\kappa = {f3(mal['kappa'])}$)")
        need('disputed nn', f"${nn['disputed']:.1f}\\%$ among non-neoplastic images ($\\kappa = {f3(nn['kappa'])}$)")
        for nm, key in (('All classes', 'ALL classes (pooled)'), ('Non-neoplastic', 'non-neoplastic'), ('Benign', 'benign'), ('Malignant', 'malignant')):
            x = L[key]; m = re.search(r'(?m)^' + re.escape(nm) + r' &(.*?)\\\\', tex, re.S); row = re.sub(r'\s+', ' ', m.group(1)) if m else ''
            checked[0] += 1
            for lit in (f"{x['n']:,}", f"{x['either']:,}", f"{x['both']:,}", f"{x['disputed']:.1f} [{x['d_lo']:.1f}, {x['d_hi']:.1f}]", f"{f3(x['kappa'])} [{f3(x['k_lo'])}, {f3(x['k_hi'])}]"):
                if lit not in row: fail(f'Table 4 [{nm}]: expected {lit!r} in row {row!r}')
        cl = L['cell']
        need('cell retention', f"{cl['retained']} (${cl['pct']:.1f}\\%$, Wilson 95\\% interval $[{cl['lo']:.1f}, {cl['hi']:.1f}]$)")
        need('cell removed/added', f"remove {cl['removed']} of the {cl['rated']} from the cell and add {cl['added']} benign images")
        need('cell rated', f"Of these, {cl['rated']} have a second rating")
        need('Fisher', f"odds ratio ${L['fisher_benign'][0]:.2f}$")
        need('abstract kappa benign', f"kappa {f3(ben['kappa'])} within the benign class")
        need('abstract retained', f"{cl['pct']:.1f} percent of the {cl['rated']} rated images")

    # ---- structure
    d = brace_depth(tex)
    if d != (0, 0): fail(f'braces unbalanced (unclosed, extra) = {d}')
    labs = set(re.findall(r'\\label\{([^}]*)\}', tex))
    for rf in set(re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', tex)):
        if rf not in labs: fail(f'\\ref{{{rf}}} has no \\label')
    items = re.findall(r'\\bibitem\{(\w+)\}', tex); cited = set()
    for mm in re.finditer(r'\\cite\{([^}]*)\}', body):
        cited.update(k.strip() for k in mm.group(1).split(','))
    for k in cited - set(items): fail(f'\\cite{{{k}}} has no bibitem')
    for k in set(items) - cited: fail(f'bibitem {k} is never cited')
    ab = re.search(r'\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}', tex, re.S)
    if ab and len(ab.group(1).split()) > 250: fail(f'abstract has {len(ab.group(1).split())} words (> 250)')
    for pat in ['CONTRAINDICATED', 'LOW\\\\_RISK', 'LOW_RISK', 'Safe', 'sufficient condition', 'dominant minimax', 'Under Minimax',
                'per-class accuracy', 'use feature-space SMOTE', 'drives dark', 'deployment-ready', 'derives it', 'least reliable where', 'behaved like ERM', 'behaves like ERM', 'Fairness Audit Cannot See']:
        if re.search(pat, body): fail(f'retired phrase present: {pat}')
    provenance_check(tex)
    return len(items)


def allowed_numeric_tokens():
    """Numeric tokens printed by the executed Round-2 notebooks (code/14_round2) and by the first-round notebook I (HAM10000).
    A 3-decimal number in the manuscript must be one of these or be whitelisted with a stated reason. This is a BACKSTOP only:
    the printed outputs contain many numbers, so a wrong value can coincide with an unrelated one. The individual checks in run()
    are the real tests; do not read this check as proof that a number is right."""
    import json, glob
    toks = set()
    files = glob.glob(os.path.join(HERE, '..', '14_round2', '*.ipynb')) + [os.path.join(HERE, '..', '10_reviewer_response', 'I_ham10000_screening_points.ipynb')]
    for f in files:
        try: nb = json.load(open(f))
        except Exception: continue
        for c in nb['cells']:
            if c['cell_type'] != 'code': continue
            for o in c.get('outputs', []):
                txt = ''.join(o.get('text', [])) if 'text' in o else ''
                toks.update(re.findall(r'(?<![\d.])[-+]?\d*\.\d{3,4}(?!\d)', txt))
    return {t.lstrip('+-') for t in toks}

# numbers that are legitimate but are not a printed output value: derived by arithmetic, or a protocol constant.
WHITELIST = {
    '0.810': 'share of non-neoplastic images in the test set, 1595/1968 (stated in the text)',
    '0.705': 'share of non-neoplastic images in the training set, (5445+162)/7955 (stated in the text)',
    '0.210': 'Table S1 (first-round): SGG = AUC_random - AUC_demo = 0.760 - 0.550 for ResNet-50 Group DRO',
}


# first-round values that the supplement carries over unchanged (Tables S1, S7, S9, S12 and the withdrawn ISIC 2019 figures). They are not
# re-derived in Round 2; verify.py (first-round harness) covers them. They are reported as WARNINGS so they stay visible.
CARRIED_OVER = {'0.082', '0.087', '0.094', '0.120', '0.158', '0.167', '0.259', '0.333', '0.401', '0.500', '0.633', '0.639', '0.210'}

def provenance_check(tex):
    body = tex[tex.index('\\begin{document}'):tex.index('\\begin{thebibliography}')]
    body = re.sub(r'%.*', '', body)
    allowed = allowed_numeric_tokens() | set(WHITELIST)
    # sections whose numbers are carried over unchanged from round 1 are checked by verify.py instead
    for m in sorted(set(re.findall(r'(?<![\d.])\d*\.\d{3}(?!\d)', body))):
        checked[0] += 1
        if m not in allowed and ('0' + m if m.startswith('.') else m) not in allowed:
            fail(f'numeric provenance: {m} appears in the manuscript but in no executed notebook output')


def check_docx_numbers(path):
    """Every 3-decimal number in a .docx (letter or supplement) must appear in some executed notebook output."""
    import docx
    d = docx.Document(path); texts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            texts.extend(c.text for c in r.cells)
    allowed = allowed_numeric_tokens() | set(WHITELIST)
    bad = []
    for m in sorted(set(re.findall(r'(?<![\d.])\d*\.\d{3}(?!\d)', '\n'.join(texts)))):
        k = ('0' + m) if m.startswith('.') else m
        if m not in allowed and k not in allowed: bad.append(m)
    return bad

def brace_depth(src):
    depth = extra = 0
    for line in src.split('\n'):
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == '\\' and i + 1 < len(line) and line[i + 1] in '{}%': i += 2; continue
            if ch == '%': break
            if ch == '{': depth += 1
            elif ch == '}':
                if depth: depth -= 1
                else: extra += 1
            i += 1
    return depth, extra

def selftest(path):
    """Plant defects in a copy of the manuscript and prove each one is caught."""
    tex = open(path).read(); tmp = tempfile.mkdtemp(); ok = True
    plants = [('wrong table cell', lambda s: s.replace('0.525 [0.455, 0.593]', '0.535 [0.455, 0.593]', 1)),
              ('wrong prose number', lambda s: s.replace('benign recall from $0.104$ to $0.525$', 'benign recall from $0.104$ to $0.625$', 1)),
              ('wrong paired interval', lambda s: s.replace('$[+0.348, +0.486]$', '$[+0.390, +0.454]$', 1)),
              ('stale narrow interval (old M)', lambda s: s.replace('0.088 [0.053, 0.129]', '0.088 [0.071, 0.106]', 1)),
              ('class-weighted claim altered', lambda s: s.replace('dark-skin recall of $0.602$', 'dark-skin recall of $0.620$', 1)),
              ('retired phrase', lambda s: s.replace('A fairness evaluation in clinical imaging', 'A fairness evaluation, the Safe default, in clinical imaging', 1)),
              ('dangling ref', lambda s: s.replace('\\ref{tab:primary}', '\\ref{tab:nope}', 1)),
              ('unbalanced brace', lambda s: s.replace('\\section{Discussion}', '\\section{Discussion', 1))]
    for name, fn in plants:
        mutated = fn(tex)
        if mutated == tex: print(f'  SELFTEST could not plant: {name}'); ok = False; continue
        p = os.path.join(tmp, 'p.tex'); open(p, 'w').write(mutated)
        fails.clear(); warns.clear(); checked[0] = 0
        try: run(p)
        except Exception as ex: fails.append(f'exception {ex!r}')
        caught = bool(fails); print(f"  planted [{name}] -> {'CAUGHT' if caught else 'MISSED'}"); ok &= caught
    shutil.rmtree(tmp); return ok

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    path = args[0] if args else DEFAULT
    if '--selftest' in sys.argv:
        sys.exit(0 if selftest(path) else 1)
    n = run(path)
    for extra in [a[len('--docx='):] for a in sys.argv[1:] if a.startswith('--docx=')]:
        bad = check_docx_numbers(extra); checked[0] += 1
        carried = [b for b in bad if b in CARRIED_OVER]; real = [b for b in bad if b not in CARRIED_OVER]
        if carried: warn(f'{os.path.basename(extra)}: {len(carried)} first-round values carried over, not re-derived in Round 2: {carried}')
        if real: fail(f'{os.path.basename(extra)}: numbers with no executed-notebook source: {real}')
    print(f'verify_round2: {checked[0]} checks, {n} bibitems, {len(fails)} failure(s), {len(warns)} warning(s)')
    for w in warns: print('  WARN:', w)
    for f in fails: print('  FAIL:', f)
    sys.exit(1 if fails else 0)

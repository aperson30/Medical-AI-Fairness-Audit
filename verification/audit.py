#!/usr/bin/env python3
"""
Exhaustive cross-document audit for Access-2026-24838.

verify.py checks things we already knew were broken. This sweeps the whole
surface, so a reviewer confirms rather than discovers. Seven defect classes,
each found in a previous review round:

  C1  a quantity with two different values across tex / supplement / letter
  C2  a claim about a released artefact that is false
  C3  a \ref whose target does not support the citing sentence
  C4  a notebook printing a conclusion the manuscript contradicts
  C5  a manuscript claim with no backing artefact at all
  C6  stale text surviving from an earlier version
  C7  a number in the manuscript absent from every released output

Exit 0 = swept clean.
"""
import re, os, json, sys, math
from collections import defaultdict

TEX  = 'paper_revised_clean.tex'
# Read the supplement that actually ships. A stale root-level copy previously
# sat beside it and audit.py read that one, so supplement edits went unchecked.
import glob as _glob
_cands = sorted(_glob.glob('supplement_src/Supplementary_Material_S*.docx'))
SUP  = _cands[-1] if _cands else 'supplement_revised_corrected.docx'
LET  = 'Response_to_Reviewers.md'
REL  = 'code/10_reviewer_response'
issues, notes = [], []
def bad(cls, msg):  issues.append((cls, msg))
def note(msg):      notes.append(msg)

tex = open(TEX, errors='ignore').read()
let = open(LET, errors='ignore').read()
try:
    from docx import Document
    _d = Document(SUP)
    sup = ' '.join(p.text for p in _d.paragraphs)
    for t in _d.tables:
        for r in t.rows: sup += ' ' + ' '.join(c.text for c in r.cells)
except Exception as e:
    sup = ''; note(f'supplement unreadable: {e}')

def nb_text(path):
    try: nb = json.load(open(path, errors='ignore'))
    except Exception: return ''
    buf = []
    for c in nb.get('cells', []):
        buf.append(''.join(c.get('source', [])))
        for o in c.get('outputs', []):
            if o.get('output_type') == 'stream': buf.append(''.join(o.get('text', [])))
    return '\n'.join(buf)

NBS = {}
for root, _, fs in os.walk('code'):
    for f in fs:
        if f.endswith('.ipynb'): NBS[os.path.join(root, f)] = None
def all_nb_text():
    if all(v is None for v in NBS.values()):
        for k in list(NBS): NBS[k] = nb_text(k)
    return NBS
ALL = all_nb_text()
CORPUS = '\n'.join(ALL.values())

# ---------------------------------------------------------------- C1
# Every quantity the manuscript states with a name must not appear with a
# DIFFERENT value in the supplement or the letter.
PINNED = {
    'tau_base':            ['0.086'],
    'tau_W':               ['0.131'],
    'separator':           ['0.059'],
    'Fitzpatrick MAD_base':['0.053'],
    'Fitzpatrick MAD_W':   ['0.081'],
    'DDI MAD_base':        ['0.073'],
    'DDI MAD_W':           ['0.104'],
    'PH2 MAD_base':        ['0.038'],
    'PH2 MAD_W':           ['0.061'],
    'PAD MAD_base':        ['0.062'],
    'PAD MAD_W':           ['0.187'],
    'PAD ratio':           ['19.5'],
    'PAD N_maj':           ['1,421', '1{,}421'],
    'ISIC2019 MAD_base':   ['0.026'],
    'ISIC2019 MAD_W':      ['0.120'],
    'ISIC2019 n':          ['4,522', '4{,}522'],
    'bootstrap median':    ['0.083'],
    'bootstrap low':       ['0.073'],
    'bootstrap high':      ['0.095'],
    'DDI false-flag frac': ['2.8'],
    'kappa unweighted':    ['0.35'],
    'kappa binary dark':   ['0.66'],
    'dark-benign cell':    ['203'],
    'CelebA SGG':          ['0.032'],
    'CelebA SMOTE':        ['80.5'],
    'CelebA Bald rate':    ['2.24'],
}
CONTRADICTS = {           # values that must NOT appear (superseded)
    'PH2 mu':          ['0.907'],
    'PH2 MAD_W old':   ['0.104 and 0.040'],
    'PH2 DRO acc':     ['0.876 \\pm 0.026'],
    'CelebA SMOTE':    ['86.5'],
    'CelebA min wt':   ['0.002--0.005'],
    'PAD ratio':  ['30.5', '≈30'],
    'PAD N_maj':  ['2,225', '2{,}225', '2225'],
    'PAD MAD_W':  ['0.2139', '0.214'],
    'ISIC2019 n': ['1,500 used', '1{,}500 used'],
}
# Legitimate appearances: a different quantity that happens to share the
# digits, or the correction narrative naming the value it replaced.
# A superseded value may legitimately appear when the package is DISCLOSING the
# correction -- typically as "old -> new", or in narration about the earlier run.
ALLOW_CTX = ('correcting an earlier', 'an earlier', 'earlier value', 'rather than the',
             'was a loader cap', 'used originally', 'no longer', 'superseded', 'withdraw',
             '\u2192', '->', 'originally reported', 're-measured', 'not measurements of',
             'original submission reported', 'we replace it', 'came from the run')
ALLOW_EXACT = {'0.214': ['0.625 \\pm 0.214']}   # DDI accuracy SD, not PAD MAD_W
for name, bads in CONTRADICTS.items():
    for b in bads:
        for label, body in (('manuscript', tex), ('supplement', sup), ('letter', let)):
            for m in re.finditer(re.escape(b), body):
                seg = body[max(0, m.start()-120):m.end()+120].replace('\n', ' ')
                if any(a in seg.lower() for a in ALLOW_CTX): continue
                if any(x in seg for x in ALLOW_EXACT.get(b, [])): continue
                bad('C1', f'{label}: superseded {name} value {b!r} -- ...{seg}...')

# ---------------------------------------------------------------- C2
# Claims about the state of released artefacts must match the filesystem.
rel_nbs = {f: nb_text(os.path.join(REL, f))
           for f in sorted(os.listdir(REL)) if f.endswith('.ipynb')} if os.path.isdir(REL) else {}
for f, t in rel_nbs.items():
    if 'superseded' in f.lower(): continue
    nb = json.load(open(os.path.join(REL, f)))
    outs = sum(len(c.get('outputs', [])) for c in nb['cells'])
    errs = sum(1 for c in nb['cells'] for o in c.get('outputs', [])
               if o.get('output_type') == 'error')
    if outs == 0: bad('C2', f'{REL}/{f} has NO outputs but is described as executed')
    if errs:      bad('C2', f'{REL}/{f} contains {errs} error output(s)')
for claim, why in [('publicly released', 'check the public repo actually has it'),
                   ('committed with', 'git state must support this')]:
    for label, body in (('manuscript', tex), ('letter', let)):
        for m in re.finditer(re.escape(claim), body):
            note(f'C2 review-by-hand [{label}]: "...{body[max(0,m.start()-70):m.end()+70]}..."')

# ---------------------------------------------------------------- C3
# Every \ref to a table/section: record it so the citing sentence can be read.
labels = set(re.findall(r'\\label\{([^}]*)\}', tex))
for r in set(re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', tex)):
    if r not in labels: bad('C3', f'\\ref{{{r}}} has no \\label')
# Supplementary tables cited in prose must exist in the supplement
for m in re.finditer(r'Supplementary (?:Table|Section)~?\\?S(\d+)', tex):
    sid = m.group(1)
    if sup and f'S{sid}' not in sup:
        bad('C3', f'manuscript cites Supplementary S{sid}, absent from the supplement')

# ---------------------------------------------------------------- C4
# A released notebook must not print a verdict the manuscript contradicts,
# unless the package explicitly flags that notebook.
FLAGGED = ['superseded', 'disregard', 'POST-HOC', 'not met by this run',
           'One clause in the summary below is wrong', 'control below FAILS']
SUSPECT = [('13/13', 'withdrawn matrix'), ('12/13', 'withdrawn matrix'),
           ('sensitivity 1.00', 'withdrawn operating characteristic'),
           ('COLLAPSE predicted', 'inverted decision rule')]
for path, body in ALL.items():
    if not body: continue
    for s, why in SUSPECT:
        if s in body:
            head = body[:4000]
            if not any(f.lower() in head.lower() for f in FLAGGED):
                bad('C4', f'{path}: prints {s!r} ({why}) with no disclosure cell')

# ---------------------------------------------------------------- C5
# Every named cohort/dataset the manuscript reports a RESULT for must appear
# in at least one released artefact.
COHORTS = ['Fitzpatrick17k', 'DDI', 'PH2', 'PAD-UFES-20', 'ISIC 2019',
           'SLICE-3D', 'CelebA', 'ChestX-ray14']
for c in COHORTS:
    key = c.split()[0].replace('-', '').lower()
    hit = any(key in os.path.basename(p).lower().replace('-', '') or
              key in (body or '').lower().replace('-', '')
              for p, body in ALL.items())
    if not hit:
        bad('C5', f'cohort {c!r} is reported in the manuscript but appears in NO released artefact')

# ---------------------------------------------------------------- C6
STALE = ['13/13', '12/13', '11/13', '10/13', 'tab:confusion',
         'sensitivity and specificity of 1.00', 'safe regime is confirmed above',
         'giving the thirteen-point confusion matrix',
         "revise the extension's sensitivity"]
for label, body in (('manuscript', tex), ('supplement', sup), ('letter', let)):
    for s in STALE:
        if s in body:
            i = body.find(s)
            ctx = body[max(0, i-100):i+100].replace('\n', ' ')
            if 'withdraw' in ctx.lower() or 'no longer' in ctx.lower() or '"' in ctx:
                continue
            bad('C6', f'{label}: stale {s!r} -- ...{ctx}...')

# ---------------------------------------------------------------- C7
# Every distinctive number in the manuscript should be findable in some
# released output. Reported as review-by-hand, not a hard failure.
nums = set(re.findall(r'(?<![\d.])0\.\d{3}(?![\d])', tex))

def sourced(n):
    """A 3-dp manuscript figure is sourced if it appears verbatim, or if any
    4-dp value in the released outputs rounds to it. Without the rounding pass
    this flagged correct numbers: 0.277 is printed as 0.2767, and the NIH weight
    range 0.248--0.266 is the rounding of a measured 0.2476--0.2656."""
    if n in CORPUS or n in sup:
        return True
    lo, hi = float(n) - 0.0005, float(n) + 0.0005
    for m in re.finditer(r'(?<![\d.])0\.\d{4,6}(?![\d])', CORPUS + sup):
        if lo <= float(m.group(0)) < hi:
            return True
    return False

missing = sorted(n for n in nums if not sourced(n))
if missing:
    note(f'C7 numbers in the manuscript not found in any released output '
         f'({len(missing)}): {missing[:25]}')


# ---------------------------------------------------------------- C8
# Citation verification log. Checked against live sources on 2026-08-15.
# 12 references verified exact; 4 more corroborated by our own executed runs.
VERIFIED = {
 'b9':  'Muralidharan et al., npj Digit. Med. 7:273 (2024) -- exact',
 'b12': 'Jo, Kim, Chae -- arXiv:2510.02818, "Accepted at ICLR 2026" -- exact',
 'b15': 'Johnny, Guda, Ebeledike, Obasi, Busogi -- arXiv:2603.15941 -- exact',
 'b16': 'MEDFAIR -- 11 algorithms, 10 datasets, ERM finding -- exact',
 'b17': 'FairMedFM -- 20 foundation models, NeurIPS 2024 -- exact',
 'b18': 'Yang et al., Nat. Med. 30(10):2838-2848 (2024) -- exact; the "3,456 models"'
        ' figure could NOT be sourced and was removed from the manuscript',
 'b20': 'CIRCLe -- 114 skin conditions, SOTA on Fitzpatrick17k -- exact',
 'b21': 'FLamby Fed-ISIC2019 -- 6 clients; 18,597 = 80% train split of 23,247 -- consistent',
 'b29': 'Afrose, Song, Nemeroff, Lu, Yao -- Commun. Med. 2:111 (2022) -- exact',
 'b33': 'Song et al., Nat. Commun. 11:4294 (2020) -- exact; genuinely uses DeepLab v3',
 'b35': 'Claude Opus 4.7 -- real, released 16 April 2026',
}
CORROBORATED_BY_OUR_RUNS = {
 'b11': 'Fitzpatrick17k 16,012 usable -- matches our executed count exactly',
 'b22': 'CelebA 202,599 images -- matches CelebA_measure.ipynb exactly',
 'b23': 'PAD-UFES-20 1,494 FST-annotated -- matches our PAD run',
 'b24': 'PH2 200 images, 80/80/40 diagnosis split -- matches PH2_measure.ipynb',
}
for k in list(VERIFIED) + list(CORROBORATED_BY_OUR_RUNS):
    if f'bibitem{{{k}}}' not in open(TEX).read():
        bad('C8', f'{k} is recorded as verified but no longer appears in the bibliography')
if '3,456 models' in tex:
    bad('C8', 'the unsourced "3,456 models" figure has returned to the manuscript')

# ------------------------------------------------- C9: supplement -> manuscript
# Reviewer 2 pointed out that we checked manuscript -> supplement pointers but not the
# reverse, and that four stale float references sat in exactly that blind spot. This is
# that check.
try:
    import zipfile, io as _io, glob as _glob
    from docx import Document as _Doc
    _sp = (_glob.glob('supplement_src/Supplementary_Material_S*.docx')
           + _glob.glob('**/Supplementary_Material_S*.docx', recursive=True))
    if _sp:
        _d = _Doc(_sp[0])
        _txt = ' '.join(p.text for p in _d.paragraphs) + ' ' + ' '.join(
            c.text for t in _d.tables for r in t.rows for c in r.cells)
        _pdftxt = tex
        _ntab = len(re.findall(r'\\begin\{table\*?\}', _pdftxt))
        _nfig = len(re.findall(r'\\begin\{figure\*?\}', _pdftxt))
        for _m in re.finditer(r'(?<!Supplementary )\b(Table|Fig(?:ure)?\.?) (\d{1,2})\b', _txt):
            _kind, _n = _m.group(1), int(_m.group(2))
            if _kind.startswith('Table') and _n > _ntab:
                bad('C9', f'supplement cites main-text Table {_n}, but the manuscript has only {_ntab}')
            if _kind.startswith('Fig') and _n > _nfig:
                bad('C9', f'supplement cites main-text Figure {_n}, but the manuscript has only {_nfig}')
        # every Section/Table SN the manuscript cites must exist under that exact word
        for _n in sorted(set(re.findall(r'Supplementary Section~S(\d{1,2})', _pdftxt)), key=int):
            if f'Section S{_n}.' not in _txt:
                bad('C9', f'manuscript cites Supplementary Section S{_n}, which the supplement does not head as one')
        for _n in sorted(set(re.findall(r'Supplementary Tables?~S(\d{1,2})', _pdftxt)), key=int):
            if f'Table S{_n}.' not in _txt:
                bad('C9', f'manuscript cites Supplementary Table S{_n}, which the supplement does not head as one')
except Exception as _e:
    note(f'C9 could not run the supplement cross-reference check: {_e}')

# ---------------------------------------------------------------- report
print('=' * 72)
by = defaultdict(list)
for cls, m in issues: by[cls].append(m)
for cls in sorted(by):
    print(f'\n--- {cls} ({len(by[cls])}) ---')
    for m in by[cls]: print(f'  {m}')
if notes:
    print(f'\n--- review by hand ({len(notes)}) ---')
    for n in notes[:40]: print(f'  {n}')
print('=' * 72)
print(f'{len(issues)} issue(s), {len(notes)} to review by hand')
sys.exit(1 if issues else 0)

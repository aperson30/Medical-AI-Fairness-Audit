#!/usr/bin/env python3
"""
Regression check for the Access-2026-24838 resubmission package.

Run after EVERY edit:   python3 verify.py
Exit code 0 = all checks pass. Non-zero = something is broken.

This exists because hand-editing LaTeX and then eyeballing it produced a
string of silent defects: \rev{} wrapped around a tabular row (misplaced
alignment tab), around a \caption (broke the \label binding so tab:smote
resolved to "3.7"), around a \subsection (broke sectioning), a paragraph
break inside \rev (short macro -> runaway argument), and nine stray closing
braces. Every one of those compiled or half-compiled and none was visible
by reading the source. The checks below catch each of them mechanically.
"""
import re, sys, subprocess, shutil, tempfile, os, glob
from collections import Counter

CLEAN = 'paper_revised_clean.tex'
HIGH  = 'paper_revised_highlighted.tex'
fails, warns = [], []
def fail(m): fails.append(m)
def warn(m): warns.append(m)

# ---------------------------------------------------------------- structure
STRUCT = r'(section|subsection|caption|begin|end|label|item|bibitem|toprule|midrule|bottomrule|multicolumn)'

def brace_scan(src):
    """Depth scan ignoring escaped braces and comments. Returns (unclosed, extra)."""
    depth, extra = 0, 0
    for line in src.split('\n'):
        i = 0
        while i < len(line):
            c = line[i]
            if c == '\\' and i + 1 < len(line) and line[i+1] in '{}%':
                i += 2; continue
            if c == '%':
                break
            if c == '{':
                depth += 1
            elif c == '}':
                if depth: depth -= 1
                else: extra += 1
            i += 1
    return depth, extra

def check_source(path):
    s = open(path).read()
    d, e = brace_scan(s)
    if d or e:
        fail(f'{path}: braces unbalanced (unclosed={d}, extra={e})')
    if re.search(r'\\rev\{\s*\\' + STRUCT, s):
        fail(f'{path}: \\rev{{}} wrapped around a structural command '
             f'{re.findall(chr(92)+chr(92)+"rev{"+chr(92)+chr(92)+STRUCT, s)}')
    if re.search(r'\\rev\{[^{}]*\n\s*\n', s):
        fail(f'{path}: paragraph break inside \\rev{{}} (short macro -> runaway argument)')
    for m in re.finditer(r'\\rev\{([^{}]*)\}', s):
        if '&' in m.group(1):
            fail(f'{path}: \\rev{{}} contains a tabular alignment tab: {m.group(1)[:60]!r}')
    if '\\rev{\\rev{' in s:
        fail(f'{path}: nested \\rev{{\\rev{{')
    # every \ref must have a \label
    labs = set(re.findall(r'\\label\{([^}]*)\}', s))
    for r in set(re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', s)):
        if r not in labs:
            fail(f'{path}: \\ref{{{r}}} has no matching \\label')
    return s

# ---------------------------------------------------------------- build
def build(tmp, path, highlighted):
    shutil.copy(path, tmp)
    tgt = os.path.join(tmp, os.path.basename(path))
    if highlighted:
        # The highlighted file must now define \rev itself (make_highlighted.py
        # writes the preamble), so that it compiles on Overleaf and not only in
        # this harness. Injecting a definition here would mask its absence.
        src = open(tgt).read()
        if '\\newcommand{\\rev}' not in src:
            fail(f'{os.path.basename(path)}: does not define \\rev itself; it will '
                 f'fail with "Undefined control sequence" outside this harness. '
                 f'Re-run make_highlighted.py.')
            src = src.replace('\n', '\n\\usepackage{xcolor}\n'
                              '\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}\n', 1)
            open(tgt, 'w').write(src)
    for _ in range(3):
        subprocess.run(['pdflatex', '-interaction=nonstopmode',
                        os.path.basename(path)], cwd=tmp,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = open(tgt.replace('.tex', '.log'), errors='ignore').read()
    name = os.path.basename(path)
    for pat, label in [(r'Reference.*undefined', 'undefined reference'),
                       (r'Citation.*undefined', 'undefined citation'),
                       (r'Too many \}', "too many }'s"),
                       (r'Runaway argument', 'runaway argument'),
                       (r'Misplaced alignment', 'misplaced alignment tab'),
                       (r'multiply defined', 'multiply-defined label')]:
        n = len(re.findall(pat, log))
        if n: fail(f'{name}: {n}x {label}')
    if 'Output written' not in log:
        fail(f'{name}: produced no PDF')
    return tgt.replace('.tex', '.pdf'), tgt.replace('.tex', '.aux')

def tokens(pdf):
    s = subprocess.run(['pdftotext', pdf, '-'], capture_output=True).stdout \
                  .decode('utf8', 'ignore').replace('-\n', '')
    return Counter(re.findall(r'[A-Za-z]{3,}|\d+\.?\d*', s))

# ---------------------------------------------------------------- numbers
def check_numbers(s):
    import math
    # every MAD score must follow from its own stated mu and n
    for name, mu, n, want in [('Fitzpatrick17k', 0.716, 203, 0.053),
                              ('DDI',            0.715,  48, 0.073),
                              ('PH2',            0.8583, 40, 0.038),
                              ('PAD-UFES-20',    0.796,  26, 0.062),
                              ('sweep n=26',     0.7158, 26, 0.086)]:
        got = (1 - mu) / math.log(1 + n)
        if abs(got - want) > 0.0006:
            fail(f'MAD_base({name}) = {got:.4f}, manuscript says {want}')
    if abs(0.086 * math.log(1 + 7755/2168) - 0.131) > 0.0006:
        fail('tau_W != tau_base * log(1 + N_maj/N_min)')
    # Table 1: SGG must equal Random - Demo in every row
    # Table 1 is the BASELINE protocol (full 2,168 dark set), measured in nb1's
    # "Baseline summary". Supplementary Table S1 is the INTERVENTION protocol
    # (1,968 test set) and uses the same random-split AUCs; both must satisfy
    # the identity, and both must appear in the source with these exact values.
    for arch, rnd, demo, sgg in [('CLIP', 0.817, 0.746, 0.071), ('ViT-B/16', 0.791, 0.695, 0.096),
                                 ('ResNet-50', 0.760, 0.676, 0.084), ('DINOv2', 0.801, 0.721, 0.080)]:
        if abs((rnd - demo) - sgg) > 1e-9:
            fail(f'Table 1 {arch}: {rnd}-{demo} != {sgg}')
        if f'${rnd:.3f}$' not in s:
            fail(f'Table 1 {arch}: random-split AUC {rnd:.3f} (measured) absent from source')
    for stale in ('$0.759$', '$0.797$'):
        if stale in s:
            fail(f'Table 1 still carries the back-derived random AUC {stale}; '
                 f'measured values are 0.760 / 0.801')
    # claims that must no longer appear anywhere
    for bad, why in [('13/13', 'withdrawn confusion-matrix claim'),
                     ('12/13', 'withdrawn confusion-matrix claim'),
                     ('tab:confusion', 'reference to the removed table'),
                     ('sensitivity and specificity of 1.00', 'withdrawn claim'),
                     ('safe regime is confirmed above', 'unsupported boundary claim')]:
        if bad in s:
            fail(f'forbidden string present ({why}): {bad!r}')
    # numbers that must agree between the abstract and the body
    if s.count('12.5') < 2: warn('"12.5" appears less than twice (abstract + body expected)')
    # 0.054 is only wrong where it stands for the Fitzpatrick17k base score.
    # It is legitimate as a Wilson lower bound for 16/184, so require MAD context.
    for m in re.finditer(r'0\.054', s):
        ctx = s[max(0, m.start()-160):m.start()+160]
        if re.search(r'MAD|base score|\\tau_|risk score', ctx, re.I) and 'Wilson' not in ctx:
            warn('"0.054" used as a MAD/base score; Fitzpatrick17k base score should be 0.053')
            break

# ---------------------------------------------------------------- run
print('=' * 62)
src_clean = check_source(CLEAN)
src_high  = check_source(HIGH)
check_numbers(src_clean)

if shutil.which('pdflatex'):
    with tempfile.TemporaryDirectory() as tmp:
        # Build with the OFFICIAL IEEE Access class when it is present. The local
        # ieeeaccess.cls is a reconstruction; it hid a genuine overfull box and it
        # does not define accessblue, so the highlighted file failed there while
        # building cleanly under the real class. Verify what actually ships.
        official = 'ieee_official_template'
        if os.path.isdir(official):
            for f in os.listdir(official):
                shutil.copy(os.path.join(official, f), tmp)
        for aux in ('ieeeaccess.cls', 'algorithmic.sty', 'algorithm.sty'):
            if os.path.exists(aux) and not os.path.exists(os.path.join(tmp, aux)):
                shutil.copy(aux, tmp)
        # The figures must be present, or LaTeX substitutes draft boxes, the page
        # layout shifts, and float placement no longer matches the real document.
        # That previously masked (and invented) table-overflow differences.
        for png in sorted(glob.glob('figures/*.png')) or sorted(glob.glob('*.png')):
            shutil.copy(png, tmp)
        if not os.path.exists(os.path.join(tmp, 'ieeeaccess.cls')):
            warn('ieeeaccess.cls stub not found next to verify.py; skipping build checks')
        else:
            p1, a1 = build(tmp, CLEAN, False)
            p2, a2 = build(tmp, HIGH, True)
            # Compare the concatenated alphanumeric stream: immune to hyphenation
            # and column reflow, which the colour spans legitimately change.
            def stream(pdf):
                s = subprocess.run(['pdftotext', pdf, '-'], capture_output=True).stdout \
                              .decode('utf8', 'ignore')
                # 1. Undo end-of-line hyphenation. Under the official class the two
                #    files paginate differently (19 vs 20 pages), so the SAME word is
                #    hyphenated in one and not the other; comparing raw characters
                #    then reports a content difference that does not exist.
                s = re.sub(r'-\s*\n\s*', '', s)
                s = re.sub(r'\s+', ' ', s)
                # 2. Strip page furniture ANYWHERE, not just on its own line. pdftotext
                #    interleaves the running head and the VOLUME footer into the middle
                #    of a sentence, and it lands at different points in each file.
                mb = re.search(r'\\markboth\s*\n?\{(.*?)\}', open(CLEAN).read(), re.S)
                # \headeretal renders as 'et al.', so it must be expanded, not deleted,
                # or the pattern cannot match the running head as typeset.
                head = mb.group(1) if mb else ''
                head = head.replace('\\headeretal', 'et al.')
                head = re.sub(r'\\[a-zA-Z]+', '', head).strip()
                words = head.split()
                for n in range(len(words), 1, -1):
                    for k in range(0, len(words) - n + 1):
                        s = s.replace(' '.join(words[k:k + n]), ' ')
                s = re.sub(r'VOLUME\s+\d+,\s*\d{4}', ' ', s)
                s = re.sub(r'(?<=[a-z]) \d{1,2} (?=[a-z])', ' ', s)
                # 3. Compare WORDS, not characters: hyphenation moves letters between
                #    tokens, so a character multiset is the wrong unit.
                return re.findall(r'[A-Za-z]{2,}', s)

            s1, s2 = stream(p1), stream(p2)
            # Compare as MULTISETS. The colour spans change line breaking, which
            # can move a float to a different column or page; pdftotext then emits
            # the same text in a different order. That is reflow, not a content
            # difference, and a sequential comparison flags it falsely. A genuine
            # loss (a dropped character from an overfull table cell) still shows up
            # here, because it changes the character counts.
            # Two independent sources of harmless difference, so two accommodations.
            # (1) Hyphenation: a word split across a line break is two tokens in one
            #     file and one in the other, so compare the CONCATENATION of tokens.
            # (2) Float placement: when pagination changes, a figure moves and
            #     pdftotext emits its caption at a different point in the stream, so
            #     compare as a MULTISET rather than a sequence.
            # A genuine loss still fails, because it changes the character counts.
            j1, j2 = Counter(''.join(s1).lower()), Counter(''.join(s2).lower())
            if j1 != j2:
                diffs = [('only in clean: ' + repr(dict((j1 - j2).most_common(6)))[:70],
                          'only in highlighted: ' + repr(dict((j2 - j1).most_common(6)))[:70])]
                fail(f'clean and highlighted PDFs differ in content ({sum(j1.values())} vs {sum(j2.values())} chars); '
                     f'first differences: {diffs}')
            l1 = dict(re.findall(r'newlabel\{([^}]*)\}\{\{([^}]*)\}', open(a1, errors="ignore").read()))
            l2 = dict(re.findall(r'newlabel\{([^}]*)\}\{\{([^}]*)\}', open(a2, errors="ignore").read()))
            for k in set(l1) | set(l2):
                if l1.get(k) != l2.get(k):
                    fail(f'label {k} resolves to {l1.get(k)} in clean but {l2.get(k)} in highlighted')
else:
    warn('pdflatex not available; source checks only')


# ---------------------------------------------------------------- package-wide
FORBIDDEN = [('13/13','withdrawn matrix'), ('12/13','withdrawn matrix'),
             ('11/13','withdrawn matrix'), ('10/13','withdrawn matrix'),
             ('sensitivity 0.80','withdrawn operating characteristic'),
             ('sensitivity 0.60','withdrawn operating characteristic'),
             ('specificity 1.00','withdrawn operating characteristic'),
             ('0.57, 1.00','Wilson interval of the withdrawn perfect score'),
             ('[0.38, 0.96]','withdrawn operating characteristic'),
             # '0.214' is only forbidden as PAD-UFES-20's superseded MAD_W. It occurs
             # legitimately as a Group DRO weight (wt=0.2142 for Atelectasis in
             # Analysis G) and as DDI's accuracy SD, so require MAD_W/PAD context.
             (re.compile(r'0\.214(?!\d)(?=(?:(?!\bwt=)[\s\S]){0,80}?(?:MAD_W|PAD-UFES))'
                         r'|(?:MAD_W|PAD-UFES)(?:(?!\bwt=)[\s\S]){0,80}?0\.214(?!\d)'),
              'superseded PAD-UFES-20 MAD_W'),
             ('safe regime is confirmed above','unsupported boundary claim')]
FORBIDDEN += [("giving the thirteen-point confusion matrix", 'withdrawn matrix described as current'),
              ("revise the extension's sensitivity", 'aggregate sensitivity that is no longer reported'),
              ('extension\u2019s sensitivity from 1.00', 'aggregate sensitivity no longer reported'),
              ('2225', 'stale PAD-UFES-20 N_maj; 2225+73=2298 counts unlabelled rows as majority'),
              ('2,225', 'stale PAD-UFES-20 N_maj'),
              ('30.5', 'stale PAD-UFES-20 ratio; the FST-annotated ratio is 19.5')]
ALLOW = {'paper_revised_clean.tex': ['0.625 \\pm 0.214'],   # DDI accuracy SD
         # the response letter documents the correction, so it must name the old value
         'Response_to_Reviewers.md':   ['2,225 / 73 = 30.5', '2,225 + 73 = 2,298'],
         'Response_to_Reviewers.docx': ['2,225 / 73 = 30.5', '2,225 + 73 = 2,298']}

def doc_text(path):
    if path.endswith('.ipynb'):
        return notebook_text(path)
    if path.endswith('.docx'):
        try:
            from docx import Document
            d = Document(path)
            body = ' '.join(p.text for p in d.paragraphs)
            for t_ in d.tables:
                for r in t_.rows: body += ' ' + ' '.join(c.text for c in r.cells)
            return body
        except Exception as e:
            warn(f'{path}: could not read ({e})'); return ''
    return open(path, errors='ignore').read()

RELEASED = 'code/10_reviewer_response'
SCAN = ['paper_revised_clean.tex', 'supplement_revised_corrected.docx',
        'Response_to_Reviewers.md', 'Response_to_Reviewers.docx']
# Released artefacts are scanned too. A stale N_maj of 2,225 for PAD-UFES-20
# survived in nbB_external_outcomes.csv and in Notebook B's committed outputs
# while the manuscript said 1,421, and the response letter points reviewers
# straight at that file. Anything a reviewer can open must agree with the paper.
if os.path.isdir(RELEASED):
    SCAN += [os.path.join(RELEASED, f) for f in sorted(os.listdir(RELEASED))
             if f.endswith(('.csv', '.ipynb'))]

def notebook_text(path):
    """Source AND committed outputs of a notebook."""
    import json as _j
    try:
        nb = _j.load(open(path, errors='ignore'))
    except Exception as e:
        warn(f'{path}: unreadable ({e})'); return ''
    buf = []
    for c in nb.get('cells', []):
        buf.append(''.join(c.get('source', [])))
        for o in c.get('outputs', []):
            if o.get('output_type') == 'stream':
                buf.append(''.join(o.get('text', [])))
            for v in (o.get('data') or {}).values():
                if isinstance(v, list): buf.append(''.join(v))
                elif isinstance(v, str): buf.append(v)
    return '\n'.join(buf)

for path in SCAN:
    if not os.path.exists(path):
        warn(f'{path} missing'); continue
    body = doc_text(path)
    for bad, why in FORBIDDEN:
        if hasattr(bad, 'search'):          # compiled pattern: context-sensitive
            n = len(bad.findall(body))
            label = bad.pattern[:40]
        else:
            n = body.count(bad)
            for ok in ALLOW.get(path, []):
                n -= body.count(ok)
            label = bad
        if n > 0:
            fail(f'{path}: {n}x forbidden {label!r} ({why})')

# ---------------------------------------------------------------- figures
# The working copy lives on a case-INSENSITIVE macOS mount, so os.path.exists
# ('figures/Figure4.png') returns True when only 'figure4.png' is present.
# IEEE builds on Linux, where it does not. Compare against the real directory
# listing so this check reproduces the build that actually matters.
def exists_cs(rel):
    d, b = os.path.split(rel)
    try:
        return b in os.listdir(d or '.')
    except OSError:
        return False

# Dimensions of the four figures AS PUBLISHED IN THE ORIGINAL SUBMISSION
# (recovered losslessly from paper.pdf, the file the reviewers read). This
# pins the caption->image binding, which was silently wrong: Figure1.png held
# the eval-comparison chart, Figure2.png held a per-class heatmap that appears
# nowhere in the submission, and Figure4.png did not exist at all.
# If a figure is INTENTIONALLY regenerated, update its entry here.
EXPECTED_FIG = {
    'Figure1.png': (2881, 842),   # resolution mismatch      (fig:pipeline)
    'Figure4.png': (1980, 860),   # intervention matrix      (fig:matrix)
}

src = open(CLEAN).read()
refs = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', src)
resolved = {}
for g in refs:
    hit = next((p for p in (g, 'figures/' + g) if exists_cs(p)), None)
    if not hit:
        cand = [f for f in os.listdir('figures') if f.lower() == os.path.basename(g).lower()] \
               if os.path.isdir('figures') else []
        fail(f'figure not found (case-sensitive): {g}' +
             (f' -- case-mismatched file {cand[0]!r} is present; IEEE builds on '
              f'Linux and will NOT find it' if cand else ''))
        continue
    resolved[g] = hit
    exp = EXPECTED_FIG.get(os.path.basename(g))
    if exp:
        try:
            from PIL import Image
            got = Image.open(hit).size
            if got != exp:
                fail(f'{g}: is {got[0]}x{got[1]}, expected {exp[0]}x{exp[1]} '
                     f'-- wrong image in this slot, or regenerated (then update '
                     f'EXPECTED_FIG in verify.py)')
        except ImportError:
            warn('PIL unavailable; figure dimension pins not checked')

# no two referenced figures may be the same image: Figure2.png and Figure4.png
# were byte-identical copies of the same per-class heatmap at one point
import hashlib
by_hash = {}
for g, hit in resolved.items():
    h = hashlib.sha256(open(hit, 'rb').read()).hexdigest()
    by_hash.setdefault(h, []).append(g)
for h, gs in by_hash.items():
    if len(gs) > 1:
        fail(f'duplicate figure content: {sorted(gs)} are the same image')

# ------------------------------------------------- DRO configuration pinning
# Section II-B enumerates a per-experiment Group DRO configuration. That
# paragraph has now been wrong twice: the original submission claimed 9 groups
# at eta=0.1 for everything, and a first attempt at correcting it claimed 2
# groups at eta=0.01 for everything. Both were single global claims over a
# heterogeneous set of experiments. Pin each claim to its notebook so the text
# cannot drift from the code again.
DRO_CONFIG = [
    # file, expected eta, expected n_groups, what II-B says it is
    ('code/08_mad_risk_score/mad_risk_nc_ng_sweep_log_formula.ipynb',
     '0.1', '9', 'calibration sweep (tau derivation)'),
    ('code/07_finetune_suite/nb1_linear_probe.ipynb',
     '0.01', None, 'intervention matrix (the 0.000% result)'),
    ('code/07_finetune_suite/nb2_finetune_vit_b16.py',
     '0.01', None, 'fine-tuning suite'),
    ('code/07_finetune_suite/nb3_finetune_resnet50.py',
     '0.01', None, 'fine-tuning suite'),
    ('code/07_finetune_suite/nb4_finetune_dinov2.py',
     '0.01', None, 'fine-tuning suite'),
    ('code/05_mechanistic/mech7_nih_mad_i_boundary_extension.ipynb',
     None, '4', 'NIH ChestX-ray14 (uniform weight 0.25)'),
]
for f, eta, ngr, role in DRO_CONFIG:
    if not os.path.exists(f):
        warn(f'DRO config: {f} missing, cannot pin {role}'); continue
    txt = open(f, errors='ignore').read()
    if eta is not None:
        found = set(re.findall(r'(?:GDRO_)?(?:DRO_)?ETA(?:_DRO)?\s*=\s*([0-9.]+)', txt))
        found = {v for v in found if v not in ('0',)}
        if eta not in found:
            fail(f'DRO config drift: {role} ({os.path.basename(f)}) has eta '
                 f'{sorted(found)}, Section II-B claims {eta}')
    if ngr is not None:
        found = set(re.findall(r'N_GROUPS[A-Z_]*\s*=\s*([0-9]+)', txt))
        if found and ngr not in found:
            fail(f'DRO config drift: {role} ({os.path.basename(f)}) has N_GROUPS '
                 f'{sorted(found)}, Section II-B claims {ngr}')
# II-B must not reassert a single global DRO configuration. Only flag the
# phrase when it sits next to an eta or group claim -- "Five seeds ... for all
# primary results" in II-C is a different and correct statement.
for m in re.finditer(r'for all primary results|every primary number was produced', src_clean):
    ctx = src_clean[max(0, m.start() - 260):m.end() + 120]
    if re.search(r'\\eta\s*=|\b(?:two|nine|four|six|\d+)\s+groups\b', ctx):
        fail(f'a global Group DRO configuration is asserted near '
             f'{m.group(0)!r}; the study uses at least four distinct '
             f'configurations (see the II-B enumeration)')

# external-cohort numbers must agree with the released artefact
_csv = os.path.join(RELEASED, 'nbB_external_outcomes.csv')
if os.path.exists(_csv):
    rows = [l.split(',') for l in open(_csv).read().strip().split('\n')[1:]]
    for r in rows:
        if r and r[0] == 'PAD-UFES-20':
            if r[3].split('.')[0] != '1421':
                fail(f'{_csv}: PAD-UFES-20 N_maj is {r[3]}, manuscript says 1,421')
            if not r[7].startswith('0.187'):
                fail(f'{_csv}: PAD-UFES-20 MAD_W is {r[7]}, manuscript says 0.187')

# Section III-K's inter-rater and ITA figures must match the executed Analysis E.
# These were previously unreproducible: the mega-notebook's summary read a key
# EXP 3 never set, so it printed None for rho.
_E = os.path.join(RELEASED, 'E_ita_feasibility_and_interrater_kappa.ipynb')
if os.path.exists(_E):
    etxt = notebook_text(_E)
    if 'ANALYSIS E SUMMARY' not in etxt:
        warn('Analysis E has no committed outputs; III-K figures are unverified')
    else:
        for probe, label in [('-0.182', 'Spearman rho(ITA, FST)'),
                             ('55.4',   'per-image ITA SD'),
                             ('0.3505', "Cohen's kappa (unweighted)"),
                             ('0.7858', "Cohen's kappa (quadratic)"),
                             ('0.6632', "Cohen's kappa (binary dark)"),
                             ('15230',  'images rated by both'),
                             ('2540',   'images called dark by either'),
                             ('1387',   'images called dark by both')]:
            if probe not in etxt:
                fail(f'Analysis E output no longer contains {label} ({probe}); '
                     f'Section III-K may have drifted from the released run')
    # and the manuscript must carry the rounded forms
    for probe, label in [(r'\kappa = 0.35', 'unweighted kappa'),
                         (r'\kappa$ is $0.79', 'weighted kappa'),
                         (r'\kappa = 0.66', 'binary-dark kappa'),
                         ('15{,}230', 'n rated by both'),
                         ('2{,}540', 'dark by either'),
                         ('1{,}387', 'dark by both')]:
        if probe not in src_clean:
            fail(f'Section III-K: {label} does not match Analysis E '
                 f'(expected the literal {probe!r})')

# ---------------------------------------------------------------------------
# Regression guards added after the second-round review. Each of these was a
# real defect found in the submitted draft; each is cheap to reintroduce.
# ---------------------------------------------------------------------------

# 1. ISIC 2019's MAD_W was computed with the ratio the same paragraph withdraws.
#    0.120 = 0.0255 * log(1 + 107.3); the granted ratio of 4.6 gives 0.044.
# 0.120 may appear only in the sentence recording that it was withdrawn.
for _m in re.finditer(r'0\.120', src_clean):
    _ctx = src_clean[max(0, _m.start() - 120):_m.start()]
    if 'previous version' not in _ctx:
        fail('ISIC 2019 MAD_W: the withdrawn 107.3 ratio is back in the arithmetic '
             '(0.120). With the granted ratio of 4.6 the value is 0.044.')
_isic = __import__('math').log(1 + 4.6) * ((1 - 0.785) / __import__('math').log(1 + 4522))
if abs(_isic - 0.044) > 0.001:
    fail(f'ISIC 2019 MAD_W arithmetic drifted: recomputed {_isic:.4f}, expected 0.044')
if '0.044 < \\tau_W' not in src_clean:
    fail('ISIC 2019 MAD_W = 0.044 is not stated in Section III-D')

# 2. Table 4's adversarial row must use this protocol's denominator (16/184),
#    not the 2/78 subsampled run. A table that mixes denominators is the exact
#    reporting fault the paper is about.
_t4 = re.search(r'Adversarial Debias\s*&.*?\\\\', src_clean)
if not _t4:
    fail('Table 4: adversarial row not found')
elif '8.7' not in _t4.group(0):
    fail(f'Table 4 adversarial row does not report 8.7% (16/184): {_t4.group(0).strip()!r}')

# 3. The held-out pool is 40 unique images resampled to 200 rows, not 200 images.
if re.search(r'given 200 real dark-skin benign|pool contains 200\b', src_clean):
    fail('held-out pool misstated as 200 real images; the notebook prints pool n = 40 '
         'and draws 200 rows with replacement')
if '40 unique real dark-skin benign images resampled' not in src_clean:
    fail('the 40-unique/200-row composition of the held-out pool is not stated')

# 4. Nothing here was prospective.
for _bad in ['prospectively validated', 'prospective validation', 'screened prospectively',
             'applied prospectively']:
    if _bad in src_clean:
        fail(f'"{_bad}" overstates the design; these are held-out retrospective applications')

# 5. IEEE Access caps the abstract at 250 words.
_abs = re.search(r'(?s)\\begin\{abstract\}(.*?)\\end\{abstract\}', src_clean)
if _abs:
    _n = len(re.sub(r'\\[a-zA-Z]+\{?|\}|\$', '', _abs.group(1)).split())
    if _n > 250:
        fail(f'abstract is {_n} words; IEEE Access allows 250')

# 6. The Group DRO "recovery" must ship with the column that qualifies it.
#    Probe the SENTENCE, not the bare number: 0.111 also appears as the uniform
#    nine-group weight and inside the tau_W interval, so a substring test on the
#    number alone passes even when the qualifying clause has been cut.
if re.search(r'76\}?--\$?86', src_clean) and not re.search(
        r'non-neoplastic accuracy falls from \$?0\.991\$? to \$?0\.111', src_clean):
    fail('the 76-86% held-out-pool benign figure is reported without the '
         'non-neoplastic accuracy (0.991 -> 0.111) that shows it is a redistribution')

# 7. Doubled section numbers. The official IEEE Access class already prints the
#    parent in \ref for a subsection label ("III-A"), so writing "III-\ref{...}"
#    yields "Section III-III-A". The local reconstruction class prints only "A",
#    so this defect is INVISIBLE unless the build uses the official class.
if re.search(r'(?:II|III|IV)-\\ref\{sec:', src_clean):
    fail('a section reference carries a manual parent prefix; under the official '
         'class \\ref already includes the parent, so this prints as "III-III-A"')

# the highlighted file must actually mark the regions that changed
hi = open(HIGH).read()
if hi.count('\\rev{') < 20:
    fail(f'highlighted file marks only {hi.count(chr(92)+"rev{")} regions')
for probe, label in [('operating characteristic', 'abstract / withdrawal language'),
                     # Retitled in the restructure; the bootstrap/jackknife answer it
                     # carries now lives under this heading.
                     ('What the calibration does and does not establish', 'R1.2 answer'),
                     # The stand-alone subsection explaining the absence of an aggregate
                     # operating characteristic was folded into Limitations in the
                     # restructure; the claim it carried is probed there instead.
                     # Reframed again: the no-aggregate-OC point is now stated as a
                     # positive claim in Limitation 3 rather than as a withdrawal.
                     ('compute no sensitivity or specificity', 'no-aggregate-OC claim in Limitations')]:
    i = hi.find(probe)
    if i < 0: warn(f'highlighted: probe not found ({label})'); continue
    if '\\rev{' not in hi[max(0, i-1200):i+1500]:
        fail(f'highlighted: "{label}" region is not marked with \\rev{{}}')

for w in warns: print(f'  WARN  {w}')
for f in fails: print(f'  FAIL  {f}')
print('=' * 62)
print(f'{len(fails)} failure(s), {len(warns)} warning(s) -> '
      f'{"NOT SAFE TO SUBMIT" if fails else "checks pass"}')
sys.exit(1 if fails else 0)

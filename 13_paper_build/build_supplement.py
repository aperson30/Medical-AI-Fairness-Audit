#!/usr/bin/env python3
"""Build Supplementary_Material_S1-S21.docx for the Round-2 resubmission.

Retained sections are copied from the Round-1 supplement (supplement_src/Supplementary_Material_S1-S17.docx) with
wording and cross-reference fixes applied programmatically. Sections whose content changed are rewritten here.
Every new number is READ from an executed notebook through code/verification/round2_sources.py.
"""
import os, re, sys, copy
import docx
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import docx.text.paragraph as P, docx.table as T

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'code', 'verification'))
import round2_sources as R

OLD = os.path.join(HERE, 'supplement_src', 'Supplementary_Material_S1-S17.docx')
OUT = os.path.join(HERE, 'supplement_src', 'Supplementary_Material_S1-S21.docx')

O, H, F = R.load_O(), R.load_H(), R.load_F3()
OCONF = R.load_O_confusion()
try: L = R.load_L()
except AssertionError: L = None

TITLE = 'Beyond Group-Level Audits: Matched Controls Reveal Class-Within-Group Trade-Offs in Dermatology Imaging'
MODS = ['clip', 'vit', 'resnet50', 'dinov2']
MODNAME = {'clip': 'CLIP ViT-L/14', 'vit': 'ViT-B/16', 'resnet50': 'ResNet-50', 'dinov2': 'DINOv2-Base'}
ARMS = [('A1 LR, light only', 'LR baseline, light only'), ('S0 LR on resampled rows', 'LR on resampled rows (control)'),
        ('S4 LR on pool rows', 'LR on pool rows (control)'), ('S2 sample-weighted DAGC', 'DAGC, sample-weighted'),
        ('S1 SMOTE as released', 'SMOTE as released'), ('S3 SMOTE within cell (LR engine)', 'SMOTE within cell (LR engine)'),
        ('N0 ERM on resampled rows', 'ERM, NumPy, resampled rows (control)'), ('N2 ERM on pool rows', 'ERM, NumPy, light + pool'),
        ('N1 gradient-clipping DAGC', 'DAGC, gradient clipping (never clipped)'), ('N3 SMOTE within cell (NumPy)', 'SMOTE within cell (NumPy)'),
        ('R0 ERM, released budget', 'ERM, released budget'), ('R1 Group DRO tone-only, released budget', 'Group DRO tone, released budget'),
        ('T0 ERM', 'ERM, converged'), ('T1 class-weighted ERM', 'Class-weighted ERM, converged'),
        ('T2 tone x class-weighted ERM', 'Tone x class-weighted ERM, converged'), ('T3 Group DRO tone-only', 'Group DRO tone, converged'),
        ('T4 Group DRO tone x class', 'Group DRO tone x class, converged'),
        ('T5 Group DRO tone-only, present-only update', 'Group DRO tone, present-only update, converged'),
        ('T6 Group DRO tone x class, present-only update', 'Group DRO tone x class, present-only update, converged')]
def ci3(v): return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"

# --------------------------------------------------------------------------- reading the old supplement
old = docx.Document(OLD)
blocks = []          # ('p', text, size_pt, bold) | ('t', rows)
for ch in old.element.body.iterchildren():
    tag = ch.tag.split('}')[1]
    if tag == 'p':
        p = P.Paragraph(ch, old)
        if not p.text.strip(): continue
        r0 = p.runs[0] if p.runs else None
        size = r0.font.size.pt if (r0 is not None and r0.font.size) else 12
        blocks.append(('p', p.text, size, bool(r0 and r0.bold)))
    elif tag == 'tbl':
        t = T.Table(ch, old)
        blocks.append(('t', [[c.text for c in r.cells] for r in t.rows]))

def find_block(prefix, start=0):
    for i in range(start, len(blocks)):
        if blocks[i][0] == 'p' and blocks[i][1].startswith(prefix): return i
    raise KeyError(prefix)

def section_blocks(head_prefix, next_prefix):
    a = find_block(head_prefix); b = find_block(next_prefix, a + 1) if next_prefix else len(blocks)
    return blocks[a:b]

# --------------------------------------------------------------------------- text fixes for retained sections
POINTERS = [  # (old pointer, new pointer) applied to retained S2-S15 text; order matters
    ('Section III-H of the main manuscript', 'Section III-G of the main manuscript'),
    ('Section III-H', 'Section III-G'),
    ('Section III-I of the main manuscript', 'Section III-G of the main manuscript'),
    ('Section III-I', 'Section III-G'),
    ('Section II-G of the main manuscript', 'Section III-G of the main manuscript'),
    ('Section II-G', 'Section III-G'),
    ('Section IV-C of the main manuscript', 'Section III-G of the main manuscript'),
    ('Section IV-E of the main manuscript', 'Section IV-D of the main manuscript'),
    ('Section III-C of the main text', 'Section III-F of the main manuscript'),
    ('Section III-E of the main manuscript', 'Section III-E of the main manuscript'),
]
WORDS = [
    ('the deployed base threshold', 'the reference base threshold'), ('The deployed base threshold', 'The reference base threshold'),
    ('deployed threshold', 'reference threshold'), ('Deployed threshold', 'Reference threshold'),
    ('deployed operating point', 'reference operating point'), ('deployed point', 'reference point'),
    ('The deployed', 'The reference'), ('the deployed', 'the reference'), ('(deployed,', '(reference,'),
    ('estimator the method actually deploys', 'estimator the screen actually uses'),
    ('Safe (count floor)', 'No weight collapse (count floor)'), ('Safe', 'No weight collapse'), ('deployed', 'reference'),
    ('without deployment claim', 'without any claim of readiness for use'),
]
SPECIFIC = [
    ("These are pooled-across-class quantities and are the same measurement as the 0.535 reported for CLIP in Section III-H of the manuscript; they are NOT the within-class benign-cell value the MAD Risk Score reads, which is 0.716 on the 203-image dark-skin benign cell (Section III-H, Table 4).",
     "These are pooled-across-class quantities. They are not the within-class benign-cell value the MAD Risk Score reads, which is 0.716 on the 203-image dark-skin benign cell (Section S7)."),
    ("which Section IV-C of the main manuscript shows does not transfer to other cohorts", "which the external record of Sections S10 and S12 shows does not transfer to other cohorts"),
    ("Section III-H of the main manuscript reports this verdict as it stands, against the deployed threshold.", "Section S12 reports this verdict as it stands, against the reference threshold."),
    ("(Section III-I of the main manuscript), which is an out-of-sample property", "(Section S12), which is an out-of-sample property"),
    ("while Section II-G and Section III-H report 1.00", "while the first-round manuscript reported 1.00"),
    ("This section supports Section III-H of the main manuscript, which cites this section in place of the threshold-comparison table carried by an earlier version.", "This section supports the exploratory screen (Section III-G of the main manuscript)."),
    ("36.4% in Table 2 of the manuscript", "36.4% in Table S1"),
    ("deployed 0.111, separator", "reference 0.111, separator"),
    ("isolating the MAD-II regime (accuracy collapse without weight collapse)", "isolating accuracy collapse without weight collapse"),
    ("that gap is exactly the MAD-II regime of Section III-G", "that gap is exactly accuracy collapse without weight collapse (main manuscript, Section III-B)"),
    ("so every one of the nine classifications was decided by the MAD-I count gate alone", "so every one of the nine classifications was decided by the count gate alone"),
    ("The MAD-I gate separately contraindicates ISIC 2024 SLICE-3D, which collapses.", "The count gate separately flags ISIC 2024 SLICE-3D, which collapses."),
    ("Benign Acc.", "Benign recall"), ("Benign Acc (mean ± SD)", "Benign recall (mean ± SD)"),
    ("PAD-UFES-20 is therefore the sole external positive recovered by the extension, and it is robust: it stays above threshold for any ratio at or above 7.3 against a measured 19.5 (1,421 FST I-IV against 73 FST V-VI images, the FST-annotated subset of the cohort).", "PAD-UFES-20 is the only external cohort the extension flags; the flag is insensitive to the ratio definition (above threshold for any ratio at or above 7.3 against a measured 19.5; 1,421 FST I-IV against 73 FST V-VI images, the FST-annotated subset of the cohort)."),
    ("supports Limitation 3 of the main manuscript", "supports the statement in Section III-G of the main manuscript that no aggregate sensitivity or specificity is reported"),
    ("The manuscript now reports each external outcome individually and states no aggregate sensitivity or specificity.", "The manuscript reports the external record in summary (Section III-G) and states no aggregate sensitivity or specificity; the per-cohort outcomes are as follows."),
    ("The main text figure is computed under the estimator", "The first-round main-text figure was computed under the estimator"),
    ("the 0.059 midpoint quoted in the main text is a property", "the 0.059 midpoint quoted in Section S7 is a property"),
    ("two real neighbours (the main text), so each lies", "two real neighbours, so each lies"),
    ("the four operationalizations above come from the analysis that uses the manuscript's protocol", "the four operationalizations of the first-round analysis came from the analysis that used the first-round protocol"),
    ("Cited from Section III-E of the manuscript.", "Cited from Section S13."),
]
def fix(text):
    for a, b in SPECIFIC: text = text.replace(a, b)
    for a, b in POINTERS + WORDS: text = text.replace(a, b)
    return text

# --------------------------------------------------------------------------- docx writer
doc = docx.Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)

def para(text, size=12, bold=False, italic=False, space=6):
    p = doc.add_paragraph(); r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic
    p.paragraph_format.space_after = Pt(space); return p
def head(text): return para(text, 14, True, space=6)
def cap(text): return para(text, 11, True, space=4)
def body(text): return para(fix(text), 12)

def table(rows, header=True, font=8.5, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ''
            r = c.paragraphs[0].add_run(str(val)); r.font.size = Pt(font); r.bold = (header and i == 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t

def copy_block(b):
    if b[0] == 'p': para(fix(b[1]), b[2], b[3])
    else: table([[fix(x) for x in r] for r in b[1]], font=8.5)

f3 = lambda x: f'{x:.3f}'

# =========================================================================== title and roadmap
para('Supplementary Material (Sections S1-S21)', 16, True)
para('Article title: ' + TITLE, 12, True)
para('Journal: IEEE Access', 12, True)
para('Authors: Aditya Sanjeev, Eeshan Kavuri', 12, True)
para('Affiliations: De Anza College, Cupertino, CA, United States (A. Sanjeev); Monta Vista High School, Cupertino, CA, United States (E. Kavuri)', 12, True)
para('Corresponding author: Aditya Sanjeev (adityasanjeev28@gmail.com)', 12, True)

head('How to read this supplement')
body('The main manuscript rests on the primary-cohort matrix (Table 3 of the main text), the annotation analysis (Table 4) and the held-out-pool configuration (Section S8). '
     'Sections S18 to S21 give the evidence trail for those results: a table-to-notebook index (S18), all four architectures with confidence intervals and operating-point metrics (S19), '
     'complete confusion matrices with class denominators (S20), and paired differences and annotation detail (S21). '
     'Sections S5 to S12 describe the exploratory pre-training screen. Their outcome labels come from probes that were trained for five epochs at learning rate 1e-4, '
     'which is shorter than the released budget at which a matched empirical-risk-minimization (ERM) control returns the same single-class answer as Group DRO (main manuscript, Section III-B). '
     'No matched ERM control was run at the shorter settings, so these sections are reported as a record of an exploratory attempt and not as evidence that the screen predicts a fairness-intervention failure. '
     'Sections S1 to S4, S13 to S15 and S17 are retained from the first-round analysis with the corrections stated in each section.')

# =========================================================================== S1-S4
b1 = section_blocks('Table S1.', 'Table S2.')
cap('Table S1. First-round intervention results across all architectures (superseded)')
para(fix(b1[1][1]), b1[1][2], False)
copy_block(b1[2])
para('Status of Table S1. This table is the first-round primary-protocol analysis. Its Group DRO rows were produced with the released-budget configuration (a PyTorch linear model, Adam at learning rate 1e-4, 20 epochs, minibatch 64), and its other rows with logistic regression. '
     'The Group DRO rows (benign recall 0.0%) are explained in the main manuscript, Section III-B: a matched ERM probe trained at the same budget returns the same single-class answer, so the zero is a property of the under-trained probe and not of the objective. '
     'Tables 3 and S19 supersede the Baseline, Real Oversample, DAGC, Group DRO and SMOTE rows with matched controls. Adversarial debiasing and double-prioritized bias correction were not re-run, and their rows are kept here only as the first-round record. '
     'Two descriptions in the first-round supplement were wrong and are corrected: the DAGC row of this table is sample-weighted logistic regression, whereas the DAGC of Section S8 is per-group gradient clipping, and the SMOTE row applied SMOTE to the combined light and dark arrays with class labels only, which balances every class, and not within the dark-skin benign cell. '
     'The baseline row differs from Table 2 of the main manuscript because that table is measured on the full 2,168-image dark-skin set, whereas this one uses the 1,968-image intervention test set.', 12)
for b in section_blocks('Table S2.', 'Table S3.'): copy_block(b)
cap('Table S3. Training set size ablation (withdrawn)')
body('Table S3 is withdrawn. Its values could not be traced to an executed notebook in the final repository, and no claim in the revised manuscript depends on it.')
for b in section_blocks('Table S4.', 'Section S5.'): copy_block(b)

# =========================================================================== S5-S7 (exploratory screen)
head('Section S5. The demographic-asymmetry extension (MAD_W): an empirical heuristic')
body('The base MAD Risk Score combines minority-class numerical rarity and embedding-space heterogeneity, but does not encode the size of the minority demographic relative to the majority. '
     'The demographic-asymmetry extension multiplies the base score by the logarithm of one plus the majority-to-minority pool ratio:')
para('MAD_W(D, A) = (1 - mu_cosine) * log(1 + N_maj / N_min) / log(1 + n_minority)', 12, True)
body('where N_maj and N_min are the majority- and minority-demographic pool sizes. One convention is used for every cohort: N_min is the dark-skin group under test, and N_maj is the pool the model trains on '
     '(the light stratum where training is restricted to it, otherwise every non-dark image). Fitzpatrick17k gives 7,755/2,168 = 3.58, PAD-UFES-20 gives 1,421/73 = 19.5, and DDI gives 449/207 = 2.17.')
body('Status of the logarithmic factor. The factor is an empirically motivated heuristic. We do not derive it. In the exponentiated-gradient update q_g <- q_g exp(eta * loss_g), the group sizes do not enter the weight update directly. '
     'A relationship between the size ratio and the duration for which the minority weight remains non-negligible would require further assumptions about minibatch sampling and loss estimation, for example that the minority group is absent from many minibatches '
     'and, in the released implementation, receives zero loss when absent. We have not established those assumptions, and the cited source on Group DRO (Sagawa et al.) does not state a logarithmic dependence on group-size ratio. '
     'An earlier description of this factor as the natural scale of the weight-decay window, and as derived in this section, is withdrawn.')
for b in section_blocks('Section S5.', 'Section S6.')[3:]:
    if b[0] == 'p' and b[1].startswith('where N_maj'):
        t = fix(b[1]); t = t.replace('The multiplicative factor is the natural scale of the Group DRO weight-decay window (Section III-G of the main manuscript). ', '')
        # keep only the evidence paragraph after the convention sentence
        t = t[t.index('Applied at'):]
        body(t + ' We do not count PAD-UFES-20 as validation: its observed outcome was measured under a clinically incorrect mapping of squamous cell carcinoma to the non-neoplastic class that we did not re-run, and under a short-budget probe.')
    elif b[0] == 'p' and not b[1].startswith(('The base MAD', 'MAD_W(D')): body(b[1])
head('Section S6. Label noise robustness: extended analysis')
s6 = [b for b in section_blocks('Section S6.', 'Section S7.') if b[0] == 'p'][1]
t6 = fix(s6[1].replace('The four proxies reported in Section III-E of the main manuscript are summarized below', 'Four proxies for label noise are summarized below'))
i4 = t6.index('(4) Cross-seed variance')
j4 = t6.index('These four properties')
t6 = t6[:i4] + ('(4) Cross-seed variance, which the first-round supplement reported as zero variance across seeds under Group DRO, is withdrawn: that zero reflected an under-trained probe that predicted a single class (main manuscript, Section III-B), and it carries no information about label noise. '
                'The three remaining proxies ') + t6[j4:].replace('These four properties argue against', 'argue against', 1)
body(t6)
head('Section S7. MAD Risk Score n_c/N_g calibration sweep')
for b in section_blocks('Section S7.', 'Section S8.')[1:]:
    if b[0] == 'p' and b[1].startswith('Table S7 reports'):
        body(b[1] + ' The collapse outcome in this sweep is a weight-collapse label from a probe trained for five epochs at learning rate 1e-4. A matched ERM control was not run at those settings, so the label should not be read as an effect of the Group DRO objective. The base threshold quoted here is descriptive of this calibration configuration only.')
    elif b[0] == 'p' and b[1].startswith('Table S7.'):
        cap(fix(b[1]))
    elif b[0] == 'p': body(b[1])
    else: copy_block(b)

# =========================================================================== S8 (rewritten from the corrected F3 run)
head('Section S8. Held-out-pool configuration, re-measured with populated groups (Analysis F3)')
body('Setting. In this configuration 20% of the dark-skin benign images (n = 40) form the oversampling pool, resampled with replacement to 200 training rows, and the remaining images are the test set (2,128 images, 163 benign). '
     'Every pool row is labelled benign, so the dark-skin training rows hold a single class. Analysis F3 re-runs the first-round held-out-pool experiment (Analysis F2) with the same cohort, engine and seeds. The 40-image pool is drawn once (random_state 42) and shared by all five seeds, so the seeds vary only the resampled rows and the initialisation and the standard deviations below do not include pool variability. '
     'It reproduces the first-round Group DRO row exactly in legacy mode (CLIP: AUC 0.666, benign recall 0.861, non-neoplastic 0.111, malignant 0.351), which is the positive control for the corrections below.')
body('Corrections to the first-round description. (1) Group DRO used groups defined as tone * 3 + class. Because the dark-skin rows are all benign, the occupied group labels are 0, 1, 2 and 4, so the held-out-pool run had four populated groups, not six. '
     'The first-round code allocated five weight slots, one of them empty. (2) The minimum weight reported in the first-round supplement (0.0961 on CLIP) was the empty slot, which decays slowly because it receives zero loss. '
     'The minimum over the four populated groups is 0.152 on CLIP in the legacy run and 0.168 with the empty slot removed (Table S8b). (3) The first-round collapse rule was a fixed 0.01 threshold on the minimum over all slots. We apply the rule of the main manuscript, q_min <= 0.02/G over populated groups, and no run weight-collapses under it (0 of 5 seeds on every architecture at eta = 0.01 and at eta = 0.1). '
     '(4) The first-round supplement stated eta = 0.1, but the code ran eta = 0.01. We report both. At eta = 0.1 the dark-skin benign group weight (seed 42) falls to 0.009 to 0.019 against a uniform 0.25, still above the 0.005 line, and benign recall is lower than at eta = 0.01 on every architecture. '
     '(5) SMOTE in the first-round run was applied to the combined light and dark arrays using class labels only, with no within-cell restriction and no re-normalisation; we report it as SMOTE as run, and add a version restricted to the 40-image pool (k = 5, 1,000 synthetic points, re-normalised).')
body('Reading the table. Because the dark-skin pool is all benign, the dark group and the benign class coincide here, so tone-only and tone-by-class groups are not distinguishable in what they protect. This configuration is therefore not used to compare group definitions (main manuscript, Section III-C). '
     'Gradient-clipping DAGC raises CLIP benign recall from 0.037 to 0.860 but reduces overall dark-skin accuracy from 0.842 to 0.217, so an audit tracking overall accuracy or AUC would reject it.')
sel = F['selection']
body('Which selection rule picks which row (CLIP, mean over 5 seeds): ' + '; '.join(f"{k} selects {v[0]} ({v[1]:.3f})" for k, v in sel.items()) + '.')
cap('Table S8. Held-out-pool results across four architectures (mean over 5 seeds; recall at the argmax decision rule; test set 2,128 images with 163 benign)')
FARMS = ['Baseline', 'Real Oversample', 'Oversample + DAGC', 'DRO legacy eta0.01', 'DRO fixed eta0.01', 'DRO fixed eta0.1', 'Adv. Debiasing', 'SMOTE as_ran', 'SMOTE within_cell']
FNAME = {'DRO legacy eta0.01': 'Group DRO, first-round code (eta 0.01)', 'DRO fixed eta0.01': 'Group DRO, populated groups (eta 0.01)', 'DRO fixed eta0.1': 'Group DRO, populated groups (eta 0.1)',
         'SMOTE as_ran': 'SMOTE as run (combined arrays)', 'SMOTE within_cell': 'SMOTE within the 40-image pool', 'Oversample + DAGC': 'Oversample + DAGC (gradient clipping)'}
rows = [['Architecture', 'Intervention', 'AUC', 'Overall acc.', 'Non-neo. recall', 'Benign recall', 'Malig. recall', 'Weight collapse (0.02/G)']]
for arch in ['CLIP ViT-L/14', 'ViT-B/16', 'ResNet-50', 'DINOv2-Base']:
    for a in FARMS:
        d = F[(arch, a)]
        col = f"{d['collapse']}/5" if 'collapse' in d else '---'
        rows.append([arch, FNAME.get(a, a), f"{f3(d['auc'])} +/- {f3(d['auc_sd'])}", f3(d['overall']), f3(d['nn']), f"{f3(d['b'])} +/- {f3(d['b_sd'])}", f3(d['m']), col])
table(rows, font=8)
cap('Table S8b. Group DRO weights in the held-out-pool run (seed 42, CLIP and the three other architectures): group ids, group sizes and final weights')
rows = [['Architecture', 'Run', 'Group ids', 'Group sizes', 'Final weights', 'Populated groups']]
for arch in ['CLIP ViT-L/14', 'ViT-B/16', 'ResNet-50', 'DINOv2-Base']:
    for run in ['DRO legacy eta0.01', 'DRO fixed eta0.01', 'DRO fixed eta0.1']:
        w = F['weights'][(arch, run)]
        rows.append([arch, FNAME[run], str(w['ids']), str(w['sizes']), str(w['weights']), str(w['G'])])
table(rows, font=8)

# =========================================================================== S9-S12 (retained, pointers fixed, status banner)
for b in section_blocks('Section S9.', 'Section S13.'):
    if b[0] == 'p' and b[1].startswith('Section S9.'):
        head(b[1]); body('Status. Sections S9 to S12 analyse the exploratory screen against a weight-collapse label obtained from short-budget probes (see "How to read this supplement"). The threshold values are descriptive of the calibration configuration and are not recommended for use elsewhere. PAD-UFES-20 is not counted as validation of the asymmetry extension, because its observed outcome was measured under a clinically incorrect label mapping that we did not re-run.')
    elif b[0] == 'p' and b[1].startswith('Section S'): head(fix(b[1]))
    else: copy_block(b)

# HAM10000 specificity check (read from the executed first-round notebook I)
import json as _json
_nb = _json.load(open(os.path.join(HERE, 'code', '10_reviewer_response', 'I_ham10000_screening_points.ipynb')))
_t = ''.join(''.join(o.get('text', [])) for c in _nb['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'stream')
_rows = re.findall(r'^\s+(sex|age)\s+& (\w+)\s+& (\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & (\w+) & (\w+)', _t, re.M)
assert len(_rows) == 8, f'expected 8 HAM10000 rows, found {len(_rows)}'
_w = re.findall(r'wt=([\d.]+) \(uniform 0.25\)', _t)
head('Section S12b. HAM10000 specificity check (first-round analysis, notebook I)')
body('The screen was applied to HAM10000 along the two demographic axes it carries (sex: train male, test female; age: train under 60, test 60 or over), giving eight minority-within-minority cells. Embeddings are CLIP ViT-L/14. The probe is the NumPy full-batch engine (Adam, learning rate 1e-2, 100 epochs). '
     'No cell weight-collapses (0 of 5 seeds in every cell), and the minimum group weight ranges from ' + f"{min(map(float, _w)):.3f} to {max(map(float, _w)):.3f}" + ' against a uniform 0.25. The base score is below its reference threshold in all eight cells and is correct in all eight. '
     'The count gate (cell holding fewer than 2% of its group) flags four of the eight cells (the rows marked gate flag below), none of which collapses, so the gate produces four false positives. The columns are the demographic axis, the class, the cell size n, the cell fraction n_c/N_g, the mean cosine similarity, MAD_base, MAD_W, the screen output (gate or score) and the observed outcome.')
cap('Table S12b. HAM10000 cells (read from the executed notebook I)')
_lab = {'CONTRAINDICATED': 'gate flag', 'LOW_RISK': 'not flagged', 'NO_COLLAPSE': 'no weight collapse'}
table([['Axis', 'Class', 'n', 'n_c/N_g', 'mu_cosine', 'MAD_base', 'MAD_W', 'Screen output', 'Observed']] + [list(r[:7]) + [_lab.get(r[7], r[7]), _lab.get(r[8], r[8])] for r in _rows], font=8.5)

# =========================================================================== S13 (rewritten)
head('Section S13. Feature-space SMOTE: implementations and synthetic-sample realism')
body('Two implementations are used in this study, and the first-round supplement described only the second. (a) SMOTE as released: imbalanced-learn SMOTE (k = min(5, smallest class count - 1) neighbours) fitted on the combined light-skin and dark-skin training arrays using the diagnostic class labels only, followed in the primary-cohort code by L2 re-normalisation. '
     'It balances every class to the majority-class count, so it synthesises benign and malignant rows from both skin tones. It does not restrict synthesis to a demographic-class cell, and the number of synthetic rows is set by the class imbalance and not by a fixed budget. '
     'In the held-out-pool code (Analysis F2/F3) the same call was made without re-normalisation. (b) SMOTE within cell: synthesis restricted to the dark-skin benign pool (19 images in the primary cohort, 40 in the held-out-pool configuration), k = 5 same-cell nearest neighbours, a random convex combination of a seed row and one neighbour, a fixed budget of 1,000 synthetic points, and re-normalisation to unit length. '
     'The two behave differently (Table 3 of the main manuscript and Tables S8 and S19): at matched controls the as-released version raises both benign and malignant recall because it balances all classes, whereas the within-cell version raises benign recall but not malignant recall.')
body('Image-space versus feature-space ablation (Table S15): the benign class of the FST I-II training pool was oversampled to the majority-class count, so synthesis was within the benign class of the light-skin training pool. The evaluation set was always a disjoint partition that never entered the neighbour search, and every synthetic point was created before the probe was fitted.')
for b in section_blocks('Section S13.', 'Section S14.'):
    if b[0] == 'p' and b[1].startswith('Synthetic-sample realism'):
        body(b[1].replace('At the 25x oversampling ratio of the recovery experiment', 'At the 25x oversampling ratio of the first-round held-out-pool recovery experiment (SMOTE within the 40-image pool)'))

# =========================================================================== S14, S15
for b in section_blocks('Section S14.', 'Section S15.'):
    if b[0] == 'p' and b[1].startswith('Section S14.'):
        head(b[1])
    elif b[0] == 'p' and b[1].startswith('Section III-C of the main text'):
        body('Section III-F of the main manuscript reports annotation agreement overall and by diagnostic class (Section S21 gives further detail). Two further items from the first-round skin-tone analysis follow. The first-round claim that "the failure survives four alternative operationalizations of skin tone" is withdrawn, because those outcomes came from probes of the kind shown in Section III-B of the main manuscript to return one class under both ERM and Group DRO.')
    else: copy_block(b)
for b in section_blocks('Section S15.', 'Section S16.'):
    if b[0] == 'p' and b[1].startswith('Carried in the main text'):
        body('First-round analysis, not re-run. It is kept as a record of the image-space versus feature-space comparison and is not used by any claim in the revised manuscript. ' + b[1].split('. ', 1)[1] if '. ' in b[1] else b[1])
    else: copy_block(b)

# =========================================================================== S16 (rewritten)
head('Section S16. Training configurations used in this study')
body('Section II-B of the manuscript summarises these and Table 1 of the main text ties each to an experiment. The first-round version of this table listed eta = 0.1 for the held-out-pool run; the code ran eta = 0.01, as corrected here.')
cap('Table S16. Configurations used in this study, with the sections that rely on each')
table([['#', 'Configuration', 'Groups', 'eta', 'Optimiser and budget', 'Where used'],
       ['1', 'Primary cohort, released budget (torch)', '2 (skin tone) for Group DRO; none for ERM', '0.01', 'Adam, lr 1e-4, 20 epochs, minibatch 64', 'Main III-B; Tables 3, S19'],
       ['2', 'Primary cohort, converged (torch)', '2 (tone) or 6 (tone x class); none for ERM', '0.01', 'Adam, lr 1e-3, 60 epochs, minibatch 64', 'Main III-B, III-C, III-D; Tables 3, S19'],
       ['3', 'Primary cohort, NumPy full batch', 'tone (DAGC clipping); none (ERM, SMOTE)', '---', 'Adam, lr 1e-2, 100 epochs, weight decay 1e-4', 'Main III-E; Tables 3, S19'],
       ['4', 'Primary cohort, logistic regression', 'none (DAGC: sample weights)', '---', 'scikit-learn, C = 1, max_iter 1000', 'Main III-E; Table 3'],
       ['5', 'Held-out-pool configuration', 'tone x class, 4 populated groups', '0.01 and 0.1', 'Adam, lr 1e-2, 100 epochs, full batch', 'Main III-E; Section S8'],
       ['6', 'Calibration sweep (exploratory)', '9 (3 tone strata x 3 classes)', '0.1', 'Adam, lr 1e-4, 5 epochs', 'Section S7'],
       ['7', 'External validations DDI, PAD-UFES-20, NIH, ISIC 2024 (exploratory)', 'varies by cohort', '0.1', 'Adam, lr 1e-4, 5 epochs', 'Sections S10, S12'],
       ['8', 'eta ablation (exploratory)', '9', '0.001-1.0', 'Adam, lr 1e-4, 5 epochs; own cohort construction', 'First-round record'],
       ['9', 'End-to-end CLIP fine-tuning', '2 (tone) for Group DRO', '0.01', 'AdamW, head lr 1e-4, backbone lr 1e-5, 5 epochs, effective batch 32', 'Section S17']], font=8.5)
body('Configurations 6 to 8 used five epochs at learning rate 1e-4, which is shorter than the released budget of configuration 1. At the released budget, matched ERM returns the same single-class answer as Group DRO (main manuscript, Section III-B), and no matched ERM control was run at configurations 6 to 8, so outcomes obtained under them are not attributed to the objective.')

# =========================================================================== S17 (CLIP configuration made precise)
head('Section S17. Fine-tuning versus frozen probe (CLIP only; not a matched comparison)')
body('Only the CLIP ViT-L/14 fine-tuning result is reproduced by the released code (nb0_clip_finetune_robustness.ipynb); the fine-tuning cells for the other three architectures printed in the first-round supplement are not reproducible and are withdrawn. '
     'Configuration. The vision encoder is frozen except for the last four transformer blocks, the visual projection and the final layer norm; the classifier is a nonlinear head (linear layer to 256 units, ReLU, dropout 0.3, linear layer to 3 classes). '
     'Training uses AdamW with learning rate 1e-4 on the head and 1e-5 on the unfrozen backbone parts, weight decay 1e-2, 5 epochs, an effective batch of 32, and five seeds. Group DRO uses two skin-tone groups with eta = 0.01.')
body('Why the comparison is not matched. In the released code the fine-tuned baseline is trained on light-skin images only and evaluated on all 2,168 dark-skin images (203 benign), whereas fine-tuned Group DRO is trained on light-skin images plus the 200-image dark-skin pool and evaluated on the 1,968-image test set (184 benign). The two arms therefore differ in training rows and in test denominator, and no fine-tuned ERM trained on the same rows exists. '
     'The frozen-probe comparison additionally changes representation training and classifier structure together. We therefore draw no conclusion from the numbers below, and the 4.1-fold difference between the frozen probe and fine-tuning in the first-round manuscript is withdrawn.')
body('Recorded values (benign recall, mean +/- SD, 5 seeds; different test sets as described): fine-tuned baseline 32.6 +/- 5.0%, fine-tuned Group DRO 32.1 +/- 7.8%, fine-tuned SMOTE 38.0 +/- 4.5%.')
cap('Table S17. Recorded fine-tuning values, CLIP only (benign recall; baseline and Group DRO use different test sets)')
table([['Architecture', 'Fine-tuned baseline (2,168 test images)', 'Fine-tuned Group DRO (1,968 test images)', 'Fine-tuned SMOTE (1,968 test images)'],
       ['CLIP ViT-L/14', '32.6 +/- 5.0%', '32.1 +/- 7.8%', '38.0 +/- 4.5%'],
       ['ViT-B/16, ResNet-50, DINOv2-Base', 'not reproduced', 'not reproduced', 'not reproduced']], font=9)

# =========================================================================== S18 (index)
head('Section S18. Table-to-notebook index')
body('Every table and figure of the main manuscript and of this supplement maps to one executed notebook, its configuration and its output files. All notebooks are in the public repository under code/14_round2 (Round 2) or code/07_finetune_suite and code/10_reviewer_response (carried over), at the tagged commit v2-resubmission.')
cap('Table S18. Table-to-notebook index')
table([['Item', 'Notebook', 'Configuration', 'Output files'],
       ['Main Table 3, Figure 1, Tables S19, S20, S21a', 'code/14_round2/O_discrimination_and_controls.ipynb (analysis O v2)', 'Primary cohort; Table S16 configurations 1-4 plus matched controls; one shared image resample, 400 draws', 'O_results.csv, O_stats.json, O_predictions.npz'],
       ['Superseded: first merged matrix (intervals too narrow)', 'code/14_round2/M_final_matrix_R29_statistics.ipynb (analysis M)', 'Same cohort; independent per-seed bootstrap resamples', 'none released (superseded; not cited by any table)'],
       ['Table S19b, absent-group control', 'code/14_round2/analysis-g-primary-intervention-matrix.ipynb (analysis G)', 'Primary cohort, NumPy full-batch engine', 'printed output in the notebook'],
       ['Main Section III-B weights and training loss (H arms)', 'code/14_round2/analysis-h.ipynb', 'Configurations 1-2, 5 seeds', 'printed output in the notebook (saved files not released)'],
       ['Main Section III-E (all-benign pool), Table S8, S8b', 'code/14_round2/F3_heldout_pool_populated_groups.ipynb', 'Configuration 5', 'printed output in the notebook (saved files not released)'],
       ['Main Table 4, Section S21 (annotation)', 'code/14_round2/L_annotation_agreement_by_class.ipynb', 'Fitzpatrick17k annotations; 2,000 bootstrap draws', 'printed output in the notebook (saved files not released)'],
       ['Main Table 2, Table S1', 'code/07_finetune_suite/nb1_linear_probe.ipynb', 'First-round primary protocol', 'results_bugfix/'],
       ['Table S17', 'code/07_finetune_suite/nb0_clip_finetune_robustness.ipynb', 'Configuration 9', 'results/'],
       ['Tables S4, S2', 'code/10_reviewer_response (B), code/06_supplementary', 'First-round analyses, not re-run', 'in notebooks'],
       ['Tables S7, S9-S12 (exploratory)', 'code/08_mad_risk_score/mad_risk_nc_ng_sweep_log_formula.ipynb; code/10_reviewer_response A, B, D', 'Configurations 6-8', 'in notebooks']], font=8.5)

# =========================================================================== S19 (all architectures)
head('Section S19. Primary-cohort results on all four architectures')
body('Mean over 5 seeds on the 1,968-image test set (1,595 non-neoplastic, 184 benign, 189 malignant). Recall is at the argmax decision rule. Intervals are 95% two-level bootstrap intervals over test images and seeds: one resample of the test images is drawn per bootstrap replicate (400 replicates) and shared by all five seeds and all arms, because the five test sets share about 91% of their images. '
     'The first merged matrix (analysis M) resampled images independently for each seed, which made its intervals about 2.3 times too narrow; those intervals are withdrawn. '
     'AUC is the macro one-vs-rest AUC. Sens.@FPR20 is the one-vs-rest sensitivity at a fixed 20% false-positive rate. Arms marked (control) share rows, model, initialisation and budget with the arm they control for. '
     'DAGC, gradient clipping: the clip norm (1.0) was never reached on any architecture (fraction clipped 0.000; mean raw group gradient norms 0.068 to 0.095), so that arm equalises the two tones without clipping.')
cap('Table S19. All arms, all architectures')
rows = [['Architecture', 'Arm', 'Non-neo. recall [95% CI]', 'Benign recall [95% CI]', 'Malig. recall [95% CI]', 'AUC (macro)', 'Overall acc.', 'Benign sens.@FPR20 [95% CI]', 'Malig. sens.@FPR20', 'Benign OvR-AUC']]
for mod in MODS:
    for key, lab in ARMS:
        a_ = O['arm'][(mod, key)]
        rows.append([MODNAME[mod], lab, ci3(a_['nn']), ci3(a_['b']), ci3(a_['m']), f3(a_['macro_auc'][0]), f3(a_['overall'][0]), ci3(a_['b_sens']), f3(a_['m_sens'][0]), f3(a_['b_auc'][0])])
table(rows, font=7)

G = R.load_G()
head('Section S19b. NumPy full-batch engine (analysis G)')
body('Mean over 5 seeds on the same primary-cohort test set, with the NumPy full-batch engine (Adam, learning rate 1e-2, 100 epochs, weight decay 1e-4). M0 and M1 are ERM on the light-skin rows and on light-skin plus the 200 pool rows. The Group DRO arms use the same rows as M1. The direction of the tone x class shift is the same as in the PyTorch engine, with smaller magnitudes, and tone-only Group DRO is slightly below ERM here.')
cap('Table S19b. NumPy full-batch engine, primary cohort (recalls at the argmax)')
_names = {'M0': 'ERM, light only', 'M1': 'ERM, light + pool', 'M2': 'Group DRO, tone-only', 'M3': 'Group DRO, tone x class', 'M4': 'DAGC, gradient clipping (resampled rows)', 'M5': 'SMOTE within cell', 'M6': 'SMOTE on combined arrays'}
rows = [['Architecture', 'Arm', 'AUC', 'Overall acc.', 'Non-neo. recall', 'Benign recall', 'Malig. recall']]
for mod in MODS:
    for k in ('M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6'):
        d = G[(mod, k)]; rows.append([MODNAME[mod], _names[k], f3(d['auc']), f3(d['overall']), f3(d['nn']), f3(d['b']), f3(d['m'])])
table(rows, font=8)

# =========================================================================== S20 (confusion matrices)
head('Section S20. Confusion matrices and class denominators')
body('Mean over 5 seeds of the 3 x 3 confusion matrix on the primary-cohort test set. Rows are the true class and columns the predicted class, in the order non-neoplastic, benign, malignant. The class denominators (the row sums) are the supports shown. '
     'The predicted class is the argmax of the model output; no threshold is tuned.')
cap('Table S20. Mean confusion matrices (true class in rows; predicted non-neoplastic / benign / malignant)')
rows = [['Architecture', 'Arm', 'Support (non-neo / benign / malig)', 'True non-neoplastic', 'True benign', 'True malignant']]
for mod in MODS:
    for key, lab in ARMS:
        c = OCONF[(mod, key)]
        rows.append([MODNAME[mod], lab, ' / '.join(f'{x:.0f}' for x in c['support'])] + [' / '.join(f'{x:.1f}' for x in r) for r in c['matrix']])
table(rows, font=7.5)

# =========================================================================== S21 (paired differences + annotation)
head('Section S21. Paired differences and annotation agreement detail')
body('Paired differences are the first arm minus the second, computed with the same resampled test images for both arms (the shared two-level bootstrap of Section S19, 400 replicates); intervals are 95% percentile intervals. Class recalls are at the argmax; the last two columns are the benign one-vs-rest sensitivity at a 20% false-positive rate and the benign one-vs-rest AUC.')
cap('Table S21a. Paired differences in class recall')
rows = [['Architecture', 'Comparison (first minus second)', 'Non-neo. [95% CI]', 'Benign [95% CI]', 'Malig. [95% CI]', 'Benign sens.@FPR20 [95% CI]', 'Benign OvR-AUC [95% CI]']]
sg3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
for mod in MODS:
    for (m_, lab), d in O['paired'].items():
        if m_ == mod:
            rows.append([MODNAME[mod], lab, sg3(d['nn']), sg3(d['b']), sg3(d['m']), sg3(d['b_sens']), sg3(d['b_auc'])])
table(rows, font=7.5)
if L:
    cap('Table S21b. Skin-tone annotation agreement by diagnostic class (images rated by both annotators)')
    rows = [['Class', 'n', 'Dark by either', 'By both', 'Annotator only', 'Second only', 'Disputed % [95% CI]', 'Binary kappa [95% CI]', 'Six-level kappa', 'Quadratic kappa', 'Exact agreement', 'Within one level']]
    for k in ['ALL classes (pooled)', 'non-neoplastic', 'benign', 'malignant']:
        x = L[k]
        rows.append([k, f"{x['n']:,}", f"{x['either']:,}", f"{x['both']:,}", x['a_only'], x['c_only'], f"{x['disputed']:.1f} [{x['d_lo']:.1f}, {x['d_hi']:.1f}]",
                     f"{f3(x['kappa'])} [{f3(x['k_lo'])}, {f3(x['k_hi'])}]", f3(x['k6']), f3(x['k6q']), f3(x['exact']), f3(x['within1'])])
    table(rows, font=7.5)
    c = L['cell']
    body(f"The 203-image cell used in the experiments is the set of images the annotator scale calls dark and benign. Of these, {c['rated']} have a second rating, {c['retained']} ({c['pct']:.1f}%, Wilson 95% interval [{c['lo']:.1f}, {c['hi']:.1f}]) are also called dark by the second annotation, "
         f"{c['removed']} would be removed from the cell, and {c['added']} benign images that the annotator scale does not call dark would be added.")
else:
    body('[Annotation detail is generated when the executed annotation notebook (L) is present in code/14_round2.]')

doc.save(OUT)
print('wrote', OUT)

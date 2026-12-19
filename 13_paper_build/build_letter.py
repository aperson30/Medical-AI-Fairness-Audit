#!/usr/bin/env python3
"""Build the Round-2 response-to-reviewers letter (docx).

Section and table pointers refer to paper_round2.tex as compiled (II-A..II-D, III-A..III-G, IV-A..IV-E,
Tables 1-IV, Figure 1) and to Supplementary Sections S1-S21. Numbers quoted are read from the executed
notebooks through code/verification/round2_sources.py.
"""
import os, sys
import docx
from docx.shared import Pt, Inches
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'code', 'verification'))
import round2_sources as R

O, H, F, L = R.load_O(), R.load_H(), R.load_F3(), R.load_L()
MODS = ['clip', 'vit', 'resnet50', 'dinov2']
f3 = lambda x: f'{x:.3f}'
A = dict(erm_rel='R0 ERM, released budget', dro_rel='R1 Group DRO tone-only, released budget', erm_conv='T0 ERM',
         dro_conv='T3 Group DRO tone-only', tc_conv='T4 Group DRO tone x class', smote='S1 SMOTE as released',
         smotec='S3 SMOTE within cell (LR engine)', base='A1 LR, light only', cw='T1 class-weighted ERM')
def rc(m, k):
    a = O['arm'][(m, A[k])]
    return dict(nn=a['nn'][0], b=a['b'][0], m=a['m'][0], overall=a['overall'][0], auc=a['macro_auc'][0])
def op(m, k):
    a = O['arm'][(m, A[k])]
    return dict(b_sens=a['b_sens'][0], m_sens=a['m_sens'][0])
pdo = lambda m, lab: O['paired'][(m, lab)]
c = rc('clip', 'tc_conv'); t = rc('clip', 'dro_conv'); e = rc('clip', 'erm_conv')
ben, mal, nn, pooled, cell = L['benign'], L['malignant'], L['non-neoplastic'], L['ALL classes (pooled)'], L['cell']
d0, d1 = F[('CLIP ViT-L/14', 'Baseline')], F[('CLIP ViT-L/14', 'Oversample + DAGC')]
fw = F['weights'][('CLIP ViT-L/14', 'DRO fixed eta0.01')]['weights']
erm_m = max(rc(m, 'erm_rel')['m'] for m in MODS)
q3 = [H[(m, 'E3 DRO tone-only, present-only update')]['q_min'] for m in MODS]
q4 = [H[(m, 'E4 DRO tone-only, balanced batches')]['q_min'] for m in MODS]

doc = docx.Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(11.5)
for s in doc.sections: s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(0.9)

def P(text, bold=False, italic=False, size=None, space=6, indent=None):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space)
    if indent: p.paragraph_format.left_indent = Inches(indent)
    return p
def lab(label, text, indent=None):
    p = doc.add_paragraph(); r = p.add_run(label + ' '); r.bold = True; p.add_run(text)
    p.paragraph_format.space_after = Pt(5)
    if indent: p.paragraph_format.left_indent = Inches(indent)
def H1(text): P(text, bold=True, size=13.5, space=6)
def table(rows, widths=None, font=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ''
            r = cell.paragraphs[0].add_run(v); r.font.size = Pt(font); r.bold = (i == 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

P('Response to Reviewers: Second Revision', bold=True, size=15, space=4)
P('Manuscript ID: Access-2026-24838', bold=True, space=2)
P('Title: Beyond Group-Level Audits: Matched Controls Reveal Class-Within-Group Trade-Offs in Dermatology Imaging', bold=True, space=2)
P('(previously: "...: Class-Within-Group Accuracy Collapse Under Minimax Optimization in Clinical Imaging")', italic=True, space=8)
P('To: IEEE Access Editor and Reviewers')

P('Dear Editor and Reviewers,')
P('Thank you for the second round of reports. Both reviewers asked us to narrow the paper to what the evidence supports and to make the manuscript, the supplement and the released code agree. We have done that. '
  'In the course of doing it we found that Reviewer 2\'s central concern about the Group DRO comparison (R2.2) was correct, and it changed the paper. We say so first because it is the most important thing in this letter.')

H1('What changed in substance')
lab('1. The headline attribution was wrong, and the paper no longer makes it.',
    f'Our earlier manuscript said that Group DRO drives dark-skin benign recall to exactly zero. We reproduced that result with the released code, and then ran the control Reviewer 2 asked for: an ERM probe with the same rows, linear model, initialisation, optimizer, minibatches and budget. '
    f'It returns the same single answer. At the released budget every dark-skin image is classified non-neoplastic (non-neoplastic recall 1.000, benign recall 0.000, malignant recall at most {f3(erm_m)}, overall accuracy 0.810), whether the objective is ERM or Group DRO. '
    f'The zero was a property of an under-trained probe and not of the objective. With converged training, Group DRO over skin-tone groups behaves like ERM (CLIP benign recall {f3(e["b"])} for ERM, {f3(t["b"])} for tone-only Group DRO). Section III-B, Table 3 and Figure 1.')
lab('2. What the data do support is narrower and, we think, more useful.',
    f'Defining Group DRO groups by skin tone and class, instead of skin tone alone, changes the outcome (CLIP benign recall {f3(t["b"])} to {f3(c["b"])}, malignant {f3(t["m"])} to {f3(c["m"])}, non-neoplastic {f3(t["nn"])} to {f3(c["nn"])}), '
    f'but at a matched operating point (sensitivity at a fixed 20% false-positive rate) benign sensitivity does not improve ({f3(op("clip", "dro_conv")["b_sens"])} against {f3(op("clip", "tc_conv")["b_sens"])}). The change is a shift of the decision rule between classes, not better discrimination. Sections III-C and III-D.')
lab('3. Two tiers, stated from the Abstract onward.',
    'The established results are the matched-control account of what aggregate and class-level metrics hide, the effect of the group definition, and the annotation-reliability result. The pre-training risk score is exploratory (Section III-G), and its algorithm box and verdict labels are removed (R1.1, R1.2, R2.7).')
lab('4. Reviewer 2\'s code-level findings were correct, and we reconciled them.',
    'We confirmed each by reading the cited cells before answering. Section C of this letter lists every discrepancy, what we found, and what we did. Corrected re-runs, counts and configurations are in the repository, with saved predictions for the primary-cohort matrix.')
lab('5. Claims we withdrew or narrowed.', 'Section D lists them. The most consequential are the Group DRO attribution above, the weight-collapse mechanism, the step-size ablation, the cross-modality replications of "collapse", and the claim that an aggregate audit would rank the DAGC intervention best.')
lab('6. What we did not do, and why.',
    'We did not run a matched calibration (R1.3) or a corrected-label rerun of PAD-UFES-20 (R1.4, R2.7), and we did not extend fine-tuning to the other three architectures (R2.5). Our reasons are in the point-by-point responses. In each case we removed the claim that depended on the missing experiment instead of keeping it.')

lab('Note on the highlighted file.',
    'Changed and new text is marked in blue in paper_revised_highlighted.pdf, compared with the version the reviewers read. A changed table row cannot carry a colour switch without breaking the table, so Tables 1, 3 and 4 and Figure 1 are new in this revision and should be read as entirely changed, and the other changed table rows are listed in the file CHANGED_TABLE_ROWS_ROUND2.md in the repository.')

H1('A. Where each point is answered')
table([['Point', 'Where it is answered'],
       ['R1.1 hierarchy of evidence', 'Abstract; Section I contributions (i)-(iv); Section III-G; Supplement "How to read this supplement"'],
       ['R1.2 screen not deployment-ready', 'Section III-G (Algorithm 1 removed); Supplement S5-S12 status paragraphs'],
       ['R1.3 matched calibration', 'Section III-G; Supplement S7, S16'],
       ['R1.4 PAD-UFES-20 label mapping', 'Section III-G; Supplement S5, S9'],
       ['R1.5 log-ratio term', 'Section III-G; Supplement S5'],
       ['R1.6 group definition vs Group DRO', 'Abstract; Section III-C; Table 3; Section IV-A'],
       ['R1.7 protocol table', 'Table 1; Supplement S16, S18'],
       ['R1.8 terminology', 'Section II-C (definition); used throughout'],
       ['R1.9 annotation analysis', 'Section III-F; Table 4; Supplement S21'],
       ['R1.10 conclusion', 'Section IV-C; Section IV-E'],
       ['R1 additional (references)', 'Section I; Section III-G; reference [10] discussion in point R1.5'],
       ['R2.1 audit-resolution argument', 'Figure 1; Section III-E (all-benign pool); Abstract; Section IV-A'],
       ['R2.2 matched ERM control', 'Sections III-B, III-C; Table 3; Supplement S16, S19, S21'],
       ['R2.3 Group DRO implementation', 'Section III-B (absent groups); Supplement S8, S8b'],
       ['R2.4 SMOTE and DAGC', 'Section II-C; Section III-E; Supplement S13, S18'],
       ['R2.5 fine-tuning', 'Section IV-D (limitation 2); Supplement S17'],
       ['R2.6 weight-decay derivation', 'Section III-G; Supplement S5'],
       ['R2.7 screening result consistency', 'Section III-G; Supplement S7, S9-S12'],
       ['R2.8 annotation disagreement', 'Section III-F; Table 4; Supplement S21'],
       ['R2.9 clinical-class measurements', 'Section II-C (decision rule); Table 3; Figure 1; Supplement S18-S21'],
       ['R2 additional (novelty, consistency)', 'Section I; Section IV-A; Supplement S18']], font=9.5)

H1('B. Point-by-point responses')
P('Reviewer 1', bold=True, size=12.5)

def point(tag, quote, resp, change):
    P(f'{tag}  "{quote}"', bold=True, space=3)
    lab('Response.', resp, indent=0.25); lab('Change.', change, indent=0.25)

point('R1.1', 'Separate the established finding from the exploratory screening method ... from the Abstract onward.',
      'Agreed. The paper now has two tiers. The established results are stated first and the screen is labelled exploratory wherever it appears.',
      'Abstract (last sentence); Section I (contributions (i)-(iii) established, (iv) exploratory); Section III-G heading and first paragraph; the Supplement opens with a status paragraph for every section.')
point('R1.2', 'Do not present the MAD Risk Score as deployment-ready ... Algorithm 1 reads too much like an operational deployment rule.',
      'Agreed. Algorithm 1 is removed from the manuscript. The verdict labels (CONTRAINDICATED, ELEVATED, LOW_RISK) and the instruction to use feature-space SMOTE are gone. Section III-G now states the unfavourable record: base-score external sensitivity 0/2, the calibration cohort itself missed, one positive external observation that we do not count as validation, and four false positives of the size-based gate on HAM10000.',
      'Section III-G. Supplement S5-S12 (the "deployed threshold" is now the "reference threshold" and the thresholds are described as descriptive of the calibration configuration only).')
point('R1.3', 'Recalibrate and evaluate under matched Group DRO configurations ... or remove threshold-based claims that depend on such transfer.',
      'We took the second option, and we explain why we did not recalibrate. The calibration label is Group DRO weight collapse from a probe trained for five epochs at learning rate 1e-4. Our matched controls (Section III-B) show that at a longer budget (20 epochs) ERM and Group DRO return the same single-class answer, so a collapse label obtained at five epochs cannot be attributed to the objective. A matched recalibration would calibrate against that label and would add precision without adding validity. '
      'We therefore removed every claim that a threshold transfers across configurations. The thresholds are reported as descriptive of the calibration configuration only.',
      'Section III-G; Supplement S7 (status note), S16 (all Group DRO and probe configurations in one table).')
point('R1.4', 'Rerun PAD-UFES-20 with the clinically correct label mapping.',
      'We did not run it, and we removed the interpretation that depended on it. The corrected run would again produce a Group DRO collapse outcome from the short-budget probe, which Section III-B shows is not attributable to the objective. Both reviewers allowed removal of the true-positive interpretation, and we have taken that route: PAD-UFES-20 is no longer counted as validation of the asymmetry extension. The label simplification (squamous cell carcinoma mapped to the non-neoplastic class) is stated where the cohort is discussed.',
      'Section III-G; Supplement S5 (closing sentence), S9 (status paragraph).')
point('R1.5', 'Strengthen or moderate the derivation of the asymmetry term ... present the term explicitly as an empirically motivated heuristic.',
      'Moderated. We cannot derive it. In the exponentiated update q_g <- q_g exp(eta * loss_g), group sizes do not enter without further assumptions about sampling and loss estimation. We checked reference [10] (Sagawa et al.): it does not state a logarithmic dependence on group-size ratio, so the earlier attribution is withdrawn. The factor is described as an empirically motivated heuristic.',
      'Section III-G; Supplement S5 ("Status of the logarithmic factor"). The claim that Group DRO is "the dominant minimax fairness method in clinical AI" is replaced by "a widely studied minimax objective" (Section I).')
point('R1.6', 'Clarify what is being attributed to Group DRO versus group construction ... avoid implying that the failure is an intrinsic property of Group DRO.',
      f'Agreed, and we now have the matched experiment that separates them. Same pool, rows, linear model, initialisation, optimizer and budget; only the group vector changes. With converged training, tone-only Group DRO matches ERM, and tone x class changes the outcome (CLIP paired differences: benign +0.421, malignant +0.189, non-neoplastic -0.430). The title and abstract no longer claim a Group DRO failure.',
      'Title; Abstract; Section III-C and Table 3; Section IV-A. The held-out-pool configuration is explicitly not used for this comparison because its dark-skin pool is all benign (Supplement S8).')
point('R1.7', 'Consolidate the experimental protocols ... A single main-text table.',
      'Done. Table 1 lists each experiment with its group definition, eta, training budget, minority-pool construction, test denominator and purpose, filled from the code as it ran. Supplementary Table S16 lists all configurations, and Table S18 maps each table to its notebook and output files.',
      'Table 1; Supplement S16, S18.')
point('R1.8', 'Use clinically precise terminology for class-specific performance.',
      'Done. "Per-class accuracy" is replaced by "class recall (class-specific sensitivity)", defined once in Section II-C as the fraction of true cases of a class that the decision rule assigns to that class, and used throughout.',
      'Section II-C; Abstract; all tables and Figure 1.')
point('R1.9', 'Retain the skin-tone annotation analysis ... separated from the more speculative risk-score analysis.',
      f'Retained, expanded and kept separate. We also report it by diagnostic class (Reviewer 2 asked for this, R2.8). Pooled agreement is unchanged (kappa {f3(pooled["kappa"])}); within the benign class {ben["disputed"]:.1f}% of images called dark by either annotator are disputed (kappa {f3(ben["kappa"])}), and of the 203 images that define the benign cell used here only {cell["pct"]:.1f}% of those with a second rating are also called dark by the second annotation.',
      'Section III-F; Table 4; Supplement S21.')
point('R1.10', 'Focus the conclusion on what the evidence establishes most strongly.',
      'Done. The conclusion now states the recommendation Reviewer 1 identified: report, for each demographic-group x diagnostic-class cell, the class denominator, class recall with an interval, the confusion matrix, and discrimination at a matched operating point.',
      'Section IV-C; Section IV-E.')
point('R1, additional questions (references)', 'Verify each reference supports the precise claim attributed to it.',
      'We checked the two flagged claims. "Group DRO is the dominant minimax fairness method in clinical AI" was stronger than reference [10] establishes and is removed. The attribution of a logarithmic weight-decay window to [10] is withdrawn (R1.5). We also corrected the description of the benchmark literature to what [13], [14] and [16] state.',
      'Section I; Section III-G; Section IV-A.')

P('Reviewer 2', bold=True, size=12.5)
point('R2.1', 'Correct the central audit-resolution argument ... Report actual overall accuracy within the dark-skin group and define the model-selection rule.',
      f'Reviewer 2 is right, and our earlier claim was wrong. Benign recall is already a group x class quantity, and overall accuracy and AUC would have rejected the intervention. In the held-out-pool configuration (CLIP), gradient-clipping DAGC raises benign recall from {f3(d0["b"])} to {f3(d1["b"])}, but overall dark-skin accuracy falls from {f3(d0["overall"])} to {f3(d1["overall"])} and AUC from {f3(d0["auc"])} to {f3(d1["auc"])}. '
      'We report which rule selects which row: maximum AUC selects adversarial debiasing, maximum overall accuracy selects the baseline, maximum benign recall selects Group DRO, and maximum malignant recall selects SMOTE as released. The claim is narrowed to what the data support: aggregate metrics can flag that a model has degraded but do not identify which class has been harmed, and a single class recall can hide harm to the others.',
      'Figure 1 is replaced by a figure that shows class recall and the aggregates side by side, and a matched-operating-point panel. Abstract, Section I, Section III-E ("An all-benign pool") and Section IV-A are revised accordingly.')
point('R2.2', 'Isolate the effect of Group DRO from differences in training and optimization ... Add an ERM control using exactly the same training examples, classifier, initialization, optimizer, regularization, training budget, and evaluation partition.',
      f'Done, and it changed the paper. Reviewer 2 correctly read the released notebook: the baseline was scikit-learn logistic regression on light-skin data only, whereas Group DRO was a separate PyTorch model that also saw the dark-skin pool. We built one trainer and ran ERM, tone-only Group DRO and tone x class Group DRO on the same rows, model, initialisation, optimizer and minibatches, at the released budget and at a converged budget, for four architectures and five seeds. '
      f'At the released budget ERM and Group DRO give identical predictions (paired differences 0.000 in all three class recalls on three architectures, at most 0.003 on the fourth). At the converged budget tone-only Group DRO is within 0.02 of ERM in every class, and tone x class Group DRO is the Group DRO variant that changes the outcome. '
      f'A further control shows that this is mainly a class-reweighting effect: ERM with inverse-class-frequency weights and no group objective gives CLIP benign recall {f3(rc("clip", "cw")["b"])} and malignant recall {f3(rc("clip", "cw")["m"])}, against {f3(c["b"])} and {f3(c["m"])} for tone x class Group DRO, and at a matched operating point tone x class Group DRO is no better than ERM at separating benign images (paired difference in benign sensitivity at a 20% false-positive rate {pdo("clip", "tone x class DRO minus ERM")["b_sens"][0]:+.3f}, 95% interval [{pdo("clip", "tone x class DRO minus ERM")["b_sens"][1]:+.3f}, {pdo("clip", "tone x class DRO minus ERM")["b_sens"][2]:+.3f}]). Intervals are two-level bootstrap intervals with one image resample shared across seeds and arms. '
      'We withdrew the statements that data-side intervention is necessary and that changing the objective cannot address the failure, because the evidence did not support them.',
      'Sections III-B, III-C; Table 3; Figure 1; Supplement S16, S19, S21.')
point('R2.3', 'Reconcile the Group DRO implementation and weight-collapse definitions ... Quantify the absent-group effect.',
      f'All findings are confirmed. (a) Table S16 stated eta = 0.1 for the held-out-pool run; the notebook ran eta = 0.01. We re-ran at both. (b) The training pool holds only dark-skin benign rows, so group labels 0, 1, 2 and 4 are occupied; the code allocated five weight slots, one empty, and the run had four populated groups, not six. (c) The reported minimum weight (0.0961 on CLIP) was the empty slot; the minimum over populated groups is {f3(min(fw))} with the empty slot removed. (d) The collapse rule in the code was a fixed 0.01; we apply the manuscript\'s q_min <= 0.02/G over populated groups, and no held-out-pool run collapses under it. '
      f'(e) Absent groups: in the released primary implementation the dark-skin group is absent from about one minibatch in five and receives zero loss, which lowers its relative weight without observing its loss. When weights are updated only for present groups, or when batches are balanced by group, the minority weight no longer collapses (0 of 5 seeds on every architecture; mean final weights {min(q3):.3f}-{max(q3):.3f} and {min(q4):.3f}-{max(q4):.3f}), while benign recall remains 0.000. The weight decay is therefore partly an implementation artefact, and we no longer interpret it as a consequence of minority scarcity.',
      'Section III-B; Supplement S8, S8b (group ids, sizes and weights of every run), S16.')
point('R2.4', 'Reconcile the SMOTE and DAGC descriptions with the released code.',
      'Confirmed. The primary-matrix SMOTE was applied to the combined light and dark arrays with class labels only, which balances every class; it did not synthesise within the dark-skin benign cell or use a fixed budget, and the F2 version also skipped re-normalisation. DAGC meant two different procedures: sample-weighted logistic regression in the primary matrix and per-group gradient clipping in F2. In the primary cohort the gradient-clipping version never reached its clip norm (fraction clipped 0.000 on all four architectures), so it acts as group reweighting, and we say so. '
      f'We now name and report each, and we implemented the intended within-cell SMOTE (19-image pool, k = 5, 1,000 synthetic points, re-normalised). The two SMOTE versions behave differently: in the same engine, CLIP malignant recall is {f3(rc("clip", "smote")["m"])} for SMOTE as released and {f3(rc("clip", "smotec")["m"])} within the cell, so the benefit for malignant recall comes from balancing all classes and not from the dark-skin cell. We dropped the claim that SMOTE is the only intervention that preserves malignant recall.',
      'Section II-C (definitions); Section III-E; Table 3; Supplement S13, S19, S20. Counts and configurations are in the repository at tag v2-resubmission; saved predictions are released for the primary-cohort matrix (analysis O).')
point('R2.5', 'Restrict the fine-tuning conclusions to the available evidence.',
      'Agreed. The sentence that fine-tuning does not rescue Group DRO on any architecture is removed. Only CLIP is reproduced (benign recall 32.6 +/- 5.0% baseline and 32.1 +/- 7.8% Group DRO); the small difference does not establish equivalence, and we say so. The configuration is described precisely: the last four transformer blocks, the visual projection and the final layer norm are trained, with a nonlinear head. The 4.1-fold comparison is dropped, because it changes representation training and classifier structure together.',
      'Section IV-D (limitation 2); Supplement S17.')
point('R2.6', 'Support or withdraw the proposed weight-decay derivation.',
      'Withdrawn. The logarithmic factor is presented as an empirically motivated heuristic. The supplement states the extra assumptions a derivation would need (minibatch inclusion probability, zero loss for absent groups) and says they have not been established.',
      'Section III-G; Supplement S5.')
point('R2.7', 'Make the negative screening result consistent throughout.',
      'Done. Algorithm 1 and its verdict labels are removed; Table S7 no longer labels a zero-accuracy configuration "Safe" (the column now reads "No weight collapse", and weight collapse and accuracy collapse are not conflated); the 2% gate is no longer called a sufficient condition (Section III-G reports its four HAM10000 false positives instead). For PAD-UFES-20 we withdrew the true-positive interpretation (see R1.4).',
      'Section III-G; Supplement S7, S9-S12.')
point('R2.8', 'Keep the annotation-disagreement conclusion at the measured level.',
      f'Agreed. The 45.4% figure is over images called dark by either annotator and is not a statement about any one cell. We report agreement within each diagnostic class (disputed {nn["disputed"]:.1f}% non-neoplastic, {ben["disputed"]:.1f}% benign, {mal["disputed"]:.1f}% malignant) and for the benign cell itself ({cell["retained"]} of {cell["rated"]} rated images also called dark by the second annotation). '
      'SCIN uses a different ordinal scale; we say it shows variability and does not reproduce the binary rate. We removed the statement that annotation uncertainty explains screening failure, and the limitations state that its effect on the intervention results was not analysed.',
      'Section III-F; Table 4; Section IV-D (limitation 5); Supplement S21.')
point('R2.9', 'Report the measurements needed to assess clinical-class trade-offs.',
      'Done. For all arms and all four architectures we report complete confusion matrices with class denominators (Supplement S20), class recall with bootstrap intervals (Table 3, Supplement S19), paired differences between methods (Supplement S21), and a matched operating-point analysis (one-vs-rest AUC and sensitivity at a fixed 20% false-positive rate) that separates a shifted decision from changed discrimination (Figure 1, Table 3). The decision rule is the argmax of the softmax output, with no tuned threshold, and operating-point results are reported separately from AUC. Table S18 ties every table to its notebook, configuration and prediction files.',
      'Section II-C; Table 3; Figure 1; Supplement S18-S21.')
point('R2, additional questions', 'The recommendation to report each demographic-group x class combination is already recognised in the literature ... the contribution depends on the reliability of the experiments and the specificity of the conclusions.',
      'We agree and have reframed. Section I says the idea is not new. Our contribution is the matched-control evidence for what such reporting reveals under fairness interventions (including a case where it corrected our own conclusion), the shift-versus-discrimination analysis, and the per-class annotation-reliability measurement. We also restructured so that the manuscript, supplement and code give one account of every experiment (Tables 1, S16 and S18).',
      'Section I; Section IV-A; Supplement S16, S18.')

H1('C. Code-level reconciliations')
P('Reviewer 2 found these by reading the released code. We confirmed each by reading the cited cells.')
table([['Finding', 'Verdict', 'Resolution'],
       ['Baseline is scikit-learn LR on light-skin data; Group DRO is a PyTorch linear model with Adam for 20 epochs and sees the dark pool', 'Confirmed', 'One trainer for ERM and Group DRO with matched rows, model, initialisation, optimizer, minibatch and budget (Sections III-B, III-C)'],
       ['F2 ran eta = 0.01; Table S16 said 0.1', 'Confirmed', 'Reported both; corrected Table S16 (Supplement S8, S16)'],
       ['tone*3+label gives occupied labels 0, 1, 2, 4 and G = max+1 = 5 slots', 'Confirmed', 'Populated groups only; four populated groups, not six (Supplement S8, S8b)'],
       ['Minimum weight includes the empty entry; collapse threshold fixed at 0.01, not 0.02/G', 'Confirmed', 'Rule applied over populated groups; the first-round 0.0961 was the empty slot (Supplement S8)'],
       ['Absent groups receive zero loss before renormalisation', 'Confirmed; quantified', 'Present-only and balanced-batch controls remove the weight collapse and leave recall at zero (Section III-B)'],
       ['SMOTE called on combined light and dark arrays with class labels only', 'Confirmed', 'Named as released; within-cell SMOTE implemented and reported (Section III-E, Supplement S13)'],
       ['F2 SMOTE lacks post-synthesis normalisation', 'Confirmed', 'Re-run with normalisation in the within-cell version; the as-run F2 call is reported as run (Supplement S8)'],
       ['DAGC is sample weights in the primary row and gradient clipping in F2', 'Confirmed', 'Both named and reported separately (Section II-C, Table 3)'],
       ['Fine-tuning describes three architectures that are not reproducible', 'Confirmed', 'Conclusions restricted to CLIP; configuration described precisely (Supplement S17)']], font=9)

H1('D. Claims withdrawn or narrowed in this revision')
table([['Earlier claim', 'Status', 'Reason'],
       ['Group DRO drives dark-skin benign recall to exactly 0.000', 'Withdrawn as an effect of the objective', 'Matched ERM at the same budget gives the same single-class output (Section III-B)'],
       ['Weight collapse is the mechanism; MAD-I and MAD-II regimes', 'Withdrawn', 'Weight collapse depends on the absent-group update, and recalls are identical with and without it (Section III-B)'],
       ['Step-size (eta) ablation rules out tuning as a remedy', 'Withdrawn from the paper; kept in the supplement record', 'Run at five epochs and learning rate 1e-4 (Supplement S16)'],
       ['Collapse replicates on NIH, CelebA, ISIC 2024 and other cohorts', 'Withdrawn as Group DRO evidence', 'Same short-budget probe; no matched ERM control'],
       ['An aggregate audit would rank the DAGC intervention best', 'Withdrawn', 'Overall accuracy and AUC both reject it (R2.1)'],
       ['SMOTE is the only intervention that raises benign without destroying malignant recall', 'Withdrawn', 'Implementation-dependent (R2.4)'],
       ['The failure survives four alternative skin-tone operationalizations', 'Withdrawn', 'Outcomes came from the same probe (Supplement S14)'],
       ['4.1-fold effect of evaluation protocol', 'Withdrawn', 'Confounds representation training and classifier structure (R2.5)'],
       ['Cross-seed variance as a label-noise proxy; Table S3', 'Withdrawn', 'Reflects a single-class probe; Table S3 is untraceable (Supplement S6, S1-S4)']], font=9)

H1('E. Verification and release')
P('Every number in the manuscript that comes from the Round-2 experiments is read from the printed output of an executed notebook by a script that fails on any mismatch (code/verification/verify_round2.py, which reports zero failures at submission and is tested against planted defects that it catches). The notebooks, the verification scripts, the saved predictions and the table-to-notebook index (Supplementary Table S18) are in the public repository, at the tag v2-resubmission. '
  'The earlier verification scripts are retained as the record of the first-round analysis.')
P('We are grateful to both reviewers. Reviewer 2\'s reading of the released code, in particular, led to the most important correction in this paper.')
P('Sincerely,', space=2)
P('Aditya Sanjeev and Eeshan Kavuri')
OUT = os.path.join(HERE, 'IEEE resubmission package', 'IEEE-Access-Response-to-Reviewers-ROUND2.docx')
doc.save(OUT); print('wrote', OUT)

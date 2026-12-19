# Medical AI Fairness Audit: Code Release

Code for the paper

> **The Class a Fairness Audit Cannot See: Class-Within-Group Performance Under Fairness
> Interventions in Clinical Imaging**
> Aditya Sanjeev, Eeshan Kavuri. IEEE Access, submission Access-2026-24838 (second revision, 2026).

Tagged release for this revision: `v2-resubmission`.

## What the paper claims (and what it no longer claims)

Everything quoted here is read from an executed notebook in `14_round2/`.

1. **A matched-control account of what aggregate and class-level metrics hide.** In the training
   configuration of the first-round code (Adam, learning rate 1e-4, 20 epochs, minibatch 64) a
   linear probe answered "non-neoplastic" for every dark-skin image under both Group DRO **and**
   plain ERM (overall accuracy 0.810, benign and malignant recall 0.000). The zero is a property
   of an under-trained probe, not of the objective.
2. **Group definition changes the outcome, and the change is a shift of the decision rule.**
   After convergence, Group DRO over skin-tone groups behaves like ERM; Group DRO over skin tone
   × class raises benign and malignant recall and lowers non-neoplastic recall. At a matched
   operating point (sensitivity at a fixed 20% false-positive rate) discrimination does not improve.
3. **Skin-tone annotation is least reliable inside the benign cell.** Two annotations of the same
   images are disputed for 58.1% of benign images called dark by either annotator (kappa 0.551).
4. **Exploratory only:** the MAD Risk Score (Minimax Accuracy Decoupling). Not validated, and its
   outcome label (weight collapse from a short-budget probe) is not attributable to the objective.

**Withdrawn in this revision:** that Group DRO drives the cell to exactly zero; the weight-collapse
mechanism and the MAD-I/MAD-II regimes; the step-size ablation as a remedy test; the
cross-modality "collapse" replications; that an aggregate audit would rank gradient-clipping DAGC
best (overall accuracy and AUC both reject it); that SMOTE is the only intervention that keeps
malignant recall (it is implementation-dependent); the four-operationalization robustness claim;
the 4.1-fold fine-tuning effect; Table S3. Details: manuscript Section IV-B and the response letter.

## Table-to-notebook index (mirrors Supplementary Table S18)

| Item in the paper | Notebook | Output files |
|---|---|---|
| Table 3, Figure 1, Tables S19, S20, S21a | `14_round2/O_discrimination_and_controls.ipynb` (analysis O v2: one image resample shared across seeds and arms) | `O_results.csv`, `O_stats.json`, `O_predictions.npz` |
| Section III-B weights, training loss (H arms) | `14_round2/analysis-h.ipynb` | printed output in the notebook (saved files not released) |
| Section III-E all-benign pool; Tables S8, S8b | `14_round2/F3_heldout_pool_populated_groups.ipynb` | printed output in the notebook (saved files not released) |
| Table 4; Table S21b | `14_round2/L_annotation_agreement_by_class.ipynb` | printed output in the notebook (saved files not released) |
| NumPy full-batch engine (Table S19b), absent-group control, released-code replication | `14_round2/analysis-g-primary-intervention-matrix.ipynb` | printed output in the notebook |
| Superseded first merged matrix (analysis M; its bootstrap intervals were about 2.3 times too narrow and are withdrawn) | `14_round2/M_final_matrix_R29_statistics.ipynb` | none released; no table cites it |
| Budget sensitivity (analysis N) | `14_round2/N_budget_sensitivity.ipynb` | not run; no table cites it |
| Table 2, Table S1 (first round) | `07_finetune_suite/nb1_linear_probe.ipynb` | `results_bugfix/` |
| Table S17 (CLIP fine-tuning) | `07_finetune_suite/nb0_clip_finetune_robustness.ipynb` | `results/` |
| Exploratory screen, Sections S5-S12 | `08_mad_risk_score/`, `10_reviewer_response/` A, B, D | in notebooks |

Each `14_round2` notebook also has a `.py` source (cells marked `#### CELL n`) with the design written
in its header, and recorded outputs are never hand-edited. The notebooks were run on Kaggle (T4);
the prediction files named above are written into each notebook's working directory and are copied into `14_round2/` for the release.

## Verification

`verification/verify_round2.py` re-derives every Round-2 number in the manuscript from the printed
output of the executed notebooks (parsed by `verification/round2_sources.py`) and fails on any mismatch.
It also checks that every three-decimal number in the paper appears in some notebook output, that
references resolve, and that retired phrases are absent. `--selftest` plants defects and proves they
are caught. `--docx=FILE` applies the number-provenance check to the letter or the supplement.

```bash
cd verification
python3 verify_round2.py ../13_paper_build/paper_submission.tex
python3 verify_round2.py --selftest ../13_paper_build/paper_submission.tex
```

`verify.py` and `audit.py` are the first-round harness, retained as the record of that analysis.

## Repository layout

| Folder | Status |
|---|---|
| `14_round2/` | **Current.** Notebooks behind every number in this revision |
| `13_paper_build/` | Current manuscript source, figure and build scripts (`round1/` holds the first-round files) |
| `verification/` | Current (`verify_round2.py`) and first-round (`verify.py`, `audit.py`) harness |
| `07_finetune_suite/` | `nb1`, `nb0` current (Tables 2, S1, S17); `nb2`-`nb5c` first-round, **superseded** (short-budget Group DRO) |
| `10_reviewer_response/` | First-round analyses; the corrected F2 is `14_round2/F3...`; J and K were not run and are superseded by `14_round2` |
| `08_mad_risk_score/`, `05_mechanistic/` | Exploratory screen record. Outcome labels come from probes trained for 5 epochs at learning rate 1e-4. **Do not read as evidence of a Group DRO effect** |
| `01_baselines/`, `02_experiments/`, `03_full_pipeline/`, `04_intersectional/`, `06_supplementary/`, `09_smote_recovery/`, `11_superseded/`, `12_exploratory_not_in_paper/`, `utils/` | First-round material kept as a record; not used by the revised claims except where the index above says so |

Superseded values you will meet in recorded outputs: ISIC 2019 appears with a majority-to-minority
ratio of 107.3 and scores 0.137 / 0.120 (superseded; correct values MAD_base 0.026, MAD_W 0.044).
Notebook D contains a disclosed failed control in its EXP 3 cell (49.6% where 0.000% was expected).

## Setup

The notebooks are Kaggle notebooks (single T4, internet on). Attach the Fitzpatrick17k dataset
(`asosenge/fitzpatrick17k` or the equivalent mirror); features are cached to `featcache/` and reused.

```bash
pip install torch torchvision transformers scikit-learn pandas numpy Pillow imbalanced-learn scipy
```

Datasets: [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) (primary); NIH ChestX-ray14,
ISIC 2019, ISIC 2024 SLICE-3D, DDI, PH2, PAD-UFES-20, SCIN, HAM10000 and CelebA only in the exploratory record.

## Citation

```bibtex
@article{SanjeevKavuri2026,
  title   = {The Class a Fairness Audit Cannot See: Class-Within-Group Performance Under Fairness Interventions in Clinical Imaging},
  author  = {Sanjeev, Aditya and Kavuri, Eeshan},
  year    = {2026},
  journal = {IEEE Access (under review)}
}
```

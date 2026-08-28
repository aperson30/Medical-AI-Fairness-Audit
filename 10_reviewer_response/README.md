# Reviewer-response analyses (Access-2026-24838)

All five analyses are committed **with their outputs intact**. Nothing here needs
re-running to check a number in the manuscript.

| file | covers | manuscript sections |
|---|---|---|
| `A_threshold_robustness_bootstrap_dca.ipynb` | numerator ablation, independent threshold selection, decision curves | II-G, III-C, S9, S11 |
| `B_validation_stability_isic_ratio.ipynb` | external-cohort outcomes, threshold comparison, ISIC-2019 ratio sensitivity | III-D, Table 2, S12 |
| `C_skintone_robustness_smote_realism.ipynb` | four skin-tone operationalizations, SMOTE realism | III-H, III-K |
| `D_resubmission_experiments_MEGA.ipynb` | ISIC-2019 re-derivation, SMOTE duplication control, colour-grouping attempt, threshold bootstrap | III-C, III-D, III-H |
| `E_ita_feasibility_and_interrater_kappa.ipynb` | ITA feasibility statistics, inter-rater agreement | III-K |

## Two things a reader should not misread

1. **`*_SOURCE_ONLY_superseded.ipynb`** are placeholders only. They were
   outputs-stripped duplicates; the executed runs now occupy the primary
   filenames above. They are not evidence that anything went unexecuted.

2. **Notebook D contains a failed control**, in the EXP 3 cell, which reports
   49.6% where the manuscript reports 0.000%. A markdown cell immediately above
   it explains why: that cell re-partitions the data (26 dark-benign into
   training, test benign cut from 203 to 50) and therefore measures a different
   quantity. No manuscript result depends on it, and it is retained rather than
   deleted because removing a negative result would be worse than releasing one.
   Section III-K states the same thing.

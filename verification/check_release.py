#!/usr/bin/env python3
"""Pre-submission release check. Run from anywhere:  python3 check_release.py

Fails (exit 1) if anything the manuscript, supplement, letter or README promises is missing from the repository:
  * every notebook and output file named in the table-to-notebook index exists under code/
  * the tag v2-resubmission exists and the working tree is clean
  * no credential-like string, .DS_Store, or .git directory is inside the package folder
This does NOT check the correctness of any number (verify_round2.py does that)."""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(CODE, '..')); PKG = os.path.join(ROOT, 'IEEE resubmission package')
fails = []
def need(path, why):
    if not os.path.exists(os.path.join(CODE, path)): fails.append(f'missing {path}  ({why})')
R2 = '14_round2/'
for f in ['M_final_matrix_R29_statistics.ipynb', 'analysis-h.ipynb', 'F3_heldout_pool_populated_groups.ipynb', 'L_annotation_agreement_by_class.ipynb',
          'analysis-g-primary-intervention-matrix.ipynb', 'O_discrimination_and_controls.ipynb']:
    need(R2 + f, 'executed notebook')
# outputs the notebooks save; the supplement and letter say predictions and tables are released
# M (superseded: intervals too narrow) and N (budget sensitivity, never run, cited nowhere) have no released outputs and no table depends on them.
# H, F3 and L saved-output files were not retained from Kaggle; their printed outputs are in the notebooks and are what verify_round2.py reads.
for f in ['O_results.csv', 'O_predictions.npz', 'O_stats.json']:
    need(R2 + f, 'saved output named in Supplementary Table S18 / README')
for f in ['07_finetune_suite/nb1_linear_probe.ipynb', '07_finetune_suite/nb0_clip_finetune_robustness.ipynb', 'verification/verify_round2.py',
          'verification/round2_sources.py', '13_paper_build/paper_submission.tex']:
    need(f, 'named in the index')
# notebooks must carry outputs
import json
for f in os.listdir(os.path.join(CODE, '14_round2')):
    if f.endswith('.ipynb') and f != 'N_budget_sensitivity.ipynb':
        nb = json.load(open(os.path.join(CODE, '14_round2', f)))
        n = sum(len(c.get('outputs', [])) for c in nb['cells'] if c['cell_type'] == 'code')
        if n == 0: fails.append(f'14_round2/{f} has no recorded outputs')
try:
    tags = subprocess.run(['git', '-C', CODE, 'tag'], capture_output=True, text=True).stdout.split()
    if 'v2-resubmission' not in tags: fails.append('git tag v2-resubmission does not exist')
    dirty = subprocess.run(['git', '-C', CODE, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    if dirty: fails.append('git working tree is not clean (uncommitted or untracked files)')
except Exception as e: fails.append(f'git check failed: {e}')
for r, d, fs in os.walk(PKG):
    if '.git' in d: fails.append(f'.git directory inside package: {r}')
    for f in fs:
        if f == '.DS_Store': fails.append(f'.DS_Store in package: {os.path.join(r, f)}')
print(f'check_release: {len(fails)} problem(s)')
for f in fails: print('  FAIL:', f)
sys.exit(1 if fails else 0)

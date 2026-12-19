# 13_paper_build

Manuscript source and build scripts for the second revision.

- `paper_submission.tex`: the submitted source (official IEEE Access class, `ACCESS_latex_template_20260513`).
- `make_figure1.py`: regenerates Figure 1 by reading the executed notebook `14_round2/M_final_matrix_R29_statistics.ipynb`
  (nothing is typed in by hand).
- `make_highlighted.py`: builds the highlighted source (changed text in blue) from a diff against the first-round source
  `round1/paper_submission.tex`; run with `ORIG_TEX=round1/paper_submission.tex`.
- `build_supplement.py`, `build_letter.py`: build the supplement and the response letter. They read the first-round
  supplement and the executed notebooks and were written for the working-directory layout of the authors' machine
  (`supplement_src/`); they are released as a record of how every number in those documents was produced.
- `round1/`: the first-round source, figures and scripts (superseded).

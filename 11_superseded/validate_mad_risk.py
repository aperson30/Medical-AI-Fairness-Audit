# WITHDRAWN - do not use. Retained as a tombstone so the filename is not a dead link.
#
# This file previously contained a hard-coded validation table including
# ISIC 2019 at mu = 0.810, n = 180, N_maj/N_min = 6265/2500. Those values
# correspond to no executed run, and they contradict the manuscript: they
# imply MAD_base = 0.037 and MAD_W = 0.046, whereas the measured full-cell
# geometry (n = 4,522, mu = 0.785) gives 0.026 and 0.120.
#
# No number in the submitted manuscript was ever taken from this file.
# The thirteen-point confusion matrix it resembled has been withdrawn;
# see Section III-F of the manuscript for the full account.
#
# Use instead:
#   calibration sweep .... code/08_mad_risk_score/mad_risk_nc_ng_sweep_log_formula.ipynb
#   NIH prevalences ...... code/05_mechanistic/mech4_mad_i_nc_ng_gap_fill.ipynb
#   NIH MAD-II regime .... code/05_mechanistic/mech7_nih_mad_i_boundary_extension.ipynb
#   external cohorts ..... code/08_mad_risk_score/mad_risk_external_validation_*.ipynb

raise SystemExit("validate_mad_risk.py is withdrawn; see the header for replacements.")

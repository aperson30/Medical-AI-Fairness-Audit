# verification

- `verify_round2.py`, `round2_sources.py`: current. Re-derive every Round-2 number in the manuscript from the printed
  output of the executed notebooks in `../14_round2`, fail on any mismatch, check that every three-decimal number in the
  paper appears in some notebook output, check references and retired phrases. `--selftest` plants defects and proves they
  are caught. `--docx=FILE` applies the number-provenance check to a .docx.
- `verify.py`, `audit.py`: the first-round harness, retained as the record of the first-round analysis.

# Verification scripts

These are the two scripts referred to in the response letter. They are what produced the
corrections listed there, and they are included so the reviewers can run the same checks
rather than take the claim on trust.

- **`verify.py`** re-derives the quantitative claims in the manuscript from the released
  notebook outputs and fails on any mismatch. It also rebuilds both PDFs and asserts that
  the clean and highlighted files carry identical body text, tolerating hyphenation, which
  is the only respect in which the two differ; both files are 18 pages. It additionally
  guards the figure files by pixel dimensions, so a figure silently replaced by an older
  version fails the check rather than shipping.

- **`audit.py`** scans for a fixed set of defect classes: a quantity carrying two different
  values across the manuscript, the supplement and the response letter; notebooks described
  as executed that carry no outputs; supplementary sections cited in the manuscript that do
  not exist; references recorded as verified that no longer appear in the bibliography; and
  several others.

  **A check added in this revision.** One reviewer observed that we tested manuscript →
  supplement pointers but not the reverse, and that stale references from the supplement to
  main-text floats sat in exactly that blind spot. Class `C9` now runs the mirror check in
  both directions: every `Table N` and `Figure N` the supplement attributes to the main text
  must exist there, and every `Supplementary Section SN` or `Supplementary Table SN` the
  manuscript cites must be headed under that exact word in the supplement. That check was
  validated against planted defects before being relied on.

Both expect to run from the repository root, where the manuscript source, the supplement
and `code/` are present. On the files submitted here, `verify.py` reports 0 failures and 0
warnings, and `audit.py` reports 2 issues, both expected — `J_pad_ufes20_scc_relabel` and
`K_group_specification_control` ship as runnable code without recorded outputs, by design,
and no claim in the manuscript rests on either — plus 2 items it flags for human reading
rather than as defects.

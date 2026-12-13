# Checks before submission

Things the authors must confirm by hand. Nothing here changes a result.

## Bibliography entries still to verify (marked `% check:` in refs.bib)
- `giladi2020adsb`: author list (volume 87, article 102527 now filled in).
- `isherwood2026temporal`: read the full text (closed access) to confirm the Table 1 comparison (BEATs, dataset).
- `kaufman2012leakage`, `caruana1997multitask`, `vapnik2009lupi`: details taken from the proposal; confirm the DOIs.
- Fixed and verified 2026-12-14: asensio2010aircraft, heller2018cnn, nakayama2025aircraft, kontogiannis2026metadata, berg2025uav.

## Front matter
- Contact email for the author block (IIUC is now named).
- Ask the instructor whether the 10-12 page limit includes references and the appendix.
  Current PDF (16 pages): main text pages 1-10, references 11-12, appendix 13-16.

## Open experiments (each would change a stated limitation, not a current number)
- Stage 3 rerun with pseudo-label prior 0.5 (about 3 GPU-hours).
- Label-shuffle permutation test on cached embeddings.
- Recording dates of the soundscapes, to rule out flight overlap with training clips.

See records/AUDIT_REGISTER_2026-12-14.md for the full issue register.

## Figures
- Figure 1 (teaser) and the method-figure icons were made with an image model; the caption of Figure 2 says so.
  Check the venue's policy on AI-generated figures before submitting elsewhere.

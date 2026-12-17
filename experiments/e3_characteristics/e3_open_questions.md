Failures and limits (facts; result numbers are in the tables above and in the files named):

- **CAP could not be run.** `CAP/cap_detector.py:26` does `from MMD_detection import mmd_detector as base`;
  `MMD_detection/` only has `mmd_detector_gpu.py`, and the module is not in the submodule's git history or
  upstream `main`. The smoke test fails with `ImportError` (log:
  `experiments/e3_baselines/results/logs/cap/model_leeching_seed42_bs1500.log`). Patching `third_party/` is not
  allowed, so CAP is excluded (student's decision, docs/decisions.md). Side note: CAP writes
  `metrics_by_family` instead of `metrics_by_split`, so the E1 driver's own summary CSV would show NaN for it
  even if it ran.
- **DATE is not bit-reproducible.** It trains a transformer on the GPU; the same seed gives different
  window decisions from the stored runs. It is judged with the tolerance gate in section 3, and every
  per-run difference is in `experiments/e3_baselines/results/e3b_runs.csv` (`max_abs_diff_vs_stored`).
  DATE was tested at 1500 on all datasets and at 50 only on datasets where it passed the 1500 gate
  (student's decision; the skipped datasets are listed in the DATE window-50 run report and are `-` in
  the window-50 tables). Its smallest passing window can only be 1500, 50 or none.
- **The first DATE reproduction call was interrupted** (shell fork failure when the controlling session ended)
  and resumed; finished runs were kept. Its wall-clock for window 1500 is therefore incomplete in
  `timing.csv`.
- **PseudoEnergy has no stored main-experiment results**, so its window-1500 numbers are not checked against
  the authors.
- **Window 50 does not hold the requested attacker fractions exactly.** All detectors use
  `int(round(bs × ratio))`; Python rounds 2.5 to 2 and 12.5 to 12, so at window 50 "5pct" is 2 attacker
  queries (4 %) and "25pct" is 12 (24 %). See the table in section 4. Other windows are exact.
- **Small samples at small windows.** Each run has 50 benign windows, so one flagged window moves benign_fpr
  by 2 pp; with 3 seeds the std is coarse.
- **Sampling with replacement.** Query_efficent_med has fewer attacker queries than the 1500 window, so its
  pure-attacker windows at large windows repeat queries (per-run flags in `e3b_runs.csv`,
  `attacker_windows_with_replacement`).
- **Query lengths in Query_efficent_med** are counted in whitespace words; its benign set includes Chinese
  text without spaces (1 "word" per query), so its length numbers and length AUROC are not comparable with
  the English datasets.
- **Part A MMD panel ≠ the MMD detector.** It reuses the paper's MMD maths (`e1b/mmd_copy.py`) with the
  Mahalanobis 70 % fit split as reference, not the detector's 80 % pool, so its ratios are a description of
  the data, not the detector's decisions.

Open questions for review:

- Datasets labelled B have a clearly non-zero whitened mean shift (section 2). Is the A/B rule (AUROC-based)
  the right way to separate "shifted" from "same centre, different shape", or should the label use the
  whitened shift directly?
- Three datasets have a length confound (length AUROC ≥ 0.90). Should a length-only baseline (as in E1b) be
  reported next to the embedding detectors for them?
- Which baseline to keep: the decision needs the window-50 comparison in section 6 together with each
  method's benign_fpr, not 10pct_tpr alone.

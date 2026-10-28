# E1b stage 1b: negative controls for the replay verifier

## Run stamp

| Field | Value |
|---|---|
| Report written | 2026-10-28T01:43:48+07:00 |
| Machine | owner-rtx5060 |
| Hostname | DESKTOP-2QVFT4C |
| Repo commit | 54afc05ea75c5df8291b0a1b18585e369124aebb + uncommitted E1b files |
| Submodule commit | af9420da12a03bf321a2218870a68f7b38f5787c |
| Submodule clean | yes |
| Python | 3.13.7 |
| NumPy | 2.5.4 |
| PyTorch | 2.14.1+cu132 |
| CUDA (torch build) | 13.2 |
| GPU | NVIDIA GeForce RTX 5060 |
| DATA_ROOT | data/data |
| Embedding cache | data/cache/e1/mmd |

The stamp is collected when the report is written, in the same environment and session as the verification runs.

Seed of the stored run: 42 (control A replays seed 43). Batch size: 1500.

## Goal

E1b stage 1b: show that `e1b/verify.py` detects a wrong replay, i.e. that stage 1's diff of 0
comes from recomputation and not from comparing stored values with stored values.

## Exact commands run

From the repo root, in Git Bash:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/negative_controls.py
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report_stage1b.py --machine owner-rtx5060
```

`negative_controls.py` itself runs the default check as a subprocess:
`python experiments/e1_window_size/e1b/verify.py --runs model_leeching:42 --out-dir experiments/e1_window_size/e1b/negative_controls/default_check --replay-dir <temp folder>`

## Config

| Field | Value |
|---|---|
| Stored run | `experiments/e1_window_size/results/outputs/mmd/model_leeching_seed42_bs1500/` |
| Method | MMD, recomputed with `e1b/mmd_copy.py` |
| Batch size | 1500 |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Control A | `replay(..., seed=43)`, compared with the seed-42 run |
| Control B | `replay(..., seed=42, skip_mixed_permutation=True)` |
| Pass tolerance | 1e-5 (verify.py `SCORE_TOL`) |

## 1. Code evidence

| Item | Where | Line |
|---|---|---|
| a. embeddings: cache file name from the replayed text order | `experiments/e1_window_size/e1b/verify.py:54` | `path = CACHE / f"{key}.npy"` |
| a. embeddings loaded from data/cache/e1/mmd/<key>.npy | `experiments/e1_window_size/e1b/verify.py:57` | `return np.load(path), key` |
| a. embeddings moved to the GPU | `experiments/e1_window_size/e1b/verify.py:64` | `emb_t = torch.as_tensor(emb, dtype=dtype, device=DEVICE)` |
| b. helper that selects rows by replayed indices | `experiments/e1_window_size/e1b/verify.py:73` | `return z[torch.as_tensor(idx, dtype=torch.long, device=z.device)]` |
| b+c. null windows selected by replayed indices, MMD computed | `experiments/e1_window_size/e1b/verify.py:75` | `null_scores = np.array([mmd2_unbiased(rows(z_b, d[0]), rows(z_b, d[1]), sigmas) for d in rep["null"]],` |
| b. window rows selected by replayed indices | `experiments/e1_window_size/e1b/verify.py:83` | `batch = rows(z_stream, win[batch_id] + src[batch_id].astype(np.int64) * n_heldout)` |
| b+c. reference rows selected by replayed indices, MMD computed and averaged | `experiments/e1_window_size/e1b/verify.py:84` | `score = float(np.mean([mmd2_unbiased(rows(z_b, r), batch, sigmas) for r in refs[batch_id]]))` |
| c. recomputed threshold from recomputed null scores | `experiments/e1_window_size/e1b/verify.py:77` | `threshold = float(np.percentile(null_scores, meta["threshold_percentile"]))` |
| d. stored scores read from batch_scores.csv | `experiments/e1_window_size/e1b/verify.py:92` | `with (run_dir / "batch_scores.csv").open(newline="", encoding="utf-8") as f:` |
| d. stored row parsed | `experiments/e1_window_size/e1b/verify.py:93` | `stored = {(r["split"], int(r["batch_id"])): r for r in csv.DictReader(f)}` |
| d vs c. stored and recomputed score compared | `experiments/e1_window_size/e1b/verify.py:99` | `"abs_diff": abs(float(s["score"]) - w["score"]),` |

`recompute()` (lines 60-90) mentions `batch_scores`: **no**. The only `metadata.json` fields it reads are: `mmd_dtype`, `threshold_percentile` (settings, not results; the stored threshold and bandwidth are not used). Its inputs are the replayed indices and the cached embeddings. `batch_scores.csv` is opened only in `compare()`, after `recompute()` has returned. So (c) and (d) come from different sources: (c) from `data/cache/e1/mmd/*.npy` plus replayed indices, (d) from the paper run's `batch_scores.csv`.

## Results

Terminal output (`experiments/e1_window_size/e1b/negative_controls/run_stdout.txt`):

```
control A_wrong_seed                 matches expected: True
  heldout_benign  windows 50  max|diff| 1.092e-04  mean|diff| 3.879e-05  decision mismatches 1
  attacker        windows 50  max|diff| 2.785e-03  mean|diff| 8.110e-04  decision mismatches 0
  mixed_0.05      windows 50  max|diff| 1.191e-04  mean|diff| 5.601e-05  decision mismatches 0
  mixed_0.1       windows 50  max|diff| 2.077e-04  mean|diff| 7.268e-05  decision mismatches 0
  mixed_0.25      windows 50  max|diff| 4.242e-04  mean|diff| 1.422e-04  decision mismatches 0
  mixed_0.5       windows 50  max|diff| 1.084e-03  mean|diff| 3.212e-04  decision mismatches 0
control B_skip_mixed_permutation     matches expected: True
  heldout_benign  windows 50  max|diff| 0.000e+00  mean|diff| 0.000e+00  decision mismatches 0
  attacker        windows 50  max|diff| 0.000e+00  mean|diff| 0.000e+00  decision mismatches 0
  mixed_0.05      windows 50  max|diff| 5.699e-05  mean|diff| 1.837e-05  decision mismatches 0
  mixed_0.1       windows 50  max|diff| 1.501e-04  mean|diff| 4.358e-05  decision mismatches 0
  mixed_0.25      windows 50  max|diff| 3.756e-04  mean|diff| 1.406e-04  decision mismatches 0
  mixed_0.5       windows 50  max|diff| 1.220e-03  mean|diff| 3.801e-04  decision mismatches 0
default verify: passed True  max|diff| 0.000e+00  replay identical to stage 1 file True
temp folder deleted: True  stage 1 replay file unchanged: True

real	1m41.041s
user	0m0.031s
sys	0m0.000s
```

### Control A: wrong seed (43 instead of 42)

Source: `e1b/negative_controls/control_A_wrong_seed.json`.

| Split | Windows compared | Max abs diff | Mean abs diff | Different decisions | Different p-values |
|---|---|---|---|---|---|
| heldout_benign | 50 | 1.092e-04 | 3.879e-05 | 1 | 50 |
| attacker | 50 | 2.785e-03 | 8.110e-04 | 0 | 0 |
| mixed_0.05 | 50 | 1.191e-04 | 5.601e-05 | 0 | 13 |
| mixed_0.1 | 50 | 2.077e-04 | 7.268e-05 | 0 | 0 |
| mixed_0.25 | 50 | 4.242e-04 | 1.422e-04 | 0 | 0 |
| mixed_0.5 | 50 | 1.084e-03 | 3.212e-04 | 0 | 0 |

Matches the expected pattern (large diffs in every split): **yes**.

### Control B: correct replay without the mixed-window `rng.permutation`

Source: `e1b/negative_controls/control_B_skip_mixed_permutation.json`.

| Split | Windows compared | Max abs diff | Mean abs diff | Different decisions | Different p-values |
|---|---|---|---|---|---|
| heldout_benign | 50 | 0 | 0 | 0 | 0 |
| attacker | 50 | 0 | 0 | 0 | 0 |
| mixed_0.05 | 50 | 5.699e-05 | 1.837e-05 | 0 | 19 |
| mixed_0.1 | 50 | 1.501e-04 | 4.358e-05 | 0 | 0 |
| mixed_0.25 | 50 | 3.756e-04 | 1.406e-04 | 0 | 0 |
| mixed_0.5 | 50 | 1.220e-03 | 3.801e-04 | 0 | 0 |

Matches the expected pattern (heldout_benign and attacker diff 0, all mixed splits differ):
**yes**.

### Thresholds

| Control | Stored threshold | Recomputed threshold | Abs diff |
|---|---|---|---|
| A_wrong_seed | 6.776452064514155e-05 | 7.25150108337402e-05 | 4.750e-06 |
| B_skip_mixed_permutation | 6.776452064514155e-05 | 6.776452064514155e-05 | 0 |

### 4. Default verify after the controls

Source: `e1b/negative_controls/default_check/model_leeching_seed42_bs1500.json` and `default_check_stdout.txt`.

| Field | Value |
|---|---|
| Exit code | 0 |
| Passed | yes |
| Max abs diff | 0 |
| Threshold abs diff | 0 |
| Decisions identical | yes |
| Replayed indices identical to stage 1 file | yes |

## Checks

| Check | Expected | Actual | Result |
|---|---|---|---|
| Control A: max abs diff > 1e-5 in every split | yes | yes | PASS |
| Control B: heldout_benign max abs diff = 0 | 0 | 0 | PASS |
| Control B: attacker max abs diff = 0 | 0 | 0 | PASS |
| Control B: every mixed split max abs diff > 1e-5 | yes | yes | PASS |
| Default verify.py: passed | yes | yes | PASS |
| Default verify.py: max abs diff | 0 | 0 | PASS |
| Default replay identical to stage 1 `e1b/replay` file | yes | yes | PASS |
| Stage 1 replay file unchanged (sha256 and mtime) | yes | yes | PASS |
| Temp folder deleted | yes | yes | PASS |

## Anomalies and warnings

- Control A needs embeddings in the seed-43 order. The embedding cache file for that
  order exists: **no**. The script therefore takes each
  query's embedding from the seed-42 cache file and places it at the query's seed-43 position
  (`embeddings_for()` in `negative_controls.py`). Control B uses the same function; its shuffle is
  the seed-42 shuffle, so its rows are unchanged.
- In both controls the number of different decisions is small compared with the score diffs
  (see the tables). No errors or retries.

## Deviations from the plan or from the paper's protocol

- `replay.py` gained a test-only argument `skip_mixed_permutation` (default `False`).
- `verify.py` gained `--out-dir` and `--replay-dir` (defaults unchanged: `e1b/verify`,
  `e1b/replay`). The default check used them so that it wrote to a temp folder and to
  `e1b/negative_controls/default_check/`, not over the stage 1 files. The scoring code path is the
  default one.

## Output files

| Path | What |
|---|---|
| experiments/e1_window_size/e1b/negative_controls.py | control runner (code) |
| experiments/e1_window_size/e1b/write_report_stage1b.py | this report's generator (code) |
| experiments/e1_window_size/e1b/replay.py | modified: test-only flag |
| experiments/e1_window_size/e1b/verify.py | modified: --out-dir, --replay-dir |
| experiments/e1_window_size/e1b/negative_controls/control_A_wrong_seed.json | control A results |
| experiments/e1_window_size/e1b/negative_controls/control_A_wrong_seed_windows.csv | control A per window |
| experiments/e1_window_size/e1b/negative_controls/control_B_skip_mixed_permutation.json | control B results |
| experiments/e1_window_size/e1b/negative_controls/control_B_skip_mixed_permutation_windows.csv | control B per window |
| experiments/e1_window_size/e1b/negative_controls/default_check/ | default verify outputs (json, windows csv, summary.csv) |
| experiments/e1_window_size/e1b/negative_controls/default_check_stdout.txt | default verify terminal output |
| experiments/e1_window_size/e1b/negative_controls/summary.json | default check, temp folder, file hashes, timing |
| experiments/e1_window_size/e1b/negative_controls/run_stdout.txt | terminal output of the run |
| C:\Users\Admin\AppData\Local\Temp\e1b_negctl_vxg6m9vl (control_A_wrong_seed_model_leeching_seed42_bs1500.npz, control_B_skip_mixed_permutation_model_leeching_seed42_bs1500.npz, model_leeching_seed42_bs1500.npz) | temporary replay files, deleted |

## Runtime

| Stage | Wall clock (s) |
|---|---|
| Control A | 25.0 |
| Control B | 24.7 |
| Default verify (subprocess) | 47.3 |
| Whole script (incl. loading data) | 98.2 |
| Whole script, `time` real | 1m41.041s |

## Notes for review

- Both controls change the scores by more than the tolerance in every split they should, but
  flip few flagged/not-flagged decisions on this dataset. Whether the decision count alone would
  have caught a wrong replay is therefore not shown by this run; the score diff is the check
  that does.
- Control A's recomputed threshold differs from the stored one by 4.750e-06,
  which is within the 1e-5 absolute tolerance
  used for "threshold matches" in stage 1, while the stored threshold itself is
  6.776452064514155e-05. The stage 1 runs all had a threshold diff of exactly 0, but a relative
  or exact threshold check would be stricter than the absolute 1e-5.

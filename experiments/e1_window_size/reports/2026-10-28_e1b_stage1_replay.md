# E1b stage 1: RNG replay of the paper's MMD windows

## Run stamp

| Field | Value |
|---|---|
| Report written | 2026-10-28T01:20:40+07:00 |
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

Seeds: 1, 20, 42. Batch size: 1500.

## Goal

E1b stage 1: rebuild the exact windows (and reference draws) of the paper's MMD runs by
replaying the seeded numpy RNG, and verify them against the stored `batch_scores.csv`
before any length-baseline number is computed.

## Exact commands run

From the repo root, in Git Bash:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/verify.py --runs model_leeching:42
.venv/Scripts/python.exe experiments/e1_window_size/e1b/verify.py --all
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report.py --machine owner-rtx5060
```

## Config

| Field | Value |
|---|---|
| Method | MMD (paper code, `mmd_detector_gpu.py`), recomputed with copied maths |
| Batch size | 1500 |
| Datasets | 14: ME_BERT_boolq_random, ME_BERT_boolq_wiki, ME_BERT_mnli_random, ME_BERT_mnli_wiki, ME_BERT_squad_random, ME_BERT_squad_wiki, ME_BERT_sst2_random, ME_BERT_sst2_wiki, Meaeq_AGNEWS, Meaeq_HATESPEECH, Meaeq_IMDB, Meaeq_SST-2, Query_efficent_med, model_leeching |
| Seeds | 1, 20, 42 |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Windows per split | 50 |
| Reference draws per window | 20 |
| Null draws | 1000 |
| Recompute device / dtype | cuda / float32 |

## Step 1: RNG call order in the paper's code

All references are to `third_party/mmd-llm-mea-detection/MMD_detection/mmd_detector_gpu.py`
(submodule commit af9420da12a03bf321a2218870a68f7b38f5787c) unless another file is named. The driver
`new_main_experiment/run_new_main_experiment.sh:266-272` calls
`MMD_detection/run_mmd_detection_gpu.sh`, which calls the Python script with
`--benign-eval-batches 50 --attacker-eval-batches 50` (`run_mmd_detection_gpu.sh:27,29,52-53`),
`--multi-kernel` (`:57`), reference repeats 20, null samples 1000, percentile 95,
normal train ratio 0.8, ratios 0.05/0.1/0.25/0.5, 50 batches per ratio (`:19-25`).

**a. RNG creation.** `random.seed(args.seed)` (line 552) seeds Python's `random` module, which
nothing in the file uses afterwards. `rng = np.random.default_rng(args.seed)` (line 553) is the
only generator that is used. No torch random function is called anywhere in the file
(`grep` for `torch.manual`, `torch.rand`, `np.random`, `random.` finds only lines 552-553).

**b. Every call that consumes `rng`, in order.**

| # | Call | Where | Count per run |
|---|---|---|---|
| 1 | `rng.shuffle(normal_queries)` | line 587 | 1 |
| 2 | `rng.shuffle(attacker_queries)` | line 588 | 1 |
| 3 | `rng.choice(n_pool, size=min(2000, n_pool), replace=False)` (bandwidth sample) | `median_bandwidth`, line 165 (called at 616) | 1 |
| 4 | Null draws: if `n_pool >= 2*bs`, `rng.choice(n_pool, size=2*bs, replace=False)`, first half = window 1, second half = window 2; else two `sample_batch(z_b, bs)` calls | `build_null_distribution`, lines 215-224 (called at 619) | 1000 |
| 5 | Held-out benign windows: `sample_batch(z_benign_test, bs)` then 20 x `sample_batch(z_b, bs)` (references) | `evaluate_random_stream` line 305, `score_batch` lines 248-249 (called at 631) | 50 x (1 + 20) |
| 6 | Pure attacker windows: same pattern on `z_attacker` | lines 305, 248-249 (called at 663) | 50 x (1 + 20) |
| 7 | Mixed windows, for each ratio in 0.05, 0.1, 0.25, 0.5 and 50 windows each: `sample_batch(z_benign_test, benign_count)`, `sample_batch(z_attacker, attacker_count)`, `rng.permutation(bs)`, then 20 x `sample_batch(z_b, bs)` | `evaluate_mixed_stream` lines 345, 346, 348, 248-249 (called at 695) | 4 x 50 x (3 + 20) |

`sample_batch` (lines 199-204) is `rng.choice(len(z), size=size, replace=len(z) < size)`:
it samples WITHOUT replacement unless the pool is smaller than the window.
The sequential code path (`evaluate_stream`, lines 256-287) uses no RNG, but it is not used in
these runs because the eval-batch counts are 50 (lines 629, 661).

**c. Splits.** After the two shuffles, `split_at = int(len(normal) * 0.8)` (line 590):
shuffled normal positions `[0, split_at)` are the reference pool (`z_b`), the rest is the
held-out benign stream (lines 591-592, 612-613). All attacker queries form the attacker stream
(line 614). Embedding rows follow `all_queries = pool + held-out + attacker` (line 598).
Mixed-window counts: `attacker_count = min(max(int(round(bs * ratio)), 1), bs - 1)`,
`benign_count = bs - attacker_count` (lines 340-342). The window is benign part then attacker
part, reordered by the permutation (lines 347-349).

**d. Window score.** For each window, 20 reference windows of the same size are drawn from the
pool, the unbiased multi-kernel MMD² between each reference and the window is computed
(`mmd2_unbiased`, lines 184-196; kernels are RBF at 0.5, 1, 2, 4 x the median bandwidth,
averaged, lines 176-181 and 617), and the window score is the mean of the 20 values
(`score_batch`, lines 247-251).

**e. Threshold.** `threshold = np.percentile(null_scores, 95)` (line 626, numpy's default
linear interpolation) over the 1000 null MMD² values. A window is flagged when
`score > threshold` (strict, line 253). The p-value is
`(#null >= score + 1) / (1000 + 1)` (line 252).

**f. Text and preprocessing.** Text field `query` (`--text-field` default, line 463; metadata
`text_field`). `read_jsonl_queries` (lines 38-57) skips blank lines and rows whose field is
missing, not a string or empty after `strip()`, and stores `text.strip()`. No prefix
(`--query-prefix` default `""`, line 465; the driver passes `QUERY_PREFIX` as an env var but
`run_mmd_detection_gpu.sh` never forwards it, so metadata shows `query_prefix: ""`).
Embeddings are L2-normalised (`normalize_embeddings=True`, line 146). The script does no
truncation itself; any truncation happens inside `sentence-transformers` at the model's maximum
sequence length (not checked in this stage, because the replay reuses the cached embeddings).

**g. `batch_scores.csv`.** Columns (lines 411-424): `split, batch_id, label, size,
attacker_ratio, attacker_count, score, p_value, suspicious`. One row per evaluated window
(50 held-out benign, 50 attacker, 50 per mixed ratio = 300). Null scores are NOT stored
anywhere: `metadata.json` holds only the threshold (line 730) and the median bandwidth
(line 731); the p-value column depends on the null scores but does not list them.

**Ambiguities found:** none that changed the replay. Two points were open before running and
were settled by the checks below: (1) whether `rng.shuffle` on a Python list of row numbers
consumes the generator exactly like `rng.shuffle` on the list of strings (settled: the
embedding cache file, whose name is a hash of the texts in shuffled order, was found for every
run); (2) whether recomputing on this GPU reproduces the stored floats bit for bit (see the
max abs diff column).


## Results

### Step 3: model_leeching, seed 42, bs 1500

Terminal output (`experiments/e1_window_size/e1b/step3_stdout.txt`):

```
model_leeching_seed42_bs1500             windows 300  max|diff| 0.000e+00  thr diff 0.000e+00  decisions identical True  PASS  (25.1 s)

real	0m36.696s
user	0m0.000s
sys	0m0.015s
```

| Split | Windows | Max abs diff | Mean abs diff | p-value mismatches | Decision mismatches | Stored flagged | Replay flagged | Stored rate % | Replay rate % |
|---|---|---|---|---|---|---|---|---|---|
| heldout_benign | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| attacker | 50 | 0 | 0 | 0 | 0 | 50 | 50 | 100.0 | 100.0 |
| mixed_0.05 | 50 | 0 | 0 | 0 | 0 | 50 | 50 | 100.0 | 100.0 |
| mixed_0.1 | 50 | 0 | 0 | 0 | 0 | 50 | 50 | 100.0 | 100.0 |
| mixed_0.25 | 50 | 0 | 0 | 0 | 0 | 50 | 50 | 100.0 | 100.0 |
| mixed_0.5 | 50 | 0 | 0 | 0 | 0 | 50 | 50 | 100.0 | 100.0 |

heldout_benign rate = FPR; attacker rate = TPR 100%; mixed_0.05/0.1/0.25/0.5 rates = TPR 5/10/25/50%.

| Quantity | Stored (metadata.json) | Replay | Abs diff |
|---|---|---|---|
| Threshold | 6.776452064514155e-05 | 6.776452064514155e-05 | 0 |
| Median bandwidth | 1.1178842782974243 | 1.1178842782974243 | 0 |

Source: `experiments/e1_window_size/e1b/verify/model_leeching_seed42_bs1500.json` and `model_leeching_seed42_bs1500_windows.csv`; stored values from `experiments/e1_window_size/results/outputs/mmd/model_leeching_seed42_bs1500/`. Recomputed on `cuda` in `float32`; the paper run used `cuda:0`.

### Step 4: all bs-1500 MMD runs with `batch_scores.csv`

Source: `experiments/e1_window_size/e1b/verify/summary.csv` and `verify/<run>.json`.

| Dataset | Seed | Windows | Max abs diff | Threshold match | Threshold abs diff | Decisions identical | Rates identical | Result | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| ME_BERT_boolq_random | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.7 |
| ME_BERT_boolq_random | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.0 |
| ME_BERT_boolq_random | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.3 |
| ME_BERT_boolq_wiki | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.4 |
| ME_BERT_boolq_wiki | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.3 |
| ME_BERT_boolq_wiki | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.1 |
| ME_BERT_mnli_random | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.4 |
| ME_BERT_mnli_random | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.2 |
| ME_BERT_mnli_random | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.4 |
| ME_BERT_mnli_wiki | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.1 |
| ME_BERT_mnli_wiki | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.1 |
| ME_BERT_mnli_wiki | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.1 |
| ME_BERT_squad_random | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.7 |
| ME_BERT_squad_random | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.7 |
| ME_BERT_squad_random | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.6 |
| ME_BERT_squad_wiki | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.7 |
| ME_BERT_squad_wiki | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 26.9 |
| ME_BERT_squad_wiki | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 26.0 |
| ME_BERT_sst2_random | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.6 |
| ME_BERT_sst2_random | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.7 |
| ME_BERT_sst2_random | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.5 |
| ME_BERT_sst2_wiki | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.6 |
| ME_BERT_sst2_wiki | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.6 |
| ME_BERT_sst2_wiki | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 25.3 |
| Meaeq_AGNEWS | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.0 |
| Meaeq_AGNEWS | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 23.9 |
| Meaeq_AGNEWS | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 23.9 |
| Meaeq_HATESPEECH | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 23.9 |
| Meaeq_HATESPEECH | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.0 |
| Meaeq_HATESPEECH | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.0 |
| Meaeq_IMDB | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.1 |
| Meaeq_IMDB | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.5 |
| Meaeq_IMDB | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.4 |
| Meaeq_SST-2 | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.2 |
| Meaeq_SST-2 | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.2 |
| Meaeq_SST-2 | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.1 |
| model_leeching | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 23.9 |
| model_leeching | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.0 |
| model_leeching | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 23.9 |
| Query_efficent_med | 1 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.1 |
| Query_efficent_med | 20 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.3 |
| Query_efficent_med | 42 | 300 | 0 | yes | 0 | yes | yes | PASS | 24.1 |

## Checks

| Check | Expected | Actual | Result |
|---|---|---|---|
| Step 3: max abs score diff <= 1e-5 | <= 1e-5 | 0 | PASS |
| Step 3: threshold matches | <= 1e-5 | 0 | PASS |
| Step 3: all flagged/not-flagged decisions identical | yes | yes | PASS |
| Step 3: FPR/TPR identical to metadata.json | yes | yes | PASS |
| Step 4: runs found with batch_scores.csv at bs 1500 | 42 | 42 | PASS |
| Step 4: runs passing all criteria | 42 | 42 | PASS |
| Shuffle replay: embedding cache file found for every run | 42 | 42 | PASS |

## Anomalies and warnings

Draws WITH replacement (from the replay sizes in `e1b/replay/<run>.npz`):

| Dataset | Seed | Draws with replacement |
|---|---|---|
| Query_efficent_med | 1 | pure attacker windows (attacker 500 < 1500) |
| Query_efficent_med | 20 | pure attacker windows (attacker 500 < 1500) |
| Query_efficent_med | 42 | pure attacker windows (attacker 500 < 1500) |

Mixed windows whose actual attacker fraction differs from the requested one
(from `batch_scores.csv`):

None at bs 1500.

One retry. The first full pass marked some runs FAIL although every window score
(max abs diff 0) and every flagged decision matched: `verify.py` compared rates as floats
(`detection_rate * 100` from metadata.json against `100 * flagged / windows`), and these differ
by rounding noise in the splits below (recomputed from metadata.json by this script):

| Run | Split | detection_rate * 100 | 100 * suspicious / batches |
|---|---|---|---|
| ME_BERT_boolq_wiki_seed42_bs1500 | mixed_0.1 | 14.000000000000002 | 14.0 |
| ME_BERT_mnli_wiki_seed1_bs1500 | mixed_0.05 | 14.000000000000002 | 14.0 |
| ME_BERT_mnli_wiki_seed42_bs1500 | mixed_0.05 | 14.000000000000002 | 14.0 |

The check was changed to compare the integer count of flagged windows per split (the replay
order was not touched), the old verify outputs were deleted, and Steps 3 and 4 were re-run.
The tables above are from the re-run. Step 4 recomputed `model_leeching` seed 42 again, so its
`verify/model_leeching_seed42_bs1500.json` is from Step 4; Step 3's numbers are kept in
`step3_stdout.txt` and were identical.

## Deviations from the plan or from the paper's protocol

- Replay files are compressed NumPy `.npz`, not JSON or parquet. `pyarrow` is not installed
  in `.venv`, and JSON would be several times larger.
- Mixed windows are stored after the permutation, as positions in their source stream plus a
  `window_source` array (0 = held-out benign, 1 = attacker), instead of separate benign and
  attacker lists. This keeps the row order the paper scored.
- Recomputation uses a copy of the paper's MMD functions (`e1b/mmd_copy.py`, cited by line)
  instead of importing `third_party/`.
- No length-baseline number was computed.

## Output files

| Path | What |
|---|---|
| experiments/e1_window_size/e1b/replay.py | code |
| experiments/e1_window_size/e1b/mmd_copy.py | code (copied paper maths, MIT notice) |
| experiments/e1_window_size/e1b/verify.py | code |
| experiments/e1_window_size/e1b/write_report.py | code |
| experiments/e1_window_size/e1b/step3_stdout.txt | Step 3 terminal output |
| experiments/e1_window_size/e1b/step4_stdout.txt | Step 4 terminal output |
| experiments/e1_window_size/e1b/verify/summary.csv | one row per run |
| experiments/e1_window_size/e1b/verify/<run>.json (42 files) | per-run checks |
| experiments/e1_window_size/e1b/verify/<run>_windows.csv (42 files) | per-window scores |
| experiments/e1_window_size/e1b/replay/<run>.npz (42 files, 1294 MB total, gitignored) | replayed indices |
| .gitignore | added `experiments/e1_window_size/e1b/replay/` |

## Runtime

| Stage | Wall clock |
|---|---|
| Step 3 (1 run) | 25.1 s (from `step3_stdout.txt`) |
| Step 4 (all runs, from `time`) | 17m24.489s |
| Step 4 (sum of per-run seconds in summary.csv) | 1039.5 s |

## Notes for review

- The replay files take 1294 MB. They can be regenerated in a few seconds per run
  with `replay.py`, so they could be deleted after stage 2 if disk space matters.
- Stage 2 (the length baseline) can read the window and reference indices from the `.npz`
  files and the texts through `normal_order` / `attacker_order`.

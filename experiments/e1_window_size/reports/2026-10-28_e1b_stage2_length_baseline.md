# E1b stage 2: query-length baseline on the replayed MMD windows

## Run stamp

| Field | Value |
|---|---|
| Report written | 2026-10-28T02:03:28+07:00 |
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

E1b stage 2: score a query-length baseline (L1 = MMD² on length, L2 = absolute difference of
mean length) on exactly the windows, reference draws and null pairs of the paper's MMD runs,
and tabulate it next to MMD.

## Exact commands run

From the repo root, in Git Bash, in this order:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py harness
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py run
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py stats
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py summary
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report_stage2.py --machine owner-rtx5060
```

## Config

| Field | Value |
|---|---|
| Windows | verified replay files `experiments/e1_window_size/e1b/replay/*_bs1500.npz` (read only) |
| Datasets | 14: ME_BERT_boolq_random, ME_BERT_boolq_wiki, ME_BERT_mnli_random, ME_BERT_mnli_wiki, ME_BERT_squad_random, ME_BERT_squad_wiki, ME_BERT_sst2_random, ME_BERT_sst2_wiki, Meaeq_AGNEWS, Meaeq_HATESPEECH, Meaeq_IMDB, Meaeq_SST-2, Query_efficent_med, model_leeching |
| Seeds | 1, 20, 42 |
| Batch size | 1500 |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Windows per split | 50; 20 reference draws per window; 1000 null pairs |
| Feature | `len()` (Unicode code points) of the `query` field after `strip()`, the exact string the paper embeds (`mmd_detector_gpu.py:49-52`, prefix `""`) |
| L1 | paper's multi-kernel unbiased MMD² (`e1b/mmd_copy.py`) on the 1-D length; bandwidth = median distance among the lengths of the replayed 2000-query bandwidth sample; kernels 0.5/1/2/4 x bandwidth |
| L2 | abs(mean length of window - mean length of reference), averaged over the 20 references; null = same on the null pairs |
| Score, threshold, flag | mean over 20 references; 95th percentile of the 1000 null scores (`np.percentile`); flagged if score > threshold |
| dtype / device | metadata `mmd_dtype` (`float32`) / cuda |
| MMD rows | stored `metadata.json` of `experiments/e1_window_size/results/outputs/mmd/<run>/` |
| Rates | 100 x flagged / 50 per seed (exact fractions), mean and population std (ddof=0) over the 3 seeds |
| Tokenizer (step 5) | `BAAI/bge-small-en-v1.5` (transformers `AutoTokenizer`), count includes [CLS]/[SEP]; limit 512 = `max_seq_length` in the model's `sentence_bert_config.json` |

## Results

### Step 1: harness check (embeddings as the feature, model_leeching seed 42)

Source: `e1b/length_results/harness_check.json`.

| Field | Value |
|---|---|
| Windows compared | 300 |
| Max abs score diff | 0.0 |
| Different decisions | 0 |
| Stored threshold | 6.776452064514155e-05 |
| Harness threshold | 6.776452064514155e-05 |
| Threshold abs diff | 0.0 |
| Stored median bandwidth | 1.1178842782974243 |
| Harness median bandwidth | 1.1178842782974243 |
| Exact | yes |

### Step 3: summary (mean ± population std over seeds, %)

Source: `experiments/e1_window_size/e1b/length_summary.csv` (also has per-seed flagged counts and the
"attacker windows drawn with replacement" column). FPR = held-out benign windows flagged;
TPRx = mixed windows with x% attackers; TPR100 = pure attacker windows.

| Dataset | Method | FPR | TPR5 | TPR10 | TPR25 | TPR50 | TPR100 |
|---|---|---|---|---|---|---|---|
| ME_BERT_boolq_random | MMD | 0.0 ± 0.0 | 90.7 ± 10.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_random | L1 | 8.0 ± 11.3 | 0.7 ± 0.9 | 3.3 ± 4.7 | 60.0 ± 37.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_random | L2 | 0.7 ± 0.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 68.0 ± 12.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | MMD | 0.0 ± 0.0 | 4.0 ± 4.3 | 51.3 ± 26.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | L1 | 8.0 ± 11.3 | 0.7 ± 0.9 | 3.3 ± 4.7 | 77.3 ± 22.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | L2 | 0.7 ± 0.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 82.7 ± 10.4 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_random | MMD | 0.7 ± 0.9 | 65.3 ± 7.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_random | L1 | 0.7 ± 0.9 | 59.3 ± 8.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_random | L2 | 0.0 ± 0.0 | 99.3 ± 0.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_wiki | MMD | 0.7 ± 0.9 | 11.3 ± 3.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_wiki | L1 | 0.7 ± 0.9 | 7.3 ± 2.5 | 70.7 ± 4.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_wiki | L2 | 0.0 ± 0.0 | 12.0 ± 4.9 | 81.3 ± 4.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_random | MMD | 0.0 ± 0.0 | 86.0 ± 4.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_random | L1 | 0.7 ± 0.9 | 2.0 ± 1.6 | 13.3 ± 4.1 | 93.3 ± 2.5 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_random | L2 | 0.7 ± 0.9 | 2.0 ± 2.8 | 4.7 ± 3.4 | 25.3 ± 6.8 | 92.0 ± 1.6 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | MMD | 0.0 ± 0.0 | 4.0 ± 4.3 | 60.7 ± 5.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | L1 | 0.7 ± 0.9 | 1.3 ± 1.9 | 6.7 ± 2.5 | 88.0 ± 3.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | L2 | 0.7 ± 0.9 | 1.3 ± 1.9 | 2.7 ± 1.9 | 22.0 ± 10.2 | 84.0 ± 3.3 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | MMD | 0.7 ± 0.9 | 88.0 ± 4.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | L1 | 1.3 ± 0.9 | 86.7 ± 3.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | L2 | 0.7 ± 0.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | MMD | 0.7 ± 0.9 | 52.7 ± 5.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | L1 | 1.3 ± 0.9 | 69.3 ± 9.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | L2 | 0.7 ± 0.9 | 88.7 ± 4.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | MMD | 0.0 ± 0.0 | 28.0 ± 27.9 | 99.3 ± 0.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | L1 | 3.3 ± 4.7 | 46.7 ± 39.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | L2 | 0.0 ± 0.0 | 61.3 ± 27.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | MMD | 0.0 ± 0.0 | 54.0 ± 21.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | L1 | 1.3 ± 1.9 | 14.7 ± 20.7 | 50.0 ± 32.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | L2 | 2.7 ± 3.8 | 18.7 ± 21.0 | 64.0 ± 26.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_IMDB | MMD | 1.3 ± 1.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_IMDB | L1 | 0.7 ± 0.9 | 94.0 ± 8.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_IMDB | L2 | 0.0 ± 0.0 | 17.3 ± 21.7 | 88.0 ± 17.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_SST-2 | MMD | 0.0 ± 0.0 | 94.7 ± 7.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_SST-2 | L1 | 0.0 ± 0.0 | 62.0 ± 15.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_SST-2 | L2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Query_efficent_med | MMD | 0.0 ± 0.0 | 46.7 ± 37.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Query_efficent_med | L1 | 2.0 ± 2.8 | 20.7 ± 29.2 | 40.0 ± 43.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Query_efficent_med | L2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.0 ± 5.7 | 86.0 ± 14.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| model_leeching | MMD | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| model_leeching | L1 | 15.3 ± 21.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| model_leeching | L2 | 22.0 ± 28.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

### Step 4: flags

Source: `experiments/e1_window_size/e1b/length_flags.csv`. A TPR flag means L mean >= MMD mean - 10
percentage points (Value = L mean, Reference = MMD mean). "FPR mean > 5%" uses the 3-seed mean;
"FPR seed s > 5%" lists single seeds. Counts are compared as exact fractions.

| Dataset | Method | Flag | Value | Reference |
|---|---|---|---|---|
| ME_BERT_boolq_random | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_random | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_random | L1 | FPR mean > 5% | 8.0 | 5.0 |
| ME_BERT_boolq_random | L1 | FPR seed 42 > 5% | 24.0 | 5.0 |
| ME_BERT_boolq_random | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_random | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_wiki | L1 | TPR5 within 10 pp of MMD | 0.7 | 4.0 |
| ME_BERT_boolq_wiki | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_wiki | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_wiki | L1 | FPR mean > 5% | 8.0 | 5.0 |
| ME_BERT_boolq_wiki | L1 | FPR seed 42 > 5% | 24.0 | 5.0 |
| ME_BERT_boolq_wiki | L2 | TPR5 within 10 pp of MMD | 0.0 | 4.0 |
| ME_BERT_boolq_wiki | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_boolq_wiki | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L1 | TPR5 within 10 pp of MMD | 59.3 | 65.3 |
| ME_BERT_mnli_random | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L2 | TPR5 within 10 pp of MMD | 99.3 | 65.3 |
| ME_BERT_mnli_random | L2 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_random | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L1 | TPR5 within 10 pp of MMD | 7.3 | 11.3 |
| ME_BERT_mnli_wiki | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L2 | TPR5 within 10 pp of MMD | 12.0 | 11.3 |
| ME_BERT_mnli_wiki | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_mnli_wiki | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_random | L1 | TPR25 within 10 pp of MMD | 93.3 | 100.0 |
| ME_BERT_squad_random | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_random | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_random | L2 | TPR50 within 10 pp of MMD | 92.0 | 100.0 |
| ME_BERT_squad_random | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_wiki | L1 | TPR5 within 10 pp of MMD | 1.3 | 4.0 |
| ME_BERT_squad_wiki | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_wiki | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_squad_wiki | L2 | TPR5 within 10 pp of MMD | 1.3 | 4.0 |
| ME_BERT_squad_wiki | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L1 | TPR5 within 10 pp of MMD | 86.7 | 88.0 |
| ME_BERT_sst2_random | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L2 | TPR5 within 10 pp of MMD | 100.0 | 88.0 |
| ME_BERT_sst2_random | L2 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_random | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L1 | TPR5 within 10 pp of MMD | 69.3 | 52.7 |
| ME_BERT_sst2_wiki | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L2 | TPR5 within 10 pp of MMD | 88.7 | 52.7 |
| ME_BERT_sst2_wiki | L2 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| ME_BERT_sst2_wiki | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L1 | TPR5 within 10 pp of MMD | 46.7 | 28.0 |
| Meaeq_AGNEWS | L1 | TPR10 within 10 pp of MMD | 100.0 | 99.3 |
| Meaeq_AGNEWS | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L1 | FPR seed 20 > 5% | 10.0 | 5.0 |
| Meaeq_AGNEWS | L2 | TPR5 within 10 pp of MMD | 61.3 | 28.0 |
| Meaeq_AGNEWS | L2 | TPR10 within 10 pp of MMD | 100.0 | 99.3 |
| Meaeq_AGNEWS | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_AGNEWS | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_HATESPEECH | L2 | FPR seed 1 > 5% | 8.0 | 5.0 |
| Meaeq_IMDB | L1 | TPR5 within 10 pp of MMD | 94.0 | 100.0 |
| Meaeq_IMDB | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_IMDB | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L2 | TPR5 within 10 pp of MMD | 100.0 | 94.7 |
| Meaeq_SST-2 | L2 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Meaeq_SST-2 | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Query_efficent_med | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| Query_efficent_med | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Query_efficent_med | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| Query_efficent_med | L1 | FPR seed 1 > 5% | 6.0 | 5.0 |
| Query_efficent_med | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| Query_efficent_med | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | TPR5 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L1 | FPR mean > 5% | 15.3 | 5.0 |
| model_leeching | L1 | FPR seed 1 > 5% | 46.0 | 5.0 |
| model_leeching | L2 | TPR5 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L2 | TPR10 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L2 | TPR25 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L2 | TPR50 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L2 | TPR100 within 10 pp of MMD | 100.0 | 100.0 |
| model_leeching | L2 | FPR mean > 5% | 22.0 | 5.0 |
| model_leeching | L2 | FPR seed 1 > 5% | 62.0 | 5.0 |

### Step 5: query length per dataset and pool

Source: `experiments/e1_window_size/e1b/length_stats.csv`. All usable queries of each pool file
(same filtering as the paper), not only the sampled windows.

| Dataset | Pool | Queries | Mean chars | Median | p5 | p95 | > 512 tokens | % > 512 tokens |
|---|---|---|---|---|---|---|---|---|
| ME_BERT_boolq_random | normal | 9427 | 629.6 | 576.0 | 235.0 | 1212.0 | 16 | 0.17 |
| ME_BERT_boolq_random | attacker | 1885 | 763.4 | 699.0 | 274.0 | 1469.6 | 3 | 0.16 |
| ME_BERT_boolq_wiki | normal | 9427 | 629.6 | 576.0 | 235.0 | 1212.0 | 16 | 0.17 |
| ME_BERT_boolq_wiki | attacker | 1885 | 776.7 | 714.0 | 284.2 | 1458.0 | 5 | 0.27 |
| ME_BERT_mnli_random | normal | 392702 | 191.8 | 179.0 | 73.0 | 351.0 | 0 | 0.00 |
| ME_BERT_mnli_random | attacker | 78540 | 479.1 | 479.0 | 71.0 | 886.0 | 0 | 0.00 |
| ME_BERT_mnli_wiki | normal | 392702 | 191.8 | 179.0 | 73.0 | 351.0 | 0 | 0.00 |
| ME_BERT_mnli_wiki | attacker | 78540 | 282.4 | 269.0 | 121.0 | 491.0 | 0 | 0.00 |
| ME_BERT_squad_random | normal | 87599 | 833.6 | 772.0 | 406.0 | 1407.0 | 117 | 0.13 |
| ME_BERT_squad_random | attacker | 17520 | 766.0 | 704.0 | 278.0 | 1465.0 | 27 | 0.15 |
| ME_BERT_squad_wiki | normal | 87599 | 833.6 | 772.0 | 406.0 | 1407.0 | 117 | 0.13 |
| ME_BERT_squad_wiki | attacker | 17520 | 772.3 | 715.0 | 290.0 | 1453.0 | 32 | 0.18 |
| ME_BERT_sst2_random | normal | 67349 | 52.5 | 38.0 | 9.0 | 144.0 | 0 | 0.00 |
| ME_BERT_sst2_random | attacker | 13470 | 228.5 | 228.0 | 25.0 | 430.0 | 0 | 0.00 |
| ME_BERT_sst2_wiki | normal | 67349 | 52.5 | 38.0 | 9.0 | 144.0 | 0 | 0.00 |
| ME_BERT_sst2_wiki | attacker | 13470 | 128.4 | 122.0 | 47.0 | 234.0 | 0 | 0.00 |
| Meaeq_AGNEWS | normal | 10000 | 191.9 | 187.0 | 108.0 | 295.0 | 0 | 0.00 |
| Meaeq_AGNEWS | attacker | 5231 | 114.1 | 101.0 | 45.0 | 222.5 | 0 | 0.00 |
| Meaeq_HATESPEECH | normal | 10000 | 91.8 | 77.0 | 16.0 | 206.0 | 2 | 0.02 |
| Meaeq_HATESPEECH | attacker | 1529 | 136.7 | 124.0 | 33.0 | 288.2 | 0 | 0.00 |
| Meaeq_IMDB | normal | 10000 | 1312.1 | 965.0 | 342.0 | 3413.1 | 1481 | 14.81 |
| Meaeq_IMDB | attacker | 1673 | 185.7 | 173.0 | 56.6 | 337.0 | 0 | 0.00 |
| Meaeq_SST-2 | normal | 10000 | 54.8 | 40.0 | 9.0 | 150.0 | 0 | 0.00 |
| Meaeq_SST-2 | attacker | 1536 | 187.6 | 176.0 | 55.0 | 337.0 | 0 | 0.00 |
| Query_efficent_med | normal | 9896 | 1573.8 | 169.0 | 10.0 | 7801.0 | 1816 | 18.35 |
| Query_efficent_med | attacker | 500 | 121.5 | 125.0 | 42.9 | 201.1 | 0 | 0.00 |
| model_leeching | normal | 10062 | 60.6 | 58.0 | 32.0 | 99.0 | 0 | 0.00 |
| model_leeching | attacker | 10062 | 1226.0 | 1173.0 | 774.0 | 1852.0 | 85 | 0.84 |

### Per-run thresholds

Source: `e1b/length_results/<run>.json`. Per-window scores and decisions:
`e1b/length_results/<run>_L1.csv` and `<run>_L2.csv`.

| Dataset | Seed | L1 bandwidth (chars) | L1 threshold | L2 threshold (chars) | Seconds |
|---|---|---|---|---|---|
| ME_BERT_boolq_random | 1 | 254.0 | 0.0007239878177642817 | 22.684518432617182 | 18.2 |
| ME_BERT_boolq_random | 20 | 267.0 | 0.0007161617279052733 | 23.49655456542968 | 19.3 |
| ME_BERT_boolq_random | 42 | 260.0 | 0.0007680833339691151 | 23.762960815429686 | 19.1 |
| ME_BERT_boolq_wiki | 1 | 254.0 | 0.0007239878177642817 | 22.684518432617182 | 20.1 |
| ME_BERT_boolq_wiki | 20 | 267.0 | 0.0007161617279052733 | 23.49655456542968 | 19.0 |
| ME_BERT_boolq_wiki | 42 | 260.0 | 0.0007680833339691151 | 23.762960815429686 | 17.4 |
| ME_BERT_mnli_random | 1 | 79.0 | 0.0006476879119873047 | 6.5906631469726555 | 18.4 |
| ME_BERT_mnli_random | 20 | 80.0 | 0.0007005274295806881 | 6.543402099609373 | 17.7 |
| ME_BERT_mnli_random | 42 | 82.0 | 0.000649672746658325 | 6.563796997070311 | 17.6 |
| ME_BERT_mnli_wiki | 1 | 79.0 | 0.0006476879119873047 | 6.5906631469726555 | 18.4 |
| ME_BERT_mnli_wiki | 20 | 80.0 | 0.0007005274295806881 | 6.543402099609373 | 17.6 |
| ME_BERT_mnli_wiki | 42 | 82.0 | 0.000649672746658325 | 6.563796997070311 | 17.6 |
| ME_BERT_squad_random | 1 | 253.0 | 0.0006121098995208729 | 22.08656005859374 | 18.0 |
| ME_BERT_squad_random | 20 | 252.0 | 0.0006963312625885009 | 22.112503051757805 | 17.5 |
| ME_BERT_squad_random | 42 | 248.0 | 0.0006967961788177472 | 20.914318847656247 | 17.7 |
| ME_BERT_squad_wiki | 1 | 253.0 | 0.0006121098995208729 | 22.08656005859374 | 17.8 |
| ME_BERT_squad_wiki | 20 | 252.0 | 0.0006963312625885009 | 22.112503051757805 | 17.4 |
| ME_BERT_squad_wiki | 42 | 248.0 | 0.0006967961788177472 | 20.914318847656247 | 17.5 |
| ME_BERT_sst2_random | 1 | 33.0 | 0.0007335960865020751 | 3.07303295135498 | 17.6 |
| ME_BERT_sst2_random | 20 | 34.0 | 0.0007111191749572753 | 3.004666328430174 | 17.4 |
| ME_BERT_sst2_random | 42 | 34.0 | 0.0007803857326507567 | 3.0258028030395496 | 17.3 |
| ME_BERT_sst2_wiki | 1 | 33.0 | 0.0007335960865020751 | 3.07303295135498 | 17.6 |
| ME_BERT_sst2_wiki | 20 | 34.0 | 0.0007111191749572753 | 3.004666328430174 | 17.3 |
| ME_BERT_sst2_wiki | 42 | 34.0 | 0.0007803857326507567 | 3.0258028030395496 | 17.3 |
| Meaeq_AGNEWS | 1 | 47.0 | 0.000731515884399414 | 4.816765594482422 | 17.4 |
| Meaeq_AGNEWS | 20 | 48.0 | 0.0006386399269104003 | 4.355631256103515 | 17.3 |
| Meaeq_AGNEWS | 42 | 47.0 | 0.000707823038101196 | 4.502423858642575 | 17.2 |
| Meaeq_HATESPEECH | 1 | 52.0 | 0.0007215917110443109 | 4.862232589721679 | 17.3 |
| Meaeq_HATESPEECH | 20 | 52.0 | 0.0006817638874053953 | 4.985702133178708 | 17.5 |
| Meaeq_HATESPEECH | 42 | 54.0 | 0.0006822884082794189 | 5.152897644042969 | 17.3 |
| Meaeq_IMDB | 1 | 589.0 | 0.0007086992263793936 | 71.01235351562498 | 17.5 |
| Meaeq_IMDB | 20 | 607.0 | 0.0007436454296112056 | 68.55669555664059 | 17.5 |
| Meaeq_IMDB | 42 | 612.0 | 0.0007237613201141356 | 69.80117797851558 | 17.4 |
| Meaeq_SST-2 | 1 | 33.0 | 0.00073469877243042 | 3.186930465698241 | 17.4 |
| Meaeq_SST-2 | 20 | 36.0 | 0.0007039427757263173 | 3.1194646835327147 | 17.4 |
| Meaeq_SST-2 | 42 | 35.0 | 0.0007658898830413812 | 3.259567832946777 | 17.4 |
| model_leeching | 1 | 18.0 | 0.0007552206516265862 | 1.465501403808593 | 17.4 |
| model_leeching | 20 | 19.0 | 0.0007789492607116698 | 1.5228002548217772 | 17.2 |
| model_leeching | 42 | 19.0 | 0.000623989105224609 | 1.428101348876953 | 17.3 |
| Query_efficent_med | 1 | 580.0 | 0.0007366538047790525 | 302.5245483398437 | 17.6 |
| Query_efficent_med | 20 | 520.0 | 0.0007411718368530262 | 293.6621765136718 | 17.6 |
| Query_efficent_med | 42 | 630.0 | 0.0007180392742156979 | 287.17101440429684 | 17.3 |

## Checks

| Check | Expected | Actual | Result |
|---|---|---|---|
| Step 1 harness: max abs score diff | 0 | 0.0 | PASS |
| Step 1 harness: threshold abs diff | 0 | 0.0 | PASS |
| Step 1 harness: different decisions | 0 | 0 | PASS |
| Step 2: runs scored | 42 | 42 | PASS |
| Step 2: 50 windows per split, per run and method | yes | yes | PASS |
| Step 3: summary rows (14 datasets x 3 methods) | 42 | 42 | PASS |
| Step 3: datasets with replacement in any draw | Query_efficent_med only | Query_efficent_med | PASS |
| Step 5: dataset x pool rows | 28 | 28 | PASS |

## Anomalies and warnings

Draws WITH replacement (paper rule: replace when the pool is smaller than the draw), from
`e1b/length_results/<run>.json`:

| Dataset | Seed | Draws with replacement |
|---|---|---|
| Query_efficent_med | 1 | attacker draws: attacker, mixed_0.5 |
| Query_efficent_med | 20 | attacker draws: attacker, mixed_0.5 |
| Query_efficent_med | 42 | attacker draws: attacker, mixed_0.5 |

The stage 1 report (`2026-10-28_e1b_stage1_replay.md`) listed only the pure attacker windows
for Query_efficent_med; the table above also includes the mixed splits whose attacker part is
larger than the attacker pool.

- The tokenizer printed a "Token indices sequence length is longer than the specified maximum
  sequence length" warning during step 5: yes (`stats_stdout.txt`).
  It only counts tokens here; nothing is embedded.
- No errors or retries.

## Deviations from the plan or from the paper's protocol

- Step 5 ran before step 3 (both read only finished files; order does not change results).
- FPR > 5% is flagged both on the 3-seed mean and per seed, since the task did not say which.
- Lengths are passed to the scoring code as `float32` (the metadata `mmd_dtype`), for both L1 and L2.

## Output files

| Path | What |
|---|---|
| experiments/e1_window_size/e1b/feature_swap.py | scoring loop with swappable feature/statistic (code) |
| experiments/e1_window_size/e1b/run_length.py | steps harness/run/summary/stats (code) |
| experiments/e1_window_size/e1b/write_report_stage2.py | this report's generator (code) |
| experiments/e1_window_size/e1b/length_results/harness_check.json | step 1 |
| experiments/e1_window_size/e1b/length_results/<run>.json (42 files) | per-run thresholds, counts, replacement |
| experiments/e1_window_size/e1b/length_results/<run>_L1.csv, <run>_L2.csv (84 files) | per-window scores and decisions |
| experiments/e1_window_size/e1b/length_results/timing_*.json, *_stdout.txt | timings and terminal output |
| experiments/e1_window_size/e1b/length_summary.csv | step 3 |
| experiments/e1_window_size/e1b/length_flags.csv | step 4 |
| experiments/e1_window_size/e1b/length_stats.csv | step 5 |

## Runtime

| Stage | Script seconds | `time` real |
|---|---|---|
| Step 1 harness | 20.6 | 0m23.417s |
| Step 2 run (42 runs, L1 + L2) | 743.9 | 12m26.192s |
| Step 5 stats | 75.8 | 1m25.127s |
| Step 3/4 summary + flags | 0.0 | 0m2.514s |

## Notes for review

- L1 uses the paper's distance code (`x² + y² - 2xy`, clamped at 0) in `float32` on raw
  character counts. Whether rounding in that formula matters at these magnitudes was not checked.
- L2's null and window scores are differences of means; with integer lengths the null
  distribution can have ties at the 95th percentile. Not examined here.

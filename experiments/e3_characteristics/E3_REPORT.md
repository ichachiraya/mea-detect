# E3 report - attacker-query characteristics and all-baseline comparison

Generated 2026-12-16 by `experiments/e3_characteristics/write_e3_report.py` from the result files; no number is typed by hand.

## 1. What was run

- Datasets: the 14 main pairs of `experiments/e1_window_size/run_e1.sh` (14 in Part A).
- Seeds: 1 20 42 (Part A figures: seed 42).
- Part A batch sizes (MMD panel): 50 200 1500.
- Part B methods and batch sizes: MMD 1500 1000 500 200 100 50; Mahalanobis 1500; PRADA 1500; SEAT 1500; PseudoEnergy 1500; DATE 1500.
- CAP: excluded, fails in the published code (section 7).
- Machine label(s): DESKTOP-2QVFT4C, owner-rtx5060; GPU NVIDIA GeForce RTX 5060; Python 3.13.7; PyTorch 2.14.1+cu132 (CUDA 13.2).
- Repo commit(s) at run time: 64e657e (E3 scripts were uncommitted); submodule commit(s): af9420d; submodule clean in every run: True.
- Part B used `experiments/e1_window_size/run_e1.sh` unchanged, called once per method by `experiments/e3_baselines/run_e3b.sh`.

Wall-clock per method and stage (`e3_baselines/results/timing.csv`; runs already present are skipped by the driver, so each stage counts only new work):

| stage | method | seconds | hours |
|---|---|---|---|
| smoke | DATE | 185 | 0.05 |
| repro1500 | MMD | 2714 | 0.75 |
| repro1500 | Mahalanobis | 735 | 0.20 |
| repro1500 | PRADA | 525 | 0.15 |
| repro1500 | SEAT | 253 | 0.07 |
| repro1500 | PseudoEnergy | 1179 | 0.33 |

## 2. Part A - attacker-query characteristics (E3a)

Source: `results/e3a_summary.csv` (mean ± population std over 3 seeds). Labels use the rule fixed in the task: A = AUROC ≥ 0.90; B = AUROC < 0.75 and attacker MMD² > null p95 at 1500; else mixed/unclear. Length confound = length AUROC ≥ 0.90. *len AUROC = max(AUROC, 1 − AUROC).

| dataset | maha AUROC | whitened shift | shift ctrl (benign) | spread ratio | MMD att/p95 50 | 200 | 1500 | len benign | len att | len AUROC* | label | length confound |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Query_efficent_med | 0.845 ± 0.008 | 6.83 ± 0.06 | 0.50 ± 0.02 | 0.865 ± 0.001 | 21.9 ± 0.9 | 83.9 ± 4.0 | 618.4 ± 36.9 | 229.7 ± 3.5 | 17.3 ± 0.0 | 0.579 ± 0.007 | mixed/unclear | False |
| model_leeching | 0.680 ± 0.005 | 14.79 ± 0.05 | 0.51 ± 0.01 | 0.558 ± 0.000 | 35.3 ± 1.1 | 147.4 ± 5.9 | 1080.4 ± 32.3 | 10.5 ± 0.1 | 193.1 ± 0.0 | 1.000 ± 0.000 | B | True |
| Meaeq_HATESPEECH | 0.888 ± 0.002 | 4.62 ± 0.02 | 0.52 ± 0.01 | 0.994 ± 0.000 | 16.8 ± 0.5 | 62.0 ± 1.1 | 461.6 ± 11.6 | 18.5 ± 0.2 | 23.3 ± 0.0 | 0.614 ± 0.002 | mixed/unclear | False |
| Meaeq_AGNEWS | 0.838 ± 0.002 | 4.09 ± 0.02 | 0.51 ± 0.03 | 1.011 ± 0.001 | 7.2 ± 0.3 | 29.8 ± 0.2 | 223.6 ± 3.2 | 30.8 ± 0.1 | 19.2 ± 0.0 | 0.833 ± 0.004 | mixed/unclear | False |
| Meaeq_SST-2 | 0.946 ± 0.000 | 8.19 ± 0.05 | 0.51 ± 0.02 | 0.951 ± 0.001 | 19.3 ± 0.9 | 84.4 ± 4.2 | 603.5 ± 25.9 | 9.8 ± 0.0 | 33.4 ± 0.0 | 0.919 ± 0.001 | A | True |
| Meaeq_IMDB | 0.999 ± 0.000 | 18.01 ± 0.20 | 0.51 ± 0.02 | 1.477 ± 0.001 | 26.1 ± 0.4 | 97.7 ± 4.3 | 772.5 ± 28.0 | 232.9 ± 3.5 | 33.0 ± 0.0 | 0.990 ± 0.001 | A | True |
| ME_BERT_sst2_random | 0.962 ± 0.000 | 9.21 ± 0.02 | 0.20 ± 0.01 | 0.925 ± 0.000 | 19.7 ± 1.0 | 83.0 ± 3.3 | 609.5 ± 29.1 | 9.5 ± 0.0 | 30.5 ± 0.0 | 0.852 ± 0.001 | A | False |
| ME_BERT_sst2_wiki | 0.952 ± 0.000 | 5.62 ± 0.01 | 0.20 ± 0.01 | 1.131 ± 0.000 | 13.5 ± 0.7 | 55.4 ± 2.0 | 408.9 ± 19.3 | 9.5 ± 0.0 | 22.6 ± 0.0 | 0.860 ± 0.001 | A | False |
| ME_BERT_squad_random | 0.853 ± 0.002 | 11.59 ± 0.02 | 0.17 ± 0.01 | 0.564 ± 0.000 | 21.0 ± 0.5 | 83.9 ± 3.2 | 619.4 ± 33.0 | 131.9 ± 0.0 | 127.7 ± 0.0 | 0.544 ± 0.000 | mixed/unclear | False |
| ME_BERT_squad_wiki | 0.596 ± 0.002 | 2.87 ± 0.00 | 0.17 ± 0.01 | 0.930 ± 0.000 | 3.7 ± 0.2 | 14.8 ± 0.7 | 107.6 ± 5.8 | 131.9 ± 0.0 | 128.6 ± 0.0 | 0.537 ± 0.000 | B | False |
| ME_BERT_boolq_random | 0.822 ± 0.008 | 11.62 ± 0.03 | 0.54 ± 0.01 | 0.485 ± 0.000 | 20.7 ± 1.2 | 78.2 ± 2.3 | 563.2 ± 34.3 | 102.8 ± 0.3 | 127.5 ± 0.0 | 0.625 ± 0.004 | mixed/unclear | False |
| ME_BERT_boolq_wiki | 0.590 ± 0.009 | 3.15 ± 0.01 | 0.54 ± 0.01 | 0.923 ± 0.000 | 3.6 ± 0.2 | 14.1 ± 0.7 | 101.1 ± 6.3 | 102.8 ± 0.3 | 129.7 ± 0.0 | 0.632 ± 0.004 | B | False |
| ME_BERT_mnli_random | 0.729 ± 0.001 | 7.61 ± 0.01 | 0.08 ± 0.00 | 0.731 ± 0.000 | 17.3 ± 0.9 | 66.0 ± 3.0 | 492.1 ± 8.5 | 31.8 ± 0.1 | 63.1 ± 0.0 | 0.761 ± 0.000 | B | False |
| ME_BERT_mnli_wiki | 0.554 ± 0.001 | 4.12 ± 0.00 | 0.08 ± 0.00 | 0.803 ± 0.000 | 8.2 ± 0.6 | 30.9 ± 1.3 | 230.9 ± 4.1 | 31.8 ± 0.1 | 47.0 ± 0.0 | 0.738 ± 0.001 | B | False |

- **A**: Meaeq_SST-2, Meaeq_IMDB, ME_BERT_sst2_random, ME_BERT_sst2_wiki
- **B**: model_leeching, ME_BERT_squad_wiki, ME_BERT_boolq_wiki, ME_BERT_mnli_random, ME_BERT_mnli_wiki
- **mixed/unclear**: Query_efficent_med, Meaeq_HATESPEECH, Meaeq_AGNEWS, ME_BERT_squad_random, ME_BERT_boolq_random
- **length confound**: model_leeching, Meaeq_SST-2, Meaeq_IMDB

Figures (seed 42): [Query_efficent_med](figures/e3a_Query_efficent_med.png), [model_leeching](figures/e3a_model_leeching.png), [Meaeq_HATESPEECH](figures/e3a_Meaeq_HATESPEECH.png), [Meaeq_AGNEWS](figures/e3a_Meaeq_AGNEWS.png), [Meaeq_SST-2](figures/e3a_Meaeq_SST-2.png), [Meaeq_IMDB](figures/e3a_Meaeq_IMDB.png), [ME_BERT_sst2_random](figures/e3a_ME_BERT_sst2_random.png), [ME_BERT_sst2_wiki](figures/e3a_ME_BERT_sst2_wiki.png), [ME_BERT_squad_random](figures/e3a_ME_BERT_squad_random.png), [ME_BERT_squad_wiki](figures/e3a_ME_BERT_squad_wiki.png), [ME_BERT_boolq_random](figures/e3a_ME_BERT_boolq_random.png), [ME_BERT_boolq_wiki](figures/e3a_ME_BERT_boolq_wiki.png), [ME_BERT_mnli_random](figures/e3a_ME_BERT_mnli_random.png), [ME_BERT_mnli_wiki](figures/e3a_ME_BERT_mnli_wiki.png)

**What the figures and table show.** Pure attacker batches exceed the benign-vs-benign null 95th percentile in every dataset at every batch size, including 50 (smallest mean ratio 3.6, ME_BERT_boolq_wiki). Per-query Mahalanobis AUROC ranges from 0.554 to 0.999, so per-query separation varies far more across datasets than batch-level MMD separation does. The datasets labelled B still have a whitened mean shift of 2.87–14.79, against 0.08–0.54 for benign held-out vs benign fit, so in this measurement their centres are not the same as the benign centre; low AUROC does not imply zero mean shift. Spread ratios range from 0.49 to 1.48; values below 1 mean the attacker queries are more concentrated than benign queries. In the PCA panels the attacker points lie inside the benign cloud for most datasets; two principal components explain only a small share of the benign variance (see each panel's axis labels), so overlap in 2-D does not show overlap in 384-D.

## 3. Part B - reproduction at window 1500

Our runs vs the authors' stored runs in `third_party/.../experiment_result/main/seed=*/` (`e3_baselines/results/e3b_repro_1500.csv`). Differences in percentage points over benign_fpr and 5/10/25/50/100pct_tpr.

| method | runs at 1500 | compared | no stored result | exact match | largest |diff| (pp) | worst run |
|---|---|---|---|---|---|---|
| MMD | 42 | 42 | 0 | 42 | 0.0 | ME_BERT_boolq_random seed 1 |
| Mahalanobis | 42 | 42 | 0 | 42 | 0.0 | ME_BERT_boolq_random seed 1 |
| PRADA | 42 | 42 | 0 | 42 | 0.0 | ME_BERT_boolq_random seed 1 |
| SEAT | 42 | 42 | 0 | 42 | 0.0 | ME_BERT_boolq_random seed 1 |
| PseudoEnergy | 42 | 0 | 42 | 0 | N/A | N/A |
| CAP | 0 | 0 | 0 | 0 | N/A | N/A |
| DATE | 5 | 5 | 0 | 1 | 10.000000000000002 | Query_efficent_med seed 1 |

DATE tolerance gate (student's decision: 3-seed mean within 2 × stored std + 0.05 pp, `e3b_repro_means_1500.csv`):

| dataset | within tolerance | metrics outside |
|---|---|---|
| Query_efficent_med | True | - |

PseudoEnergy has no stored main-experiment runs, so it cannot be compared.

## 4. Part B - every window (mean ± std over seeds, %)

Xpct_tpr = detection rate on windows where X% of the queries come from the attacker; benign_fpr = share of purely benign windows flagged. Not TPR at fixed FPR. `-` = not run. Source: `e3_baselines/results/e3b_means.csv`.

Figures (`experiments/e3_baselines/plot_e3b.py`, from `e3b_means.csv`; one panel per dataset, Part A label in brackets, band = ±1 std; DATE drawn as separate markers because it has only windows 1500 and 50):

![e3b_10pct_tpr_vs_window](../e3_baselines/figures/e3b_10pct_tpr_vs_window.png)
![e3b_5pct_tpr_vs_window](../e3_baselines/figures/e3b_5pct_tpr_vs_window.png)
![e3b_benign_fpr_vs_window](../e3_baselines/figures/e3b_benign_fpr_vs_window.png)

**Attacker fractions actually used.** Every detector computes the attacker count as `int(round(bs × ratio))`, clamped to [1, bs − 1] (e.g. `MMD_detection/mmd_detector_gpu.py:340`, `Mahalanobis/mahalanobis_detector.py:329`, `DATE/date_detector.py:412`). Python rounds .5 to the even integer. Windows whose actual attacker share differs from the requested one, read from every run's `batch_scores.csv` (`e3_baselines/results/e3b_attacker_counts.csv`):

| method | window | requested % | attacker queries | actual % |
|---|---|---|---|---|
| MMD | 50 | 5 | 2 | 4 |
| MMD | 50 | 25 | 12 | 24 |

### Window 1500

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 0.0 ± 0.0 | 33.3 ± 47.1 | 2.7 ± 3.8 | 0.7 ± 0.9 | 11.3 ± 13.2 | 18.7 ± 23.6 |
| model_leeching | 0.0 ± 0.0 | 36.0 ± 45.3 | 2.7 ± 2.5 | 6.0 ± 7.1 | 1.3 ± 0.9 | 48.0 ± 48.0 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.3 ± 4.1 | 5.3 ± 2.5 | 0.0 ± 0.0 | - |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 0.7 ± 0.9 | 40.7 ± 29.0 | 44.0 ± 30.2 | 0.0 ± 0.0 | - |
| Meaeq_SST-2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.3 ± 1.9 | 41.3 ± 29.5 | 11.3 ± 14.6 | - |
| Meaeq_IMDB | 1.3 ± 1.9 | 12.7 ± 17.9 | 4.0 ± 4.3 | 23.3 ± 27.5 | 33.3 ± 24.5 | - |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 3.3 ± 1.9 | 7.3 ± 4.1 | 12.0 ± 3.3 | 7.3 ± 7.7 | - |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 | 3.3 ± 1.9 | 7.3 ± 4.1 | 12.0 ± 3.3 | 7.3 ± 7.7 | - |
| ME_BERT_squad_random | 0.0 ± 0.0 | 15.3 ± 3.8 | 5.3 ± 4.1 | 18.0 ± 5.9 | 26.0 ± 14.1 | - |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 15.3 ± 3.8 | 5.3 ± 4.1 | 18.0 ± 5.9 | 26.0 ± 14.1 | - |
| ME_BERT_boolq_random | 0.0 ± 0.0 | 34.7 ± 46.2 | 3.3 ± 1.9 | 0.0 ± 0.0 | 30.7 ± 43.4 | - |
| ME_BERT_boolq_wiki | 0.0 ± 0.0 | 34.7 ± 46.2 | 3.3 ± 1.9 | 0.0 ± 0.0 | 30.7 ± 43.4 | - |
| ME_BERT_mnli_random | 0.7 ± 0.9 | 4.7 ± 3.8 | 6.7 ± 4.1 | 4.7 ± 3.4 | 7.3 ± 2.5 | - |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 4.7 ± 3.8 | 6.7 ± 4.1 | 4.7 ± 3.4 | 7.3 ± 2.5 | - |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 46.7 ± 37.0 | 33.3 ± 47.1 | 16.7 ± 11.1 | 22.0 ± 19.3 | 30.7 ± 17.2 | 18.0 ± 15.0 |
| model_leeching | 100.0 ± 0.0 | 50.0 ± 35.6 | 2.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 91.0 ± 9.0 |
| Meaeq_HATESPEECH | 54.0 ± 21.6 | 99.3 ± 0.9 | 12.0 ± 9.1 | 46.7 ± 32.1 | 41.3 ± 36.0 | - |
| Meaeq_AGNEWS | 28.0 ± 27.9 | 98.7 ± 0.9 | 34.7 ± 30.9 | 38.7 ± 43.6 | 22.7 ± 22.9 | - |
| Meaeq_SST-2 | 94.7 ± 7.5 | 100.0 ± 0.0 | 8.7 ± 8.4 | 24.7 ± 33.5 | 98.0 ± 2.8 | - |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 37.3 ± 36.4 | 100.0 ± 0.0 | - |
| ME_BERT_sst2_random | 88.0 ± 4.3 | 100.0 ± 0.0 | 10.7 ± 2.5 | 51.3 ± 15.4 | 78.7 ± 8.4 | - |
| ME_BERT_sst2_wiki | 52.7 ± 5.7 | 100.0 ± 0.0 | 27.3 ± 2.5 | 52.0 ± 15.7 | 100.0 ± 0.0 | - |
| ME_BERT_squad_random | 86.0 ± 4.3 | 89.3 ± 8.1 | 9.3 ± 3.8 | 13.3 ± 6.2 | 35.3 ± 15.4 | - |
| ME_BERT_squad_wiki | 4.0 ± 4.3 | 26.0 ± 13.4 | 11.3 ± 0.9 | 18.0 ± 9.9 | 20.0 ± 13.4 | - |
| ME_BERT_boolq_random | 90.7 ± 10.5 | 92.0 ± 9.9 | 10.0 ± 12.8 | 8.7 ± 4.1 | 83.3 ± 13.1 | - |
| ME_BERT_boolq_wiki | 4.0 ± 4.3 | 38.0 ± 44.2 | 12.0 ± 12.8 | 7.3 ± 3.4 | 29.3 ± 41.5 | - |
| ME_BERT_mnli_random | 65.3 ± 7.5 | 50.7 ± 10.6 | 6.7 ± 5.2 | 8.7 ± 1.9 | 4.7 ± 0.9 | - |
| ME_BERT_mnli_wiki | 11.3 ± 3.8 | 9.3 ± 5.7 | 2.7 ± 2.5 | 15.3 ± 2.5 | 12.0 ± 5.7 | - |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 85.3 ± 14.3 | 7.3 ± 5.7 | 59.3 ± 26.2 | 38.0 ± 19.3 | 55.3 ± 36.7 |
| model_leeching | 100.0 ± 0.0 | 85.3 ± 10.5 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 46.0 ± 24.7 | 79.3 ± 29.2 | 99.3 ± 0.9 | - |
| Meaeq_AGNEWS | 99.3 ± 0.9 | 100.0 ± 0.0 | 32.0 ± 34.6 | 72.0 ± 26.7 | 75.3 ± 23.3 | - |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 14.0 ± 14.2 | 58.7 ± 31.1 | 100.0 ± 0.0 | - |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 55.3 ± 40.5 | 100.0 ± 0.0 | - |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.7 ± 0.9 | 92.0 ± 5.7 | 100.0 ± 0.0 | - |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 48.0 ± 8.6 | 94.0 ± 5.7 | 100.0 ± 0.0 | - |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 19.3 ± 3.4 | 88.0 ± 6.5 | 50.7 ± 16.5 | - |
| ME_BERT_squad_wiki | 60.7 ± 5.7 | 36.0 ± 15.6 | 22.0 ± 1.6 | 19.3 ± 10.4 | 17.3 ± 13.6 | - |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 26.0 ± 27.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| ME_BERT_boolq_wiki | 51.3 ± 26.4 | 41.3 ± 42.0 | 26.7 ± 30.7 | 45.3 ± 5.7 | 28.7 ± 40.5 | - |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 96.0 ± 1.6 | 4.7 ± 2.5 | 12.0 ± 1.6 | 1.3 ± 1.9 | - |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 21.3 ± 14.3 | 2.7 ± 2.5 | 28.0 ± 4.3 | 22.7 ± 9.0 | - |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 100.0 ± 0.0 | 34.0 ± 2.8 | 100.0 ± 0.0 | 70.7 ± 12.3 | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 | 100.0 ± 0.0 | 92.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| Meaeq_AGNEWS | 100.0 ± 0.0 | 100.0 ± 0.0 | 22.0 ± 22.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 32.7 ± 17.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 16.0 ± 2.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 68.7 ± 10.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 78.0 ± 4.9 | 100.0 ± 0.0 | 72.0 ± 17.7 | - |
| ME_BERT_squad_wiki | 100.0 ± 0.0 | 61.3 ± 19.1 | 82.0 ± 5.7 | 12.7 ± 5.0 | 2.7 ± 1.9 | - |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 91.3 ± 6.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | - |
| ME_BERT_boolq_wiki | 100.0 ± 0.0 | 68.0 ± 25.4 | 92.7 ± 5.2 | 100.0 ± 0.0 | 24.0 ± 33.9 | - |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 3.3 ± 3.4 | 92.7 ± 2.5 | 0.0 ± 0.0 | - |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 57.3 ± 12.3 | 2.0 ± 1.6 | 99.3 ± 0.9 | 73.3 ± 8.4 | - |

### Window 1000

**benign_fpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 0.7 ± 0.9 |
| model_leeching | 0.0 ± 0.0 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 |
| Meaeq_AGNEWS | 0.7 ± 0.9 |
| Meaeq_SST-2 | 0.0 ± 0.0 |
| Meaeq_IMDB | 0.7 ± 0.9 |
| ME_BERT_sst2_random | 0.0 ± 0.0 |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 |
| ME_BERT_squad_random | 0.7 ± 0.9 |
| ME_BERT_squad_wiki | 0.7 ± 0.9 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**5pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 24.0 ± 24.1 |
| model_leeching | 97.3 ± 2.5 |
| Meaeq_HATESPEECH | 23.3 ± 13.9 |
| Meaeq_AGNEWS | 14.0 ± 11.4 |
| Meaeq_SST-2 | 58.7 ± 7.5 |
| Meaeq_IMDB | 72.0 ± 25.5 |
| ME_BERT_sst2_random | 46.0 ± 5.7 |
| ME_BERT_sst2_wiki | 26.0 ± 5.7 |
| ME_BERT_squad_random | 36.7 ± 5.7 |
| ME_BERT_squad_wiki | 1.3 ± 1.9 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**10pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 90.0 ± 14.1 |
| Meaeq_SST-2 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 99.3 ± 0.9 |
| ME_BERT_squad_random | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 28.7 ± 13.3 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**25pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 100.0 ± 0.0 |
| Meaeq_SST-2 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 100.0 ± 0.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

### Window 500

**benign_fpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 0.7 ± 0.9 |
| model_leeching | 0.0 ± 0.0 |
| Meaeq_HATESPEECH | 1.3 ± 1.9 |
| Meaeq_AGNEWS | 0.0 ± 0.0 |
| Meaeq_SST-2 | 0.0 ± 0.0 |
| Meaeq_IMDB | 1.3 ± 1.9 |
| ME_BERT_sst2_random | 0.7 ± 0.9 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 |
| ME_BERT_squad_random | 1.3 ± 0.9 |
| ME_BERT_squad_wiki | 1.3 ± 0.9 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**5pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 5.3 ± 6.2 |
| model_leeching | 38.0 ± 8.6 |
| Meaeq_HATESPEECH | 6.0 ± 2.8 |
| Meaeq_AGNEWS | 4.0 ± 2.8 |
| Meaeq_SST-2 | 14.7 ± 5.0 |
| Meaeq_IMDB | 8.7 ± 4.1 |
| ME_BERT_sst2_random | 2.0 ± 0.0 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 |
| ME_BERT_squad_random | 4.7 ± 2.5 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**10pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 94.0 ± 4.3 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 76.7 ± 11.1 |
| Meaeq_AGNEWS | 34.0 ± 18.8 |
| Meaeq_SST-2 | 98.0 ± 2.8 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 82.7 ± 1.9 |
| ME_BERT_squad_random | 99.3 ± 0.9 |
| ME_BERT_squad_wiki | 7.3 ± 2.5 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**25pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 100.0 ± 0.0 |
| Meaeq_SST-2 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 98.0 ± 1.6 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

### Window 200

**benign_fpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 1.3 ± 1.9 |
| model_leeching | 0.7 ± 0.9 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 |
| Meaeq_AGNEWS | 0.0 ± 0.0 |
| Meaeq_SST-2 | 0.7 ± 0.9 |
| Meaeq_IMDB | 1.3 ± 0.9 |
| ME_BERT_sst2_random | 0.7 ± 0.9 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 |
| ME_BERT_squad_random | 0.0 ± 0.0 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**5pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 3.3 ± 3.4 |
| model_leeching | 2.7 ± 1.9 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 |
| Meaeq_AGNEWS | 0.7 ± 0.9 |
| Meaeq_SST-2 | 2.0 ± 1.6 |
| Meaeq_IMDB | 4.0 ± 3.3 |
| ME_BERT_sst2_random | 1.3 ± 1.9 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 |
| ME_BERT_squad_random | 0.7 ± 0.9 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**10pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 20.0 ± 9.8 |
| model_leeching | 80.0 ± 4.9 |
| Meaeq_HATESPEECH | 9.3 ± 2.5 |
| Meaeq_AGNEWS | 4.0 ± 0.0 |
| Meaeq_SST-2 | 26.7 ± 7.7 |
| Meaeq_IMDB | 28.7 ± 5.2 |
| ME_BERT_sst2_random | 24.7 ± 7.5 |
| ME_BERT_sst2_wiki | 8.7 ± 0.9 |
| ME_BERT_squad_random | 20.7 ± 6.2 |
| ME_BERT_squad_wiki | 4.0 ± 0.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**25pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 98.0 ± 1.6 |
| Meaeq_SST-2 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 40.0 ± 6.0 |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

### Window 100

**benign_fpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 0.7 ± 0.9 |
| model_leeching | 0.0 ± 0.0 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 |
| Meaeq_AGNEWS | 1.3 ± 0.9 |
| Meaeq_SST-2 | 1.3 ± 1.9 |
| Meaeq_IMDB | 1.3 ± 0.9 |
| ME_BERT_sst2_random | 1.3 ± 0.9 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 |
| ME_BERT_squad_random | 0.0 ± 0.0 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**5pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 0.7 ± 0.9 |
| model_leeching | 1.3 ± 0.9 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 |
| Meaeq_AGNEWS | 0.7 ± 0.9 |
| Meaeq_SST-2 | 0.0 ± 0.0 |
| Meaeq_IMDB | 4.0 ± 1.6 |
| ME_BERT_sst2_random | 0.7 ± 0.9 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 |
| ME_BERT_squad_random | 2.0 ± 1.6 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**10pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 6.0 ± 2.8 |
| model_leeching | 13.3 ± 6.6 |
| Meaeq_HATESPEECH | 3.3 ± 0.9 |
| Meaeq_AGNEWS | 1.3 ± 0.9 |
| Meaeq_SST-2 | 6.7 ± 2.5 |
| Meaeq_IMDB | 6.7 ± 1.9 |
| ME_BERT_sst2_random | 8.0 ± 1.6 |
| ME_BERT_sst2_wiki | 6.7 ± 2.5 |
| ME_BERT_squad_random | 4.0 ± 1.6 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**25pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 92.0 ± 3.3 |
| Meaeq_AGNEWS | 28.0 ± 7.5 |
| Meaeq_SST-2 | 99.3 ± 0.9 |
| Meaeq_IMDB | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 96.0 ± 1.6 |
| ME_BERT_squad_random | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

### Window 50

**benign_fpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 1.3 ± 1.9 |
| model_leeching | 0.0 ± 0.0 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 |
| Meaeq_AGNEWS | 0.0 ± 0.0 |
| Meaeq_SST-2 | 1.3 ± 0.9 |
| Meaeq_IMDB | 1.3 ± 1.9 |
| ME_BERT_sst2_random | 1.3 ± 0.9 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 |
| ME_BERT_squad_random | 0.0 ± 0.0 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**5pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 0.0 ± 0.0 |
| model_leeching | 0.0 ± 0.0 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 |
| Meaeq_AGNEWS | 0.0 ± 0.0 |
| Meaeq_SST-2 | 0.0 ± 0.0 |
| Meaeq_IMDB | 2.0 ± 1.6 |
| ME_BERT_sst2_random | 0.7 ± 0.9 |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 |
| ME_BERT_squad_random | 1.3 ± 0.9 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**10pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 1.3 ± 1.9 |
| model_leeching | 4.0 ± 1.6 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 |
| Meaeq_AGNEWS | 0.0 ± 0.0 |
| Meaeq_SST-2 | 2.7 ± 3.8 |
| Meaeq_IMDB | 4.0 ± 0.0 |
| ME_BERT_sst2_random | 0.0 ± 0.0 |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 |
| ME_BERT_squad_random | 0.7 ± 0.9 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

**25pct_tpr**

| dataset | MMD |
|---|---|
| Query_efficent_med | 49.3 ± 0.9 |
| model_leeching | 99.3 ± 0.9 |
| Meaeq_HATESPEECH | 32.7 ± 3.4 |
| Meaeq_AGNEWS | 7.3 ± 1.9 |
| Meaeq_SST-2 | 49.3 ± 5.0 |
| Meaeq_IMDB | 88.0 ± 5.9 |
| ME_BERT_sst2_random | 55.3 ± 0.9 |
| ME_BERT_sst2_wiki | 25.3 ± 6.6 |
| ME_BERT_squad_random | 58.7 ± 7.7 |
| ME_BERT_squad_wiki | - |
| ME_BERT_boolq_random | - |
| ME_BERT_boolq_wiki | - |
| ME_BERT_mnli_random | - |
| ME_BERT_mnli_wiki | - |

## 5. Smallest window per dataset and method

Smallest window with mean 10pct_tpr ≥ 90 and mean benign_fpr ≤ 5 (all 3 seeds present). `none` = no tested window passes; `-` = not run. DATE was tested at 1500 and 50 only, so its entry can only be 1500, 50 or none. Source: `e3_baselines/results/e3b_smallest_window.csv`.

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 500 | none | none | none | none | none |
| model_leeching | 500 | none | none | none | 1500 | - |
| Meaeq_HATESPEECH | 1000 | 1500 | none | none | 1500 | - |
| Meaeq_AGNEWS | 1000 | 1500 | none | none | none | - |
| Meaeq_SST-2 | 500 | 1500 | none | none | none | - |
| Meaeq_IMDB | 500 | none | 1500 | none | none | - |
| ME_BERT_sst2_random | 500 | 1500 | none | none | none | - |
| ME_BERT_sst2_wiki | 1000 | 1500 | none | none | none | - |
| ME_BERT_squad_random | 500 | none | none | none | none | - |
| ME_BERT_squad_wiki | none | none | none | none | none | - |
| ME_BERT_boolq_random | 1500 | none | none | 1500 | none | - |
| ME_BERT_boolq_wiki | none | none | none | none | none | - |
| ME_BERT_mnli_random | 1500 | 1500 | none | none | none | - |
| ME_BERT_mnli_wiki | 1500 | none | none | none | none | - |

## 6. Link between Part A and Part B

Rule fixed before the sweep results (docs/decisions.md): winners = method(s) with the smallest passing window. A → Mahalanobis among the winners; B → MMD among the winners and Mahalanobis not; mixed → no prediction. DATE is included only where it was run; because it was tested only at 1500 and 50, a DATE pass at 1500 is compared as 1500.

| dataset | label | smallest passing window | winner(s) | prediction |
|---|---|---|---|---|
| Query_efficent_med | mixed/unclear | 500 | MMD | n/a |
| model_leeching | B | 500 | MMD | agree |
| Meaeq_HATESPEECH | mixed/unclear | 1000 | MMD | n/a |
| Meaeq_AGNEWS | mixed/unclear | 1000 | MMD | n/a |
| Meaeq_SST-2 | A | 500 | MMD | disagree |
| Meaeq_IMDB | A | 500 | MMD | disagree |
| ME_BERT_sst2_random | A | 500 | MMD | disagree |
| ME_BERT_sst2_wiki | A | 1000 | MMD | disagree |
| ME_BERT_squad_random | mixed/unclear | 500 | MMD | n/a |
| ME_BERT_squad_wiki | B | none | none | disagree |
| ME_BERT_boolq_random | mixed/unclear | 1500 | MMD, SEAT | n/a |
| ME_BERT_boolq_wiki | B | none | none | disagree |
| ME_BERT_mnli_random | B | 1500 | MMD, Mahalanobis | disagree |
| ME_BERT_mnli_wiki | B | 1500 | MMD | agree |

Agree: 2; disagree: 7; no prediction (mixed): 5.

## 7. Open questions and failures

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
  DATE was tested only at windows 1500 and 50, so its smallest passing window cannot be anything else.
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


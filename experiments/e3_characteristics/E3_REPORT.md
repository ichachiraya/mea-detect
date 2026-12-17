# E3 report - attacker-query characteristics and all-baseline comparison

Generated 2026-12-18 by `experiments/e3_characteristics/write_e3_report.py` from the result files; no number is typed by hand.

## 1. What was run

- Datasets: the 14 main pairs of `experiments/e1_window_size/run_e1.sh` (14 in Part A).
- Seeds: 1 20 42 (Part A figures: seed 42).
- Part A batch sizes (MMD panel): 50 200 1500.
- Part B methods and batch sizes: MMD 1500 1000 500 200 100 50; Mahalanobis 1500 1000 500 200 100 50; PRADA 1500 1000 500 200 100 50; SEAT 1500 1000 500 200 100 50; PseudoEnergy 1500 1000 500 200 100 50; DATE 1500 50.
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
| sweep | MMD | 4352 | 1.21 |
| sweep | Mahalanobis | 1280 | 0.36 |
| sweep_resume | MMD | 238 | 0.07 |
| sweep_resume | Mahalanobis | 205 | 0.06 |
| sweep_resume | PRADA | 513 | 0.14 |
| sweep_resume | SEAT | 1314 | 0.36 |
| sweep_resume | PseudoEnergy | 3209 | 0.89 |
| repro1500_date_resume | DATE | 70856 | 19.68 |
| repro1500_date_resume2 | DATE | 449 | 0.12 |
| sweep_date | DATE | 31512 | 8.75 |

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
| DATE | 42 | 42 | 0 | 3 | 100.0 | Meaeq_HATESPEECH seed 1 |

DATE tolerance gate (student's decision: 3-seed mean within 2 × stored std + 0.05 pp, `e3b_repro_means_1500.csv`):

| dataset | within tolerance | metrics outside |
|---|---|---|
| Query_efficent_med | True | - |
| model_leeching | True | - |
| Meaeq_HATESPEECH | False | 100pct_tpr |
| Meaeq_AGNEWS | True | - |
| Meaeq_SST-2 | True | - |
| Meaeq_IMDB | True | - |
| ME_BERT_sst2_random | False | 25pct_tpr 50pct_tpr |
| ME_BERT_sst2_wiki | False | 25pct_tpr 50pct_tpr |
| ME_BERT_squad_random | True | - |
| ME_BERT_squad_wiki | True | - |
| ME_BERT_boolq_random | True | - |
| ME_BERT_boolq_wiki | True | - |
| ME_BERT_mnli_random | False | benign_fpr |
| ME_BERT_mnli_wiki | False | 5pct_tpr |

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
| Mahalanobis | 50 | 5 | 2 | 4 |
| Mahalanobis | 50 | 25 | 12 | 24 |
| PRADA | 50 | 5 | 2 | 4 |
| PRADA | 50 | 25 | 12 | 24 |
| SEAT | 50 | 5 | 2 | 4 |
| SEAT | 50 | 25 | 12 | 24 |
| PseudoEnergy | 50 | 5 | 2 | 4 |
| PseudoEnergy | 50 | 25 | 12 | 24 |
| DATE | 50 | 5 | 2 | 4 |
| DATE | 50 | 25 | 12 | 24 |

### Window 1500

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 0.0 ± 0.0 | 33.3 ± 47.1 | 2.7 ± 3.8 | 0.7 ± 0.9 | 11.3 ± 13.2 | 18.7 ± 23.6 |
| model_leeching | 0.0 ± 0.0 | 36.0 ± 45.3 | 2.7 ± 2.5 | 6.0 ± 7.1 | 1.3 ± 0.9 | 32.0 ± 45.3 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.3 ± 4.1 | 5.3 ± 2.5 | 0.0 ± 0.0 | 33.3 ± 26.2 |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 0.7 ± 0.9 | 40.7 ± 29.0 | 44.0 ± 30.2 | 0.0 ± 0.0 | 2.0 ± 2.8 |
| Meaeq_SST-2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.3 ± 1.9 | 41.3 ± 29.5 | 11.3 ± 14.6 | 0.7 ± 0.9 |
| Meaeq_IMDB | 1.3 ± 1.9 | 12.7 ± 17.9 | 4.0 ± 4.3 | 23.3 ± 27.5 | 33.3 ± 24.5 | 16.0 ± 19.9 |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 3.3 ± 1.9 | 7.3 ± 4.1 | 12.0 ± 3.3 | 7.3 ± 7.7 | 8.0 ± 1.6 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 | 3.3 ± 1.9 | 7.3 ± 4.1 | 12.0 ± 3.3 | 7.3 ± 7.7 | 8.0 ± 1.6 |
| ME_BERT_squad_random | 0.0 ± 0.0 | 15.3 ± 3.8 | 5.3 ± 4.1 | 18.0 ± 5.9 | 26.0 ± 14.1 | 6.0 ± 3.3 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 15.3 ± 3.8 | 5.3 ± 4.1 | 18.0 ± 5.9 | 26.0 ± 14.1 | 5.3 ± 4.1 |
| ME_BERT_boolq_random | 0.0 ± 0.0 | 34.7 ± 46.2 | 3.3 ± 1.9 | 0.0 ± 0.0 | 30.7 ± 43.4 | 25.3 ± 18.0 |
| ME_BERT_boolq_wiki | 0.0 ± 0.0 | 34.7 ± 46.2 | 3.3 ± 1.9 | 0.0 ± 0.0 | 30.7 ± 43.4 | 28.0 ± 18.2 |
| ME_BERT_mnli_random | 0.7 ± 0.9 | 4.7 ± 3.8 | 6.7 ± 4.1 | 4.7 ± 3.4 | 7.3 ± 2.5 | 9.3 ± 2.5 |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 4.7 ± 3.8 | 6.7 ± 4.1 | 4.7 ± 3.4 | 7.3 ± 2.5 | 9.3 ± 2.5 |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 46.7 ± 37.0 | 33.3 ± 47.1 | 16.7 ± 11.1 | 22.0 ± 19.3 | 30.7 ± 17.2 | 18.0 ± 15.0 |
| model_leeching | 100.0 ± 0.0 | 50.0 ± 35.6 | 2.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 94.0 ± 8.5 |
| Meaeq_HATESPEECH | 54.0 ± 21.6 | 99.3 ± 0.9 | 12.0 ± 9.1 | 46.7 ± 32.1 | 41.3 ± 36.0 | 18.7 ± 14.8 |
| Meaeq_AGNEWS | 28.0 ± 27.9 | 98.7 ± 0.9 | 34.7 ± 30.9 | 38.7 ± 43.6 | 22.7 ± 22.9 | 20.7 ± 27.8 |
| Meaeq_SST-2 | 94.7 ± 7.5 | 100.0 ± 0.0 | 8.7 ± 8.4 | 24.7 ± 33.5 | 98.0 ± 2.8 | 5.3 ± 6.2 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 37.3 ± 36.4 | 100.0 ± 0.0 | 42.0 ± 38.0 |
| ME_BERT_sst2_random | 88.0 ± 4.3 | 100.0 ± 0.0 | 10.7 ± 2.5 | 51.3 ± 15.4 | 78.7 ± 8.4 | 12.0 ± 11.8 |
| ME_BERT_sst2_wiki | 52.7 ± 5.7 | 100.0 ± 0.0 | 27.3 ± 2.5 | 52.0 ± 15.7 | 100.0 ± 0.0 | 14.0 ± 9.1 |
| ME_BERT_squad_random | 86.0 ± 4.3 | 89.3 ± 8.1 | 9.3 ± 3.8 | 13.3 ± 6.2 | 35.3 ± 15.4 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 4.0 ± 4.3 | 26.0 ± 13.4 | 11.3 ± 0.9 | 18.0 ± 9.9 | 20.0 ± 13.4 | 26.0 ± 8.2 |
| ME_BERT_boolq_random | 90.7 ± 10.5 | 92.0 ± 9.9 | 10.0 ± 12.8 | 8.7 ± 4.1 | 83.3 ± 13.1 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 4.0 ± 4.3 | 38.0 ± 44.2 | 12.0 ± 12.8 | 7.3 ± 3.4 | 29.3 ± 41.5 | 53.3 ± 36.1 |
| ME_BERT_mnli_random | 65.3 ± 7.5 | 50.7 ± 10.6 | 6.7 ± 5.2 | 8.7 ± 1.9 | 4.7 ± 0.9 | 46.7 ± 22.2 |
| ME_BERT_mnli_wiki | 11.3 ± 3.8 | 9.3 ± 5.7 | 2.7 ± 2.5 | 15.3 ± 2.5 | 12.0 ± 5.7 | 8.0 ± 4.3 |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 85.3 ± 14.3 | 7.3 ± 5.7 | 59.3 ± 26.2 | 38.0 ± 19.3 | 55.3 ± 36.7 |
| model_leeching | 100.0 ± 0.0 | 85.3 ± 10.5 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 46.0 ± 24.7 | 79.3 ± 29.2 | 99.3 ± 0.9 | 29.3 ± 21.0 |
| Meaeq_AGNEWS | 99.3 ± 0.9 | 100.0 ± 0.0 | 32.0 ± 34.6 | 72.0 ± 26.7 | 75.3 ± 23.3 | 42.7 ± 41.0 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 14.0 ± 14.2 | 58.7 ± 31.1 | 100.0 ± 0.0 | 15.3 ± 16.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 55.3 ± 40.5 | 100.0 ± 0.0 | 41.3 ± 41.6 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.7 ± 0.9 | 92.0 ± 5.7 | 100.0 ± 0.0 | 27.3 ± 19.7 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 48.0 ± 8.6 | 94.0 ± 5.7 | 100.0 ± 0.0 | 22.7 ± 13.9 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 19.3 ± 3.4 | 88.0 ± 6.5 | 50.7 ± 16.5 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 60.7 ± 5.7 | 36.0 ± 15.6 | 22.0 ± 1.6 | 19.3 ± 10.4 | 17.3 ± 13.6 | 66.7 ± 0.9 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 26.0 ± 27.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 51.3 ± 26.4 | 41.3 ± 42.0 | 26.7 ± 30.7 | 45.3 ± 5.7 | 28.7 ± 40.5 | 100.0 ± 0.0 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 96.0 ± 1.6 | 4.7 ± 2.5 | 12.0 ± 1.6 | 1.3 ± 1.9 | 92.0 ± 7.5 |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 21.3 ± 14.3 | 2.7 ± 2.5 | 28.0 ± 4.3 | 22.7 ± 9.0 | 9.3 ± 0.9 |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 100.0 ± 0.0 | 34.0 ± 2.8 | 100.0 ± 0.0 | 70.7 ± 12.3 | 100.0 ± 0.0 |
| model_leeching | 100.0 ± 0.0 | 100.0 ± 0.0 | 92.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 63.3 ± 31.1 |
| Meaeq_AGNEWS | 100.0 ± 0.0 | 100.0 ± 0.0 | 22.0 ± 22.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 90.0 ± 14.1 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 32.7 ± 17.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 51.3 ± 34.4 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 68.7 ± 40.1 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 16.0 ± 2.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 70.7 ± 37.2 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 68.7 ± 10.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 65.3 ± 39.2 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 78.0 ± 4.9 | 100.0 ± 0.0 | 72.0 ± 17.7 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 100.0 ± 0.0 | 61.3 ± 19.1 | 82.0 ± 5.7 | 12.7 ± 5.0 | 2.7 ± 1.9 | 100.0 ± 0.0 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 91.3 ± 6.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 100.0 ± 0.0 | 68.0 ± 25.4 | 92.7 ± 5.2 | 100.0 ± 0.0 | 24.0 ± 33.9 | 100.0 ± 0.0 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 3.3 ± 3.4 | 92.7 ± 2.5 | 0.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 57.3 ± 12.3 | 2.0 ± 1.6 | 99.3 ± 0.9 | 73.3 ± 8.4 | 38.0 ± 24.1 |

### Window 1000

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 0.7 ± 0.9 | 30.7 ± 43.4 | 3.3 ± 2.5 | 1.3 ± 1.9 | 7.3 ± 5.2 |
| model_leeching | 0.0 ± 0.0 | 68.7 ± 25.3 | 10.0 ± 5.9 | 9.3 ± 5.0 | 54.7 ± 27.5 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 23.3 ± 5.7 | 3.3 ± 2.5 | 9.3 ± 0.9 | 25.3 ± 20.5 |
| Meaeq_AGNEWS | 0.7 ± 0.9 | 52.0 ± 14.2 | 14.0 ± 13.0 | 24.7 ± 14.8 | 30.7 ± 21.6 |
| Meaeq_SST-2 | 0.0 ± 0.0 | 15.3 ± 9.8 | 4.0 ± 2.8 | 28.0 ± 18.4 | 76.7 ± 18.9 |
| Meaeq_IMDB | 0.7 ± 0.9 | 62.7 ± 27.8 | 6.0 ± 4.3 | 26.0 ± 21.4 | 92.7 ± 9.0 |
| ME_BERT_sst2_random | 0.0 ± 0.0 | 2.7 ± 2.5 | 8.7 ± 0.9 | 10.7 ± 1.9 | 2.7 ± 2.5 |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 | 2.7 ± 2.5 | 8.7 ± 0.9 | 10.7 ± 1.9 | 2.7 ± 2.5 |
| ME_BERT_squad_random | 0.7 ± 0.9 | 14.7 ± 5.0 | 8.0 ± 4.3 | 12.7 ± 3.8 | 24.0 ± 5.7 |
| ME_BERT_squad_wiki | 0.7 ± 0.9 | 14.7 ± 5.0 | 8.0 ± 4.3 | 12.7 ± 3.8 | 24.0 ± 5.7 |
| ME_BERT_boolq_random | 1.3 ± 1.9 | 34.0 ± 35.4 | 9.3 ± 11.8 | 6.7 ± 4.1 | 18.0 ± 25.5 |
| ME_BERT_boolq_wiki | 1.3 ± 1.9 | 34.0 ± 35.4 | 9.3 ± 11.8 | 6.7 ± 4.1 | 18.0 ± 25.5 |
| ME_BERT_mnli_random | 0.7 ± 0.9 | 6.7 ± 4.1 | 7.3 ± 3.8 | 10.0 ± 1.6 | 7.3 ± 3.8 |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 6.7 ± 4.1 | 7.3 ± 3.8 | 10.0 ± 1.6 | 7.3 ± 3.8 |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 24.0 ± 24.1 | 34.0 ± 46.7 | 15.3 ± 8.1 | 14.7 ± 9.0 | 20.0 ± 13.4 |
| model_leeching | 97.3 ± 2.5 | 93.3 ± 5.0 | 6.0 ± 2.8 | 98.0 ± 2.8 | 99.3 ± 0.9 |
| Meaeq_HATESPEECH | 23.3 ± 13.9 | 100.0 ± 0.0 | 9.3 ± 6.8 | 24.0 ± 15.6 | 87.3 ± 9.3 |
| Meaeq_AGNEWS | 14.0 ± 11.4 | 100.0 ± 0.0 | 16.7 ± 19.5 | 35.3 ± 38.7 | 73.3 ± 21.7 |
| Meaeq_SST-2 | 58.7 ± 7.5 | 100.0 ± 0.0 | 5.3 ± 2.5 | 14.0 ± 9.9 | 100.0 ± 0.0 |
| Meaeq_IMDB | 72.0 ± 25.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 28.0 ± 11.4 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 46.0 ± 5.7 | 100.0 ± 0.0 | 8.0 ± 8.5 | 36.0 ± 9.1 | 65.3 ± 6.8 |
| ME_BERT_sst2_wiki | 26.0 ± 5.7 | 99.3 ± 0.9 | 16.0 ± 7.1 | 37.3 ± 9.6 | 99.3 ± 0.9 |
| ME_BERT_squad_random | 36.7 ± 5.7 | 75.3 ± 5.2 | 4.0 ± 3.3 | 12.0 ± 2.8 | 32.7 ± 8.1 |
| ME_BERT_squad_wiki | 1.3 ± 1.9 | 23.3 ± 3.8 | 4.0 ± 1.6 | 18.7 ± 5.2 | 19.3 ± 7.5 |
| ME_BERT_boolq_random | 55.3 ± 31.9 | 75.3 ± 16.1 | 13.3 ± 11.8 | 8.0 ± 3.3 | 68.7 ± 23.3 |
| ME_BERT_boolq_wiki | 1.3 ± 0.9 | 39.3 ± 34.7 | 11.3 ± 10.5 | 8.0 ± 1.6 | 21.3 ± 30.2 |
| ME_BERT_mnli_random | 24.7 ± 6.8 | 30.7 ± 3.8 | 6.7 ± 2.5 | 16.0 ± 4.3 | 4.7 ± 3.8 |
| ME_BERT_mnli_wiki | 6.0 ± 1.6 | 8.0 ± 4.3 | 10.0 ± 3.3 | 14.7 ± 3.8 | 14.0 ± 5.7 |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 68.0 ± 24.1 | 13.3 ± 6.2 | 36.0 ± 14.1 | 28.0 ± 7.1 |
| model_leeching | 100.0 ± 0.0 | 100.0 ± 0.0 | 12.7 ± 7.4 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 28.7 ± 11.8 | 64.0 ± 22.7 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 90.0 ± 14.1 | 100.0 ± 0.0 | 18.7 ± 18.0 | 59.3 ± 30.1 | 94.7 ± 4.1 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 8.7 ± 6.6 | 48.0 ± 29.9 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 46.0 ± 29.4 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.7 ± 1.9 | 82.7 ± 10.4 | 98.7 ± 0.9 |
| ME_BERT_sst2_wiki | 99.3 ± 0.9 | 100.0 ± 0.0 | 26.7 ± 3.4 | 84.7 ± 10.5 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 98.7 ± 0.9 | 12.0 ± 3.3 | 67.3 ± 7.4 | 38.7 ± 14.8 |
| ME_BERT_squad_wiki | 28.7 ± 13.3 | 25.3 ± 10.6 | 10.7 ± 1.9 | 20.0 ± 12.3 | 14.0 ± 7.1 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 98.0 ± 1.6 | 25.3 ± 23.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 25.3 ± 16.5 | 34.7 ± 33.5 | 24.7 ± 21.0 | 38.0 ± 6.5 | 16.0 ± 22.6 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 79.3 ± 9.8 | 6.0 ± 2.8 | 8.7 ± 1.9 | 4.0 ± 3.3 |
| ME_BERT_mnli_wiki | 78.7 ± 6.6 | 19.3 ± 8.1 | 3.3 ± 2.5 | 15.3 ± 3.8 | 25.3 ± 10.6 |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 100.0 ± 0.0 | 19.3 ± 6.2 | 94.7 ± 4.1 | 50.7 ± 7.7 |
| model_leeching | 100.0 ± 0.0 | 100.0 ± 0.0 | 62.7 ± 6.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 100.0 ± 0.0 | 100.0 ± 0.0 | 10.0 ± 9.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 9.3 ± 6.2 | 99.3 ± 0.9 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.3 ± 3.8 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 19.3 ± 7.4 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 16.7 ± 3.4 | 100.0 ± 0.0 | 64.0 ± 16.6 |
| ME_BERT_squad_wiki | 100.0 ± 0.0 | 47.3 ± 11.5 | 24.0 ± 4.3 | 20.0 ± 8.6 | 4.0 ± 5.7 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 84.0 ± 9.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 100.0 ± 0.0 | 57.3 ± 21.9 | 80.0 ± 10.2 | 95.3 ± 5.2 | 7.3 ± 10.4 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 10.7 ± 4.1 | 83.3 ± 0.9 | 0.7 ± 0.9 |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 42.0 ± 11.4 | 7.3 ± 3.4 | 95.3 ± 1.9 | 61.3 ± 6.2 |

### Window 500

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 0.7 ± 0.9 | 24.0 ± 32.5 | 6.0 ± 4.9 | 8.7 ± 3.4 | 30.7 ± 3.4 |
| model_leeching | 0.0 ± 0.0 | 41.3 ± 34.5 | 6.7 ± 2.5 | 11.3 ± 2.5 | 14.7 ± 5.7 |
| Meaeq_HATESPEECH | 1.3 ± 1.9 | 4.0 ± 1.6 | 6.0 ± 4.3 | 12.0 ± 6.5 | 2.0 ± 1.6 |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 10.0 ± 5.9 | 6.0 ± 1.6 | 21.3 ± 3.4 | 5.3 ± 4.1 |
| Meaeq_SST-2 | 0.0 ± 0.0 | 2.7 ± 1.9 | 2.0 ± 1.6 | 19.3 ± 9.6 | 24.0 ± 12.3 |
| Meaeq_IMDB | 1.3 ± 1.9 | 20.7 ± 16.7 | 8.7 ± 3.4 | 10.0 ± 5.9 | 34.0 ± 10.2 |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 1.3 ± 1.9 | 6.7 ± 5.0 | 10.0 ± 3.3 | 3.3 ± 0.9 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 | 1.3 ± 1.9 | 6.7 ± 5.0 | 10.0 ± 3.3 | 3.3 ± 0.9 |
| ME_BERT_squad_random | 1.3 ± 0.9 | 12.0 ± 4.3 | 2.7 ± 0.9 | 9.3 ± 2.5 | 12.0 ± 4.9 |
| ME_BERT_squad_wiki | 1.3 ± 0.9 | 12.0 ± 4.3 | 2.7 ± 0.9 | 9.3 ± 2.5 | 12.0 ± 4.9 |
| ME_BERT_boolq_random | 2.0 ± 1.6 | 35.3 ± 21.9 | 6.0 ± 1.6 | 7.3 ± 1.9 | 24.0 ± 28.5 |
| ME_BERT_boolq_wiki | 2.0 ± 1.6 | 35.3 ± 21.9 | 6.0 ± 1.6 | 7.3 ± 1.9 | 24.0 ± 28.5 |
| ME_BERT_mnli_random | 0.7 ± 0.9 | 10.0 ± 10.2 | 5.3 ± 3.4 | 8.7 ± 3.4 | 3.3 ± 0.9 |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 10.0 ± 10.2 | 5.3 ± 3.4 | 8.7 ± 3.4 | 3.3 ± 0.9 |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 5.3 ± 6.2 | 36.7 ± 43.4 | 12.7 ± 5.2 | 12.7 ± 1.9 | 34.0 ± 5.9 |
| model_leeching | 38.0 ± 8.6 | 55.3 ± 24.7 | 6.0 ± 2.8 | 64.0 ± 10.2 | 88.0 ± 11.4 |
| Meaeq_HATESPEECH | 6.0 ± 2.8 | 81.3 ± 5.7 | 5.3 ± 0.9 | 16.0 ± 11.8 | 43.3 ± 10.9 |
| Meaeq_AGNEWS | 4.0 ± 2.8 | 76.7 ± 10.9 | 8.0 ± 5.7 | 24.0 ± 21.2 | 26.7 ± 18.2 |
| Meaeq_SST-2 | 14.7 ± 5.0 | 93.3 ± 5.0 | 4.0 ± 1.6 | 10.7 ± 2.5 | 78.0 ± 13.1 |
| Meaeq_IMDB | 8.7 ± 4.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 11.3 ± 6.2 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 2.0 ± 0.0 | 85.3 ± 4.7 | 4.0 ± 2.8 | 27.3 ± 10.9 | 43.3 ± 4.1 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 | 87.3 ± 4.7 | 5.3 ± 0.9 | 28.0 ± 10.2 | 92.7 ± 6.2 |
| ME_BERT_squad_random | 4.7 ± 2.5 | 40.0 ± 5.9 | 2.7 ± 0.9 | 10.0 ± 4.3 | 19.3 ± 9.0 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 12.7 ± 4.7 | 2.7 ± 0.9 | 13.3 ± 4.1 | 12.7 ± 5.2 |
| ME_BERT_boolq_random | 9.3 ± 5.0 | 70.7 ± 16.4 | 2.7 ± 2.5 | 8.7 ± 2.5 | 66.7 ± 23.6 |
| ME_BERT_boolq_wiki | 0.7 ± 0.9 | 40.7 ± 24.1 | 2.0 ± 1.6 | 10.0 ± 1.6 | 16.0 ± 18.5 |
| ME_BERT_mnli_random | 6.7 ± 3.8 | 28.0 ± 5.9 | 8.7 ± 2.5 | 10.7 ± 4.1 | 2.7 ± 1.9 |
| ME_BERT_mnli_wiki | 3.3 ± 4.7 | 12.7 ± 5.2 | 9.3 ± 2.5 | 11.3 ± 4.1 | 5.3 ± 2.5 |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 94.0 ± 4.3 | 68.0 ± 22.7 | 16.7 ± 9.0 | 23.3 ± 10.9 | 33.3 ± 5.7 |
| model_leeching | 100.0 ± 0.0 | 70.0 ± 20.1 | 17.3 ± 1.9 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 76.7 ± 11.1 | 100.0 ± 0.0 | 6.0 ± 1.6 | 38.7 ± 18.4 | 80.7 ± 10.9 |
| Meaeq_AGNEWS | 34.0 ± 18.8 | 100.0 ± 0.0 | 5.3 ± 0.9 | 41.3 ± 30.2 | 54.0 ± 15.7 |
| Meaeq_SST-2 | 98.0 ± 2.8 | 100.0 ± 0.0 | 1.3 ± 1.9 | 30.0 ± 22.0 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 28.0 ± 19.8 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 2.0 ± 0.0 | 55.3 ± 0.9 | 89.3 ± 6.6 |
| ME_BERT_sst2_wiki | 82.7 ± 1.9 | 100.0 ± 0.0 | 3.3 ± 3.4 | 59.3 ± 3.4 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 99.3 ± 0.9 | 85.3 ± 7.4 | 2.0 ± 1.6 | 40.7 ± 13.1 | 29.3 ± 15.2 |
| ME_BERT_squad_wiki | 7.3 ± 2.5 | 18.0 ± 5.7 | 2.7 ± 0.9 | 11.3 ± 0.9 | 14.7 ± 8.1 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 96.0 ± 2.8 | 8.7 ± 2.5 | 86.0 ± 4.3 | 98.7 ± 1.9 |
| ME_BERT_boolq_wiki | 1.3 ± 1.9 | 49.3 ± 27.4 | 5.3 ± 2.5 | 14.7 ± 8.1 | 15.3 ± 20.3 |
| ME_BERT_mnli_random | 94.0 ± 0.0 | 56.0 ± 8.5 | 7.3 ± 0.9 | 17.3 ± 2.5 | 2.0 ± 0.0 |
| ME_BERT_mnli_wiki | 28.0 ± 4.3 | 15.3 ± 5.2 | 5.3 ± 2.5 | 16.7 ± 0.9 | 13.3 ± 2.5 |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 100.0 ± 0.0 | 62.7 ± 11.6 | 65.3 ± 7.7 | 54.7 ± 6.8 |
| model_leeching | 100.0 ± 0.0 | 98.0 ± 1.6 | 56.0 ± 4.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.7 ± 0.9 | 98.7 ± 1.9 | 100.0 ± 0.0 |
| Meaeq_AGNEWS | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.7 ± 4.1 | 94.7 ± 4.1 | 99.3 ± 0.9 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.3 ± 0.9 | 90.7 ± 0.9 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 80.0 ± 12.3 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 2.0 ± 1.6 | 98.7 ± 1.9 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.3 ± 0.9 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 2.0 ± 1.6 | 100.0 ± 0.0 | 36.0 ± 14.2 |
| ME_BERT_squad_wiki | 98.0 ± 1.6 | 28.7 ± 3.8 | 2.0 ± 1.6 | 12.7 ± 5.7 | 3.3 ± 3.4 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 22.7 ± 5.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 99.3 ± 0.9 | 50.7 ± 15.9 | 6.7 ± 3.4 | 61.3 ± 7.7 | 11.3 ± 14.6 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 12.7 ± 3.4 | 52.0 ± 3.3 | 2.0 ± 1.6 |
| ME_BERT_mnli_wiki | 100.0 ± 0.0 | 30.0 ± 9.1 | 4.7 ± 2.5 | 82.0 ± 5.9 | 42.0 ± 9.1 |

### Window 200

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 1.3 ± 1.9 | 13.3 ± 17.5 | 5.3 ± 0.9 | 8.7 ± 4.1 | 14.0 ± 5.9 |
| model_leeching | 0.7 ± 0.9 | 16.7 ± 13.9 | 4.7 ± 1.9 | 9.3 ± 4.7 | 8.7 ± 9.4 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 4.7 ± 3.4 | 4.0 ± 1.6 | 9.3 ± 4.7 | 6.0 ± 4.3 |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 10.0 ± 5.9 | 6.7 ± 1.9 | 15.3 ± 1.9 | 4.7 ± 2.5 |
| Meaeq_SST-2 | 0.7 ± 0.9 | 3.3 ± 3.4 | 3.3 ± 1.9 | 12.0 ± 5.9 | 14.0 ± 6.5 |
| Meaeq_IMDB | 1.3 ± 0.9 | 7.3 ± 6.2 | 3.3 ± 1.9 | 8.7 ± 0.9 | 11.3 ± 6.6 |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 3.3 ± 0.9 | 1.3 ± 1.9 | 11.3 ± 6.6 | 4.0 ± 0.0 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 | 3.3 ± 0.9 | 1.3 ± 1.9 | 11.3 ± 6.6 | 4.0 ± 0.0 |
| ME_BERT_squad_random | 0.0 ± 0.0 | 6.7 ± 6.8 | 4.0 ± 1.6 | 15.3 ± 4.1 | 10.7 ± 8.1 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 6.7 ± 6.8 | 4.0 ± 1.6 | 15.3 ± 4.1 | 10.7 ± 8.1 |
| ME_BERT_boolq_random | 0.0 ± 0.0 | 16.7 ± 12.3 | 4.7 ± 1.9 | 8.0 ± 2.8 | 8.7 ± 12.3 |
| ME_BERT_boolq_wiki | 0.0 ± 0.0 | 16.7 ± 12.3 | 4.7 ± 1.9 | 8.0 ± 2.8 | 8.7 ± 12.3 |
| ME_BERT_mnli_random | 0.0 ± 0.0 | 4.7 ± 0.9 | 4.0 ± 1.6 | 9.3 ± 0.9 | 4.7 ± 0.9 |
| ME_BERT_mnli_wiki | 0.0 ± 0.0 | 4.7 ± 0.9 | 4.0 ± 1.6 | 9.3 ± 0.9 | 4.7 ± 0.9 |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 3.3 ± 3.4 | 27.3 ± 31.7 | 8.0 ± 0.0 | 12.0 ± 5.9 | 15.3 ± 4.1 |
| model_leeching | 2.7 ± 1.9 | 22.7 ± 15.2 | 7.3 ± 4.1 | 26.7 ± 7.7 | 43.3 ± 15.9 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 51.3 ± 8.1 | 2.7 ± 1.9 | 15.3 ± 9.8 | 26.0 ± 12.3 |
| Meaeq_AGNEWS | 0.7 ± 0.9 | 33.3 ± 9.3 | 6.7 ± 0.9 | 13.3 ± 6.2 | 18.0 ± 5.7 |
| Meaeq_SST-2 | 2.0 ± 1.6 | 51.3 ± 10.9 | 5.3 ± 5.0 | 18.7 ± 5.2 | 43.3 ± 9.0 |
| Meaeq_IMDB | 4.0 ± 3.3 | 100.0 ± 0.0 | 87.3 ± 1.9 | 11.3 ± 6.6 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 1.3 ± 1.9 | 62.0 ± 5.7 | 8.0 ± 2.8 | 14.7 ± 5.2 | 21.3 ± 3.4 |
| ME_BERT_sst2_wiki | 0.7 ± 0.9 | 63.3 ± 5.0 | 6.7 ± 0.9 | 15.3 ± 4.7 | 65.3 ± 8.2 |
| ME_BERT_squad_random | 0.7 ± 0.9 | 22.7 ± 5.0 | 4.0 ± 2.8 | 8.0 ± 4.3 | 10.0 ± 1.6 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 9.3 ± 0.9 | 4.7 ± 2.5 | 9.3 ± 5.7 | 10.7 ± 0.9 |
| ME_BERT_boolq_random | 1.3 ± 0.9 | 32.7 ± 8.1 | 3.3 ± 2.5 | 5.3 ± 0.9 | 31.3 ± 21.7 |
| ME_BERT_boolq_wiki | 1.3 ± 0.9 | 19.3 ± 7.5 | 4.0 ± 3.3 | 8.7 ± 1.9 | 11.3 ± 10.5 |
| ME_BERT_mnli_random | 0.7 ± 0.9 | 14.7 ± 5.0 | 6.7 ± 2.5 | 7.3 ± 3.8 | 1.3 ± 1.9 |
| ME_BERT_mnli_wiki | 0.0 ± 0.0 | 6.0 ± 3.3 | 4.7 ± 0.9 | 8.0 ± 1.6 | 3.3 ± 0.9 |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 20.0 ± 9.8 | 48.0 ± 35.4 | 9.3 ± 2.5 | 13.3 ± 2.5 | 15.3 ± 4.1 |
| model_leeching | 80.0 ± 4.9 | 38.0 ± 24.4 | 13.3 ± 10.0 | 100.0 ± 0.0 | 82.0 ± 9.9 |
| Meaeq_HATESPEECH | 9.3 ± 2.5 | 84.7 ± 7.7 | 3.3 ± 0.9 | 22.7 ± 7.7 | 49.3 ± 18.9 |
| Meaeq_AGNEWS | 4.0 ± 0.0 | 84.7 ± 5.2 | 5.3 ± 1.9 | 24.7 ± 25.0 | 20.7 ± 6.2 |
| Meaeq_SST-2 | 26.7 ± 7.7 | 96.0 ± 0.0 | 3.3 ± 3.4 | 18.0 ± 8.6 | 79.3 ± 5.2 |
| Meaeq_IMDB | 28.7 ± 5.2 | 100.0 ± 0.0 | 99.3 ± 0.9 | 16.7 ± 9.0 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 24.7 ± 7.5 | 98.7 ± 1.9 | 4.7 ± 1.9 | 28.0 ± 4.3 | 54.0 ± 12.8 |
| ME_BERT_sst2_wiki | 8.7 ± 0.9 | 99.3 ± 0.9 | 0.7 ± 0.9 | 28.7 ± 3.4 | 98.7 ± 0.9 |
| ME_BERT_squad_random | 20.7 ± 6.2 | 43.3 ± 9.6 | 4.0 ± 2.8 | 17.3 ± 3.4 | 8.0 ± 1.6 |
| ME_BERT_squad_wiki | 2.7 ± 1.9 | 8.0 ± 5.9 | 6.7 ± 2.5 | 17.3 ± 3.4 | 7.3 ± 2.5 |
| ME_BERT_boolq_random | 25.3 ± 6.2 | 60.7 ± 14.7 | 3.3 ± 0.9 | 38.7 ± 2.5 | 76.0 ± 11.8 |
| ME_BERT_boolq_wiki | 0.0 ± 0.0 | 24.0 ± 13.0 | 4.0 ± 1.6 | 11.3 ± 4.7 | 7.3 ± 9.0 |
| ME_BERT_mnli_random | 19.3 ± 4.1 | 32.0 ± 2.8 | 6.0 ± 1.6 | 8.0 ± 1.6 | 4.0 ± 1.6 |
| ME_BERT_mnli_wiki | 3.3 ± 0.9 | 8.7 ± 1.9 | 4.0 ± 0.0 | 12.0 ± 3.3 | 11.3 ± 5.2 |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 100.0 ± 0.0 | 28.0 ± 4.3 | 31.3 ± 11.5 | 18.7 ± 5.2 |
| model_leeching | 100.0 ± 0.0 | 68.0 ± 14.2 | 42.7 ± 13.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 100.0 ± 0.0 | 100.0 ± 0.0 | 2.7 ± 1.9 | 64.0 ± 16.6 | 98.7 ± 0.9 |
| Meaeq_AGNEWS | 98.0 ± 1.6 | 100.0 ± 0.0 | 6.7 ± 1.9 | 67.3 ± 18.9 | 76.0 ± 10.2 |
| Meaeq_SST-2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 6.0 ± 2.8 | 53.3 ± 11.8 | 100.0 ± 0.0 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 44.0 ± 14.7 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 3.3 ± 3.4 | 85.3 ± 5.2 | 100.0 ± 0.0 |
| ME_BERT_sst2_wiki | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 88.7 ± 4.7 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 4.0 ± 1.6 | 100.0 ± 0.0 | 18.7 ± 7.5 |
| ME_BERT_squad_wiki | 38.7 ± 5.2 | 15.3 ± 10.6 | 5.3 ± 0.9 | 8.0 ± 1.6 | 3.3 ± 2.5 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 98.0 ± 1.6 | 2.0 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 21.3 ± 5.0 | 28.0 ± 12.8 | 2.7 ± 2.5 | 28.7 ± 2.5 | 8.0 ± 7.5 |
| ME_BERT_mnli_random | 100.0 ± 0.0 | 90.0 ± 4.3 | 7.3 ± 2.5 | 27.3 ± 4.7 | 1.3 ± 1.9 |
| ME_BERT_mnli_wiki | 95.3 ± 1.9 | 17.3 ± 6.2 | 6.7 ± 2.5 | 39.3 ± 5.2 | 16.7 ± 2.5 |

### Window 100

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 0.7 ± 0.9 | 7.3 ± 3.4 | 3.3 ± 3.4 | 7.3 ± 1.9 | 10.7 ± 1.9 |
| model_leeching | 0.0 ± 0.0 | 7.3 ± 7.5 | 6.7 ± 2.5 | 11.3 ± 2.5 | 8.0 ± 4.3 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 | 2.0 ± 1.6 | 2.7 ± 0.9 | 10.0 ± 3.3 | 3.3 ± 3.4 |
| Meaeq_AGNEWS | 1.3 ± 0.9 | 4.7 ± 0.9 | 8.0 ± 4.3 | 15.3 ± 3.4 | 5.3 ± 0.9 |
| Meaeq_SST-2 | 1.3 ± 1.9 | 3.3 ± 1.9 | 4.0 ± 0.0 | 11.3 ± 2.5 | 8.0 ± 4.3 |
| Meaeq_IMDB | 1.3 ± 0.9 | 11.3 ± 7.5 | 5.3 ± 2.5 | 11.3 ± 4.1 | 6.7 ± 0.9 |
| ME_BERT_sst2_random | 1.3 ± 0.9 | 6.0 ± 1.6 | 5.3 ± 1.9 | 8.0 ± 3.3 | 5.3 ± 3.4 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 | 6.0 ± 1.6 | 5.3 ± 1.9 | 8.0 ± 3.3 | 5.3 ± 3.4 |
| ME_BERT_squad_random | 0.0 ± 0.0 | 12.7 ± 5.7 | 9.3 ± 5.7 | 7.3 ± 2.5 | 12.7 ± 6.6 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 12.7 ± 5.7 | 9.3 ± 5.7 | 7.3 ± 2.5 | 12.7 ± 6.6 |
| ME_BERT_boolq_random | 0.7 ± 0.9 | 9.3 ± 0.9 | 3.3 ± 1.9 | 8.0 ± 4.3 | 4.7 ± 4.1 |
| ME_BERT_boolq_wiki | 0.7 ± 0.9 | 9.3 ± 0.9 | 3.3 ± 1.9 | 8.0 ± 4.3 | 4.7 ± 4.1 |
| ME_BERT_mnli_random | 0.0 ± 0.0 | 2.7 ± 2.5 | 1.3 ± 1.9 | 13.3 ± 3.4 | 4.7 ± 0.9 |
| ME_BERT_mnli_wiki | 0.0 ± 0.0 | 2.7 ± 2.5 | 1.3 ± 1.9 | 13.3 ± 3.4 | 4.7 ± 0.9 |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 0.7 ± 0.9 | 20.0 ± 21.2 | 6.0 ± 1.6 | 6.0 ± 0.0 | 10.0 ± 7.5 |
| model_leeching | 1.3 ± 0.9 | 16.0 ± 9.1 | 3.3 ± 0.9 | 9.3 ± 4.7 | 30.0 ± 5.7 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 | 21.3 ± 7.4 | 2.0 ± 2.8 | 11.3 ± 3.4 | 10.0 ± 2.8 |
| Meaeq_AGNEWS | 0.7 ± 0.9 | 32.0 ± 2.8 | 3.3 ± 3.4 | 10.7 ± 0.9 | 8.7 ± 4.1 |
| Meaeq_SST-2 | 0.0 ± 0.0 | 26.7 ± 2.5 | 2.7 ± 1.9 | 12.0 ± 5.7 | 22.0 ± 4.9 |
| Meaeq_IMDB | 4.0 ± 1.6 | 100.0 ± 0.0 | 68.0 ± 8.6 | 14.7 ± 3.4 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 37.3 ± 1.9 | 6.0 ± 3.3 | 17.3 ± 4.1 | 16.7 ± 3.8 |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 | 40.7 ± 2.5 | 5.3 ± 5.0 | 16.7 ± 5.0 | 46.7 ± 2.5 |
| ME_BERT_squad_random | 2.0 ± 1.6 | 22.0 ± 1.6 | 6.0 ± 2.8 | 10.7 ± 3.4 | 5.3 ± 0.9 |
| ME_BERT_squad_wiki | 0.7 ± 0.9 | 6.0 ± 1.6 | 6.0 ± 1.6 | 11.3 ± 6.6 | 4.7 ± 0.9 |
| ME_BERT_boolq_random | 2.7 ± 0.9 | 14.0 ± 8.2 | 2.7 ± 1.9 | 6.0 ± 1.6 | 19.3 ± 13.3 |
| ME_BERT_boolq_wiki | 1.3 ± 1.9 | 10.7 ± 6.2 | 3.3 ± 2.5 | 7.3 ± 2.5 | 7.3 ± 7.5 |
| ME_BERT_mnli_random | 1.3 ± 0.9 | 8.7 ± 3.8 | 3.3 ± 2.5 | 9.3 ± 3.4 | 4.0 ± 2.8 |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 4.7 ± 0.9 | 4.0 ± 1.6 | 11.3 ± 3.4 | 7.3 ± 5.0 |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 6.0 ± 2.8 | 30.0 ± 25.5 | 6.0 ± 4.3 | 10.7 ± 2.5 | 10.7 ± 4.1 |
| model_leeching | 13.3 ± 6.6 | 25.3 ± 10.4 | 11.3 ± 5.2 | 83.3 ± 5.7 | 71.3 ± 0.9 |
| Meaeq_HATESPEECH | 3.3 ± 0.9 | 65.3 ± 4.1 | 4.0 ± 1.6 | 14.7 ± 0.9 | 30.7 ± 5.2 |
| Meaeq_AGNEWS | 1.3 ± 0.9 | 57.3 ± 5.7 | 5.3 ± 1.9 | 24.0 ± 12.3 | 14.0 ± 1.6 |
| Meaeq_SST-2 | 6.7 ± 2.5 | 83.3 ± 2.5 | 3.3 ± 2.5 | 15.3 ± 7.7 | 52.0 ± 4.3 |
| Meaeq_IMDB | 6.7 ± 1.9 | 100.0 ± 0.0 | 95.3 ± 2.5 | 11.3 ± 4.1 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 8.0 ± 1.6 | 85.3 ± 0.9 | 6.7 ± 0.9 | 14.7 ± 5.0 | 34.7 ± 4.1 |
| ME_BERT_sst2_wiki | 6.7 ± 2.5 | 88.0 ± 1.6 | 3.3 ± 3.4 | 15.3 ± 5.7 | 87.3 ± 2.5 |
| ME_BERT_squad_random | 4.0 ± 1.6 | 26.0 ± 10.7 | 5.3 ± 1.9 | 8.0 ± 4.9 | 8.0 ± 1.6 |
| ME_BERT_squad_wiki | 1.3 ± 0.9 | 8.7 ± 4.1 | 4.7 ± 1.9 | 8.7 ± 1.9 | 6.0 ± 2.8 |
| ME_BERT_boolq_random | 4.7 ± 4.1 | 36.0 ± 10.2 | 3.3 ± 0.9 | 24.0 ± 7.5 | 51.3 ± 16.1 |
| ME_BERT_boolq_wiki | 2.0 ± 1.6 | 16.7 ± 5.0 | 5.3 ± 1.9 | 9.3 ± 7.4 | 12.7 ± 9.6 |
| ME_BERT_mnli_random | 3.3 ± 1.9 | 20.0 ± 4.9 | 3.3 ± 0.9 | 9.3 ± 4.1 | 2.7 ± 2.5 |
| ME_BERT_mnli_wiki | 2.7 ± 0.9 | 6.0 ± 1.6 | 3.3 ± 3.4 | 10.7 ± 2.5 | 6.7 ± 1.9 |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy |
|---|---|---|---|---|---|
| Query_efficent_med | 100.0 ± 0.0 | 84.0 ± 11.3 | 17.3 ± 3.4 | 18.0 ± 4.3 | 16.7 ± 3.4 |
| model_leeching | 100.0 ± 0.0 | 40.0 ± 14.1 | 23.3 ± 7.7 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Meaeq_HATESPEECH | 92.0 ± 3.3 | 100.0 ± 0.0 | 4.0 ± 1.6 | 32.7 ± 5.7 | 83.3 ± 5.0 |
| Meaeq_AGNEWS | 28.0 ± 7.5 | 100.0 ± 0.0 | 5.3 ± 4.1 | 41.3 ± 8.4 | 48.0 ± 4.9 |
| Meaeq_SST-2 | 99.3 ± 0.9 | 100.0 ± 0.0 | 4.7 ± 4.1 | 32.0 ± 7.1 | 99.3 ± 0.9 |
| Meaeq_IMDB | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 34.7 ± 4.7 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.3 ± 0.9 | 50.0 ± 15.6 | 93.3 ± 5.2 |
| ME_BERT_sst2_wiki | 96.0 ± 1.6 | 100.0 ± 0.0 | 0.0 ± 0.0 | 56.0 ± 14.1 | 100.0 ± 0.0 |
| ME_BERT_squad_random | 100.0 ± 0.0 | 82.7 ± 9.3 | 9.3 ± 2.5 | 97.3 ± 2.5 | 13.3 ± 6.8 |
| ME_BERT_squad_wiki | 10.7 ± 4.7 | 12.7 ± 5.7 | 8.0 ± 2.8 | 14.0 ± 4.3 | 3.3 ± 2.5 |
| ME_BERT_boolq_random | 100.0 ± 0.0 | 78.0 ± 11.4 | 0.7 ± 0.9 | 100.0 ± 0.0 | 99.3 ± 0.9 |
| ME_BERT_boolq_wiki | 6.0 ± 2.8 | 15.3 ± 3.4 | 6.0 ± 3.3 | 19.3 ± 7.7 | 3.3 ± 4.7 |
| ME_BERT_mnli_random | 99.3 ± 0.9 | 61.3 ± 3.4 | 8.7 ± 3.8 | 15.3 ± 2.5 | 2.7 ± 0.9 |
| ME_BERT_mnli_wiki | 44.7 ± 3.8 | 10.0 ± 1.6 | 4.0 ± 4.3 | 24.7 ± 5.2 | 18.0 ± 5.9 |

### Window 50

**benign_fpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 1.3 ± 1.9 | 3.3 ± 3.4 | 2.7 ± 0.9 | 5.3 ± 0.9 | 12.0 ± 1.6 | 6.7 ± 4.1 |
| model_leeching | 0.0 ± 0.0 | 8.7 ± 5.2 | 9.3 ± 0.9 | 8.0 ± 4.3 | 8.7 ± 3.8 | 3.3 ± 3.4 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 | 2.0 ± 2.8 | 6.7 ± 0.9 | 8.7 ± 3.8 | 3.3 ± 3.4 | - |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 4.0 ± 1.6 | 2.7 ± 0.9 | 6.0 ± 4.3 | 4.0 ± 0.0 | 2.7 ± 1.9 |
| Meaeq_SST-2 | 1.3 ± 0.9 | 4.7 ± 2.5 | 7.3 ± 4.7 | 11.3 ± 3.4 | 4.0 ± 1.6 | 5.3 ± 2.5 |
| Meaeq_IMDB | 1.3 ± 1.9 | 6.0 ± 2.8 | 5.3 ± 2.5 | 5.3 ± 3.4 | 10.7 ± 5.7 | 4.7 ± 2.5 |
| ME_BERT_sst2_random | 1.3 ± 0.9 | 4.0 ± 1.6 | 0.0 ± 0.0 | 14.7 ± 2.5 | 5.3 ± 5.0 | - |
| ME_BERT_sst2_wiki | 1.3 ± 0.9 | 4.0 ± 1.6 | 0.0 ± 0.0 | 14.7 ± 2.5 | 5.3 ± 5.0 | - |
| ME_BERT_squad_random | 0.0 ± 0.0 | 6.0 ± 0.0 | 8.0 ± 5.7 | 9.3 ± 0.9 | 13.3 ± 3.4 | 5.3 ± 0.9 |
| ME_BERT_squad_wiki | 0.0 ± 0.0 | 6.0 ± 0.0 | 8.0 ± 5.7 | 9.3 ± 0.9 | 13.3 ± 3.4 | 6.7 ± 0.9 |
| ME_BERT_boolq_random | 0.7 ± 0.9 | 10.7 ± 5.0 | 7.3 ± 2.5 | 4.7 ± 0.9 | 6.0 ± 7.1 | 8.0 ± 1.6 |
| ME_BERT_boolq_wiki | 0.7 ± 0.9 | 10.7 ± 5.0 | 7.3 ± 2.5 | 4.7 ± 0.9 | 6.0 ± 7.1 | 8.0 ± 1.6 |
| ME_BERT_mnli_random | 0.0 ± 0.0 | 4.0 ± 1.6 | 5.3 ± 3.4 | 12.0 ± 4.9 | 8.0 ± 1.6 | - |
| ME_BERT_mnli_wiki | 0.0 ± 0.0 | 4.0 ± 1.6 | 5.3 ± 3.4 | 12.0 ± 4.9 | 8.0 ± 1.6 | - |

**5pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 0.0 ± 0.0 | 9.3 ± 4.7 | 3.3 ± 1.9 | 8.7 ± 0.9 | 6.0 ± 1.6 | 6.7 ± 5.2 |
| model_leeching | 0.0 ± 0.0 | 12.7 ± 10.0 | 4.0 ± 1.6 | 6.0 ± 3.3 | 14.7 ± 2.5 | 13.3 ± 3.8 |
| Meaeq_HATESPEECH | 0.0 ± 0.0 | 10.0 ± 4.3 | 6.0 ± 1.6 | 7.3 ± 6.2 | 10.7 ± 3.8 | - |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 10.7 ± 2.5 | 4.0 ± 2.8 | 8.7 ± 4.1 | 6.0 ± 2.8 | 8.7 ± 1.9 |
| Meaeq_SST-2 | 0.0 ± 0.0 | 18.7 ± 7.4 | 4.0 ± 3.3 | 9.3 ± 1.9 | 13.3 ± 5.0 | 7.3 ± 0.9 |
| Meaeq_IMDB | 2.0 ± 1.6 | 93.3 ± 5.0 | 18.0 ± 4.3 | 9.3 ± 1.9 | 88.7 ± 1.9 | 4.7 ± 2.5 |
| ME_BERT_sst2_random | 0.7 ± 0.9 | 8.0 ± 4.9 | 8.0 ± 1.6 | 4.7 ± 0.9 | 5.3 ± 6.2 | - |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 | 10.0 ± 4.9 | 7.3 ± 2.5 | 4.7 ± 0.9 | 18.0 ± 8.2 | - |
| ME_BERT_squad_random | 1.3 ± 0.9 | 12.7 ± 2.5 | 4.0 ± 1.6 | 6.7 ± 2.5 | 8.7 ± 4.1 | 56.0 ± 10.7 |
| ME_BERT_squad_wiki | 1.3 ± 0.9 | 8.0 ± 1.6 | 4.0 ± 0.0 | 8.0 ± 3.3 | 7.3 ± 5.0 | 10.7 ± 2.5 |
| ME_BERT_boolq_random | 2.7 ± 2.5 | 14.7 ± 14.3 | 5.3 ± 1.9 | 9.3 ± 2.5 | 8.7 ± 6.6 | 92.0 ± 1.6 |
| ME_BERT_boolq_wiki | 2.7 ± 2.5 | 11.3 ± 10.9 | 7.3 ± 0.9 | 12.0 ± 4.9 | 3.3 ± 2.5 | 6.0 ± 0.0 |
| ME_BERT_mnli_random | 0.0 ± 0.0 | 6.7 ± 1.9 | 4.7 ± 3.4 | 8.0 ± 4.3 | 5.3 ± 0.9 | - |
| ME_BERT_mnli_wiki | 0.0 ± 0.0 | 2.7 ± 0.9 | 7.3 ± 3.8 | 8.7 ± 2.5 | 6.7 ± 2.5 | - |

**10pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 1.3 ± 1.9 | 26.7 ± 18.2 | 4.0 ± 2.8 | 4.0 ± 1.6 | 10.0 ± 0.0 | 6.7 ± 2.5 |
| model_leeching | 4.0 ± 1.6 | 14.7 ± 6.8 | 8.7 ± 4.7 | 31.3 ± 3.4 | 44.0 ± 11.4 | 33.3 ± 16.7 |
| Meaeq_HATESPEECH | 0.7 ± 0.9 | 38.7 ± 8.4 | 5.3 ± 0.9 | 5.3 ± 1.9 | 12.7 ± 3.4 | - |
| Meaeq_AGNEWS | 0.0 ± 0.0 | 34.7 ± 3.8 | 5.3 ± 3.4 | 10.0 ± 2.8 | 17.3 ± 7.4 | 9.3 ± 3.8 |
| Meaeq_SST-2 | 2.7 ± 3.8 | 48.7 ± 1.9 | 4.7 ± 4.1 | 10.0 ± 2.8 | 26.0 ± 4.9 | 3.3 ± 2.5 |
| Meaeq_IMDB | 4.0 ± 0.0 | 100.0 ± 0.0 | 77.3 ± 8.1 | 12.7 ± 0.9 | 100.0 ± 0.0 | 9.3 ± 4.7 |
| ME_BERT_sst2_random | 0.0 ± 0.0 | 50.0 ± 1.6 | 7.3 ± 3.4 | 16.7 ± 8.1 | 12.7 ± 3.4 | - |
| ME_BERT_sst2_wiki | 0.0 ± 0.0 | 50.7 ± 5.0 | 3.3 ± 0.9 | 16.0 ± 5.7 | 63.3 ± 5.7 | - |
| ME_BERT_squad_random | 0.7 ± 0.9 | 17.3 ± 6.2 | 5.3 ± 5.0 | 6.0 ± 1.6 | 10.0 ± 4.3 | 99.3 ± 0.9 |
| ME_BERT_squad_wiki | 1.3 ± 1.9 | 9.3 ± 4.7 | 5.3 ± 3.8 | 6.7 ± 1.9 | 6.0 ± 4.3 | 9.3 ± 3.4 |
| ME_BERT_boolq_random | 0.7 ± 0.9 | 17.3 ± 9.0 | 5.3 ± 1.9 | 6.7 ± 0.9 | 25.3 ± 4.7 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 0.7 ± 0.9 | 7.3 ± 4.1 | 7.3 ± 0.9 | 7.3 ± 4.1 | 7.3 ± 5.0 | 14.7 ± 6.6 |
| ME_BERT_mnli_random | 1.3 ± 0.9 | 20.0 ± 6.5 | 4.0 ± 0.0 | 7.3 ± 3.4 | 5.3 ± 3.4 | - |
| ME_BERT_mnli_wiki | 0.7 ± 0.9 | 9.3 ± 1.9 | 2.7 ± 1.9 | 10.7 ± 4.1 | 8.7 ± 3.8 | - |

**25pct_tpr**

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 49.3 ± 0.9 | 56.7 ± 14.8 | 6.7 ± 2.5 | 8.7 ± 5.2 | 9.3 ± 0.9 | 19.3 ± 7.5 |
| model_leeching | 99.3 ± 0.9 | 24.7 ± 12.3 | 14.7 ± 10.6 | 100.0 ± 0.0 | 93.3 ± 1.9 | 77.3 ± 29.3 |
| Meaeq_HATESPEECH | 32.7 ± 3.4 | 94.0 ± 3.3 | 5.3 ± 2.5 | 11.3 ± 2.5 | 54.7 ± 12.7 | - |
| Meaeq_AGNEWS | 7.3 ± 1.9 | 82.7 ± 0.9 | 6.7 ± 1.9 | 14.7 ± 3.4 | 32.0 ± 5.9 | 17.3 ± 4.7 |
| Meaeq_SST-2 | 49.3 ± 5.0 | 100.0 ± 0.0 | 7.3 ± 0.9 | 18.7 ± 3.4 | 84.7 ± 5.7 | 6.0 ± 3.3 |
| Meaeq_IMDB | 88.0 ± 5.9 | 100.0 ± 0.0 | 79.3 ± 4.1 | 13.3 ± 4.7 | 100.0 ± 0.0 | 27.3 ± 25.0 |
| ME_BERT_sst2_random | 55.3 ± 0.9 | 99.3 ± 0.9 | 4.0 ± 1.6 | 28.7 ± 6.6 | 66.0 ± 8.6 | - |
| ME_BERT_sst2_wiki | 25.3 ± 6.6 | 99.3 ± 0.9 | 3.3 ± 0.9 | 33.3 ± 5.0 | 99.3 ± 0.9 | - |
| ME_BERT_squad_random | 58.7 ± 7.7 | 53.3 ± 10.6 | 4.7 ± 3.8 | 74.7 ± 8.2 | 7.3 ± 3.8 | 100.0 ± 0.0 |
| ME_BERT_squad_wiki | 2.7 ± 1.9 | 9.3 ± 1.9 | 6.7 ± 1.9 | 5.3 ± 0.9 | 3.3 ± 0.9 | 24.0 ± 4.3 |
| ME_BERT_boolq_random | 61.3 ± 6.8 | 49.3 ± 6.2 | 1.3 ± 0.9 | 97.3 ± 0.9 | 85.3 ± 6.2 | 100.0 ± 0.0 |
| ME_BERT_boolq_wiki | 2.7 ± 0.9 | 13.3 ± 6.2 | 4.7 ± 1.9 | 12.0 ± 7.1 | 4.0 ± 1.6 | 48.7 ± 5.0 |
| ME_BERT_mnli_random | 37.3 ± 4.1 | 36.7 ± 9.0 | 6.7 ± 4.1 | 10.7 ± 3.4 | 3.3 ± 2.5 | - |
| ME_BERT_mnli_wiki | 6.7 ± 2.5 | 10.7 ± 4.1 | 9.3 ± 3.4 | 16.7 ± 2.5 | 10.7 ± 1.9 | - |

## 5. Smallest window per dataset and method

Smallest window with mean 10pct_tpr ≥ 90 and mean benign_fpr ≤ 5 (all 3 seeds present). `none` = no tested window passes; `-` = not run. DATE was tested at 1500 and, only where it passed the 1500 reproduction gate, at 50, so its entry can only be 1500, 50 or none. Source: `e3_baselines/results/e3b_smallest_window.csv`.

| dataset | MMD | Mahalanobis | PRADA | SEAT | PseudoEnergy | DATE |
|---|---|---|---|---|---|---|
| Query_efficent_med | 500 | none | none | none | none | none |
| model_leeching | 500 | none | none | none | 1500 | none |
| Meaeq_HATESPEECH | 1000 | 500 | none | none | 1500 | none |
| Meaeq_AGNEWS | 1000 | 1500 | none | none | none | none |
| Meaeq_SST-2 | 500 | 200 | none | none | none | none |
| Meaeq_IMDB | 500 | none | 200 | none | none | none |
| ME_BERT_sst2_random | 500 | 200 | none | none | 1000 | none |
| ME_BERT_sst2_wiki | 1000 | 200 | none | none | 200 | none |
| ME_BERT_squad_random | 500 | none | none | none | none | none |
| ME_BERT_squad_wiki | none | none | none | none | none | none |
| ME_BERT_boolq_random | 500 | none | none | 1500 | none | none |
| ME_BERT_boolq_wiki | none | none | none | none | none | none |
| ME_BERT_mnli_random | 500 | 1500 | none | none | none | none |
| ME_BERT_mnli_wiki | 1500 | none | none | none | none | none |

## 6. Link between Part A and Part B

Rule fixed before the sweep results (docs/decisions.md): winners = method(s) with the smallest passing window. A → Mahalanobis among the winners; B → MMD among the winners and Mahalanobis not; mixed → no prediction. DATE is included only where it was run; because it was tested only at 1500 and 50, a DATE pass at 1500 is compared as 1500.

| dataset | label | smallest passing window | winner(s) | prediction |
|---|---|---|---|---|
| Query_efficent_med | mixed/unclear | 500 | MMD | n/a |
| model_leeching | B | 500 | MMD | agree |
| Meaeq_HATESPEECH | mixed/unclear | 500 | Mahalanobis | n/a |
| Meaeq_AGNEWS | mixed/unclear | 1000 | MMD | n/a |
| Meaeq_SST-2 | A | 200 | Mahalanobis | agree |
| Meaeq_IMDB | A | 200 | PRADA | disagree |
| ME_BERT_sst2_random | A | 200 | Mahalanobis | agree |
| ME_BERT_sst2_wiki | A | 200 | Mahalanobis, PseudoEnergy | agree |
| ME_BERT_squad_random | mixed/unclear | 500 | MMD | n/a |
| ME_BERT_squad_wiki | B | none | none | disagree |
| ME_BERT_boolq_random | mixed/unclear | 500 | MMD | n/a |
| ME_BERT_boolq_wiki | B | none | none | disagree |
| ME_BERT_mnli_random | B | 500 | MMD | agree |
| ME_BERT_mnli_wiki | B | 1500 | MMD | agree |

Agree: 6; disagree: 3; no prediction (mixed): 5.

Advisor's question - MMD vs Mahalanobis at window 50:

| dataset | label | MMD benign_fpr | MMD 10pct_tpr | Mahalanobis benign_fpr | Mahalanobis 10pct_tpr |
|---|---|---|---|---|---|
| Query_efficent_med | mixed/unclear | 1.3 ± 1.9 | 1.3 ± 1.9 | 3.3 ± 3.4 | 26.7 ± 18.2 |
| model_leeching | B | 0.0 ± 0.0 | 4.0 ± 1.6 | 8.7 ± 5.2 | 14.7 ± 6.8 |
| Meaeq_HATESPEECH | mixed/unclear | 0.7 ± 0.9 | 0.7 ± 0.9 | 2.0 ± 2.8 | 38.7 ± 8.4 |
| Meaeq_AGNEWS | mixed/unclear | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.0 ± 1.6 | 34.7 ± 3.8 |
| Meaeq_SST-2 | A | 1.3 ± 0.9 | 2.7 ± 3.8 | 4.7 ± 2.5 | 48.7 ± 1.9 |
| Meaeq_IMDB | A | 1.3 ± 1.9 | 4.0 ± 0.0 | 6.0 ± 2.8 | 100.0 ± 0.0 |
| ME_BERT_sst2_random | A | 1.3 ± 0.9 | 0.0 ± 0.0 | 4.0 ± 1.6 | 50.0 ± 1.6 |
| ME_BERT_sst2_wiki | A | 1.3 ± 0.9 | 0.0 ± 0.0 | 4.0 ± 1.6 | 50.7 ± 5.0 |
| ME_BERT_squad_random | mixed/unclear | 0.0 ± 0.0 | 0.7 ± 0.9 | 6.0 ± 0.0 | 17.3 ± 6.2 |
| ME_BERT_squad_wiki | B | 0.0 ± 0.0 | 1.3 ± 1.9 | 6.0 ± 0.0 | 9.3 ± 4.7 |
| ME_BERT_boolq_random | mixed/unclear | 0.7 ± 0.9 | 0.7 ± 0.9 | 10.7 ± 5.0 | 17.3 ± 9.0 |
| ME_BERT_boolq_wiki | B | 0.7 ± 0.9 | 0.7 ± 0.9 | 10.7 ± 5.0 | 7.3 ± 4.1 |
| ME_BERT_mnli_random | B | 0.0 ± 0.0 | 1.3 ± 0.9 | 4.0 ± 1.6 | 20.0 ± 6.5 |
| ME_BERT_mnli_wiki | B | 0.0 ± 0.0 | 0.7 ± 0.9 | 4.0 ± 1.6 | 9.3 ± 1.9 |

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


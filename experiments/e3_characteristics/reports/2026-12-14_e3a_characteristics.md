# E3a run report: attacker-query characteristics (2026-12-14)

## Run stamp

- machine: DESKTOP-2QVFT4C
- platform: Windows-11-10.0.26300-SP0
- GPU: NVIDIA GeForce RTX 5060
- repo commit: 64e657e7abb19257515aeaca98d714322d284c78 (+ uncommitted E3 files)
- submodule commit: af9420da12a03bf321a2218870a68f7b38f5787c
- submodule clean: True
- Python: 3.13.7
- PyTorch: 2.14.1+cu132
- CUDA (torch build): 13.2
- DATA_ROOT: data/data
- seeds: 1 20 42 (figures: seed 42)
- started: 2026-12-14T21:53:38+07:00; finished: 2026-12-14T22:19:19+07:00

## Goal

E3a: measure, per dataset, whether attacker queries are shifted away from the benign mean (Type A) or share the centre with a different spread/shape (Type B), with the labelling rule fixed in the task before results.

## Exact commands run

```bash
.venv/Scripts/python.exe experiments/e3_characteristics/e3a_characteristics.py
.venv/Scripts/python.exe experiments/e3_characteristics/write_report_e3a.py
```

## Config

```json
{
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "query_prefix": "",
  "normalize_embeddings": true,
  "normal_train_ratio": 0.7,
  "normal_calibration_ratio": 0.1,
  "maha_ridge": 1e-06,
  "threshold_percentile": 95.0,
  "mmd_batch_sizes": [
    50,
    200,
    1500
  ],
  "mmd_null_samples": 1000,
  "mmd_reference_repeats": 20,
  "mmd_attacker_batches": 50,
  "mmd_bandwidth_sample_size": 2000,
  "mmd_multi_kernel": true,
  "mmd_reference_pool": "benign fit split (70%)",
  "pca_max_points_per_group": 2000,
  "pca_subsample_seed": 0,
  "seeds": [
    1,
    20,
    42
  ],
  "figure_seed": 42
}
```

## Results

Source: `experiments/e3_characteristics/results/e3a_summary.csv` (mean ± population std over seeds).

| dataset | maha AUROC | whitened shift | shift (benign ctrl) | spread ratio | MMD att/p95 bs50 | bs200 | bs1500 | len benign | len attacker | len AUROC (either dir.) | label | length confound |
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

Per-seed values: `experiments/e3_characteristics/results/e3a_per_seed.csv`.

## Checks

| check | expected | actual | result |
|---|---|---|---|
| rows in e3a_per_seed.csv | 42 | 42 | PASS |
| runs using the E1 embedding cache (same embeddings as the detectors) | 42 | 42 | PASS |
| figures written | 14 | 14 | PASS |

## Anomalies and warnings

- Pure-attacker MMD batches drawn WITH replacement at batch 1500 (attacker pool < 1500 queries): Query_efficent_med.
- Same at batch 50: none.
- Same at batch 200: none.
- Query length is counted in whitespace-separated words. Query_efficent_med benign queries include Chinese text without spaces, which counts as 1 word per query; its length numbers are therefore not comparable to the English datasets.

## Deviations from the plan or from the paper's protocol

- MMD panel uses the Mahalanobis fit split (70%) as the benign reference pool; the paper's MMD detector uses an 80% pool. Logged in docs/decisions.md.
- MMD statistics are a separate re-implementation of the paper's sampling loop with the paper's maths (e1b/mmd_copy.py); they are not the detector's own batch scores.

## Output files

- `experiments/e3_characteristics/results/e3a_per_seed.csv`
- `experiments/e3_characteristics/results/e3a_summary.csv`
- `experiments/e3_characteristics/results/e3a_config.json`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_boolq_random.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_boolq_wiki.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_mnli_random.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_mnli_wiki.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_squad_random.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_squad_wiki.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_sst2_random.png`
- `experiments/e3_characteristics/figures/e3a_ME_BERT_sst2_wiki.png`
- `experiments/e3_characteristics/figures/e3a_Meaeq_AGNEWS.png`
- `experiments/e3_characteristics/figures/e3a_Meaeq_HATESPEECH.png`
- `experiments/e3_characteristics/figures/e3a_Meaeq_IMDB.png`
- `experiments/e3_characteristics/figures/e3a_Meaeq_SST-2.png`
- `experiments/e3_characteristics/figures/e3a_model_leeching.png`
- `experiments/e3_characteristics/figures/e3a_Query_efficent_med.png`

## Runtime

- total wall-clock: 1541 s

| dataset | seed | seconds |
|---|---|---|
| Query_efficent_med | 1 | 13.4 |
| Query_efficent_med | 20 | 12.5 |
| Query_efficent_med | 42 | 12.7 |
| model_leeching | 1 | 13.3 |
| model_leeching | 20 | 12.6 |
| model_leeching | 42 | 13.0 |
| Meaeq_HATESPEECH | 1 | 12.4 |
| Meaeq_HATESPEECH | 20 | 18.3 |
| Meaeq_HATESPEECH | 42 | 27.0 |
| Meaeq_AGNEWS | 1 | 13.2 |
| Meaeq_AGNEWS | 20 | 13.8 |
| Meaeq_AGNEWS | 42 | 13.2 |
| Meaeq_SST-2 | 1 | 11.8 |
| Meaeq_SST-2 | 20 | 11.9 |
| Meaeq_SST-2 | 42 | 12.2 |
| Meaeq_IMDB | 1 | 12.7 |
| Meaeq_IMDB | 20 | 20.8 |
| Meaeq_IMDB | 42 | 21.1 |
| ME_BERT_sst2_random | 1 | 22.7 |
| ME_BERT_sst2_random | 20 | 26.4 |
| ME_BERT_sst2_random | 42 | 28.3 |
| ME_BERT_sst2_wiki | 1 | 30.7 |
| ME_BERT_sst2_wiki | 20 | 33.3 |
| ME_BERT_sst2_wiki | 42 | 39.4 |
| ME_BERT_squad_random | 1 | 58.0 |
| ME_BERT_squad_random | 20 | 58.9 |
| ME_BERT_squad_random | 42 | 65.6 |
| ME_BERT_squad_wiki | 1 | 55.8 |
| ME_BERT_squad_wiki | 20 | 57.4 |
| ME_BERT_squad_wiki | 42 | 66.0 |
| ME_BERT_boolq_random | 1 | 55.0 |
| ME_BERT_boolq_random | 20 | 59.2 |
| ME_BERT_boolq_random | 42 | 40.9 |
| ME_BERT_boolq_wiki | 1 | 27.2 |
| ME_BERT_boolq_wiki | 20 | 37.6 |
| ME_BERT_boolq_wiki | 42 | 45.3 |
| ME_BERT_mnli_random | 1 | 67.4 |
| ME_BERT_mnli_random | 20 | 63.4 |
| ME_BERT_mnli_random | 42 | 72.8 |
| ME_BERT_mnli_wiki | 1 | 59.0 |
| ME_BERT_mnli_wiki | 20 | 72.4 |
| ME_BERT_mnli_wiki | 42 | 84.6 |

## Notes for review

- Labels use the 3-seed means; check whether any dataset sits close to a rule boundary (AUROC near 0.75 / 0.90, MMD ratio near 1).

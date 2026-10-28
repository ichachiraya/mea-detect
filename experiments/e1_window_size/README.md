# E1: window-size study

How small can the detection window be before MMD stops working? The paper uses windows of
1,500 queries; query-efficient attacks use only ~150–1,000 queries in total.

- **Step 0**: reproduce the paper's main setting (batch 1500) for MMD and Mahalanobis,
  14 dataset pairs, seeds 1/20/42, and compare with the paper (Appendix F).
- **Sweep**: the same setting at batch sizes 1000, 500, 200, 100 and 50.

All runs use the paper's own code in `third_party/mmd-llm-mea-detection/` **unchanged**. The
scripts here only choose datasets, batch sizes and seeds, and send outputs to `results/`.

| File | What it does |
|---|---|
| `run_e1.sh` | Engine: runs the paper's driver once per (dataset, batch size). All options are env vars (see the top of the file). |
| `run_step0.sh` | Step 0 (batch 1500). `bash run_step0.sh [datasets] [seeds]` |
| `run_sweep.sh` | Sweep (default batch sizes 1000 500 200 100 50). `bash run_sweep.sh [datasets] [batch_sizes] [seeds]` |
| `validate.sh` | Mandatory first run on a new machine; prints `VALIDATION PASS` or `FAIL`. |
| `compare_step0.py` | Step 0 summary vs the authors' stored runs and the paper (`results/step0_*.csv`). |
| `check_validation.py`, `write_run_info.py`, `lib.sh` | Helpers used by the scripts above. |
| `paper_appendixF_mmd_mahalanobis.csv` | Paper Appendix F (mean ± std over 3 seeds). Do not edit. |
| `summarize_e1.py` | Writes `results/e1_summary.csv` and the readable conclusion `E1_CONCLUSION.md`. |

## E1b (`e1b/`)

Replays the paper's random windows exactly and tests a query-length baseline on them (window 1500).
Code is at the top of `e1b/`; every output is in `e1b/results/` (`verify/`, `negative_controls/`,
`length_results/`, `length_*.csv`, `logs/`; `replay/` is gitignored). The readable conclusion is
`e1b/E1B_CONCLUSION.md` (written by `e1b/summarize_e1b.py`); the fact-only reports are in `reports/`.

The 2026-10-28 E1b reports were written before outputs moved to `e1b/results/`, so the paths they
cite (e.g. `e1b/verify/`, `e1b/length_summary.csv`) now live under `e1b/results/`.

## Running E1 on another machine

All commands run from the repo root. The scripts are **bash**: on Windows use **Git Bash**
(installed with Git for Windows); on Linux/macOS any terminal works.

### 1. Get the code

```bash
git clone --recursive <repo-url> mea-detect
cd mea-detect
# If you cloned without --recursive:
git submodule update --init --recursive
```

### 2. Python environment

Python 3.10–3.13. Create the venv **in the repo root** (the scripts look for `.venv/` there):

```bash
python -m venv .venv
# Activate it:
#   Windows Git Bash:    source .venv/Scripts/activate
#   Windows PowerShell:  .\.venv\Scripts\Activate.ps1
#   Linux/macOS:         source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. PyTorch for YOUR GPU (before anything else)

Pick your OS / Pip / Python / CUDA on <https://pytorch.org/get-started/locally/> and run the
`pip install torch ...` command it shows. `torchvision` is not needed.

- **RTX 50-series (Blackwell) needs a build for CUDA 12.8 or newer**; older builds fail with
  "no kernel image is available".
- Your NVIDIA driver must support that CUDA version: `nvidia-smi` shows the highest CUDA
  version the driver supports (top right).
- Plain `pip install torch` on Windows gives a **CPU-only** build. Always use the command from
  the PyTorch page.

For reference, the project's own machine (RTX 5060, Windows 11, Python 3.13) uses:
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132`

Check the GPU. This must print `True` and your GPU name:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 4. Our package and the paper's requirements, without replacing your CUDA torch

The paper's `requirements.txt` asks for `torch>=2.1`, and pip could swap your CUDA build for a
different one. Pin the torch you just installed with a constraints file:

```bash
python -c "import torch; print('torch==' + torch.__version__)" > .venv/torch-constraint.txt
pip install -e . -r third_party/mmd-llm-mea-detection/requirements.txt -c .venv/torch-constraint.txt
# torch must be unchanged: same version and still True
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 5. Download the data (~800 MB)

```bash
bash scripts/download_data.sh   # needs the venv active (uses the hf CLI)
```

Files land in `data/data/<dataset>/{normal,attacker}/queries.jsonl`.

### 6. Mandatory validation run (about 2–5 minutes)

```bash
MACHINE_NAME=<your-name> bash experiments/e1_window_size/validate.sh
```

This runs model_leeching, seed 42, batch 1500, MMD + Mahalanobis, and must end with:

```
mmd          FPR   0.0  TPR 100/100/100/100/100   OK
mahalanobis  FPR   6.0  TPR 30/80/100/100/100   OK
VALIDATION PASS
```

**If it says FAIL, stop.** Do not run anything else; send the folder
`experiments/e1_window_size/results/validation/<your-name>/` to the project owner.

Use the same `MACHINE_NAME` for every command; it is stored in each run's `run_info.json`.

### 7. Run your assigned subset

Run exactly the command you were given in the work split, e.g.:

```bash
MACHINE_NAME=<your-name> bash experiments/e1_window_size/run_sweep.sh "Meaeq_SST-2,Meaeq_IMDB"
```

- Add `DRY_RUN=1` in front to only print the plan.
- Add `PARALLEL_METHODS=1` to run MMD and Mahalanobis at the same time (faster; results are identical).
- Interrupted? Run the same command again. Finished runs are skipped; only missing ones run.
- The first run of each (dataset, seed) computes embeddings (slow for big datasets); later
  batch sizes reuse them from `data/cache/e1/`.

### 8. Where outputs go

```
experiments/e1_window_size/results/
├── outputs/<method>/<dataset>_seed<seed>_bs<size>/
│   ├── metadata.json      # config + metrics (committed)
│   ├── run_info.json      # machine, GPU, torch/CUDA, commits (committed)
│   └── batch_scores.csv   # per-window scores (NOT committed, but send it back)
├── runs_<dataset>_bs<size>.csv      # one row per run (committed)
├── overall_<dataset>_bs<size>.csv   # mean/std per method (committed)
├── logs/                            # raw logs (NOT committed, but send them back)
├── rows/                            # driver scratch files (NOT committed)
└── validation/<machine>/            # your validation run
```

### 9. Send the results back

Pack the whole results folder (it does **not** include the embedding cache, which is in `data/`):

```bash
tar czf e1_results_<your-name>.tar.gz -C experiments/e1_window_size results
```

Share the `.tar.gz` through the shared drive and tell the project owner which command you
ran. **Do not commit or push results yourself**; the project owner merges them.

For the project owner, merging without overwriting anything:

```bash
tar xzf e1_results_<name>.tar.gz -C experiments/e1_window_size --keep-old-files
```

`--keep-old-files` stops with an error if any file already exists, which would mean the two
machines overlapped.

### Never commit

- `data/` (datasets **and** the embedding cache in `data/cache/`), `.venv/`, any `.npy` file.
- Per-window files and logs (`batch_scores.csv`, `logs/`, `rows/`). `.gitignore` already
  excludes all of these.
- Anything inside `third_party/`. It must stay unchanged; `run_info.json` records whether it was.

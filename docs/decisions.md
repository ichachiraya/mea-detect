# Decision log

| Date | Decision | Reason |
|------|----------|--------|
| 2026-10-26 | `src/` layout + `pyproject.toml`, installed with `pip install -e .` | One source of truth for detectors: experiments and the gateway both `import meadetect` from the same code. |
| 2026-10-26 | Download data with the `hf download` CLI into `data/` | `hf` is the current huggingface_hub CLI. The dataset repo has its own `data/` folder, so files land at `data/data/<dataset>/`. |
| 2026-10-26 | S0: local GPU env uses PyTorch 2.14.1+cu132 (CUDA 13.2) in `.venv`, Python 3.13.7 | RTX 5060 (compute capability 12.0 / sm_120) needs a CUDA >= 12.8 build. 2.14.1 is the current stable; the pytorch.org selector offers cu126 and cu132 for Windows pip, and only cu132 supports sm_120. Driver 610.88 (CUDA 13.3) supports it. Verified: `torch.cuda.is_available()` True, `sm_120` in arch list. |
| 2026-10-26 | S0: install LabRAI requirements with torch pinned to `2.14.1+cu132` in the same pip command | LabRAI asks for `torch>=2.1`; pip could otherwise install the CPU-only PyPI wheel. Resolved versions: numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, transformers 5.20.2, sentence-transformers 6.2.0, huggingface_hub 2.3.0. |
| 2026-10-26 | S0: GPU smoke test, BAAI/bge-small-en-v1.5 on cuda | 5 strings -> embeddings (5, 384); 378 ms first call (warm-up), 11 ms after; 160 MiB peak GPU memory. |
| 2026-10-27 | E1: one engine `run_e1.sh`; `run_step0.sh`, `run_sweep.sh`, `validate.sh` are thin wrappers. All paths handed to the paper's driver are relative to the repo root | Runs on any machine (Windows Git Bash or Linux) without editing; no usernames or local folders end up in result files. `third_party/` stays unchanged: everything is steered through env vars the driver already reads. |
| 2026-10-27 | E1: each run gets `run_info.json` (machine, GPU, torch/CUDA, repo + submodule commit, submodule clean flag) | Results from two machines can be merged and told apart, and we can prove the paper's code was unchanged. |
| 2026-10-27 | E1: commit `metadata.json`, `run_info.json` and summary CSVs; keep `batch_scores.csv`, `logs/`, `rows/` and the embedding cache out of git | Summaries are small and enough for every table; per-window files and logs are bulky raw data, shared as a tarball instead. |
| 2026-10-27 | E1 sweep split between machines by DATASET, not by batch size | Embeddings are cached per (dataset, seed), so one machine doing all batch sizes of a dataset computes each embedding once. Also guarantees no overlap. |

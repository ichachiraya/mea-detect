# Decision log

| Date | Decision | Reason |
|------|----------|--------|
| 2026-10-26 | `src/` layout + `pyproject.toml`, installed with `pip install -e .` | One source of truth for detectors: experiments and the gateway both `import meadetect` from the same code. |
| 2026-10-26 | Download data with the `hf download` CLI into `data/` | `hf` is the current huggingface_hub CLI. The dataset repo has its own `data/` folder, so files land at `data/data/<dataset>/`. |

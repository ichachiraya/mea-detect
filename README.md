# mea-detect

Runtime detection of **LLM model extraction attacks (MEA)** inside an LLM gateway
([LiteLLM](https://github.com/BerriAI/litellm)) in front of a self-hosted model
([Ollama](https://ollama.com)). Senior capstone project.

- Threat: OWASP LLM Top 10:2026, LLM06 Unbounded Consumption
  (Model Extraction and Distillation Theft).
- The base paper evaluates an MMD (Maximum Mean Discrepancy) detector **offline** on large
  windows of 1,500 queries. This project runs it **at runtime, streaming, per API key**, and
  measures whether it catches query-efficient attacks (about 150–1,000 queries) in time.
- Phase 1 is **detect-only**: detectors raise alerts and never block or change requests.

## Folder structure

```
mea-detect/
├── third_party/mmd-llm-mea-detection/   # LabRAI original code (git submodule, read-only)
├── src/meadetect/                        # shared core, used by experiments AND the gateway
│   └── detectors/base.py                # Detector / Alert interface
├── experiments/                         # Track A: experiments (E*)
│   ├── e0_reproduce/                    # reproduce the paper's results
│   ├── e1_window_size/
│   ├── e2_streaming/
│   └── results/                         # CSV results and figures
├── system/                              # Track B: gateway system (S*)
│   ├── guardrail/                       # LiteLLM guardrail that calls meadetect
│   └── replay/                          # traffic replay tool
├── scripts/download_data.sh             # downloads the dataset into data/
├── docs/decisions.md                    # design decision log
└── data/                                # datasets (not committed)
```

## Getting started

Clone with submodules (this pulls the LabRAI code into `third_party/`):

```bash
git clone --recursive <this-repo-url>
cd mea-detect
# If you already cloned without --recursive:
git submodule update --init --recursive
```

Create a virtual environment and install the shared package in editable mode, so code in
`experiments/` and `system/` can `import meadetect`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the dataset (needs bash, e.g. Git Bash on Windows):

```bash
bash scripts/download_data.sh
```

Files land in `data/data/<dataset>/{normal,attacker}/queries.jsonl`.

## Credits

- Paper: Shuze Liu, Qianwen Guo, Yushun Dong (2026). *An Embarrassingly Simple Detector for
  Model Extraction Attacks in Large Language Model API Traffic.*
  [arXiv:2606.05725](https://arxiv.org/abs/2606.05725)
- Original code: [LabRAI/mmd-llm-mea-detection](https://github.com/LabRAI/mmd-llm-mea-detection)
  (MIT License, Copyright (c) 2026 Shuze Liu, Qianwen Guo, and Yushun Dong). It is included
  unchanged as a submodule in `third_party/`.
- Dataset: [ShuzeLiu11/mmd-llm-mea-detection-data](https://huggingface.co/datasets/ShuzeLiu11/mmd-llm-mea-detection-data)
  on Hugging Face. Please respect the original dataset licenses.

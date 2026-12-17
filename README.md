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
│   ├── e3_characteristics/              # E3a attacker-query characteristics + E3_REPORT.md
│   ├── e3_baselines/                    # E3b all baselines across window sizes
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

### Local GPU environment (Windows 11, PowerShell, NVIDIA RTX 50-series)

Tested with Python 3.13.7, RTX 5060 (8 GB), NVIDIA driver 610.88 (CUDA 13.3).
RTX 50-series GPUs need a PyTorch build for CUDA 12.8 or newer; older builds fail with
"no kernel image is available".

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked ("running scripts is disabled"), allow local scripts once for your user:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip

# 2. PyTorch with CUDA 13.2 (FIRST, so pip never pulls the CPU-only build from PyPI)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132

# 3. Check the GPU: must print True and the GPU name
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Shared package + LabRAI experiment dependencies.
#    Pinning torch in the same command stops pip from replacing the CUDA build.
pip install -e . -r third_party/mmd-llm-mea-detection/requirements.txt "torch==2.14.1+cu132" --extra-index-url https://download.pytorch.org/whl/cu132
```

The PyTorch command comes from the selector on <https://pytorch.org/get-started/locally/>
(Windows, Pip, Python, CUDA 13.2).

### Other platforms

Install a PyTorch build that matches your hardware first (see the PyTorch page above), then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r third_party/mmd-llm-mea-detection/requirements.txt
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
  unchanged as a submodule in `third_party/`. The MMD functions in
  `experiments/e1_window_size/e1b/mmd_copy.py` are copied from its
  `MMD_detection/mmd_detector_gpu.py` and keep the MIT notice.
  `experiments/e3_characteristics/e3a_characteristics.py` imports the submodule's
  `Mahalanobis/mahalanobis_detector.py` at run time (read-only; nothing is copied).
- Dataset: [ShuzeLiu11/mmd-llm-mea-detection-data](https://huggingface.co/datasets/ShuzeLiu11/mmd-llm-mea-detection-data)
  on Hugging Face. Please respect the original dataset licenses.

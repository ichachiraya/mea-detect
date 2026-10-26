#!/usr/bin/env bash
# Download the MMD-LLM-MEA detection dataset from Hugging Face into data/.
#
# The dataset repo itself has a top-level data/ folder, so files land at
#   data/data/<dataset>/{normal,attacker}/queries.jsonl
# (nested). Note: the LabRAI README expects data/<dataset>/ instead.
#
# Requires the `hf` CLI: pip install -U huggingface_hub
# Respect the original dataset licenses (see data/README.md and data/LICENSE after download).
set -euo pipefail

REPO_ID="ShuzeLiu11/mmd-llm-mea-detection-data"

# Resolve data/ relative to the repo root, so the script works from any directory.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

if ! command -v hf >/dev/null 2>&1; then
    echo "Error: 'hf' CLI not found. Install it with: pip install -U huggingface_hub" >&2
    exit 1
fi

mkdir -p "${DATA_DIR}"
hf download "${REPO_ID}" --repo-type dataset --local-dir "${DATA_DIR}"

echo "Done. Datasets are in ${DATA_DIR}/data/"

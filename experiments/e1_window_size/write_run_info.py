"""Write run_info.json next to each finished E1 run: which machine produced it, and with what software.

Called by run_e1.sh after every (dataset, batch size). For each method and seed it looks at
<results-dir>/outputs/<method>/<dataset>_seed<seed>_bs<batch size>/ and, if the run finished
(metadata.json exists) but has no run_info.json yet, writes one. Existing run_info.json files
are never overwritten, so a run keeps the label of the machine that actually computed it.
"""

import argparse
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = ROOT / "third_party" / "mmd-llm-mea-detection"


def git(args: list[str], cwd: Path) -> str:
    """Run a git command and return its output ('' if git is unavailable)."""
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment_info(machine: str) -> dict:
    """Machine, GPU and software versions shared by all runs stamped in this call."""
    import torch  # imported here so --help works without torch

    cuda = torch.cuda.is_available()
    return {
        "machine": machine,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "repo_commit": git(["rev-parse", "HEAD"], ROOT),
        "third_party_commit": git(["rev-parse", "HEAD"], SUBMODULE),
        # Hard rule: third_party must stay unchanged. Record it so a merged result can be checked.
        "third_party_clean": git(["status", "--porcelain"], SUBMODULE) == "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="relative to the repo root")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seeds", required=True, help='space separated, e.g. "1 20 42"')
    parser.add_argument("--methods", required=True, help='space separated, e.g. "MMD Mahalanobis"')
    parser.add_argument("--machine", required=True)
    args = parser.parse_args()

    info = None
    for method in args.methods.split():
        for seed in args.seeds.split():
            run_dir = ROOT / args.results_dir / "outputs" / method.lower() / f"{args.dataset}_seed{seed}_bs{args.batch_size}"
            target = run_dir / "run_info.json"
            if not (run_dir / "metadata.json").exists() or target.exists():
                continue
            if info is None:
                info = environment_info(args.machine)
            record = {**info, "method": method, "dataset": args.dataset, "seed": int(seed),
                      "batch_size": args.batch_size,
                      "stamped_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

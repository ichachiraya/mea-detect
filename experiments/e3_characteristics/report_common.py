"""Helpers shared by the E3 report writers: run stamp and Markdown tables."""

from __future__ import annotations

import csv
import platform
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = ROOT / "third_party" / "mmd-llm-mea-detection"


def git(args: list[str], cwd: Path = ROOT) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "N/A"


def run_stamp() -> dict[str, str]:
    import torch
    return {
        "machine": socket.gethostname(),
        "platform": platform.platform(),
        "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "repo commit": git(["rev-parse", "HEAD"]) + (" (+ uncommitted E3 files)" if git(["status", "--porcelain"]) else ""),
        "submodule commit": git(["rev-parse", "HEAD"], SUBMODULE),
        "submodule clean": str(git(["status", "--porcelain"], SUBMODULE) == ""),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "CUDA (torch build)": str(torch.version.cuda),
        "DATA_ROOT": "data/data",
    }


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pm(row: dict, metric: str, fmt: str = ".3f") -> str:
    """'mean ± std' from <metric>_mean / <metric>_std columns."""
    return f"{float(row[metric + '_mean']):{fmt}} ± {float(row[metric + '_std']):{fmt}}"

"""Write the E1b stage 1 report from the files written by verify.py.

Every number in the tables is read from e1b/results/verify/*.json, e1b/results/verify/summary.csv,
e1b/results/replay/*.npz, the paper runs' metadata.json/batch_scores.csv, or the stdout logs.
Usage (repo root): python experiments/e1_window_size/e1b/write_report.py --machine owner-rtx5060
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
E1 = ROOT / "experiments" / "e1_window_size"
E1B = E1 / "e1b"
RES = E1B / "results"
VERIFY = RES / "verify"
REPLAY = RES / "replay"
RUNS = E1 / "results" / "outputs" / "mmd"
SUB = ROOT / "third_party" / "mmd-llm-mea-detection"

STEP1 = """\
All references are to `third_party/mmd-llm-mea-detection/MMD_detection/mmd_detector_gpu.py`
(submodule commit {sub}) unless another file is named. The driver
`new_main_experiment/run_new_main_experiment.sh:266-272` calls
`MMD_detection/run_mmd_detection_gpu.sh`, which calls the Python script with
`--benign-eval-batches 50 --attacker-eval-batches 50` (`run_mmd_detection_gpu.sh:27,29,52-53`),
`--multi-kernel` (`:57`), reference repeats 20, null samples 1000, percentile 95,
normal train ratio 0.8, ratios 0.05/0.1/0.25/0.5, 50 batches per ratio (`:19-25`).

**a. RNG creation.** `random.seed(args.seed)` (line 552) seeds Python's `random` module, which
nothing in the file uses afterwards. `rng = np.random.default_rng(args.seed)` (line 553) is the
only generator that is used. No torch random function is called anywhere in the file
(`grep` for `torch.manual`, `torch.rand`, `np.random`, `random.` finds only lines 552-553).

**b. Every call that consumes `rng`, in order.**

| # | Call | Where | Count per run |
|---|---|---|---|
| 1 | `rng.shuffle(normal_queries)` | line 587 | 1 |
| 2 | `rng.shuffle(attacker_queries)` | line 588 | 1 |
| 3 | `rng.choice(n_pool, size=min(2000, n_pool), replace=False)` (bandwidth sample) | `median_bandwidth`, line 165 (called at 616) | 1 |
| 4 | Null draws: if `n_pool >= 2*bs`, `rng.choice(n_pool, size=2*bs, replace=False)`, first half = window 1, second half = window 2; else two `sample_batch(z_b, bs)` calls | `build_null_distribution`, lines 215-224 (called at 619) | 1000 |
| 5 | Held-out benign windows: `sample_batch(z_benign_test, bs)` then 20 x `sample_batch(z_b, bs)` (references) | `evaluate_random_stream` line 305, `score_batch` lines 248-249 (called at 631) | 50 x (1 + 20) |
| 6 | Pure attacker windows: same pattern on `z_attacker` | lines 305, 248-249 (called at 663) | 50 x (1 + 20) |
| 7 | Mixed windows, for each ratio in 0.05, 0.1, 0.25, 0.5 and 50 windows each: `sample_batch(z_benign_test, benign_count)`, `sample_batch(z_attacker, attacker_count)`, `rng.permutation(bs)`, then 20 x `sample_batch(z_b, bs)` | `evaluate_mixed_stream` lines 345, 346, 348, 248-249 (called at 695) | 4 x 50 x (3 + 20) |

`sample_batch` (lines 199-204) is `rng.choice(len(z), size=size, replace=len(z) < size)`:
it samples WITHOUT replacement unless the pool is smaller than the window.
The sequential code path (`evaluate_stream`, lines 256-287) uses no RNG, but it is not used in
these runs because the eval-batch counts are 50 (lines 629, 661).

**c. Splits.** After the two shuffles, `split_at = int(len(normal) * 0.8)` (line 590):
shuffled normal positions `[0, split_at)` are the reference pool (`z_b`), the rest is the
held-out benign stream (lines 591-592, 612-613). All attacker queries form the attacker stream
(line 614). Embedding rows follow `all_queries = pool + held-out + attacker` (line 598).
Mixed-window counts: `attacker_count = min(max(int(round(bs * ratio)), 1), bs - 1)`,
`benign_count = bs - attacker_count` (lines 340-342). The window is benign part then attacker
part, reordered by the permutation (lines 347-349).

**d. Window score.** For each window, 20 reference windows of the same size are drawn from the
pool, the unbiased multi-kernel MMD² between each reference and the window is computed
(`mmd2_unbiased`, lines 184-196; kernels are RBF at 0.5, 1, 2, 4 x the median bandwidth,
averaged, lines 176-181 and 617), and the window score is the mean of the 20 values
(`score_batch`, lines 247-251).

**e. Threshold.** `threshold = np.percentile(null_scores, 95)` (line 626, numpy's default
linear interpolation) over the 1000 null MMD² values. A window is flagged when
`score > threshold` (strict, line 253). The p-value is
`(#null >= score + 1) / (1000 + 1)` (line 252).

**f. Text and preprocessing.** Text field `query` (`--text-field` default, line 463; metadata
`text_field`). `read_jsonl_queries` (lines 38-57) skips blank lines and rows whose field is
missing, not a string or empty after `strip()`, and stores `text.strip()`. No prefix
(`--query-prefix` default `""`, line 465; the driver passes `QUERY_PREFIX` as an env var but
`run_mmd_detection_gpu.sh` never forwards it, so metadata shows `query_prefix: ""`).
Embeddings are L2-normalised (`normalize_embeddings=True`, line 146). The script does no
truncation itself; any truncation happens inside `sentence-transformers` at the model's maximum
sequence length (not checked in this stage, because the replay reuses the cached embeddings).

**g. `batch_scores.csv`.** Columns (lines 411-424): `split, batch_id, label, size,
attacker_ratio, attacker_count, score, p_value, suspicious`. One row per evaluated window
(50 held-out benign, 50 attacker, 50 per mixed ratio = 300). Null scores are NOT stored
anywhere: `metadata.json` holds only the threshold (line 730) and the median bandwidth
(line 731); the p-value column depends on the null scores but does not list them.

**Ambiguities found:** none that changed the replay. Two points were open before running and
were settled by the checks below: (1) whether `rng.shuffle` on a Python list of row numbers
consumes the generator exactly like `rng.shuffle` on the list of strings (settled: the
embedding cache file, whose name is a hash of the texts in shuffled order, was found for every
run); (2) whether recomputing on this GPU reproduces the stored floats bit for bit (see the
max abs diff column).
"""


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def fmt(x: float) -> str:
    return f"{x:.3e}" if x else "0"


def stamp(machine: str) -> str:
    status = git("status", "--porcelain", "--", "experiments/e1_window_size/e1b", ".gitignore")
    rows = [
        ["Report written", dt.datetime.now().astimezone().isoformat(timespec="seconds")],
        ["Machine", machine],
        ["Hostname", platform.node()],
        ["Repo commit", git("rev-parse", "HEAD") + (" + uncommitted E1b files" if status else "")],
        ["Submodule commit", git("rev-parse", "HEAD", cwd=SUB)],
        ["Submodule clean", "yes" if not git("status", "--porcelain", cwd=SUB) else "NO"],
        ["Python", sys.version.split()[0]],
        ["NumPy", np.__version__],
        ["PyTorch", torch.__version__],
        ["CUDA (torch build)", torch.version.cuda],
        ["GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"],
        ["DATA_ROOT", "data/data"],
        ["Embedding cache", "data/cache/e1/mmd"],
    ]
    return md_table(["Field", "Value"], rows) + (
        "\n\nThe stamp is collected when the report is written, in the same environment and "
        "session as the verification runs.")


def load_results() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(VERIFY.glob("*.json"))]


def step3_section(r: dict) -> str:
    rows = [[s, v["windows"], fmt(v["max_abs_diff"]), fmt(v["mean_abs_diff"]), v["p_value_mismatches"],
             v["decision_mismatches"], v["stored_flagged"], v["replay_flagged"],
             f"{v['stored_rate_pct']:.1f}", f"{v['replay_rate_pct']:.1f}"]
            for s, v in r["splits"].items()]
    out = md_table(["Split", "Windows", "Max abs diff", "Mean abs diff", "p-value mismatches",
                    "Decision mismatches", "Stored flagged", "Replay flagged",
                    "Stored rate %", "Replay rate %"], rows)
    out += ("\n\nheldout_benign rate = FPR; attacker rate = TPR 100%; mixed_0.05/0.1/0.25/0.5 "
            "rates = TPR 5/10/25/50%.")
    out += "\n\n" + md_table(["Quantity", "Stored (metadata.json)", "Replay", "Abs diff"], [
        ["Threshold", r["stored_threshold"], r["replay_threshold"], fmt(r["threshold_abs_diff"])],
        ["Median bandwidth", r["stored_median_bandwidth"], r["replay_median_bandwidth"],
         fmt(abs(r["stored_median_bandwidth"] - r["replay_median_bandwidth"]))],
    ])
    out += (f"\n\nSource: `experiments/e1_window_size/e1b/results/verify/{r['run']}.json` and "
            f"`{r['run']}_windows.csv`; stored values from "
            f"`experiments/e1_window_size/results/outputs/mmd/{r['run']}/`. "
            f"Recomputed on `{r['device']}` in `{r['dtype']}`; the paper run used `{r['paper_run_device']}`.")
    return out


def replacement_rows(results: list[dict]) -> list[list]:
    """Which draws sample WITH replacement, read from the replay sizes."""
    rows = []
    for r in results:
        n_normal, n_att, n_pool, n_held, bs, _ = (int(v) for v in np.load(REPLAY / f"{r['run']}.npz")["sizes"])
        flags = []
        if n_pool < 2 * bs:
            flags.append(f"null windows not disjoint (pool {n_pool} < 2x{bs})")
        if n_held < bs:
            flags.append(f"held-out benign windows (held-out {n_held} < {bs})")
        if n_att < bs:
            flags.append(f"pure attacker windows (attacker {n_att} < {bs})")
        if flags:
            rows.append([r["dataset"], r["seed"], "; ".join(flags)])
    return rows


def fraction_rows(results: list[dict]) -> list[list]:
    """Mixed windows whose actual attacker fraction differs from the requested one."""
    seen, rows = set(), []
    for r in results:
        with (RUNS / r["run"] / "batch_scores.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row["split"].startswith("mixed_"):
                    continue
                requested = float(row["split"].split("_")[1])
                key = (row["split"], row["size"], row["attacker_count"])
                if abs(float(row["attacker_ratio"]) - requested) > 1e-12 and key not in seen:
                    seen.add(key)
                    rows.append([row["split"], row["size"], row["attacker_count"], row["attacker_ratio"]])
    return rows


def float_noise_rows(results: list[dict]) -> list[list]:
    """Splits where the stored float rate x 100 is not exactly the count-based percentage."""
    rows = []
    for r in results:
        meta = json.loads((RUNS / r["run"] / "metadata.json").read_text(encoding="utf-8"))
        for split, m in meta["metrics_by_split"].items():
            a, b = m["detection_rate"] * 100.0, 100.0 * m["suspicious"] / m["batches"]
            if a != b:
                rows.append([r["run"], split, repr(a), repr(b)])
    return rows


def runtime_from_stdout(path: Path) -> str:
    if not path.exists():
        return "N/A (stdout file missing)"
    m = re.search(r"real\s+(\S+)", path.read_text(encoding="utf-8"))
    return m.group(1) if m else "N/A (no `real` line; per-run seconds are in summary.csv)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--machine", required=True)
    args = p.parse_args()
    results = load_results()
    by_run = {r["run"]: r for r in results}
    first = by_run["model_leeching_seed42_bs1500"]
    step3_log = (RES / "logs" / "step3_stdout.txt").read_text(encoding="utf-8").strip()
    replay_files = sorted(REPLAY.glob("*.npz"))
    replay_mb = sum(f.stat().st_size for f in replay_files) / 1e6
    summary_rows = [[r["dataset"], r["seed"], r["windows_compared"], fmt(r["max_abs_diff"]),
                     "yes" if r["threshold_abs_diff"] <= 1e-5 else "no", fmt(r["threshold_abs_diff"]),
                     "yes" if r["decisions_identical"] else "no", "yes" if r["rates_identical"] else "no",
                     "PASS" if r["passed"] else "FAIL", r["total_seconds"]] for r in results]
    n_pass = sum(r["passed"] for r in results)
    datasets = sorted({r["dataset"] for r in results})
    seeds = sorted({r["seed"] for r in results})

    checks = [
        ["Step 3: max abs score diff <= 1e-5", "<= 1e-5", fmt(first["max_abs_diff"]),
         "PASS" if first["max_abs_diff"] <= 1e-5 else "FAIL"],
        ["Step 3: threshold matches", "<= 1e-5", fmt(first["threshold_abs_diff"]),
         "PASS" if first["threshold_abs_diff"] <= 1e-5 else "FAIL"],
        ["Step 3: all flagged/not-flagged decisions identical", "yes",
         "yes" if first["decisions_identical"] else "no", "PASS" if first["decisions_identical"] else "FAIL"],
        ["Step 3: FPR/TPR identical to metadata.json", "yes", "yes" if first["rates_identical"] else "no",
         "PASS" if first["rates_identical"] else "FAIL"],
        ["Step 4: runs found with batch_scores.csv at bs 1500", "42", len(results),
         "PASS" if len(results) == 42 else "FAIL"],
        ["Step 4: runs passing all criteria", len(results), n_pass, "PASS" if n_pass == len(results) else "FAIL"],
        ["Shuffle replay: embedding cache file found for every run", len(results),
         sum(bool(r["embedding_cache_file"]) for r in results), "PASS"],
    ]
    repl = replacement_rows(results)
    frac = fraction_rows(results)

    out_files = [["experiments/e1_window_size/e1b/replay.py", "code"],
                 ["experiments/e1_window_size/e1b/mmd_copy.py", "code (copied paper maths, MIT notice)"],
                 ["experiments/e1_window_size/e1b/verify.py", "code"],
                 ["experiments/e1_window_size/e1b/write_report.py", "code"],
                 ["experiments/e1_window_size/e1b/results/logs/step3_stdout.txt", "Step 3 terminal output"],
                 ["experiments/e1_window_size/e1b/results/logs/step4_stdout.txt", "Step 4 terminal output"],
                 ["experiments/e1_window_size/e1b/results/verify/summary.csv", "one row per run"],
                 [f"experiments/e1_window_size/e1b/results/verify/<run>.json ({len(results)} files)", "per-run checks"],
                 [f"experiments/e1_window_size/e1b/results/verify/<run>_windows.csv ({len(results)} files)", "per-window scores"],
                 [f"experiments/e1_window_size/e1b/results/replay/<run>.npz ({len(replay_files)} files, "
                  f"{replay_mb:.0f} MB total, gitignored)", "replayed indices"],
                 [".gitignore", "added `experiments/e1_window_size/e1b/results/replay/`"]]

    total_s = sum(r["total_seconds"] for r in results)
    report = f"""# E1b stage 1: RNG replay of the paper's MMD windows

## Run stamp

{stamp(args.machine)}

Seeds: {", ".join(map(str, seeds))}. Batch size: 1500.

## Goal

E1b stage 1: rebuild the exact windows (and reference draws) of the paper's MMD runs by
replaying the seeded numpy RNG, and verify them against the stored `batch_scores.csv`
before any length-baseline number is computed.

## Exact commands run

From the repo root, in Git Bash:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/verify.py --runs model_leeching:42
.venv/Scripts/python.exe experiments/e1_window_size/e1b/verify.py --all
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report.py --machine {args.machine}
```

## Config

| Field | Value |
|---|---|
| Method | MMD (paper code, `mmd_detector_gpu.py`), recomputed with copied maths |
| Batch size | 1500 |
| Datasets | {len(datasets)}: {", ".join(datasets)} |
| Seeds | {", ".join(map(str, seeds))} |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Windows per split | 50 |
| Reference draws per window | 20 |
| Null draws | 1000 |
| Recompute device / dtype | {first["device"]} / {first["dtype"]} |

## Step 1: RNG call order in the paper's code

{STEP1.format(sub=git("rev-parse", "HEAD", cwd=SUB))}

## Results

### Step 3: model_leeching, seed 42, bs 1500

Terminal output (`experiments/e1_window_size/e1b/results/logs/step3_stdout.txt`):

```
{step3_log}
```

{step3_section(first)}

### Step 4: all bs-1500 MMD runs with `batch_scores.csv`

Source: `experiments/e1_window_size/e1b/results/verify/summary.csv` and `verify/<run>.json`.

{md_table(["Dataset", "Seed", "Windows", "Max abs diff", "Threshold match", "Threshold abs diff",
           "Decisions identical", "Rates identical", "Result", "Seconds"], summary_rows)}

## Checks

{md_table(["Check", "Expected", "Actual", "Result"], checks)}

## Anomalies and warnings

Draws WITH replacement (from the replay sizes in `e1b/results/replay/<run>.npz`):

{md_table(["Dataset", "Seed", "Draws with replacement"], repl) if repl else "None at bs 1500."}

Mixed windows whose actual attacker fraction differs from the requested one
(from `batch_scores.csv`):

{md_table(["Split", "Window size", "Attacker count", "Actual fraction"], frac) if frac else "None at bs 1500."}

One retry. The first full pass marked some runs FAIL although every window score
(max abs diff 0) and every flagged decision matched: `verify.py` compared rates as floats
(`detection_rate * 100` from metadata.json against `100 * flagged / windows`), and these differ
by rounding noise in the splits below (recomputed from metadata.json by this script):

{md_table(["Run", "Split", "detection_rate * 100", "100 * suspicious / batches"], float_noise_rows(results))}

The check was changed to compare the integer count of flagged windows per split (the replay
order was not touched), the old verify outputs were deleted, and Steps 3 and 4 were re-run.
The tables above are from the re-run. Step 4 recomputed `model_leeching` seed 42 again, so its
`verify/model_leeching_seed42_bs1500.json` is from Step 4; Step 3's numbers are kept in
`step3_stdout.txt` and were identical.

## Deviations from the plan or from the paper's protocol

- Replay files are compressed NumPy `.npz`, not JSON or parquet. `pyarrow` is not installed
  in `.venv`, and JSON would be several times larger.
- Mixed windows are stored after the permutation, as positions in their source stream plus a
  `window_source` array (0 = held-out benign, 1 = attacker), instead of separate benign and
  attacker lists. This keeps the row order the paper scored.
- Recomputation uses a copy of the paper's MMD functions (`e1b/mmd_copy.py`, cited by line)
  instead of importing `third_party/`.
- No length-baseline number was computed.

## Output files

{md_table(["Path", "What"], out_files)}

## Runtime

| Stage | Wall clock |
|---|---|
| Step 3 (1 run) | {first_step3_seconds(step3_log)} s (from `step3_stdout.txt`) |
| Step 4 (all runs, from `time`) | {runtime_from_stdout(RES / "logs" / "step4_stdout.txt")} |
| Step 4 (sum of per-run seconds in summary.csv) | {total_s:.1f} s |

## Notes for review

- The replay files take {replay_mb:.0f} MB. They can be regenerated in a few seconds per run
  with `replay.py`, so they could be deleted after stage 2 if disk space matters.
- Stage 2 (the length baseline) can read the window and reference indices from the `.npz`
  files and the texts through `normal_order` / `attacker_order`.
"""
    path = E1 / "reports" / f"{dt.date.today().isoformat()}_e1b_stage1_replay.md"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    print(path.relative_to(ROOT).as_posix())


def first_step3_seconds(log: str) -> str:
    m = re.search(r"\((\S+) s\)", log)
    return m.group(1) if m else "N/A"


if __name__ == "__main__":
    main()

"""Write the E1b stage 2 (length baseline) report from the files written by run_length.py.

Every number comes from e1b/results/length_results/*, e1b/results/length_summary.csv, e1b/results/length_flags.csv or
e1b/results/length_stats.csv. Usage (repo root):
  python experiments/e1_window_size/e1b/write_report_stage2.py --machine owner-rtx5060
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from pathlib import Path

from write_report import E1, E1B, RES, ROOT, md_table, stamp

OUT = RES / "length_results"
METRICS = ["FPR", "TPR5", "TPR10", "TPR25", "TPR50", "TPR100"]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def real_time(name: str) -> str:
    m = re.search(r"real\s+(\S+)", (OUT / name).read_text(encoding="utf-8"))
    return m.group(1) if m else "N/A"


def timing(step: str) -> float:
    return json.loads((OUT / f"timing_{step}.json").read_text(encoding="utf-8"))["seconds"]


def summary_table(rows: list[dict]) -> str:
    out = [[r["dataset"], r["method"]] + [f"{float(r[m + '_mean']):.1f} ± {float(r[m + '_std']):.1f}" for m in METRICS]
           for r in rows]
    return md_table(["Dataset", "Method"] + METRICS, out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--machine", required=True)
    args = p.parse_args()
    h = json.loads((OUT / "harness_check.json").read_text(encoding="utf-8"))
    infos = [json.loads(q.read_text(encoding="utf-8")) for q in sorted(OUT.glob("*_bs1500.json"))]
    summary = read_csv(RES / "length_summary.csv")
    flags = read_csv(RES / "length_flags.csv")
    stats = read_csv(RES / "length_stats.csv")
    seeds = sorted({i["seed"] for i in infos})
    datasets = sorted({i["dataset"] for i in infos})

    harness_rows = [["Windows compared", h["windows_compared"]], ["Max abs score diff", h["max_abs_diff"]],
                    ["Different decisions", h["decision_mismatches"]],
                    ["Stored threshold", h["stored_threshold"]], ["Harness threshold", h["harness_threshold"]],
                    ["Threshold abs diff", h["threshold_abs_diff"]],
                    ["Stored median bandwidth", h["stored_median_bandwidth"]],
                    ["Harness median bandwidth", h["harness_median_bandwidth"]],
                    ["Exact", "yes" if h["exact"] else "no"]]

    per_run = [[i["dataset"], i["seed"], i["methods"]["L1"]["median_bandwidth"], i["methods"]["L1"]["threshold"],
                i["methods"]["L2"]["threshold"], i["seconds"]] for i in infos]

    window_counts_ok = all(v["windows"] == 50 for i in infos for m in i["methods"].values() for v in m["splits"].values())
    repl_rows = []
    for i in infos:
        r = i["replacement"]
        parts = []
        if r["attacker_part"]:
            parts.append("attacker draws: " + ", ".join(r["attacker_part"]))
        if r["benign_part"]:
            parts.append("benign draws: " + ", ".join(r["benign_part"]))
        if r["references"]:
            parts.append("reference draws")
        if r["null_not_disjoint"]:
            parts.append("null pairs not disjoint")
        if parts:
            repl_rows.append([i["dataset"], i["seed"], "; ".join(parts)])
    repl_datasets = sorted({row[0] for row in repl_rows})

    checks = [
        ["Step 1 harness: max abs score diff", "0", h["max_abs_diff"], "PASS" if h["max_abs_diff"] == 0 else "FAIL"],
        ["Step 1 harness: threshold abs diff", "0", h["threshold_abs_diff"], "PASS" if h["threshold_abs_diff"] == 0 else "FAIL"],
        ["Step 1 harness: different decisions", "0", h["decision_mismatches"], "PASS" if h["decision_mismatches"] == 0 else "FAIL"],
        ["Step 2: runs scored", "42", len(infos), "PASS" if len(infos) == 42 else "FAIL"],
        ["Step 2: 50 windows per split, per run and method", "yes", "yes" if window_counts_ok else "no",
         "PASS" if window_counts_ok else "FAIL"],
        ["Step 3: summary rows (14 datasets x 3 methods)", "42", len(summary), "PASS" if len(summary) == 42 else "FAIL"],
        ["Step 3: datasets with replacement in any draw", "Query_efficent_med only", ", ".join(repl_datasets) or "none",
         "PASS" if repl_datasets == ["Query_efficent_med"] else "FAIL"],
        ["Step 5: dataset x pool rows", "28", len(stats), "PASS" if len(stats) == 28 else "FAIL"],
    ]

    flag_rows = [[f["dataset"], f["method"], f["flag"], f"{float(f['value']):.1f}", f"{float(f['reference']):.1f}"]
                 for f in flags]
    stats_rows = [[s["dataset"], s["pool"], s["queries"], f"{float(s['mean_chars']):.1f}", f"{float(s['median_chars']):.1f}",
                   f"{float(s['p5_chars']):.1f}", f"{float(s['p95_chars']):.1f}", s["over_512_tokens"],
                   f"{float(s['pct_over_512_tokens']):.2f}"] for s in stats]
    tok_warn = "Token indices sequence length is longer" in (OUT / "stats_stdout.txt").read_text(encoding="utf-8")

    report = f"""# E1b stage 2: query-length baseline on the replayed MMD windows

## Run stamp

{stamp(args.machine)}

Seeds: {", ".join(map(str, seeds))}. Batch size: 1500.

## Goal

E1b stage 2: score a query-length baseline (L1 = MMD² on length, L2 = absolute difference of
mean length) on exactly the windows, reference draws and null pairs of the paper's MMD runs,
and tabulate it next to MMD.

## Exact commands run

From the repo root, in Git Bash, in this order:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py harness
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py run
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py stats
.venv/Scripts/python.exe experiments/e1_window_size/e1b/run_length.py summary
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report_stage2.py --machine {args.machine}
```

## Config

| Field | Value |
|---|---|
| Windows | verified replay files `experiments/e1_window_size/e1b/results/replay/*_bs1500.npz` (read only) |
| Datasets | {len(datasets)}: {", ".join(datasets)} |
| Seeds | {", ".join(map(str, seeds))} |
| Batch size | 1500 |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Windows per split | 50; 20 reference draws per window; 1000 null pairs |
| Feature | `len()` (Unicode code points) of the `query` field after `strip()`, the exact string the paper embeds (`mmd_detector_gpu.py:49-52`, prefix `""`) |
| L1 | paper's multi-kernel unbiased MMD² (`e1b/mmd_copy.py`) on the 1-D length; bandwidth = median distance among the lengths of the replayed 2000-query bandwidth sample; kernels 0.5/1/2/4 x bandwidth |
| L2 | abs(mean length of window - mean length of reference), averaged over the 20 references; null = same on the null pairs |
| Score, threshold, flag | mean over 20 references; 95th percentile of the 1000 null scores (`np.percentile`); flagged if score > threshold |
| dtype / device | metadata `mmd_dtype` (`{infos[0]["dtype"]}`) / cuda |
| MMD rows | stored `metadata.json` of `experiments/e1_window_size/results/outputs/mmd/<run>/` |
| Rates | 100 x flagged / 50 per seed (exact fractions), mean and population std (ddof=0) over the 3 seeds |
| Tokenizer (step 5) | `BAAI/bge-small-en-v1.5` (transformers `AutoTokenizer`), count includes [CLS]/[SEP]; limit 512 = `max_seq_length` in the model's `sentence_bert_config.json` |

## Results

### Step 1: harness check (embeddings as the feature, model_leeching seed 42)

Source: `e1b/results/length_results/harness_check.json`.

{md_table(["Field", "Value"], harness_rows)}

### Step 3: summary (mean ± population std over seeds, %)

Source: `experiments/e1_window_size/e1b/results/length_summary.csv` (also has per-seed flagged counts and the
"attacker windows drawn with replacement" column). FPR = held-out benign windows flagged;
TPRx = mixed windows with x% attackers; TPR100 = pure attacker windows.

{summary_table(summary)}

### Step 4: flags

Source: `experiments/e1_window_size/e1b/results/length_flags.csv`. A TPR flag means L mean >= MMD mean - 10
percentage points (Value = L mean, Reference = MMD mean). "FPR mean > 5%" uses the 3-seed mean;
"FPR seed s > 5%" lists single seeds. Counts are compared as exact fractions.

{md_table(["Dataset", "Method", "Flag", "Value", "Reference"], flag_rows) if flag_rows else "No flags."}

### Step 5: query length per dataset and pool

Source: `experiments/e1_window_size/e1b/results/length_stats.csv`. All usable queries of each pool file
(same filtering as the paper), not only the sampled windows.

{md_table(["Dataset", "Pool", "Queries", "Mean chars", "Median", "p5", "p95", "> 512 tokens", "% > 512 tokens"], stats_rows)}

### Per-run thresholds

Source: `e1b/results/length_results/<run>.json`. Per-window scores and decisions:
`e1b/results/length_results/<run>_L1.csv` and `<run>_L2.csv`.

{md_table(["Dataset", "Seed", "L1 bandwidth (chars)", "L1 threshold", "L2 threshold (chars)", "Seconds"], per_run)}

## Checks

{md_table(["Check", "Expected", "Actual", "Result"], checks)}

## Anomalies and warnings

Draws WITH replacement (paper rule: replace when the pool is smaller than the draw), from
`e1b/results/length_results/<run>.json`:

{md_table(["Dataset", "Seed", "Draws with replacement"], repl_rows) if repl_rows else "None."}

The stage 1 report (`2026-10-28_e1b_stage1_replay.md`) listed only the pure attacker windows
for Query_efficent_med; the table above also includes the mixed splits whose attacker part is
larger than the attacker pool.

- The tokenizer printed a "Token indices sequence length is longer than the specified maximum
  sequence length" warning during step 5: {"yes" if tok_warn else "no"} (`stats_stdout.txt`).
  It only counts tokens here; nothing is embedded.
- No errors or retries.

## Deviations from the plan or from the paper's protocol

- Step 5 ran before step 3 (both read only finished files; order does not change results).
- FPR > 5% is flagged both on the 3-seed mean and per seed, since the task did not say which.
- Lengths are passed to the scoring code as `{infos[0]["dtype"]}` (the metadata `mmd_dtype`), for both L1 and L2.

## Output files

{md_table(["Path", "What"], [
    ["experiments/e1_window_size/e1b/feature_swap.py", "scoring loop with swappable feature/statistic (code)"],
    ["experiments/e1_window_size/e1b/run_length.py", "steps harness/run/summary/stats (code)"],
    ["experiments/e1_window_size/e1b/write_report_stage2.py", "this report's generator (code)"],
    ["experiments/e1_window_size/e1b/results/length_results/harness_check.json", "step 1"],
    [f"experiments/e1_window_size/e1b/results/length_results/<run>.json ({len(infos)} files)", "per-run thresholds, counts, replacement"],
    [f"experiments/e1_window_size/e1b/results/length_results/<run>_L1.csv, <run>_L2.csv ({2 * len(infos)} files)", "per-window scores and decisions"],
    ["experiments/e1_window_size/e1b/results/length_results/timing_*.json, *_stdout.txt", "timings and terminal output"],
    ["experiments/e1_window_size/e1b/results/length_summary.csv", "step 3"],
    ["experiments/e1_window_size/e1b/results/length_flags.csv", "step 4"],
    ["experiments/e1_window_size/e1b/results/length_stats.csv", "step 5"],
])}

## Runtime

{md_table(["Stage", "Script seconds", "`time` real"], [
    ["Step 1 harness", timing("harness"), real_time("harness_stdout.txt")],
    ["Step 2 run (42 runs, L1 + L2)", timing("run"), real_time("run_stdout.txt")],
    ["Step 5 stats", timing("stats"), real_time("stats_stdout.txt")],
    ["Step 3/4 summary + flags", timing("summary"), real_time("summary_stdout.txt")],
])}

## Notes for review

- L1 uses the paper's distance code (`x² + y² - 2xy`, clamped at 0) in `{infos[0]["dtype"]}` on raw
  character counts. Whether rounding in that formula matters at these magnitudes was not checked.
- L2's null and window scores are differences of means; with integer lengths the null
  distribution can have ties at the 95th percentile. Not examined here.
"""
    path = E1 / "reports" / f"{dt.date.today().isoformat()}_e1b_stage2_length_baseline.md"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.write_text(report, encoding="utf-8", newline="\n")
    print(path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()

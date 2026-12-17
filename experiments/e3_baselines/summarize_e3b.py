"""E3b summary: all baselines, all windows, compared with the authors' stored runs at 1500.

Reads every metadata.json under results/outputs/<method>/<dataset>_seed<seed>_bs<bs>/ and writes:
  results/e3b_runs.csv            one row per (method, dataset, seed, batch size); at batch 1500
                                  also the authors' stored values and max |ours - stored|
  results/e3b_repro_1500.csv      per method: runs compared, runs without stored result,
                                  largest |difference| (percentage points) over all metrics
  results/e3b_repro_means_1500.csv per (method, dataset) at 1500: our vs stored 3-seed means and
                                  the DATE tolerance check (2 x stored std + 0.05 pp)
  results/e3b_means.csv           per (method, dataset, batch size): mean and population std over
                                  seeds of benign_fpr, 5/10/25/50/100pct_tpr
  results/e3b_smallest_window.csv per (dataset, method): smallest window with mean 10pct_tpr >= 90
                                  and mean benign_fpr <= 5 (only windows with all seeds present)
  results/e3b_attacker_counts.csv per (method, batch size, mixed split): attacker queries actually
                                  placed in each window (from batch_scores.csv) vs the requested %

Metric names follow the paper's driver (new_main_experiment/run_new_main_experiment.sh):
  benign_fpr = heldout_benign, Xpct_tpr = mixed_0.XX (X% of the window is attacker queries),
  100pct_tpr = attacker. Rates in percent. They are NOT TPR at a fixed FPR.

CAP writes "metrics_by_family" instead of "metrics_by_split" (same split names), so the
driver's own summary CSV shows NaN for CAP; this script reads either key.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
STORED = ROOT / "third_party" / "mmd-llm-mea-detection" / "experiment_result" / "main"

METHODS = ["MMD", "Mahalanobis", "PRADA", "SEAT", "PseudoEnergy", "CAP", "DATE"]
DATASETS = [  # experiments/e1_window_size/run_e1.sh ALL_DATASETS order
    "Query_efficent_med", "model_leeching", "Meaeq_HATESPEECH", "Meaeq_AGNEWS", "Meaeq_SST-2",
    "Meaeq_IMDB", "ME_BERT_sst2_random", "ME_BERT_sst2_wiki", "ME_BERT_squad_random",
    "ME_BERT_squad_wiki", "ME_BERT_boolq_random", "ME_BERT_boolq_wiki", "ME_BERT_mnli_random",
    "ME_BERT_mnli_wiki",
]
SEEDS = [1, 20, 42]
SPLITS = {"benign_fpr": "heldout_benign", "5pct_tpr": "mixed_0.05", "10pct_tpr": "mixed_0.1",
          "25pct_tpr": "mixed_0.25", "50pct_tpr": "mixed_0.5", "100pct_tpr": "attacker"}
FPR_MAX, TPR10_MIN = 5.0, 90.0  # smallest-window criterion from the task
ROUND_TOL = 0.05


def stored_dir(method: str, dataset: str, seed: int) -> Path:
    """Authors' run folder; names differ per method. PseudoEnergy has no stored main runs."""
    base = STORED / f"seed={seed}" / method
    if method == "CAP":
        return base / f"{dataset}_bge_bs1500_cap_stream_len1"
    if method == "DATE":
        return base / f"{dataset}_date_learned_bs1500"
    return base / f"{dataset}_bge_bs1500"


def read_rates(meta_path: Path) -> dict[str, float]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    by = meta.get("metrics_by_split") or meta["metrics_by_family"]
    return {col: float(by[key]["detection_rate"]) * 100.0 for col, key in SPLITS.items()}


def collect() -> list[dict]:
    runs = []
    for method in METHODS:
        for meta in sorted((RESULTS / "outputs" / method.lower()).glob("*/metadata.json")):
            info = json.loads(meta.read_text(encoding="utf-8"))
            dataset, seed, bs = info["dataset"], int(info["seed"]), int(info["batch_size"])
            ri = meta.parent / "run_info.json"
            row = {"method": method, "dataset": dataset, "seed": seed, "batch_size": bs,
                   "machine": json.loads(ri.read_text(encoding="utf-8"))["machine"] if ri.exists() else "",
                   # every detector samples a window with replacement when its pool is smaller
                   # than the window (sample_batch: replace = len(z) < size)
                   "attacker_queries": info.get("attacker_queries", ""),
                   "heldout_benign_size": info.get("heldout_benign_size", ""),
                   "attacker_windows_with_replacement": int(info.get("attacker_queries", bs)) < bs,
                   "benign_windows_with_replacement": int(info.get("heldout_benign_size", bs)) < bs,
                   **read_rates(meta)}
            if bs == 1500:
                s = stored_dir(method, dataset, seed) / "metadata.json"
                if s.exists():
                    theirs = read_rates(s)
                    row.update({f"stored_{c}": v for c, v in theirs.items()})
                    row["max_abs_diff_vs_stored"] = max(abs(row[c] - theirs[c]) for c in SPLITS)
            runs.append(row)
    return runs


def repro_table(runs: list[dict]) -> list[dict]:
    out = []
    for method in METHODS:
        r1500 = [r for r in runs if r["method"] == method and r["batch_size"] == 1500]
        cmp = [r for r in r1500 if "max_abs_diff_vs_stored" in r]
        worst = max(cmp, key=lambda r: r["max_abs_diff_vs_stored"]) if cmp else None
        out.append({
            "method": method, "runs_at_1500": len(r1500), "runs_compared": len(cmp),
            "runs_without_stored": len(r1500) - len(cmp),
            "runs_exact_match": sum(r["max_abs_diff_vs_stored"] == 0 for r in cmp),
            "max_abs_diff_pp": worst["max_abs_diff_vs_stored"] if worst else "N/A",
            "worst_run": f"{worst['dataset']} seed {worst['seed']}" if worst else "N/A",
        })
    return out


def repro_means_table(runs: list[dict]) -> list[dict]:
    """Per (method, dataset) at 1500: our 3-seed mean vs the stored 3-seed mean, per metric.

    Gate for DATE (student's decision, docs/decisions.md): pass if |our mean - stored mean|
    <= 2 * stored std + ROUND_TOL for every metric (population std, as in compare_step0.py).
    Embedding methods must match exactly; this table is reported for them too.
    """
    out = []
    for method in METHODS:
        for dataset in DATASETS:
            ours = [r for r in runs if r["method"] == method and r["dataset"] == dataset
                    and r["batch_size"] == 1500 and "max_abs_diff_vs_stored" in r]
            if len(ours) != len(SEEDS):
                continue
            row = {"method": method, "dataset": dataset}
            fails = []
            for c in SPLITS:
                o = [r[c] for r in ours]
                t = [r[f"stored_{c}"] for r in ours]
                tol = 2 * statistics.pstdev(t) + ROUND_TOL
                row[f"{c}_ours_mean"], row[f"{c}_stored_mean"] = statistics.mean(o), statistics.mean(t)
                row[f"{c}_tolerance"] = tol
                if abs(statistics.mean(o) - statistics.mean(t)) > tol:
                    fails.append(c)
            row["outside_tolerance"] = " ".join(fails)
            row["within_tolerance"] = not fails
            out.append(row)
    return out


def means_table(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["method"], r["dataset"], r["batch_size"]), []).append(r)
    out = []
    for (method, dataset, bs), g in sorted(groups.items(), key=lambda kv: (
            METHODS.index(kv[0][0]), DATASETS.index(kv[0][1]) if kv[0][1] in DATASETS else 99, -kv[0][2])):
        row = {"method": method, "dataset": dataset, "batch_size": bs, "n_seeds": len(g),
               "seeds": " ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"]))}
        for c in SPLITS:
            vals = [r[c] for r in g]
            row[f"{c}_mean"], row[f"{c}_std"] = statistics.mean(vals), statistics.pstdev(vals)
        out.append(row)
    return out


def smallest_window(means: list[dict]) -> list[dict]:
    """Smallest batch size (all 3 seeds present) with mean 10pct_tpr >= 90 and mean FPR <= 5.

    Also lists every window tested, so "none" can be told apart from "not run".
    """
    out = []
    for dataset in DATASETS:
        for method in METHODS:
            rows = [m for m in means if m["dataset"] == dataset and m["method"] == method
                    and m["n_seeds"] == len(SEEDS)]
            if not rows:
                continue
            ok = [m["batch_size"] for m in rows
                  if m["10pct_tpr_mean"] >= TPR10_MIN and m["benign_fpr_mean"] <= FPR_MAX]
            out.append({"dataset": dataset, "method": method,
                        "windows_tested": " ".join(str(b) for b in sorted(m["batch_size"] for m in rows)),
                        "windows_passing": " ".join(str(b) for b in sorted(ok)),
                        "smallest_passing_window": min(ok) if ok else "none"})
    return out


def attacker_counts() -> list[dict]:
    """Actual attacker queries per mixed window, read from every run's batch_scores.csv.

    The detectors compute attacker_count = int(round(bs * ratio)) clamped to [1, bs - 1];
    Python rounds .5 to the even integer, so e.g. 5% of 50 = 2.5 -> 2 (4%). This table shows
    what the runs actually used, per (method, batch size, requested split).
    """
    seen: dict[tuple, set] = {}
    for method in METHODS:
        for f in (RESULTS / "outputs" / method.lower()).glob("*/batch_scores.csv"):
            with f.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["split"].startswith("mixed_"):
                        key = (method, int(r["size"]), r["split"])
                        seen.setdefault(key, set()).add(int(r["attacker_count"]))
    out = []
    for (method, bs, split), counts in sorted(seen.items(), key=lambda kv: (
            METHODS.index(kv[0][0]), -kv[0][1], float(kv[0][2].split("_")[1]))):
        requested = float(split.split("_")[1])
        out.append({"method": method, "batch_size": bs, "split": split,
                    "requested_pct": requested * 100,
                    "attacker_count": " ".join(str(c) for c in sorted(counts)),
                    "actual_pct": " ".join(f"{100 * c / bs:g}" for c in sorted(counts)),
                    "exact": all(abs(c / bs - requested) < 1e-12 for c in counts)})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    runs = collect()
    means = means_table(runs)
    write_csv(RESULTS / "e3b_runs.csv", runs)
    write_csv(RESULTS / "e3b_repro_1500.csv", repro_table(runs))
    write_csv(RESULTS / "e3b_means.csv", means)
    rm = repro_means_table(runs)
    if rm:
        write_csv(RESULTS / "e3b_repro_means_1500.csv", rm)
    write_csv(RESULTS / "e3b_smallest_window.csv", smallest_window(means))
    write_csv(RESULTS / "e3b_attacker_counts.csv", attacker_counts())
    for r in repro_table(runs):
        print(r)


if __name__ == "__main__":
    main()

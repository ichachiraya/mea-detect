"""E1 step 0: summarise our reproduction runs and compare them with the authors' stored runs.

Reads every batch-1500 metadata.json written by run_step0.sh under results/outputs/<method>/
(sweep runs at other batch sizes live in the same folder and are ignored here),
and for each run looks up the authors' stored run for the same method/dataset/seed in
third_party/mmd-llm-mea-detection/experiment_result/main/seed=<seed>/<Method>/<dataset>_bge_bs1500/.

Outputs (in results/):
  step0_runs.csv  - one row per (method, dataset, seed): our FPR/TPRs, the authors' stored
                    values, and the largest absolute difference between them.
  step0_means.csv - one row per (method, dataset): mean and std over the seeds we ran,
                    next to the paper's Appendix F mean/std, with a pass/flag per metric.

Metric definitions follow the driver's append_summary(): rates are detection rates in percent,
FPR = heldout_benign, TPR x% = mixed_0.xx, TPR 100% = attacker (pure attacker windows).

Comparison with the paper (paper_appendixF_mmd_mahalanobis.csv, read-only):
  - std is the POPULATION std (ddof=0), because that is what the paper reports
    (e.g. seeds {0, 0, 2} -> 0.7 +- 0.9; the sample std would be 1.2).
  - A metric is flagged when |our mean - paper mean| > 2 * paper std + ROUNDING_TOL.
    ROUNDING_TOL absorbs the paper rounding its numbers to one decimal place.
"""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "e1_window_size" / "results"
STORED = ROOT / "third_party" / "mmd-llm-mea-detection" / "experiment_result" / "main"
PAPER_CSV = ROOT / "experiments" / "e1_window_size" / "paper_appendixF_mmd_mahalanobis.csv"
ROUNDING_TOL = 0.05
STEP0_BATCH_SIZE = 1500  # the paper's main setting

METHODS = {"mmd": "MMD", "mahalanobis": "Mahalanobis"}  # our output dir name -> stored dir name
SPLITS = {  # column name -> key in metadata["metrics_by_split"]
    "fpr": "heldout_benign",
    "tpr_5": "mixed_0.05",
    "tpr_10": "mixed_0.1",
    "tpr_25": "mixed_0.25",
    "tpr_50": "mixed_0.5",
    "tpr_100": "attacker",
}
PAPER_COLS = {  # our column name -> column prefix in the paper CSV
    "fpr": "benign_fpr",
    "tpr_5": "tpr5",
    "tpr_10": "tpr10",
    "tpr_25": "tpr25",
    "tpr_50": "tpr50",
    "tpr_100": "tpr100",
}


def read_rates(metadata_path: Path) -> dict[str, float]:
    """Return {column: rate in %} from one run's metadata.json."""
    by_split = json.loads(metadata_path.read_text(encoding="utf-8"))["metrics_by_split"]
    return {col: float(by_split[key]["detection_rate"]) * 100.0 for col, key in SPLITS.items()}


def collect_runs() -> list[dict]:
    """One dict per finished run: ours, plus the authors' stored values for the same seed."""
    runs = []
    for out_name, stored_name in METHODS.items():
        for meta in sorted((RESULTS / "outputs" / out_name).glob("*/metadata.json")):
            info = json.loads(meta.read_text(encoding="utf-8"))
            if int(info["batch_size"]) != STEP0_BATCH_SIZE:  # sweep runs share outputs/; skip them
                continue
            dataset, seed = info["dataset"], int(info["seed"])
            run_info = meta.parent / "run_info.json"
            machine = json.loads(run_info.read_text(encoding="utf-8"))["machine"] if run_info.exists() else ""
            row = {"method": stored_name, "dataset": dataset, "seed": seed, "machine": machine,
                   **read_rates(meta)}
            stored = STORED / f"seed={seed}" / stored_name / f"{dataset}_bge_bs1500" / "metadata.json"
            if stored.exists():
                theirs = read_rates(stored)
                row.update({f"stored_{c}": v for c, v in theirs.items()})
                row["max_abs_diff_vs_stored"] = max(abs(row[c] - theirs[c]) for c in SPLITS)
            runs.append(row)
    return runs


def read_paper() -> dict[tuple[str, str], dict[str, str]]:
    """Paper Appendix F rows keyed by (method, dataset)."""
    if not PAPER_CSV.exists():
        return {}
    with PAPER_CSV.open(newline="", encoding="utf-8") as f:
        return {(r["method"], r["dataset"]): r for r in csv.DictReader(f)}


def seed_means(runs: list[dict]) -> list[dict]:
    """Mean and population std over seeds for each (method, dataset), compared with the paper."""
    paper = read_paper()
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        groups.setdefault((r["method"], r["dataset"]), []).append(r)
    rows = []
    for (method, dataset), group in sorted(groups.items()):
        row = {"method": method, "dataset": dataset,
               "seeds": " ".join(str(r["seed"]) for r in sorted(group, key=lambda r: r["seed"]))}
        flagged = []
        for c in SPLITS:
            vals = [r[c] for r in group]
            row[f"{c}_mean"] = statistics.mean(vals)
            row[f"{c}_std"] = statistics.pstdev(vals)
            p = paper.get((method, dataset))
            if p is not None:
                p_mean = float(p[f"{PAPER_COLS[c]}_mean"])
                p_std = float(p[f"{PAPER_COLS[c]}_std"])
                row[f"{c}_paper_mean"] = p_mean
                row[f"{c}_paper_std"] = p_std
                if abs(row[f"{c}_mean"] - p_mean) > 2 * p_std + ROUNDING_TOL:
                    flagged.append(c)
        row["outside_2std"] = " ".join(flagged) if (method, dataset) in paper else "no paper row"
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))  # union of keys, first-seen order
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    runs = collect_runs()
    write_csv(RESULTS / "step0_runs.csv", runs)
    write_csv(RESULTS / "step0_means.csv", seed_means(runs))
    for r in runs:
        rates = " ".join(f"{r[c]:6.1f}" for c in SPLITS)
        diff = r.get("max_abs_diff_vs_stored", float("nan"))
        print(f"{r['method']:<12} {r['dataset']:<22} seed {r['seed']:>2}  {rates}   max|diff vs stored| {diff:.1f}")


if __name__ == "__main__":
    main()

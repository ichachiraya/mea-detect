"""Write experiments/e3_characteristics/E3_REPORT.md (the E3 deliverable).

Reads only result files:
  Part A: e3_characteristics/results/e3a_summary.csv, e3a_config.json, figures/
  Part B: e3_baselines/results/e3b_*.csv, timing.csv, outputs/*/*/run_info.json
The interpretive sentences are filled with numbers computed here, never typed by hand.
Re-running overwrites E3_REPORT.md (it is the living summary); the dated per-run reports in
reports/ are never overwritten.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from report_common import md_table, pm, read_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RA = HERE / "results"
RB = ROOT / "experiments" / "e3_baselines" / "results"
METHODS = ["MMD", "Mahalanobis", "PRADA", "SEAT", "PseudoEnergy", "DATE"]  # CAP excluded
WINDOWS = [1500, 1000, 500, 200, 100, 50]
METRICS = ["benign_fpr", "5pct_tpr", "10pct_tpr", "25pct_tpr"]


def opt(path: Path) -> list[dict]:
    return read_csv(path) if path.exists() else []


def run_infos() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in RB.glob("outputs/*/*/run_info.json")]


def section_run(summary_a: list[dict], means: list[dict], timing: list[dict]) -> list[str]:
    infos = run_infos()
    machines = sorted({i["machine"] for i in infos})
    commits = sorted({i["repo_commit"][:7] for i in infos})
    sub = sorted({i["third_party_commit"][:7] for i in infos})
    clean = all(i["third_party_clean"] for i in infos) if infos else "N/A"
    env = infos[0] if infos else {}
    cfg = json.loads((RA / "e3a_config.json").read_text(encoding="utf-8"))
    bs_by_method = defaultdict(set)
    for m in means:
        bs_by_method[m["method"]].add(int(m["batch_size"]))
    out = ["## 1. What was run", "",
           f"- Datasets: the 14 main pairs of `experiments/e1_window_size/run_e1.sh` ({len(summary_a)} in Part A).",
           f"- Seeds: {' '.join(map(str, cfg['seeds']))} (Part A figures: seed {cfg['figure_seed']}).",
           f"- Part A batch sizes (MMD panel): {' '.join(map(str, cfg['mmd_batch_sizes']))}.",
           "- Part B methods and batch sizes: " + "; ".join(
               f"{m} {' '.join(map(str, sorted(bs_by_method[m], reverse=True)))}" for m in METHODS if bs_by_method[m]) + ".",
           "- CAP: excluded, fails in the published code (section 7).",
           f"- Machine label(s): {', '.join(machines) or 'N/A'}; GPU {env.get('gpu', 'N/A')}; "
           f"Python {env.get('python', 'N/A')}; PyTorch {env.get('torch', 'N/A')} (CUDA {env.get('torch_cuda', 'N/A')}).",
           f"- Repo commit(s) at run time: {', '.join(commits) or 'N/A'} (E3 scripts were uncommitted); "
           f"submodule commit(s): {', '.join(sub) or 'N/A'}; submodule clean in every run: {clean}.",
           "- Part B used `experiments/e1_window_size/run_e1.sh` unchanged, called once per method by "
           "`experiments/e3_baselines/run_e3b.sh`.", ""]
    if timing:
        tot = defaultdict(int)
        for t in timing:
            if t["status"] == "ok":
                tot[(t["stage"], t["method"])] += int(t["seconds"])
        out += ["Wall-clock per method and stage (`e3_baselines/results/timing.csv`; runs already "
                "present are skipped by the driver, so each stage counts only new work):", "",
                md_table(["stage", "method", "seconds", "hours"],
                         [[s, m, v, f"{v / 3600:.2f}"] for (s, m), v in tot.items()]), ""]
    return out


def section_a(summary: list[dict]) -> list[str]:
    hdr = ["dataset", "maha AUROC", "whitened shift", "shift ctrl (benign)", "spread ratio",
           "MMD att/p95 50", "200", "1500", "len benign", "len att", "len AUROC*", "label", "length confound"]
    rows = [[s["dataset"], pm(s, "maha_auroc"), pm(s, "mean_shift_whitened", ".2f"),
             pm(s, "mean_shift_whitened_benign_test", ".2f"), pm(s, "spread_ratio"),
             pm(s, "mmd_ratio_bs50", ".1f"), pm(s, "mmd_ratio_bs200", ".1f"), pm(s, "mmd_ratio_bs1500", ".1f"),
             pm(s, "len_benign_mean", ".1f"), pm(s, "len_att_mean", ".1f"),
             pm(s, "len_auroc_either_direction"), s["label"], s["length_confound"]] for s in summary]
    by = defaultdict(list)
    for s in summary:
        by[s["label"]].append(s["dataset"])
    conf = [s["dataset"] for s in summary if s["length_confound"] == "True"]
    f = lambda s, k: float(s[k + "_mean"])  # noqa: E731
    min50 = min(summary, key=lambda s: f(s, "mmd_ratio_bs50"))
    b_shift = [f(s, "mean_shift_whitened") for s in summary if s["label"] == "B"]
    ctrl = [f(s, "mean_shift_whitened_benign_test") for s in summary]
    spread = [f(s, "spread_ratio") for s in summary]
    out = ["## 2. Part A - attacker-query characteristics (E3a)", "",
           "Source: `results/e3a_summary.csv` (mean ± population std over 3 seeds). Labels use the rule "
           "fixed in the task: A = AUROC ≥ 0.90; B = AUROC < 0.75 and attacker MMD² > null p95 at 1500; "
           "else mixed/unclear. Length confound = length AUROC ≥ 0.90. *len AUROC = max(AUROC, 1 − AUROC).",
           "", md_table(hdr, rows), "",
           f"- **A**: {', '.join(by['A']) or 'none'}",
           f"- **B**: {', '.join(by['B']) or 'none'}",
           f"- **mixed/unclear**: {', '.join(by['mixed/unclear']) or 'none'}",
           f"- **length confound**: {', '.join(conf) or 'none'}", "",
           "Figures (seed 42): " + ", ".join(f"[{s['dataset']}](figures/e3a_{s['dataset']}.png)" for s in summary), "",
           "**What the figures and table show.** "
           f"Pure attacker batches exceed the benign-vs-benign null 95th percentile in every dataset at every "
           f"batch size, including 50 (smallest mean ratio {f(min50, 'mmd_ratio_bs50'):.1f}, {min50['dataset']}). "
           f"Per-query Mahalanobis AUROC ranges from {min(f(s, 'maha_auroc') for s in summary):.3f} to "
           f"{max(f(s, 'maha_auroc') for s in summary):.3f}, so per-query separation varies far more across "
           "datasets than batch-level MMD separation does. "
           + (f"The datasets labelled B still have a whitened mean shift of {min(b_shift):.2f}–{max(b_shift):.2f}, "
              f"against {min(ctrl):.2f}–{max(ctrl):.2f} for benign held-out vs benign fit, so in this measurement "
              "their centres are not the same as the benign centre; low AUROC does not imply zero mean shift. "
              if b_shift else "")
           + f"Spread ratios range from {min(spread):.2f} to {max(spread):.2f}; values below 1 mean the attacker "
           "queries are more concentrated than benign queries. "
           "In the PCA panels the attacker points lie inside the benign cloud for most datasets; two "
           "principal components explain only a small share of the benign variance (see each panel's axis labels), "
           "so overlap in 2-D does not show overlap in 384-D.", ""]
    return out


def section_repro(repro: list[dict], repro_means: list[dict]) -> list[str]:
    out = ["## 3. Part B - reproduction at window 1500", "",
           "Our runs vs the authors' stored runs in `third_party/.../experiment_result/main/seed=*/` "
           "(`e3_baselines/results/e3b_repro_1500.csv`). Differences in percentage points over benign_fpr and "
           "5/10/25/50/100pct_tpr.", "",
           md_table(["method", "runs at 1500", "compared", "no stored result", "exact match",
                     "largest |diff| (pp)", "worst run"],
                    [[r["method"], r["runs_at_1500"], r["runs_compared"], r["runs_without_stored"],
                      r["runs_exact_match"], r["max_abs_diff_pp"], r["worst_run"]] for r in repro]), ""]
    date_rows = [r for r in repro_means if r["method"] == "DATE"]
    if date_rows:
        out += ["DATE tolerance gate (student's decision: 3-seed mean within 2 × stored std + 0.05 pp, "
                "`e3b_repro_means_1500.csv`):", "",
                md_table(["dataset", "within tolerance", "metrics outside"],
                         [[r["dataset"], r["within_tolerance"], r["outside_tolerance"] or "-"] for r in date_rows]), ""]
    out += ["PseudoEnergy has no stored main-experiment runs, so it cannot be compared.", ""]
    return out


def cell(m: dict, metric: str) -> str:
    return f"{float(m[metric + '_mean']):.1f} ± {float(m[metric + '_std']):.1f}"


def section_windows(means: list[dict], counts: list[dict]) -> list[str]:
    idx = {(m["method"], m["dataset"], int(m["batch_size"])): m for m in means}
    datasets = list(dict.fromkeys(m["dataset"] for m in means))
    out = ["## 4. Part B - every window (mean ± std over seeds, %)", "",
           "Xpct_tpr = detection rate on windows where X% of the queries come from the attacker; "
           "benign_fpr = share of purely benign windows flagged. Not TPR at fixed FPR. "
           "`-` = not run. Source: `e3_baselines/results/e3b_means.csv`.", ""]
    figs = [ROOT / "experiments" / "e3_baselines" / "figures" / f"e3b_{m}_vs_window.png"
            for m in ("10pct_tpr", "5pct_tpr", "benign_fpr")]
    if all(f.exists() for f in figs):
        out += ["Figures (`experiments/e3_baselines/plot_e3b.py`, from `e3b_means.csv`; one panel per dataset, "
                "Part A label in brackets, band = ±1 std; DATE drawn as separate markers because it has only "
                "windows 1500 and 50):", ""]
        out += [f"![{f.stem}](../e3_baselines/figures/{f.name})" for f in figs] + [""]
    inexact = [c for c in counts if c["exact"] != "True"]
    if counts:
        out += ["**Attacker fractions actually used.** Every detector computes the attacker count as "
                "`int(round(bs × ratio))`, clamped to [1, bs − 1] (e.g. `MMD_detection/mmd_detector_gpu.py:340`, "
                "`Mahalanobis/mahalanobis_detector.py:329`, `DATE/date_detector.py:412`). Python rounds .5 "
                "to the even integer. Windows whose actual attacker share differs from the requested one, "
                "read from every run's `batch_scores.csv` (`e3_baselines/results/e3b_attacker_counts.csv`):", ""]
        out += [md_table(["method", "window", "requested %", "attacker queries", "actual %"],
                         [[c["method"], c["batch_size"], f"{float(c['requested_pct']):g}", c["attacker_count"],
                           c["actual_pct"]] for c in inexact]) if inexact else "None: every window was exact.", ""]
    for bs in WINDOWS:
        present = [me for me in METHODS if any(k[0] == me and k[2] == bs for k in idx)]
        if not present:
            continue
        out += [f"### Window {bs}", ""]
        for metric in METRICS:
            rows = [[ds] + [cell(idx[(me, ds, bs)], metric) if (me, ds, bs) in idx else "-" for me in present]
                    for ds in datasets]
            out += [f"**{metric}**", "", md_table(["dataset"] + present, rows), ""]
    return out


def section_smallest(smallest: list[dict]) -> list[str]:
    by = {(r["dataset"], r["method"]): r for r in smallest}
    datasets = list(dict.fromkeys(r["dataset"] for r in smallest))
    rows = [[ds] + [by[(ds, me)]["smallest_passing_window"] if (ds, me) in by else "-" for me in METHODS]
            for ds in datasets]
    return ["## 5. Smallest window per dataset and method", "",
            "Smallest window with mean 10pct_tpr ≥ 90 and mean benign_fpr ≤ 5 (all 3 seeds present). "
            "`none` = no tested window passes; `-` = not run. DATE was tested at 1500 and, only where it passed the 1500 reproduction gate, at 50, so its "
            "entry can only be 1500, 50 or none. Source: `e3_baselines/results/e3b_smallest_window.csv`.", "",
            md_table(["dataset"] + METHODS, rows), ""]


def section_link(summary_a: list[dict], smallest: list[dict], means: list[dict]) -> list[str]:
    label = {s["dataset"]: s["label"] for s in summary_a}
    out = ["## 6. Link between Part A and Part B", "",
           "Rule fixed before the sweep results (docs/decisions.md): winners = method(s) with the smallest "
           "passing window. A → Mahalanobis among the winners; B → MMD among the winners and Mahalanobis not; "
           "mixed → no prediction. DATE is included only where it was run; because it was tested only at 1500 "
           "and 50, a DATE pass at 1500 is compared as 1500.", ""]
    rows, agree, disagree = [], 0, 0
    for ds in label:
        cand = [(int(r["smallest_passing_window"]), r["method"]) for r in smallest
                if r["dataset"] == ds and r["smallest_passing_window"] not in ("none", "")]
        if cand:
            best = min(c[0] for c in cand)
            winners = sorted(m for w, m in cand if w == best)
        else:
            best, winners = None, []
        lab = label[ds]
        if lab == "A":
            ok = "Mahalanobis" in winners
        elif lab == "B":
            ok = "MMD" in winners and "Mahalanobis" not in winners
        else:
            ok = None
        verdict = "n/a" if ok is None else ("agree" if ok else "disagree")
        agree += ok is True
        disagree += ok is False
        rows.append([ds, lab, best if best else "none", ", ".join(winners) or "none", verdict])
    out += [md_table(["dataset", "label", "smallest passing window", "winner(s)", "prediction"], rows), "",
            f"Agree: {agree}; disagree: {disagree}; no prediction (mixed): {sum(r[4] == 'n/a' for r in rows)}.", ""]

    # the advisor's question: Mahalanobis vs MMD at window 50
    idx = {(m["method"], m["dataset"], int(m["batch_size"])): m for m in means}
    r50 = []
    for ds in label:
        a, b = idx.get(("MMD", ds, 50)), idx.get(("Mahalanobis", ds, 50))
        if a and b:
            r50.append([ds, label[ds], cell(a, "benign_fpr"), cell(a, "10pct_tpr"),
                        cell(b, "benign_fpr"), cell(b, "10pct_tpr")])
    if r50:
        out += ["Advisor's question - MMD vs Mahalanobis at window 50:", "",
                md_table(["dataset", "label", "MMD benign_fpr", "MMD 10pct_tpr",
                          "Mahalanobis benign_fpr", "Mahalanobis 10pct_tpr"], r50), ""]
    return out


def main() -> None:
    summary_a = read_csv(RA / "e3a_summary.csv")
    repro = opt(RB / "e3b_repro_1500.csv")
    repro_means = opt(RB / "e3b_repro_means_1500.csv")
    means = opt(RB / "e3b_means.csv")
    smallest = opt(RB / "e3b_smallest_window.csv")
    timing = opt(RB / "timing.csv")
    notes_path = HERE / "e3_open_questions.md"
    out = ["# E3 report - attacker-query characteristics and all-baseline comparison", "",
           f"Generated {date.today().isoformat()} by `experiments/e3_characteristics/write_e3_report.py` "
           "from the result files; no number is typed by hand.", ""]
    out += section_run(summary_a, means, timing)
    out += section_a(summary_a)
    out += section_repro(repro, repro_means)
    out += section_windows(means, opt(RB / "e3b_attacker_counts.csv"))
    out += section_smallest(smallest)
    out += section_link(summary_a, smallest, means)
    out += ["## 7. Open questions and failures", ""]
    out += [notes_path.read_text(encoding="utf-8")] if notes_path.exists() else ["N/A"]
    (HERE / "E3_REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(HERE / "E3_REPORT.md")


if __name__ == "__main__":
    main()

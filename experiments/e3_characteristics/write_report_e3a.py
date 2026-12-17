"""Write the fact-only E3a run report to reports/<date>_e3a_characteristics.md.

Every number is read from results/e3a_per_seed.csv, results/e3a_summary.csv,
results/e3a_config.json and the run logs in results/logs/. Nothing is typed by hand.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from report_common import md_table, pm, read_csv, run_stamp

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def main() -> None:
    per_seed = read_csv(RES / "e3a_per_seed.csv")
    summary = read_csv(RES / "e3a_summary.csv")
    config = json.loads((RES / "e3a_config.json").read_text(encoding="utf-8"))
    logs = RES / "logs"
    start = (logs / "e3a_start.txt").read_text().strip() if (logs / "e3a_start.txt").exists() else "N/A"
    end = (logs / "e3a_end.txt").read_text().strip() if (logs / "e3a_end.txt").exists() else "N/A"
    try:
        total = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        total = f"{total:.0f} s"
    except ValueError:
        total = "N/A"

    out = [f"# E3a run report: attacker-query characteristics ({date.today().isoformat()})", ""]
    out += ["## Run stamp", ""] + [f"- {k}: {v}" for k, v in run_stamp().items()]
    out += [f"- seeds: {' '.join(str(s) for s in config['seeds'])} (figures: seed {config['figure_seed']})",
            f"- started: {start}; finished: {end}", ""]
    out += ["## Goal", "",
            "E3a: measure, per dataset, whether attacker queries are shifted away from the benign "
            "mean (Type A) or share the centre with a different spread/shape (Type B), with the "
            "labelling rule fixed in the task before results.", ""]
    out += ["## Exact commands run", "", "```bash",
            ".venv/Scripts/python.exe experiments/e3_characteristics/e3a_characteristics.py",
            ".venv/Scripts/python.exe experiments/e3_characteristics/write_report_e3a.py", "```", ""]
    out += ["## Config", "", "```json", json.dumps(config, indent=2), "```", ""]

    out += ["## Results", "", "Source: `experiments/e3_characteristics/results/e3a_summary.csv` "
            "(mean ± population std over seeds).", ""]
    hdr = ["dataset", "maha AUROC", "whitened shift", "shift (benign ctrl)", "spread ratio",
           "MMD att/p95 bs50", "bs200", "bs1500", "len benign", "len attacker",
           "len AUROC (either dir.)", "label", "length confound"]
    rows = [[s["dataset"], pm(s, "maha_auroc"), pm(s, "mean_shift_whitened", ".2f"),
             pm(s, "mean_shift_whitened_benign_test", ".2f"), pm(s, "spread_ratio"),
             pm(s, "mmd_ratio_bs50", ".1f"), pm(s, "mmd_ratio_bs200", ".1f"),
             pm(s, "mmd_ratio_bs1500", ".1f"), pm(s, "len_benign_mean", ".1f"),
             pm(s, "len_att_mean", ".1f"), pm(s, "len_auroc_either_direction"),
             s["label"], s["length_confound"]] for s in summary]
    out += [md_table(hdr, rows), ""]
    out += ["Per-seed values: `experiments/e3_characteristics/results/e3a_per_seed.csv`.", ""]

    out += ["## Checks", ""]
    checks = []
    n_expected = 14 * len(config["seeds"])
    checks.append(["rows in e3a_per_seed.csv", n_expected, len(per_seed),
                   "PASS" if len(per_seed) == n_expected else "FAIL"])
    from_cache = sum(r["embeddings"].startswith("E1 cache") for r in per_seed)
    checks.append(["runs using the E1 embedding cache (same embeddings as the detectors)",
                   n_expected, from_cache, "PASS" if from_cache == n_expected else "FAIL"])
    figs = sorted((HERE / "figures").glob("e3a_*.png"))
    checks.append(["figures written", 14, len(figs), "PASS" if len(figs) == 14 else "FAIL"])
    out += [md_table(["check", "expected", "actual", "result"], checks), ""]

    out += ["## Anomalies and warnings", ""]
    repl = sorted({r["dataset"] for r in per_seed if r["mmd_att_with_replacement_bs1500"] == "True"})
    out.append(f"- Pure-attacker MMD batches drawn WITH replacement at batch 1500 (attacker pool "
               f"< 1500 queries): {', '.join(repl) if repl else 'none'}.")
    for bs in (50, 200):
        repl = sorted({r["dataset"] for r in per_seed if r[f"mmd_att_with_replacement_bs{bs}"] == "True"})
        out.append(f"- Same at batch {bs}: {', '.join(repl) if repl else 'none'}.")
    out.append("- Query length is counted in whitespace-separated words. Query_efficent_med benign "
               "queries include Chinese text without spaces, which counts as 1 word per query; its "
               "length numbers are therefore not comparable to the English datasets.")
    out.append("")
    out += ["## Deviations from the plan or from the paper's protocol", "",
            "- MMD panel uses the Mahalanobis fit split (70%) as the benign reference pool; the "
            "paper's MMD detector uses an 80% pool. Logged in docs/decisions.md.",
            "- MMD statistics are a separate re-implementation of the paper's sampling loop with the "
            "paper's maths (e1b/mmd_copy.py); they are not the detector's own batch scores.", ""]
    out += ["## Output files", ""] + [f"- `{p.relative_to(HERE.parents[1]).as_posix()}`" for p in
                                      [RES / "e3a_per_seed.csv", RES / "e3a_summary.csv",
                                       RES / "e3a_config.json", *figs]]
    out += ["", "## Runtime", "", f"- total wall-clock: {total}", ""]
    out += [md_table(["dataset", "seed", "seconds"],
                     [[r["dataset"], r["seed"], r["seconds"]] for r in per_seed]), ""]
    out += ["## Notes for review", "",
            "- Labels use the 3-seed means; check whether any dataset sits close to a rule boundary "
            "(AUROC near 0.75 / 0.90, MMD ratio near 1).", ""]

    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)
    path = reports / f"{date.today().isoformat()}_e3a_characteristics.md"
    i = 2
    while path.exists():  # never overwrite an older report
        path = reports / f"{date.today().isoformat()}_e3a_characteristics_{i}.md"
        i += 1
    path.write_text("\n".join(out), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

"""Write a fact-only E3b run report to reports/<date>_e3b_<stage>.md.

    python experiments/e3_baselines/write_report_e3b.py --stage smoke|repro1500|sweep|date50

Every number is read from results/e3b_*.csv (written by summarize_e3b.py, run it first),
results/timing.csv, the run_info.json files and the wrapper logs. Nothing is typed by hand.
Older reports are never overwritten (a _2, _3 ... suffix is added).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
sys.path.insert(0, str(ROOT / "experiments" / "e3_characteristics"))
from report_common import md_table, read_csv, run_stamp  # noqa: E402

DATASETS = ["Query_efficent_med", "model_leeching", "Meaeq_HATESPEECH", "Meaeq_AGNEWS", "Meaeq_SST-2",
            "Meaeq_IMDB", "ME_BERT_sst2_random", "ME_BERT_sst2_wiki", "ME_BERT_squad_random",
            "ME_BERT_squad_wiki", "ME_BERT_boolq_random", "ME_BERT_boolq_wiki", "ME_BERT_mnli_random",
            "ME_BERT_mnli_wiki"]
EMB = ["MMD", "Mahalanobis", "PRADA", "SEAT", "PseudoEnergy"]
METRICS = ["benign_fpr", "5pct_tpr", "10pct_tpr", "25pct_tpr", "50pct_tpr", "100pct_tpr"]
ENV = "MACHINE_NAME=owner-rtx5060 "

STAGES = {
    "smoke": dict(
        goal="E3b step 1: smoke test of all 7 baselines (MMD, Mahalanobis, PRADA, SEAT, PseudoEnergy, "
             "CAP, DATE) on model_leeching, seed 42, window 1500, through the unchanged E1 driver.",
        methods=EMB + ["CAP", "DATE"], datasets=["model_leeching"], seeds=[42], bs=[1500],
        logs=["smoke.txt", "smoke_date.txt"], timing=["smoke"],
        commands=["RESULTS_DIR=experiments/e3_baselines/results DATASETS=model_leeching SEEDS=42 "
                  "BATCH_SIZES=1500 METHODS='MMD Mahalanobis PRADA SEAT PseudoEnergy CAP DATE' "
                  "bash experiments/e1_window_size/run_e1.sh",
                  "STAGE=smoke DATASETS=model_leeching SEEDS=42 BATCH_SIZES=1500 METHODS=DATE "
                  "bash experiments/e3_baselines/run_e3b.sh"],
        deviations=["The E1 driver stops at the first failing method in sequential mode; CAP failed, so "
                    "DATE did not run in the first call and was run in a second call.",
                    "These smoke runs were made before MACHINE_NAME was set, so run_info.json carries the "
                    "hostname as machine label (docs/decisions.md)."]),
    "repro1500": dict(
        goal="E3b step 2: reproduce the authors' stored window-1500 results for every method "
             "(14 datasets x seeds 1/20/42). Gate: embedding methods exact; DATE within 2 x stored std "
             "+ 0.05 pp of the stored 3-seed mean (student's decision, docs/decisions.md).",
        methods=EMB + ["DATE"], datasets=DATASETS, seeds=[1, 20, 42], bs=[1500],
        logs=["repro1500.txt", "repro1500_date_resume.txt"], timing=["repro1500", "repro1500_date_resume", "repro1500_date_resume2"],
        commands=[ENV + "STAGE=repro1500 BATCH_SIZES=1500 SEEDS='1 20 42' "
                  "METHODS='MMD Mahalanobis PRADA SEAT PseudoEnergy' bash experiments/e3_baselines/run_e3b.sh",
                  ENV + "STAGE=repro1500 BATCH_SIZES=1500 SEEDS='1 20 42' METHODS=DATE "
                  "bash experiments/e3_baselines/run_e3b.sh   # interrupted, see anomalies",
                  ENV + "STAGE=repro1500_date_resume BATCH_SIZES=1500 SEEDS='1 20 42' METHODS=DATE "
                  "bash experiments/e3_baselines/run_e3b.sh   # resume; finished runs are skipped",
                  ".venv/Scripts/python.exe experiments/e3_baselines/summarize_e3b.py"],
        deviations=["CAP excluded (fails in the published code; student's decision, docs/decisions.md).",
                    "DATE is compared with a tolerance instead of exactly (student's decision).",
                    "The first DATE call was interrupted (shell fork failure when the controlling session "
                    "ended) and resumed in a second call; runs with metadata.json were kept and skipped."]),
    "sweep": dict(
        goal="E3b step 3: window sweep 1000/500/200/100/50 for the five embedding baselines on all 14 "
             "datasets, seeds 1/20/42.",
        methods=EMB, datasets=DATASETS, seeds=[1, 20, 42], bs=[1000, 500, 200, 100, 50],
        logs=["sweep.txt", "sweep_resume.txt"], timing=["sweep", "sweep_resume"],
        commands=[ENV + "STAGE=sweep BATCH_SIZES='1000 500 200 100 50' SEEDS='1 20 42' "
                  "METHODS='MMD Mahalanobis PRADA SEAT PseudoEnergy' bash experiments/e3_baselines/run_e3b.sh"
                  "   # killed during PRADA, see anomalies",
                  ENV + "STAGE=sweep_resume BATCH_SIZES='1000 500 200 100 50' SEEDS='1 20 42' "
                  "METHODS='MMD Mahalanobis PRADA SEAT PseudoEnergy' bash experiments/e3_baselines/run_e3b.sh"
                  "   # resume; finished runs are skipped",
                  ".venv/Scripts/python.exe experiments/e3_baselines/summarize_e3b.py"],
        deviations=["CAP excluded (student's decision). DATE run separately, last, at 1500 and 50 only "
                    "(as the task asks).",
                    "The first sweep call was killed without an error (during PRADA, when the controlling "
                    "session ended) and resumed; runs with metadata.json were kept and skipped, unfinished "
                    "ones re-run from scratch. PRADA's sweep wall-clock is therefore split/incomplete in "
                    "timing.csv.",
                    "The first resume (2026-12-16 07:31) was stopped by a Windows shutdown from the Start "
                    "menu at 08:15 (System event 1074) during PseudoEnergy, and relaunched at 21:08 with a "
                    "keep-awake wrapper; the relaunch overwrote logs/wrapper/sweep_resume.txt, so the "
                    "wrapper log of the 07:31 part is lost (its timing.csv rows and run outputs are kept). "
                    "PseudoEnergy's sweep wall-clock is split/incomplete."]),
    "date50": dict(
        goal="E3b step 3 (last part): DATE at window 50, seeds 1/20/42, on the datasets where DATE "
             "passed the window-1500 reproduction gate.",
        methods=["DATE"], datasets=None, seeds=[1, 20, 42], bs=[50],  # datasets filled in main()
        logs=["sweep_date50.txt"], timing=["sweep_date"],
        commands=[ENV + "STAGE=sweep_date BATCH_SIZES=50 SEEDS='1 20 42' METHODS=DATE "
                  "DATASETS='<datasets with DATE within_tolerance=True in e3b_repro_means_1500.csv>' "
                  "bash experiments/e3_baselines/run_e3b.sh",
                  ".venv/Scripts/python.exe experiments/e3_baselines/summarize_e3b.py"],
        deviations=["DATE tested at 1500 and 50 only, as the task asks.",
                    "DATE at 50 skipped on datasets where DATE failed the 1500 reproduction gate "
                    "(student's decision 2026-12-17, docs/decisions.md); they are listed below."]),
}


def opt(path: Path) -> list[dict]:
    return read_csv(path) if path.exists() else []


def run_dirs(st: dict) -> list[tuple]:
    return [(m, d, s, b, RES / "outputs" / m.lower() / f"{d}_seed{s}_bs{b}")
            for m in st["methods"] for d in st["datasets"] for s in st["seeds"] for b in st["bs"]]


def log_issues(st: dict) -> list[str]:
    pat = re.compile(r"FAILED|Traceback|Error|fork: retry|died unexpectedly|Killed|out of memory", re.I)
    out = []
    for name in st["logs"]:
        p = RES / "logs" / "wrapper" / name
        if not p.exists():
            out.append(f"- `{name}`: not found.")
            continue
        hits = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if pat.search(ln)]
        uniq = list(dict.fromkeys(hits))
        out.append(f"- `logs/wrapper/{name}`: {len(hits)} line(s) matching failure patterns"
                   + (":" if uniq else "."))
        out += [f"  - `{h[:200]}`" for h in uniq[:10]]
    return out


def fmt(v: str) -> str:
    try:
        return f"{float(v):.1f}"
    except ValueError:
        return v or "-"


def results(stage: str, st: dict, runs: list[dict], means: list[dict]) -> list[str]:
    mine = [r for r in runs if r["method"] in st["methods"] and r["dataset"] in st["datasets"]
            and int(r["seed"]) in st["seeds"] and int(r["batch_size"]) in st["bs"]]
    out = []
    if stage == "smoke":
        out += ["Source: `experiments/e3_baselines/results/e3b_runs.csv` (rates in %).", "",
                md_table(["method"] + METRICS + ["max abs diff vs stored (pp)"],
                         [[r["method"]] + [fmt(r[c]) for c in METRICS] + [fmt(r.get("max_abs_diff_vs_stored", ""))]
                          for r in mine]), ""]
        failed = [m for m in st["methods"] if not any(r["method"] == m for r in mine)]
        out += [f"Methods without metadata.json: {', '.join(failed) or 'none'}.", ""]
    elif stage == "repro1500":
        rep = [r for r in opt(RES / "e3b_repro_1500.csv") if r["method"] in st["methods"]]
        out += ["Source: `experiments/e3_baselines/results/e3b_repro_1500.csv`.", "",
                md_table(["method", "runs at 1500", "compared", "no stored result", "exact match",
                          "largest |diff| (pp)", "worst run"],
                         [[r["method"], r["runs_at_1500"], r["runs_compared"], r["runs_without_stored"],
                           r["runs_exact_match"], r["max_abs_diff_pp"], r["worst_run"]] for r in rep]), ""]
        dr = [r for r in opt(RES / "e3b_repro_means_1500.csv") if r["method"] == "DATE"]
        if dr:
            out += ["DATE per dataset, 3-seed means vs stored (`e3b_repro_means_1500.csv`):", "",
                    md_table(["dataset"] + [f"{c} ours/stored/tol" for c in METRICS] + ["within tolerance"],
                             [[r["dataset"]] + [f"{fmt(r[c + '_ours_mean'])}/{fmt(r[c + '_stored_mean'])}/"
                                                f"{float(r[c + '_tolerance']):.2f}" for c in METRICS]
                              + [r["within_tolerance"]] for r in dr]), ""]
        diffs = [r for r in mine if r["method"] == "DATE" and r.get("max_abs_diff_vs_stored")]
        if diffs:
            out += ["DATE per run, largest |ours - stored| over the six metrics (`e3b_runs.csv`):", "",
                    md_table(["dataset", "seed", "max |diff| (pp)"],
                             [[r["dataset"], r["seed"], fmt(r["max_abs_diff_vs_stored"])] for r in diffs]), ""]
    else:
        idx = {(m["method"], m["dataset"], int(m["batch_size"])): m for m in means}
        out += ["Source: `experiments/e3_baselines/results/e3b_means.csv`. Cells: benign_fpr / 10pct_tpr, "
                "mean over seeds (%). Full metrics with std: that file and E3_REPORT.md.", ""]
        for b in st["bs"]:
            rows = [[d] + [f"{fmt(idx[(m, d, b)]['benign_fpr_mean'])} / {fmt(idx[(m, d, b)]['10pct_tpr_mean'])}"
                           if (m, d, b) in idx else "-" for m in st["methods"]] for d in st["datasets"]]
            out += [f"### Window {b}", "", md_table(["dataset"] + st["methods"], rows), ""]
    return out


def checks(stage: str, st: dict, runs: list[dict]) -> list[list]:
    dirs = run_dirs(st)
    out = []
    expect = [x for x in dirs if not (stage == "smoke" and x[0] == "CAP")]
    have = [x for x in expect if (x[4] / "metadata.json").exists()]
    out.append(["runs with metadata.json" + (" (CAP not counted)" if stage == "smoke" else ""),
                len(expect), len(have), "PASS" if len(have) == len(expect) else "FAIL"])
    ri = [x for x in have if (x[4] / "run_info.json").exists()]
    out.append(["finished runs with run_info.json", len(have), len(ri), "PASS" if len(ri) == len(have) else "FAIL"])
    infos = [json.loads((x[4] / "run_info.json").read_text(encoding="utf-8")) for x in ri]
    clean = sum(bool(i["third_party_clean"]) for i in infos)
    out.append(["third_party clean in run_info.json", len(infos), clean, "PASS" if clean == len(infos) else "FAIL"])
    if stage == "smoke":
        cap = (RES / "outputs" / "cap" / "model_leeching_seed42_bs1500" / "metadata.json").exists()
        out.append(["CAP finished", "metadata.json", "present" if cap else "missing", "PASS" if cap else "FAIL"])
    if stage in ("smoke", "repro1500"):
        for m in [m for m in st["methods"] if m in EMB]:
            cmp = [r for r in runs if r["method"] == m and int(r["batch_size"]) == 1500
                   and r["dataset"] in st["datasets"] and int(r["seed"]) in st["seeds"]
                   and r.get("max_abs_diff_vs_stored")]
            if not cmp:
                out.append([f"{m} exact match with stored", "stored result", "none stored", "N/A"])
                continue
            exact = sum(float(r["max_abs_diff_vs_stored"]) == 0 for r in cmp)
            out.append([f"{m} exact match with stored", len(cmp), exact, "PASS" if exact == len(cmp) else "FAIL"])
    if stage == "repro1500":
        dr = [r for r in opt(RES / "e3b_repro_means_1500.csv") if r["method"] == "DATE"]
        ok = sum(r["within_tolerance"] == "True" for r in dr)
        out.append(["DATE datasets within tolerance", len(st["datasets"]), f"{ok} of {len(dr)} compared",
                    "PASS" if ok == len(st["datasets"]) else "FAIL"])
    return out


def anomalies(st: dict, runs: list[dict]) -> list[str]:
    mine = [r for r in runs if r["method"] in st["methods"] and r["dataset"] in st["datasets"]
            and int(r["seed"]) in st["seeds"] and int(r["batch_size"]) in st["bs"]]
    out = log_issues(st)
    for col, what in (("attacker_windows_with_replacement", "pure-attacker windows drawn WITH replacement "
                       "(attacker pool < window)"),
                      ("benign_windows_with_replacement", "benign windows drawn WITH replacement "
                       "(held-out benign pool < window)")):
        g = defaultdict(set)
        for r in mine:
            if r.get(col) == "True":
                g[r["dataset"]].add(int(r["batch_size"]))
        out.append(f"- {what}: " + ("; ".join(f"{d} at {', '.join(map(str, sorted(b, reverse=True)))}"
                                              for d, b in g.items()) or "none") + ".")
    inexact = [c for c in opt(RES / "e3b_attacker_counts.csv")
               if c["method"] in st["methods"] and int(c["batch_size"]) in st["bs"] and c["exact"] != "True"]
    out.append("- Inexact attacker fractions (from batch_scores.csv, `e3b_attacker_counts.csv`): "
               + ("; ".join(f"{c['method']} window {c['batch_size']}: requested {float(c['requested_pct']):g}% -> "
                            f"{c['attacker_count']} queries = {c['actual_pct']}%" for c in inexact) or "none") + ".")
    labels = sorted({r["machine"] for r in mine})
    out.append(f"- Machine label(s) in run_info.json: {', '.join(labels) or 'N/A'}.")
    return out


def runtime(st: dict) -> list[str]:
    rows = [t for t in opt(RES / "timing.csv") if t["stage"] in st["timing"]]
    out = [md_table(["stage", "method", "status", "seconds", "started", "finished"],
                    [[t["stage"], t["method"], t["status"], t["seconds"], t["started"], t["finished"]]
                     for t in rows]) if rows else "No timing.csv rows for this stage.", ""]
    stamps = []
    for x in run_dirs(st):
        p = x[4] / "run_info.json"
        if p.exists():
            stamps.append(json.loads(p.read_text(encoding="utf-8"))["stamped_at"])
    if stamps:
        out.append(f"- run_info.json stamps (UTC) span {min(stamps)} to {max(stamps)}.")
    if "repro1500" in st["timing"]:
        out.append("- The interrupted first DATE call has no timing.csv row (the wrapper was killed before "
                   "writing it), so DATE's 1500 wall-clock here covers only the resumed call: N/A for the total.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    stage = ap.parse_args().stage
    st = dict(STAGES[stage])
    if stage == "date50":
        gate = [r for r in opt(RES / "e3b_repro_means_1500.csv") if r["method"] == "DATE"]
        st["datasets"] = [r["dataset"] for r in gate if r["within_tolerance"] == "True"]
        skipped = [d for d in DATASETS if d not in st["datasets"]]
        st["deviations"] = st["deviations"] + [
            f"Skipped at 50 (failed or missing the 1500 gate): {', '.join(skipped) or 'none'}."]
    runs, means = opt(RES / "e3b_runs.csv"), opt(RES / "e3b_means.csv")

    out = [f"# E3b run report: {stage} ({date.today().isoformat()})", "", "## Run stamp", ""]
    out += [f"- {k} (at report time): {v}" for k, v in run_stamp().items()]
    commits = sorted({json.loads((x[4] / "run_info.json").read_text(encoding="utf-8"))["repo_commit"][:7]
                      for x in run_dirs(st) if (x[4] / "run_info.json").exists()})
    out += [f"- repo commit(s) in run_info.json: {', '.join(commits) or 'N/A'} (E3 scripts uncommitted)",
            f"- seeds: {' '.join(map(str, st['seeds']))}", ""]
    out += ["## Goal", "", st["goal"], ""]
    out += ["## Exact commands run", "", "```bash"] + st["commands"] + ["```", ""]
    out += ["## Config", "",
            f"- methods: {' '.join(st['methods'])}",
            f"- datasets ({len(st['datasets'])}): {' '.join(st['datasets'])}",
            f"- batch sizes: {' '.join(map(str, st['bs']))}",
            "- attacker fractions in mixed windows: 5, 10, 25, 50 % (+ 100 % pure attacker); 50 benign, "
            "50 attacker and 50 windows per mixed ratio per run (paper defaults)",
            "- encoder BAAI/bge-small-en-v1.5, no prefix, normalised (driver defaults)", ""]
    out += ["## Results", ""] + results(stage, st, runs, means)
    out += ["## Checks", "", md_table(["check", "expected", "actual", "result"], checks(stage, st, runs)), ""]
    out += ["## Anomalies and warnings", ""] + anomalies(st, runs) + [""]
    out += ["## Deviations from the plan or from the paper's protocol", ""] + [f"- {d}" for d in st["deviations"]] + [""]
    files = sorted({x[4].relative_to(ROOT).as_posix() + "/" for x in run_dirs(st) if x[4].exists()})
    out += ["## Output files", "",
            f"- {len(files)} run folders under `experiments/e3_baselines/results/outputs/<method>/` "
            "(metadata.json, batch_scores.csv, run_info.json; not committed)",
            "- logs: " + ", ".join(f"`experiments/e3_baselines/results/logs/wrapper/{n}`" for n in st["logs"])
            + " and per-run logs under `results/logs/<method>/` (not committed)",
            "- summaries: `experiments/e3_baselines/results/` e3b_runs.csv, e3b_repro_1500.csv, "
            "e3b_repro_means_1500.csv, e3b_means.csv, e3b_smallest_window.csv, e3b_attacker_counts.csv, timing.csv", ""]
    out += ["## Runtime", ""] + runtime(st) + [""]
    out += ["## Notes for review", "",
            "- Benign FPR at small windows rests on 50 benign windows per run, so one flagged window = 2 pp.",
            "- See experiments/e3_characteristics/E3_REPORT.md for the cross-method tables.", ""]

    rep = HERE / "reports"
    rep.mkdir(exist_ok=True)
    path = rep / f"{date.today().isoformat()}_e3b_{stage}.md"
    i = 2
    while path.exists():
        path = rep / f"{date.today().isoformat()}_e3b_{stage}_{i}.md"
        i += 1
    path.write_text("\n".join(out), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

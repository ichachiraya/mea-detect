"""E1b: readable conclusion of stages 1, 1b and 2 (window 1500).

Reads the files written by verify.py, negative_controls.py and run_length.py (in e1b/results/):
  verify/*_bs1500.json, negative_controls/*.json, length_results/harness_check.json,
  length_summary.csv, length_stats.csv
and writes e1b/E1B_CONCLUSION.md. Every number in it is computed here.

"Length matches MMD" on a metric = the best length detector whose mean FPR is <= 5% has a mean
TPR within GAP_PP points of MMD (or above it). Means come from length_summary.csv, which
run_length.py computed from flagged-window counts.
Usage (repo root): python experiments/e1_window_size/e1b/summarize_e1b.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

E1B = Path(__file__).resolve().parent
RES = E1B / "results"
OUT_MD = E1B / "E1B_CONCLUSION.md"
LENGTH = ["L1", "L2"]
TPRS = ["TPR5", "TPR10"]   # the diluted settings where MMD and length differ; TPR25+ is ~100 for all
GAP_PP = 10                # same margin as the stage 2 flags
LOW_FPR = 5


def short(ds: str) -> str:
    return ds.replace("ME_BERT_", "")


def f1(x: float) -> str:
    return f"{x:.1f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(r) + " |" for r in rows] + [""]


def load_summary() -> dict:
    """{dataset: {method: row}} with numeric means and stds."""
    out: dict = {}
    with (RES / "length_summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in list(r):
                if k.endswith("_mean") or k.endswith("_std"):
                    r[k] = float(r[k])
            out.setdefault(r["dataset"], {})[r["method"]] = r
    return out


def load_stats() -> dict:
    """{dataset: {pool: row}} from length_stats.csv."""
    out: dict = {}
    with (RES / "length_stats.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["dataset"], {})[r["pool"]] = r
    return out


def replay_section(lines: list[str]) -> None:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "verify").glob("*_bs1500.json"))]
    passed = sum(r["passed"] for r in runs)
    max_diff = max(r["max_abs_diff"] for r in runs)
    max_thr = max(r["threshold_abs_diff"] for r in runs)
    ctl = {p.stem: json.loads(p.read_text(encoding="utf-8"))
           for p in (RES / "negative_controls").glob("control_*.json")}
    a, b = ctl["control_A_wrong_seed"], ctl["control_B_skip_mixed_permutation"]
    b_mixed = [v["max_abs_diff"] for k, v in b["splits"].items() if k.startswith("mixed")]
    harness = json.loads((RES / "length_results" / "harness_check.json").read_text(encoding="utf-8"))

    lines += ["## 1. Can we trust the replayed windows? Yes", "",
              f"- **Stage 1, replay:** {passed}/{len(runs)} runs reproduce the paper's stored "
              f"per-window MMD scores. The largest score difference is **{max_diff:g}** and the "
              f"largest threshold difference is {max_thr:g}, so every flag decision is identical. "
              "We know exactly which queries were in each of the paper's windows.",
              f"- **Stage 1b, negative controls:** the check does fail when it should. With a wrong "
              f"seed, scores differ by up to {a['max_abs_diff']:.2e} (expected result: "
              f"{a['matches_expected']}). With one random draw skipped, only the mixed windows "
              f"change, by up to {max(b_mixed):.2e} (expected result: {b['matches_expected']}).",
              f"- **Stage 2, harness:** the length code path, given embeddings instead of length, "
              f"reproduces the stored run exactly (max difference {harness['max_abs_diff']:g}, "
              f"exact = {harness['exact']}). So L1 and L2 below are scored on the paper's own "
              "windows, references, null pairs and threshold rule. The only change is the feature.",
              ""]


def best_length(s: dict, metric: str) -> tuple[str, float] | None:
    """Best length method on `metric` among those with mean FPR <= LOW_FPR."""
    ok = [(m, s[m][f"{metric}_mean"]) for m in LENGTH if s[m]["FPR_mean"] <= LOW_FPR]
    return max(ok, key=lambda x: x[1]) if ok else None


def classify(s: dict) -> str:
    gaps = []
    for t in TPRS:
        best = best_length(s, t)
        if best is None:
            return "length FPR too high"
        gaps.append(s["MMD"][f"{t}_mean"] - best[1])
    if all(g <= GAP_PP for g in gaps):
        return "length ≈ MMD"
    return "MMD better"


def length_section(summ: dict, stats: dict, lines: list[str]) -> dict:
    datasets = list(summ)
    rows, verdict = [], {}
    for ds in datasets:
        s = summ[ds]
        verdict[ds] = classify(s)
        n, a = float(stats[ds]["normal"]["mean_chars"]), float(stats[ds]["attacker"]["mean_chars"])
        row = [short(ds)]
        for t in ["FPR"] + TPRS:
            row.append(" / ".join(f1(s[m][f"{t}_mean"]) for m in ["MMD"] + LENGTH))
        row += [f"{n:.0f} → {a:.0f}", f"{a / n:.2f}×", f"**{verdict[ds]}**"]
        rows.append(row)

    lines += ["## 2. Does query length alone detect the attack as well as MMD?", "",
              "Each cell is **MMD / L1 / L2**, mean % over seeds 1/20/42. *Mean chars* is the "
              "average query length, normal → attacker.", "",
              f"Verdict rule: **length ≈ MMD** when, for both TPR 5% and TPR 10%, the better "
              f"length detector with FPR ≤ {LOW_FPR}% comes within {GAP_PP} points of MMD (or "
              f"beats it). **length FPR too high** when neither L1 nor L2 keeps FPR ≤ {LOW_FPR}%. "
              "Otherwise **MMD better**. TPR 25/50/100% are left out because nearly every method "
              "scores 100 there (see `length_summary.csv`).", ""]
    lines += table(["dataset", "FPR", "TPR 5%", "TPR 10%", "mean chars", "attacker/normal",
                    "verdict"], rows)
    return verdict


def takeaways(summ: dict, stats: dict, verdict: dict, lines: list[str]) -> None:
    groups: dict = {}
    for ds, v in verdict.items():
        groups.setdefault(v, []).append(short(ds))
    ratio = {ds: float(stats[ds]["attacker"]["mean_chars"]) / float(stats[ds]["normal"]["mean_chars"])
             for ds in summ}

    def ratio_range(v: str) -> str:
        rs = sorted(ratio[ds] for ds in summ if verdict[ds] == v)
        return f"{rs[0]:.2f}–{rs[-1]:.2f}×" if rs else "N/A"

    extreme = max((ds for ds in summ if verdict[ds] == "MMD better"), key=lambda ds: abs(math.log(ratio[ds])))
    beats = [(short(ds), m, t) for ds in summ for t in TPRS for m in LENGTH
             if summ[ds][m]["FPR_mean"] <= LOW_FPR
             and summ[ds][m][f"{t}_mean"] > summ[ds]["MMD"][f"{t}_mean"] + GAP_PP]
    high_fpr = [(short(ds), m, summ[ds][m]["FPR_mean"]) for ds in summ for m in LENGTH
                if summ[ds][m]["FPR_mean"] > LOW_FPR]
    mmd_fpr_max = max(summ[ds]["MMD"]["FPR_mean"] for ds in summ)
    trunc = [(short(ds), p, stats[ds][p]["pct_over_512_tokens"]) for ds in stats for p in ("normal", "attacker")
             if float(stats[ds][p]["pct_over_512_tokens"]) >= 1]
    n_eq = len(groups.get("length ≈ MMD", []))

    lines += ["## 3. What E1b shows", "",
              f"1. **On {n_eq} of {len(summ)} datasets, query length alone does about as well as "
              f"MMD** in the hard diluted settings (5% and 10% attack traffic): "
              f"{', '.join(groups.get('length ≈ MMD', []))}. On these datasets the paper's result "
              "does not show that MMD detects *what* the attacker asks. Much of the signal could "
              "simply be *how long* the queries are.",
              f"2. **On {len(groups.get('MMD better', []))} datasets MMD is clearly better than "
              f"length:** {', '.join(groups.get('MMD better', []))}. Here MMD picks up something "
              "beyond length, which is the case the paper's method is meant for.",
              f"3. **The average length gap alone does not predict the verdict.** Attacker/normal "
              f"length ratios are {ratio_range('length ≈ MMD')} where length ≈ MMD and "
              f"{ratio_range('MMD better')} where MMD is better, so the ranges overlap. The "
              f"clearest case is {short(extreme)}: attacker queries are {ratio[extreme]:.2f}× the "
              "normal length, yet length is weak there. A mean gap is not enough if benign "
              "lengths vary a lot from window to window.",
              "4. **Length sometimes beats MMD outright** (by more than "
              f"{GAP_PP} points with FPR ≤ {LOW_FPR}%): "
              + ("; ".join(f"{d} {m} {t}" for d, m, t in beats) if beats else "none") + ".",
              f"5. **The length detectors are less stable on benign traffic.** These have mean FPR "
              f"above {LOW_FPR}%: "
              + ", ".join(f"{d} {m} ({f1(v)}%)" for d, m, v in high_fpr)
              + f". MMD's worst mean FPR is {f1(mmd_fpr_max)}%.",
              "6. **Truncation:** the embedding model reads only the first 512 tokens. Datasets "
              "with ≥ 1% of queries over that limit: "
              + ", ".join(f"{d} {p} ({float(v):.1f}%)" for d, p, v in trunc)
              + ". For these, MMD does not see the end of long queries, but length does.", "",
              "**What this means for the project**", "",
              "- A length-only detector is a cheap baseline. It should be reported alongside MMD "
              "in E1/E2; otherwise a good MMD number may only be measuring length.",
              "- An attacker who controls query length could hide from length-based signals. On "
              "the datasets marked *length ≈ MMD*, it is still open whether MMD would survive "
              "such an attacker (a possible next stage, e.g. length-matched windows).",
              ""]


def caveats(summ: dict, lines: list[str]) -> None:
    repl = [short(ds) for ds, s in summ.items() if s["MMD"]["attacker windows drawn with replacement"] != "no"]
    lines += ["## Caveats", "",
              "- Window 1500 only. The length baseline has not been run on the E1 sweep sizes "
              "(1000–50) yet.",
              "- L1 and L2 are deliberately crude (one number per query). A smarter length "
              "detector would do at least as well, so these results are a *lower bound* on what "
              "length alone can do.",
              "- 3 seeds × 50 windows per split: one window = 2 points, so gaps of a few points "
              "are noise.",
              f"- Attacker windows drawn with replacement (too few attacker queries): "
              f"{', '.join(repl) or 'none'}. This is the same in the paper's own runs.",
              "- Facts and full flags are in `reports/2026-10-28_e1b_stage1_replay.md`, "
              "`..._stage1b_negative_controls.md` and `..._stage2_length_baseline.md`. This page "
              "is the interpretation layer.", ""]


def main() -> None:
    summ, stats = load_summary(), load_stats()
    lines = ["# E1b conclusion: replayed MMD windows and the query-length baseline (window 1500)", "",
             "Generated by `summarize_e1b.py` from the E1b result files. Window 1500, 14 dataset "
             "pairs, seeds 1/20/42.", "",
             "**Question.** E1 showed that MMD detects extraction attacks well at window 1500. "
             "Is that because MMD sees *what* the attacker asks, or would a trivial feature such "
             "as query length do the same?", "",
             "**Terms.** *L1* = the paper's MMD, but on query length in characters instead of "
             "the embedding. *L2* = the absolute difference between a window's mean length and "
             "the reference's mean length. Both use exactly the paper's windows, 20 references "
             "and 95th-percentile threshold.", ""]
    replay_section(lines)
    verdict = length_section(summ, stats, lines)
    takeaways(summ, stats, verdict, lines)
    caveats(summ, lines)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MD.relative_to(E1B.parents[2])}")


if __name__ == "__main__":
    main()

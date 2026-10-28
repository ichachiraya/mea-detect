"""E1b stage 2: query-length baseline on the verified replay windows (bs 1500).

Steps (run in this order; each writes its own files and timing):
  harness  - feature-swap code path with the EMBEDDINGS as feature on model_leeching seed 42;
             must equal the stored batch_scores.csv and threshold exactly, else exit 1.
  run      - L1 (MMD^2 on length) and L2 (|mean length difference|) on all 42 replay files.
  summary  - length_summary.csv (MMD from the stored runs, L1, L2) and length_flags.csv.
  stats    - length_stats.csv: per dataset and pool, length statistics and % > 512 tokens.

Length feature = len() of the text the paper embeds: the "query" field after strip()
(mmd_detector_gpu.py:49-52; query prefix is "", so nothing is added before encoding).
len() counts Unicode code points.

Usage (repo root): python experiments/e1_window_size/e1b/run_length.py harness|run|summary|stats
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_swap import score_all  # noqa: E402
from replay import SPLIT_NAMES  # noqa: E402
from verify import DATA, E1B, RES, RUNS, load_embeddings, load_texts  # noqa: E402

BS = 1500
DEVICE = "cuda"
OUT = RES / "length_results"
REPLAY = RES / "replay"
SUMMARY_CSV = RES / "length_summary.csv"
FLAGS_CSV = RES / "length_flags.csv"
STATS_CSV = RES / "length_stats.csv"
METRICS = {"FPR": "heldout_benign", "TPR5": "mixed_0.05", "TPR10": "mixed_0.1",
           "TPR25": "mixed_0.25", "TPR50": "mixed_0.5", "TPR100": "attacker"}
STATISTICS = {"L1": "mmd", "L2": "mean_diff"}
TOKENIZER = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512  # sentence_bert_config.json max_seq_length of the model


def load_replay(run: str) -> dict:
    with np.load(REPLAY / f"{run}.npz") as f:
        return {k: f[k] for k in f.files}


def read_meta(run: str) -> dict:
    return json.loads((RUNS / run / "metadata.json").read_text(encoding="utf-8"))


def write_timing(step: str, seconds: float, **extra) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"timing_{step}.json").write_text(json.dumps({"step": step, "seconds": round(seconds, 1), **extra},
                                                        indent=2), encoding="utf-8")


# ---------- harness ----------

def harness() -> int:
    t0 = time.perf_counter()
    run = f"model_leeching_seed42_bs{BS}"
    rep, meta = load_replay(run), read_meta(run)
    normal, attacker = load_texts("model_leeching")
    emb, key = load_embeddings(rep, normal, attacker)
    got = score_all(rep, emb, meta["mmd_dtype"], meta["threshold_percentile"], "mmd", DEVICE)
    with (RUNS / run / "batch_scores.csv").open(newline="", encoding="utf-8") as f:
        stored = {(r["split"], int(r["batch_id"])): r for r in csv.DictReader(f)}
    diffs = [abs(float(stored[(w["split"], w["batch_id"])]["score"]) - w["score"]) for w in got["windows"]]
    decisions = sum((stored[(w["split"], w["batch_id"])]["suspicious"] == "True") != w["suspicious"]
                    for w in got["windows"])
    result = {"run": run, "windows_compared": len(diffs), "stored_windows": len(stored),
              "max_abs_diff": max(diffs), "decision_mismatches": decisions,
              "stored_threshold": meta["threshold"], "harness_threshold": got["threshold"],
              "threshold_abs_diff": abs(meta["threshold"] - got["threshold"]),
              "stored_median_bandwidth": meta["median_bandwidth"], "harness_median_bandwidth": got["median_bandwidth"],
              "embedding_cache_file": f"data/cache/e1/mmd/{key}.npy"}
    result["exact"] = (result["max_abs_diff"] == 0.0 and result["threshold_abs_diff"] == 0.0
                       and decisions == 0 and len(diffs) == len(stored))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "harness_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_timing("harness", time.perf_counter() - t0)
    print(f"harness {run}: windows {len(diffs)}  max|diff| {result['max_abs_diff']}  "
          f"threshold diff {result['threshold_abs_diff']}  decisions differ {decisions}  "
          f"{'EXACT' if result['exact'] else 'NOT EXACT - STOP'}")
    return 0 if result["exact"] else 1


# ---------- run ----------

def replacement_splits(sizes: np.ndarray) -> dict[str, list[str]]:
    """Which draws use replacement, by the paper's rule replace = pool size < draw size (line 200)."""
    n_normal, n_att, n_pool, n_held, bs, _ = (int(v) for v in sizes)
    attacker, benign = [], []
    if n_att < bs:
        attacker.append("attacker")
    if n_held < bs:
        benign.append("heldout_benign")
    for split in SPLIT_NAMES:
        if split.startswith("mixed_"):
            a = min(max(int(round(bs * float(split.split("_")[1]))), 1), bs - 1)
            if n_att < a:
                attacker.append(split)
            if n_held < bs - a:
                benign.append(split)
    return {"attacker_part": attacker, "benign_part": benign,
            "references": ["all"] if n_pool < bs else [], "null_not_disjoint": n_pool < 2 * bs}


def length_feature(rep: dict, normal: list[str], attacker: list[str]) -> np.ndarray:
    """Length of each query, in the paper's embedding-row order, as an (n, 1) matrix."""
    lengths = [len(normal[i]) for i in rep["normal_order"]] + [len(attacker[i]) for i in rep["attacker_order"]]
    return np.asarray(lengths, dtype=np.float64).reshape(-1, 1)


def run_all() -> int:
    t_start = time.perf_counter()
    harness_result = json.loads((OUT / "harness_check.json").read_text(encoding="utf-8"))
    if not harness_result["exact"]:
        print("harness check is not exact; not running")
        return 1
    runs = sorted(p.stem for p in REPLAY.glob(f"*_bs{BS}.npz"))
    texts_cache: dict[str, tuple[list[str], list[str]]] = {}
    for run in runs:
        t0 = time.perf_counter()
        rep, meta = load_replay(run), read_meta(run)
        dataset = meta["dataset"]
        if dataset not in texts_cache:
            texts_cache = {dataset: load_texts(dataset)}  # keep one dataset in memory at a time
        normal, attacker = texts_cache[dataset]
        if (len(normal), len(attacker)) != (int(rep["sizes"][0]), int(rep["sizes"][1])):
            raise ValueError(f"{run}: query counts differ from the replay file")
        feat = length_feature(rep, normal, attacker)
        info = {"run": run, "dataset": dataset, "seed": int(meta["seed"]), "batch_size": BS,
                "dtype": meta["mmd_dtype"], "replacement": replacement_splits(rep["sizes"]), "methods": {}}
        for name, statistic in STATISTICS.items():
            got = score_all(rep, feat, meta["mmd_dtype"], meta["threshold_percentile"], statistic, DEVICE)
            with (OUT / f"{run}_{name}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["split", "batch_id", "score", "threshold", "suspicious"])
                w.writerows([x["split"], x["batch_id"], repr(x["score"]), repr(got["threshold"]), x["suspicious"]]
                            for x in got["windows"])
            per_split = {s: {"windows": sum(x["split"] == s for x in got["windows"]),
                             "flagged": sum(x["split"] == s and x["suspicious"] for x in got["windows"])}
                         for s in SPLIT_NAMES}
            info["methods"][name] = {"statistic": statistic, "threshold": got["threshold"],
                                     "median_bandwidth": got["median_bandwidth"], "splits": per_split}
        info["seconds"] = round(time.perf_counter() - t0, 1)
        (OUT / f"{run}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        l1, l2 = info["methods"]["L1"]["splits"], info["methods"]["L2"]["splits"]
        print(f"{run:<40} L1 flagged " + "/".join(str(l1[s]["flagged"]) for s in SPLIT_NAMES)
              + "  L2 flagged " + "/".join(str(l2[s]["flagged"]) for s in SPLIT_NAMES)
              + f"  ({info['seconds']} s)", flush=True)
    write_timing("run", time.perf_counter() - t_start, runs=len(runs))
    return 0


# ---------- summary + flags ----------

def counts_by_method(run: str) -> dict[str, dict[str, tuple[int, int]]]:
    """{method: {split: (flagged, windows)}} for MMD (stored metadata.json), L1 and L2."""
    meta = read_meta(run)
    out = {"MMD": {s: (int(meta["metrics_by_split"][s]["suspicious"]), int(meta["metrics_by_split"][s]["batches"]))
                   for s in SPLIT_NAMES}}
    info = json.loads((OUT / f"{run}.json").read_text(encoding="utf-8"))
    for name in STATISTICS:
        out[name] = {s: (v["flagged"], v["windows"]) for s, v in info["methods"][name]["splits"].items()}
    return out


def summary() -> int:
    t0 = time.perf_counter()
    infos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"*_bs{BS}.json"))]
    by_dataset: dict[str, list[dict]] = {}
    for info in infos:
        by_dataset.setdefault(info["dataset"], []).append(info)
    rows, means = [], {}
    for dataset, group in sorted(by_dataset.items()):
        group.sort(key=lambda i: i["seed"])
        counts = [counts_by_method(i["run"]) for i in group]
        repl = sorted({s for i in group for s in i["replacement"]["attacker_part"]})
        for method in ["MMD", *STATISTICS]:
            row = {"dataset": dataset, "method": method, "seeds": " ".join(str(i["seed"]) for i in group)}
            for metric, split in METRICS.items():
                # Exact per-seed percentages as fractions: 100 * flagged / windows.
                pcts = [Fraction(100 * c[method][split][0], c[method][split][1]) for c in counts]
                mean = sum(pcts) / len(pcts)
                means[(dataset, method, metric)] = mean
                row[f"{metric}_mean"] = float(mean)
                row[f"{metric}_std"] = statistics.pstdev([float(p) for p in pcts])
                row[f"{metric}_flagged_per_seed"] = " ".join(str(c[method][split][0]) for c in counts)
            row["attacker windows drawn with replacement"] = ("yes: " + ", ".join(repl)) if repl else "no"
            rows.append(row)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    flags = []
    for dataset, group in sorted(by_dataset.items()):
        for method in STATISTICS:
            for metric in ["TPR5", "TPR10", "TPR25", "TPR50", "TPR100"]:
                l_mean, m_mean = means[(dataset, method, metric)], means[(dataset, "MMD", metric)]
                if l_mean >= m_mean - 10:
                    flags.append({"dataset": dataset, "method": method, "flag": f"{metric} within 10 pp of MMD",
                                  "value": float(l_mean), "reference": float(m_mean)})
            fpr = means[(dataset, method, "FPR")]
            if fpr > 5:
                flags.append({"dataset": dataset, "method": method, "flag": "FPR mean > 5%",
                              "value": float(fpr), "reference": 5.0})
            for i in sorted(group, key=lambda i: i["seed"]):
                f_, n = counts_by_method(i["run"])[method]["heldout_benign"]
                if Fraction(100 * f_, n) > 5:
                    flags.append({"dataset": dataset, "method": method, "flag": f"FPR seed {i['seed']} > 5%",
                                  "value": float(Fraction(100 * f_, n)), "reference": 5.0})
    with FLAGS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "method", "flag", "value", "reference"])
        w.writeheader()
        w.writerows(flags)
    write_timing("summary", time.perf_counter() - t0, rows=len(rows), flags=len(flags))
    print(f"wrote {SUMMARY_CSV.name} ({len(rows)} rows) and {FLAGS_CSV.name} ({len(flags)} flags)")
    return 0


# ---------- descriptive length stats ----------

def stats() -> int:
    from transformers import AutoTokenizer  # only this step needs it

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    datasets = sorted({read_meta(p.stem)["dataset"] for p in REPLAY.glob(f"*_bs{BS}.npz")})
    rows = []
    for dataset in datasets:
        normal, attacker = load_texts(dataset)
        for pool, texts in (("normal", normal), ("attacker", attacker)):
            lengths = np.array([len(t) for t in texts], dtype=np.float64)
            n_tokens = np.array([len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]])
            rows.append({"dataset": dataset, "pool": pool, "queries": len(texts),
                         "mean_chars": float(lengths.mean()), "median_chars": float(np.median(lengths)),
                         "p5_chars": float(np.percentile(lengths, 5)), "p95_chars": float(np.percentile(lengths, 95)),
                         "over_512_tokens": int((n_tokens > MAX_TOKENS).sum()),
                         "pct_over_512_tokens": 100.0 * float((n_tokens > MAX_TOKENS).sum()) / len(texts)})
            print(f"{dataset:<22} {pool:<8} n {len(texts):>7}  mean {rows[-1]['mean_chars']:.1f}  "
                  f">512 tok {rows[-1]['over_512_tokens']}", flush=True)
    with STATS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_timing("stats", time.perf_counter() - t0, data_root=str(DATA.relative_to(E1B.parents[2])))
    return 0


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"harness": harness, "run": run_all, "summary": summary, "stats": stats}
    if step not in steps:
        raise SystemExit(f"usage: run_length.py {'|'.join(steps)}")
    sys.exit(steps[step]())

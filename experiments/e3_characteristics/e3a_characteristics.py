"""E3a: measure how the attacker queries of each dataset differ from the benign queries.

Goal: replace the hand-drawn "Type A / Type B" pictures with measured evidence.
  Type A = attacker queries are shifted away from the benign mean (a location shift).
  Type B = attacker queries share the benign centre but have a different spread / shape.

For every (dataset, seed) this script:
  1. Rebuilds the Mahalanobis detector's exact benign split (fit 70% / calibration 10% /
     held-out 20%, after rng.shuffle with default_rng(seed)) and loads the SAME embeddings the
     detectors used (the E1 cache; computed with the paper's own embed_texts if missing).
  2. Per-query Mahalanobis distance (paper's fit_marginal_mahalanobis, ridge 1e-6): AUROC of
     held-out benign vs attacker, and the 95th percentile of the calibration distances.
  3. Whitened mean shift and spread ratio (see the functions below for the exact formulas).
  4. MMD^2 at batch sizes 50 / 200 / 1500 with the paper's maths (e1b/mmd_copy.py): the null
     distribution (benign vs benign) and pure-attacker batches, scored like the paper's
     score_batch (mean over 20 benign reference draws).
  5. Query length in words: means and AUROC of length alone.
Seed 42 also produces one 2x2 figure per dataset. Every number is written to CSV.

The paper's code in third_party/ is imported read-only (never modified). Bytecode writing is
switched off before the import so no __pycache__ folder appears inside the submodule.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # keep third_party/ clean: no __pycache__ from our import

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "third_party" / "mmd-llm-mea-detection"
sys.path.insert(0, str(PAPER / "Mahalanobis"))
sys.path.insert(0, str(ROOT / "experiments" / "e1_window_size" / "e1b"))

import mahalanobis_detector as maha  # noqa: E402  (paper code, read-only)
import mmd_copy  # noqa: E402  (verbatim copy of the paper's MMD maths, MIT notice inside)

maha.np = np  # the paper module sets its global `np` inside main(); we do the same here

OUT_DIR = Path(__file__).resolve().parent
RESULTS = OUT_DIR / "results"
FIGURES = OUT_DIR / "figures"
DATA_ROOT = ROOT / "data" / "data"
CACHE_E1 = ROOT / "data" / "cache" / "e1" / "mahalanobis"  # written by the E1 Mahalanobis runs
CACHE_E3 = ROOT / "data" / "cache" / "e3"                   # only used if an E1 file is missing

ALL_DATASETS = [  # same list and order as experiments/e1_window_size/run_e1.sh (ALL_DATASETS)
    "Query_efficent_med", "model_leeching", "Meaeq_HATESPEECH", "Meaeq_AGNEWS", "Meaeq_SST-2",
    "Meaeq_IMDB", "ME_BERT_sst2_random", "ME_BERT_sst2_wiki", "ME_BERT_squad_random",
    "ME_BERT_squad_wiki", "ME_BERT_boolq_random", "ME_BERT_boolq_wiki", "ME_BERT_mnli_random",
    "ME_BERT_mnli_wiki",
]

# Settings copied from the paper's wrappers (Mahalanobis/run_mahalanobis_detection.sh and
# MMD_detection/run_mmd_detection_gpu.sh); see the decision log for why each one was kept.
CONFIG = {
    "embedding_model": "BAAI/bge-small-en-v1.5",
    "query_prefix": "",               # driver default QUERY_PREFIX=""
    "normalize_embeddings": True,     # detectors' default (no --no-normalize-embeddings flag)
    "normal_train_ratio": 0.7,        # Mahalanobis fit split
    "normal_calibration_ratio": 0.1,  # Mahalanobis calibration split; held-out = the rest
    "maha_ridge": 1e-6,
    "threshold_percentile": 95.0,
    "mmd_batch_sizes": [50, 200, 1500],
    "mmd_null_samples": 1000,         # paper NULL_SAMPLES
    "mmd_reference_repeats": 20,      # paper REFERENCE_REPEATS
    "mmd_attacker_batches": 50,       # paper ATTACKER_EVAL_BATCHES
    "mmd_bandwidth_sample_size": 2000,  # paper --bandwidth-sample-size default
    "mmd_multi_kernel": True,         # paper wrapper passes --multi-kernel
    "mmd_reference_pool": "benign fit split (70%)",
    "pca_max_points_per_group": 2000,
    "pca_subsample_seed": 0,
    "seeds": [1, 20, 42],
    "figure_seed": 42,
}


# ---------------------------------------------------------------------------------------------
# Data: the exact queries, order and split the Mahalanobis detector uses
# ---------------------------------------------------------------------------------------------

def load_split(dataset: str, seed: int) -> dict:
    """Rebuild the detector's split and load the matching cached embeddings.

    mahalanobis_detector.main() does: rng = default_rng(seed); rng.shuffle(normal);
    rng.shuffle(attacker); fit = first 70%, calibration = next 10%, held-out = rest; then it
    embeds fit + calibration + held-out + attacker in that order. The cache file name is a hash
    of exactly those texts in that order, so finding the file proves the order is the same.
    """
    normal_path, attacker_path, _ = maha.default_dataset_paths(DATA_ROOT, dataset)
    normal = maha.read_jsonl_queries(normal_path, "query")
    attacker = maha.read_jsonl_queries(attacker_path, "query")
    rng = np.random.default_rng(seed)
    rng.shuffle(normal)
    rng.shuffle(attacker)

    fit_at = int(len(normal) * CONFIG["normal_train_ratio"])
    cal_at = fit_at + int(len(normal) * CONFIG["normal_calibration_ratio"])
    texts = {"fit": normal[:fit_at], "cal": normal[fit_at:cal_at],
             "test": normal[cal_at:], "att": attacker}
    all_texts = texts["fit"] + texts["cal"] + texts["test"] + texts["att"]

    key = maha.cache_key(all_texts, CONFIG["embedding_model"], CONFIG["query_prefix"],
                         CONFIG["normalize_embeddings"])
    cached = CACHE_E1 / f"{key}.npy"
    if cached.exists():
        emb, source = np.load(cached), f"E1 cache {cached.relative_to(ROOT).as_posix()}"
    else:  # fall back to the paper's own embedding function, cached under data/cache/e3
        emb = maha.embed_texts(all_texts, CONFIG["embedding_model"], 64, "cuda",
                               CONFIG["query_prefix"], CONFIG["normalize_embeddings"], CACHE_E3)
        source = f"computed, data/cache/e3/{key}.npy"

    n = [len(texts[k]) for k in ("fit", "cal", "test", "att")]
    bounds = np.cumsum([0] + n)
    z = {k: emb[bounds[i]:bounds[i + 1]] for i, k in enumerate(("fit", "cal", "test", "att"))}
    return {"texts": texts, "z": z, "cache_source": source, "rng": rng}


# ---------------------------------------------------------------------------------------------
# Geometry: Mahalanobis, whitened mean shift, spread ratio
# ---------------------------------------------------------------------------------------------

def whitened_shift(model, mu: np.ndarray) -> float:
    """||mu - mu_benign|| in the whitened space of the benign fit covariance.

    Whitening = rotate onto the covariance eigenvectors and divide each coordinate by the square
    root of its (ridged) variance. In that space benign spread is 1 in every direction, so the
    length of the mean difference is "how many benign standard deviations apart the centres
    are". It equals sqrt(Mahalanobis distance of mu), computed with the paper's own function.
    """
    return float(np.sqrt(maha.mahalanobis_distances(model, mu[None, :])[0]))


def spread_ratio(z_att: np.ndarray, z_benign: np.ndarray) -> float:
    """trace(Cov attacker) / trace(Cov benign): total variance of attacker vs benign queries.

    The trace is the sum of variances over all 384 dimensions (rotation invariant). Ratio > 1
    means attacker queries are more spread out, < 1 more concentrated. Population covariance
    (divide by n), as in the paper's fit_marginal_mahalanobis.
    """
    def total_var(z: np.ndarray) -> float:
        z = np.asarray(z, dtype=np.float64)
        return float(np.sum(np.var(z, axis=0)))  # = trace of the covariance matrix
    return total_var(z_att) / total_var(z_benign)


def auroc_attacker_high(benign_scores: np.ndarray, attacker_scores: np.ndarray) -> float:
    """AUROC with attacker = positive class: P(attacker score > benign score)."""
    y = np.r_[np.zeros(len(benign_scores)), np.ones(len(attacker_scores))]
    return float(roc_auc_score(y, np.r_[benign_scores, attacker_scores]))


# ---------------------------------------------------------------------------------------------
# MMD^2: null distribution and pure-attacker batches, as in mmd_detector_gpu.py
# ---------------------------------------------------------------------------------------------

def sample_rows(z: torch.Tensor, size: int, rng) -> torch.Tensor:
    """Paper's sample_batch: with replacement only if the pool is smaller than the batch."""
    idx = rng.choice(len(z), size=size, replace=len(z) < size)
    return z[torch.as_tensor(idx, dtype=torch.long, device=z.device)]


def mmd_at_batch_size(z_ref: torch.Tensor, z_att: torch.Tensor, sigmas: list[float],
                      batch_size: int, rng) -> dict:
    """Null MMD^2 (benign vs benign) and MMD^2 of pure attacker batches at one batch size.

    Null: like build_null_distribution - two DISJOINT benign batches when the pool is big
    enough, else two independent draws. Attacker: like score_batch - the score of one attacker
    batch is the mean MMD^2 against 20 fresh benign reference batches of the same size.
    """
    null = np.empty(CONFIG["mmd_null_samples"])
    disjoint = len(z_ref) >= 2 * batch_size
    for i in range(len(null)):
        if disjoint:
            idx = torch.as_tensor(rng.choice(len(z_ref), size=2 * batch_size, replace=False),
                                  dtype=torch.long, device=z_ref.device)
            r1, r2 = z_ref[idx[:batch_size]], z_ref[idx[batch_size:]]
        else:
            r1, r2 = sample_rows(z_ref, batch_size, rng), sample_rows(z_ref, batch_size, rng)
        null[i] = mmd_copy.mmd2_unbiased(r1, r2, sigmas)

    att = np.empty(CONFIG["mmd_attacker_batches"])
    for i in range(len(att)):
        batch = sample_rows(z_att, batch_size, rng)
        refs = [mmd_copy.mmd2_unbiased(sample_rows(z_ref, batch_size, rng), batch, sigmas)
                for _ in range(CONFIG["mmd_reference_repeats"])]
        att[i] = float(np.mean(refs))
    p95 = float(np.percentile(null, CONFIG["threshold_percentile"]))
    return {"null": null, "att": att, "p95": p95,
            "att_with_replacement": len(z_att) < batch_size}


def median_sigmas(z_ref: torch.Tensor, rng) -> list[float]:
    """Paper's median heuristic on 2000 benign points, then the 4-kernel mix (0.5,1,2,4)x."""
    idx = rng.choice(len(z_ref), size=min(CONFIG["mmd_bandwidth_sample_size"], len(z_ref)),
                     replace=False)
    sigma = mmd_copy.median_bandwidth_from_idx(z_ref, idx)
    return [0.5 * sigma, sigma, 2.0 * sigma, 4.0 * sigma]


# ---------------------------------------------------------------------------------------------
# One (dataset, seed)
# ---------------------------------------------------------------------------------------------

def word_lengths(texts: list[str]) -> np.ndarray:
    return np.array([len(t.split()) for t in texts], dtype=np.float64)


def analyse(dataset: str, seed: int, device: str) -> tuple[dict, dict]:
    """Return (row of numbers for the CSV, raw arrays for the figure)."""
    d = load_split(dataset, seed)
    z, rng = d["z"], d["rng"]
    row: dict = {"dataset": dataset, "seed": seed,
                 **{f"n_{k}": len(v) for k, v in z.items()}, "embeddings": d["cache_source"]}

    # (a) per-query Mahalanobis distance, fit on the benign fit split only
    model = maha.fit_marginal_mahalanobis(z["fit"], CONFIG["maha_ridge"])
    dist = {k: maha.mahalanobis_distances(model, z[k]) for k in ("cal", "test", "att")}
    cal_p95 = float(np.percentile(dist["cal"], CONFIG["threshold_percentile"]))
    row.update({
        "maha_auroc": auroc_attacker_high(dist["test"], dist["att"]),
        "maha_cal_p95": cal_p95,
        "maha_test_frac_above_p95": float(np.mean(dist["test"] > cal_p95)),
        "maha_att_frac_above_p95": float(np.mean(dist["att"] > cal_p95)),
        "mean_shift_whitened": whitened_shift(model, z["att"].mean(axis=0)),
        # control: the same quantity for benign held-out queries (sampling noise level)
        "mean_shift_whitened_benign_test": whitened_shift(model, z["test"].mean(axis=0)),
        "spread_ratio": spread_ratio(z["att"], z["fit"]),
        "spread_ratio_benign_test": spread_ratio(z["test"], z["fit"]),
    })

    # (b) MMD^2 with the benign fit split as reference pool, float32 on the GPU like the paper
    z_ref = torch.as_tensor(z["fit"], dtype=torch.float32, device=device)
    z_att = torch.as_tensor(z["att"], dtype=torch.float32, device=device)
    sigmas = median_sigmas(z_ref, rng)
    row["mmd_sigma"] = sigmas[1]
    mmd = {}
    for bs in CONFIG["mmd_batch_sizes"]:
        m = mmd_at_batch_size(z_ref, z_att, sigmas, bs, rng)
        mmd[bs] = m
        row.update({
            f"mmd_null_p95_bs{bs}": m["p95"],
            f"mmd_att_mean_bs{bs}": float(np.mean(m["att"])),
            f"mmd_ratio_bs{bs}": float(np.mean(m["att"])) / m["p95"],
            f"mmd_att_frac_above_p95_bs{bs}": float(np.mean(m["att"] > m["p95"])),
            f"mmd_att_with_replacement_bs{bs}": m["att_with_replacement"],
        })
    del z_ref, z_att
    torch.cuda.empty_cache()

    # (d) query length in words
    len_test, len_att = word_lengths(d["texts"]["test"]), word_lengths(d["texts"]["att"])
    auc_len = auroc_attacker_high(len_test, len_att)
    row.update({
        "len_benign_mean": float(len_test.mean()), "len_att_mean": float(len_att.mean()),
        "len_auroc": auc_len,
        # length can separate in either direction (attackers longer OR shorter), so the
        # confound check uses max(AUROC, 1 - AUROC)
        "len_auroc_either_direction": max(auc_len, 1.0 - auc_len),
    })

    raw = {}
    if seed == CONFIG["figure_seed"]:
        pca = PCA(n_components=2, random_state=0).fit(z["fit"])
        sub = np.random.default_rng(CONFIG["pca_subsample_seed"])
        cap = CONFIG["pca_max_points_per_group"]
        pick = lambda a: a[sub.choice(len(a), size=min(cap, len(a)), replace=False)]  # noqa: E731
        raw = {"dist": dist, "cal_p95": cal_p95, "mmd": mmd,
               "pca_test": pca.transform(pick(z["test"])), "pca_att": pca.transform(pick(z["att"])),
               "pca_var": pca.explained_variance_ratio_, "len_test": len_test, "len_att": len_att,
               "row": row}
    return row, raw


# ---------------------------------------------------------------------------------------------
# Summary over seeds and labelling (rule fixed in advance, see the task description)
# ---------------------------------------------------------------------------------------------

SUMMARY_METRICS = ["maha_auroc", "mean_shift_whitened", "mean_shift_whitened_benign_test",
                   "spread_ratio", "mmd_ratio_bs50", "mmd_ratio_bs200", "mmd_ratio_bs1500",
                   "len_benign_mean", "len_att_mean", "len_auroc_either_direction"]


def label(auroc: float, mmd_ratio_1500: float) -> str:
    """A: AUROC >= 0.90. B: AUROC < 0.75 and attacker MMD^2 > null p95 at 1500. Else mixed."""
    if auroc >= 0.90:
        return "A"
    if auroc < 0.75 and mmd_ratio_1500 > 1.0:
        return "B"
    return "mixed/unclear"


def summarise(rows: list[dict]) -> list[dict]:
    """Mean and population std (ddof=0, as the paper reports) over seeds, plus the labels."""
    out = []
    for ds in ALL_DATASETS:
        group = [r for r in rows if r["dataset"] == ds]
        if not group:
            continue
        s = {"dataset": ds, "seeds": " ".join(str(r["seed"]) for r in group)}
        for m in SUMMARY_METRICS:
            vals = [float(r[m]) for r in group]
            s[f"{m}_mean"], s[f"{m}_std"] = statistics.mean(vals), statistics.pstdev(vals)
        s["label"] = label(s["maha_auroc_mean"], s["mmd_ratio_bs1500_mean"])
        s["length_confound"] = s["len_auroc_either_direction_mean"] >= 0.90
        s["attacker_with_replacement_bs1500"] = any(r["mmd_att_with_replacement_bs1500"] for r in group)
        out.append(s)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default=" ".join(ALL_DATASETS))
    p.add_argument("--seeds", default="1 20 42")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    datasets = args.datasets.replace(",", " ").split()
    seeds = [int(s) for s in args.seeds.split()]

    from plot_e3a import plot_dataset  # local module; imported here so --help needs no matplotlib
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    per_seed_path = RESULTS / "e3a_per_seed.csv"
    # resume support: keep rows already computed for other (dataset, seed) pairs
    rows = []
    if per_seed_path.exists():
        with per_seed_path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if not (r["dataset"] in datasets and int(r["seed"]) in seeds)]
        for r in rows:
            r["seed"] = int(r["seed"])
            r["mmd_att_with_replacement_bs1500"] = r["mmd_att_with_replacement_bs1500"] == "True"

    timings = []
    for ds in datasets:
        for seed in seeds:
            t0 = time.time()
            row, raw = analyse(ds, seed, args.device)
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            timings.append({"dataset": ds, "seed": seed, "seconds": row["seconds"]})
            print(f"{ds:<22} seed {seed:>2}  maha AUROC {row['maha_auroc']:.3f}  "
                  f"MMD ratio@1500 {row['mmd_ratio_bs1500']:.2f}  ({row['seconds']} s)", flush=True)
            if raw:
                plot_dataset(ds, raw, FIGURES / f"e3a_{ds}.png", CONFIG)
            rows.sort(key=lambda r: (ALL_DATASETS.index(r["dataset"]), int(r["seed"])))
            write_csv(per_seed_path, rows)  # save after every run: an interruption loses little

    write_csv(RESULTS / "e3a_summary.csv", summarise(rows))
    (RESULTS / "e3a_config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
    print(f"Wrote {per_seed_path}, {RESULTS / 'e3a_summary.csv'}, figures in {FIGURES}")


if __name__ == "__main__":
    main()

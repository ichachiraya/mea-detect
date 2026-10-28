"""E1b stage 1: check that the replayed windows are the paper's windows.

For each (dataset, seed, batch size) MMD run in experiments/e1_window_size/results/outputs/mmd/:
  1. replay the RNG (replay.py) and save the indices to e1b/results/replay/<run>.npz;
  2. load the cached embeddings. The cache file name is a hash of the texts in shuffled order,
     so finding the file already proves that the two shuffles were replayed correctly;
  3. recompute bandwidth, null distribution, threshold and every window score with the
     paper's own MMD maths (mmd_copy.py) on the same device and dtype as the paper run;
  4. compare with that run's metadata.json and batch_scores.csv.

Outputs: e1b/results/verify/<run>.json (per-run numbers), e1b/results/verify/<run>_windows.csv (per window),
e1b/results/verify/summary.csv (one row per run).

Usage (repo root):
  python experiments/e1_window_size/e1b/verify.py --runs model_leeching:42
  python experiments/e1_window_size/e1b/verify.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_copy import cache_key, median_bandwidth_from_idx, mmd2_unbiased  # noqa: E402
from replay import SPLIT_NAMES, read_jsonl_queries, replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
E1B = ROOT / "experiments" / "e1_window_size" / "e1b"
RES = E1B / "results"  # all E1b outputs; code stays in e1b/
RUNS = ROOT / "experiments" / "e1_window_size" / "results" / "outputs" / "mmd"
DATA = ROOT / "data" / "data"
CACHE = ROOT / "data" / "cache" / "e1" / "mmd"
SCORE_TOL = 1e-5  # pass criterion for |recomputed - stored| window score
EMBEDDING_MODEL, PREFIX, NORMALIZE = "BAAI/bge-small-en-v1.5", "", True  # metadata.json values


def load_texts(dataset: str) -> tuple[list[str], list[str]]:
    base = DATA / dataset
    return (read_jsonl_queries(base / "normal" / "queries.jsonl"),
            read_jsonl_queries(base / "attacker" / "queries.jsonl"))


def load_embeddings(rep: dict, normal: list[str], attacker: list[str]) -> tuple[np.ndarray, str]:
    """Rebuild all_queries (mmd_detector_gpu.py:598) in replayed order and open its cache file."""
    texts = [normal[i] for i in rep["normal_order"]] + [attacker[i] for i in rep["attacker_order"]]
    key = cache_key(texts, EMBEDDING_MODEL, PREFIX, NORMALIZE)
    path = CACHE / f"{key}.npy"
    if not path.exists():
        raise FileNotFoundError(f"no cache file {path.name}: shuffle replay wrong or cache missing")
    return np.load(path), key


def recompute(rep: dict, emb: np.ndarray, meta: dict) -> dict:
    """Run the paper's scoring on the replayed indices (mmd_detector_gpu.py:609-708)."""
    n_normal, n_attacker, n_pool, n_heldout, bs, _ = (int(v) for v in rep["sizes"])
    dtype = torch.float64 if meta["mmd_dtype"] == "float64" else torch.float32
    emb_t = torch.as_tensor(emb, dtype=dtype, device=DEVICE)
    z_b = emb_t[:n_pool]
    # Held-out benign followed by attacker, so (source, idx) -> idx + source * n_heldout.
    z_stream = emb_t[n_pool:]

    sigma = median_bandwidth_from_idx(z_b, rep["bandwidth_idx"])
    sigmas = [0.5 * sigma, sigma, 2.0 * sigma, 4.0 * sigma]  # --multi-kernel (line 617)

    def rows(z: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        return z[torch.as_tensor(idx, dtype=torch.long, device=z.device)]

    null_scores = np.array([mmd2_unbiased(rows(z_b, d[0]), rows(z_b, d[1]), sigmas) for d in rep["null"]],
                           dtype=np.float64)
    threshold = float(np.percentile(null_scores, meta["threshold_percentile"]))

    windows = []
    for split in SPLIT_NAMES:
        win, src, refs = rep[f"{split}__window"], rep[f"{split}__window_source"], rep[f"{split}__refs"]
        for batch_id in range(len(win)):
            batch = rows(z_stream, win[batch_id] + src[batch_id].astype(np.int64) * n_heldout)
            score = float(np.mean([mmd2_unbiased(rows(z_b, r), batch, sigmas) for r in refs[batch_id]]))
            p_value = float((np.sum(null_scores >= score) + 1.0) / (len(null_scores) + 1.0))
            windows.append({"split": split, "batch_id": batch_id, "score": score,
                            "p_value": p_value, "suspicious": score > threshold})
    return {"median_bandwidth": sigma, "threshold": threshold, "windows": windows}


def compare(run_dir: Path, meta: dict, got: dict) -> tuple[dict, list[dict]]:
    with (run_dir / "batch_scores.csv").open(newline="", encoding="utf-8") as f:
        stored = {(r["split"], int(r["batch_id"])): r for r in csv.DictReader(f)}
    rows, per_split = [], {}
    for w in got["windows"]:
        s = stored.pop((w["split"], w["batch_id"]))
        row = {"split": w["split"], "batch_id": w["batch_id"],
               "stored_score": float(s["score"]), "replay_score": w["score"],
               "abs_diff": abs(float(s["score"]) - w["score"]),
               "stored_p_value": float(s["p_value"]), "replay_p_value": w["p_value"],
               "stored_suspicious": s["suspicious"] == "True", "replay_suspicious": w["suspicious"]}
        rows.append(row)
        per_split.setdefault(w["split"], []).append(row)
    splits = {}
    for split, rs in per_split.items():
        splits[split] = {
            "windows": len(rs),
            "max_abs_diff": max(r["abs_diff"] for r in rs),
            "mean_abs_diff": float(np.mean([r["abs_diff"] for r in rs])),
            "p_value_mismatches": sum(r["stored_p_value"] != r["replay_p_value"] for r in rs),
            "decision_mismatches": sum(r["stored_suspicious"] != r["replay_suspicious"] for r in rs),
            # Compare integer counts of flagged windows: comparing percentages as floats fails on
            # rounding noise (0.14 * 100 = 14.000000000000002 but 100 * 7 / 50 = 14.0).
            "stored_flagged": meta["metrics_by_split"][split]["suspicious"],
            "replay_flagged": sum(r["replay_suspicious"] for r in rs),
            "stored_rate_pct": meta["metrics_by_split"][split]["detection_rate"] * 100.0,
            "replay_rate_pct": 100.0 * sum(r["replay_suspicious"] for r in rs) / len(rs),
        }
    result = {
        "windows_compared": len(rows),
        "stored_windows_not_replayed": len(stored),
        "stored_threshold": meta["threshold"], "replay_threshold": got["threshold"],
        "threshold_abs_diff": abs(meta["threshold"] - got["threshold"]),
        "stored_median_bandwidth": meta["median_bandwidth"], "replay_median_bandwidth": got["median_bandwidth"],
        "splits": splits,
    }
    result["max_abs_diff"] = max(s["max_abs_diff"] for s in splits.values())
    result["decisions_identical"] = all(s["decision_mismatches"] == 0 for s in splits.values())
    result["rates_identical"] = all(s["stored_flagged"] == s["replay_flagged"] for s in splits.values())
    result["passed"] = (result["max_abs_diff"] <= SCORE_TOL and result["threshold_abs_diff"] <= SCORE_TOL
                        and result["decisions_identical"] and result["rates_identical"]
                        and result["stored_windows_not_replayed"] == 0)
    return result, rows


def verify(dataset: str, seed: int, bs: int, out_dir: Path, replay_dir: Path) -> dict:
    run = f"{dataset}_seed{seed}_bs{bs}"
    run_dir = RUNS / run
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    normal, attacker = load_texts(dataset)
    if (len(normal), len(attacker)) != (meta["normal_queries"], meta["attacker_queries"]):
        raise ValueError(f"{run}: query counts differ from metadata.json")
    rep = replay(len(normal), len(attacker), seed, bs)
    np.savez_compressed(replay_dir / f"{run}.npz", **rep)
    t_replay = time.perf_counter() - t0
    emb, key = load_embeddings(rep, normal, attacker)
    got = recompute(rep, emb, meta)
    result, rows = compare(run_dir, meta, got)
    result.update({"run": run, "dataset": dataset, "seed": seed, "batch_size": bs,
                   "embedding_cache_file": f"data/cache/e1/mmd/{key}.npy", "device": DEVICE,
                   "dtype": meta["mmd_dtype"], "paper_run_device": meta["mmd_device"],
                   "replay_seconds": round(t_replay, 1),
                   "total_seconds": round(time.perf_counter() - t0, 1)})
    (out_dir / f"{run}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / f"{run}_windows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def write_summary(out_dir: Path) -> None:
    rows = []
    for path in sorted(out_dir.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows.append({k: r[k] for k in ("dataset", "seed", "batch_size", "windows_compared", "max_abs_diff",
                                       "threshold_abs_diff", "decisions_identical", "rates_identical",
                                       "passed", "total_seconds")})
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    global DEVICE
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[], help="dataset:seed pairs")
    p.add_argument("--all", action="store_true", help="every MMD run with batch_scores.csv at --batch-size")
    p.add_argument("--batch-size", type=int, default=1500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=RES / "verify")
    p.add_argument("--replay-dir", type=Path, default=RES / "replay")
    args = p.parse_args()
    DEVICE = args.device
    targets = [(d, int(s)) for d, s in (r.rsplit(":", 1) for r in args.runs)]
    if args.all:
        for run_dir in sorted(RUNS.glob(f"*_bs{args.batch_size}")):
            if (run_dir / "batch_scores.csv").exists():
                meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
                targets.append((meta["dataset"], int(meta["seed"])))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.replay_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for dataset, seed in targets:
        r = verify(dataset, seed, args.batch_size, out_dir, args.replay_dir)
        ok = ok and r["passed"]
        print(f"{r['run']:<40} windows {r['windows_compared']}  max|diff| {r['max_abs_diff']:.3e}  "
              f"thr diff {r['threshold_abs_diff']:.3e}  decisions identical {r['decisions_identical']}  "
              f"{'PASS' if r['passed'] else 'FAIL'}  ({r['total_seconds']} s)", flush=True)
    write_summary(out_dir)
    return 0 if ok else 1


DEVICE = "cuda"

if __name__ == "__main__":
    sys.exit(main())

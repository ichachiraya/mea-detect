"""E1b stage 1b: negative controls for the replay verifier (model_leeching, seed 42, bs 1500).

The stage 1 check gave diff 0 everywhere. These controls show the check CAN fail: we feed
verify.py's own recompute()/compare() a deliberately wrong replay and expect large diffs.

  Control A - wrong seed: replay with seed 43, compare with the stored seed-42 run.
  Control B - skip one draw: correct replay, but without the rng.permutation call of mixed
              windows. Everything drawn before the first mixed window (held-out benign and pure
              attacker windows) must still match exactly; all mixed splits must differ.
  Default check - run verify.py unchanged on the same run; it must still give diff 0.

Control replays are written to a temporary folder, read back from it, and deleted.
e1b/results/replay/ is never written. Results go to e1b/results/negative_controls/.
Usage (repo root): python experiments/e1_window_size/e1b/negative_controls.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_copy import cache_key  # noqa: E402
from replay import replay  # noqa: E402
from verify import (CACHE, E1B, RES, EMBEDDING_MODEL, NORMALIZE, PREFIX, RUNS, SCORE_TOL,  # noqa: E402
                    compare, load_embeddings, load_texts, recompute)

DATASET, SEED, BS, WRONG_SEED = "model_leeching", 42, 1500, 43
RUN = f"{DATASET}_seed{SEED}_bs{BS}"
OUT = RES / "negative_controls"
MIXED = ["mixed_0.05", "mixed_0.1", "mixed_0.25", "mixed_0.5"]


def embeddings_for(rep: dict, ref_rep: dict, ref_emb: np.ndarray) -> np.ndarray:
    """Embedding rows in rep's shuffled order, taken from the correct run's cached embeddings.

    An embedding belongs to a query, not to a position, so we look up each query's row in the
    correct (seed 42) order. Only the control's own indices then decide which rows are scored.
    """
    n_normal = len(ref_rep["normal_order"])
    pos_normal = np.empty(n_normal, dtype=np.int64)
    pos_normal[ref_rep["normal_order"]] = np.arange(n_normal)
    pos_att = np.empty(len(ref_rep["attacker_order"]), dtype=np.int64)
    pos_att[ref_rep["attacker_order"]] = np.arange(len(pos_att))
    rows = np.concatenate([pos_normal[rep["normal_order"]], n_normal + pos_att[rep["attacker_order"]]])
    return ref_emb[rows]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_control(name: str, rep: dict, normal: list[str], attacker: list[str], ref_rep: dict,
                ref_emb: np.ndarray, meta: dict, tmp: Path) -> dict:
    t0 = time.perf_counter()
    path = tmp / f"control_{name}_{RUN}.npz"
    np.savez_compressed(path, **rep)
    with np.load(path) as f:  # score what was written to the temp folder
        rep = {k: f[k] for k in f.files}
    texts = [normal[i] for i in rep["normal_order"]] + [attacker[i] for i in rep["attacker_order"]]
    own_cache = (CACHE / f"{cache_key(texts, EMBEDDING_MODEL, PREFIX, NORMALIZE)}.npy").exists()
    got = recompute(rep, embeddings_for(rep, ref_rep, ref_emb), meta)
    result, rows = compare(RUNS / RUN, meta, got)
    result.update({"control": name, "run": RUN, "replay_seed": int(rep["sizes"][5]),
                   "own_embedding_cache_file_exists": own_cache, "temp_replay_file": str(path),
                   "seconds": round(time.perf_counter() - t0, 1)})
    with (OUT / f"control_{name}_windows.csv").open("w", newline="", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        f.writelines(",".join(str(v) for v in r.values()) + "\n" for r in rows)
    return result


def judge_a(r: dict) -> bool:
    """Expected: large diffs in every split."""
    return all(s["max_abs_diff"] > SCORE_TOL for s in r["splits"].values())


def judge_b(r: dict) -> bool:
    """Expected: held-out benign and attacker diff exactly 0, every mixed split diff > tolerance."""
    s = r["splits"]
    return (s["heldout_benign"]["max_abs_diff"] == 0.0 and s["attacker"]["max_abs_diff"] == 0.0
            and all(s[m]["max_abs_diff"] > SCORE_TOL for m in MIXED))


def default_check(tmp: Path) -> dict:
    """Run verify.py unchanged (default code path) with its outputs redirected away from stage 1."""
    t0 = time.perf_counter()
    out_dir = OUT / "default_check"
    cmd = [sys.executable, str(E1B / "verify.py"), "--runs", f"{DATASET}:{SEED}",
           "--out-dir", str(out_dir), "--replay-dir", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    (OUT / "default_check_stdout.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    result = json.loads((out_dir / f"{RUN}.json").read_text(encoding="utf-8"))
    with np.load(tmp / f"{RUN}.npz") as new, np.load(RES / "replay" / f"{RUN}.npz") as old:
        same = set(new.files) == set(old.files) and all(np.array_equal(new[k], old[k]) for k in new.files)
    return {"exit_code": proc.returncode, "passed": result["passed"], "max_abs_diff": result["max_abs_diff"],
            "threshold_abs_diff": result["threshold_abs_diff"], "decisions_identical": result["decisions_identical"],
            "replay_identical_to_stage1_file": same, "seconds": round(time.perf_counter() - t0, 1),
            "command": " ".join(["python", "experiments/e1_window_size/e1b/verify.py", "--runs", f"{DATASET}:{SEED}",
                                 "--out-dir", "experiments/e1_window_size/e1b/results/negative_controls/default_check",
                                 "--replay-dir", "<temp folder>"])}


def main() -> None:
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    stage1_file = RES / "replay" / f"{RUN}.npz"
    before = {"sha256": sha256(stage1_file), "mtime_ns": stage1_file.stat().st_mtime_ns}

    meta = json.loads((RUNS / RUN / "metadata.json").read_text(encoding="utf-8"))
    normal, attacker = load_texts(DATASET)
    ref_rep = replay(len(normal), len(attacker), SEED, BS)
    ref_emb, _ = load_embeddings(ref_rep, normal, attacker)

    with tempfile.TemporaryDirectory(prefix="e1b_negctl_") as tmp_name:
        tmp = Path(tmp_name)
        a = run_control("A_wrong_seed", replay(len(normal), len(attacker), WRONG_SEED, BS),
                        normal, attacker, ref_rep, ref_emb, meta, tmp)
        a["matches_expected"] = judge_a(a)
        b = run_control("B_skip_mixed_permutation",
                        replay(len(normal), len(attacker), SEED, BS, skip_mixed_permutation=True),
                        normal, attacker, ref_rep, ref_emb, meta, tmp)
        b["matches_expected"] = judge_b(b)
        d = default_check(tmp)
        tmp_files = sorted(p.name for p in tmp.iterdir())
    after = {"sha256": sha256(stage1_file), "mtime_ns": stage1_file.stat().st_mtime_ns}

    for r in (a, b):
        (OUT / f"control_{r['control']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    summary = {"default_check": d, "temp_folder": tmp_name, "temp_files_written": tmp_files,
               "temp_folder_exists_after": Path(tmp_name).exists(),
               "stage1_replay_file": f"experiments/e1_window_size/e1b/results/replay/{RUN}.npz",
               "stage1_replay_file_before": before, "stage1_replay_file_after": after,
               "total_seconds": round(time.perf_counter() - t_start, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for r in (a, b):
        print(f"control {r['control']:<28} matches expected: {r['matches_expected']}")
        for s, v in r["splits"].items():
            print(f"  {s:<15} windows {v['windows']}  max|diff| {v['max_abs_diff']:.3e}  "
                  f"mean|diff| {v['mean_abs_diff']:.3e}  decision mismatches {v['decision_mismatches']}")
    print(f"default verify: passed {d['passed']}  max|diff| {d['max_abs_diff']:.3e}  "
          f"replay identical to stage 1 file {d['replay_identical_to_stage1_file']}")
    print(f"temp folder deleted: {not summary['temp_folder_exists_after']}  "
          f"stage 1 replay file unchanged: {before == after}")


if __name__ == "__main__":
    main()

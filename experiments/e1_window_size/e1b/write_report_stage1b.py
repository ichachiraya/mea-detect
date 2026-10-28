"""Write the E1b stage 1b (negative controls) report from e1b/results/negative_controls/*.

Line numbers in the code-evidence section are found by searching verify.py, so they stay
correct if the file changes. Every number comes from the JSON/text files of the run.
Usage (repo root): python experiments/e1_window_size/e1b/write_report_stage1b.py --machine owner-rtx5060
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

from write_report import E1, E1B, RES, ROOT, fmt, md_table, stamp

OUT = RES / "negative_controls"
VERIFY_PY = E1B / "verify.py"

# (label, exact text of the line in verify.py) for the code-evidence table.
EVIDENCE = [
    ("a. embeddings: cache file name from the replayed text order",
     'path = CACHE / f"{key}.npy"'),
    ("a. embeddings loaded from data/cache/e1/mmd/<key>.npy", "return np.load(path), key"),
    ("a. embeddings moved to the GPU", "emb_t = torch.as_tensor(emb, dtype=dtype, device=DEVICE)"),
    ("b. helper that selects rows by replayed indices", "return z[torch.as_tensor(idx, dtype=torch.long, device=z.device)]"),
    ("b+c. null windows selected by replayed indices, MMD computed",
     'null_scores = np.array([mmd2_unbiased(rows(z_b, d[0]), rows(z_b, d[1]), sigmas) for d in rep["null"]],'),
    ("b. window rows selected by replayed indices",
     "batch = rows(z_stream, win[batch_id] + src[batch_id].astype(np.int64) * n_heldout)"),
    ("b+c. reference rows selected by replayed indices, MMD computed and averaged",
     "score = float(np.mean([mmd2_unbiased(rows(z_b, r), batch, sigmas) for r in refs[batch_id]]))"),
    ("c. recomputed threshold from recomputed null scores",
     'threshold = float(np.percentile(null_scores, meta["threshold_percentile"]))'),
    ("d. stored scores read from batch_scores.csv", 'with (run_dir / "batch_scores.csv").open(newline="", encoding="utf-8") as f:'),
    ("d. stored row parsed", "stored = {(r[\"split\"], int(r[\"batch_id\"])): r for r in csv.DictReader(f)}"),
    ("d vs c. stored and recomputed score compared", 'abs_diff": abs(float(s["score"]) - w["score"]),'),
]


def line_of(lines: list[str], text: str) -> int:
    hits = [i + 1 for i, line in enumerate(lines) if text in line]
    if len(hits) != 1:
        raise SystemExit(f"evidence text found {len(hits)} times in verify.py: {text}")
    return hits[0]


def evidence_section() -> str:
    lines = VERIFY_PY.read_text(encoding="utf-8").splitlines()
    rows = [[label, f"`experiments/e1_window_size/e1b/verify.py:{line_of(lines, text)}`",
             "`" + lines[line_of(lines, text) - 1].strip().replace("|", "\\|") + "`"] for label, text in EVIDENCE]
    rec = line_of(lines, "def recompute(")
    cmp_ = line_of(lines, "def compare(")
    body = "\n".join(lines[rec - 1:cmp_ - 1])
    reads_csv = "batch_scores" in body
    uses_stored = re.findall(r'meta\["(\w+)"\]', body)
    out = md_table(["Item", "Where", "Line"], rows)
    out += (f"\n\n`recompute()` (lines {rec}-{cmp_ - 1}) mentions `batch_scores`: "
            f"**{'yes' if reads_csv else 'no'}**. The only `metadata.json` fields it reads are: "
            f"{', '.join(f'`{k}`' for k in sorted(set(uses_stored)))} (settings, not results; the stored "
            "threshold and bandwidth are not used). Its inputs are the replayed indices and the cached "
            "embeddings. `batch_scores.csv` is opened only in `compare()`, after `recompute()` has returned. "
            "So (c) and (d) come from different sources: (c) from `data/cache/e1/mmd/*.npy` plus replayed "
            "indices, (d) from the paper run's `batch_scores.csv`.")
    return out


def split_table(r: dict) -> str:
    rows = [[s, v["windows"], fmt(v["max_abs_diff"]), fmt(v["mean_abs_diff"]), v["decision_mismatches"],
             v["p_value_mismatches"]] for s, v in r["splits"].items()]
    return md_table(["Split", "Windows compared", "Max abs diff", "Mean abs diff", "Different decisions",
                     "Different p-values"], rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--machine", required=True)
    args = p.parse_args()
    a = json.loads((OUT / "control_A_wrong_seed.json").read_text(encoding="utf-8"))
    b = json.loads((OUT / "control_B_skip_mixed_permutation.json").read_text(encoding="utf-8"))
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    d = s["default_check"]
    stdout = (OUT / "run_stdout.txt").read_text(encoding="utf-8").strip()
    real = re.search(r"real\s+(\S+)", stdout)
    yes = lambda x: "yes" if x else "no"  # noqa: E731

    thr_rows = [[c["control"], c["stored_threshold"], c["replay_threshold"], fmt(c["threshold_abs_diff"])]
                for c in (a, b)]
    checks = [
        ["Control A: max abs diff > 1e-5 in every split", "yes",
         yes(all(v["max_abs_diff"] > 1e-5 for v in a["splits"].values())), "PASS" if a["matches_expected"] else "FAIL"],
        ["Control B: heldout_benign max abs diff = 0", "0", fmt(b["splits"]["heldout_benign"]["max_abs_diff"]),
         "PASS" if b["splits"]["heldout_benign"]["max_abs_diff"] == 0 else "FAIL"],
        ["Control B: attacker max abs diff = 0", "0", fmt(b["splits"]["attacker"]["max_abs_diff"]),
         "PASS" if b["splits"]["attacker"]["max_abs_diff"] == 0 else "FAIL"],
        ["Control B: every mixed split max abs diff > 1e-5", "yes",
         yes(all(b["splits"][m]["max_abs_diff"] > 1e-5 for m in b["splits"] if m.startswith("mixed_"))),
         "PASS" if b["matches_expected"] else "FAIL"],
        ["Default verify.py: passed", "yes", yes(d["passed"]), "PASS" if d["passed"] else "FAIL"],
        ["Default verify.py: max abs diff", "0", fmt(d["max_abs_diff"]), "PASS" if d["max_abs_diff"] == 0 else "FAIL"],
        ["Default replay identical to stage 1 `e1b/results/replay` file", "yes", yes(d["replay_identical_to_stage1_file"]),
         "PASS" if d["replay_identical_to_stage1_file"] else "FAIL"],
        ["Stage 1 replay file unchanged (sha256 and mtime)", "yes",
         yes(s["stage1_replay_file_before"] == s["stage1_replay_file_after"]),
         "PASS" if s["stage1_replay_file_before"] == s["stage1_replay_file_after"] else "FAIL"],
        ["Temp folder deleted", "yes", yes(not s["temp_folder_exists_after"]),
         "PASS" if not s["temp_folder_exists_after"] else "FAIL"],
    ]

    report = f"""# E1b stage 1b: negative controls for the replay verifier

## Run stamp

{stamp(args.machine)}

Seed of the stored run: 42 (control A replays seed {a['replay_seed']}). Batch size: 1500.

## Goal

E1b stage 1b: show that `e1b/verify.py` detects a wrong replay, i.e. that stage 1's diff of 0
comes from recomputation and not from comparing stored values with stored values.

## Exact commands run

From the repo root, in Git Bash:

```
.venv/Scripts/python.exe experiments/e1_window_size/e1b/negative_controls.py
.venv/Scripts/python.exe experiments/e1_window_size/e1b/write_report_stage1b.py --machine {args.machine}
```

`negative_controls.py` itself runs the default check as a subprocess:
`{d['command']}`

## Config

| Field | Value |
|---|---|
| Stored run | `experiments/e1_window_size/results/outputs/mmd/{a['run']}/` |
| Method | MMD, recomputed with `e1b/mmd_copy.py` |
| Batch size | 1500 |
| Attacker fractions | 0.05, 0.1, 0.25, 0.5 (mixed), 1.0 (pure attacker) |
| Control A | `replay(..., seed={a['replay_seed']})`, compared with the seed-42 run |
| Control B | `replay(..., seed=42, skip_mixed_permutation=True)` |
| Pass tolerance | 1e-5 (verify.py `SCORE_TOL`) |

## 1. Code evidence

{evidence_section()}

## Results

Terminal output (`experiments/e1_window_size/e1b/results/negative_controls/run_stdout.txt`):

```
{stdout}
```

### Control A: wrong seed ({a['replay_seed']} instead of 42)

Source: `e1b/results/negative_controls/control_A_wrong_seed.json`.

{split_table(a)}

Matches the expected pattern (large diffs in every split): **{yes(a['matches_expected'])}**.

### Control B: correct replay without the mixed-window `rng.permutation`

Source: `e1b/results/negative_controls/control_B_skip_mixed_permutation.json`.

{split_table(b)}

Matches the expected pattern (heldout_benign and attacker diff 0, all mixed splits differ):
**{yes(b['matches_expected'])}**.

### Thresholds

{md_table(["Control", "Stored threshold", "Recomputed threshold", "Abs diff"], thr_rows)}

### 4. Default verify after the controls

Source: `e1b/results/negative_controls/default_check/{a['run']}.json` and `default_check_stdout.txt`.

{md_table(["Field", "Value"], [["Exit code", d["exit_code"]], ["Passed", yes(d["passed"])],
                               ["Max abs diff", fmt(d["max_abs_diff"])],
                               ["Threshold abs diff", fmt(d["threshold_abs_diff"])],
                               ["Decisions identical", yes(d["decisions_identical"])],
                               ["Replayed indices identical to stage 1 file", yes(d["replay_identical_to_stage1_file"])]])}

## Checks

{md_table(["Check", "Expected", "Actual", "Result"], checks)}

## Anomalies and warnings

- Control A needs embeddings in the seed-{a['replay_seed']} order. The embedding cache file for that
  order exists: **{yes(a['own_embedding_cache_file_exists'])}**. The script therefore takes each
  query's embedding from the seed-42 cache file and places it at the query's seed-{a['replay_seed']} position
  (`embeddings_for()` in `negative_controls.py`). Control B uses the same function; its shuffle is
  the seed-42 shuffle, so its rows are unchanged.
- In both controls the number of different decisions is small compared with the score diffs
  (see the tables). No errors or retries.

## Deviations from the plan or from the paper's protocol

- `replay.py` gained a test-only argument `skip_mixed_permutation` (default `False`).
- `verify.py` gained `--out-dir` and `--replay-dir` (defaults unchanged: `e1b/results/verify`,
  `e1b/results/replay`). The default check used them so that it wrote to a temp folder and to
  `e1b/results/negative_controls/default_check/`, not over the stage 1 files. The scoring code path is the
  default one.

## Output files

{md_table(["Path", "What"], [
    ["experiments/e1_window_size/e1b/negative_controls.py", "control runner (code)"],
    ["experiments/e1_window_size/e1b/write_report_stage1b.py", "this report's generator (code)"],
    ["experiments/e1_window_size/e1b/replay.py", "modified: test-only flag"],
    ["experiments/e1_window_size/e1b/verify.py", "modified: --out-dir, --replay-dir"],
    ["experiments/e1_window_size/e1b/results/negative_controls/control_A_wrong_seed.json", "control A results"],
    ["experiments/e1_window_size/e1b/results/negative_controls/control_A_wrong_seed_windows.csv", "control A per window"],
    ["experiments/e1_window_size/e1b/results/negative_controls/control_B_skip_mixed_permutation.json", "control B results"],
    ["experiments/e1_window_size/e1b/results/negative_controls/control_B_skip_mixed_permutation_windows.csv", "control B per window"],
    ["experiments/e1_window_size/e1b/results/negative_controls/default_check/", "default verify outputs (json, windows csv, summary.csv)"],
    ["experiments/e1_window_size/e1b/results/negative_controls/default_check_stdout.txt", "default verify terminal output"],
    ["experiments/e1_window_size/e1b/results/negative_controls/summary.json", "default check, temp folder, file hashes, timing"],
    ["experiments/e1_window_size/e1b/results/negative_controls/run_stdout.txt", "terminal output of the run"],
    [f"{s['temp_folder']} ({', '.join(s['temp_files_written'])})", "temporary replay files, deleted"],
])}

## Runtime

{md_table(["Stage", "Wall clock (s)"], [["Control A", a["seconds"]], ["Control B", b["seconds"]],
                                         ["Default verify (subprocess)", d["seconds"]],
                                         ["Whole script (incl. loading data)", s["total_seconds"]],
                                         ["Whole script, `time` real", real.group(1) if real else "N/A"]])}

## Notes for review

- Both controls change the scores by more than the tolerance in every split they should, but
  flip few flagged/not-flagged decisions on this dataset. Whether the decision count alone would
  have caught a wrong replay is therefore not shown by this run; the score diff is the check
  that does.
- Control A's recomputed threshold differs from the stored one by {fmt(a['threshold_abs_diff'])},
  which is {'within' if a['threshold_abs_diff'] <= 1e-5 else 'outside'} the 1e-5 absolute tolerance
  used for "threshold matches" in stage 1, while the stored threshold itself is
  {a['stored_threshold']}. The stage 1 runs all had a threshold diff of exactly 0, but a relative
  or exact threshold check would be stricter than the absolute 1e-5.
"""
    path = E1 / "reports" / f"{dt.date.today().isoformat()}_e1b_stage1b_negative_controls.md"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.write_text(report, encoding="utf-8", newline="\n")
    print(path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()

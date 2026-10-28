"""E1b stage 1: replay the numpy RNG of the paper's MMD detector to recover every window.

The paper's MMD script (third_party/mmd-llm-mea-detection/MMD_detection/mmd_detector_gpu.py)
draws all its windows from ONE generator, rng = np.random.default_rng(seed) (line 553).
It does not save which queries went into each window. But every draw only depends on
pool SIZES (never on the query texts or the embeddings), so if we create the same generator
and make the same calls in the same order with the same sizes, we get the same indices.

Torch is never used here: the paper only uses torch for arithmetic, never for random draws.

Index conventions in the output (all int32):
  normal_order[p]   = row of normal/queries.jsonl (after empty rows are skipped) at shuffled
                      position p. Positions [0, n_pool) are the reference pool, positions
                      [n_pool, n_normal) are the held-out benign stream.
  attacker_order[p] = row of attacker/queries.jsonl at shuffled position p.
  Pool indices (bandwidth, null, refs) are positions in the reference pool.
  Window indices are positions in their source stream: held-out benign (window_source 0) or
  attacker (window_source 1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Defaults of run_mmd_detection_gpu.sh, as called by run_new_main_experiment.sh (see the report).
NORMAL_TRAIN_RATIO = 0.8
BANDWIDTH_SAMPLE_SIZE = 2000
NULL_SAMPLES = 1000
REFERENCE_REPEATS = 20
EVAL_BATCHES = 50  # BENIGN_EVAL_BATCHES = ATTACKER_EVAL_BATCHES = 50 -> random windows
MIXED_RATIOS = (0.05, 0.1, 0.25, 0.5)
MIXED_BATCHES_PER_RATIO = 50


def read_jsonl_queries(path: Path, text_field: str = "query") -> list[str]:
    """Same filtering as mmd_detector_gpu.py:38-57: skip blank lines and rows whose
    text field is missing/empty, strip whitespace. The row order defines our indices."""
    queries: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get(text_field)
            if isinstance(text, str) and text.strip():
                queries.append(text.strip())
    return queries


def _sample(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    """sample_batch(), mmd_detector_gpu.py:199-204: with replacement only if the pool is too small."""
    return rng.choice(n, size=size, replace=n < size)


@dataclass
class SplitWindows:
    """All windows of one split: indices into their source stream and 20 reference draws each."""
    name: str
    window: list[np.ndarray] = field(default_factory=list)         # each (bs,)
    window_source: list[np.ndarray] = field(default_factory=list)  # 0 = held-out benign, 1 = attacker
    refs: list[np.ndarray] = field(default_factory=list)           # each (20, bs), pool positions


def _draw_refs(rng: np.random.Generator, n_pool: int, size: int) -> np.ndarray:
    """score_batch(), mmd_detector_gpu.py:248-249: 20 reference windows of the same size."""
    return np.stack([_sample(rng, n_pool, size) for _ in range(REFERENCE_REPEATS)])


def replay(n_normal: int, n_attacker: int, seed: int, batch_size: int,
           skip_mixed_permutation: bool = False) -> dict[str, np.ndarray]:
    """Make the same RNG calls, in the same order, as mmd_detector_gpu.py main() (lines 552-708).

    skip_mixed_permutation is for the negative control only (e1b/negative_controls.py): it leaves
    out the rng.permutation call of mixed windows, so the replay is deliberately WRONG from the
    first mixed window on. Never set it for real runs.
    """
    rng = np.random.default_rng(seed)  # line 553

    # Lines 587-588: shuffle the two query lists. We shuffle Python lists of row numbers,
    # which takes the same code path in numpy as shuffling the list of strings.
    normal_order = list(range(n_normal))
    attacker_order = list(range(n_attacker))
    rng.shuffle(normal_order)
    rng.shuffle(attacker_order)

    n_pool = int(n_normal * NORMAL_TRAIN_RATIO)  # line 590
    n_heldout = n_normal - n_pool

    # median_bandwidth(), line 165.
    bandwidth_idx = rng.choice(n_pool, size=min(BANDWIDTH_SAMPLE_SIZE, n_pool), replace=False)

    # build_null_distribution(), lines 215-224: two windows per null draw.
    null = np.empty((NULL_SAMPLES, 2, batch_size), dtype=np.int64)
    can_disjoint = n_pool >= 2 * batch_size
    for i in range(NULL_SAMPLES):
        if can_disjoint:
            idx = rng.choice(n_pool, size=2 * batch_size, replace=False)
            null[i, 0], null[i, 1] = idx[:batch_size], idx[batch_size:]
        else:
            null[i, 0] = _sample(rng, n_pool, batch_size)
            null[i, 1] = _sample(rng, n_pool, batch_size)

    splits: list[SplitWindows] = []
    # evaluate_random_stream(), lines 304-308: held-out benign first (line 631), then attacker (663).
    for name, n_stream, source in (("heldout_benign", n_heldout, 0), ("attacker", n_attacker, 1)):
        s = SplitWindows(name)
        for _ in range(EVAL_BATCHES):
            s.window.append(_sample(rng, n_stream, batch_size))
            s.window_source.append(np.full(batch_size, source))
            s.refs.append(_draw_refs(rng, n_pool, batch_size))
        splits.append(s)

    # evaluate_mixed_stream(), lines 339-351.
    for ratio in MIXED_RATIOS:
        attacker_count = int(round(batch_size * ratio))
        attacker_count = min(max(attacker_count, 1), batch_size - 1)
        benign_count = batch_size - attacker_count
        s = SplitWindows(f"mixed_{ratio:g}")
        for _ in range(MIXED_BATCHES_PER_RATIO):
            benign_part = _sample(rng, n_heldout, benign_count)       # line 345
            attacker_part = _sample(rng, n_attacker, attacker_count)  # line 346
            if skip_mixed_permutation:
                perm = np.arange(batch_size)  # negative control: no RNG call, order unchanged
            else:
                perm = rng.permutation(batch_size)                    # line 348
            # Line 347-349: concatenate benign then attacker, then reorder by perm.
            s.window.append(np.concatenate([benign_part, attacker_part])[perm])
            s.window_source.append(np.concatenate([np.zeros(benign_count), np.ones(attacker_count)])[perm])
            s.refs.append(_draw_refs(rng, n_pool, batch_size))
        splits.append(s)

    out = {
        "normal_order": np.asarray(normal_order),
        "attacker_order": np.asarray(attacker_order),
        "sizes": np.asarray([n_normal, n_attacker, n_pool, n_heldout, batch_size, seed]),
        "bandwidth_idx": bandwidth_idx,
        "null": null,
    }
    for s in splits:
        out[f"{s.name}__window"] = np.stack(s.window)
        out[f"{s.name}__window_source"] = np.stack(s.window_source).astype(np.int8)
        out[f"{s.name}__refs"] = np.stack(s.refs)
    return {k: (v if v.dtype == np.int8 else v.astype(np.int32)) for k, v in out.items()}


SPLIT_NAMES = ["heldout_benign", "attacker"] + [f"mixed_{r:g}" for r in MIXED_RATIOS]

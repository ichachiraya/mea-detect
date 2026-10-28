"""E1b stage 2: the paper's MMD scoring loop with a swappable per-query feature and statistic.

Same draws as the paper (the verified replay: 1000 null pairs, 20 references per window), same
score (mean over the 20 references), same threshold (95th percentile of the null scores),
same flag rule (score > threshold). Only two things can change:
  feature   - one row per query, in the paper's embedding-row order (pool, held-out, attacker):
              the cached embeddings (harness check) or the query length as a 1-column matrix;
  statistic - "mmd": the paper's multi-kernel unbiased MMD^2 (mmd_copy.py), bandwidth = median
              distance between the SAME replayed bandwidth sample, on this feature;
              "mean_diff": |mean feature of window - mean feature of reference| (1-D only).
With feature = embeddings and statistic = "mmd", this is exactly e1b/verify.py's recompute().
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from mmd_copy import median_bandwidth_from_idx, mmd2_unbiased
from replay import SPLIT_NAMES


def _mean_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    """L2: absolute difference of the two windows' mean lengths."""
    return float(torch.abs(x.mean() - y.mean()).detach().cpu().item())


def score_all(rep: dict, feature: np.ndarray, dtype_name: str, percentile: float,
              statistic: str, device: str) -> dict:
    """Score the null pairs and every window of the replay with one feature and statistic."""
    n_pool, n_heldout = int(rep["sizes"][2]), int(rep["sizes"][3])
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    feat_t = torch.as_tensor(feature, dtype=dtype, device=device)
    z_b = feat_t[:n_pool]          # reference pool
    z_stream = feat_t[n_pool:]     # held-out benign, then attacker

    sigma = None
    if statistic == "mmd":
        sigma = median_bandwidth_from_idx(z_b, rep["bandwidth_idx"])
        sigmas = [0.5 * sigma, sigma, 2.0 * sigma, 4.0 * sigma]
        stat: Callable[[torch.Tensor, torch.Tensor], float] = lambda x, y: mmd2_unbiased(x, y, sigmas)
    elif statistic == "mean_diff":
        stat = _mean_diff
    else:
        raise ValueError(statistic)

    def rows(z: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        return z[torch.as_tensor(idx, dtype=torch.long, device=z.device)]

    # Argument order as in the paper: null (r1, r2), window score (reference, window).
    null_scores = np.array([stat(rows(z_b, d[0]), rows(z_b, d[1])) for d in rep["null"]], dtype=np.float64)
    threshold = float(np.percentile(null_scores, percentile))

    windows = []
    for split in SPLIT_NAMES:
        win, src, refs = rep[f"{split}__window"], rep[f"{split}__window_source"], rep[f"{split}__refs"]
        for batch_id in range(len(win)):
            batch = rows(z_stream, win[batch_id] + src[batch_id].astype(np.int64) * n_heldout)
            score = float(np.mean([stat(rows(z_b, r), batch) for r in refs[batch_id]]))
            windows.append({"split": split, "batch_id": batch_id, "score": score,
                            "suspicious": score > threshold})
    return {"median_bandwidth": sigma, "threshold": threshold, "windows": windows}

# Copied from LabRAI/mmd-llm-mea-detection, MMD_detection/mmd_detector_gpu.py
# (submodule commit af9420da12a03bf321a2218870a68f7b38f5787c). Only used to recompute the
# paper's MMD scores on replayed windows; the logic is unchanged.
#
# MIT License
#
# Copyright (c) 2026 Shuze Liu, Qianwen Guo, and Yushun Dong
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Paper MMD maths (torch), copied so the recomputation runs the same float operations."""

from __future__ import annotations

import hashlib
from typing import Iterable

import torch


def cache_key(texts: list[str], model_name: str, prefix: str, normalize: bool) -> str:
    """mmd_detector_gpu.py:100-111. Embedding cache file name = hash of the texts in order."""
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\0")
    h.update(prefix.encode("utf-8"))
    h.update(b"\0")
    h.update(str(normalize).encode("ascii"))
    h.update(b"\0")
    for text in texts:
        h.update(text.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """mmd_detector_gpu.py:154-158."""
    x_norm = torch.sum(x * x, dim=1, keepdim=True)
    y_norm = torch.sum(y * y, dim=1, keepdim=True).T
    d2 = x_norm + y_norm - 2.0 * (x @ y.T)
    return torch.clamp(d2, min=0.0)


def median_bandwidth_from_idx(z: torch.Tensor, idx) -> float:
    """mmd_detector_gpu.py:161-173, with the rng.choice (line 165) replaced by replayed idx."""
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=z.device)
    d2 = squared_distances(z[idx_t], z[idx_t])
    tri = torch.triu_indices(len(idx), len(idx), offset=1, device=z.device)
    upper = d2[tri[0], tri[1]]
    positive = upper[upper > 0]
    if positive.numel() == 0:
        return 1.0
    return float(torch.sqrt(torch.median(positive)).detach().cpu().item())


def rbf_kernel_from_d2(d2: torch.Tensor, sigmas: Iterable[float]) -> torch.Tensor:
    """mmd_detector_gpu.py:176-181."""
    kernels = []
    for sigma in sigmas:
        sigma = max(float(sigma), 1e-12)
        kernels.append(torch.exp(-d2 / (2.0 * sigma * sigma)))
    return torch.stack(kernels, dim=0).mean(dim=0)


def mmd2_unbiased(x: torch.Tensor, y: torch.Tensor, sigmas: list[float]) -> float:
    """mmd_detector_gpu.py:184-196."""
    m, n = len(x), len(y)
    k_xx = rbf_kernel_from_d2(squared_distances(x, x), sigmas)
    k_yy = rbf_kernel_from_d2(squared_distances(y, y), sigmas)
    k_xy = rbf_kernel_from_d2(squared_distances(x, y), sigmas)
    xx = (torch.sum(k_xx) - torch.trace(k_xx)) / (m * (m - 1))
    yy = (torch.sum(k_yy) - torch.trace(k_yy)) / (n * (n - 1))
    xy = torch.sum(k_xy) / (m * n)
    return float((xx + yy - 2.0 * xy).detach().cpu().item())

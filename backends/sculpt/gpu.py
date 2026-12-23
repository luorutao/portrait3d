"""Conjugate gradients on the graphics card, with the CPU version as a fallback.

Only a small sparse product is needed, so it is written here instead of installing 1.6 GB of
further CUDA libraries. Double precision throughout, so results match the CPU.
"""

from __future__ import annotations

import os

import numpy as np

try:
    import cupy as cp

    READY = os.environ.get("PORTRAIT3D_GPU", "1") != "0" and cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # no card, no driver or no library: the caller uses the CPU
    READY = False

SOURCE = """
extern "C" __global__ void product(int n, const int* ptr, const int* idx, const double* val,
                                   const double* x, double* y) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    double s = 0;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * x[idx[k]];
    y[i] = s;
  }
}
"""


def solve(A, b, x, tolerance: float, limit: int):
    """Solution of A x = b, or None if it does not converge."""
    n = len(b)
    ptr, idx, val = (
        cp.asarray(A.indptr, np.int32),
        cp.asarray(A.indices, np.int32),
        cp.asarray(A.data),
    )
    kernel = cp.RawKernel(SOURCE, "product")
    out = cp.empty(n)

    def times(v):
        kernel(((n + 127) // 128,), (128,), (np.int32(n), ptr, idx, val, v, out))
        return out

    inverse = cp.asarray(1 / A.diagonal())
    b, x = cp.asarray(b), cp.asarray(x)
    r = b - times(x)
    z = inverse * r
    d, rz = z.copy(), (r * z).sum()
    goal = float(tolerance**2 * (b * inverse * b).sum())
    for k in range(limit):
        if k % 25 == 0 and float(rz) <= goal:  # asking the card every time would be slow
            return cp.asnumpy(x)
        y = times(d)
        step = rz / (d * y).sum()
        x += step * d
        r -= step * y
        z = inverse * r
        new = (r * z).sum()
        d = z + (new / rz) * d
        rz = new
    return None


def spread(values: np.ndarray, link, rounds: int) -> np.ndarray:
    """`rounds` steps of averaging each value with its neighbours."""
    n = len(values)
    ptr, idx = cp.asarray(link.indptr, np.int32), cp.asarray(link.indices, np.int32)
    val = cp.asarray(link.data, np.float64)
    kernel = cp.RawKernel(SOURCE, "product")
    table = values.reshape(n, -1).astype(np.float64)
    result = np.empty_like(table)
    for k in range(table.shape[1]):
        x, y = cp.asarray(np.ascontiguousarray(table[:, k])), cp.empty(n)
        for _ in range(rounds):
            kernel(((n + 127) // 128,), (128,), (np.int32(n), ptr, idx, val, x, y))
            x = 0.5 * x + 0.5 * y
        result[:, k] = cp.asnumpy(x)
    return result.reshape(values.shape)


def quadric(rel_a, rel_b, height, base, rounds: int = 3) -> np.ndarray:
    """Robust fit of z = quadratic(a, b) for many small point sets; returns z at (0, 0)."""
    a, b, c, base = (cp.asarray(x) for x in (rel_a, rel_b, height, base))
    basis = [cp.ones_like(a), a, b, a * a, a * b, b * b]
    weight = base
    for _ in range(rounds):
        m = [[None] * 6 for _ in range(6)]
        rhs = [(weight * u * c).sum(1) for u in basis]
        for i in range(6):
            for j in range(i + 1):
                m[i][j] = (weight * basis[i] * basis[j]).sum(1) + (1e-5 if i == j else 0)
        low = [[None] * 6 for _ in range(6)]  # Cholesky, for all sets at once
        for i in range(6):
            for j in range(i + 1):
                s = m[i][j]
                for k in range(j):
                    s = s - low[i][k] * low[j][k]
                low[i][j] = cp.sqrt(cp.maximum(s, 1e-12)) if i == j else s / low[j][j]
        y, x = [None] * 6, [None] * 6
        for i in range(6):
            y[i] = (rhs[i] - sum(low[i][k] * y[k] for k in range(i))) / low[i][i]
        for i in reversed(range(6)):
            x[i] = (y[i] - sum(low[k][i] * x[k] for k in range(i + 1, 6))) / low[i][i]
        miss = cp.abs(sum(u * v[:, None] for u, v in zip(basis, x, strict=True)) - c)
        middle = cp.sort(miss, 1)[:, miss.shape[1] // 2 - 1 : miss.shape[1] // 2 + 1].mean(1)
        weight = base / (1 + (miss / (2 * (middle[:, None] * 1.5 + 1e-4))) ** 2)
    return cp.asnumpy(x[0])


def distance_to(solid: np.ndarray) -> np.ndarray:
    """Euclidean distance of every cell to the nearest True cell of `solid`, in cells."""
    from cupyx.scipy.ndimage import distance_transform_edt

    result = cp.asnumpy(distance_transform_edt(~cp.asarray(solid), float64_distances=False))
    cp.get_default_memory_pool().free_all_blocks()
    return result

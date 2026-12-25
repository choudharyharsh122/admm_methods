"""Four centroid-distance convolution kernels for the triangular unit-square mesh."""

import math

import numpy as np
from scipy.signal import convolve


def apply_convolution(kernels, values):
    """Apply the four kernels to a (rows, cols, L/U) array, with zero padding.

    K_AB maps source orientation B to target orientation A. scipy.signal
    performs true convolution: input at (row-dy, col-dx) is weighted by
    kernel offset (dy, dx). No periodic wrapping or reflected boundaries.
    """
    result = np.empty_like(values, dtype=float)
    for target, A in enumerate("LU"):
        result[:, :, target] = convolve(
            values[:, :, 0], kernels[f"K_{A}L"], mode="same", method="auto"
        )
        result[:, :, target] += convolve(
            values[:, :, 1], kernels[f"K_{A}U"], mode="same", method="auto"
        )
    return result

def prepare_convolution_filter(mesh_dim: int, rmin: float):
    """Build four physical-distance kernels and boundary-correct row sums.

    Mesh ordering is row-major, L then U per square. In cell units the
    centroids are L=(2/3,1/3), U=(1/3,2/3) in (x,y) coordinates.
    Kernel storage is O(reach**2); row sums use O(mesh_dim**2) memory.
    """
    if mesh_dim < 1 or not np.isfinite(rmin) or rmin <= 0:
        raise ValueError("mesh_dim must be positive and rmin finite and positive")
    reach = min(mesh_dim - 1, math.ceil(rmin * mesh_dim) + 1)
    dy, dx = np.meshgrid(np.arange(-reach, reach + 1),
                         np.arange(-reach, reach + 1), indexing="ij")
    offsets = {"L": (2.0 / 3.0, 1.0 / 3.0),
               "U": (1.0 / 3.0, 2.0 / 3.0)}
    kernels = {}
    for A, (ax, ay) in offsets.items():
        for B, (bx, by) in offsets.items():
            # Target minus source displacement for true convolution.
            distances = np.hypot(dx + ax - bx, dy + ay - by) / mesh_dim
            kernels[f"K_{A}{B}"] = np.maximum(0.0, rmin - distances)
    # Filtering ones yields exactly the truncated weight sum at each edge.
    Hs = apply_convolution(kernels, np.ones((mesh_dim, mesh_dim, 2)))
    return kernels, Hs.ravel()

def apply_sensitivity_filter(kernels, Hs, a, dc, gamma=1e-6):
    """Same normalized sensitivity filter as the sparse implementation."""
    mesh_dim = math.isqrt(a.size // 2)
    weighted = (a * dc).reshape(mesh_dim, mesh_dim, 2)
    num = apply_convolution(kernels, weighted).ravel()
    denom = np.maximum(Hs * np.maximum(gamma, a), 1e-12)
    return num / denom

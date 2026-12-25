"""KD-tree neighborhoods and sparse centroid-distance sensitivity filtering."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


def prepare_filter_from_centroids(centroids: np.ndarray, rmin: float):
    """Build H and Hs using KD-tree neighbors within physical radius rmin."""
    tree = cKDTree(centroids)
    nele = centroids.shape[0]
    rows, cols, vals = [], [], []

    for i, xi in enumerate(centroids):
        neigh = tree.query_ball_point(xi, rmin)
        if i%100==0:
            print("centroid:",xi, "  # of neighbors:", len(neigh), flush=True)
        for j in neigh:
            dist = np.linalg.norm(xi - centroids[j])
            w = max(0.0, rmin - dist)
            if w > 0:
                rows.append(i)
                cols.append(j)
                vals.append(w)

    H = coo_matrix((vals, (rows, cols)), shape=(nele, nele)).tocsr()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs

def build_exact_filter_template(centroids: np.ndarray, rmax: float):
    """Query KD-tree neighbors once for all physical radii rmin <= rmax."""
    tree = cKDTree(centroids)
    nele = centroids.shape[0]
    rows, cols, dists = [], [], []

    for i in range(nele):
        idx = np.asarray(tree.query_ball_point(centroids[i], rmax), dtype=int)
        diff = centroids[idx] - centroids[i]
        dist_i = np.linalg.norm(diff, axis=1)
        mask = dist_i < float(rmax)
        idx = idx[mask]

        rows.extend([i] * idx.size)
        cols.extend(idx.tolist())
        dists.extend(dist_i[mask].tolist())

    return (
        np.asarray(rows, dtype=int),
        np.asarray(cols, dtype=int),
        np.asarray(dists, dtype=float),
        nele,
    )

def prepare_filter_from_template(neighbor_template, rmin: float):
    """Build filter matrix for a specific rmin for a mesh."""
    rows, cols, dists, nele = neighbor_template
    vals = rmin - dists
    mask = vals > 0.0

    H = coo_matrix((vals[mask], (rows[mask], cols[mask])), shape=(nele, nele)).tocsr()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs

def apply_sensitivity_filter(H, Hs, a: np.ndarray, dc: np.ndarray, gamma: float = 1e-6):
    """
    Sensitivity filter:
    dcf_e = [sum_i H_ei * a_i * dc_i] / [Hs_e * max(gamma, a_e)]
    """
    num = H @ (a * dc)
    denom = Hs * np.maximum(gamma, a)
    denom = np.maximum(denom, 1e-12)
    return num / denom

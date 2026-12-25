"""Standalone OC optimization with a configurable sensitivity filter."""

import argparse
import configparser
import math
import time
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

if __package__:
    from . import convolution_filter, kdtree_filter
else:
    import convolution_filter
    import kdtree_filter


def tri3_stiffness(xy: np.ndarray, E: float = 1.0, nu: float = 0.3) -> np.ndarray:
    """P1 triangle plane-stress elasticity stiffness matrix for a CCW triangle."""
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]

    area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if area <= 0:
        raise ValueError("Triangle must be counterclockwise with positive area")

    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=float)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=float)

    B = np.zeros((3, 6), dtype=float)
    B[0, 0::2] = b
    B[1, 1::2] = c
    B[2, 0::2] = c
    B[2, 1::2] = b
    B /= 2.0 * area

    D = (E / (1.0 - nu * nu)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]],
        dtype=float,
    )

    return area * (B.T @ D @ B)

def build_unitsquaremesh_right_tri(n):
    """ build a triangular mesh where : the triangles are generated via right diagonal i.e. (a,b)->(a+h,b+h)"""
    h = 1.0 / n
    nn = n + 1

    nodenrs = np.arange(nn * nn).reshape((nn, nn), order="C")

    coords = np.zeros((nn * nn, 2), dtype=float)
    for j in range(nn):
        for i in range(nn):
            coords[nodenrs[j, i]] = [i * h, j * h]

    tris = []
    tri_type = []
    bottom_edges = []
    right_edges = []

    for j in range(n):
        for i in range(n):
            bl = nodenrs[j, i]
            br = nodenrs[j, i + 1]
            tl = nodenrs[j + 1, i]
            tr = nodenrs[j + 1, i + 1]

            # default "right" diagonal: bl -> tr
            tris.append([bl, br, tr]); tri_type.append(0)
            tris.append([bl, tr, tl]); tri_type.append(1)

            if j == 0:
                bottom_edges.append([bl, br])
            if i == n - 1:
                right_edges.append([br, tr])

    tris = np.asarray(tris, dtype=int)
    tri_type = np.asarray(tri_type, dtype=int)
    bottom_edges = np.asarray(bottom_edges, dtype=int)
    right_edges = np.asarray(right_edges, dtype=int)

    dirichlet_nodes = nodenrs[:, 0]
    return coords, tris, tri_type, bottom_edges, right_edges, dirichlet_nodes

def oc_update(
    a: np.ndarray, volfrac: float, dc: np.ndarray, move: float = 0.2,
    density_min: float = 0.001, bisection_tol: float = 1e-4,
    lambda_max: float = 1e5,
) -> np.ndarray:
    """Optimality criteria update under box and volume constraints."""
    l1, l2 = 0.0, lambda_max
    anew = a.copy()
    while (l2 - l1) > bisection_tol:
        lmid = 0.5 * (l1 + l2)
        if lmid == l1 or lmid == l2:
            break
        ratio = np.maximum(1e-30, -dc / lmid)
        a_candidate = a * np.sqrt(ratio)

        anew = np.maximum(
            density_min,
            np.maximum(a - move, np.minimum(1.0, np.minimum(a + move, a_candidate))),
        )

        if anew.mean() > volfrac:
            l1 = lmid
        else:
            l2 = lmid

    return anew

def build_graph(n_x: int, n_y: int):
    """Graph builder, this is hardcoded for the right triangular mesh and single element
    indexing is linear and 1D and starts bottom left to top right"""
    N = n_x * n_y
    graph = nx.Graph()
    graph.add_nodes_from(range(N))

    for k in range(0, N, 2):
        if k + 1 < N:
            graph.add_edge(k, k + 1)
        if (k + 2) % n_y != 0 and k + 3 < N:
            graph.add_edge(k, k + 3)
        if (k // n_y) != 0:
            nb = k - (n_y - 1)
            if nb >= 0:
                graph.add_edge(k, nb)

    return graph

def build_scale(graph: nx.Graph):
    scale = np.zeros(len(graph.edges()), dtype=float)
    for k, (u, v) in enumerate(graph.edges()):
        scale[k] = math.sqrt(2.0) if abs(int(u) - int(v)) == 1 else 1.0
    return scale

def compute_tv(control: np.ndarray, graph: nx.Graph, scale: np.ndarray) -> float:
    diffs = []
    for (u, v), s in zip(graph.edges(), scale):
        diffs.append(s * abs(control[u] - control[v]))
    return float(sum(diffs))

def solve_state_and_compliance(
    a: np.ndarray,
    coords: np.ndarray,
    tris: np.ndarray,
    tri_type: np.ndarray,
    fixeddofs: np.ndarray,
    iK: np.ndarray,
    jK: np.ndarray,
    F: np.ndarray,
    penal: float,
    eps: float,
    dirichlet_values=None,
):
    """Solve PDE for control a and return (U, compliance)."""
    n = int(round(np.sqrt(a.size / 2)))
    h = 1.0 / n

    KE0 = tri3_stiffness(np.array([[0.0, 0.0], [h, 0.0], [h, h]], dtype=float))
    KE1 = tri3_stiffness(np.array([[0.0, 0.0], [h, h], [0.0, h]], dtype=float))

    nele = tris.shape[0]
    ndof = 2 * coords.shape[0]

    KE_all = np.zeros((nele, 6, 6), dtype=float)
    KE_all[tri_type == 0] = KE0
    KE_all[tri_type == 1] = KE1

    kvec = eps + (1.0 - eps) * a ** penal
    sK = (KE_all.reshape(nele, 36) * kvec[:, None]).ravel()
    K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()

    U = solve_state(K, F, fixeddofs, dirichlet_values)

    compliance = float(F @ U)
    return U, compliance

def discretize_control(a_cont: np.ndarray, volfrac: float) -> np.ndarray:
    """ volume preserving rounding """
    a_disc = np.zeros_like(a_cont)
    k = int(np.floor(volfrac * a_cont.size))
    idx = np.argsort(a_cont)[::-1]
    a_disc[idx[:k]] = 1.0
    return a_disc


def apply_sigmund_filter(
    centroids: np.ndarray,
    mesh_dim: int,
    rmin: float,
    a: np.ndarray,
    dc: np.ndarray,
    gamma: float = 1e-3,
):
    """Apply Sigmund's local weighted sensitivity sum without storing H.

    Assumes the row-major, two-triangles-per-square ordering produced by
    build_unitsquaremesh_right_tri. Distances and rmin use physical units.
    Only one bounded square neighborhood is materialized at a time. Weights
    are recomputed every iteration, as in the original 99-line check routine.
    The density and denominator safeguards match the matrix-based filters.
    """
    if not np.isfinite(rmin) or rmin <= 0:
        raise ValueError("rmin must be finite and positive")
    centroid_grid = centroids.reshape(mesh_dim, mesh_dim, 2, 2)
    weighted_dc = (a * dc).reshape(mesh_dim, mesh_dim, 2)
    dcf = np.empty_like(dc, dtype=float)
    # Cross-orientation centroids differ by up to h/3 within a square.
    reach = min(mesh_dim - 1, math.ceil(rmin * mesh_dim) + 1)
    for e, centroid in enumerate(centroids):
        row, col = divmod(e // 2, mesh_dim)
        ys = slice(max(0, row - reach), min(mesh_dim, row + reach + 1))
        xs = slice(max(0, col - reach), min(mesh_dim, col + reach + 1))
        distances = np.linalg.norm(centroid_grid[ys, xs] - centroid, axis=-1)
        weights = np.maximum(0.0, rmin - distances)
        numerator = np.sum(weights * weighted_dc[ys, xs])
        denominator = max(weights.sum() * max(gamma, a[e]), 1e-12)
        dcf[e] = numerator / denominator
    return dcf


def build_boundary_conditions(coords, mesh_dim, dirichlet_boundaries, bc_values):
    """Return constrained displacement DOFs and their prescribed values."""
    nodenrs = np.arange((mesh_dim + 1)**2).reshape(mesh_dim + 1, mesh_dim + 1)
    boundary_nodes = {
        "north": nodenrs[-1, :],
        "south": nodenrs[0, :],
        "west": nodenrs[:, 0],
        "east": nodenrs[:, -1],
    }
    prescribed = {}
    for boundary in dirichlet_boundaries:
        side, _, component = boundary.partition("_")
        if side not in boundary_nodes or component not in ("x", "y"):
            raise ValueError(f"Expected a displacement component such as west_x, got {boundary}")
        for node in boundary_nodes[side]:
            prescribed[2 * node + int(component == "y")] = bc_values.get(boundary, 0.0)
    fixed = np.asarray(sorted(prescribed), dtype=int)
    # The supports must remove both translations and the in-plane rotation.
    if len(fixed) < 3:
        raise ValueError("Insufficient displacement constraints")
    points = coords[fixed // 2]
    modes = np.column_stack((fixed % 2 == 0, fixed % 2 == 1,
                             np.where(fixed % 2, points[:, 0], -points[:, 1])))
    if np.linalg.matrix_rank(modes) < 3:
        raise ValueError("The chosen supports allow rigid motion")
    return fixed, np.array([prescribed[i] for i in fixed])


def solve_state(K, F, fixeddofs, dirichlet_values=None):
    """Solve elasticity with prescribed displacements."""
    freedofs = np.setdiff1d(np.arange(F.size), fixeddofs)
    U = np.zeros(F.size, dtype=float)
    if dirichlet_values is not None:
        U[fixeddofs] = dirichlet_values
    rhs = F[freedofs] - K[freedofs][:, fixeddofs] @ U[fixeddofs]
    if freedofs.size:
        U[freedofs] = spsolve(K[freedofs][:, freedofs], rhs)
    return U


def run_topology_optimization(
    mesh_dim: int,
    volfrac: float,
    penal: float,
    rmin: float,
    eps: float,
    f0: float,
    tol: float,
    maxiter: int,
    neighbor_template=None,
    filter_method: str = "convolution",
    dirichlet_boundaries=None,
    bc_values=None,
    move: float = 0.2,
    density_min: float = 0.001,
    filter_gamma: float = 1e-3,
    bisection_tol: float = 1e-4,
    lambda_max: float = 1e5,
    timings=None,
):
    """Run the same OC iteration with one of the three sensitivity filters."""
    if filter_method not in ("sigmund", "kdtree", "convolution"):
        raise ValueError("filter_method must be sigmund, kdtree or convolution")
    if not np.isfinite(rmin) or rmin <= 0:
        raise ValueError("rmin must be finite and positive")
    if dirichlet_boundaries is None:
        dirichlet_boundaries = ["west_x", "west_y"]
    if bc_values is None:
        bc_values = {}
    coords, tris, tri_type, _, _, _ = build_unitsquaremesh_right_tri(mesh_dim)
    fixeddofs, dirichlet_values = build_boundary_conditions(
        coords, mesh_dim, dirichlet_boundaries, bc_values
    )
    nele = tris.shape[0]
    ndof = 2 * coords.shape[0]
    h = 1.0 / mesh_dim

    KE0 = tri3_stiffness(np.array([[0.0, 0.0], [h, 0.0], [h, h]], dtype=float))
    KE1 = tri3_stiffness(np.array([[0.0, 0.0], [h, h], [0.0, h]], dtype=float))
    KE_all = np.zeros((nele, 6, 6), dtype=float)
    KE_all[tri_type == 0] = KE0
    KE_all[tri_type == 1] = KE1

    edofs = np.empty((nele, 6), dtype=int)
    edofs[:, 0::2] = 2 * tris
    edofs[:, 1::2] = 2 * tris + 1
    iK = np.repeat(edofs, 6, axis=1).ravel()
    jK = np.tile(edofs, (1, 6)).ravel()

    # Downward point force at the middle node of the right edge.
    F = np.zeros(ndof, dtype=float)
    load_node = (mesh_dim // 2) * (mesh_dim + 1) + mesh_dim
    F[2 * load_node + 1] = -f0

    t_filter_start = time.perf_counter()
    if filter_method == "convolution":
        kernels, Hs = convolution_filter.prepare_convolution_filter(mesh_dim, rmin)
    else:
        centroids = coords[tris].mean(axis=1)
        if filter_method == "kdtree":
            if neighbor_template is None:
                H, Hs = kdtree_filter.prepare_filter_from_centroids(centroids, rmin)
            else:
                H, Hs = kdtree_filter.prepare_filter_from_template(neighbor_template, rmin)
    runtime_filter_setup = time.perf_counter() - t_filter_start
    runtime_filter_iterations = 0.0

    a = np.full(nele, volfrac, dtype=float)
    loop = 0
    change = 1.0
    t_algo_start = time.perf_counter()
    while change > tol and loop < maxiter:
        loop += 1
        a_old = a.copy()
        kvec = eps + (1.0 - eps) * a ** penal
        sK = (KE_all.reshape(nele, 36) * kvec[:, None]).ravel()
        K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        U = solve_state(K, F, fixeddofs, dirichlet_values)

        # For nonzero prescribed displacements, compliance needs an adjoint.
        adjoint = U if not np.any(dirichlet_values) else solve_state(K, F, fixeddofs)
        Ue = U[edofs]
        ce = np.einsum("ei,eij,ej->e", adjoint[edofs], KE_all, Ue)
        dkda = (1.0 - eps) * penal * np.maximum(a, 1e-12) ** (penal - 1)
        dc = -(dkda * ce)

        t_filter_start = time.perf_counter()
        if filter_method == "sigmund":
            dcf = apply_sigmund_filter(centroids, mesh_dim, rmin, a, dc, gamma=filter_gamma)
        elif filter_method == "kdtree":
            dcf = kdtree_filter.apply_sensitivity_filter(H, Hs, a, dc, gamma=filter_gamma)
        else:
            dcf = convolution_filter.apply_sensitivity_filter(
                kernels, Hs, a, dc, gamma=filter_gamma
            )
        runtime_filter_iterations += time.perf_counter() - t_filter_start
        a = oc_update(a, volfrac, dcf, move, density_min, bisection_tol, lambda_max)

        change = float(np.max(np.abs(a - a_old)))
        c = float(F @ U)
        print(
            f"It.: {loop:4d} Obj.: {c:12.6e} Vol.: {a.mean():6.3f} "
            f"ch.: {change:6.3f} rmin={rmin:.6f}"
        )

    runtime_algorithm = time.perf_counter() - t_algo_start - runtime_filter_iterations
    runtime_filter = runtime_filter_setup + runtime_filter_iterations
    if timings is not None:
        timings.update(
            runtime_filter_setup=runtime_filter_setup,
            runtime_filter_iterations=runtime_filter_iterations,
            iterations=loop,
            final_change=change,
            converged=change <= tol,
        )
    return a, coords, tris, tri_type, fixeddofs, iK, jK, F, runtime_filter, runtime_algorithm


def save_result(
    output_path, control_cont, control_disc, state_disc, compliance_disc, tv_disc,
    mesh_dim, r, rmin, runtime_filter, runtime_algorithm, runtime_total,
    runtime_template_prep, runtime_template_filter_algo,
    filter_method="convolution", params=None, timings=None,
):
    """Keep the existing root datasets so the comparison notebooks can read them."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as h5f:
        h5f.attrs["filter_method"] = filter_method
        h5f.attrs["memory_profiling_enabled"] = False
        h5f.attrs["mesh_dim"] = int(mesh_dim)
        h5f.attrs["r"] = float(r)
        h5f.attrs["rmin"] = float(rmin)
        h5f.attrs["runtime_filter"] = float(runtime_filter)
        h5f.attrs["runtime_algorithm"] = float(runtime_algorithm)
        h5f.attrs["runtime_total"] = float(runtime_total)
        h5f.attrs["runtime_template_prep"] = float(runtime_template_prep)
        h5f.attrs["runtime_template_filter_algo"] = float(runtime_template_filter_algo)
        h5f.attrs["runtime_filter_scope"] = "filter setup plus all filter applications"
        h5f.attrs["runtime_algorithm_scope"] = "optimization iterations excluding filter applications"
        if timings is not None:
            for name, value in timings.items():
                h5f.attrs[name] = value
        if params is not None:
            for key in REQUIRED_CONFIG_TYPES:
                h5f.attrs[key.lower()] = getattr(params, key)
            h5f.attrs["dirichlet_boundaries"] = " ".join(params.DIRICHLET_BOUNDARIES)
            for boundary, value in params.BC_VALUES.items():
                h5f.attrs[f"dirichlet_value_{boundary}"] = value
        h5f.create_dataset("control_cont", data=control_cont)
        h5f.create_dataset("control_disc", data=control_disc)
        h5f.create_dataset("state_disc", data=state_disc)
        h5f.create_dataset("compliance_disc", data=np.float64(compliance_disc))
        # Keep the original, unnormalized graph perimeter in tv_disc.
        h5f.create_dataset("tv_disc", data=np.float64(tv_disc))


def result_path(params, r):
    mesh_dim = params.MESH_SIZE
    output_root = Path(params.OUTPUT_ROOT.format(filter_method=params.FILTER_METHOD))
    # Preserve at least two decimals, without merging close sweep radii.
    r_folder = np.format_float_positional(r, unique=True, trim="-")
    if "." not in r_folder:
        r_folder += ".00"
    elif len(r_folder.rsplit(".", 1)[1]) == 1:
        r_folder += "0"
    return output_root / r_folder / f"{mesh_dim}.h5"


def run_trial(params, r=None, output_path=None):
    """Run and save one radius, optionally overriding the value in the config."""
    r = float(params.R if r is None else r)
    if not np.isfinite(r) or r <= 0:
        raise ValueError("r must be finite and positive")
    mesh_dim = params.MESH_SIZE
    rmin = r / mesh_dim
    print(f"\n=== OC | mesh={mesh_dim} | filter={params.FILTER_METHOD} | r={r:g} | rmin={rmin:g} ===")
    t_run_start = time.perf_counter()
    timings = {}
    result = run_topology_optimization(
        mesh_dim=mesh_dim, volfrac=params.VOL_FRAC, penal=params.PENAL,
        rmin=rmin, eps=params.EPS, f0=params.SOURCE_STRENGTH,
        tol=params.CHANGE_TOL, maxiter=params.ITER_MAX,
        filter_method=params.FILTER_METHOD,
        dirichlet_boundaries=params.DIRICHLET_BOUNDARIES,
        bc_values=params.BC_VALUES,
        move=params.MOVE, density_min=params.DENSITY_MIN,
        filter_gamma=params.FILTER_GAMMA, bisection_tol=params.BISECTION_TOL,
        lambda_max=params.LAMBDA_MAX, timings=timings,
    )
    control_cont, coords, tris, tri_type, fixeddofs, iK, jK, F, runtime_filter, runtime_algorithm = result
    _, dirichlet_values = build_boundary_conditions(
        coords, mesh_dim, params.DIRICHLET_BOUNDARIES, params.BC_VALUES
    )
    control_disc = discretize_control(control_cont, params.VOL_FRAC)
    state_disc, compliance_disc = solve_state_and_compliance(
        control_disc, coords, tris, tri_type, fixeddofs, iK, jK, F,
        params.PENAL, params.EPS, dirichlet_values,
    )
    graph = build_graph(mesh_dim, 2 * mesh_dim)
    tv_disc = compute_tv(control_disc, graph, build_scale(graph))
    runtime_total = time.perf_counter() - t_run_start
    runtime_template_filter_algo = runtime_filter + runtime_algorithm
    if output_path is None:
        output_path = result_path(params, r)
    saved_params = argparse.Namespace(**vars(params))
    saved_params.R = r
    save_result(
        output_path, control_cont, control_disc, state_disc, compliance_disc, tv_disc,
        mesh_dim, r, rmin, runtime_filter, runtime_algorithm, runtime_total,
        0.0, runtime_template_filter_algo, filter_method=params.FILTER_METHOD,
        params=saved_params, timings=timings,
    )
    print(
        f"Runtimes: filter={runtime_filter:.3f}s, algorithm={runtime_algorithm:.3f}s, "
        f"total={runtime_total:.3f}s"
    )
    print(f"Saved: {output_path}")
    return output_path


REQUIRED_CONFIG_TYPES = {
    "R": float,
    "FILTER_METHOD": str,
    "MESH_SIZE": int,
    "VOL_FRAC": float,
    "PENAL": float,
    "EPS": float,
    "SOURCE_STRENGTH": float,
    "ITER_MAX": int,
    "CHANGE_TOL": float,
    "MOVE": float,
    "DENSITY_MIN": float,
    "FILTER_GAMMA": float,
    "BISECTION_TOL": float,
    "LAMBDA_MAX": float,
    "OUTPUT_ROOT": str,
}
CONFIG_FILE = Path(__file__).resolve().parents[1] / "oc_config.cfg"


def load_config(config_path=CONFIG_FILE):
    if not Path(config_path).is_file():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    parser.optionxform = str.upper
    parser.read(config_path)
    config = {}
    for section in parser.sections():
        for key, raw_value in parser.items(section):
            if key in REQUIRED_CONFIG_TYPES:
                config[key] = REQUIRED_CONFIG_TYPES[key](raw_value)
    missing = set(REQUIRED_CONFIG_TYPES) - set(config)
    if missing:
        raise ValueError("Missing required OC config keys: " + ", ".join(sorted(missing)))
    bc = parser["BOUNDARY_CONDITIONS"] if parser.has_section("BOUNDARY_CONDITIONS") else {}
    config["DIRICHLET_BOUNDARIES"] = bc.get("DIRICHLET_BOUNDARIES", "west_x west_y").lower().replace(",", " ").split()
    config["BC_VALUES"] = {
        boundary: float(bc.get(f"DIRICHLET_VALUE_{boundary.upper()}", "0.0"))
        for boundary in config["DIRICHLET_BOUNDARIES"]
    }
    return config


def build_parser(description):
    """Shared command-line overrides for the standalone run and radius sweep."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    parser.add_argument("--r", type=float)
    parser.add_argument("--filter-method", choices=("sigmund", "kdtree", "convolution"))
    parser.add_argument("--mesh-dim", "--mesh-size", dest="mesh_dim", type=int)
    parser.add_argument("--volfrac", type=float)
    parser.add_argument("--penal", type=float)
    parser.add_argument("--eps", type=float)
    parser.add_argument("--f0", type=float)
    parser.add_argument("--tol", type=float)
    parser.add_argument("--maxiter", type=int)
    parser.add_argument("--move", type=float)
    parser.add_argument("--density-min", type=float)
    parser.add_argument("--filter-gamma", type=float)
    parser.add_argument("--bisection-tol", type=float)
    parser.add_argument("--lambda-max", type=float)
    parser.add_argument("--output-root", type=str)
    return parser


def params_from_args(args):
    config = load_config(args.config)
    config["OUTPUT_ROOT"] = str(CONFIG_FILE.parent / config["OUTPUT_ROOT"])
    overrides = {
        "r": "R", "filter_method": "FILTER_METHOD", "mesh_dim": "MESH_SIZE",
        "volfrac": "VOL_FRAC", "penal": "PENAL", "eps": "EPS",
        "f0": "SOURCE_STRENGTH", "tol": "CHANGE_TOL", "maxiter": "ITER_MAX",
        "move": "MOVE", "density_min": "DENSITY_MIN", "filter_gamma": "FILTER_GAMMA",
        "bisection_tol": "BISECTION_TOL", "lambda_max": "LAMBDA_MAX",
        "output_root": "OUTPUT_ROOT",
    }
    for name, key in overrides.items():
        value = getattr(args, name, None)
        if value is not None:
            config[key] = value
    config["FILTER_METHOD"] = config["FILTER_METHOD"].strip().lower()
    if config["FILTER_METHOD"] not in ("sigmund", "kdtree", "convolution"):
        raise ValueError("FILTER_METHOD must be sigmund, kdtree or convolution")
    for key, value_type in REQUIRED_CONFIG_TYPES.items():
        if value_type in (int, float) and not np.isfinite(config[key]):
            raise ValueError(f"{key} must be finite")
    for key in ("MESH_SIZE", "PENAL", "ITER_MAX", "CHANGE_TOL", "MOVE",
                "FILTER_GAMMA", "BISECTION_TOL", "LAMBDA_MAX"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config["BISECTION_TOL"] >= config["LAMBDA_MAX"]:
        raise ValueError("BISECTION_TOL must be smaller than LAMBDA_MAX")
    if not 0 < config["EPS"] <= 1:
        raise ValueError("EPS must be in (0, 1]")
    if not 0 < config["DENSITY_MIN"] <= config["VOL_FRAC"] <= 1:
        raise ValueError("Require 0 < DENSITY_MIN <= VOL_FRAC <= 1")
    if not all(
        np.isfinite(value) for value in config["BC_VALUES"].values()
    ):
        raise ValueError("Boundary condition values must be finite")
    return argparse.Namespace(**config)


def main():
    parser = build_parser("Run OC once using oc_config.cfg and optional overrides.")
    args = parser.parse_args()
    params = params_from_args(args)
    run_trial(params)


if __name__ == "__main__":
    main()

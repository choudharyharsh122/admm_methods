from fenics import *
from fenics_adjoint import *
import numpy as np
import configparser
from pathlib import Path
from pyadjoint import set_working_tape
import networkx as nx
import math
import time
import os
import argparse
import h5py
set_log_active(False)                  # globally disable all DOLFIN log_output
set_log_level(LogLevel.ERROR)


def build_graph(n_x: int, n_y: int):
    """Build the same edge graph used by the OC implementation for TV/perimeter."""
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
    """Assign edge weights matching the OC implementation."""
    scale = np.zeros(len(graph.edges()), dtype=float)
    for k, (u, v) in enumerate(graph.edges()):
        scale[k] = math.sqrt(2.0) if abs(int(u) - int(v)) == 1 else 1.0
    return scale


def compute_tv(control: np.ndarray, graph: nx.Graph, scale: np.ndarray) -> float:
    """Compute a graph-based TV/perimeter metric on a discrete control."""
    diffs = []
    for (u, v), s in zip(graph.edges(), scale):
        diffs.append(s * abs(control[u] - control[v]))
    return float(sum(diffs))

import logging

# Suppress logging
logging.getLogger("FFC").setLevel(logging.ERROR)
logging.getLogger("UFL").setLevel(logging.ERROR)

try:
    from pyadjoint import ipopt  # noqa: F401
except ImportError:
    print("""This example depends on IPOPT and Python ipopt bindings. \
  When compiling IPOPT, make sure to link against HSL, as it \
  is a necessity for practical problems.""")
    raise

# turn off redundant output in parallel
parameters["std_out_all_processes"] = False

CONFIG_FILE = Path(__file__).resolve().parents[1] / "fenics_config.cfg"


def load_config(path):
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    with open(path) as config:
        parser.read_file(config)
    problem = parser["problem_config"]
    solver = parser["solver_config"]
    general = parser["general_config"]
    bc = parser["BOUNDARY_CONDITIONS"]
    sides = bc["dirichlet_boundaries"].lower().replace(",", " ").split()
    valid = {side + "_" + axis for side in ("west", "east", "south", "north") for axis in "xy"}
    if not sides or set(sides) - valid:
        raise ValueError("Specify displacement components such as west_x west_y")
    # Constrain both translations and rotation of the beam.
    x_sides = {b[:-2] for b in sides if b.endswith("_x")}
    y_sides = {b[:-2] for b in sides if b.endswith("_y")}
    rotation_fixed = (x_sides & {"west", "east"} or y_sides & {"north", "south"}
                      or len(x_sides) > 1 or len(y_sides) > 1)
    if not x_sides or not y_sides or not rotation_fixed:
        raise ValueError("The chosen supports allow rigid motion")
    return argparse.Namespace(
        alpha=float(problem["alpha"]), mesh_size=int(problem["mesh_size"]),
        source_strength=float(problem["source_strength"]), vol_frac=float(problem["vol_frac"]),
        penal=float(problem["penal"]), eps=float(problem["eps"]), eps_tv=float(problem["eps_tv"]),
        iter_max=int(solver["iter_max"]), acceptable_tol=float(solver["acceptable_tol"]),
        print_level=int(solver["print_level"]), newton_tol=float(solver["newton_tol"]),
        newton_iter_max=int(solver["newton_iter_max"]), seed_init=int(general["seed_init"]),
        output_root=general["output_root"], dirichlet_boundaries=sides,
        bc_values={side: bc.getfloat("dirichlet_value_" + side, fallback=0.0) for side in sides},
    )


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    meshes = parser.add_mutually_exclusive_group()
    meshes.add_argument("--mesh-size", type=int)
    meshes.add_argument("--mesh-list", help="Comma-separated mesh sizes")
    parser.add_argument("--source-strength", "--source_strength", type=float)
    parser.add_argument("--vol-frac", "--vol_frac", type=float)
    parser.add_argument("--output-root")
    parser.add_argument("--maxiter", dest="iter_max", type=int)
    return parser


def params_from_args(args):
    params = load_config(args.config)
    params.output_root = str(CONFIG_FILE.parent / params.output_root)
    for name in ("source_strength", "vol_frac", "output_root", "iter_max", "mesh_size"):
        value = getattr(args, name)
        if value is not None:
            setattr(params, name, value)
    if not 0 < params.vol_frac <= 1 or not 0 < params.eps <= 1:
        raise ValueError("VOL_FRAC and EPS must be in (0, 1]")
    for name in ("eps_tv", "penal", "iter_max", "acceptable_tol", "newton_tol", "newton_iter_max"):
        value = getattr(params, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    return params


class BoundarySide(SubDomain):
    def __init__(self, side):
        super().__init__()
        self.axis = 0 if side in ("west", "east") else 1
        self.value = 0.0 if side in ("west", "south") else 1.0

    def inside(self, x, on_boundary):
        return on_boundary and near(x[self.axis], self.value)


class RightMid(SubDomain):
    def __init__(self, n):
        super().__init__()
        self.tol = 1.0 / n

    def inside(self, x, on_boundary):
        return on_boundary and near(x[0], 1.0) and near(x[1], 0.5, self.tol)


def forward(a, P, traction, load_ds, bc, args):
    """Solve the original cantilever elasticity problem for a DG0 density."""
    u = Function(P, name="Displacement")
    v = TestFunction(P)
    E = args.eps + (1.0 - args.eps) * a**args.penal
    nu = 0.3
    strain = sym(grad(u))
    stress = E / (1.0 - nu**2) * (
        (1.0 - nu) * strain + nu * tr(strain) * Identity(2) + nu * strain
    )
    F = inner(stress, sym(grad(v))) * dx - inner(traction, v) * load_ds
    solve(F == 0, u, bc, solver_parameters={
        "newton_solver": {
            "linear_solver": "mumps",
            "absolute_tolerance": args.newton_tol,
            "maximum_iterations": args.newton_iter_max,
        }
    })
    return u


class VolumeConstraint(InequalityConstraint):
    """A class that enforces the volume constraint g(a) = V - a*dx >= 0."""

    def __init__(self, V, A):
        self.V = float(V)
        self.smass = assemble(TestFunction(A) * Constant(1) * dx)
        self.tmpvec = Function(A)

    def function(self, m):
        from pyadjoint.reduced_functional_numpy import set_local
        set_local(self.tmpvec, m)
        integral = self.smass.inner(self.tmpvec.vector())
        # if MPI.rank(MPI.comm_world) == 0:
        #     print("Current control integral: ", integral)
        return [self.V - integral]

    def jacobian(self, m):
        return [-self.smass]

    def output_workspace(self):
        return [0.0]

    def length(self):
        """Return the number of components in the constraint vector (here, one)."""
        return 1



def run_trial(args, alpha_val=None, n=None):
    """Solve one independent alpha/mesh pair and save the rounded design."""
    alpha_val = args.alpha if alpha_val is None else float(alpha_val)
    n = args.mesh_size if n is None else int(n)
    if not math.isfinite(alpha_val) or alpha_val <= 0 or n < 1:
        raise ValueError("Alpha and mesh size must be positive")
    # Keep previous solves out of the adjoint tape during a sweep.
    with set_working_tape():
        return solve_and_save(args, alpha_val, n)


def solve_and_save(args, alpha_val, n):
    np.random.seed(args.seed_init)
    V = Constant(args.vol_frac)
    src = args.source_strength
    alpha = Constant(alpha_val)
    print(f"\n{'='*60}")
    print(f"Running: alpha={alpha_val}, mesh_size={n}", flush=True)
    print(f"{'='*60}\n")

    t_run_start = time.perf_counter()
    mesh = UnitSquareMesh(n, n)
    A = FunctionSpace(mesh, "DG", 0)  # function space for control
    P = VectorFunctionSpace(mesh, "CG", 1)
    dx = Measure("dx", domain=mesh)
    dS = Measure("dS", domain=mesh)
    eps_tv = args.eps_tv

    bc = []
    for boundary in args.dirichlet_boundaries:
        side, axis = boundary.split("_")
        bc.append(DirichletBC(P.sub("xy".index(axis)), Constant(args.bc_values[boundary]),
                              BoundarySide(side)))

    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)
    RightMid(n).mark(boundaries, 2)
    load_ds = Measure("ds", domain=mesh, subdomain_data=boundaries)(2)
    # Normalize by the actual marked length, also on odd meshes.
    load_length = float(assemble(Constant(1.0) * load_ds, annotate=False))
    if load_length <= 0:
        raise ValueError("No facets marked on the loaded edge")
    traction = Constant((0.0, -src / load_length))

    t_relax_round_start = time.perf_counter()
    t0 = time.perf_counter()
    a = Function(A)
    a_np = args.vol_frac*np.ones(2*n**2)
    a.vector().set_local(a_np)
    u = forward(a, P, traction, load_ds, bc, args)  # solve the forward problem once.
    t_forward = (time.perf_counter() - t0)

    lb = 0.0
    ub = 1.0

    F_form = inner(traction, u) * load_ds
    TV_form = alpha * (sqrt((1+2*eps_tv)*jump(a)**2 + eps_tv) - eps_tv) * dS

    AL_form = F_form + TV_form
    J = assemble(AL_form)            # assemble ONCE

    m  = Control(a)
    Jhat = ReducedFunctional(J, m)

    t0 = time.perf_counter()
    problem = MinimizationProblem(Jhat, bounds=(lb, ub), constraints=VolumeConstraint(V, A))

    parameters={
        "acceptable_tol":     args.acceptable_tol,
        "maximum_iterations": args.iter_max,
        "print_level":        args.print_level,
        "file_print_level":   0
    }
    solver = IPOPTSolver(problem, parameters=parameters)
    a_opt = solver.solve()
    t_opt = time.perf_counter() - t0
    tot_time = t_opt

    # Discretize a_opt
    K = int(2 * n * n * args.vol_frac)
    cont_a = a_opt.vector().get_local()
    idx_sorted = np.argsort(cont_a)[::-1]
    top_idx = idx_sorted[:K]
    a_disc = np.zeros_like(cont_a, dtype=int)
    a_disc[top_idx] = 1
    t_relax_round = time.perf_counter() - t_relax_round_start

    # Solve forward problem with discrete control
    a_func = Function(A)
    a_func.vector().set_local(a_disc)
    u_disc = forward(a_func, P, traction, load_ds, bc, args)

    # Compute a graph-based perimeter on the final discrete control.
    graph = build_graph(n, 2 * n)
    scale = build_scale(graph)
    perimeter = compute_tv(np.asarray(a_disc, dtype=float), graph, scale)

    # Compute objectives for continuous and discrete
    u_opt = forward(a_opt, P, traction, load_ds, bc, args)

    F_form_cont = inner(traction, u_opt) * load_ds
    TV_form_cont = alpha * sqrt(jump(a_opt)**2 + eps_tv) * dS

    comp_cont = assemble(F_form_cont)
    tv_cont = assemble(TV_form_cont) / alpha
    obj_cont = comp_cont + assemble(TV_form_cont)

    F_form_disc = inner(traction, u_disc) * load_ds
    TV_form_disc = alpha * sqrt(jump(a_func)**2 + eps_tv) * dS
    comp_disc = assemble(F_form_disc)
    tv_disc = assemble(TV_form_disc) / alpha
    obj_disc = comp_disc + assemble(TV_form_disc)

    # Print results
    print(f"Mesh size: {n} x {n}", flush=True)
    print(f"    Continuous: obj={np.float64(obj_cont):.6f}, comp={np.float64(comp_cont):.6f}, TV={np.float64(tv_cont):.6f}", flush=True)
    print(f"    Discrete:   obj={np.float64(obj_disc):.6f}, comp={np.float64(comp_disc):.6f}, TV={np.float64(tv_disc):.6f}", flush=True)
    print(f"    Runtime: {np.float64(tot_time):.2f}s", flush=True)

    # Save data to h5py
    output_root = args.output_root.format(eps_tv=eps_tv)
    save_dir = os.path.join(output_root, str(alpha_val))
    t_run_total = time.perf_counter() - t_run_start
    os.makedirs(save_dir, exist_ok=True)

    h5_path = f"{save_dir}/{n}.h5"
    # Save to h5py
    with h5py.File(h5_path, "a") as h5f:
        summary = h5f.require_group("summary")

        # wipe previous content (safe for reruns)
        for key in list(summary.keys()):
            del summary[key]
        for key in list(summary.attrs.keys()):
            del summary.attrs[key]

        # Metadata (force native scalars)
        summary.attrs["dim"] = np.int64(n)
        summary.attrs["alpha"] = np.float64(alpha)
        summary.attrs["V_frac"] = np.float64(V)

        # Runtime information
        # Preserve the legacy optimizer-only runtime_total attribute.
        summary.attrs["runtime_total"] = np.float64(tot_time)
        summary.attrs["runtime_total_scope"] = "IPOPT problem construction and solve"
        summary.attrs["runtime_optimization"] = np.float64(t_opt)
        summary.attrs["runtime_forward"] = np.float64(t_forward)
        summary.attrs["runtime_relax_round"] = np.float64(t_relax_round)
        summary.attrs["runtime_relax_round_scope"] = "initial forward solve, objective setup, optimization and rounding; excludes mesh setup and postprocessing"
        summary.attrs["runtime_run_total"] = np.float64(t_run_total)
        summary.attrs["runtime_run_total_scope"] = "mesh setup through postprocessing; excludes HDF5 save"
        summary.attrs["runtime_units"] = "seconds"
        summary.attrs["optimizer_maximum_iterations"] = args.iter_max
        summary.attrs["optimizer_acceptable_tol"] = args.acceptable_tol
        for key in ("source_strength", "penal", "eps", "eps_tv", "seed_init",
                    "newton_tol", "newton_iter_max"):
            summary.attrs[key] = getattr(args, key)
        summary.attrs["dirichlet_boundaries"] = " ".join(args.dirichlet_boundaries)
        for side, value in args.bc_values.items():
            summary.attrs["dirichlet_value_" + side] = value
        # summary.attrs["runtime_solver"] = np.float64(t_solver)
        # summary.attrs["runtime_disc"] = np.float64(t_disc)

        # helper
        def save(name, data):
            if name in summary:
                del summary[name]
            summary.create_dataset(name, data=data)

        # Continuous solution values
        save("cont_objective", np.float64(obj_cont))
        save("cont_TV", np.float64(tv_cont))
        save("cont_compliance", np.float64(comp_cont))

        # Discrete solution values
        save("disc_objective", np.float64(obj_disc))
        save("disc_TV", np.float64(tv_disc))
        save("disc_compliance", np.float64(comp_disc))
        save("perimeter", np.float64(perimeter))
        save("tv_disc", np.float64(perimeter))

        # Controls and solutions (ensure numeric arrays)
        save("a_opt",  a_opt.vector().get_local())
        save("a_disc", np.asarray(a_disc, dtype=np.float64))
        save("u_opt",  u_opt.vector().get_local())
        save("u_disc", u_disc.vector().get_local())

    print(f"Saved {h5_path}", flush=True)
    return Path(h5_path)


def main():
    parser = build_parser("Run smooth relax-and-round using fenics_config.cfg")
    parser.add_argument("--alpha", help="Override the configured alpha")
    args = parser.parse_args()
    params = params_from_args(args)
    # Older callers pass comma-separated values directly to fenics_model.py.
    if args.mesh_list or (args.alpha and "," in args.alpha):
        if __package__:
            from .fenics_run_alpha_sweep import run_sweep
        else:
            from fenics_run_alpha_sweep import run_sweep
        alphas = [float(a) for a in args.alpha.split(",")] if args.alpha else [params.alpha]
        meshes = [int(n) for n in args.mesh_list.split(",")] if args.mesh_list else [params.mesh_size]
        run_sweep(params, alphas, meshes, run_trial)
    else:
        run_trial(params, args.alpha)


if __name__ == "__main__":
    main()

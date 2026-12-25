"""Batch runner for smooth relax-and-round alpha/mesh sweeps.

This script prepares alpha and mesh sweeps, then invokes fenics_model.py.
It supports both explicit lists and generated ranges for alpha values.
"""

import argparse
from typing import List

import numpy as np


def _parse_float_list(raw: str) -> List[float]:
    tokens = [t.strip() for t in raw.replace(",", " ").split() if t.strip()]
    if not tokens:
        raise ValueError("Empty alpha list. Pass values like '0.01,0.05,0.1'.")
    return [float(t) for t in tokens]


def _parse_int_list(raw: str) -> List[int]:
    tokens = [t.strip() for t in raw.replace(",", " ").split() if t.strip()]
    if not tokens:
        raise ValueError("Empty mesh list. Pass values like '32,64,128'.")
    return [int(t) for t in tokens]


def _build_alpha_values(args: argparse.Namespace) -> List[float]:
    has_list = args.alpha_list is not None
    has_start = args.alpha_start is not None
    has_end = args.alpha_end is not None
    has_num = args.num_alpha is not None
    has_generated = has_start or has_end or has_num

    if has_list and has_generated:
        raise ValueError(
            "Use either --alpha-list or (--alpha-start, --alpha-end, --num-alpha), not both."
        )

    if has_list:
        values = _parse_float_list(" ".join(args.alpha_list))
    else:
        if has_generated and not (has_start and has_end and has_num):
            raise ValueError(
                "When using generated alphas, provide all of --alpha-start, --alpha-end, and --num-alpha."
            )
        if not has_generated:
            raise ValueError(
                "Provide either --alpha-list or all of --alpha-start, --alpha-end, and --num-alpha."
            )

        start = float(args.alpha_start)
        stop = float(args.alpha_end)
        count = int(args.num_alpha)
        if count <= 0:
            raise ValueError("--num-alpha must be a positive integer.")

        if args.alpha_scale == "linear":
            values = np.linspace(start, stop, count).tolist()
        else:
            if start <= 0 or stop <= 0:
                raise ValueError("Log alpha spacing requires --alpha-start and --alpha-end > 0.")
            values = np.logspace(np.log10(start), np.log10(stop), count).tolist()

    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError("All alpha values must be > 0.")

    return values


def _build_mesh_values(args: argparse.Namespace) -> List[int]:
    if args.mesh_list is not None:
        meshes = _parse_int_list(args.mesh_list)
    elif args.mesh_size is not None:
        meshes = [int(args.mesh_size)]
    else:
        raise ValueError("Provide either --mesh-size or --mesh-list.")

    if any(m <= 0 for m in meshes):
        raise ValueError("All mesh sizes must be positive integers.")

    return meshes


def run_sweep(params, alpha_values, mesh_values, run_trial):
    for alpha in alpha_values:
        for mesh_size in mesh_values:
            run_trial(params, alpha_val=alpha, n=mesh_size)


def main():
    if __package__:
        from . import fenics_model
    else:
        import fenics_model

    parser = fenics_model.build_parser("Sweep smooth relax-and-round alpha and mesh values")
    parser.add_argument("--alpha-list", "--alpha-values", nargs="+",
                        help="Space- or comma-separated alpha values")
    parser.add_argument("--alpha-start", type=float)
    parser.add_argument("--alpha-end", type=float)
    parser.add_argument("--num-alpha", type=int)
    parser.add_argument("--alpha-scale", choices=["linear", "log"], default="linear")
    parser.add_argument("--alpha-range", nargs=3, metavar=("START", "STOP", "COUNT"))
    args = parser.parse_args()
    if args.alpha_range:
        if any(v is not None for v in (args.alpha_start, args.alpha_end, args.num_alpha)):
            parser.error("Choose one alpha range")
        start, stop, count = args.alpha_range
        args.alpha_start, args.alpha_end, args.num_alpha = float(start), float(stop), int(count)
    params = fenics_model.params_from_args(args)
    if args.mesh_list is None:
        args.mesh_size = params.mesh_size
    if all(v is None for v in (args.alpha_list, args.alpha_start, args.alpha_end, args.num_alpha)):
        args.alpha_list = [str(params.alpha)]
    run_sweep(params, _build_alpha_values(args), _build_mesh_values(args), fenics_model.run_trial)


if __name__ == "__main__":
    main()

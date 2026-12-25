"""Sweep OC radii using the standalone runner and its configuration."""

import numpy as np

if __package__:
    from .oc_run import (
        build_parser, params_from_args, run_trial,
        build_graph, build_scale, build_unitsquaremesh_right_tri, compute_tv,
        discretize_control, run_topology_optimization, save_result,
        solve_state_and_compliance,
    )
    from .kdtree_filter import build_exact_filter_template
else:
    from oc_run import (
        build_parser, params_from_args, run_trial,
        build_graph, build_scale, build_unitsquaremesh_right_tri, compute_tv,
        discretize_control, run_topology_optimization, save_result,
        solve_state_and_compliance,
    )
    from kdtree_filter import build_exact_filter_template


def main():
    parser = build_parser("Sweep OC radii using oc_config.cfg and optional overrides.")
    parser.add_argument("--r-values", type=float, nargs="+", help="Explicit radii in square-cell widths")
    parser.add_argument("--r-start", type=float)
    parser.add_argument("--r-end", type=float)
    parser.add_argument("--num-r", type=int)
    args = parser.parse_args()
    params = params_from_args(args)

    range_requested = any(value is not None for value in (args.r_start, args.r_end, args.num_r))
    if sum((args.r_values is not None, range_requested, args.r is not None)) > 1:
        parser.error("Choose --r-values, --r-start/--r-end/--num-r, or --r")
    if args.r_values is not None:
        r_values = args.r_values
    elif range_requested:
        if args.r_start is None or args.r_end is None or args.num_r is None:
            parser.error("Specify --r-start, --r-end and --num-r together")
        if args.num_r < 1:
            parser.error("--num-r must be positive")
        r_values = np.linspace(args.r_start, args.r_end, args.num_r)
    else:
        r_values = [params.R]
    if not all(np.isfinite(r) and r > 0 for r in r_values):
        parser.error("All r values must be finite and positive")

    for run_idx, r in enumerate(r_values, start=1):
        print(f"\n=== Run {run_idx}/{len(r_values)} ===")
        run_trial(params, r=float(r))


if __name__ == "__main__":
    main()

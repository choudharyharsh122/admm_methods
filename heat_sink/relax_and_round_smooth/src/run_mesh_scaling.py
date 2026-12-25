"""Run smooth relax-and-round on the comparison meshes at one alpha."""
import math
from pathlib import Path

if __package__:
    from . import fenics_model
else:
    import fenics_model


ROOT = Path(__file__).resolve().parents[1]
MESHES = [32, 64, 128, 256, 512]


def main():
    parser = fenics_model.build_parser(__doc__)
    parser.add_argument("--meshes", nargs="+", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    params = fenics_model.params_from_args(args)
    if args.meshes and (args.mesh_list or args.mesh_size is not None):
        parser.error("Choose --meshes, --mesh-list or --mesh-size")
    meshes = args.meshes or MESHES
    if args.mesh_list:
        meshes = [int(n) for n in args.mesh_list.split(",")]
    elif args.mesh_size is not None:
        meshes = [args.mesh_size]
    alpha = params.alpha if args.alpha is None else args.alpha
    if not math.isfinite(alpha) or alpha <= 0 or any(n <= 0 for n in meshes):
        parser.error("Alpha and mesh sizes must be positive")

    params.output_root = args.output_root or str(ROOT / "mesh_scaling")
    root = Path(params.output_root.format(eps_tv=params.eps_tv))
    for n in meshes:
        output = root / str(alpha) / f"{n}.h5"
        print(f"mesh={n}, alpha={alpha} -> {output}", flush=True)
        if output.exists() and not args.overwrite:
            print("Already saved. Use --overwrite to rerun.")
            continue
        if not args.dry_run:
            fenics_model.run_trial(params, alpha_val=alpha, n=n)


if __name__ == "__main__":
    main()

"""Run OC on the comparison meshes. Radii are in square-cell widths."""
import math
from pathlib import Path

if __package__:
    from . import oc_run
else:
    import oc_run


ROOT = Path(__file__).resolve().parents[1]
# Match the inputs of the saved convolution and Sigmund benchmarks.
RADII = {32: 2.308, 64: 3.265, 128: 4.617, 256: 6.53, 512: 9.234}


def main():
    parser = oc_run.build_parser(__doc__)
    parser.add_argument("--meshes", nargs="+", type=int)
    parser.add_argument("--r-values", nargs="+", type=float, help="One radius per mesh")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    params = oc_run.params_from_args(args)
    if args.meshes and args.mesh_dim is not None:
        parser.error("Choose --meshes or --mesh-dim")
    meshes = args.meshes or ([args.mesh_dim] if args.mesh_dim is not None else list(RADII))
    if args.r_values and args.r is not None:
        parser.error("Choose --r-values or --r")
    radii = args.r_values or [args.r if args.r is not None else RADII.get(n) for n in meshes]
    if len(radii) != len(meshes) or any(n <= 0 for n in meshes):
        parser.error("Provide one radius per positive mesh size")
    if any(r is None or not math.isfinite(r) or r <= 0 for r in radii):
        parser.error("Supply positive --r-values or --r for meshes outside the benchmark")

    root = Path(args.output_root) if args.output_root else ROOT / "mesh_scaling"
    params.OUTPUT_ROOT = str(root / params.FILTER_METHOD)
    for n, r in zip(meshes, radii):
        params.MESH_SIZE = n
        output = oc_run.result_path(params, r)
        print(f"mesh={n}, r={r}, physical radius={r/n} -> {output}", flush=True)
        if output.exists() and not args.overwrite:
            print("Already saved. Use --overwrite to rerun.")
            continue
        if not args.dry_run:
            oc_run.run_trial(params, r=r)


if __name__ == "__main__":
    main()

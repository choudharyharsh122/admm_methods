"""Run ADMM-R&R and ADMM-MIP on the comparison meshes."""
import argparse
import datetime
from pathlib import Path
import random
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MESHES = [32, 64, 128, 256, 512]
# Match the existing runtime comparison in admm_oc_colin_comparison.ipynb.
METHODS = {
    "rr": ("osqp", 0.01295, "mesh_scaling"),
    "mip": ("gurobi", 0.01734375, "mesh_scaling_mip"),
}


def run_mesh(params, idx, output):
    if __package__:
        from . import admm_run
    else:
        import admm_run

    params.MESH_SIZE = int(output.stem)
    admm_run.np.random.seed(params.SEED_INIT)
    random.seed(params.SEED_INIT)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage a complete run before replacing any existing result.
    with tempfile.TemporaryDirectory(dir=output.parent) as workdir:
        params.OUTPUT_ROOT = workdir
        admm_run.run_trial(dim=params.MESH_SIZE, idx=idx, params=params)
        result, = Path(workdir).glob(f"run_data_admm_*/{params.ALPHA}/{output.name}")
        if output.exists():
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = output.parent / "backups" / stamp / output.name
            backup.parent.mkdir(parents=True)
            shutil.copy2(output, backup)
        result.replace(output)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["rr", "mip", "both"], default="both")
    parser.add_argument("--meshes", nargs="+", type=int, default=MESHES)
    parser.add_argument("--config", type=Path, default=ROOT / "admm_config.cfg")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if any(n <= 0 for n in args.meshes):
        parser.error("Mesh sizes must be positive")

    config = None
    for method, (backend, alpha, folder) in METHODS.items():
        if args.method not in (method, "both"):
            continue
        for idx, n in enumerate(args.meshes):
            output = args.output_root.resolve() / folder / str(alpha) / f"{n}.h5"
            print(f"mesh={n}, alpha={alpha}, backend={backend} -> {output}", flush=True)
            if output.exists() and not args.overwrite:
                print("Already saved. Use --overwrite to rerun.")
                continue
            if args.dry_run:
                continue
            if config is None:
                if __package__:
                    from . import admm_run
                else:
                    import admm_run
                config = admm_run.load_config(str(args.config))
            params = argparse.Namespace(**config)
            params.BACKEND = backend
            params.USE_MIP = method == "mip"
            params.ALPHA = alpha
            run_mesh(params, idx, output)


if __name__ == "__main__":
    main()

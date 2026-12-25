"""Adapt the OC radius using the perimeter of each rounded design."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import h5py

if __package__:
    from . import oc_run
else:
    import oc_run


@dataclass
class SampleResult:
    r: float
    perimeter: float
    compliance_disc: float
    runtime_filter: float
    runtime_algorithm: float
    runtime_total: float


class AdaptivePerimeterSampler:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.params = oc_run.params_from_args(args)
        self._cache: Dict[float, SampleResult] = {}
        self.samples: List[SampleResult] = []

    def _eval_r(self, r: float) -> SampleResult:
        # Avoid duplicate expensive OC runs due to recursion collisions.
        key = float(np.round(r, 12))
        if key in self._cache:
            return self._cache[key]

        root = Path(self.params.OUTPUT_ROOT.format(filter_method=self.params.FILTER_METHOD))
        folder = f"{r:.4f}"
        if float(folder) != r:
            folder = str(r)
        output_path = root / folder / f"{self.params.MESH_SIZE}.h5"
        oc_run.run_trial(self.params, r=r, output_path=output_path)
        with h5py.File(output_path, "r") as run:
            perimeter = float(run["tv_disc"][()])
            compliance_disc = float(run["compliance_disc"][()])
            runtime_filter = run.attrs["runtime_filter"]
            runtime_algorithm = run.attrs["runtime_algorithm"]
            runtime_total = run.attrs["runtime_total"]

        result = SampleResult(
            r=r,
            perimeter=perimeter,
            compliance_disc=float(compliance_disc),
            runtime_filter=float(runtime_filter),
            runtime_algorithm=float(runtime_algorithm),
            runtime_total=float(runtime_total),
        )
        self._cache[key] = result
        self.samples.append(result)

        print(
            f"Saved {output_path} | perimeter={perimeter:.6f} | compliance={compliance_disc:.6f}",
            flush=True,
        )
        return result

    def _split_counts(self, p: float, n_remaining: int) -> Tuple[int, int]:
        ps = self.args.perimeter_start
        pe = self.args.perimeter_end

        p_clamped = min(max(p, ps), pe)
        span = pe - ps
        if span <= 0:
            raise ValueError("Require perimeter_end > perimeter_start")

        left_frac = (pe - p_clamped) / span
        right_frac = (p_clamped - ps) / span

        left = int(round(left_frac * n_remaining))
        left = max(0, min(left, n_remaining))
        right = n_remaining - left
        return left, right

    def _recurse(self, r_lo: float, r_hi: float, n: int, r_seed: float) -> None:
        if n <= 0:
            return

        # If only one sample is requested on this branch, run once and return.
        if n == 1:
            r_eval = min(max(r_seed, min(r_lo, r_hi)), max(r_lo, r_hi))
            self._eval_r(r_eval)
            return

        if abs(r_hi - r_lo) < self.args.min_r_gap:
            # Interval collapsed numerically: do one eval only.
            r_eval = 0.5 * (r_lo + r_hi)
            self._eval_r(r_eval)
            return

        r_eval = min(max(r_seed, min(r_lo, r_hi)), max(r_lo, r_hi))
        res = self._eval_r(r_eval)

        n_remaining = n - 1
        left_n, right_n = self._split_counts(res.perimeter, n_remaining)

        print(
            f"Split @ r={r_eval:.10g}, p={res.perimeter:.6f}: left={left_n}, right={right_n}",
            flush=True,
        )

        if left_n > 0:
            self._recurse(r_lo, r_eval, left_n, 0.5 * (r_lo + r_eval))
        if right_n > 0:
            self._recurse(r_eval, r_hi, right_n, 0.5 * (r_eval + r_hi))

    def run(self) -> None:
        r_lo = float(self.args.r_start)
        r_hi = float(self.args.r_end)
        if r_lo == r_hi:
            raise ValueError("r_start and r_end must differ")

        if self.args.num_samples <= 0:
            raise ValueError("num_samples must be positive")

        if self.args.r_init is None:
            r0 = 0.5 * (r_lo + r_hi)
        else:
            r0 = float(self.args.r_init)

        print("=== Adaptive perimeter-guided OC sampling ===", flush=True)
        print(
            f"r range: [{min(r_lo, r_hi):.6g}, {max(r_lo, r_hi):.6g}], "
            f"num_samples={self.args.num_samples}, r_init={r0:.6g}",
            flush=True,
        )
        print(
            f"target perimeter range: [{self.args.perimeter_start:.6g}, {self.args.perimeter_end:.6g}]",
            flush=True,
        )

        self._recurse(r_lo, r_hi, int(self.args.num_samples), r0)

        unique_n = len({float(np.round(s.r, 12)) for s in self.samples})
        print(
            f"=== Done. Evaluations attempted: {len(self.samples)}, unique r: {unique_n} ===",
            flush=True,
        )


def main() -> None:
    parser = oc_run.build_parser(__doc__)
    parser.set_defaults(output_root=str(Path(__file__).resolve().parents[1] / "OC_results_adaptive"))
    parser.add_argument("--r-start", type=float, required=True)
    parser.add_argument("--r-end", type=float, required=True)
    parser.add_argument("--r-init", type=float, default=None)
    parser.add_argument("--num-samples", type=int, required=True)

    parser.add_argument("--perimeter-start", type=float, required=True)
    parser.add_argument("--perimeter-end", type=float, required=True)

    parser.add_argument("--min-r-gap", type=float, default=1e-8)


    args = parser.parse_args()

    if args.r is not None:
        parser.error("Use --r-init for the initial radius")
    if not 0 < args.r_start < args.r_end:
        parser.error("Require 0 < r-start < r-end")
    if args.perimeter_end <= args.perimeter_start:
        raise ValueError("Require --perimeter-end > --perimeter-start")

    sampler = AdaptivePerimeterSampler(args)
    sampler.run()


if __name__ == "__main__":
    main()

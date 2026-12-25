### Some important points to note

1) The following instructions are for the heat sink problem. Please run the commands from the `admm_methods` folder.
2) There are 4 methods under test in the ADMM paper, namely ADMM-R&R, ADMM-MIP, Relax & Round (uses FEniCS) and Kernel filtering (uses OC).
3) The ADMM methods solve two subproblems. Subproblem 1 consists of the PDE and penalty terms and subproblem 2 consists of the TV and penalty terms.
4) Subproblem 1 is convexified using the ConLin approach. Different backends can be configured for solving subproblem 2 in `admm_config.cfg`.
5) Please set the mesh size, volume fraction, source strength, boundary conditions and other parameters in the respective config files.

> `heat_sink/admm_colin/admm_config.cfg`

> `heat_sink/oc_method/oc_config.cfg`

> `heat_sink/relax_and_round_smooth/fenics_config.cfg`

6) If you want to run a single instance of each method, please run the following files.

> python heat_sink/admm_colin/admm_run.py

> python heat_sink/oc_method/oc_run.py

> python heat_sink/relax_and_round_smooth/fenics_model.py

For ADMM-R&R set `USE_MIP = false`. For ADMM-MIP set `USE_MIP = true` and `BACKEND = gurobi` in `admm_config.cfg`.

For OC set `R` and `FILTER_METHOD` in `oc_config.cfg`. You can choose `sigmund`, `kdtree` or `convolution`. Sigmund computes the weights at each iteration. KD-tree computes the neighbours once and convolution builds the four kernels once per run. The physical filter radius is `R / MESH_SIZE`.

7) To run a sweep over r or alpha values, please use the following commands. The values passed here override the respective values in the config files.


> python heat_sink/oc_method/oc_r_sweep.py --r-start 2 --r-end 4 --num-r 5

> python heat_sink/relax_and_round_smooth/fenics_run_alpha_sweep.py --alpha-values 0.01 0.02 0.03

> python heat_sink/admm_colin/admm_run_alpha_sweep.py --alpha-list 0.01,0.02,0.03 --rho-list 10

8) Use the adaptive sweep if you want to compare designs over a similar range of perimeters. Give the range of r values for OC or alpha values for ADMM and Relax & Round. Set the desired perimeter range using `--perimeter-start` and `--perimeter-end`. These are used for generating the sweep plot.

The first run uses `--r-init` or `--alpha-init`. If you leave this out, the sweep starts at the midpoint. It then checks the perimeter of the rounded design. If the perimeter is too large, it tries larger values of r or alpha. If it is too small, it tries smaller values. Within the target range, it splits the remaining samples between the two sides. This helps spread the results over the range in a roughly uniform sense, the spacing can vary depending on problem. This is just a heuristic.

Use `--num-samples` to set the maximum number of samples. For example, to try up to 20 values on a 64 x 64 mesh, please run the following files.

> python heat_sink/admm_colin/admm_alpha_perimeter_adaptive_sweep.py --alpha-start 0.1 --alpha-end 1 --perimeter-start 200 --perimeter-end 800 --alpha-init 0.5 --num-samples 20

> python heat_sink/oc_method/oc_perimeter_adaptive_sweep.py --r-start 2 --r-end 20 --perimeter-start 200 --perimeter-end 800 --r-init 5 --num-samples 20

> python heat_sink/relax_and_round_smooth/fenics_perimeter_adaptive_sweep.py --alpha-start 0.1 --alpha-end 1 --perimeter-start 3.125 --perimeter-end 12.5 --alpha-init 0.5 --num-samples 20

The ADMM and OC sweeps use the unnormalized graph perimeter. Divide it by the mesh size to get the physical perimeter. For example, 200 to 800 on a 64 x 64 mesh gives 3.125 to 12.5. The FEniCS sweep uses the smoothed TV in physical units, so its values can differ slightly.

The OC adaptive sweep uses the KD-tree filter and its own command-line settings. Changing `oc_config.cfg` has no effect on this sweep. Use `--mesh-dim` to change the mesh size.

The Relax & Round adaptive sweep calls `fenics_model.py`. It takes the boundary conditions and solver settings from `fenics_config.cfg` and passes its own `--mesh-size`, `--source_strength` and `--vol_frac`. It reuses saved results for the same alpha and mesh size. If you change the problem settings, use a new `--output-root` or pass `--no-reuse-existing` to rerun those cases.

9) To compare runtimes for mesh sizes 32, 64, 128, 256 and 512, please run the following files.

> python heat_sink/oc_method/run_mesh_scaling.py --filter-method convolution

> python heat_sink/oc_method/run_mesh_scaling.py --filter-method sigmund

> python heat_sink/relax_and_round_smooth/run_mesh_scaling.py

> python heat_sink/admm_colin/run_mesh_scaling.py

The ADMM script runs both ADMM-R&R (OSQP, alpha = 0.01295) and ADMM-MIP (Gurobi, alpha = 0.01734375). To run only one method, add `--method rr` or `--method mip`. The remaining settings come from `admm_config.cfg`.

For OC, the r values are set in `run_mesh_scaling.py`. You can also pass one r value per mesh using `--r-values`. For Relax & Round, alpha is taken from `fenics_config.cfg`. Both scripts skip existing results. Use `--overwrite` to run them again.

10) Results are saved as `{mesh_dim}.h5` in folders named after the alpha values for ADMM and Relax & Round, and the r values for OC. The mesh scaling results are saved in `mesh_scaling` under each method and in `mesh_scaling_mip` for ADMM-MIP. For OC there is a separate folder for each filter method.

### To visualize the results please run the cells in admm_colin_viz.ipynb, oc_viz.ipynb or fenics_viz.ipynb.

*Create an ADMM object in admm_colin_viz.ipynb*

> admm = ADMMColin(alpha=0.01, dim=64, base_dir="run_data_admm_gurobi")

*Scalar values are accessed via*

> admm.trial(0).series.objective

> admm.trial(0).series.infeas

*Control values are accessed via*

> admm.trial(0).iters.control_1

> admm.trial(0).iters.control_disc

*Metadata is accessed via*

> admm.trial(0).meta

*For a deterministic solver there is only one trial.*

*To load an OC result in oc_viz.ipynb, set the following values in the second cell and run it.*

> results_root = Path("oc_results_convolution")

> r_value = 3.265

> mesh_dim = 64

*For the new mesh scaling results, use the saved folder name directly, for example `folder = Path("mesh_scaling/convolution/3.265")`. The older folders use two decimal places.*

*Compliance, graph perimeter and total runtime are accessed via*

> oc_compliance_disc

> oc_tv_disc

> oc_runtime

*To plot the continuous and rounded controls*

> admmoc.plot_control(oc_control)

> admmoc.plot_control(oc_control_disc)

*The last few cells in oc_viz.ipynb plot the four convolution kernels on a triangular mesh and show their matrix entries.*

*Create a Relax & Round object in fenics_viz.ipynb*

> fm = fenicsModel(alpha=0.0124609375, n=64, base_dir="mesh_scaling")

*To compare the objective, compliance and TV before and after rounding*

> fm.summary_df()

*To plot both controls and the corresponding temperature fields*

> fm.plot_controls()

> fm.plot_states()

*The notebook admm_oc_colin_comparison.ipynb has the Pareto and violin plots in the paper. Run the last cell to compare runtimes across mesh sizes.*

*The notebook intro_plots.ipynb shows the checkerboard pattern and zoomed views of the ADMM and OC controls.*


### Contact

For questions, suggestions or discussions, please feel free to contact me
at choudhar@fel.cvut.cz

This work was carried out in collaboration with Sven Leyffer and Dominic Yang at the Argonne National Laboratory.

If you find a bug, please open an issue.
If you find a better solution, please write a paper and let me know :)

---

*May your residuals vanish and your solvers converge.*

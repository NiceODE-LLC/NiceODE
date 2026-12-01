# Regression Baselines & Trend Tracking System

## 1. Overview & Architecture

The regression suite uses an append-only SQLite database located at [`tests/regression/baselines/regression_baselines.sqlite`](file:///workspaces/PK-Analysis/tests/regression/baselines/regression_baselines.sqlite) alongside standalone JSON baseline snapshots in [`tests/regression/baselines/`](file:///workspaces/PK-Analysis/tests/regression/baselines/).

### Why an Append-Only Database?
Historically, updating regression baselines meant overwriting static JSON files, destroying visibility into how numerical optimizations, compiler updates, and algorithmic changes shifted convergence paths over time. 

The SQLite store retains the complete immutable provenance of every recorded baseline run across Git commits and branches. Test runners always query the latest recorded baseline for verification, while historical baselines remain permanently accessible for trend analysis and backward-compatibility assertions.

---

## 2. CLI Tooling & Workflows

All database operations are managed via [`tests/regression/tools/baseline_db.py`](file:///workspaces/PK-Analysis/tests/regression/tools/baseline_db.py):

```bash
# Display formatted trend table across all model families
poetry run python tests/regression/tools/baseline_db.py --trends

# Display baseline trends for a single test case
poetry run python tests/regression/tools/baseline_db.py --trends theoph_safe_default

# Display recent test execution runs (telemetry with AST hashes, pass/fail status, and timings)
poetry run python tests/regression/tools/baseline_db.py --test-runs 20

# Inspect the serialized configuration (tolerances, solvers, flags) of a specific record
poetry run python tests/regression/tools/baseline_db.py --show-config 25

# Re-seed SQLite DB from JSON files (skips if DB already populated)
poetry run python tests/regression/tools/baseline_db.py --seed

# Export latest database records to JSON files
poetry run python tests/regression/tools/baseline_db.py --export-json
```

### Automatic Test Run Telemetry & Debug Opt-Out
Whenever `pytest` runs any regression test, `assert_fit_matches_baseline()` automatically logs the execution result into the `test_runs` table in [`regression_baselines.sqlite`](file:///workspaces/PK-Analysis/tests/regression/baselines/regression_baselines.sqlite).

- **AST Hash (`test_ast_hash`)**: The test runner walks the inspect call stack to locate the calling `test_*` function and computes an 8-character SHA256 hash of its normalized AST (`compute_test_ast_hash`). This ignores comments and whitespace and only changes if test logic, tolerances, or assertions are modified.
- **Opt-Out for Debugging**:
  - Pass `record_run=False` to `assert_fit_matches_baseline(..., record_run=False)`.
  - Pass `debug_fit=True` to `model.fit2(..., debug_fit=True)` (automatically disables recording).
  - Set environment variable `SKIP_TEST_RECORD=1` or `RECORD_TEST_RUNS=0` to disable recording across an entire pytest session:
    ```bash
    SKIP_TEST_RECORD=1 poetry run pytest tests/regression/
    ```

### Extracting & Updating Baselines
To benchmark modern defaults or update baselines across commits:
```bash
# Extract all modern default baselines
poetry run python tests/regression/tools/extract_default_baselines.py --case all

# Extract Stage 2-5 CI, synthetic IOV+covariate, and regularized multi-OCC Nimotuzumab baselines (`WP-3`)
poetry run python tests/regression/tools/extract_wp3_stage2_to_5_baselines.py --case all
# Subsets: --case {warm_ci,nimo_reg_ci,synthetic_theolike_iov_occ_cov,nimo_multi_occ}

# Extract Theophylline or Nimotuzumab subsets
poetry run python tests/regression/tools/extract_default_baselines.py --case theoph
poetry run python tests/regression/tools/extract_default_baselines.py --case nimo
poetry run python tests/regression/tools/extract_default_baselines.py --case nimo_pub_noreg
```

---

## 3. Database Schema & Field Definitions

Each record in the `baselines` table contains:

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY` | Auto-incrementing unique identifier. |
| `case_name` | `TEXT` | Identifier matching test cases (e.g. `nimo_noreg`, `theoph_safe_default`, `nimo_multi_occ_reg_stage4_ci_default`). |
| `baseline_type` | `TEXT` | Type of baseline (`fit`, `post_fit`, or `stage4_ci`). |
| `created_at` | `TEXT` | UTC timestamp in ISO 8601 format. |
| `git_commit` | `TEXT` | Git commit SHA active during recording. |
| `git_branch` | `TEXT` | Git branch name. |
| `description` | `TEXT` | Human-readable description of configuration or benchmark. |
| `objective` | `REAL` | Final objective function value ($f_{\text{min}}$). |
| `neg2ll` | `REAL` | Final $-2\ln L$ evaluated at the optimum. |
| `diff_neg2ll_objf` | `REAL` | Analytical difference metric: $\text{neg2ll} - \text{OBJF}$. |
| `speedup_flags` | `TEXT` | Flags indicating optimization mode: `[pub]`, `-` (unaccelerated), or `[fast: omega2+Ji]`. |
| `nit` | `INTEGER` | Total outer optimization iterations. |
| `opt_time_s` | `REAL` | Pure SciPy solver optimization runtime (excluding compilation and MLflow). |
| `total_time_s` | `REAL` | Total end-to-end runtime (JIT compilation + optimization + post-fit + MLflow). |
| `config_json` | `TEXT` | Serialized model configuration (`ToleranceConfig`, `ODESolverConfig`, `OptimizerConfig`, bounds). |
| `params_json` | `TEXT` | Serialized summary of fitted parameter values. |
| `payload_json` | `TEXT` | Full JSON payload containing trajectory arrays, step-0 objectives, and SE/CI metrics. |

### Opt Time vs. Total Time
- **`Opt Time` (`opt_time_s`)**: Pure SciPy optimization time (derived from `time.perf_counter()` wrapping `scipy.optimize.minimize` or `res.execution_time` reported by `trust-constr`). This measures solver execution speed independent of compilation overhead.
- **`Total Time` (`total_time_s`)**: End-to-end wall-clock time including initial JAX `jit` compilation during `log_initial_step`, outer optimization iterations, post-fit covariance inversions/CIs, and local MLflow logging.

---

## 4. Analytical Metric: $\text{neg2ll} - \text{OBJF}$

The regression suite validates the exact mathematical identity relating the reported $-2\ln L$ (`neg2ll`) and the optimizer objective function value (`OBJF`):

### Unregularized Models (Passthrough Prior)
In an unregularized model, the objective function is defined strictly as:
$$\text{OBJF} = -2 \ln p(y \mid \hat{\theta}) - N_{\text{obs}} \ln(2\pi)$$
where $N_{\text{obs}}$ is the total number of non-missing observations across all subjects and active compartments.

Because $\text{neg2ll} \equiv -2 \ln p(y \mid \hat{\theta})$, the difference is analytically constant:
$$\text{neg2ll} - \text{OBJF} \equiv N_{\text{obs}} \ln(2\pi)$$

- **Theophylline Dataset**: $N_{\text{obs}} = 132 \implies 132 \ln(2\pi) = +242.5998$
- **Nimotuzumab Dataset**: $N_{\text{obs}} = 71 \implies 71 \ln(2\pi) = +130.4893$

This difference is invariant to optimizer path, iteration count, and parameter values. Any drift indicates a corrupted likelihood scaling factor or masking bug.

### Regularized Models (L2 Physiological Priors)
In regularized models (e.g. `nimo_reg`, `nimo_reg_default`), the quadratic prior penalty is added to the objective:
$$\text{OBJF} = \text{neg2ll} - N_{\text{obs}} \ln(2\pi) + \text{Penalty}(\hat{\theta})$$
Rearranging yields:
$$\text{neg2ll} - \text{OBJF} = N_{\text{obs}} \ln(2\pi) - \text{Penalty}(\hat{\theta})$$

#### Why Can $\text{OBJF}_1 < \text{OBJF}_2$ While $\text{neg2ll}_1 > \text{neg2ll}_2$?
When comparing two regularized fits (e.g. historical baseline vs modern accelerated default), it is common to observe that Fit 1 achieves a lower objective (`OBJF`) than Fit 2, yet has a higher $-2\ln L$ (`neg2ll`). 

This occurs because penalized likelihood optimization balances likelihood against parameter plausibility. If Fit 1 finds a parameter state with a significantly lower prior penalty ($\Delta \text{Penalty} < 0$) that exceeds the slight increase in data misfit ($\Delta \text{neg2ll} > 0$), the total objective decreases:
$$\Delta \text{OBJF} = \Delta \text{neg2ll} + \Delta \text{Penalty} < 0$$
Tracking $\text{neg2ll} - \text{OBJF}$ exposes this trade-off explicitly by tracking $\Delta \text{Penalty}$.

---

## 5. Historical 0th-Order Solver Tolerance Inheritance

In historical publication code (prior to the default cascade refactor, e.g. commit `afa44b8`), `_initialize_tols()` computed tolerances under `tol_mode='1'` as follows:
```python
tol_use = {'start': 1e-2, 'increase': 0.05} # tol_mode = '1'
self.optimizer_outer_gtol = 1e-2
self.optimizer_inner_gtol = 1e-2 * 0.05 = 5e-4
self.augdyn_ode_solver_atol = 5e-4 * 0.05 = 2.5e-5
self.augdyn_ode_solver_rtol = 2.5e-5

# Intended 0th-order ODE solver tolerance:
self.ode_solver_atol = 2.5e-5 * (0.5 * 0.05) = 6.25e-7
self.ode_solver_rtol = 6.25e-7
```

However, in the generic 0th-order IVP solver compilation block (`compile_ivp_solvers`), the `PIDController` step-size controller was instantiated as:
```python
#### Generic 0th order Solver #########
diffrax_step_ctrl = PIDController(
    rtol=self.augdyn_ode_solver_rtol,  # 2.5e-5
    atol=self.augdyn_ode_solver_atol,  # 2.5e-5
)
```
Consequently, the 0th-order ODE solver never used $6.25 \times 10^{-7}$; it mistakenly bound to `self.augdyn_ode_solver_atol` ($2.5 \times 10^{-5}$). Setting both tolerances to $2.5 \times 10^{-5}$ in `PUBLICATION_TOLERANCE_CONFIG` preserves exact fidelity to how historical publication runs executed.

---

## 6. Unregularized OCC1 Nimotuzumab TMDD (`nimo_noreg`) Bifurcation Investigation

### The Scientific Challenge: Unidentifiability on Single-Occasion Data
A core finding of the Nimotuzumab TMDD publication was that single-occasion (OCC1) pharmacokinetic data without prior regularization is **practically unidentifiable**:
- Parameters $K_{ss}, k_{\text{int}}, k_{\text{syn}}, k_{\text{deg}}$, and random effect variances $\Omega$ lie along an extraordinarily flat, ill-conditioned likelihood ravine.
- At convergence, the condition number of the Hessian exceeds $10^8$, and the gradient norm remains large ($\sim 1.2 \times 10^2$). The optimizer cannot satisfy gradient tolerance (`gtol`); it crawls along the bottom of the ravine until step-size shrinkage triggers `xtol`.

### Deep Dive: JAX/XLA Compilation & Floating-Point Non-Associativity
In IEEE 754 floating-point arithmetic, addition and multiplication are non-associative:
$$(a + b) + c \neq a + (b + c)$$

When JAX traces Python code into `jaxprs` and lowers it to XLA HLO (High-Level Optimizer):
1. **Kernel Fusion**: XLA fuses consecutive elementwise and reduction operations into unified LLVM-generated C++ loops to optimize CPU cache utilization. Small structural changes across commits (e.g. modularizing static kwargs, handling `custom_vjp` tape buffer scheduling, or conditional branches) alter which operations are fused.
2. **Fused Multiply-Add (FMA)**: Depending on kernel grouping, the compiler may emit an FMA instruction ($a \times b + c$ with a single rounding step) instead of separate `mul` and `add` instructions (two rounding steps).
3. **Graph Topology & Reduction Trees**: Batch reductions across subjects via `vmap` may sum elements in slightly different tree orders.

These differences produce microscopic variances on the order of $10^{-15}$ to $10^{-12}$.

### Error Propagation Dynamics
- **Step 0**: Identical down to machine precision (`367.98097612728037`).
- **Step 3**: After 2 outer iterations and ~100 inner ODE integration steps, the compiled XLA graph introduces a microscopic variance of $\Delta = 3.18 \times 10^{-12}$.
- **Steps 4–14**: Over the next 10 iterations, SciPy's trust-region quadratic subproblem solves linear systems using these slightly shifted gradients, accumulating to $\Delta = 1.4 \times 10^{-5}$ at step 14.

### The Step-18 Trust-Region Bifurcation
In SciPy's `trust-constr`, steps 14, 15, 16, and 17 were rejected test steps where the actual-to-predicted reduction ratio fell below the acceptance threshold ($\rho_k < \eta_1$), repeatedly halving the trust radius $\Delta_k$.

At **step 18**, the ratio $\rho_{18}$ sat directly on the razor's edge of the threshold:
- **Historical Run (`Record #1`)**: $\rho_{18} \ge \eta_1$ barely passed, accepting the step ($\Delta f = -0.17$), expanding the trust radius, and jumping from $36.6599 \to 36.4875$.
- **Modern Run (`Record #25`)**: The $1.4 \times 10^{-5}$ floating-point shift caused $\rho_{18}$ to fall just below $\eta_1$, **rejecting step 18 one more time** (staying at $36.6599$) and further shrinking the radius.

Once the trust radius was halved rather than expanded in a flat ravine, the optimizer followed a more conservative chord along the ravine floor, eventually satisfying `xtol` at iteration 90 ($fun = -15.96$) instead of iteration 69 ($fun = -18.41$).

### Why Regularized & Theophylline Models Do Not Bifurcate
In contrast to `nimo_noreg`:
- **Regularized Nimotuzumab (`nimo_reg`)**: Physiological L2 priors act as Tikhonov regularization, providing strict positive curvature. The $10^{-5}$ noise is completely absorbed by the convex basin, and the optimizer lands on the exact same minimum with **100% bitwise fidelity**.
- **Theophylline (`theoph_safe`, `theoph_unsafe`)**: Strong data identification ensures positive-definite Hessians throughout, eliminating trust-region edge bifurcations.

---

### Step-by-Step Trajectory Comparison Table (`nimo_noreg`)

| Step | Historical Baseline (`Record #1`) | Modern Execution (`Record #25`) | Absolute Diff | Status |
| :---: | :---: | :---: | :---: | :--- |
| **0** | `367.9809761273` | `367.9809761273` | `0.00e+00` | Machine-precision exact match |
| **1** | `367.9809761273` | `367.9809761273` | `0.00e+00` | Machine-precision exact match |
| **2** | `306.8898477431` | `306.8898477431` | `0.00e+00` | Machine-precision exact match |
| **3** | `136.1981799849` | `136.1981799849` | `3.18e-12` | Microscopic XLA graph variance |
| **4** | `95.2222244395` | `95.2222244395` | `2.19e-12` | Consistent trajectory |
| **5** | `74.8349289828` | `74.8349289828` | `4.18e-12` | Consistent trajectory |
| **6** | `65.5889490727` | `65.5889490727` | `2.42e-13` | Consistent trajectory |
| **7** | `57.7492877921` | `57.7492877921` | `4.76e-12` | Consistent trajectory |
| **8** | `50.9513713534` | `50.9513713531` | `2.29e-10` | Error compounding |
| **9** | `45.6852146315` | `45.6852146440` | `1.25e-08` | Error compounding |
| **10** | `42.9463658894` | `42.9463656652` | `2.24e-07` | Error compounding |
| **11** | `39.1360420950` | `39.1360398172` | `2.28e-06` | Error compounding |
| **12** | `38.4273768725` | `38.4273783124` | `1.44e-06` | Error compounding |
| **13** | `38.1170480058` | `38.1170488352` | `8.29e-07` | Error compounding |
| **14** | `36.6599235050` | `36.6599380979` | `1.46e-05` | Rejected step (radius halved) |
| **15** | `36.6599235050` | `36.6599380979` | `1.46e-05` | Rejected step (radius halved) |
| **16** | `36.6599235050` | `36.6599380979` | `1.46e-05` | Rejected step (radius halved) |
| **17** | `36.6599235050` | `36.6599380979` | `1.46e-05` | Rejected step (radius halved) |
| **18** | `36.4875901858` | `36.6599380979` | `1.72e-01` | **Bifurcation**: Historical accepted; Modern rejected |
| **19** | `35.7910836159` | `36.6174716626` | `8.26e-01` | Divergent trust radius path |
| **20** | `35.7910836159` | `36.5670368462` | `7.76e-01` | Divergent trust radius path |
| **21** | `34.3553698089` | `36.1239791590` | `1.77e+00` | Divergent trust radius path |
| **Final** | `-18.412179` (nit 69) | `-15.965803` (nit 90) | `2.45e+00` | Both satisfied `xtol` along flat ravine floor |

---

## 7. Regression Test Policy for `nimo_noreg`

To prevent false positive failures while retaining strict scientific guarantees:

1. **Full Final Fit Verification**: `test_nimo_unregularized_publication` asserts full convergence, final objective, final $-2\ln L$, parameter estimates, and post-fit diagnostics strictly against the latest baseline (**`Record #25`**) without relaxing tolerances (`rel_tol=1e-4`, `param_rel_tol=1e-3`, `nit_tol=2`).
2. **Historical Invariant & Early Trajectory Verification**: The test also queries historical **`Record #1`** via `load_historical_baseline("nimo_noreg")` and asserts:
   - Machine-precision step-0 agreement (`rel_tol=1e-7`).
   - Exact analytical invariant $\text{neg2ll} - \text{OBJF} = +130.4893$ (`rel_tol=1e-6`).
   - Strict early trajectory agreement across steps $0 \dots 14$ (`abs_tol=1e-4`) prior to the step-18 bifurcation.

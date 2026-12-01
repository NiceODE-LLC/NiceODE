# NiceODE: Nonlinear Mixed-Effects (NLME) & Pharmacometric ODE Modeling in Python and JAX

**NiceODE** is an open-source **Python** and **JAX** framework for **nonlinear mixed-effects (NLME)** modeling, **population pharmacokinetics and pharmacodynamics (PopPK / PK/PD)**, and **quantitative systems pharmacology (QSP)** built on [**Diffrax**](https://docs.kidger.site/diffrax/) and static **differentiable programming**.

Designed as a pure-Python, automatic-differentiation (AD) alternative to traditional pharmacometric platforms such as **NONMEM**, **nlmixr2**, and **Monolix**, NiceODE solves bi-level ODE parameter estimation without finite-difference (FD) outer gradients or C++ symbolic transpilation. It delivers exact **First-Order Conditional Estimation with Interaction (FOCE-I)** (both exact and stabilized partial/truncated-gradient formulations) and **True Laplace** estimation via custom **Implicit Function Theorem (IFT)** vector-Jacobian products (VJPs), higher-order forward variational sensitivities, and compositional Taylor jets for **Inter-Individual Variability (IIV)** and **Inter-Occasion Variability (IOV)**.

---

## Key Features

- **Exact JAX / Diffrax NLME Engine (`FOCE-I` & `True Laplace`)**: Evaluates **FOCE-I** (exact and truncated/partial-gradient Gauss-Newton) and **True Laplace** marginal likelihood approximations in Python using 1st-, 2nd-, and 3rd-order forward variational ODE sensitivities, custom IFT VJPs across the inner Empirical Bayes Estimate (EBE / MAP) $\arg\min$ boundary, and compositional jets for multi-occasion **IOV** and occasion-varying covariates. *(Standalone FOCE without interaction and FO are not currently prioritized or exposed.)*
- **Stiff & Compartmental PK/PD ODEs (Editable Python Package)**: Installed in editable mode via Poetry ([`src/niceode/`](src/niceode/)), supporting linear and nonlinear compartmental models (1- and 2-compartment bolus, oral absorption, infusion, Michaelis-Menten, and stiff target-mediated drug disposition / **TMDD** models) in [`src/niceode/diffeqs.py`](src/niceode/diffeqs.py). Users can define custom `PKBaseODE` differential equations directly in Python/JAX.
- **Flexible Residual Error & Random-Effects Parameterizations**: Supports additive, proportional, combined, exponential, and group-stratified residual error models, plus diagonal and full covariance ($\Omega$) matrices via the `PKBaseODE` / `CompartmentalModel` API.
- **Asymptotic Inference, Outer Hessians & Diagnostics**: Step-size-free analytic and hybrid outer Hessians ($\mathbf{H}_{\text{outer}}$), exact observed Fisher information ($\mathbf{R}^{-1}$), Huber-White sandwich ($\mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$) standard errors, Wald and transformed confidence intervals, and local **MLflow** / **TensorBoard** experiment tracking.
- **Automated Covariate Selection & Bilevel Meta-Learning**: Replaces heuristic stepwise covariate modeling (SCM) with Empirical Bayes **MacKay Automatic Relevance Determination (ARD)** / **Fast Sparse Bayesian Learning (Fast SBL)**, hierarchical super-subject site pooling, and exact adjoint IFT bilevel hyperparameter optimization.
- **Bayesian Hierarchical ODE Modeling (Legacy / Experimental)**: Includes **PyMC** and **NumPyro** MCMC utilities in [`src/niceode/pymc_utils.py`](src/niceode/pymc_utils.py), while primary development focuses on the JAX Frequentist NLME stack.

---

## Getting Started

### Prerequisites

- **Docker** (Docker Engine or Docker Desktop)
- **VS Code** with the **Dev Containers** extension
- *(Optional)* NVIDIA GPU + container runtime for CUDA-accelerated JAX

End users do **not** need to clone or build a separate base-image repository. The prebuilt `ghcr.io/niceode-llc/*` images referenced in [`docker-compose.runtime.yml`](docker-compose.runtime.yml) already bundle the full Python and R scientific stack (including `nlmixr2`).

### Dev Container Setup

1. Clone this repository.
2. Copy `.env.example` to `.env` (see [Startup, `.env` & Runtime Environment Configuration](#startup-env--runtime-environment-configuration) for all configurable ports, tags, and runtime defaults):
   ```bash
   cp .env.example .env
   ```
3. Open the repository folder in VS Code, open the Command Palette (`Ctrl+Shift+P`), and run **Dev Containers: Rebuild and Reopen**.
4. On container startup, [`.devcontainer/post-start.sh`](.devcontainer/post-start.sh) automatically syncs any incremental `poetry install` and `renv::restore` updates (logged to `.devcontainer/post-start.log`).

### Environment Persistence, Editable Source & Telemetry

- **Editable Package**: `niceode` is installed via Poetry in editable mode from [`src/niceode/`](src/niceode/). Edits to ODE definitions (e.g., [`src/niceode/diffeqs.py`](src/niceode/diffeqs.py)) or solver code take effect immediately without reinstalling.
- **Persistent Packages**: You can install or update Python packages (`poetry add <pkg>`) or R packages in the running container; your environment changes persist across sessions until you rebuild the container from scratch.
- **Local Telemetry**: [`docker-compose.runtime.yml`](docker-compose.runtime.yml) runs MLflow (backed by Postgres) and TensorBoard bound locally on `127.0.0.1` (`5001` and `8791` by default). Experienced users (or those using coding agents such as `agy` or Claude Code) can forward/pipe these services remotely if needed; dedicated remote-ready container builds are planned for the future.
- **Maintainer Note**: The separate `ode-cude-container` repository is only needed by maintainers rebuilding the base `ghcr.io/niceode-llc/*` images.

---

## Environment Features & Dev Container Guide

### Why Dev Containers?
[VS Code Dev Containers](https://code.visualstudio.com/docs/devcontainers/containers) run your editor's backend, terminal, and language runtimes inside Docker containers defined by [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) and [`docker-compose.runtime.yml`](docker-compose.runtime.yml). This gives you a reproducible, GPU-ready scientific computing stack without installing Python, R, Julia, CUDA, or Postgres directly on your host OS.

- **Key Commands**:
  - `Ctrl+Shift+P` → **Dev Containers: Rebuild and Reopen**: Start or refresh the dev container environment.
  - `Ctrl+Shift+P` → **Dev Containers: Reopen Folder Locally**: Return VS Code to your host filesystem.
  - `docker compose -f docker-compose.runtime.yml down` (run on host): Stop all services cleanly without removing persistent data volumes.

### Pre-Installed Container Utilities
The `dev` container ships with a full multi-language scientific and CLI toolkit:
- **Python & Packaging**: `python3.13`, `poetry`, `uv`, `pytest`, `ruff`, plus JAX (with CUDA support), Diffrax, SciPy, PyMC, NumPyro, and MLflow.
- **Scientific Runtimes**: `R` (with `renv`, `nlmixr2`, and `radian` cli), `julia`, and `quarto`.
- **Search, Files & Shell**: `git`, `rg` (ripgrep), `fdfind`, `batcat`, `eza`, `zoxide`, `fzf`, `tree`, `jq`, `tmux`, `htop`, `curl`, `wget`.
- **GPU & Telemetry**: `nvidia-smi` (with CUDA tools in `/usr/local/cuda/bin`), `mlflow` UI/server, and TensorBoard.

### Data Persistence, Backups & Safe Usage
Know where your data lives before rebuilding or pruning Docker resources:
- **Repository & Analysis Files** (`.:/workspaces/PK-Analysis`): Bind-mounted directly from your host's cloned folder. Anything saved here lives on your host disk and **persists across container rebuilds**. Back it up normally via Git or host backups.
- **MLflow, Postgres & Agent State** (`postgres_data`, `mlflow_artifacts`, `agy_data` in [`docker-compose.runtime.yml`](docker-compose.runtime.yml)): Stored in named Docker volumes. They **persist across restarts and `docker compose down`**, but are **permanently deleted if you run `docker compose down -v` or prune unused volumes**. *(Automated backup/export tooling for these volumes is a planned future feature.)*
  - Manual backups are generally not necessary, but if you want an external copy from the host you can use `docker cp` (and `pg_dump` for the live Postgres DB):
    ```bash
    docker cp pk_analysis_dev_env:/mlflow/artifacts ./mlflow_artifacts_backup
    docker cp pk_analysis_dev_env:/home/vscode/.gemini/antigravity-cli ./agy_data_backup
    docker exec pk_analysis_mlflow_db pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB" > mlflow_db_backup.sql
    ```
- **Ad-Hoc Package Installs**: Packages added inside the running container (e.g., via `poetry add` or R's `install.packages`) persist across restarts until you rebuild the container from scratch; commit `pyproject.toml`/`poetry.lock` or `renv.lock` changes to make them permanent.

### Startup, `.env` & Runtime Environment Configuration

#### 1. Post-Start Lifecycle
Every time the container starts, [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) runs [`.devcontainer/post-start.sh`](.devcontainer/post-start.sh) and tees output to `.devcontainer/post-start.log`:
- Runs `poetry install` against [`pyproject.toml`](pyproject.toml) / [`poetry.lock`](poetry.lock) (connecting to the pre-populated Poetry venv in `/opt/poetry-venvs/`).
- Runs `R -e 'renv::restore(exclude = "spatial", prompt = FALSE)'` against [`renv.lock`](renv.lock).

#### 2. `.env` Settings (From [`.env.example`](.env.example))
The host-side `.env` file configures Docker Compose service images, local ports, and database credentials in [`docker-compose.runtime.yml`](docker-compose.runtime.yml):
- **Image Tags**: `DEV_IMAGE_TAG` (`ghcr.io/niceode-llc/cuda-py:...`), `MLFLOW_IMAGE_TAG` (`ghcr.io/niceode-llc/mlflow-postgres:...`), `TENSORBOARD_IMAGE_TAG` (`ghcr.io/niceode-llc/tensorboard:...`), and `GEMMA_IMAGE_TAG` (optional local LLM container).
- **Local Host Ports** (bound to `127.0.0.1`):
  - `MLFLOW_HOST_PORT=5001` (forwards to container port `5000`)
  - `TENSORBOARD_HOST_PORT=8791` and `TENSORBOARD_GRPC_PORT=50051`
- **MLflow Postgres Credentials & Tokens**: `POSTGRES_DB=mlflow_db`, `POSTGRES_USER=mlflow_user`, `POSTGRES_PASSWORD`, `DB_HOST=db`, `DB_PORT=5432`, and `HF_TOKEN` (optional Hugging Face token).

#### 3. Container Linux Environment Variables (Not Exposed in `.env`)
Inside the `dev` container, additional runtime defaults are defined via [`docker-compose.runtime.yml`](docker-compose.runtime.yml) (`services.dev.environment`), `/etc/environment`, and `/etc/profile.d/`:

| Variable | Default Value | Purpose | Should You Change It? / Why? |
| :--- | :--- | :--- | :--- |
| `JAX_PLATFORMS` | `cpu` | Default JAX backend. | **Sometimes** — `cpu` is faster for small/medium ODE cohorts due to GPU kernel launch overhead; switch to `cuda` for large-batch `vmap` / multi-seed GPU runs. |
| `JAX_ENABLE_X64` | `True` | Enables 64-bit (`float64`) precision in JAX. | **No** — keep `True`. Stiff ODE sensitivities, 2nd/3rd-order jets, and Hessian inversions require `float64` precision. |
| `MLFLOW_TRACKING_URI` | `http://mlflow-server:5000` | Internal Docker network URI for MLflow. | **Usually no** — only change if pointing NiceODE to an external/remote MLflow server. |
| `POETRY_VIRTUALENVS_PATH` | `/opt/poetry-venvs` | Location of prebuilt Poetry virtualenvs (`POETRY_VIRTUALENVS_IN_PROJECT=false`; on `PATH` via `/etc/profile.d/project_poetry_env.sh`). | **No** — changing this disconnects Poetry from the pre-populated image virtualenv. |
| `RENV_PROJECT` | `/workspaces/PK-Analysis` | Active `renv` project root (with `R_PROFILE_USER`, `R_LIBS_USER=/home/vscode/R/library`, `RENV_PATHS_CACHE=/opt/renv/cache`). | **No** — ties R and `nlmixr2` to the pre-cached `renv` library inside the container. |
| `NVIDIA_VISIBLE_DEVICES` | `all` | Exposes host NVIDIA GPUs (`CUDA_VERSION=12.4.1`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`). | **Rarely** — set to a specific GPU index (e.g., `0`) only on multi-GPU hosts to isolate a device. |

#### 4. How to Override Environment Variables (System vs. Script Level)

- **System / Container Level (Persists Across Sessions Until Full Container Rebuild)**:
  - Append exports to `~/.bashrc` (for interactive shells) or edit `/etc/environment` inside the container:
    ```bash
    echo 'export JAX_PLATFORMS=cuda' >> ~/.bashrc
    source ~/.bashrc
    ```
  - *To persist across full container rebuilds*, edit the `services.dev.environment` block in [`docker-compose.runtime.yml`](docker-compose.runtime.yml).
- **Per-Command / CLI Level**:
  ```bash
  JAX_PLATFORMS=cuda poetry run python examples/meta_learning_ard_and_bilevel.py
  ```
- **Script / Notebook Level (Must Run Before Importing or Initializing JAX)**:
  ```python
  import os
  os.environ["JAX_PLATFORMS"] = "cuda"  # or "cpu"
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # optional: disable 75% GPU VRAM preallocation

  import jax
  jax.config.update("jax_enable_x64", True)
  ```

---

## Examples & Verified Usage

### Minimal Python Example (1-Compartment Oral PK with Exact FOCE-I)

```python
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.utils import AdditiveError, CompartmentalModel, PopulationCoefficient, ProportionalError

model = CompartmentalModel(
    model_name="theoph_exact_focei",
    pk_model_class=[OneCompartmentAbsorption],
    population_coeff=[
        PopulationCoefficient("ka", optimization_init_val=1.5, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.5),
        PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
        PopulationCoefficient("vd", optimization_init_val=30.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
    ],
    model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
    model_error_sigma_prop=[ProportionalError(optimization_init_val=0.15)],
    dep_var_cols=["DV"],
    dep_var_cols_src=["DV"],
    ode_t0_cols=[["IC_0", "AMT"]],
    groupby_col="ID",
    time_col="TIME",
    exact_focei=True,
)
model.fit2(df, perform_fit=True)
print(model.fit_result_.param_summary)
```

### Walkthroughs & Test References

- Most legacy notebooks in [`examples/`](examples/) (`theoph_FO.ipynb`, `theoph_FOCE_fdx.ipynb`, `theoph_hierarchical.ipynb`, `debug_multiple_hierarchy.ipynb`) are **out of date**.
- [`examples/meta_learning_ard_and_bilevel.py`](examples/meta_learning_ard_and_bilevel.py) is the most recent walkthrough, though it may still require minor adjustments following recent refactors.
- For the most up-to-date, verified usage patterns, see [`tests/`](tests/) (especially [`tests/regression/`](tests/regression/)).

---

## Testing

The `pytest` suite in [`tests/`](tests/) uses markers defined in [`pyproject.toml`](pyproject.toml):

```bash
# Fast core regression subset
poetry run pytest -m quick

# Extended solver and objective configuration matrix
poetry run pytest -m extended

# Long-running end-to-end verification (e.g., True Laplace/IFT solves, multi-seed sweeps)
poetry run pytest -m slow
```

---

## Documentation Index

Detailed mathematical, architectural, and configuration guides live in [`docs/`](docs/). Note however that NiceODE is under development. At present I know for certain some of them are not quite aligned with the API. *It is quite useful to point a coding tool such as `agy`, Claude Code etc at the documentation and instruct the system to reconcile the documentation with the API.* 

- **Data & Model Setup**
  - [Data Preparation Guide](docs/data_preparation_guide.md)
  - [Data Modification & Preprocessing Philosophy](docs/data_modification_and_preprocessing_philosophy.md)
  - [Parameterization & Random Effects Conventions](docs/parameterization_and_random_effects_conventions.md)
  - [Error Models & Stratification Guide](docs/error_models_and_stratification_guide.md)
- **Solvers, Objectives & Configuration**
  - [CompartmentalModel Solvers & Optimizers Configuration](docs/compartmental_model_solvers_and_optimizers_configuration.md)
  - [IVP Solver Workers & Augmented Dynamics Architecture](docs/ivp_solver_workers_and_augmented_dynamics_architecture.md)
  - [Sensitivity Order Specification & Solver Dispatch API](docs/sensitivity_order_specification_and_solver_dispatch_api.md)
  - [Tolerance Justification & Design Rationale](docs/tolerance_justification_and_design_rationale.md)
  - [JAX Objective Control Flow & Execution Architecture](docs/jax_objective_control_flow_and_execution_architecture.md)
  - [FOCE-I Algorithm Documentation](docs/focei-algorithm-documentation.md)
  - [Adjoint Seminorms & Curvature Hazards in NLME](docs/adjoint_seminorms_and_curvature_hazards_in_nlme.md)
- **Inference, Stability & Diagnostics**
  - [Confidence Intervals & Asymptotic Inference](docs/confidence_intervals_and_asymptotic_inference.md)
  - [Numerical Stability & Hardening Architecture](docs/numerical_stability_and_hardening_architecture.md)
  - [MLflow Telemetry & Loss Diagnostics Guide](docs/mlflow_telemetry_and_loss_diagnostics_guide.md)
- **Meta-Learning & Architecture**
  - [Meta-Learning & Hyperparameter Optimization Architecture](docs/meta_learning_and_hyperparameter_optimization_architecture.md)
  - [Bilevel Hypergradient Optimizer Hardening & Evolution](docs/bilevel_hypergradient_optimizer_hardening_and_evolution.md)
  - [Optimizer Geometry & Tolerance Conflict in Meta-Learning](docs/optimizer_geometry_and_tolerance_conflict_in_meta_learning.md)
  - [Covariate Selection Philosophy: MacKay ARD vs. L1/L2 & SCM](docs/covariate_selection_philosophy_mackay_ard_vs_l1_l2_and_scm.md)
  - [Parameter Budget in NLME](docs/parameter-budget-nlme.md)
  - [`nlmixr2` vs. NiceODE Architectural Comparison](docs/nlmixr2_vs_niceode_architectural_comparison.md)

---

## Future Features & Roadmap

Planned capabilities include:

- **Stage 7 — Non-Gaussian Outcomes**: Bernoulli/Binomial, Poisson, and Ordered Categorical models powered by the True Laplace engine.
- **Stage 8 — Clinical Workflow Expansions**: M3 BLQ (Below Limit of Quantification) censoring and zero-order IV infusions.
- **End-to-End JIT Meta-Learning**: Migrating outer and doubly-outer meta-learning loops from NumPy/SciPy to pure JAX/Optimistix.
- **IOV & Diagnostics Enhancements**: Custom visit-level IOV resets, non-bootstrap confidence intervals for typical and individual predictions, and PyMC/Margossian (2020) hybrid MCMC integration.
- **Deployment & Telemetry**: Remote-ready MLflow/TensorBoard container builds, optional MLflow-free execution, and standalone `pip`-installable packaging.

---

## Repository Structure

```text
├── src/niceode/          # Core editable Python package (models, JAX/Diffrax solvers, inference, meta-learning)
├── docs/                 # MkDocs site and API reference documentation
├── tests/                # Unit, integration, numerical hardening, and regression test suites
├── data/                 # Standard sample and benchmark datasets
├── .devcontainer/        # Dev Container configuration and post-start setup
├── docker-compose.runtime.yml
└── pyproject.toml
```

---

## Citation & Manuscript

If you use NiceODE in academic or scientific work, please cite our article in the *Journal of Pharmacokinetics and Pharmacodynamics* ([DOI: 10.1007/s10928-026-10068-1](https://doi.org/10.1007/s10928-026-10068-1)):

> Brady, K. J. (2026). Exact FOCE-I optimization on stiff manifolds via differentiable programming in JAX. *Journal of Pharmacokinetics and Pharmacodynamics*, 53(6), 63. https://doi.org/10.1007/s10928-026-10068-1

```bibtex
@article{Brady2026,
  author  = {Brady, Kelley Joseph},
  title   = {Exact {FOCE-I} optimization on stiff manifolds via differentiable programming in {JAX}},
  journal = {Journal of Pharmacokinetics and Pharmacodynamics},
  year    = {2026},
  volume  = {53},
  number  = {6},
  pages   = {63},
  issn    = {1573-8744},
  doi     = {10.1007/s10928-026-10068-1},
  url     = {https://doi.org/10.1007/s10928-026-10068-1}
}
```

---

## License & Contact

Copyright (C) 2026 Kelley Brady / NiceODE.

NiceODE's source code ([`src/niceode/`](src/niceode/)), tests, examples, and documentation are licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE) for the full text. This license applies only to the NiceODE codebase and related project files, **not** to the underlying computing/container environment or third-party tools and packages bundled in the container images.

- **Academia**: If you are using NiceODE in academic research and would like a demo or guidance, feel free to reach out.
- **Commercial Applications**: Commercial use is governed by the AGPL license; contact the author if you are interested in a demo, integration support, or a consulting arrangement.

**Contact**: niceode@protonmail.com

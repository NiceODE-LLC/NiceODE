# NiceODE

Welcome to the documentation for **NiceODE** (`niceode`), a JAX-accelerated Python library for Nonlinear Mixed-Effects (NLME) ordinary differential equation (ODE) modeling and pharmacokinetic/pharmacodynamic (PK/PD) analysis.

[![CI Docs](https://github.com/NiceODE-LLC/NiceODE/actions/workflows/docs.yml/badge.svg)](https://github.com/NiceODE-LLC/NiceODE/actions/workflows/docs.yml)
[![Python Version](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/)
[![Documentation Status](https://img.shields.io/badge/docs-GitHub%20Pages-green.svg)](https://docs.niceode.org)

---

## Overview

`niceode` integrates systems of ODEs via **Diffrax** and **JAX**, parameterizing population fixed effects, covariate relationships, between-subject and inter-occasion random effects, and residual error models. Models are fitted using First-Order Conditional Estimation with Interaction (FOCE-I) Laplace approximation with exact implicit function theorem (IFT) hypergradients or forward sensitivity jets.

### Key Highlights

- **JAX + Diffrax ODE Integration**: Vectorized, differentiable IVP solvers with configurable tolerances, adjoint seminorms, and compositional sensitivity jets (`niceode.tolerances`, `niceode.compositional_jet_solver`).
- **FOCE-I & Asymptotic Inference**: Bilevel inner/outer optimization with robust Hessian conditioning, sandwich/outer-Hessian confidence intervals, and empirical Bayes / MacKay regularization (`niceode.fit_result`, `niceode.meta_learning`).
- **Static API Documentation via Griffe**: Reference docs extracted directly from source AST without importing CUDA/JAX extensions at build time.
- **LaTeX Math Rendering**: Native support for inline and display equations rendered via version-pinned MathJax v3.2.2.

---

## Installation

Install project dependencies with Poetry:

```bash
git clone https://github.com/NiceODE-LLC/NiceODE.git
cd NiceODE
poetry install
```

Or to install only the documentation toolchain locally:

```bash
poetry install --only docs --no-root
```

---

## Quickstart

Define and fit a one-compartment oral PK model using `CompartmentalModel`, `PopulationCoefficient`, residual error specifications (`AdditiveError`, `ProportionalError`), and a built-in ODE template from `niceode.diffeqs`:

```python
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    PopulationCoefficient,
    ProportionalError,
)

# `df` is a longitudinal pandas DataFrame with columns:
#   SUBJID : subject identifier
#   TIME   : elapsed time (t >= 0, sorted ascending per subject)
#   AMT    : initial oral dose at t = 0 (gut compartment)
#   IC_0   : initial central compartment mass at t = 0 (typically 0.0)
#   DV     : observed concentration (np.nan on dose-only rows)
model = CompartmentalModel(
    model_name="one_comp_absorption",
    pk_model_class=OneCompartmentAbsorption,
    groupby_col="SUBJID",
    time_col="TIME",
    dose_col="AMT",
    dep_var_cols="DV",
    ode_t0_cols=["IC_0", "AMT"],  # [central_mass, gut_mass] at t = 0
    population_coeff=[
        PopulationCoefficient(
            "ka",
            optimization_init_val=1.5,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
    ],
    model_error_sigma=AdditiveError(optimization_init_val=0.1),
    model_error_sigma_prop=ProportionalError(optimization_init_val=0.1),
    optimization_phase="standard",
    log_to_mlflow=False,
)

# Fit via FOCE-I and compute post-fit standard errors, CIs, and diagnostics
model.fit2(df)

# Inspect formatted parameter estimates and generate PRED / IPRED profiles
param_table = model.format_parameter_table()
pred_df = model.predict()
```

### Mathematical Formulation

In FOCE-I NLME estimation, the individual conditional mode $\hat{\eta}_i(\theta)$ minimizes the joint negative log-likelihood for subject $i$:

$$
\hat{\eta}_i(\theta) = \arg\min_{\eta_i} \left[ -\log p(y_i \mid \eta_i, \theta) - \log p(\eta_i \mid \Omega) \right]
$$

and the Laplace approximation to the marginal $-2\log L(\theta)$ incorporates the curvature of the inner objective via the Hessian $H_i(\theta, \hat{\eta}_i)$.

---

## Local Preview

To start a live-reloading documentation server locally:

```bash
poetry run mkdocs serve
```

Next, explore the full [API Reference](reference/api.md).

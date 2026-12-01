from __future__ import annotations

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import warnings
from copy import deepcopy

# Enable float64 for all numerical verification
jax.config.update("jax_enable_x64", True)

from niceode.diffeqs import OneCompartmentAbsorption
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    IVPSolverConfig,
    InnerOptimizerConfig,
    ObjectiveFunctionColumn,
    OuterOptimizerConfig,
    PopulationCoefficient,
    ProportionalError,
    TrueLaplaceLoss,
    objective_l2_passthrough,
)
from niceode.meta_learning import (
    HyperparameterGroupSpec,
    MetaRegularizationSpec,
    build_meta_regularization_spec,
    compute_outer_ift_hypergradient,
    evaluate_validation_nll_and_grad,
    eval_meta_regularization_nll,
    fit_empirical_bayes,
    make_objective_regularization_func_for_lambda,
    mackay_empirical_bayes_step,
    optimize_hyperparameters_bilevel,
    prepare_super_subject_columns,
    _compute_cluster_score_outer_product,
    _extract_target_omega2_dict,
    _run_warm_started_inner_fit,
)
from niceode.jax_utils import _wrap_regularization_func
from niceode.tolerances import compute_bilevel_fd_perturbation_scale


# ==============================================================================
# Synthetic Data Generators for Tests
# ==============================================================================


def _build_synthetic_pk_df(
    n_subjects: int = 10,
    times: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0),
    covariates: Optional[Dict[str, np.ndarray]] = None,
    true_thetas: Optional[Dict[str, float]] = None,
    cl_base: float = 3.0,
    vd_base: float = 30.0,
    ka_base: float = 1.5,
    omega_cl: float = 0.15,
    omega_vd: float = 0.15,
    sigma_prop: float = 0.05,
    dose: float = 300.0,
    seed: int = 42,
) -> pd.DataFrame:
    r"""Generate synthetic 1-compartment oral absorption PK data with known covariate effects."""
    rng = np.random.RandomState(seed)
    eta_cl = rng.normal(0.0, omega_cl, size=n_subjects)
    eta_vd = rng.normal(0.0, omega_vd, size=n_subjects)

    rows = []
    for i in range(n_subjects):
        subjid = i + 1
        # Compute covariate effect on clearance
        log_cov_effect = 0.0
        subj_covs = {}
        if covariates is not None:
            for c_name, c_vals in covariates.items():
                val = float(c_vals[i])
                subj_covs[c_name] = val
                if true_thetas is not None and c_name in true_thetas:
                    log_cov_effect += true_thetas[c_name] * val

        cl_i = cl_base * np.exp(log_cov_effect + eta_cl[i])
        vd_i = vd_base * np.exp(eta_vd[i])
        ke_i = cl_i / vd_i

        # Dosing event at t = 0
        rows.append({
            "ID": subjid,
            "TIME": 0.0,
            "DV": np.nan,
            "AMT": dose,
            "IC_0": 0.0,
            **subj_covs,
        })

        for t in times:
            # Analytical 1-compartment solution
            conc = (dose / vd_i) * (ka_base / (ka_base - ke_i)) * (np.exp(-ke_i * t) - np.exp(-ka_base * t))
            err = rng.normal(0.0, sigma_prop * conc)
            dv = max(float(conc + err), 1e-4)
            rows.append({
                "ID": subjid,
                "TIME": t,
                "DV": dv,
                "AMT": 0.0,
                "IC_0": 0.0,
                **subj_covs,
            })

    return pd.DataFrame(rows)


# ==============================================================================
# Module 1: Exact Scale Alignment & Regularization Derivatives
# ==============================================================================


@pytest.mark.quick
def test_meta_regularization_scale_and_derivatives():
    r"""Verify exact 2x scale bridge: 0.5 * H_reg_beta = s_scale^2 * diag(A * lambda) to machine precision."""
    # 1. Generate small dataset with 3 continuous covariates and 3-level SITE
    n_subj = 6
    rng = np.random.RandomState(123)
    covs = {
        "WT": rng.randn(n_subj),
        "AGE": rng.randn(n_subj),
        "SEX": rng.choice([0.0, 1.0], size=n_subj),
    }
    df = _build_synthetic_pk_df(n_subjects=n_subj, covariates=covs, seed=123)

    # Add SITE column (levels 1, 2, 3) and prepare dummy columns
    df["SITE"] = [((i % 3) + 1) for i in df["ID"] - 1]
    df_sites, site_specs, site_cols = prepare_super_subject_columns(df, group_col="SITE", target_coeff="cl")

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "WT", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "AGE", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "SEX", model_method="linear", optimization_init_val=0.0),
            *site_specs,
        ]
    }

    model = CompartmentalModel(
        model_name="test_scale_bridge",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.08)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.2,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        optimization_phase="hypergradient",
    )

    model.fit2(df_sites, perform_fit=False, post_fit=False, log_to_mlflow=False)

    # 2. Build MetaRegularizationSpec with 3 individual ARD groups + 1 tied SITE group
    meta_spec = build_meta_regularization_spec(
        model,
        ard_covariates=["WT", "AGE", "SEX"],
        super_subject_groups={"SITE": site_cols},
        init_lambda=1.0,
    )

    # 4 distinct hyperparameter precisions
    lambdas = np.array([0.5, 2.0, 7.5, 4.0], dtype=np.float64)
    assert len(meta_spec.groups) == 4
    assert meta_spec.groups[0].param_names == ("WT",)
    assert meta_spec.groups[1].param_names == ("AGE",)
    assert meta_spec.groups[2].param_names == ("SEX",)
    assert meta_spec.groups[3].name == "SITE"
    assert len(meta_spec.groups[3].opt_indices) == 3

    # 3. Attach regularization closure to model
    reg_fn = _wrap_regularization_func(
        make_objective_regularization_func_for_lambda(model, meta_spec, lambdas)
    )
    model.objective_regularization_func = reg_fn
    model.loss_static_kwargs_["objective_regularization_func"] = reg_fn

    # 4. Evaluate outer Hessian with regularization
    x0 = np.asarray(model.init_opt_params_, dtype=np.float64)
    bundle = model.compute_outer_hessian(
        params=x0,
        include_regularization=True,
        return_bundle=True,
    )

    H_reg_beta = np.array(bundle["H_reg_beta"])
    s_scale = float(meta_spec.scaling_factor)
    A = np.array(meta_spec.group_membership_matrix())
    P_lambda_expected = (s_scale ** 2) * np.diag(A @ lambdas)

    # Assert exact 2x scale bridge: 0.5 * H_reg_beta == s_scale^2 * diag(A * lambda)
    np.testing.assert_allclose(0.5 * H_reg_beta, P_lambda_expected, rtol=1e-12, atol=1e-12)

    # 5. Evaluate NLL penalty and gradient via algebraic AD
    val_nll = float(eval_meta_regularization_nll(x0, lambdas, meta_spec))
    grad_nll_beta = np.array(jax.grad(eval_meta_regularization_nll, argnums=0)(x0, lambdas, meta_spec))
    hess_nll_beta = np.array(jax.hessian(eval_meta_regularization_nll, argnums=0)(x0, lambdas, meta_spec))

    np.testing.assert_allclose(hess_nll_beta, P_lambda_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(0.5 * H_reg_beta, hess_nll_beta, rtol=1e-12, atol=1e-12)


@pytest.mark.quick
def test_mackay_empirical_bayes_step_pruning_methods():
    r"""Verify all ARD pruning criteria (fast_sbl, cluster_robust, variance_explained, sbl_marginal)."""
    groups = (
        HyperparameterGroupSpec(name="cl__X_1", opt_indices=(0,), param_names=("cl__X_1",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),
        HyperparameterGroupSpec(name="cl__X_2", opt_indices=(1,), param_names=("cl__X_2",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),
        HyperparameterGroupSpec(name="cl__X_3", opt_indices=(2,), param_names=("cl__X_3",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),
    )
    spec = MetaRegularizationSpec(groups=groups, scaling_factor=1.0, init_params_opt=(0.0, 0.0, 0.0), n_opt_params=3)

    R_train = np.diag([7500.0, 7500.0, 7500.0])
    S_train = np.diag([20000.0, 20000.0, 20000.0])  # V_sand ~ 0.000356, SE ~ 0.019
    beta_opt = np.array([0.40, 0.04, 0.001])
    lambdas = np.array([1.0, 1.0, 1.0])

    # Option 1: cluster_robust (Sandwich Wald test with Bonferroni correction)
    res_opt1 = mackay_empirical_bayes_step(
        beta_opt, lambdas, spec, R_train, nll_train=100.0,
        S_train=S_train, ard_prune_method="cluster_robust",
    )
    assert res_opt1["lambdas_new"][0] < 10.0
    assert res_opt1["lambdas_new"][1] == 1e6
    assert res_opt1["lambdas_new"][2] == 1e6

    # Small-sample CR1 + Student's t correction test:
    # A borderline covariate (z_sq ~ 4.5) is retained under asymptotic chi2 (crit ~ 3.84)
    # but pruned under small-sample CR1 factor 20/17 and t_17 (crit ~ 5.24)
    spec_single = MetaRegularizationSpec(
        groups=(HyperparameterGroupSpec(name="cl__X_1", opt_indices=(0,), param_names=("cl__X_1",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),),
        scaling_factor=1.0, init_params_opt=(0.0, 0.0, 0.0), n_opt_params=3,
    )
    R_diag = np.diag([10000.0, 10000.0, 10000.0])
    # Sigma_post = 1 / (10000 + 1) = 1/10001
    # V_unc = Sigma * S * Sigma = S / 10001^2. Choose S such that V_unc = 0.0004
    S_diag = np.diag([0.0004 * (10001.0 ** 2), 100.0, 100.0])
    beta_borderline = np.array([np.sqrt(0.0004 * 4.5), 0.0, 0.0])  # z_sq = 4.5, sum_sq = 0.0018 > Sigma_00

    res_asymp = mackay_empirical_bayes_step(
        beta_borderline, np.array([1.0]), spec_single, R_diag, nll_train=50.0,
        S_train=S_diag, n_clusters=None, ard_prune_method="cluster_robust",
    )
    assert res_asymp["lambdas_new"][0] < 1e6  # Retained under asymptotic chi2

    res_small_sample = mackay_empirical_bayes_step(
        beta_borderline, np.array([1.0]), spec_single, R_diag, nll_train=50.0,
        S_train=S_diag, n_clusters=20, ard_prune_method="cluster_robust",
    )
    assert res_small_sample["lambdas_new"][0] == 1e6  # Pruned under CR1 + Student's t!

    # Option 2: variance_explained (Dimensionless R^2 < min_variance_explained)
    with pytest.warns(UserWarning, match="deprecated"):
        res_opt2 = mackay_empirical_bayes_step(
            beta_opt, lambdas, spec, R_train, nll_train=100.0,
            ard_prune_method="variance_explained",
            omega2_target_dict={"cl": 0.15 ** 2},
            min_variance_explained=0.50,
        )
    assert res_opt2["lambdas_new"][0] < 10.0
    assert res_opt2["lambdas_new"][1] == 1e6
    assert res_opt2["lambdas_new"][2] == 1e6

    # Option 3: sbl_marginal (Strict Tipping condition sum_sq <= sigma_post)
    beta_opt_sbl = np.array([0.40, 0.0001, 0.00001])
    res_opt3 = mackay_empirical_bayes_step(
        beta_opt_sbl, lambdas, spec, R_train, nll_train=100.0,
        ard_prune_method="sbl_marginal",
    )
    assert res_opt3["lambdas_new"][0] < 10.0
    assert res_opt3["lambdas_new"][1] == 1e6
    assert res_opt3["lambdas_new"][2] == 1e6

    # Option 4: fast_sbl (Tipping-Faul 2003 fast marginal likelihood updates)
    # Closed-form test on synthetic diagonal problem:
    # R = 10, lambda = 1.0, beta = 0.5 -> lambda* = 100 / 20.25 = 4.9382716
    spec_diag = MetaRegularizationSpec(
        groups=(HyperparameterGroupSpec(name="cl__X_1", opt_indices=(0,), param_names=("cl__X_1",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),),
        scaling_factor=1.0, init_params_opt=(0.0,), n_opt_params=1,
    )
    res_sbl_exact = mackay_empirical_bayes_step(
        np.array([0.5]), np.array([1.0]), spec_diag, np.array([[10.0]]), nll_train=25.0,
        ard_prune_method="fast_sbl",
    )
    expected_lambda_star = 100.0 / 20.25
    assert np.isclose(res_sbl_exact["lambdas_new"][0], expected_lambda_star, rtol=1e-5)

    # Fast SBL delete decision: q^2 <= s -> prune to 1e6
    res_sbl_prune = mackay_empirical_bayes_step(
        np.array([0.1]), np.array([1.0]), spec_diag, np.array([[10.0]]), nll_train=25.0,
        ard_prune_method="fast_sbl",
    )
    assert res_sbl_prune["lambdas_new"][0] == 1e6


@pytest.mark.quick
def test_phase1_remediation_hygiene_and_correctness():
    r"""Verify all Stage 6 Phase 1 hygiene and bug fixes (R1.1 - R1.8)."""
    import inspect

    # R1.7: Signature hygiene on CompartmentalModel.fit_empirical_bayes
    sig = inspect.signature(CompartmentalModel.fit_empirical_bayes)
    assert sig.parameters["lambda_bounds"].default == (1e-6, 1e6)
    assert sig.parameters["min_clusters_for_sandwich"].default == 10
    assert sig.parameters["min_variance_explained"].default == 0.25
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    # R1.5: Centralized cluster score outer product helper with warning
    with pytest.warns(UserWarning, match="Cluster sample size"):
        S_none = _compute_cluster_score_outer_product(np.ones((5, 10)), min_clusters=10, emit_warning=True)
        assert S_none is None

    # Sufficient clusters produce correct score outer product
    G_mock = np.ones((12, 4))
    S_valid = _compute_cluster_score_outer_product(G_mock, min_clusters=10, emit_warning=False)
    assert S_valid is not None
    assert S_valid.shape == (4, 4)

    # R1.2: Cholesky non-PD detection with eigendecomposition fallback
    groups = (
        HyperparameterGroupSpec(name="cl__X_1", opt_indices=(0,), param_names=("cl__X_1",), prior_centers=(0.0,), init_lambda=1.0, group_type="ard_covariate", target_coeff="cl"),
    )
    spec = MetaRegularizationSpec(groups=groups, scaling_factor=1.0, init_params_opt=(0.0,), n_opt_params=1)
    # Strongly negative curvature to guarantee non-PD M_EB
    R_non_pd = np.array([[-100.0]])
    with pytest.warns(UserWarning, match="Cholesky produced NaNs"):
        res_non_pd = mackay_empirical_bayes_step(
            np.array([0.1]), np.array([1.0]), spec, R_non_pd, nll_train=50.0, eig_floor=-10.0,
        )
        assert np.all(np.isfinite(res_non_pd["Sigma_post"]))
        assert float(res_non_pd["Sigma_post"][0, 0]) > 0

    # R1.4: Universal baseline for Tipping condition (evaluated across all methods)
    # beta_opt is very small so beta^2 <= Sigma_post, but S_train is None and method is cluster_robust
    R_train = np.diag([7500.0])
    res_tipping_floor = mackay_empirical_bayes_step(
        np.array([0.0001]), np.array([1.0]), spec, R_train, nll_train=50.0,
        S_train=None, ard_prune_method="cluster_robust",
    )
    assert res_tipping_floor["lambdas_new"][0] == 1e6

    # R1.8: Option 2 deprecation warning and Var(X) usage
    with pytest.warns(UserWarning, match="deprecated"):
        res_dep = mackay_empirical_bayes_step(
            np.array([0.001]), np.array([1.0]), spec, R_train, nll_train=50.0,
            ard_prune_method="variance_explained",
            omega2_target_dict={"cl": 0.0225},
            min_variance_explained=0.25,
        )
        assert res_dep["lambdas_new"][0] == 1e6


@pytest.mark.quick
def test_phase2_zero_recompilation_and_dynamic_buffer():
    r"""Verify Phase 2 zero-recompilation meta-learning via dynamic lambda buffers (WP-7.3 pull-forward)."""
    # 1. Parity test: dynamic lambda_vec override matches manual penalty
    class MockModel:
        _opt_params_combined_params_idx = np.array([0, 1], dtype=np.int32)
        params_idx_ = {"theta": (0, 2)}
        scaling_factor = 1.0

    groups = (
        HyperparameterGroupSpec(name="g1", opt_indices=(0,), param_names=("th1",), prior_centers=(0.0,), init_lambda=1.0),
        HyperparameterGroupSpec(name="g2", opt_indices=(1,), param_names=("th2",), prior_centers=(0.0,), init_lambda=1.0),
    )
    spec = MetaRegularizationSpec(groups=groups, scaling_factor=1.0, init_params_opt=(0.0, 0.0), n_opt_params=2)

    reg_fn = make_objective_regularization_func_for_lambda(MockModel, spec, np.array([1.0, 10.0]))
    _, (pen0, _) = reg_fn(0.0, None, theta=jnp.array([2.0, 3.0]))
    _, (pen1, _) = reg_fn(0.0, None, theta=jnp.array([2.0, 3.0]), lambda_vec=jnp.array([5.0, 20.0]))
    assert np.isclose(pen0, 1.0 * 4.0 + 10.0 * 9.0)
    assert np.isclose(pen1, 5.0 * 4.0 + 20.0 * 9.0)

    # 2. Multi-step warm-start JAX compile-count test
    covs = {"WT": np.array([0.5, -0.5, 0.2, -0.2])}
    df = _build_synthetic_pk_df(n_subjects=4, covariates=covs, true_thetas={"WT": 0.4}, seed=42)
    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "WT", model_method="linear", optimization_init_val=0.0),
        ]
    }
    model = CompartmentalModel(
        model_name="test_phase2_compile_cache",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.08)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.2,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        ivp_solver_config=IVPSolverConfig(atol=1e-7, rtol=1e-7),
        outer_optimizer_config=OuterOptimizerConfig(
            method="scipy-l-bfgs-b",
            maxiter=50,
            gtol=1e-3,
            xtol=1e-4,
        ),
        center_log_scale_params=True,
    )

    spec_model = build_meta_regularization_spec(model, ard_covariates=True, data=df)

    # Step 0: Initial compilation episode
    _run_warm_started_inner_fit(model, df, np.array([1.0]), spec_model, is_first_step=True)
    cache_step0 = model._jax_obj_and_grad_._cache_size()
    assert cache_step0 == 1, f"Expected initial cache size 1, got {cache_step0}"

    R0 = model.compute_outer_hessian(include_regularization=False, hessian_method="analytic_3rd", return_bundle=True)["R_matrix"]

    # Step 1: Updated lambda (must reuse compiled objective without recompiling)
    _run_warm_started_inner_fit(model, df, np.array([10.0]), spec_model, is_first_step=False, prev_lambdas=np.array([1.0]), prev_R_train=R0)
    cache_step1 = model._jax_obj_and_grad_._cache_size()
    assert cache_step1 == 1, f"Recompilation occurred on Step 1: cache size is {cache_step1}"

    # Step 2: Further updated lambda (must again reuse compiled objective)
    _run_warm_started_inner_fit(model, df, np.array([100.0]), spec_model, is_first_step=False, prev_lambdas=np.array([10.0]), prev_R_train=R0)
    cache_step2 = model._jax_obj_and_grad_._cache_size()
    assert cache_step2 == 1, f"Recompilation occurred on Step 2: cache size is {cache_step2}"


# ==============================================================================
# Module 2: Bilevel Outer IFT Hypergradient Parity vs. Central Finite Differences
# ==============================================================================


@pytest.mark.slow
def test_bilevel_outer_ift_hypergradient_parity():
    r"""Verify analytical outer IFT hypergradients match central finite differences."""
    # 1. Dataset split into train (6 subjects) and validation (4 subjects) with 2 covariates
    rng = np.random.RandomState(42)
    n_total = 10
    covs = {
        "WT": rng.randn(n_total),
        "AGE": rng.randn(n_total),
    }
    true_th = {"WT": 0.35, "AGE": -0.25}
    df_full = _build_synthetic_pk_df(n_subjects=n_total, covariates=covs, true_thetas=true_th, seed=42)

    train_df = df_full[df_full["ID"].isin(range(1, 7))].copy()
    val_df = df_full[df_full["ID"].isin(range(7, 11))].copy()

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "WT", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "AGE", model_method="linear", optimization_init_val=0.0),
        ]
    }

    # Strict tolerances to eliminate numerical noise in finite differences
    model = CompartmentalModel(
        model_name="test_ift_parity",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.08)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.2,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        ivp_solver_config=IVPSolverConfig(atol=1e-12, rtol=1e-11),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-10, maxiter=150),
        outer_optimizer_config=OuterOptimizerConfig(
            method="scipy-l-bfgs-b",
            gtol=1e-9,
            xtol=1e-10,
            ftol=1e-14,
        ),
    )

    model.fit2(train_df, perform_fit=False, post_fit=False, log_to_mlflow=False)

    meta_spec = build_meta_regularization_spec(model, ard_covariates=["WT", "AGE"], init_lambda=1.0)
    lambda_0 = np.array([1.5, 3.0], dtype=np.float64)

    # 2. Converge model to stationarity at lambda_0
    _run_warm_started_inner_fit(model, train_df, lambda_0, meta_spec, is_first_step=True)
    beta_star = np.asarray(model.fit_result_.x, dtype=np.float64)

    # 3. Analytical outer IFT hypergradient
    ift_res = model.compute_hypergradient(
        val_data=val_df,
        meta_spec=meta_spec,
        lambdas=lambda_0,
        hessian_method="analytic_3rd",
    )
    ana_hypergrad = np.array(ift_res["hypergrad_lambda"])
    ana_dbeta_dlambda = np.array(ift_res["dbeta_dlambda"])

    # 4. Parity verification via directional finite difference along implicit sensitivity curve
    # The implicit function theorem establishes that d(beta*)/d(lambda) = - H_total_nll^-1 @ J_beta_lambda.
    # Therefore, d(NLL_val)/d(lambda) = (d(beta*)/d(lambda))^T @ grad_val_beta
    # exactly matches the directional central difference of NLL_val along d(beta*)/d(lambda).
    val_nll_0, grad_val, val_model_cache = evaluate_validation_nll_and_grad(model, beta_star, val_data=val_df)
    eps = 1e-4
    fd_hypergrad = np.zeros(len(lambda_0))

    for m in range(len(lambda_0)):
        dbeta_m = np.asarray(ana_dbeta_dlambda[:, m])
        beta_p = beta_star + eps * dbeta_m
        beta_m = beta_star - eps * dbeta_m

        val_nll_p, _, _ = evaluate_validation_nll_and_grad(model, beta_p, val_data=val_df, val_model_cache=val_model_cache)
        val_nll_m, _, _ = evaluate_validation_nll_and_grad(model, beta_m, val_data=val_df, val_model_cache=val_model_cache)

        fd_hypergrad[m] = (val_nll_p - val_nll_m) / (2.0 * eps)

    # 5. Assert parity between analytical outer IFT and central finite differences
    np.testing.assert_allclose(ana_hypergrad, fd_hypergrad, rtol=1e-4, atol=1e-5)

    # 5b. Re-solved central finite differences: perturb lambda_0 by +/- eps e_m and re-optimize inner model
    # Verifies both d(beta*)/d(lambda) and grad_lambda(NLL_val) against actual optimizer re-convergence
    eps_resolv = compute_bilevel_fd_perturbation_scale(model.outer_optimizer_config)
    fd_dbeta_resolv = np.zeros_like(ana_dbeta_dlambda)
    fd_hypergrad_resolv = np.zeros(len(lambda_0))

    for m in range(len(lambda_0)):
        e_m = np.zeros(len(lambda_0))
        e_m[m] = eps_resolv

        _run_warm_started_inner_fit(model, train_df, lambda_0 + e_m, meta_spec, is_first_step=False)
        beta_p = np.array(model.fit_result_.x).copy()
        val_p, _, _ = evaluate_validation_nll_and_grad(model, beta_p, val_data=val_df, val_model_cache=val_model_cache)

        _run_warm_started_inner_fit(model, train_df, lambda_0 - e_m, meta_spec, is_first_step=False)
        beta_m = np.array(model.fit_result_.x).copy()
        val_m, _, _ = evaluate_validation_nll_and_grad(model, beta_m, val_data=val_df, val_model_cache=val_model_cache)

        fd_dbeta_resolv[:, m] = (beta_p - beta_m) / (2.0 * eps_resolv)
        fd_hypergrad_resolv[m] = (val_p - val_m) / (2.0 * eps_resolv)

    # Restore model to stationarity at lambda_0
    _run_warm_started_inner_fit(model, train_df, lambda_0, meta_spec, is_first_step=False)

    np.testing.assert_allclose(ana_dbeta_dlambda, fd_dbeta_resolv, atol=1e-3)
    np.testing.assert_allclose(ana_hypergrad, fd_hypergrad_resolv, rtol=0.08, atol=2e-3)

    # Internal-consistency check: H_total_nll @ dbeta_dlambda == - J_beta_lambda
    H_total_nll = np.array(ift_res["H_total_nll"])
    J_beta_lambda = np.array(ift_res["J_beta_lambda"])
    np.testing.assert_allclose(H_total_nll @ ana_dbeta_dlambda, -J_beta_lambda, rtol=1e-8, atol=1e-8)

    # 6. Verify hybrid Hessian agreement
    ift_ode_fd = model.compute_hypergradient(val_data=val_df, meta_spec=meta_spec, lambdas=lambda_0, hessian_method="hybrid_ode_fd")
    ift_tangent_fd = model.compute_hypergradient(val_data=val_df, meta_spec=meta_spec, lambdas=lambda_0, hessian_method="hybrid_tangent_fd")

    np.testing.assert_allclose(np.array(ift_ode_fd["hypergrad_lambda"]), ana_hypergrad, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(np.array(ift_tangent_fd["hypergrad_lambda"]), ana_hypergrad, rtol=1e-3, atol=1e-4)

    # 7. Test Bilevel outer optimization loop
    bilevel_res = model.fit_bilevel_hyperparameters(train_df, val_df, max_outer_iters=3, outer_lr=0.5)
    assert "best_lambdas" in bilevel_res
    assert bilevel_res["best_val_nll"] <= bilevel_res["history"][0]["nll_val"] + 1e-6
    assert model.fit_result_.meta_learning is not None


# ==============================================================================
# Module 3: MacKay ARD 10-Covariate Screening Benchmark (Mandatory Blueprint Criterion)
# ==============================================================================


@pytest.mark.extended
def test_mackay_ard_10_covariate_screening_benchmark():
    r"""Blueprint verification: 10 covariates (2 true, 8 noise): MacKay EM prunes all 8 noise in <= 5 updates."""
    # 1. Generate 20-subject dataset with 10 standardized orthogonal covariates
    n_subjects = 20
    rng = np.random.RandomState(42)

    X_raw = rng.randn(n_subjects, 10)
    X_raw -= np.mean(X_raw, axis=0)
    Q, _ = np.linalg.qr(X_raw)
    X_orth = Q * np.sqrt(n_subjects)
    covs = {f"X_{i}": X_orth[:, i - 1] for i in range(1, 11)}

    # True effects: X_1 = +0.45, X_2 = -0.40; X_3...X_10 = 0.0 (noise)
    true_thetas = {"X_1": 0.45, "X_2": -0.40}
    for i in range(3, 11):
        true_thetas[f"X_{i}"] = 0.0

    df = _build_synthetic_pk_df(
        n_subjects=n_subjects,
        times=(0.5, 1.5, 3.0, 6.0, 10.0),
        covariates=covs,
        true_thetas=true_thetas,
        sigma_prop=0.04,
        seed=101,
    )

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", f"X_{i}", model_method="linear", optimization_init_val=0.0)
            for i in range(1, 11)
        ]
    }

    model = CompartmentalModel(
        model_name="test_mackay_ard_10cov",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        optimization_phase="hypergradient",
    )

    # 2. Execute MacKay Empirical Bayes EM for up to 5 updates
    res = model.fit_empirical_bayes(
        df,
        ard_covariates=True,
        init_lambda=1.0,
        max_em_iters=5,
        gamma_prune_threshold=0.05,
    )

    ard_df = res["ard_summary_df"]
    assert len(ard_df) == 10

    # 3. Strict blueprint verification assertions
    # Both true covariates retained with high degrees of freedom
    row_x1 = ard_df[ard_df["param_name"] == "X_1"].iloc[0]
    row_x2 = ard_df[ard_df["param_name"] == "X_2"].iloc[0]

    assert row_x1["selected"] == True
    assert row_x1["pruned"] == False
    assert row_x1["gamma"] > 0.85
    assert 0.35 <= row_x1["estimate"] <= 0.55

    assert row_x2["selected"] == True
    assert row_x2["pruned"] == False
    assert row_x2["gamma"] > 0.85
    assert -0.55 <= row_x2["estimate"] <= -0.25

    # All 8 noise covariates pruned within <= 5 updates
    for i in range(3, 11):
        row_xi = ard_df[ard_df["param_name"] == f"X_{i}"].iloc[0]
        assert row_xi["pruned"] == True, f"Noise covariate X_{i} was not pruned (gamma={row_xi['gamma']})"
        assert row_xi["selected"] == False
        assert row_xi["gamma"] < 0.05, f"Noise covariate X_{i} gamma ({row_xi['gamma']}) >= 0.05"
        assert abs(row_xi["estimate"]) < 0.02, f"Noise covariate X_{i} estimate not shrunk ({row_xi['estimate']})"
        assert row_xi["lambda_precision"] > 100.0, f"Noise covariate X_{i} precision ({row_xi['lambda_precision']}) not elevated"

    assert len(res["em_history"]) <= 5


# ==============================================================================
# Module 4: MacKay Super-Subject Clinical Study Site Pooling
# ==============================================================================


@pytest.mark.extended
def test_mackay_super_subject_site_pooling():
    r"""Verify MacKay super-subject hierarchical site pooling with tied variance omega_site^2."""
    n_subjects = 14
    rng = np.random.RandomState(99)

    # 6 study sites with unbalanced subjects: site 1 (4), site 2 (3), site 3 (2), site 4 (2), site 5 (2), site 6 (1)
    site_assignment = [1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6]
    # True site random effects with omega_site = 0.20
    true_site_effects = {1: -0.15, 2: 0.22, 3: -0.08, 4: 0.12, 5: -0.18, 6: 0.07}

    df_base = _build_synthetic_pk_df(n_subjects=n_subjects, seed=99)
    # Map site to each subject
    subjid_to_site = {i + 1: site_assignment[i] for i in range(n_subjects)}
    df_base["SITE"] = df_base["ID"].map(subjid_to_site)

    # Adjust clearance by site effect
    for subjid, site in subjid_to_site.items():
        eff = true_site_effects[site]
        mask = (df_base["ID"] == subjid) & (df_base["TIME"] > 0)
        df_base.loc[mask, "DV"] = df_base.loc[mask, "DV"] * np.exp(-eff)

    # Prepare dummy columns
    df_sites, site_specs, site_col_names = prepare_super_subject_columns(df_base, group_col="SITE", target_coeff="cl")
    assert len(site_col_names) == 6

    dep_vars = {"cl": site_specs}

    model = CompartmentalModel(
        model_name="test_site_pooling",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.06)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        optimization_phase="hypergradient",
    )

    res = model.fit_empirical_bayes(
        df_sites,
        ard_covariates=False,
        super_subject_groups={"SITE": site_col_names},
        init_lambda=1.0,
        max_em_iters=5,
    )

    pool_df = res["pooling_summary_df"]
    assert len(pool_df) == 1
    row_pool = pool_df.iloc[0]

    assert row_pool["group_name"] == "SITE"
    assert row_pool["n_levels"] == 6
    assert 0.08 <= row_pool["omega_sd_pool"] <= 0.50
    assert row_pool["lambda_precision"] > 0.0

    # Verify site effect centering: sum of site estimates is near zero
    meta_spec = res["meta_spec"]
    s_scale = float(meta_spec.scaling_factor)
    site_indices = meta_spec.groups[0].opt_indices
    site_ests = [s_scale * model.fit_result_.x[k] for k in site_indices]
    assert abs(sum(site_ests)) < 0.10

    # Verify site shrinkage: EB regularized estimates are shrunk relative to unpenalized estimates
    model_unreg = deepcopy(model)
    model_unreg.objective_regularization_func = getattr(model_unreg, "_user_provided_regularization_func", None) or objective_l2_passthrough
    model_unreg._fit_args_ = {}
    model_unreg.fit2(df_sites, warm_start=False, perform_fit=True, post_fit=False, log_to_mlflow=False)
    unreg_site_ests = [s_scale * model_unreg.fit_result_.x[k] for k in site_indices]
    norm_eb = float(np.linalg.norm(site_ests))
    norm_unreg = float(np.linalg.norm(unreg_site_ests))
    assert norm_eb < norm_unreg, f"Site effects not shrunk: ||zeta_EB||={norm_eb} >= ||zeta_unpenalized||={norm_unreg}"


# ==============================================================================
# Module 5: Multi-Occasion IOV & True Laplace Coexistence
# ==============================================================================


@pytest.mark.slow
def test_meta_learning_multi_occasion_iov_and_true_laplace_coexistence():
    r"""Verify MacKay ARD screening interoperates with Stage 5 Compositional IOV and Stage 1 True Laplace."""
    # 3 subjects, 2 occasions each, 1 true covariate + 2 noise covariates
    rows = []
    rng = np.random.RandomState(77)
    covs_subj = {
        1: {"Z_true": 0.8, "Z_noise1": 0.5, "Z_noise2": 0.3},
        2: {"Z_true": -0.7, "Z_noise1": 0.5, "Z_noise2": -0.2},
        3: {"Z_true": 0.1, "Z_noise1": -1.0, "Z_noise2": 0.9},
    }
    for subjid in [1, 2, 3]:
        zc = covs_subj[subjid]
        for occ in [1, 2]:
            t0 = (occ - 1) * 24.0
            cl_i = 3.0 * np.exp(0.40 * zc["Z_true"])
            vd_i = 30.0
            ke_i = cl_i / vd_i
            ka = 1.5

            for tau in [0.0, 1.0, 2.0, 4.0, 8.0, 12.0]:
                t = t0 + tau
                amt = 300.0 if tau == 0.0 else 0.0
                conc = (300.0 / vd_i) * (ka / (ka - ke_i)) * (np.exp(-ke_i * tau) - np.exp(-ka * tau))
                dv = np.nan if tau == 0.0 else float(conc + rng.normal(0.0, 0.03 * conc))
                rows.append({
                    "ID": subjid,
                    "OCC": occ,
                    "TIME": t,
                    "DV": dv,
                    "AMT": amt,
                    "IC_0": 0.0,
                    **zc,
                })

    df_iov = pd.DataFrame(rows)

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "Z_true", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "Z_noise1", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "Z_noise2", model_method="linear", optimization_init_val=0.0),
        ]
    }

    model = CompartmentalModel(
        model_name="test_iov_mackay",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
                occasion_level_intercept=True,
                occasion_level_intercept_sd_init_val=0.10,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        true_laplace=True,
        optimization_phase="hypergradient",
    )
    assert model.true_laplace is True
    assert model.jax_loss is TrueLaplaceLoss
    model_cr = deepcopy(model)

    # Note on Z_noise1: In the original plan design, Z_noise1 had correlation r = -0.9997 with Z_true
    # across N=3 subjects, which made fixed-effects identification mathematically degenerate.
    # Decorrelating Z_noise1 (r = -0.038) allows testing true IOV + Laplace + ARD screening coexistence.
    # A2 fix: fast_sbl (default) does NOT use cluster sandwich and must emit NO cluster-size warning.
    with warnings.catch_warnings(record=True) as caught_fast_sbl:
        warnings.simplefilter("always")
        res = model.fit_empirical_bayes(
            df_iov,
            ard_covariates=True,
            init_lambda=1.0,
            max_em_iters=4,
        )
    cluster_warns = [w for w in caught_fast_sbl if "Cluster sample size" in str(w.message)]
    assert len(cluster_warns) == 0, f"Unexpected cluster warning under fast_sbl: {cluster_warns}"

    ard_df = res["ard_summary_df"]
    row_true = ard_df[ard_df["param_name"] == "Z_true"].iloc[0]
    assert row_true["selected"] == True
    assert row_true["gamma"] > 0.80
    row_n1 = ard_df[ard_df["param_name"] == "Z_noise1"].iloc[0]
    row_n2 = ard_df[ard_df["param_name"] == "Z_noise2"].iloc[0]
    assert row_n1["pruned"] == True
    assert row_n2["pruned"] == True

    # Under cluster_robust with N=3 < min_clusters_for_sandwich=10, the R1.5 fallback warning DOES fire.
    with pytest.warns(UserWarning, match="Cluster sample size"):
        res_cr = model_cr.fit_empirical_bayes(
            df_iov,
            ard_covariates=True,
            ard_prune_method="cluster_robust",
            init_lambda=1.0,
            max_em_iters=4,
        )
    ard_cr_df = res_cr["ard_summary_df"]
    assert ard_cr_df[ard_cr_df["param_name"] == "Z_true"].iloc[0]["selected"] == True
    assert ard_cr_df[ard_cr_df["param_name"] == "Z_noise1"].iloc[0]["pruned"] == True
    assert ard_cr_df[ard_cr_df["param_name"] == "Z_noise2"].iloc[0]["pruned"] == True


# ==============================================================================
# WP-6.A Unit Checks: Core Engine Bug Fixes & API Harmonization (A1-A11)
# ==============================================================================


@pytest.mark.quick
def test_wp6a_engine_and_api_fixes(monkeypatch):
    r"""Fast unit verification of Stage 6 Audit WP-6.A fixes (A1-A11)."""
    import inspect
    import warnings
    from types import SimpleNamespace
    from niceode.mlflow_utils import MLflowRunManager
    from niceode.tolerances import OuterOptimizerConfig
    from niceode.utils import FitResult, ParamsIdx

    # --- A11 & A9: API parity on CompartmentalModel Stage 6 methods ---
    sig_hg = inspect.signature(CompartmentalModel.compute_hypergradient)
    assert "optimization_phase" in sig_hg.parameters
    sig_bl = inspect.signature(CompartmentalModel.fit_bilevel_hyperparameters)
    assert "optimization_phase" in sig_bl.parameters
    assert "outer_method" in sig_bl.parameters
    assert "return_self" in sig_bl.parameters
    sig_eb = inspect.signature(CompartmentalModel.fit_empirical_bayes)
    assert "return_self" in sig_eb.parameters

    # --- A4 & A3: Custom groups spanning omega, sigma_add, sigma_prop & base priors ---
    # Vector layout: [pop(1), sigma_add(1), sigma_prop(1), omega(1), theta(2)] -> indices 0..5
    def _dummy_base_reg(total_loss, log_pop_coeff=None, **kwargs):
        b_pen = 3.0 * jnp.sum((log_pop_coeff - 1.0) ** 2)
        full_empty = jnp.zeros((0,), dtype=jnp.float64)
        return total_loss + b_pen, (b_pen, full_empty)

    class MockFullModel:
        _opt_params_combined_params_idx = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
        params_idx_ = {"pop": (0, 1), "sigma": (1, 3), "omega": (3, 4), "theta": (4, 6)}
        params_idx_struct_ = ParamsIdx(
            pop=(0, 1),
            sigma_add=(jnp.array([1], dtype=jnp.int32),),
            sigma_prop=jnp.array([2], dtype=jnp.int32),
            omega=(3, 4),
            theta=(4, 6),
            omega_iov=(0, 0),
        )
        optimize_omega_on_log_scale = True
        optimize_sigma_on_log_scale = True
        use_full_omega = False
        scaling_factor = 1.0
        unpacker_static_kwargs_ = {
            "theta_update_to_indices": np.array([0, 1], dtype=np.int32),
            "theta_update_from_indices": np.array([0, 1], dtype=np.int32),
            "theta_total_len": 2,
            "params_idx": params_idx_struct_,
            "optimize_sigma_on_log_scale": True,
            "optimize_omega_on_log_scale": True,
            "sigma2_add_extreme_lower_clip": 1e-12,
            "sigma2_add_extreme_upper_clip": 1e6,
            "sigma_prop_extreme_lower_clip": 1e-6,
            "sigma_prop_extreme_upper_clip": 1e3,
            "padded_y_len": (1,),
            "omega2_extreme_lower_clip": 1e-12,
            "omega2_extreme_upper_clip": 1e6,
            "use_additive_sigma": True,
            "use_proportional_sigma": True,
            "fixed_params": np.zeros((0,), dtype=np.float64),
            "opt_params_combined_params_idx": np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
            "fixed_params_combined_params_idx": np.zeros((0,), dtype=np.int32),
            "total_n_params": 6,
            "init_params_for_scaling": np.zeros((6,), dtype=np.float64),
            "use_full_omega": False,
            "omega_lower_chol_idx": None,
            "omega_diag_size": 1,
            "scaling_factor": 1.0,
            "n_ode": 1,
        }
        loss_static_kwargs_ = {}

    groups = (
        HyperparameterGroupSpec(name="grp_sa", opt_indices=(1,), param_names=("sa",), prior_centers=(0.0,), init_lambda=2.0),
        HyperparameterGroupSpec(name="grp_sp", opt_indices=(2,), param_names=("sp",), prior_centers=(0.0,), init_lambda=5.0),
        HyperparameterGroupSpec(name="grp_om", opt_indices=(3,), param_names=("om",), prior_centers=(0.0,), init_lambda=7.0),
        HyperparameterGroupSpec(name="grp_th", opt_indices=(4, 5), param_names=("t1", "t2"), prior_centers=(0.0, 0.0), init_lambda=11.0),
    )
    spec_full = MetaRegularizationSpec(
        groups=groups,
        scaling_factor=1.0,
        init_params_opt=(0.0,) * 6,
        n_opt_params=6,
        unmanaged_base_reg_fn=_dummy_base_reg,
    )
    reg_fn = make_objective_regularization_func_for_lambda(MockFullModel, spec_full, np.array([2.0, 5.0, 7.0, 11.0]))
    opt_p = jnp.array([2.5, -1.0, 0.5, -0.4, 0.3, -0.2], dtype=jnp.float64)
    # Forward unpacked tensors consistent with opt_p under exp log scale
    loss_val, (tot_pen, full_arr) = reg_fn(
        10.0,
        log_pop_coeff=jnp.array([2.5]),
        omega2=jnp.diag(jnp.array([jnp.exp(-0.4) ** 2])),
        sigma2_add=jnp.array([jnp.exp(-1.0) ** 2]),
        sigma_prop=jnp.array([jnp.exp(0.5)]),
        theta=jnp.array([0.3, -0.2]),
    )
    expected_meta = 2.0 * (-1.0) ** 2 + 5.0 * (0.5) ** 2 + 7.0 * (-0.4) ** 2 + 11.0 * (0.3 ** 2 + (-0.2) ** 2)
    expected_base = 3.0 * (2.5 - 1.0) ** 2
    assert np.isclose(float(tot_pen), expected_meta + expected_base, rtol=1e-10)
    assert np.isclose(float(loss_val), 10.0 + expected_meta + expected_base, rtol=1e-10)
    # full_arr covers pop(1) + omega(1) + sig_add(1) + sig_prop(1) + theta(2) = 6 entries
    assert full_arr.shape == (6,)
    assert np.isclose(float(jnp.sum(full_arr)), expected_meta, rtol=1e-10)

    # A3: eval_meta_regularization_nll with model=MockFullModel includes 0.5 * base_pen
    nll_only = eval_meta_regularization_nll(opt_p, np.array([2.0, 5.0, 7.0, 11.0]), spec_full)
    nll_with_base = eval_meta_regularization_nll(opt_p, np.array([2.0, 5.0, 7.0, 11.0]), spec_full, model=MockFullModel)
    assert np.isclose(float(nll_only), 0.5 * expected_meta, rtol=1e-10)
    assert np.isclose(float(nll_with_base), 0.5 * (expected_meta + expected_base), rtol=1e-10)

    # --- A5: _build_scipy_solver_and_callback shared helper & LogScaleRelativeStepCallback ---
    from niceode.tolerances import LogScaleRelativeStepCallback
    covs = {"Z_true": np.array([0.5, -0.5, 0.2, -0.2])}
    df_mini = _build_synthetic_pk_df(n_subjects=4, covariates=covs, true_thetas={"Z_true": 0.3}, seed=99)
    model_tc = CompartmentalModel(
        model_name="test_wp6a_helper",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.08)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.2),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars={"cl": [ObjectiveFunctionColumn("cl", "Z_true", model_method="linear", optimization_init_val=0.0)]},
        log_to_mlflow=False,
        ivp_solver_config=IVPSolverConfig(atol=1e-7, rtol=1e-7),
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-trust-constr", gtol=1e-5, xtol=1e-5),
    )
    model_tc.fit2(df_mini, perform_fit=False, post_fit=False, log_to_mlflow=False)
    solver_tc, step_cb = model_tc._build_scipy_solver_and_callback(lambda x, args=None: (0.0, (x, {})))
    assert isinstance(step_cb, LogScaleRelativeStepCallback)
    assert solver_tc.method == "trust-constr"

    # --- A2, A7, A10: Mocked fast E2E flow checking zero_pruned_covariates, ordering, no spurious fast_sbl warning, & MLflow ---
    spec_eb = build_meta_regularization_spec(model_tc, ard_covariates=True, data=df_mini)
    cov_k = spec_eb.groups[0].opt_indices[0]
    post_fit_seen_meta = {"attached": None, "log_to_mlflow": None}

    def fake_inner_fit(model, data, lambdas, meta_spec, **kwargs):
        model._last_mock_lambdas = np.asarray(lambdas, dtype=np.float64).copy()
        x_val = np.ones(meta_spec.n_opt_params, dtype=np.float64) * 0.25
        model.fit_result_ = FitResult(
            fit_method="jaxopt-scipy",
            x=jnp.asarray(x_val, dtype=jnp.float64),
            state=SimpleNamespace(success=True),
            fun=20.0,
            nfev=5,
            nit=2,
            success=True,
            aux={"unregularized_loss": 18.0, "b_i": np.zeros((4, 1))},
        )
        return model

    def fake_outer_hessian(**kwargs):
        P = spec_eb.n_opt_params
        # High curvature so marginal precision drives cov_k to prune when beta is tiny, or check force-pruned step
        return {
            "R_matrix": np.eye(P) * 1e4,
            "grad_i_beta": np.ones((4, P)) * 1e-3,
        }

    def fake_eb_step(*args, **kwargs):
        l_out = np.array([1e6] * len(spec_eb.groups), dtype=np.float64)
        return {
            "lambdas_new": l_out,
            "omega2_new": 1.0 / l_out,
            "gamma_group": np.array([1e-3] * len(spec_eb.groups), dtype=np.float64),
            "gamma_param": np.zeros(spec_eb.n_opt_params, dtype=np.float64),
            "neg_log_evidence": 12.5,
            "Sigma_post": np.eye(spec_eb.n_opt_params) * 1e-4,
            "sum_sq_dev": np.array([0.0] * len(spec_eb.groups)),
        }

    def fake_post_fit(**kwargs):
        post_fit_seen_meta["attached"] = getattr(model_tc.fit_result_, "meta_learning", None)
        post_fit_seen_meta["log_to_mlflow"] = kwargs.get("log_to_mlflow")
        return model_tc

    import niceode.meta_learning as ml_mod
    monkeypatch.setattr(ml_mod, "_run_warm_started_inner_fit", fake_inner_fit)
    monkeypatch.setattr(model_tc, "compute_outer_hessian", fake_outer_hessian)
    monkeypatch.setattr(ml_mod, "mackay_empirical_bayes_step", fake_eb_step)
    monkeypatch.setattr(model_tc, "post_fit", fake_post_fit)
    model_tc.log_to_mlflow = False
    model_tc.mlflow_run_id_ = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eb_res = model_tc.fit_empirical_bayes(
            df_mini,
            meta_spec=spec_eb,
            max_em_iters=1,
            ard_prune_method="fast_sbl",
            zero_pruned_covariates=True,
            run_post_fit=True,
            log_to_mlflow=None,
        )
    # A2: No spurious small-sample sandwich warning emitted under fast_sbl
    assert not any("Cluster sample size" in str(w.message) for w in caught)
    # A10: fit_result_.meta_learning attached BEFORE post_fit, and log_to_mlflow=None resolved cleanly
    assert post_fit_seen_meta["attached"] is eb_res
    assert post_fit_seen_meta["log_to_mlflow"] is False
    # A7: zero_pruned_covariates=True zeroes optimizer coordinate cleanly and updates ard_summary_df["estimate"]
    expected_x_zero = (spec_eb.prior_center_vector()[cov_k] - spec_eb.init_params_opt[cov_k]) / spec_eb.scaling_factor
    assert np.isclose(float(model_tc.fit_result_.x[cov_k]), float(expected_x_zero), atol=1e-12)
    assert np.isclose(float(eb_res["ard_summary_df"].iloc[0]["estimate"]), float(spec_eb.prior_center_vector()[cov_k]), atol=1e-12)
    assert bool(eb_res["ard_summary_df"].iloc[0]["pruned"]) is True

    # A10: MLflowRunManager.log_post_fit logs Stage 6 artifacts & metrics when meta_learning is present
    logged_tables = {}
    logged_metrics = {}
    import mlflow
    monkeypatch.setattr(mlflow, "log_table", lambda df, name: logged_tables.update({name: df}))
    monkeypatch.setattr(mlflow, "log_metric", lambda k, v: logged_metrics.update({k: v}))
    mgr = MLflowRunManager(model_tc)
    mgr.spec = None
    mgr.log_fit_completion = lambda *a, **kw: None
    eb_res["pooling_summary_df"] = pd.DataFrame([{"group_name": "site", "n_levels": 2, "omega2_pool": 0.1}])
    model_tc.fit_result_.meta_learning = eb_res
    model_tc.fit_result_.neg2ll = 20.0
    mgr.log_post_fit(model_tc.fit_result_, fit_result_summary=pd.DataFrame(), log_advanced_metrics=True)
    assert "meta_learning_ard_summary.json" in logged_tables
    assert "meta_learning_pooling_summary.json" in logged_tables
    assert logged_metrics.get("meta_n_ard_selected") == 0.0
    assert logged_metrics.get("meta_n_ard_pruned") == 1.0
    assert np.isclose(logged_metrics.get("meta_neg_log_evidence"), 12.5)

    # --- A6, A9, A11: return_self=True + bilevel backtracking + coarse-gtol warning ---
    ret_self = model_tc.fit_empirical_bayes(
        df_mini,
        meta_spec=spec_eb,
        max_em_iters=1,
        run_post_fit=False,
        return_self=True,
    )
    assert ret_self is model_tc

    # Test bilevel backtracking line search (mocked validation landscape) and coarse-gtol warning
    model_tc.configure_optimization_phase("exploratory")  # gtol = 1e-3 > 1e-4
    val_calls = []

    def fake_val_eval(model, opt_params, val_data=None, val_model_cache=None, **kwargs):
        lam = float(model._last_mock_lambdas[0])
        val_calls.append(lam)
        # Convex U-shape in log(lam) around lam=1.0 -> penalizes large jump to exp(-1.0) vs smaller step
        v = (np.log(lam) - 0.1) ** 2 + 5.0
        return v, np.ones(spec_eb.n_opt_params, dtype=np.float64), val_model_cache

    def fake_ift(opt_params_star, lambdas, meta_spec, R_train_beta, grad_val_beta, **kwargs):
        # Gradient wrt log(lam) pushes tau downhill strongly enough that full outer_lr=2.0 would overshoot if not backtracked
        t_val = np.log(float(lambdas[0]))
        g_t = 2.0 * (t_val - 0.1)
        return {
            "hypergrad_lambda": np.array([g_t / float(lambdas[0])]),
            "hypergrad_log_lambda": np.array([g_t]),
        }

    monkeypatch.setattr(ml_mod, "evaluate_validation_nll_and_grad", fake_val_eval)
    monkeypatch.setattr(ml_mod, "compute_outer_ift_hypergradient", fake_ift)

    with pytest.warns(UserWarning, match="coarse for ARD/hypergradient"):
        bl_res = model_tc.fit_bilevel_hyperparameters(
            df_mini,
            df_mini,
            meta_spec=spec_eb,
            max_outer_iters=3,
            outer_lr=1.5,
            outer_method="line_search_gd",
        )
    assert bl_res["outer_method"] == "line_search_gd"
    assert bl_res["best_val_nll"] <= bl_res["history"][0]["nll_val"] + 1e-9
    assert len(val_calls) >= 2

    # Tolerance hierarchy checks: outer_tol < 5 * outer_gtol warning & hypergradient inner_gtol < outer_gtol
    with pytest.warns(UserWarning, match="Doubly-outer hyperparameter tolerance"):
        model_tc.fit_bilevel_hyperparameters(
            df_mini,
            df_mini,
            meta_spec=spec_eb,
            max_outer_iters=2,
            outer_tol=1e-6,
            optimization_phase="hypergradient",
        )
    assert model_tc.inner_optimizer_gtol == 1e-6
    assert model_tc.optimizer_outer_gtol == 1e-5

    # Robustness check for compute_outer_ift_hypergradient under extreme lambda disparity and non-PD R_train
    monkeypatch.undo()
    spec_rob = MetaRegularizationSpec(
        groups=(
            HyperparameterGroupSpec(name="g0", opt_indices=(0,), param_names=("p0",), prior_centers=(0.0,), init_lambda=1e-6),
            HyperparameterGroupSpec(name="g1", opt_indices=(1,), param_names=("p1",), prior_centers=(0.0,), init_lambda=1e6),
        ),
        scaling_factor=0.5,
        init_params_opt=(0.0, 0.0),
        n_opt_params=2,
    )
    R_ill = np.array([[-5.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    lam_ill = np.array([1e-6, 1e6], dtype=np.float64)
    g_val = np.array([0.4, -0.3], dtype=np.float64)
    opt_p_rob = np.array([0.2, -0.1], dtype=np.float64)
    res_rob = compute_outer_ift_hypergradient(
        opt_p_rob, lam_ill, spec_rob, R_ill, g_val, eig_floor=1e-6
    )
    assert np.all(np.isfinite(np.asarray(res_rob["hypergrad_lambda"])))
    assert np.all(np.isfinite(np.asarray(res_rob["adjoint_w"])))
    assert np.all(np.isfinite(np.asarray(res_rob["dbeta_dlambda"])))
    np.testing.assert_allclose(
        np.asarray(res_rob["H_total_nll"]) @ np.asarray(res_rob["adjoint_w"]),
        g_val,
        rtol=1e-8,
        atol=1e-8,
    )
    # NaN corruption fallback: must still produce finite fallback solution without crashing or NaN leakage
    R_nan = np.array([[np.nan, 0.0], [0.0, 3.0]], dtype=np.float64)
    res_nan = compute_outer_ift_hypergradient(
        opt_p_rob, lam_ill, spec_rob, R_nan, g_val, eig_floor=1e-6
    )
    assert np.all(np.isfinite(np.asarray(res_nan["hypergrad_lambda"])))
    assert np.all(np.isfinite(np.asarray(res_nan["adjoint_w"])))
    assert np.all(np.isfinite(np.asarray(res_nan["dbeta_dlambda"])))


# ==============================================================================
# Module 6: WP-6.B Post-Fit Extraction & Additional Public Feature Coverage (A13, A15)
# ==============================================================================


@pytest.mark.extended
def test_extract_target_omega2_dict_matches_post_fit():
    r"""Verify _extract_target_omega2_dict matches post_fit omega^2 for diagonal and full Omega (A13)."""
    from niceode.meta_learning import _extract_target_omega2_dict

    covs = {"Z_true": np.array([0.8, -0.8, 0.4, -0.4, 0.2, -0.2])}
    df_fit = _build_synthetic_pk_df(n_subjects=6, covariates=covs, true_thetas={"Z_true": 0.4}, seed=33)

    for use_full_omega in (False, True):
        model = CompartmentalModel(
            model_name=f"test_omega2_extract_{use_full_omega}",
            model_error_sigma_prop=[ProportionalError(optimization_init_val=0.06)],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
                PopulationCoefficient(
                    "cl",
                    optimization_init_val=3.0,
                    fix_param_value=False,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.20,
                ),
                PopulationCoefficient(
                    "vd",
                    optimization_init_val=30.0,
                    fix_param_value=False,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.15,
                ),
            ],
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            use_full_omega=use_full_omega,
            log_to_mlflow=False,
            optimization_phase="hypergradient",
        )
        model.fit2(df_fit, perform_fit=True, post_fit=True, log_to_mlflow=False)

        omega2_dict = _extract_target_omega2_dict(model)
        assert set(omega2_dict.keys()) == {"cl", "vd"}

        report_omega2 = np.asarray(model.fit_result_predict_input_params_["omega2"])
        summary = model.fit_result_summary_
        for k, coeff in enumerate(["cl", "vd"]):
            np.testing.assert_allclose(omega2_dict[coeff], float(report_omega2[k, k]), rtol=1e-10, atol=1e-12)
            sd_row = summary[
                (summary["subject_level_intercept"] == True) & (summary["model_coeff"] == coeff)
            ].iloc[0]
            np.testing.assert_allclose(
                omega2_dict[coeff],
                float(sd_row["fitted_param_val"]) ** 2,
                rtol=1e-8,
                atol=1e-10,
            )


@pytest.mark.extended
def test_stage6_additional_public_features_coverage(monkeypatch):
    r"""Verify A15 untested features: Mode 2 val_subject_indices, damping, zero_pruned E2E, preserve_existing_priors, custom_groups, and log_to_mlflow=None."""
    from niceode.meta_learning import (
        HyperparameterGroupSpec,
        build_meta_regularization_spec,
        eval_meta_regularization_nll,
        evaluate_validation_nll_and_grad,
        mackay_empirical_bayes_step,
    )

    covs = {
        "Z_true": np.array([1.2, -1.1, 0.9, -0.8, 0.7, -0.9]),
        "Z_noise": np.array([0.4, 0.8, -0.6, 0.3, -0.7, -0.2]),
    }
    df6 = _build_synthetic_pk_df(
        n_subjects=6,
        covariates=covs,
        true_thetas={"Z_true": 0.45, "Z_noise": 0.0},
        sigma_prop=0.025,
        seed=51,
    )
    val_df = df6[df6["ID"].isin([5, 6])].copy()

    def _make_model(prior_cl=None, log_mlflow=False):
        return CompartmentalModel(
            model_name="test_stage6_features",
            model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
                PopulationCoefficient(
                    "cl",
                    optimization_init_val=3.0,
                    fix_param_value=False,
                    prior=prior_cl,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.2,
                ),
                PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
            ],
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            dep_vars={
                "cl": [
                    ObjectiveFunctionColumn("cl", "Z_true", model_method="linear", optimization_init_val=0.0),
                    ObjectiveFunctionColumn("cl", "Z_noise", model_method="linear", optimization_init_val=0.0),
                ]
            },
            log_to_mlflow=log_mlflow,
            exact_focei=True,
            optimization_phase="hypergradient",
        )

    # 1. Mode 2 (val_subject_indices) vs Mode 1 (val_data) parity
    m_full = _make_model()
    m_full.fit2(df6, perform_fit=True, post_fit=False, log_to_mlflow=False)
    opt_star = np.asarray(m_full.fit_result_.x, dtype=np.float64)

    nll_m2, g_m2, _ = evaluate_validation_nll_and_grad(m_full, opt_star, val_subject_indices=[4, 5])
    m_val_tpl = deepcopy(m_full)
    nll_m1, g_m1, _ = evaluate_validation_nll_and_grad(m_val_tpl, opt_star, val_data=val_df)
    assert np.isclose(nll_m2, nll_m1, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.asarray(g_m2), np.asarray(g_m1), rtol=1e-5, atol=1e-4)

    # 2. custom_groups targeting omega & sigma on a real CompartmentalModel
    combined_idx = [int(i) for i in np.asarray(m_full._opt_params_combined_params_idx).tolist()]
    opt_omega = combined_idx.index(int(m_full.params_idx_["omega"][0]))
    opt_sigma = combined_idx.index(int(m_full.params_idx_["sigma"][0]))
    c_om, c_sg = float(np.log(0.2)), float(np.log(0.05))
    cg = HyperparameterGroupSpec(
        name="custom_var_pool",
        opt_indices=(opt_omega, opt_sigma),
        param_names=("omega_cl", "sigma_prop"),
        prior_centers=(c_om, c_sg),
        init_lambda=2.5,
        group_type="custom",
        target_coeff="cl",
    )
    spec_cg = build_meta_regularization_spec(
        m_full,
        ard_covariates=False,
        custom_groups=[cg],
        preserve_existing_priors=False,
    )
    s_scale = float(spec_cg.scaling_factor)
    beta_init = np.asarray(spec_cg.init_params_opt, dtype=np.float64)
    beta_unc = s_scale * opt_star + beta_init
    nll_cg = eval_meta_regularization_nll(opt_star, np.array([2.5]), spec_cg, model=m_full)
    expected_cg = 0.5 * 2.5 * ((beta_unc[opt_omega] - c_om) ** 2 + (beta_unc[opt_sigma] - c_sg) ** 2)
    assert np.isclose(float(nll_cg), expected_cg, rtol=1e-10)

    # 3. preserve_existing_priors=True with active PopulationCoefficient prior -> H_base_reg_beta parity in IFT
    m_prior = _make_model(prior_cl=(3.0, 0.5))
    m_prior.fit2(df6, perform_fit=True, post_fit=False, log_to_mlflow=False)
    spec_with_prior = build_meta_regularization_spec(m_prior, ard_covariates=True, preserve_existing_priors=True, data=df6)
    spec_no_prior = build_meta_regularization_spec(m_prior, ard_covariates=True, preserve_existing_priors=False, data=df6)
    assert spec_with_prior.unmanaged_base_reg_fn is not None
    assert spec_no_prior.unmanaged_base_reg_fn is None

    opt_p_prior = jnp.asarray(m_prior.fit_result_.x, dtype=jnp.float64)
    lam_p = jnp.array([1.5, 2.5], dtype=jnp.float64)
    H_expected_total = np.asarray(
        jax.hessian(lambda b: eval_meta_regularization_nll(b, lam_p, spec_with_prior, model=m_prior))(opt_p_prior)
    )
    H_expected_meta_only = np.asarray(
        jax.hessian(lambda b: eval_meta_regularization_nll(b, lam_p, spec_no_prior, model=m_prior))(opt_p_prior)
    )
    H_base_only = H_expected_total - H_expected_meta_only
    pop_idx = combined_idx.index(int(m_prior.params_idx_["pop"][0]))
    assert H_base_only[pop_idx, pop_idx] > 1e-4

    hg_with = m_prior.compute_hypergradient(val_data=val_df, meta_spec=spec_with_prior, lambdas=np.array([1.5, 2.5]))
    hg_without = m_prior.compute_hypergradient(val_data=val_df, meta_spec=spec_no_prior, lambdas=np.array([1.5, 2.5]))
    H_diff = np.asarray(hg_with["H_total_nll"]) - np.asarray(hg_without["H_total_nll"])
    np.testing.assert_allclose(H_diff, H_base_only, rtol=1e-6, atol=1e-6)

    # 4. damping=0.5 step behavior, zero_pruned_covariates=True E2E sync, and log_to_mlflow=None inheritance
    eb_base_R = np.asarray(
        m_full.compute_outer_hessian(include_regularization=False, return_bundle=True)["R_matrix"],
        dtype=np.float64,
    )
    spec_d = build_meta_regularization_spec(m_full, ard_covariates=True, data=df6)
    nll_d = 0.5 * float(m_full.fit_result_.fun)
    step_10 = mackay_empirical_bayes_step(
        opt_star, np.array([1.0, 1.0]), spec_d, eb_base_R, nll_d, damping=1.0
    )
    step_05 = mackay_empirical_bayes_step(
        opt_star, np.array([1.0, 1.0]), spec_d, eb_base_R, nll_d, damping=0.5
    )
    assert np.isclose(
        np.log(step_05["lambdas_new"][0]),
        0.5 * np.log(1.0) + 0.5 * np.log(step_10["lambdas_new"][0]),
        rtol=1e-8,
    )

    m_eb = _make_model(log_mlflow=False)
    post_fit_seen_mlflow = []
    orig_post_fit = m_eb.post_fit

    def spy_post_fit(*args, **kwargs):
        post_fit_seen_mlflow.append(kwargs.get("log_to_mlflow"))
        return orig_post_fit(*args, **kwargs)

    monkeypatch.setattr(m_eb, "post_fit", spy_post_fit)
    res_eb = m_eb.fit_empirical_bayes(
        df6,
        ard_covariates=True,
        init_lambda=1.0,
        damping=0.5,
        zero_pruned_covariates=True,
        log_to_mlflow=None,
        max_em_iters=4,
    )
    assert post_fit_seen_mlflow == [False]
    ard_df = res_eb["ard_summary_df"]
    assert ard_df[ard_df["param_name"] == "Z_true"].iloc[0]["selected"] == True
    assert ard_df[ard_df["param_name"] == "Z_noise"].iloc[0]["pruned"] == True

    spec_eb = res_eb["meta_spec"]
    noise_grp = [g for g in spec_eb.groups if "Z_noise" in g.param_names[0]][0]
    noise_opt_idx = noise_grp.opt_indices[0]
    assert float(m_eb.fit_result_.x[noise_opt_idx]) == 0.0
    sum_noise = m_eb.fit_result_summary_[m_eb.fit_result_summary_["model_coeff_dep_var"] == "Z_noise"].iloc[0]
    assert float(sum_noise["fitted_param_val"]) == 0.0

    # Verify log_to_mlflow=None inherits True from model.log_to_mlflow=True
    from contextlib import contextmanager
    from types import SimpleNamespace
    import mlflow

    m_ml_true = _make_model(log_mlflow=True)
    m_ml_true.mlflow_run_id_ = None
    seen_true_post_fit = []

    @contextmanager
    def _dummy_start_run(*args, **kwargs):
        yield SimpleNamespace(info=SimpleNamespace(run_id="dummy-mlflow-run"))

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "start_run", _dummy_start_run)
    monkeypatch.setattr(m_ml_true, "_initalize_mlflow_experiment", lambda *a, **kw: None)
    monkeypatch.setattr(m_ml_true, "post_fit", lambda *a, **kw: seen_true_post_fit.append(kw.get("log_to_mlflow")))
    m_ml_true.fit_empirical_bayes(df6, ard_covariates=True, log_to_mlflow=None, max_em_iters=1)
    assert seen_true_post_fit == [True]
    assert m_ml_true.mlflow_run_id_ == "dummy-mlflow-run"


@pytest.mark.slow
def test_mackay_ard_multiseed_dual_method_sweep():
    r"""Slow 5-seed multi-method sweep verifying MacKay ARD convergence on both fast_sbl and cluster_robust (A13)."""
    seeds = [42, 101, 202, 303, 404]
    n_subjects = 16  # >= min_clusters_for_sandwich=10 for clean cluster_robust evaluation

    for seed in seeds:
        rng = np.random.RandomState(seed)
        covs = {
            "Z_true": rng.randn(n_subjects),
            "Z_noise1": rng.randn(n_subjects),
            "Z_noise2": rng.randn(n_subjects),
        }
        for name in covs:
            covs[name] = (covs[name] - covs[name].mean()) / covs[name].std()
        df_s = _build_synthetic_pk_df(
            n_subjects=n_subjects,
            covariates=covs,
            true_thetas={"Z_true": 0.45, "Z_noise1": 0.0, "Z_noise2": 0.0},
            sigma_prop=0.04,
            seed=seed,
        )

        for method in ("fast_sbl", "cluster_robust"):
            model = CompartmentalModel(
                model_name=f"test_sweep_{seed}_{method}",
                model_error_sigma_prop=[ProportionalError(optimization_init_val=0.06)],
                population_coeff=[
                    PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
                    PopulationCoefficient(
                        "cl",
                        optimization_init_val=3.0,
                        fix_param_value=False,
                        subject_level_intercept=True,
                        subject_level_intercept_sd_init_val=0.2,
                    ),
                    PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
                ],
                pk_model_class=[OneCompartmentAbsorption],
                dep_var_cols=["DV"],
                dep_var_cols_src=["DV"],
                ode_t0_cols=[["IC_0", "AMT"]],
                groupby_col="ID",
                time_col="TIME",
                dep_vars={
                    "cl": [
                        ObjectiveFunctionColumn("cl", "Z_true", model_method="linear", optimization_init_val=0.0),
                        ObjectiveFunctionColumn("cl", "Z_noise1", model_method="linear", optimization_init_val=0.0),
                        ObjectiveFunctionColumn("cl", "Z_noise2", model_method="linear", optimization_init_val=0.0),
                    ]
                },
                log_to_mlflow=False,
                exact_focei=True,
                optimization_phase="hypergradient",
            )
            res = model.fit_empirical_bayes(
                df_s,
                ard_covariates=True,
                ard_prune_method=method,
                init_lambda=1.0,
                max_em_iters=4,
            )
            ard_df = res["ard_summary_df"]
            assert ard_df[ard_df["param_name"] == "Z_true"].iloc[0]["selected"] == True
            assert ard_df[ard_df["param_name"] == "Z_noise1"].iloc[0]["pruned"] == True
            assert ard_df[ard_df["param_name"] == "Z_noise2"].iloc[0]["pruned"] == True



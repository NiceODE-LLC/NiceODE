"""Comprehensive verification test suite for Stage 4: Exact Asymptotic Inference & Huber-White Sandwich.

Tests:
1. Bidirectional Reparameterization Chain Rule Identity (Eq. 21) across diagonal and full Cholesky Omega,
   as well as group-stratified residual error and multi-occasion IOV.
2. Observed Information (R), Score Cross-Product (S), Covariance Inversion, and cross-method agreement.
3. Dual-Scale Confidence Intervals (Positivity-Preserving Transformed CIs vs. Natural Symmetric Wald CIs,
   exact log-link exponential identity, Fisher-z correlation bounds, distribution 't' vs 'z', and ci_type options).
4. Information Matrix Conditioning (kappa(R)), Collinearity Diagnostics, and Correlation Matrices.
5. End-to-End Post-Fit Integration on Converged Theophylline Benchmark, Decoupled API, Parity against nlmixr2,
   bundle cache invalidation, and niceode.fit_result export facade.
6. Legacy Baseline Backward Compatibility Preservation.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm as scipy_norm, t as scipy_t

from niceode import (
    FitResult,
    build_asymptotic_inference_summary_df,
    compute_asymptotic_inference_from_hessian_bundle,
    compute_correlation_matrix,
    compute_hessian_conditioning,
    compute_reparameterization_derivatives,
    get_robust_ci_foce_jax,
    invert_hessian_robust,
    transform_hessian_beta_to_phi,
    transform_hessian_phi_to_beta,
    unpack_natural_param_vector_jax,
)
from niceode.utils import (
    CompartmentalModel,
    PopulationCoefficient,
    AdditiveError,
    ProportionalError,
    ObjectiveFunctionColumn,
    IVPSolverConfig,
)
from niceode.diffeqs import OneCompartmentAbsorption
from tests.regression.helpers import load_baseline, load_theoph_dataset
from tests.regression.test_theoph_multiode import _build_theoph_model as _build_theoph_12subj_model


def _make_theoph_model(
    error_type: str = "additive",
    use_full_omega: bool = False,
    fix_ka: bool = True,
    use_prior: bool = False,
    exact_focei: bool = True,
    include_covariate: bool = False,
) -> CompartmentalModel:
    """Helper to construct a 1-compartment Theophylline model for testing."""
    if error_type == "additive":
        err_add = [AdditiveError(optimization_init_val=0.4)]
        err_prop = None
    elif error_type == "proportional":
        err_add = None
        err_prop = [ProportionalError(optimization_init_val=0.15)]
    else:
        err_add = [AdditiveError(optimization_init_val=0.3)]
        err_prop = [ProportionalError(optimization_init_val=0.1)]

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=fix_ka),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            prior=(3.0, 0.5) if use_prior else None,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            fix_param_value=False,
            subject_level_intercept=True if use_full_omega else False,
            subject_level_intercept_sd_init_val=0.25 if use_full_omega else None,
        ),
    ]

    dep_vars = (
        {
            "cl": [
                ObjectiveFunctionColumn(
                    coeff_name="cl",
                    column_name="WT",
                    model_method="allometric",
                    allometric_norm_value=70.0,
                    optimization_init_val=0.75,
                )
            ]
        }
        if include_covariate
        else None
    )

    model = CompartmentalModel(
        model_name=f"theoph_{error_type}_stage4_test",
        model_error_sigma=err_add,
        model_error_sigma_prop=err_prop,
        population_coeff=pop_coeffs,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        dep_vars=dep_vars,
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        exact_focei=exact_focei,
        use_full_omega=use_full_omega,
        ivp_solver_config=IVPSolverConfig(
            rtol_sens=1e-7,
            atol_sens=1e-9,
        ),
    )
    return model


# =============================================================================
# Test 1: Bidirectional Reparameterization Chain Rule Identity (Eq. 21)
# =============================================================================
@pytest.mark.parametrize("use_full_omega", [False, True])
@pytest.mark.parametrize("omega_scale", ["variance", "sd_corr"])
def test_reparameterization_chain_rule_eq21(use_full_omega: bool, omega_scale: str):
    """Verify exact equivalence of Eq. (21) second-order transformation against direct AD differentiation in phi and beta."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 2])].copy()

    model = _make_theoph_model(
        error_type="combined",
        use_full_omega=use_full_omega,
        fix_ka=False,
        include_covariate=True,
    )
    model.fit2(df_2subj, perform_fit=False)

    opt_params = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    P = len(opt_params)
    assert P >= 4

    unpacker_kwargs = model.unpacker_static_kwargs_

    def forward_map(b: jnp.ndarray) -> jnp.ndarray:
        return unpack_natural_param_vector_jax(
            b,
            unpacker_kwargs,
            pop_scale="natural",
            omega_scale=omega_scale,
            sigma_scale="sd",
        )

    # Choose a non-stationary proposal beta where gradient is strictly non-zero
    beta0 = opt_params + 0.15 * jnp.sin(jnp.arange(P, dtype=jnp.float64) + 1.0)
    phi0 = forward_map(beta0)
    phi_ref = forward_map(opt_params)

    # Compute exact forward-AD Jacobians and curvature tensor
    J_phi_beta = jax.jacfwd(forward_map)(beta0)
    K_phi_beta = jax.jacfwd(jax.jacfwd(forward_map))(beta0)
    assert J_phi_beta.shape == (P, P)
    assert K_phi_beta.shape == (P, P, P)

    J_beta_phi = jnp.linalg.solve(J_phi_beta, jnp.eye(P, dtype=jnp.float64))

    # 1. Direct AD Verification in Both phi-space and beta-space
    def objective_phi(p_nat: jnp.ndarray) -> jnp.ndarray:
        w = jnp.arange(1, P + 1, dtype=jnp.float64) * 0.1
        diff = (p_nat - phi_ref) / (jnp.abs(phi_ref) + 1.0)
        return jnp.sum(w * diff**2) + 0.05 * jnp.sum(diff**3) + 0.02 * jnp.sin(jnp.sum(diff))

    def objective_beta(b: jnp.ndarray) -> jnp.ndarray:
        return objective_phi(forward_map(b))

    grad_phi_ad = jax.grad(objective_phi)(phi0)
    H_phi_ad = jax.hessian(objective_phi)(phi0)

    grad_beta_ad = jax.grad(objective_beta)(beta0)
    H_beta_ad = jax.hessian(objective_beta)(beta0)
    assert jnp.linalg.norm(grad_beta_ad) > 1e-3, "Gradient must be strictly non-zero to test Eq. 21 curvature term!"

    # Pushforward: beta -> phi
    H_phi_trans, grad_phi_trans, J_inv = transform_hessian_beta_to_phi(
        H_beta_ad, grad_beta_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=True
    )
    np.testing.assert_allclose(grad_phi_trans, grad_phi_ad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(H_phi_trans, H_phi_ad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(J_inv, J_beta_phi, rtol=1e-11, atol=1e-11)

    # Pullback: phi -> beta
    H_beta_trans, grad_beta_trans = transform_hessian_phi_to_beta(
        H_phi_ad, grad_phi_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=True
    )
    np.testing.assert_allclose(grad_beta_trans, grad_beta_ad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(H_beta_trans, H_beta_ad, rtol=1e-11, atol=1e-11)

    # Prove necessity of 2nd term in Eq. (21): omitting curvature term produces significant discrepancy
    H_phi_no_curv, _, _ = transform_hessian_beta_to_phi(
        H_beta_ad, grad_beta_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=False
    )
    curv_diff_phi = np.max(np.abs(H_phi_trans - H_phi_no_curv))
    assert curv_diff_phi > 1e-3, f"H_phi must differ when curvature term is included, got diff={curv_diff_phi}"

    H_beta_no_curv, _ = transform_hessian_phi_to_beta(
        H_phi_ad, grad_phi_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=False
    )
    curv_diff_beta = np.max(np.abs(H_beta_trans - H_beta_no_curv))
    assert curv_diff_beta > 1e-3, f"H_beta must differ when curvature term is included, got diff={curv_diff_beta}"


def test_reparameterization_chain_rule_eq21_group_stratified_and_iov():
    """Verify Eq. (21) identity for models with group-stratified residual errors and multi-occasion IOV."""
    df = load_theoph_dataset().copy()
    df_2 = df[df["ID"].isin([1, 2])].copy()
    df_2["OCC"] = np.where(df_2["TIME"] > 5.0, 2, 1)
    df_2["ASSAY"] = np.where(df_2["TIME"] > 5.0, "ELISA", "LCMS")

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.2,
        ),
        PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=False),
    ]
    err = AdditiveError(optimization_init_val={"LCMS": 0.3, "ELISA": 0.5}, group_by="ASSAY")

    model = CompartmentalModel(
        model_name="iov_grp_eq21_test",
        model_error_sigma=[err],
        population_coeff=pop_coeffs,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        log_to_mlflow=False,
        exact_focei=True,
    )
    model.fit2(df_2, perform_fit=False)

    opt_params = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    P = len(opt_params)
    unpacker_kwargs = model.unpacker_static_kwargs_

    def forward_map(b: jnp.ndarray) -> jnp.ndarray:
        return unpack_natural_param_vector_jax(
            b, unpacker_kwargs, pop_scale="natural", omega_scale="sd_corr", sigma_scale="sd"
        )

    beta0 = opt_params + 0.15 * jnp.sin(jnp.arange(P, dtype=jnp.float64) + 1.0)
    phi0 = forward_map(beta0)
    phi_ref = forward_map(opt_params)

    J_phi_beta = jax.jacfwd(forward_map)(beta0)
    K_phi_beta = jax.jacfwd(jax.jacfwd(forward_map))(beta0)

    def objective_phi(p_nat: jnp.ndarray) -> jnp.ndarray:
        w = jnp.arange(1, P + 1, dtype=jnp.float64) * 0.1
        diff = (p_nat - phi_ref) / (jnp.abs(phi_ref) + 1.0)
        return jnp.sum(w * diff**2) + 0.05 * jnp.sum(diff**3) + 0.02 * jnp.sin(jnp.sum(diff))

    def objective_beta(b: jnp.ndarray) -> jnp.ndarray:
        return objective_phi(forward_map(b))

    grad_phi_ad = jax.grad(objective_phi)(phi0)
    H_phi_ad = jax.hessian(objective_phi)(phi0)

    grad_beta_ad = jax.grad(objective_beta)(beta0)
    H_beta_ad = jax.hessian(objective_beta)(beta0)

    H_phi_trans, grad_phi_trans, _ = transform_hessian_beta_to_phi(
        H_beta_ad, grad_beta_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=True
    )
    np.testing.assert_allclose(grad_phi_trans, grad_phi_ad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(H_phi_trans, H_phi_ad, rtol=1e-11, atol=1e-11)

    H_beta_trans, grad_beta_trans = transform_hessian_phi_to_beta(
        H_phi_ad, grad_phi_ad, J_phi_beta, K_phi_beta, include_grad_curvature_term=True
    )
    np.testing.assert_allclose(grad_beta_trans, grad_beta_ad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(H_beta_trans, H_beta_ad, rtol=1e-11, atol=1e-11)


# =============================================================================
# Test 2: Information Matrix (R), Score Matrix (S), and Covariance Identities
# =============================================================================
def test_r_s_and_covariance_matrices():
    """Verify R = 0.5 * H, S = sum_i g_i g_i^T, cov_r @ R == I, S from jax.jacobian, and cross-method agreement."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 2])].copy()

    model = _make_theoph_model(error_type="additive", fix_ka=True)
    model.fit2(df_2subj, perform_fit=False)

    opt_params = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    bundle = model.compute_outer_hessian(
        params=opt_params,
        hessian_method="hybrid_tangent_fd",
        return_bundle=True,
    )

    H_unreg = np.asarray(bundle["H_unreg_beta"])
    grad_i = np.asarray(bundle["grad_i_beta"])
    N, P = grad_i.shape

    # 1. R matrix definition: R = 0.5 * H_unreg
    R_expected = 0.5 * H_unreg
    np.testing.assert_allclose(bundle["R_matrix"], R_expected, rtol=1e-12, atol=1e-12)

    # 2. Score matrix definition: S = sum_i (0.5 * grad_i)(0.5 * grad_i)^T
    score_i = 0.5 * grad_i
    S_expected = score_i.T @ score_i
    assert S_expected.shape == (P, P)
    assert np.all(np.linalg.eigvalsh(S_expected) >= -1e-12)

    # 3. Invert R and check identity cov_r @ R == I_P
    cov_r, inv_status = invert_hessian_robust(R_expected)
    assert inv_status in ("Cholesky", "SVD")
    cov_r = np.asarray(cov_r)
    np.testing.assert_allclose(cov_r @ R_expected, np.eye(P), rtol=1e-9, atol=1e-9)

    # 4. Verify sandwich formula V_sand = cov_r @ S @ cov_r
    cov_sand = cov_r @ S_expected @ cov_r
    np.testing.assert_allclose(cov_sand, cov_sand.T, rtol=1e-12, atol=1e-12)

    # 5. Verify compute_asymptotic_inference_from_hessian_bundle returns consistent values
    asymp = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=opt_params,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=N,
        ci_level=0.95,
        ci_dist="t",
        primary_estimator="sandwich",
        include_regularization=False,
    )
    np.testing.assert_allclose(asymp["r_matrix"], R_expected, rtol=1e-12)
    np.testing.assert_allclose(asymp["s_matrix"], S_expected, rtol=1e-12)
    np.testing.assert_allclose(asymp["cov_r"], cov_r, rtol=1e-12)
    np.testing.assert_allclose(asymp["cov_sandwich"], cov_sand, rtol=1e-12)

    # 6. Independent jax.jacobian score cross-product verification: S = 0.25 * J_loss.T @ J_loss
    def vector_loss_fn(p: jnp.ndarray) -> jnp.ndarray:
        _, aux = model._jax_objective_function_predict_(p)
        return aux["per_subject_loss"]["loss_i"]

    J_loss = jax.jacobian(vector_loss_fn)(opt_params)
    S_ad = 0.25 * np.asarray(J_loss.T @ J_loss)
    np.testing.assert_allclose(asymp["s_matrix"], S_ad, rtol=1e-3, atol=1e-3)

    # 7. Cross-Method Agreement Across All Three Outer Hessian Methods
    res_3rd = model.compute_asymptotic_ci(params=opt_params, hessian_method="analytic_3rd", robust=True)
    res_tan = model.compute_asymptotic_ci(params=opt_params, hessian_method="hybrid_tangent_fd", robust=True)
    res_ode = model.compute_asymptotic_ci(params=opt_params, hessian_method="hybrid_ode_fd", robust=True)

    # Hybrid tangent FD and Hybrid ODE FD must match to machine precision
    np.testing.assert_allclose(res_tan["r_matrix"], res_ode["r_matrix"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_tan["s_matrix"], res_ode["s_matrix"], rtol=1e-10, atol=1e-10)

    # Analytic 3rd and Hybrid FD agree within numerical finite-difference tolerance (rtol=5e-4, atol=1e-2)
    for key in ["r_matrix", "s_matrix", "cov_r", "cov_sandwich", "std_errors_natural", "transformed_lower_ci", "transformed_upper_ci"]:
        np.testing.assert_allclose(res_tan[key], res_3rd[key], rtol=5e-4, atol=1e-2)


# =============================================================================
# Test 3: Dual-Scale Confidence Intervals (Positivity, Fisher-z, & Transform Links)
# =============================================================================
def test_dual_scale_confidence_intervals_and_positivity():
    """Verify positivity-preserving transformed CIs, log-link identity, Fisher-z correlation bounds, and ci_type."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 2])].copy()

    model = _make_theoph_model(error_type="additive", fix_ka=True)
    model.fit2(df_2subj, perform_fit=False)
    opt_params = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)

    bundle = model.compute_outer_hessian(
        params=opt_params,
        hessian_method="hybrid_tangent_fd",
        return_bundle=True,
    )

    # 1. Standard coverage (95%) with normal multiplier
    asymp_z = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=opt_params,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=2,
        ci_level=0.95,
        ci_dist="z",
        primary_estimator="sandwich",
    )

    # All positive parameter estimates must be > 0
    nat_params = asymp_z["natural_params"]
    assert np.all(nat_params > 0.0)

    # For positive parameters, transformed lower CI must be strictly positive
    trans_lo_z = asymp_z["transformed_lower_ci"]
    trans_hi_z = asymp_z["transformed_upper_ci"]
    domain_types = asymp_z["domain_types"]

    for m, dtype in enumerate(domain_types):
        if dtype == "positive":
            assert trans_lo_z[m] > 0.0, f"Param {m} lower CI must be > 0, got {trans_lo_z[m]}"
            assert trans_lo_z[m] < nat_params[m] < trans_hi_z[m]

    # Exact Log-Link Exponential CI Identity: exp(beta_unc +/- z * SE_beta) == transformed CI
    z_crit = scipy_norm.ppf(0.975)
    se_beta = asymp_z["std_errors"]
    opt_p = np.asarray(opt_params)
    init_scaling = model.unpacker_static_kwargs_["init_params_for_scaling"][
        model.unpacker_static_kwargs_["opt_params_combined_params_idx"]
    ]
    beta_unc = opt_p + init_scaling
    for m, dtype in enumerate(domain_types):
        if dtype == "positive":
            expected_lo = np.exp(beta_unc[m] - z_crit * se_beta[m])
            expected_hi = np.exp(beta_unc[m] + z_crit * se_beta[m])
            np.testing.assert_allclose(trans_lo_z[m], expected_lo, rtol=1e-12)
            np.testing.assert_allclose(trans_hi_z[m], expected_hi, rtol=1e-12)

    # 2. Extreme uncertainty test: simulate large variance where symmetric Wald lower CI < 0
    bundle_scaled = {
        "H_unreg_beta": 1e-4 * np.asarray(bundle["H_unreg_beta"]),
        "H_reg_beta": 1e-4 * np.asarray(bundle.get("H_reg_beta", np.zeros_like(bundle["H_unreg_beta"]))),
        "grad_i_beta": np.asarray(bundle["grad_i_beta"]),
        "grad_unreg_beta": np.asarray(bundle.get("grad_unreg_beta", np.sum(bundle["grad_i_beta"], axis=0))),
        "grad_reg_beta": np.zeros(len(opt_params)),
    }
    asymp_extreme = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle_scaled,
        opt_params=opt_params,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=2,
        ci_level=0.95,
        ci_dist="z",
        primary_estimator="observed_fisher",
    )

    wald_lo_extreme = asymp_extreme["natural_wald_lower_ci"]
    trans_lo_extreme = asymp_extreme["transformed_lower_ci"]

    assert np.any(wald_lo_extreme < 0.0), "Extreme SE should cause symmetric Wald CI to cross zero"
    for m, dtype in enumerate(asymp_extreme["domain_types"]):
        if dtype == "positive":
            assert trans_lo_extreme[m] > 0.0, f"Transformed lower CI must remain > 0 even with large SE, got {trans_lo_extreme[m]}"

    # 3. Full Cholesky off-diagonal correlation Fisher-z bounds strictly in (-1, 1) when Wald crosses +/- 1
    model_full = _make_theoph_model(error_type="additive", use_full_omega=True, fix_ka=True)
    model_full.fit2(df_2subj, perform_fit=False)
    opt_p_full = jnp.asarray(model_full.init_opt_params_jax_, dtype=jnp.float64)
    bundle_full = model_full.compute_outer_hessian(params=opt_p_full, return_bundle=True)

    bundle_full_scaled = {
        "H_unreg_beta": 1e-4 * np.asarray(bundle_full["H_unreg_beta"]),
        "H_reg_beta": 1e-4 * np.asarray(bundle_full.get("H_reg_beta", np.zeros_like(bundle_full["H_unreg_beta"]))),
        "grad_i_beta": np.asarray(bundle_full["grad_i_beta"]),
        "grad_unreg_beta": np.asarray(bundle_full.get("grad_unreg_beta", np.sum(bundle_full["grad_i_beta"], axis=0))),
        "grad_reg_beta": np.zeros(len(opt_p_full)),
    }
    asymp_corr = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle_full_scaled,
        opt_params=opt_p_full,
        unpacker_static_kwargs=model_full.unpacker_static_kwargs_,
        n_subjects=2,
        ci_level=0.95,
        ci_dist="z",
        omega_scale="sd_corr",
    )

    corr_found = False
    for m, dtype in enumerate(asymp_corr["domain_types"]):
        if dtype == "correlation":
            corr_found = True
            w_lo = asymp_corr["natural_wald_lower_ci"][m]
            w_hi = asymp_corr["natural_wald_upper_ci"][m]
            t_lo = asymp_corr["transformed_lower_ci"][m]
            t_hi = asymp_corr["transformed_upper_ci"][m]
            assert w_lo < -1.0 or w_hi > 1.0, "Scaled Hessian should push symmetric Wald correlation CI beyond [-1, 1]"
            assert -1.0 < t_lo < 1.0 and -1.0 < t_hi < 1.0, f"Transformed CI must lie strictly inside (-1, 1), got [{t_lo}, {t_hi}]"

    assert corr_found, "Full omega model must contain at least one correlation parameter"

    # 4. ci_distribution="t" vs "z" and ci_type options
    asymp_t = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=opt_params,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=10,
        ci_level=0.95,
        ci_dist="t",
    )
    asymp_z_10 = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=opt_params,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=10,
        ci_level=0.95,
        ci_dist="z",
    )
    t_width = asymp_t["transformed_upper_ci"] - asymp_t["transformed_lower_ci"]
    z_width = asymp_z_10["transformed_upper_ci"] - asymp_z_10["transformed_lower_ci"]
    assert np.all(t_width > z_width), "Student-t intervals must be strictly wider than Normal-z intervals"

    # Verify ci_type parameter in compute_asymptotic_ci
    asymp_both = model.compute_asymptotic_ci(ci_type="both")
    asymp_wald = model.compute_asymptotic_ci(ci_type="wald")
    asymp_trans = model.compute_asymptotic_ci(ci_type="transformed")
    np.testing.assert_allclose(asymp_wald["lower_ci"], asymp_both["natural_wald_lower_ci"])
    np.testing.assert_allclose(asymp_trans["lower_ci"], asymp_both["transformed_lower_ci"])


# =============================================================================
# Test 4: Conditioning kappa(R), Collinearity Diagnostics, and Correlation Matrices
# =============================================================================
def test_conditioning_collinearity_and_correlations():
    """Verify spectral condition number kappa(R), collinearity warning, and off-diagonal collinear correlation."""
    # 1. Well-conditioned diagonal information matrix
    R_well = np.diag([2.0, 5.0, 10.0])
    cond_well = compute_hessian_conditioning(R_well, collinearity_threshold=1e3)
    assert cond_well["is_positive_definite"] is True
    assert cond_well["condition_number"] == pytest.approx(5.0, rel=1e-6)
    assert cond_well["collinearity_warning"] is False

    # 2. Ill-conditioned / nearly singular information matrix
    R_ill = np.diag([1e-5, 2.0, 10.0])
    cond_ill = compute_hessian_conditioning(R_ill, collinearity_threshold=1e3)
    assert cond_ill["is_positive_definite"] is True
    assert cond_ill["condition_number"] > 1e3
    assert cond_ill["collinearity_warning"] is True

    # 3. Indefinite / non-positive-definite information matrix
    R_indef = np.diag([-1.0, 2.0, 10.0])
    cond_indef = compute_hessian_conditioning(R_indef, collinearity_threshold=1e3)
    assert cond_indef["is_positive_definite"] is False
    assert cond_indef["collinearity_warning"] is True

    # 4. Correlation matrix properties: unit diagonal and bounded in [-1.0, 1.0]
    cov = np.array([
        [4.0, 1.2, -0.8],
        [1.2, 9.0, 2.1],
        [-0.8, 2.1, 1.0],
    ])
    corr = compute_correlation_matrix(cov)
    np.testing.assert_allclose(np.diag(corr), [1.0, 1.0, 1.0], rtol=1e-12)
    assert np.all(corr >= -1.0) and np.all(corr <= 1.0)
    assert np.allclose(corr, corr.T)

    # 5. Nearly collinear covariance matrix with off-diagonal correlation > 0.999
    v0 = np.array([1.0, 2.0, 3.0, 4.0])
    v1 = v0 + 1e-5 * np.array([1.0, 0.0, 0.0, 0.0])
    v2 = np.array([0.5, -1.0, 2.0, 0.0])
    J = np.column_stack([v0, v1, v2])
    R_collinear = J.T @ J
    cond_collinear = compute_hessian_conditioning(R_collinear, collinearity_threshold=1e3)
    assert cond_collinear["condition_number"] > 1e3
    assert cond_collinear["collinearity_warning"] is True

    cov_collinear, _ = invert_hessian_robust(R_collinear)
    corr_collinear = compute_correlation_matrix(cov_collinear)
    assert abs(corr_collinear[0, 1]) > 0.999, f"Collinear matrix must flag off-diagonal correlation > 0.999, got {corr_collinear[0, 1]}"


# =============================================================================
# Test 5: End-to-End Post-Fit Integration on Converged Theophylline & nlmixr2 Parity
# =============================================================================
def test_theoph_nlmixr2_se_parity_and_post_fit_integration():
    """Verify post_fit integration on converged 12-subject Theophylline baseline against nlmixr2 reference."""
    # 1. Module export verification via facade
    from niceode.fit_result import (
        FitResult as FacadeFitResult,
        compute_asymptotic_inference_from_hessian_bundle as facade_compute_asymp,
        unpack_natural_param_vector_jax as facade_unpack,
        transform_hessian_beta_to_phi as facade_trans_beta,
        transform_hessian_phi_to_beta as facade_trans_phi,
    )
    assert FacadeFitResult is FitResult
    assert facade_compute_asymp is compute_asymptotic_inference_from_hessian_bundle
    assert facade_unpack is unpack_natural_param_vector_jax
    assert facade_trans_beta is transform_hessian_beta_to_phi
    assert facade_trans_phi is transform_hessian_phi_to_beta

    # 2. Construct 12-subject Theophylline converged model
    df_theoph = load_theoph_dataset()
    pb = load_baseline("theoph_exact_post_fit_default")

    model = _build_theoph_12subj_model(
        batch_id="stage4_nlmixr2_verification",
        model_name="theoph_exact_default",
        exact_focei=True,
        log_to_mlflow=False,
    )
    model.fit2(df_theoph, perform_fit=False)
    init_scaling = model.unpacker_static_kwargs_["init_params_for_scaling"]

    # 3. Verify get_robust_ci_foce_jax cleanly raises ValueError when outer_hessian_bundle and analytic_hess_fn are omitted (G1)
    with pytest.raises(ValueError, match="outer_hessian_bundle or analytic_hess_fn must be provided"):
        dummy_res = FitResult(fit_method="dummy", x=np.array([1.0]), state=None, fun=0.0, nit=1, success=True)
        get_robust_ci_foce_jax(
            scipy_result=dummy_res,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            compiled_value_and_grad_fn=lambda p: (0.0, np.zeros_like(p)),
            jax_objective_function_predict=lambda p: (0.0, {}),
            bfgs_inv_hess=np.eye(1),
            n_subjects=10,
            hessian_source="analytic",
            outer_hessian_bundle=None,
            analytic_hess_fn=None,
        )

    # Parameter values from the converged exact FOCE-I optimization
    beta_unconstrained = np.array([
        1.0245278572466971,   # cl
        0.3916267811410207,   # ka
        3.4656816087003146,   # vd
        -1.289366422914331,   # sigma_const
        -2.0107000330765605,  # sigma_prop
        -1.370119860346135,   # omega_cl
        -0.4699901802872328,  # omega_ka
        -2.0730493066891276,  # omega_vd
    ])
    x_opt = beta_unconstrained - init_scaling

    model.fit_result_ = FitResult(
        fit_method="jaxopt-scipy",
        x=x_opt,
        state=None,
        b_i=np.array(pb["b_i"]),
        fun=pb["fun"],
        nit=pb["nit"],
        success=True,
    )

    # Run post_fit with Observed Fisher (robust=False)
    model.post_fit(
        hessian_source="analytic",
        robust=False,
        ci_distribution="z",
        log_to_mlflow=False,
    )

    fit_res = model.fit_result_
    assert fit_res.r_matrix is not None
    assert fit_res.s_matrix is not None
    assert fit_res.cov_r is not None
    assert fit_res.cov_sandwich is not None
    assert fit_res.condition_number_r < np.inf
    assert fit_res.asymptotic_inference is not None

    summary_df = fit_res.param_summary
    for col in [
        "natural_param_val",
        "natural_param_se",
        "natural_param_rse",
        "natural_wald_lower_ci95",
        "natural_wald_upper_ci95",
        "transformed_lower_ci95",
        "transformed_upper_ci95",
    ]:
        assert col in summary_df.columns, f"Expected column {col} in param_summary"

    # Verify nlmixr2 point estimates parity (from theoph_comparison_report.md)
    # CL ~ 2.785, V ~ 32.00, ka ~ 1.48, omega_CL ~ 0.254, omega_V ~ 0.126, omega_ka ~ 0.625, sigma_add ~ 0.275, sigma_prop ~ 0.134
    val_map = dict(zip(summary_df["fit_result_summary_name"], summary_df["natural_param_val"]))
    assert abs(val_map["cl_pop"] - 2.785) < 0.05
    assert abs(val_map["vd_pop"] - 32.00) < 0.5
    assert abs(val_map["ka_pop"] - 1.48) < 0.05
    assert abs(val_map["omega_cl"] - 0.254) < 0.02
    assert abs(val_map["omega_vd"] - 0.126) < 0.02
    assert abs(val_map["omega_ka"] - 0.625) < 0.03
    assert abs(val_map["sigma_ode0_ode1_const"] - 0.275) < 0.02
    assert abs(val_map["sigma_ode0_ode1_prop"] - 0.134) < 0.02

    # Verify strictly positive standard errors and confidence intervals for ALL 8 parameters (including variance parameters!)
    for _, row in summary_df.iterrows():
        pname = row["fit_result_summary_name"]
        se = row["natural_param_se"]
        trans_lo = row["transformed_lower_ci95"]
        assert se > 0.0 and np.isfinite(se), f"Parameter {pname} must have positive finite SE, got {se}"
        assert trans_lo > 0.0 and np.isfinite(trans_lo), f"Parameter {pname} must have positive finite transformed CI lower bound, got {trans_lo}"

    # Verify bundle invalidation when toggling use_gn_ift_in_hessian=True
    asymp_exact = model.compute_asymptotic_ci(use_gn_ift_in_hessian=False, robust=False, ci_distribution="z")
    asymp_gn = model.compute_asymptotic_ci(use_gn_ift_in_hessian=True, robust=False, ci_distribution="z")
    assert not np.allclose(asymp_gn["r_matrix"], asymp_exact["r_matrix"]), "use_gn_ift_in_hessian=True must produce distinct Gauss-Newton IFT Hessian"


# =============================================================================
# Test 6: Legacy Baseline Backward Compatibility
# =============================================================================
def test_legacy_baseline_backward_compatibility():
    """Verify that calling post_fit with legacy ci_method='fisher_information' preserves legacy structure."""
    df = load_theoph_dataset().copy()
    df_sub = df[df["ID"].isin([1, 2])].copy()

    model = _make_theoph_model(error_type="additive", fix_ka=True)
    model.fit2(df_sub, perform_fit=False)

    model.fit_result_ = FitResult(
        fit_method="jaxopt-scipy",
        x=model.init_opt_params_jax_,
        state=None,
        fun=120.0,
        nit=5,
        success=True,
    )

    # Calling post_fit with legacy ci_method
    model.post_fit(
        ci_method="fisher_information",
        ci_level=0.95,
        ci_distribution="t",
        log_to_mlflow=False,
    )

    fit_res = model.fit_result_
    summary_df = fit_res.param_summary

    # Legacy expected columns must exist
    legacy_cols = [
        "fitted_param_val",
        "fitted_param_sd",
        "fitted_param_rse",
        "fitted_params_lower_ci95",
        "fitted_params_upper_ci95",
        "back_transformed_param_val",
        "back_transformed_lower_ci95",
        "back_transformed_upper_ci95",
    ]
    for col in legacy_cols:
        assert col in summary_df.columns, f"Legacy column {col} missing from param_summary"

    # Verify that s_matrix is populated
    assert fit_res.s_matrix is not None
    assert fit_res.cov_sandwich is not None

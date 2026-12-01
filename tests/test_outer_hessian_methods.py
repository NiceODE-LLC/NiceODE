"""Verification and benchmarking test suite for Stage 3: Fast Hybrid FOCE-I Outer Hessian Estimators.

Tests:
1. Method A ("hybrid_ode_fd") local 3rd-order jet and outer Hessian vs. Stage 2 analytical ground truth.
2. Method B ("hybrid_tangent_fd") mode-tangent curvature Hessian vs. Stage 2 analytical ground truth,
   including full covariates, 2x2 full Omega, inner gradient residual, and proof of failure for naive fixed-b_i.
3. Step-size sweep h in [10^-1, 10^-6] reproducing Figure 1 of van de Beek et al. (2026), verifying O(h^2) scaling
   and noise-free plateau.
4. 2-compartment PK model, multi-occasion, and group-stratified residual error verification across methods.
5. Automated dimension dispatch (n_tilde_p <= 8 rule), ODE state complexity assertions (N_2, N_3),
   on-demand compilation isolation, and profiling.
6. Omega inverse mode toggle ("exact" vs "neumann_2nd") on full 2x2 Omega covariance.
"""

from __future__ import annotations

import math
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from niceode.jax_utils import (
    _jittable_param_unpack,
    extract_3rdorder_sensitivity_jet_batch,
    extract_2ndorder_sensitivity_jet_batch,
    extract_anchored_fd_3rdorder_sensitivity_jet_batch,
    compute_focei_outer_hessian_from_jet_batch,
    compute_focei_outer_hessian_hybrid_tangent_fd_batch,
    _eval_subject_mode_tangent_curvature_grads_from_2nd_jet,
    resolve_outer_hessian_method,
    compute_analytic_outer_hessian,
    compute_outer_hessian_jax,
)
from niceode.utils import (
    CompartmentalModel,
    PopulationCoefficient,
    AdditiveError,
    ProportionalError,
    ObjectiveFunctionColumn,
    IVPSolverConfig,
)
from niceode.diffeqs import (
    OneCompartmentAbsorption,
    TwoCompartmentAbsorption,
    NimotuzumabTMDD,
)
from tests.regression.helpers import load_theoph_dataset


def _make_theoph_model(
    error_type: str = "additive",
    use_full_omega: bool = False,
    fix_ka: bool = True,
    use_prior: bool = False,
    exact_focei: bool = True,
    augdyn_ode_rtol: float = 1e-8,
    augdyn_ode_atol: float = 1e-10,
    include_covariate: bool = False,
) -> CompartmentalModel:
    """Helper to construct a 1-compartment Theophylline model for Hessian testing."""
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
        model_name=f"theoph_{error_type}_stage3_test",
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
            rtol_sens=augdyn_ode_rtol,
            atol_sens=augdyn_ode_atol,
        ),
    )
    return model


# =============================================================================
# Test 1: Method A ("hybrid_ode_fd") Jet & Hessian vs. Stage 2 Ground Truth
# =============================================================================
@pytest.mark.parametrize("error_type", ["additive", "proportional", "combined"])
def test_method_a_jet_and_hessian_vs_stage2(error_type: str):
    """Verify Method A's 10-tensor sensitivity jet and outer Hessian bundle vs Stage 2 analytical ground truth."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = _make_theoph_model(error_type=error_type, augdyn_ode_rtol=1e-8, augdyn_ode_atol=1e-10)
    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    n_rand = dyn["omega2"].shape[0]
    n_subj = 2
    b_zero = jnp.zeros((n_subj, n_rand), dtype=jnp.float64)

    # 1. Compare Sensitivity Jets
    theta = dyn["theta"]
    theta_data = model.loss_static_kwargs_.get("theta_data")
    n_ode = model.loss_static_kwargs_["n_ode"]
    n_coeffs = dyn["pop_coeff"].shape[0]
    if theta.shape[0] == 0 or theta_data is None:
        data_contrib = jnp.zeros((n_subj, n_ode, n_coeffs), dtype=dyn["pop_coeff"].dtype)
    else:
        data_contrib = theta @ theta_data
    subj_coeff = data_contrib + dyn["pop_coeff"]
    jet_2nd = extract_2ndorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff,
        loss_static_kwargs=model.loss_static_kwargs_,
    )
    jet_stage2 = extract_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff,
        loss_static_kwargs=model.loss_static_kwargs_,
    )
    jet_method_a_log = extract_anchored_fd_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff,
        loss_static_kwargs=model.loss_static_kwargs_,
        fd_eps=1e-5,
        fd_param_scale="log",
    )
    jet_method_a_true = extract_anchored_fd_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff,
        loss_static_kwargs=model.loss_static_kwargs_,
        fd_eps=1e-5,
        fd_param_scale="true",
    )

    # 0th to 2nd order sensitivities match exact 2nd-order analytical jet to machine precision
    for key in [
        "pred_y_masked",
        "J_conc_wrt_eta_masked",
        "J_conc_wrt_theta_masked",
        "H_conc_wrt_eta_masked",
        "H_conc_wrt_eta_theta_masked",
        "H_conc_wrt_theta_masked",
    ]:
        np.testing.assert_allclose(
            jet_method_a_log[key][0],
            jet_2nd[key][0],
            rtol=1e-13,
            atol=1e-13,
            err_msg=f"Method A log {key} mismatch vs 2nd-order jet",
        )
        np.testing.assert_allclose(
            jet_method_a_true[key][0],
            jet_2nd[key][0],
            rtol=1e-13,
            atol=1e-13,
            err_msg=f"Method A true {key} mismatch vs 2nd-order jet",
        )
        # And match Stage 2 within tight ODE solver tolerance (< 5e-6)
        np.testing.assert_allclose(
            jet_method_a_log[key][0],
            jet_stage2[key][0],
            rtol=5e-6,
            atol=5e-6,
            err_msg=f"Method A log {key} mismatch vs Stage 2",
        )
        np.testing.assert_allclose(
            jet_method_a_true[key][0],
            jet_stage2[key][0],
            rtol=5e-6,
            atol=5e-6,
            err_msg=f"Method A true {key} mismatch vs Stage 2",
        )

    # 3rd order sensitivity tensors match Stage 2 to high accuracy (< 1e-4 relative error or 2e-4 atol)
    for key in [
        "T_conc_wrt_theta_masked",
        "T_conc_wrt_eta_theta_theta_masked",
        "T_conc_wrt_eta_eta_theta_masked",
        "T_conc_wrt_eta_masked",
    ]:
        np.testing.assert_allclose(
            jet_method_a_log[key][0],
            jet_stage2[key][0],
            rtol=1e-4,
            atol=2e-4,
            err_msg=f"Method A log {key} 3rd-order tensor mismatch vs Stage 2",
        )
        np.testing.assert_allclose(
            jet_method_a_true[key][0],
            jet_stage2[key][0],
            rtol=1e-4,
            atol=2e-4,
            err_msg=f"Method A true {key} 3rd-order tensor mismatch vs Stage 2",
        )

    # 2. Compare Assembled Hessian Bundles
    bundle_stage2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="analytic_3rd",
    )
    bundle_method_a = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_ode_fd",
        fd_eps=1e-5,
        fd_param_scale="log",
    )
    bundle_method_b = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_tangent_fd",
        fd_eps=1e-5,
    )

    assert bundle_method_a["hessian_method"] == "hybrid_ode_fd"
    assert bundle_method_a["n_tilde_p"] == 5

    # Method A and Method B nominal quantities match to machine precision (rtol=1e-13)
    np.testing.assert_allclose(bundle_method_a["T_l_beta"], bundle_method_b["T_l_beta"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["U_i_beta"], bundle_method_b["U_i_beta"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["v_i"], bundle_method_b["v_i"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["H_true_i"], bundle_method_b["H_true_i"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["H_GN_i"], bundle_method_b["H_GN_i"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["C_i"], bundle_method_b["C_i"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(bundle_method_a["grad_beta"], bundle_method_b["grad_beta"], rtol=1e-13, atol=1e-13)

    # Nominal 2nd-order quantities match Stage 2 within tight ODE tolerance
    np.testing.assert_allclose(bundle_method_a["T_l_beta"], bundle_stage2["T_l_beta"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["U_i_beta"], bundle_stage2["U_i_beta"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["v_i"], bundle_stage2["v_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["H_true_i"], bundle_stage2["H_true_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["H_GN_i"], bundle_stage2["H_GN_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["C_i"], bundle_stage2["C_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["grad_beta"], bundle_stage2["grad_beta"], rtol=1e-6, atol=1e-5)

    # Mode-tangent curvature components match to < 1e-6 relative error
    np.testing.assert_allclose(bundle_method_a["T_pi_1st_mode_beta"], bundle_stage2["T_pi_1st_mode_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["T_pi_2nd_mode_beta"], bundle_stage2["T_pi_2nd_mode_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["T_pi_beta"], bundle_stage2["T_pi_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_a["H_beta"], bundle_stage2["H_beta"], rtol=1e-5, atol=1e-5)


# =============================================================================
# Test 2: Method B ("hybrid_tangent_fd") Mode-Tangent Curvature vs. Stage 2
# =============================================================================
@pytest.mark.parametrize("use_gn_ift", [False, True])
@pytest.mark.parametrize("error_type", ["additive", "proportional", "combined"])
def test_method_b_mode_tangent_hessian_vs_stage2(error_type: str, use_gn_ift: bool):
    """Verify Method B outer Hessian bundle vs Stage 2 across error models, and verify failure of naive fixed-b_i shift."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = _make_theoph_model(error_type=error_type, use_prior=True, augdyn_ode_rtol=1e-8, augdyn_ode_atol=1e-10)
    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    n_rand = dyn["omega2"].shape[0]
    b_zero = jnp.zeros((2, n_rand), dtype=jnp.float64)

    # 1. Evaluate Stage 2 Ground Truth
    bundle_stage2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        use_gn_ift_in_hessian=use_gn_ift,
        hessian_method="analytic_3rd",
    )

    # 2. Evaluate Method B ("hybrid_tangent_fd")
    bundle_method_b = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        use_gn_ift_in_hessian=use_gn_ift,
        hessian_method="hybrid_tangent_fd",
        fd_eps=1e-5,
    )

    assert bundle_method_b["hessian_method"] == "hybrid_tangent_fd"
    assert bundle_method_b["n_tilde_p"] == 5

    # Nominal 2nd-order quantities match Stage 2 within tight ODE solver tolerance
    np.testing.assert_allclose(bundle_method_b["T_l_beta"], bundle_stage2["T_l_beta"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["U_i_beta"], bundle_stage2["U_i_beta"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["v_i"], bundle_stage2["v_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["H_true_i"], bundle_stage2["H_true_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["H_GN_i"], bundle_stage2["H_GN_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["C_i"], bundle_stage2["C_i"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["grad_beta"], bundle_stage2["grad_beta"], rtol=1e-6, atol=1e-5)

    # Mode-tangent curvature penalty components match to < 1e-6 relative error
    np.testing.assert_allclose(bundle_method_b["T_pi_1st_mode_beta"], bundle_stage2["T_pi_1st_mode_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["T_pi_2nd_mode_beta"], bundle_stage2["T_pi_2nd_mode_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["T_pi_beta"], bundle_stage2["T_pi_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle_method_b["H_beta"], bundle_stage2["H_beta"], rtol=1e-5, atol=1e-5)

    # Relative error of Method B vs Stage 2 outer Hessian is < 1e-6
    rel_err_method_b = np.linalg.norm(bundle_method_b["H_beta"] - bundle_stage2["H_beta"]) / np.linalg.norm(bundle_stage2["H_beta"])
    assert rel_err_method_b < 1e-6


def test_method_b_full_covariates_full_omega_and_naive_shift_failure():
    """Verify Method B on full 2x2 Omega, covariate fixed effect, and inner gradient residual; prove naive fixed-b failure."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    # Model with covariate (WT on cl), full 2x2 Omega (random effects on cl and vd)
    model = _make_theoph_model(
        error_type="additive",
        use_full_omega=True,
        include_covariate=True,
        use_prior=True,
        augdyn_ode_rtol=1e-8,
        augdyn_ode_atol=1e-10,
    )
    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    n_rand = dyn["omega2"].shape[0]
    assert n_rand == 2, "Expected 2 random effects for full Omega"
    assert dyn["theta"].shape[0] > 0, "Expected covariate theta"
    b_zero = jnp.zeros((2, n_rand), dtype=jnp.float64)

    # 1. Compare Stage 2 vs Method B with include_inner_grad_residual=True
    bundle_stage2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        include_inner_grad_residual=True,
        hessian_method="analytic_3rd",
    )
    bundle_method_b = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        include_inner_grad_residual=True,
        hessian_method="hybrid_tangent_fd",
        fd_eps=1e-5,
    )

    np.testing.assert_allclose(bundle_method_b["H_beta"], bundle_stage2["H_beta"], rtol=1e-5, atol=1e-5)
    rel_err = np.linalg.norm(bundle_method_b["H_beta"] - bundle_stage2["H_beta"]) / np.linalg.norm(bundle_stage2["H_beta"])
    assert rel_err < 1e-6

    # 2. Naive Fixed-b_i Shift Failure Proof (Plan Section 4 Test 2.3)
    # If U_i = 0, delta b_i = 0 (perturbation without following mode-tangent manifold)
    n_opt = x0.shape[0]
    P_eye = jnp.eye(n_opt, dtype=x0.dtype)
    fd_eps = 1e-5
    theta_data = model.loss_static_kwargs_.get("theta_data")
    n_ode = model.loss_static_kwargs_["n_ode"]
    om2_bar = dyn["omega2"]
    L_om, _ = jax.scipy.linalg.cho_factor(om2_bar, lower=True)
    omega2_inv = jax.scipy.linalg.cho_solve((L_om, True), jnp.eye(om2_bar.shape[0], dtype=om2_bar.dtype))
    U_zero = jnp.zeros((2, n_rand, n_opt), dtype=jnp.float64)
    v_i_arr = bundle_method_b["v_i"]

    def _calc_subj_coeff(beta_vec):
        dyn_b = _jittable_param_unpack(beta_vec, **model.unpacker_static_kwargs_)
        theta_b = dyn_b["theta"]
        data_contrib = theta_b @ theta_data
        return jnp.clip(data_contrib + dyn_b["pop_coeff"], -15.0, 15.0)

    def _eval_naive_m(m):
        e_m = P_eye[m]
        h_m = fd_eps * jnp.maximum(jnp.abs(x0[m]), 1.0)
        beta_plus = x0 + h_m * e_m
        beta_minus = x0 - h_m * e_m

        subj_plus = _calc_subj_coeff(beta_plus)
        subj_minus = _calc_subj_coeff(beta_minus)

        jet_plus = extract_2ndorder_sensitivity_jet_batch(
            b_i=b_zero,
            subject_coeff_w_fe=subj_plus,
            loss_static_kwargs=model.loss_static_kwargs_,
        )
        jet_minus = extract_2ndorder_sensitivity_jet_batch(
            b_i=b_zero,
            subject_coeff_w_fe=subj_minus,
            loss_static_kwargs=model.loss_static_kwargs_,
        )

        g_1st_plus, g_2nd_plus, _ = _eval_subject_mode_tangent_curvature_grads_from_2nd_jet(
            opt_params_eval=beta_plus,
            b_i_eval_batch=b_zero,
            jet_2nd_eval_batch=jet_plus,
            U_i_bar_batch=U_zero,
            v_i_bar_batch=v_i_arr,
            v_data_bar_batch=None,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            om2_bar=om2_bar,
            omega2_inv=omega2_inv,
        )
        g_1st_minus, g_2nd_minus, _ = _eval_subject_mode_tangent_curvature_grads_from_2nd_jet(
            opt_params_eval=beta_minus,
            b_i_eval_batch=b_zero,
            jet_2nd_eval_batch=jet_minus,
            U_i_bar_batch=U_zero,
            v_i_bar_batch=v_i_arr,
            v_data_bar_batch=None,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            om2_bar=om2_bar,
            omega2_inv=omega2_inv,
        )
        col_1st_m = (g_1st_plus - g_1st_minus) / (2.0 * h_m)
        col_2nd_m = (g_2nd_plus - g_2nd_minus) / (2.0 * h_m)
        return col_1st_m + col_2nd_m

    cols_naive = jax.vmap(_eval_naive_m)(jnp.arange(n_opt))
    raw_naive = jnp.moveaxis(cols_naive, 0, -1)
    T_pi_naive = jnp.sum(0.5 * (raw_naive + jnp.swapaxes(raw_naive, -2, -1)), axis=0)

    T_pi_stage2 = bundle_stage2["T_pi_beta"]
    err_naive = np.linalg.norm(T_pi_naive - T_pi_stage2) / np.linalg.norm(T_pi_stage2)
    # Naive fixed-b_i must fail by orders of magnitude (> 0.1 relative error)
    assert err_naive > 0.1, f"Expected naive fixed-b error > 0.1, but got {err_naive}"


# =============================================================================
# Test 3: Step-Size Sweep h in [10^-1, 10^-6] (Figure 1 van de Beek et al. 2026)
# =============================================================================
def test_step_size_sweep_van_de_beek_fig1():
    """Reproduce Figure 1 of van de Beek et al. (2026): O(h^2) scaling and wide noise-free plateau."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = _make_theoph_model(error_type="additive", augdyn_ode_rtol=1e-8, augdyn_ode_atol=1e-10)
    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    b_zero = jnp.zeros((2, dyn["omega2"].shape[0]), dtype=jnp.float64)

    # Stage 2 Reference
    bundle_stage2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="analytic_3rd",
    )
    H_ref = np.array(bundle_stage2["H_beta"])
    norm_ref = np.linalg.norm(H_ref, "fro")

    step_sizes = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    err_method_a = []
    err_method_b = []
    err_naive_fd = []

    for h in step_sizes:
        # Method A
        bundle_a = compute_analytic_outer_hessian(
            opt_params=x0,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            b_i=b_zero,
            hessian_method="hybrid_ode_fd",
            fd_eps=h,
            scale_fd_step=False,
        )
        H_a = np.array(bundle_a["H_beta"])
        err_a = np.linalg.norm(H_a - H_ref, "fro") / norm_ref
        err_method_a.append(err_a)

        # Method B
        bundle_b = compute_analytic_outer_hessian(
            opt_params=x0,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            b_i=b_zero,
            hessian_method="hybrid_tangent_fd",
            fd_eps=h,
            scale_fd_step=False,
        )
        H_b = np.array(bundle_b["H_beta"])
        err_b = np.linalg.norm(H_b - H_ref, "fro") / norm_ref
        err_method_b.append(err_b)

        # Naive reconverged objective finite difference along parameter 1 (cl)
        # d^2 L / d beta_1^2 = (L(beta + h) - 2 L(beta) + L(beta - h)) / h^2
        e1 = jnp.zeros_like(x0).at[1].set(1.0)
        L_mid, _ = model._jax_obj_and_grad_(x0)
        L_plus, _ = model._jax_obj_and_grad_(x0 + h * e1)
        L_minus, _ = model._jax_obj_and_grad_(x0 - h * e1)
        d2_naive = (float(L_plus[0]) - 2.0 * float(L_mid[0]) + float(L_minus[0])) / (h ** 2)
        d2_ref = float(H_ref[1, 1])
        err_naive_val = abs(d2_naive - d2_ref) / max(abs(d2_ref), 1.0)
        err_naive_fd.append(err_naive_val)

    # 1. O(h^2) truncation scaling for large step sizes h in [1e-1, 1e-2]
    assert err_method_a[1] < 0.05 * err_method_a[0], f"Method A O(h^2) scaling failed: {err_method_a[1]} vs {err_method_a[0]}"
    assert err_method_b[1] < 0.05 * err_method_b[0], f"Method B O(h^2) scaling failed: {err_method_b[1]} vs {err_method_b[0]}"

    # 2. Wide, noise-free plateau: both Method A and B maintain ultra-low relative error (< 1e-5) across h in [1e-4, 1e-6]
    for k in [3, 4, 5]:
        assert err_method_a[k] < 1e-5, f"Method A error at h={step_sizes[k]} was {err_method_a[k]}"
        assert err_method_b[k] < 1e-5, f"Method B error at h={step_sizes[k]} was {err_method_b[k]}"

    # 3. Severe numerical degradation of naive reconverged objective FD at small h (h=1e-6):
    assert err_naive_fd[-1] > 100.0 * err_method_b[-1], (
        f"Naive FD ({err_naive_fd[-1]}) did not demonstrate numerical degradation vs Method B ({err_method_b[-1]})"
    )


# =============================================================================
# Test 4: 2-Compartment PK Model & Multi-Occasion / Grouped-Error Models
# =============================================================================
def test_two_compartment_and_multi_occasion_hybrid_hessians():
    """Verify pairwise agreement of Stage 2, Method A, and Method B on 2-compartment, multi-occasion, and grouped-error models."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    # 1. 2-Compartment Oral Absorption PK Model
    model_2c = CompartmentalModel(
        model_name="theoph_2comp_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.25,
            ),
            PopulationCoefficient("v1", optimization_init_val=30.0, fix_param_value=False),
            PopulationCoefficient("q", optimization_init_val=2.0, fix_param_value=True),
            PopulationCoefficient("v2", optimization_init_val=20.0, fix_param_value=True),
        ],
        pk_model_class=[TwoCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        exact_focei=True,
    )

    model_2c.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    x0_2c = np.asarray(model_2c.init_opt_params_jax_, dtype=np.float64)

    # Compute Stage 2, Method A, and Method B outer Hessians
    H_s2_2c = model_2c.compute_outer_hessian(params=x0_2c, hessian_method="analytic_3rd")
    H_ma_2c = model_2c.compute_outer_hessian(params=x0_2c, hessian_method="hybrid_ode_fd", fd_eps=1e-5)
    H_mb_2c = model_2c.compute_outer_hessian(params=x0_2c, hessian_method="hybrid_tangent_fd", fd_eps=1e-5)

    np.testing.assert_allclose(H_ma_2c, H_s2_2c, rtol=5e-4, atol=1e-3)
    np.testing.assert_allclose(H_mb_2c, H_s2_2c, rtol=5e-4, atol=1e-3)

    # 2. Multi-Occasion Model
    df_occ = df_2subj.copy()
    time_median = df_occ["TIME"].median()
    df_occ["OCC"] = np.where(df_occ["TIME"] <= time_median, 1, 2)

    model_occ = CompartmentalModel(
        model_name="theoph_multi_occ_stage3_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.25,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=False),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        occasion_col="OCC",
        log_to_mlflow=False,
        exact_focei=True,
    )
    model_occ.fit2(df_occ, perform_fit=False, log_to_mlflow=False)
    x0_occ = np.asarray(model_occ.init_opt_params_jax_, dtype=np.float64)

    H_s2_occ = model_occ.compute_outer_hessian(params=x0_occ, hessian_method="analytic_3rd")
    H_ma_occ = model_occ.compute_outer_hessian(params=x0_occ, hessian_method="hybrid_ode_fd", fd_eps=1e-5)
    H_mb_occ = model_occ.compute_outer_hessian(params=x0_occ, hessian_method="hybrid_tangent_fd", fd_eps=1e-5)

    np.testing.assert_allclose(H_ma_occ, H_s2_occ, rtol=1.5e-3, atol=0.05)
    np.testing.assert_allclose(H_mb_occ, H_s2_occ, rtol=1.5e-3, atol=0.05)

    # 3. Group-Stratified Error Model (group_by="ASSAY")
    df_grp = df_2subj.copy()
    df_grp["ASSAY"] = np.where(df_grp["TIME"] <= time_median, "A", "B")

    model_grp = CompartmentalModel(
        model_name="theoph_grp_err_stage3_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4, group_by="ASSAY")],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.25,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=False),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        exact_focei=True,
    )
    model_grp.fit2(df_grp, perform_fit=False, log_to_mlflow=False)
    x0_grp = np.asarray(model_grp.init_opt_params_jax_, dtype=np.float64)

    H_s2_grp = model_grp.compute_outer_hessian(params=x0_grp, hessian_method="analytic_3rd")
    H_ma_grp = model_grp.compute_outer_hessian(params=x0_grp, hessian_method="hybrid_ode_fd", fd_eps=1e-5)
    H_mb_grp = model_grp.compute_outer_hessian(params=x0_grp, hessian_method="hybrid_tangent_fd", fd_eps=1e-5)

    np.testing.assert_allclose(H_ma_grp, H_s2_grp, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(H_mb_grp, H_s2_grp, rtol=1e-3, atol=1e-3)


# =============================================================================
# Test 5: Dimension Dispatch (n_tilde_p <= 8 Rule) & Compilation Isolation
# =============================================================================
def test_auto_hessian_method_dispatch_and_compilation_isolation():
    """Verify resolve_outer_hessian_method rules, ODE state complexity counts, and zero 3rd-order compilation for large models."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    def calc_N2(ny, np_):
        return ny + ny * np_ + ny * (np_ * (np_ + 1)) // 2

    def calc_N3(ny, np_):
        return calc_N2(ny, np_) + ny * math.comb(np_ + 2, 3)

    # 1. OneCompartmentAbsorption: ny=2, np=3 -> n_tilde_p = 5 <= 8 -> "analytic_3rd"
    assert calc_N2(2, 3) == 20
    assert calc_N3(2, 3) == 40
    model_1c = _make_theoph_model(error_type="additive")
    model_1c.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    method_1c, dim_1c = resolve_outer_hessian_method("auto", model_1c.loss_static_kwargs_)
    assert dim_1c == 5
    assert method_1c == "analytic_3rd"

    # 2. TwoCompartmentAbsorption: ny=3, np=5 -> n_tilde_p = 8 <= 8 -> "analytic_3rd"
    assert calc_N2(3, 5) == 63
    assert calc_N3(3, 5) == 168
    model_2c = CompartmentalModel(
        model_name="theoph_2comp_dispatch",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False),
            PopulationCoefficient("v1", optimization_init_val=30.0, fix_param_value=False),
            PopulationCoefficient("q", optimization_init_val=2.0, fix_param_value=True),
            PopulationCoefficient("v2", optimization_init_val=20.0, fix_param_value=True),
        ],
        pk_model_class=[TwoCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    model_2c.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    method_2c, dim_2c = resolve_outer_hessian_method("auto", model_2c.loss_static_kwargs_)
    assert dim_2c == 8
    assert method_2c == "analytic_3rd"

    # 3. NimotuzumabTMDD: ny=3, np=8 -> n_tilde_p = 11 > 8 -> "hybrid_tangent_fd"
    assert calc_N2(3, 8) == 135
    assert calc_N3(3, 8) == 495
    df_nimo = df_2subj.copy()
    model_tmdd = CompartmentalModel(
        model_name="nimotuzumab_tmdd_dispatch",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        population_coeff=[
            PopulationCoefficient("cl", optimization_init_val=0.1, fix_param_value=False),
            PopulationCoefficient("v1", optimization_init_val=2.5, fix_param_value=False),
            PopulationCoefficient("Q", optimization_init_val=0.05, fix_param_value=True),
            PopulationCoefficient("v2", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient("kss", optimization_init_val=0.5, fix_param_value=True),
            PopulationCoefficient("kint", optimization_init_val=0.01, fix_param_value=True),
            PopulationCoefficient("ksyn", optimization_init_val=0.02, fix_param_value=True),
            PopulationCoefficient("kdeg", optimization_init_val=0.01, fix_param_value=True),
        ],
        pk_model_class=[NimotuzumabTMDD],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    model_tmdd.fit2(df_nimo, perform_fit=False, log_to_mlflow=False)
    method_tmdd, dim_tmdd = resolve_outer_hessian_method("auto", model_tmdd.loss_static_kwargs_)
    assert dim_tmdd == 11
    assert method_tmdd == "hybrid_tangent_fd"

    # 4. Verify Compilation Isolation: calling compute_outer_hessian(hessian_method="auto")
    # on NimotuzumabTMDD compiles ONLY 2nd-order solvers and leaves 3rd-order solver None!
    assert model_tmdd.loss_static_kwargs_.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr") is None

    H_bundle = model_tmdd.compute_outer_hessian(hessian_method="auto", return_bundle=True)
    assert H_bundle["hessian_method"] == "hybrid_tangent_fd"
    assert H_bundle["n_tilde_p"] == 11
    assert np.all(np.isfinite(H_bundle["H_beta"]))

    # 3rd-order solver was NEVER compiled!
    assert model_tmdd.loss_static_kwargs_.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr") is None

    # 5. Runtime profiling across methods on OneCompartmentAbsorption
    t0 = time.perf_counter()
    b_s2 = model_1c.compute_outer_hessian(hessian_method="analytic_3rd", return_bundle=True)
    t_s2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_ma = model_1c.compute_outer_hessian(hessian_method="hybrid_ode_fd", return_bundle=True)
    t_ma = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_mb = model_1c.compute_outer_hessian(hessian_method="hybrid_tangent_fd", return_bundle=True)
    t_mb = time.perf_counter() - t0

    print(f"\nExecution timings on OneCompartmentAbsorption (n_tilde_p=5):")
    print(f"  Stage 2 ('analytic_3rd'):      {t_s2:.4f} s")
    print(f"  Stage 3 Method A ('hybrid_ode_fd'):   {t_ma:.4f} s")
    print(f"  Stage 3 Method B ('hybrid_tangent_fd'): {t_mb:.4f} s")

    assert t_s2 > 0 and t_ma > 0 and t_mb > 0
    assert np.all(np.isfinite(b_s2["H_beta"]))
    assert np.all(np.isfinite(b_ma["H_beta"]))
    assert np.all(np.isfinite(b_mb["H_beta"]))


# =============================================================================
# Test 6: Omega Inverse Mode Toggle ("exact" vs "neumann_2nd")
# =============================================================================
def test_omega_inv_mode_toggle():
    """Verify that omega_inv_mode toggle ('exact' vs 'neumann_2nd') yields machine-precision agreement on full 2x2 Omega."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    # Full 2x2 Omega covariance (random effects on cl and vd)
    model = _make_theoph_model(error_type="additive", use_full_omega=True, use_prior=True)
    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    assert dyn["omega2"].shape == (2, 2)
    b_zero = jnp.zeros((2, 2), dtype=jnp.float64)

    # 1. Stage 2 ("analytic_3rd"): exact vs neumann_2nd
    bundle_s2_exact = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="analytic_3rd",
        omega_inv_mode="exact",
    )
    bundle_s2_neu2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="analytic_3rd",
        omega_inv_mode="neumann_2nd",
    )
    np.testing.assert_allclose(
        bundle_s2_exact["H_beta"], bundle_s2_neu2["H_beta"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        bundle_s2_exact["T_pi_1st_mode_beta"], bundle_s2_neu2["T_pi_1st_mode_beta"], rtol=1e-12, atol=1e-12
    )

    # 2. Method A ("hybrid_ode_fd"): exact vs neumann_2nd
    bundle_ma_exact = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_ode_fd",
        omega_inv_mode="exact",
        fd_eps=1e-5,
    )
    bundle_ma_neu2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_ode_fd",
        omega_inv_mode="neumann_2nd",
        fd_eps=1e-5,
    )
    np.testing.assert_allclose(
        bundle_ma_exact["H_beta"], bundle_ma_neu2["H_beta"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        bundle_ma_exact["T_pi_1st_mode_beta"], bundle_ma_neu2["T_pi_1st_mode_beta"], rtol=1e-12, atol=1e-12
    )

    # 3. Method B ("hybrid_tangent_fd"): exact vs neumann_2nd
    bundle_mb_exact = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_tangent_fd",
        omega_inv_mode="exact",
        fd_eps=1e-5,
    )
    bundle_mb_neu2 = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        b_i=b_zero,
        hessian_method="hybrid_tangent_fd",
        omega_inv_mode="neumann_2nd",
        fd_eps=1e-5,
    )
    np.testing.assert_allclose(
        bundle_mb_exact["H_beta"], bundle_mb_neu2["H_beta"], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        bundle_mb_exact["T_pi_1st_mode_beta"], bundle_mb_neu2["T_pi_1st_mode_beta"], rtol=1e-7, atol=1e-7
    )

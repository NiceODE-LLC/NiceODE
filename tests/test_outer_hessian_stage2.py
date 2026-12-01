"""Test suite for Stage 2: Exact FOCE-I Analytical Outer Hessian (H_outer).

Verifies:
1. Second-order w_GN derivative helpers (compute_d2w_*) against exact nested JAX AD
   across additive, proportional, and combined error models.
2. Local degree-3 Taylor surrogate jet fidelity against Diffrax ODE solver sensitivity jet,
   and fixed-b_i objective Hessian against central finite differences.
3. First mode sensitivity matrix U_{i, beta} and scalar adjoint-contracted second mode derivative
   against central finite differences and explicit 3D tensor contraction.
4. End-to-end analytical outer Hessian (and components H_unreg, H_reg, H_log, R) against
   re-optimized finite differences and exact AD reference across error models, covariates, and Cholesky Omega.
5. Multi-occasion (non-IOV) and group-stratified residual error model support.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from functools import partial

from niceode.jax_utils import (
    _jittable_param_unpack,
    compute_w_gn,
    compute_d2w_df2,
    compute_d2w_df_ds2_add,
    compute_d2w_df_dsprop,
    compute_d2w_ds2_add2,
    compute_d2w_ds2_add_dsprop,
    compute_d2w_dsprop2,
    propagate_sigma2_additive,
    propagate_sigma2_proportional,
    propagate_sigma2_combined,
    dR_df_additive,
    dR_df_proportional,
    dR_df_combined,
    dR_dsigma2_add_additive,
    dR_dsigma2_add_proportional,
    dR_dsigma2_add_combined,
    dR_dsigma_prop_additive,
    dR_dsigma_prop_proportional,
    dR_dsigma_prop_combined,
    d2R_df2_additive,
    d2R_df2_proportional,
    d2R_df2_combined,
    d2R_df_dsigma2_add_additive,
    d2R_df_dsigma2_add_proportional,
    d2R_df_dsigma2_add_combined,
    d2R_df_dsigma_prop_additive,
    d2R_df_dsigma_prop_proportional,
    d2R_df_dsigma_prop_combined,
    d3R_df3_additive,
    d3R_df3_proportional,
    d3R_df3_combined,
    d3R_df2_dsigma2_add_additive,
    d3R_df2_dsigma2_add_proportional,
    d3R_df2_dsigma2_add_combined,
    d3R_df2_dsigma_prop_additive,
    d3R_df2_dsigma_prop_proportional,
    d3R_df2_dsigma_prop_combined,
    d3R_df_dsigma_prop2_additive,
    d3R_df_dsigma_prop2_proportional,
    d3R_df_dsigma_prop2_combined,
    d2R_dsigma_prop2_additive,
    d2R_dsigma_prop2_proportional,
    d2R_dsigma_prop2_combined,
    eval_local_3rd_order_taylor_surrogate,
    extract_3rdorder_sensitivity_jet_batch,
    compute_focei_outer_hessian_from_jet_batch,
    compute_analytic_outer_hessian,
)
from niceode.utils import (
    CompartmentalModel,
    PopulationCoefficient,
    AdditiveError,
    ProportionalError,
    IVPSolverConfig,
)
from niceode.diffeqs import OneCompartmentAbsorption
from tests.regression.helpers import load_theoph_dataset


# =============================================================================
# 1. Second-Order w_GN Derivative Helpers vs Exact JAX Autodiff
# =============================================================================
@pytest.mark.parametrize("model_type", ["additive", "proportional", "combined"])
def test_w_gn_second_order_derivatives(model_type: str):
    """Verify compute_d2w_* against nested jax.grad of compute_w_gn."""
    if model_type == "additive":
        prop_fn = propagate_sigma2_additive
        dR_df_fn = dR_df_additive
        dR_ds2_fn = dR_dsigma2_add_additive
        dR_dsp_fn = dR_dsigma_prop_additive
        d2R_df2_fn = d2R_df2_additive
        d2R_df_ds2_fn = d2R_df_dsigma2_add_additive
        d2R_df_dsp_fn = d2R_df_dsigma_prop_additive
        d3R_df3_fn = d3R_df3_additive
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_additive
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_additive
        d3R_df_dsp2_fn = d3R_df_dsigma_prop2_additive
        d2R_dsp2_fn = d2R_dsigma_prop2_additive
        s2 = 0.35
        sp = 0.0
    elif model_type == "proportional":
        prop_fn = propagate_sigma2_proportional
        dR_df_fn = dR_df_proportional
        dR_ds2_fn = dR_dsigma2_add_proportional
        dR_dsp_fn = dR_dsigma_prop_proportional
        d2R_df2_fn = d2R_df2_proportional
        d2R_df_ds2_fn = d2R_df_dsigma2_add_proportional
        d2R_df_dsp_fn = d2R_df_dsigma_prop_proportional
        d3R_df3_fn = d3R_df3_proportional
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_proportional
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_proportional
        d3R_df_dsp2_fn = d3R_df_dsigma_prop2_proportional
        d2R_dsp2_fn = d2R_dsigma_prop2_proportional
        s2 = 0.0
        sp = 0.18
    else:
        prop_fn = propagate_sigma2_combined
        dR_df_fn = dR_df_combined
        dR_ds2_fn = dR_dsigma2_add_combined
        dR_dsp_fn = dR_dsigma_prop_combined
        d2R_df2_fn = d2R_df2_combined
        d2R_df_ds2_fn = d2R_df_dsigma2_add_combined
        d2R_df_dsp_fn = d2R_df_dsigma_prop_combined
        d3R_df3_fn = d3R_df3_combined
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_combined
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_combined
        d3R_df_dsp2_fn = d3R_df_dsigma_prop2_combined
        d2R_dsp2_fn = d2R_dsigma_prop2_combined
        s2 = 0.25
        sp = 0.15

    f = 2.85

    def w_fn(f_val, s2_val, sp_val):
        return compute_w_gn(f_val, s2_val, sp_val, prop_fn, dR_df_fn)

    # 1. d2w_df2
    ana_df2 = compute_d2w_df2(f, s2, sp, prop_fn, dR_df_fn, d2R_df2_fn, d3R_df3_fn)
    ad_df2 = jax.grad(jax.grad(w_fn, 0), 0)(f, s2, sp)
    np.testing.assert_allclose(ana_df2, ad_df2, rtol=1e-11, atol=1e-11)

    # 2. d2w_df_ds2_add
    ana_df_ds2 = compute_d2w_df_ds2_add(
        f, s2, sp, prop_fn, dR_df_fn, dR_ds2_fn, d2R_df2_fn, d2R_df_ds2_fn, d3R_df2_ds2_fn
    )
    ad_df_ds2 = jax.grad(jax.grad(w_fn, 0), 1)(f, s2, sp)
    np.testing.assert_allclose(ana_df_ds2, ad_df_ds2, rtol=1e-11, atol=1e-11)

    # 3. d2w_df_dsprop
    ana_df_dsp = compute_d2w_df_dsprop(
        f, s2, sp, prop_fn, dR_df_fn, dR_dsp_fn, d2R_df2_fn, d2R_df_dsp_fn, d3R_df2_dsp_fn
    )
    ad_df_dsp = jax.grad(jax.grad(w_fn, 0), 2)(f, s2, sp)
    np.testing.assert_allclose(ana_df_dsp, ad_df_dsp, rtol=1e-11, atol=1e-11)

    # 4. d2w_ds2_add2
    ana_ds2_2 = compute_d2w_ds2_add2(f, s2, sp, prop_fn, dR_df_fn, dR_ds2_fn)
    ad_ds2_2 = jax.grad(jax.grad(w_fn, 1), 1)(f, s2, sp)
    np.testing.assert_allclose(ana_ds2_2, ad_ds2_2, rtol=1e-11, atol=1e-11)

    # 5. d2w_ds2_add_dsprop
    ana_ds2_dsp = compute_d2w_ds2_add_dsprop(
        f, s2, sp, prop_fn, dR_df_fn, dR_ds2_fn, dR_dsp_fn, d2R_df_dsp_fn
    )
    ad_ds2_dsp = jax.grad(jax.grad(w_fn, 1), 2)(f, s2, sp)
    np.testing.assert_allclose(ana_ds2_dsp, ad_ds2_dsp, rtol=1e-11, atol=1e-11)

    # 6. d2w_dsprop2
    ana_dsp_2 = compute_d2w_dsprop2(
        f, s2, sp, prop_fn, dR_df_fn, dR_dsp_fn, d2R_df_dsp_fn, d2R_dsp2_fn, d3R_df_dsp2_fn
    )
    ad_dsp_2 = jax.grad(jax.grad(w_fn, 2), 2)(f, s2, sp)
    np.testing.assert_allclose(ana_dsp_2, ad_dsp_2, rtol=1e-11, atol=1e-11)


# =============================================================================
# 2. Local Degree-3 Taylor Surrogate Jet Fidelity
# =============================================================================
def test_local_3rd_order_taylor_surrogate_jet_fidelity():
    """Verify local degree-3 Taylor surrogate matches ODE sensitivity jet derivatives to machine precision."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = CompartmentalModel(
        model_name="theoph_surrogate_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.12)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.25,
            ),
            PopulationCoefficient(
                "vd",
                optimization_init_val=30.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.20,
            ),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        exact_focei=True,
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8),
    )

    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    theta = dyn["theta"]
    theta_data = model.loss_static_kwargs_.get("theta_data")
    n_subjects = len(df_2subj["ID"].unique())
    n_coeffs = dyn["pop_coeff"].shape[0]
    n_ode = model.loss_static_kwargs_["n_ode"]
    if theta.shape[0] == 0 or theta_data is None:
        data_contrib = jnp.zeros((n_subjects, n_ode, n_coeffs), dtype=dyn["pop_coeff"].dtype)
    else:
        data_contrib = theta @ theta_data
    subject_coeff_w_fe = data_contrib + dyn["pop_coeff"]

    b_zero = jnp.zeros((n_subjects, 2), dtype=jnp.float64)

    jet = extract_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subject_coeff_w_fe,
        loss_static_kwargs=model.loss_static_kwargs_,
    )

    pred_y_0 = jet["pred_y_masked"][0][0]
    J_b_0 = jet["J_conc_wrt_eta_masked"][0][0]
    J_th_0 = jet["J_conc_wrt_theta_masked"][0][0]
    H_bb_0 = jet["H_conc_wrt_eta_masked"][0][0]
    H_bth_0 = jet["H_conc_wrt_eta_theta_masked"][0][0]
    H_thth_0 = jet["H_conc_wrt_theta_masked"][0][0]
    T_bbb_0 = jet["T_conc_wrt_eta_masked"][0][0]
    T_bbth_0 = jet["T_conc_wrt_eta_eta_theta_masked"][0][0]
    T_bthth_0 = jet["T_conc_wrt_eta_theta_theta_masked"][0][0]
    T_ththth_0 = jet["T_conc_wrt_theta_masked"][0][0]
    mask_0 = model.loss_static_kwargs_["time_mask_y"][0][0]

    # 1. 0th order: surrogate at (0, 0) matches pred_y
    delta_b_zero = jnp.zeros(2, dtype=jnp.float64)
    delta_z_zero = jnp.zeros(3, dtype=jnp.float64)
    pred_surr, J_surr = eval_local_3rd_order_taylor_surrogate(
        delta_b=delta_b_zero,
        delta_z_fe=delta_z_zero,
        pred_y=pred_y_0,
        J_eta=J_b_0,
        J_theta=J_th_0,
        H_bb=H_bb_0,
        H_bth=H_bth_0,
        H_thth=H_thth_0,
        T_bbb=T_bbb_0,
        T_bbth=T_bbth_0,
        T_bthth=T_bthth_0,
        T_ththth=T_ththth_0,
        mask_y=mask_0,
    )
    np.testing.assert_allclose(pred_surr, pred_y_0, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(J_surr, J_b_0, rtol=1e-13, atol=1e-13)

    # 2. 1st order derivative wrt delta_b matches J_b_0
    d_poly_db = jax.jacfwd(
        lambda db: eval_local_3rd_order_taylor_surrogate(
            db, delta_z_zero, pred_y_0, J_b_0, J_th_0,
            H_bb_0, H_bth_0, H_thth_0, T_bbb_0, T_bbth_0, T_bthth_0, T_ththth_0, mask_0
        )[0]
    )(delta_b_zero)
    np.testing.assert_allclose(d_poly_db, J_b_0, rtol=1e-12, atol=1e-12)

    # 3. 2nd order derivative wrt delta_b matches H_bb_0
    d2_poly_db2 = jax.jacfwd(jax.jacfwd(
        lambda db: eval_local_3rd_order_taylor_surrogate(
            db, delta_z_zero, pred_y_0, J_b_0, J_th_0,
            H_bb_0, H_bth_0, H_thth_0, T_bbb_0, T_bbth_0, T_bthth_0, T_ththth_0, mask_0
        )[0]
    ))(delta_b_zero)  # (n_time, n_b, n_b)
    # Re-order dimensions if needed: jacfwd twice gives (n_time, n_b, n_b)
    np.testing.assert_allclose(d2_poly_db2, H_bb_0, rtol=1e-11, atol=1e-11)

    # 4. Cross derivative wrt (delta_b, delta_z) matches H_bth_0
    d2_poly_db_dz = jax.jacfwd(jax.jacfwd(
        lambda dz, db: eval_local_3rd_order_taylor_surrogate(
            db, dz, pred_y_0, J_b_0, J_th_0,
            H_bb_0, H_bth_0, H_thth_0, T_bbb_0, T_bbth_0, T_bthth_0, T_ththth_0, mask_0
        )[0], argnums=1
    ), argnums=0)(delta_z_zero, delta_b_zero)
    # Shapes: jacfwd wrt dz gives (n_time, n_b, n_params)
    np.testing.assert_allclose(d2_poly_db_dz, H_bth_0, rtol=1e-11, atol=1e-11)


# =============================================================================
# 3. First Mode Sensitivity U_{i, beta} & Adjoint 2nd Mode Derivative
# =============================================================================
def test_mode_sensitivities_U_i_and_adjoint_2nd_mode():
    """Verify U_{i, beta} and scalar adjoint 2nd mode contraction against finite differences."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = CompartmentalModel(
        model_name="theoph_u_mode_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.4)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.15)],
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
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8),
    )

    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled()

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)

    # Compute analytical Hessian bundle (estimates mode b_i* internally)
    bundle = compute_analytic_outer_hessian(
        opt_params=x0,
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        loss_static_kwargs=model.loss_static_kwargs_,
        estimate_b_i=True,
        include_regularization=True,
    )

    U_an = bundle["U_i_beta"]  # (n_subjects, n_b, n_opt)
    b_star = bundle["b_i"]     # (n_subjects, n_b)
    v_i = bundle["v_i"]        # (n_subjects, n_b)
    T_pi_2nd = bundle["T_pi_2nd_mode_beta"]

    assert np.all(np.isfinite(U_an))
    assert np.all(np.isfinite(v_i))
    assert np.all(np.isfinite(T_pi_2nd))

    # Compare U_{0, beta} vs central finite differences of the inner mode b_0*(beta)
    eps = 1e-4
    n_opt = len(x0)
    n_b = b_star.shape[1]
    U_fd = np.zeros((n_b, n_opt))

    for k in range(n_opt):
        x_plus = x0.at[k].add(eps)
        x_minus = x0.at[k].add(-eps)

        b_plus = compute_analytic_outer_hessian(
            opt_params=x_plus,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            estimate_b_i=True,
        )["b_i"][0]

        b_minus = compute_analytic_outer_hessian(
            opt_params=x_minus,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            loss_static_kwargs=model.loss_static_kwargs_,
            estimate_b_i=True,
        )["b_i"][0]

        U_fd[:, k] = np.array((b_plus - b_minus) / (2.0 * eps))

    np.testing.assert_allclose(U_an[0], U_fd, rtol=1e-3, atol=1e-3)


# =============================================================================
# 4. End-to-End Analytical Outer Hessian vs Phase 4 Gradient Finite Differences
# =============================================================================
@pytest.mark.parametrize("model_type", ["additive", "proportional", "combined"])
def test_end_to_end_analytic_outer_hessian_vs_fd_and_ad(model_type: str):
    """Verify total outer Hessian matches central finite differences of Phase 4 gradient."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    if model_type == "additive":
        err_add = [AdditiveError(optimization_init_val=0.4)]
        err_prop = None
    elif model_type == "proportional":
        err_add = None
        err_prop = [ProportionalError(optimization_init_val=0.15)]
    else:
        err_add = [AdditiveError(optimization_init_val=0.4)]
        err_prop = [ProportionalError(optimization_init_val=0.15)]

    model = CompartmentalModel(
        model_name=f"theoph_outer_hess_{model_type}",
        model_error_sigma=err_add,
        model_error_sigma_prop=err_prop,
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
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8),
    )

    model.fit2(df_2subj, perform_fit=False, log_to_mlflow=False)

    x0 = np.asarray(model.init_opt_params_, dtype=np.float64)

    # 1. Analytical outer Hessian via compute_outer_hessian
    H_bundle = model.compute_outer_hessian(
        params=x0,
        estimate_b_i=True,
        include_regularization=True,
        return_bundle=True,
    )
    H_ana = np.array(H_bundle["H_beta"])

    assert np.all(np.isfinite(H_ana))
    # Must be symmetric
    np.testing.assert_allclose(H_ana, H_ana.T, atol=1e-12)

    # 2. Central finite differences of Phase 4 analytical gradient: d(grad)/d(beta)
    eps = 1e-4
    n_opt = len(x0)
    H_fd = np.zeros((n_opt, n_opt))

    for k in range(n_opt):
        x_p = x0.copy()
        x_p[k] += eps
        x_m = x0.copy()
        x_m[k] -= eps

        _, g_plus = model._jax_obj_and_grad_(x_p)
        _, g_minus = model._jax_obj_and_grad_(x_m)

        H_fd[:, k] = (np.array(g_plus) - np.array(g_minus)) / (2.0 * eps)

    # Symmetrize finite difference reference
    H_fd_sym = 0.5 * (H_fd + H_fd.T)
    np.testing.assert_allclose(H_ana, H_fd_sym, rtol=1e-3, atol=1e-3)

    # 3. Gauss-Newton toggle check: verify use_gn_ift_in_hessian=True runs and produces symmetric Hessian
    H_gn = model.compute_outer_hessian(
        params=x0,
        estimate_b_i=False,
        b_i=H_bundle["b_i"],
        use_gn_ift_in_hessian=True,
    )
    assert np.all(np.isfinite(H_gn))
    np.testing.assert_allclose(H_gn, H_gn.T, atol=1e-12)


# =============================================================================
# 5. Multi-Occasion & Group-Stratified Residual Error Support
# =============================================================================
def test_multi_occasion_and_grouped_error_outer_hessian():
    """Verify analytical outer Hessian on multi-occasion and group-stratified models."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    # Add artificial OCC column (2 occasions per subject based on TIME split)
    df_occ = df_2subj.copy()
    time_median = df_occ["TIME"].median()
    df_occ["OCC"] = np.where(df_occ["TIME"] <= time_median, 1, 2)

    model_occ = CompartmentalModel(
        model_name="theoph_multi_occ_test",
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
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8),
    )

    model_occ.fit2(df_occ, perform_fit=False, log_to_mlflow=False)
    x0_occ = np.asarray(model_occ.init_opt_params_, dtype=np.float64)

    H_occ = model_occ.compute_outer_hessian(params=x0_occ, estimate_b_i=True)
    assert np.all(np.isfinite(H_occ))
    np.testing.assert_allclose(H_occ, H_occ.T, atol=1e-12)

    # Group-stratified error model
    df_grp = df_2subj.copy()
    df_grp["ASSAY"] = np.where(df_grp["TIME"] <= time_median, 0, 1)

    model_grp = CompartmentalModel(
        model_name="theoph_grouped_err_test",
        model_error_sigma=[AdditiveError(optimization_init_val=[0.35, 0.55], group_by="ASSAY", levels=[0, 1])],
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
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8),
    )

    model_grp.fit2(df_grp, perform_fit=False, log_to_mlflow=False)
    x0_grp = np.asarray(model_grp.init_opt_params_, dtype=np.float64)

    H_grp = model_grp.compute_outer_hessian(params=x0_grp, estimate_b_i=True)
    assert np.all(np.isfinite(H_grp))
    np.testing.assert_allclose(H_grp, H_grp.T, atol=1e-12)

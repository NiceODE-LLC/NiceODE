"""Test suite for Stage 1: True Laplace Method and 3rd-Order Augmented Dynamics.

Verifies:
1. Scalar observation likelihood derivatives (g_y, w_obs, u_obs, and sigma cross derivatives)
   against exact nested JAX automatic differentiation for additive, proportional, and combined models.
2. 3rd-order augmented ODE system and Two-Step Faà di Bruno tensor identities against
   analytical PK solutions and central finite differences of 2nd-order solver outputs.
3. Isolated True Laplace curvature penalty custom VJP against central finite differences
   (with non-zero b_i and active residuals) across all error models.
4. End-to-end True Laplace loss and IFT gradient with re-optimized empirical Bayes estimates b_i*
   against central finite differences on multi-subject data.
5. End-to-end optimization step and standard error estimation using TrueLaplaceLoss.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from diffrax import diffeqsolve, ODETerm, Tsit5, SaveAt, PIDController

from niceode.jax_utils import (
    create_3rdorder_aug_dynamics_ode,
    compute_obs_likelihood_derivatives_t,
    estimate_laplace_curvature_penalty_jacobi_batch,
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
)
from niceode.utils import (
    CompartmentalModel,
    PopulationCoefficient,
    AdditiveError,
    ProportionalError,
    OuterOptimizerConfig,
    IVPSolverConfig,
)
from niceode.diffeqs import OneCompartmentAbsorption
from tests.regression.helpers import load_theoph_dataset


# =============================================================================
# 1. Observation Likelihood Derivatives vs Exact JAX Autodiff
# =============================================================================
@pytest.mark.parametrize("model_type", ["additive", "proportional", "combined"])
def test_obs_likelihood_derivatives_vs_autodiff(model_type: str):
    """Verify compute_obs_likelihood_derivatives_t against nested jax.grad of scalar observation loss."""
    if model_type == "additive":
        prop_fn = propagate_sigma2_additive
        dR_df_fn = dR_df_additive
        d2R_df2_fn = d2R_df2_additive
        d3R_df3_fn = d3R_df3_additive
        dR_ds2_fn = dR_dsigma2_add_additive
        dR_dsp_fn = dR_dsigma_prop_additive
        d2R_df_ds2_fn = d2R_df_dsigma2_add_additive
        d2R_df_dsp_fn = d2R_df_dsigma_prop_additive
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_additive
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_additive
        s2 = 0.25
        sp = 0.0
    elif model_type == "proportional":
        prop_fn = propagate_sigma2_proportional
        dR_df_fn = dR_df_proportional
        d2R_df2_fn = d2R_df2_proportional
        d3R_df3_fn = d3R_df3_proportional
        dR_ds2_fn = dR_dsigma2_add_proportional
        dR_dsp_fn = dR_dsigma_prop_proportional
        d2R_df_ds2_fn = d2R_df_dsigma2_add_proportional
        d2R_df_dsp_fn = d2R_df_dsigma_prop_proportional
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_proportional
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_proportional
        s2 = 0.0
        sp = 0.2
    else:
        prop_fn = propagate_sigma2_combined
        dR_df_fn = dR_df_combined
        d2R_df2_fn = d2R_df2_combined
        d3R_df3_fn = d3R_df3_combined
        dR_ds2_fn = dR_dsigma2_add_combined
        dR_dsp_fn = dR_dsigma_prop_combined
        d2R_df_ds2_fn = d2R_df_dsigma2_add_combined
        d2R_df_dsp_fn = d2R_df_dsigma_prop_combined
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_combined
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_combined
        s2 = 0.15
        sp = 0.18

    def scalar_ell(y, f, s2_val, sp_val):
        R = prop_fn(f, s2_val, sp_val)
        r = y - f
        return jnp.log(R) + (r ** 2) / R

    y_val = 3.5
    f_val = 2.8
    r_val = y_val - f_val

    # Autodiff derivatives
    ad_g = jax.grad(scalar_ell, argnums=1)(y_val, f_val, s2, sp)
    ad_w = jax.grad(jax.grad(scalar_ell, argnums=1), argnums=1)(y_val, f_val, s2, sp)
    ad_u = jax.grad(jax.grad(jax.grad(scalar_ell, argnums=1), argnums=1), argnums=1)(y_val, f_val, s2, sp)
    ad_dg_ds2 = jax.grad(jax.grad(scalar_ell, argnums=1), argnums=2)(y_val, f_val, s2, sp)
    ad_dg_dsp = jax.grad(jax.grad(scalar_ell, argnums=1), argnums=3)(y_val, f_val, s2, sp)
    ad_dw_ds2 = jax.grad(jax.grad(jax.grad(scalar_ell, argnums=1), argnums=1), argnums=2)(y_val, f_val, s2, sp)
    ad_dw_dsp = jax.grad(jax.grad(jax.grad(scalar_ell, argnums=1), argnums=1), argnums=3)(y_val, f_val, s2, sp)

    # Analytical function
    R_t = prop_fn(f_val, s2, sp)
    dR_t = dR_df_fn(f_val, s2, sp)
    d2R_t = d2R_df2_fn(f_val, s2, sp)
    d3R_t = d3R_df3_fn(f_val, s2, sp)
    dR_ds2_t = dR_ds2_fn(f_val, s2, sp)
    dR_dsp_t = dR_dsp_fn(f_val, s2, sp)
    d2R_df_ds2_t = d2R_df_ds2_fn(f_val, s2, sp)
    d2R_df_dsp_t = d2R_df_dsp_fn(f_val, s2, sp)
    d3R_df2_ds2_t = d3R_df2_ds2_fn(f_val, s2, sp)
    d3R_df2_dsp_t = d3R_df2_dsp_fn(f_val, s2, sp)

    an_g, an_w, an_u, an_dg_ds2, an_dg_dsp, an_dw_ds2, an_dw_dsp = compute_obs_likelihood_derivatives_t(
        r_val, R_t, dR_t, d2R_t, d3R_t,
        dR_ds2_t, dR_dsp_t, d2R_df_ds2_t, d2R_df_dsp_t, d3R_df2_ds2_t, d3R_df2_dsp_t,
    )

    np.testing.assert_allclose(an_g, ad_g, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_w, ad_w, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_u, ad_u, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_dg_ds2, ad_dg_ds2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_dg_dsp, ad_dg_dsp, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_dw_ds2, ad_dw_ds2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(an_dw_dsp, ad_dw_dsp, rtol=1e-10, atol=1e-12)


# =============================================================================
# 2. 3rd-Order Augmented ODE & Two-Step Faà di Bruno Tensor Identity
# =============================================================================
def test_3rdorder_augdyn_vector_field_and_faa_di_bruno():
    """Verify create_3rdorder_aug_dynamics_ode and Two-Step Faà di Bruno sensitivities against finite differences."""
    def pk_ode(t, y, p):
        ka, cl, v = p
        ke = cl / v
        dy0 = -ka * y[0]
        dy1 = ka * y[0] - ke * y[1]
        return jnp.stack([dy0, dy1])

    def analytical_pk(t, y0_dose, p):
        ka, cl, v = p
        ke = cl / v
        y0 = y0_dose * jnp.exp(-ka * t)
        y1 = y0_dose * (ka / (ka - ke)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))
        return jnp.stack([y0, y1])

    y0_dose = 100.0
    p = jnp.array([1.5, 3.0, 30.0], dtype=jnp.float64)
    ts = jnp.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0], dtype=jnp.float64)

    # 1. Check raw ODE 3rd-order integration against analytical 3rd derivative
    T_ana = jax.vmap(lambda t: jax.jacobian(jax.hessian(lambda p_: analytical_pk(t, y0_dose, p_)[1]))(p))(ts)

    aug3_ode = create_3rdorder_aug_dynamics_ode(pk_ode)
    S0 = jnp.zeros((2, 3), dtype=jnp.float64)
    Q0 = jnp.zeros((2, 3, 3), dtype=jnp.float64)
    T0 = jnp.zeros((2, 3, 3, 3), dtype=jnp.float64)

    sol = diffeqsolve(
        terms=ODETerm(aug3_ode),
        solver=Tsit5(),
        t0=0.0,
        t1=12.0,
        dt0=0.01,
        y0=(jnp.array([y0_dose, 0.0], dtype=jnp.float64), S0, Q0, T0),
        args=p,
        saveat=SaveAt(ts=ts),
        stepsize_controller=PIDController(rtol=1e-10, atol=1e-10),
    )
    y_num, S_num, Q_num, T_num = sol.ys

    assert jnp.max(jnp.abs(T_num[:, 1, :, :, :] - T_ana)) < 1e-5

    # 2. Check 3rd-order worker sensitivities against central finite differences of 2nd-order worker
    df = load_theoph_dataset().copy()
    df_1subj = df[df["ID"] == 1].copy()

    model = CompartmentalModel(
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=False, subject_level_intercept=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        true_laplace=True,
        ivp_solver_config=IVPSolverConfig(
            rtol=1e-10,
            atol=1e-10,
            ode_stepsize_controller=PIDController(rtol=1e-10, atol=1e-10),
            augdyn_ode_stepsize_controller=PIDController(rtol=1e-10, atol=1e-10),
        ),
    )
    model.fit2(df_1subj, perform_fit=False, log_to_mlflow=False)
    kw = model.loss_static_kwargs_
    s2nd = kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0]
    s3rd = kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0]
    y0_init = kw["ode_t0_vals"][0][0]
    dose_val = kw["dose_mass"][0][0]

    # Evaluate at baseline parameters
    p_baseline = jnp.array([1.5, 3.0, 30.0], dtype=jnp.float64)
    _, _, _, _, H_3rd, T_3rd = s3rd(y0_init, p_baseline, dose_val)

    eps = 1e-4
    for k in range(3):
        # Perturb log-parameter k by eps
        e_k = jnp.zeros(3).at[k].set(eps)
        p_plus = p_baseline * jnp.exp(e_k)
        p_minus = p_baseline * jnp.exp(-e_k)

        _, _, _, _, H_plus = s2nd(y0_init, p_plus, dose_val)
        _, _, _, _, H_minus = s2nd(y0_init, p_minus, dose_val)

        fd_dH_eta = (H_plus["H_conc_wrt_eta"] - H_minus["H_conc_wrt_eta"]) / (2.0 * eps)
        fd_dH_eta_th = (H_plus["H_conc_wrt_eta_theta"] - H_minus["H_conc_wrt_eta_theta"]) / (2.0 * eps)
        fd_dH_th = (H_plus["H_conc_wrt_theta"] - H_minus["H_conc_wrt_theta"]) / (2.0 * eps)

        # Derivatives wrt theta_k match finite differences of 2nd-order outputs
        np.testing.assert_allclose(T_3rd["T_conc_wrt_eta_eta_theta"][:, :, :, k], fd_dH_eta, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(T_3rd["T_conc_wrt_eta_theta_theta"][:, :, :, k], fd_dH_eta_th, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(T_3rd["T_conc_wrt_theta"][:, :, :, k], fd_dH_th, rtol=1e-5, atol=1e-5)


# =============================================================================
# 3. Isolated True Laplace Curvature Penalty Custom VJP vs Central Finite Differences
# =============================================================================
@pytest.mark.parametrize("model_type", ["additive", "proportional", "combined"])
def test_laplace_curvature_penalty_custom_vjp_vs_finite_difference(model_type: str):
    """Verify exact custom VJP of True Laplace curvature penalty vs central finite differences."""
    df = load_theoph_dataset().copy()
    df_1 = df[df["ID"] == 1].copy()

    if model_type == "additive":
        err_add = [AdditiveError(optimization_init_val=0.25)]
        err_prop = [None]
        prop_fn = propagate_sigma2_additive
        dR_df_fn = dR_df_additive
        d2R_df2_fn = d2R_df2_additive
        d3R_df3_fn = d3R_df3_additive
        dR_ds2_fn = dR_dsigma2_add_additive
        dR_dsp_fn = dR_dsigma_prop_additive
        d2R_df_ds2_fn = d2R_df_dsigma2_add_additive
        d2R_df_dsp_fn = d2R_df_dsigma_prop_additive
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_additive
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_additive
        init_s2 = jnp.array([0.25], dtype=jnp.float64)
        init_sp = jnp.array([0.0], dtype=jnp.float64)
    elif model_type == "proportional":
        err_add = [None]
        err_prop = [ProportionalError(optimization_init_val=0.2)]
        prop_fn = propagate_sigma2_proportional
        dR_df_fn = dR_df_proportional
        d2R_df2_fn = d2R_df2_proportional
        d3R_df3_fn = d3R_df3_proportional
        dR_ds2_fn = dR_dsigma2_add_proportional
        dR_dsp_fn = dR_dsigma_prop_proportional
        d2R_df_ds2_fn = d2R_df_dsigma2_add_proportional
        d2R_df_dsp_fn = d2R_df_dsigma_prop_proportional
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_proportional
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_proportional
        init_s2 = jnp.array([0.0], dtype=jnp.float64)
        init_sp = jnp.array([0.2], dtype=jnp.float64)
    else:
        err_add = [AdditiveError(optimization_init_val=0.1)]
        err_prop = [ProportionalError(optimization_init_val=0.15)]
        prop_fn = propagate_sigma2_combined
        dR_df_fn = dR_df_combined
        d2R_df2_fn = d2R_df2_combined
        d3R_df3_fn = d3R_df3_combined
        dR_ds2_fn = dR_dsigma2_add_combined
        dR_dsp_fn = dR_dsigma_prop_combined
        d2R_df_ds2_fn = d2R_df_dsigma2_add_combined
        d2R_df_dsp_fn = d2R_df_dsigma_prop_combined
        d3R_df2_ds2_fn = d3R_df2_dsigma2_add_combined
        d3R_df2_dsp_fn = d3R_df2_dsigma_prop_combined
        init_s2 = jnp.array([0.1], dtype=jnp.float64)
        init_sp = jnp.array([0.15], dtype=jnp.float64)

    model = CompartmentalModel(
        model_error_sigma=err_add,
        model_error_sigma_prop=err_prop,
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=False, subject_level_intercept=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        true_laplace=True,
    )
    model.fit2(df_1, perform_fit=False, log_to_mlflow=False)
    kw = model.loss_static_kwargs_
    s3rd = kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0]
    y0 = kw["ode_t0_vals"][0][0]
    dose = kw["dose_mass"][0][0]
    mask_y = kw["time_mask_y"][0]
    y_obs = kw["padded_y"][0]
    eta_idx = kw["pop_coeff_for_J_idx"]

    theta_pop = jnp.log(jnp.array([1.5, 3.0, 30.0]))
    b_init = jnp.array([0.15, -0.1], dtype=jnp.float64)
    omega2 = jnp.array([[0.12, 0.02], [0.02, 0.15]], dtype=jnp.float64)

    def get_sens(b_vec, th_vec):
        p_true = jnp.exp(th_vec.at[eta_idx].add(b_vec))
        _, c_t, _, J_conc, H_conc, T_conc = s3rd(y0, p_true, dose)
        return c_t, J_conc, H_conc, T_conc

    c_init, J_init, H_init, T_init = get_sens(b_init, theta_pop)

    def math_penalty(b_vec, th_vec, s2_vec, sp_vec, om_mat):
        c_t, J_conc, H_conc, T_conc = get_sens(b_vec, th_vec)
        tot_pen, _ = estimate_laplace_curvature_penalty_jacobi_batch(
            b_batch=b_vec[None, :],
            subject_coeff_w_fe=th_vec[None, None, :],
            sigma2_add=s2_vec,
            sigma_prop=sp_vec,
            omega2=om_mat,
            padded_y=[y_obs],
            pred_y_masked_list=[c_t[None, :]],
            J_conc_wrt_eta_masked_list=[J_conc["J_conc_wrt_eta"][None, :, :]],
            J_conc_wrt_theta_masked_list=[J_conc["J_conc_wrt_theta"][None, :, :]],
            H_conc_wrt_eta_masked_list=[H_conc["H_conc_wrt_eta"][None, :, :, :]],
            H_conc_wrt_eta_theta_masked_list=[H_conc["H_conc_wrt_eta_theta"][None, :, :, :]],
            T_conc_wrt_eta_masked_list=[T_conc["T_conc_wrt_eta"][None, :, :, :, :]],
            T_conc_wrt_eta_eta_theta_masked_list=[T_conc["T_conc_wrt_eta_eta_theta"][None, :, :, :, :]],
            time_mask_y=[mask_y],
            subject_ode_active_status=jnp.ones((1, 1), dtype=jnp.bool_),
            obs_error_group_idx_add_arr=None,
            obs_error_group_idx_prop_arr=None,
            propagate_sigma2_arr=[prop_fn],
            dR_df_arr=[dR_df_fn],
            dR_dsigma2_add_arr=[dR_ds2_fn],
            dR_dsigma_prop_arr=[dR_dsp_fn],
            d2R_df2_arr=[d2R_df2_fn],
            d2R_df_dsigma2_add_arr=[d2R_df_ds2_fn],
            d2R_df_dsigma_prop_arr=[d2R_df_dsp_fn],
            d3R_df3_arr=[d3R_df3_fn],
            d3R_df2_dsigma2_add_arr=[d3R_df2_ds2_fn],
            d3R_df2_dsigma_prop_arr=[d3R_df2_dsp_fn],
            eps_eig=1e-6,
        )
        return tot_pen

    def vjp_wrapper(b_vec, th_vec, s2_vec, sp_vec, om_mat):
        tot_pen, _ = estimate_laplace_curvature_penalty_jacobi_batch(
            b_batch=b_vec[None, :],
            subject_coeff_w_fe=th_vec[None, None, :],
            sigma2_add=s2_vec,
            sigma_prop=sp_vec,
            omega2=om_mat,
            padded_y=[y_obs],
            pred_y_masked_list=[c_init[None, :]],
            J_conc_wrt_eta_masked_list=[J_init["J_conc_wrt_eta"][None, :, :]],
            J_conc_wrt_theta_masked_list=[J_init["J_conc_wrt_theta"][None, :, :]],
            H_conc_wrt_eta_masked_list=[H_init["H_conc_wrt_eta"][None, :, :, :]],
            H_conc_wrt_eta_theta_masked_list=[H_init["H_conc_wrt_eta_theta"][None, :, :, :]],
            T_conc_wrt_eta_masked_list=[T_init["T_conc_wrt_eta"][None, :, :, :, :]],
            T_conc_wrt_eta_eta_theta_masked_list=[T_init["T_conc_wrt_eta_eta_theta"][None, :, :, :, :]],
            time_mask_y=[mask_y],
            subject_ode_active_status=jnp.ones((1, 1), dtype=jnp.bool_),
            obs_error_group_idx_add_arr=None,
            obs_error_group_idx_prop_arr=None,
            propagate_sigma2_arr=[prop_fn],
            dR_df_arr=[dR_df_fn],
            dR_dsigma2_add_arr=[dR_ds2_fn],
            dR_dsigma_prop_arr=[dR_dsp_fn],
            d2R_df2_arr=[d2R_df2_fn],
            d2R_df_dsigma2_add_arr=[d2R_df_ds2_fn],
            d2R_df_dsigma_prop_arr=[d2R_df_dsp_fn],
            d3R_df3_arr=[d3R_df3_fn],
            d3R_df2_dsigma2_add_arr=[d3R_df2_ds2_fn],
            d3R_df2_dsigma_prop_arr=[d3R_df2_dsp_fn],
            eps_eig=1e-6,
        )
        return tot_pen

    eps = 1e-5

    # 1. wrt b
    grad_b_vjp = jax.grad(vjp_wrapper, argnums=0)(b_init, theta_pop, init_s2, init_sp, omega2)
    fd_b = [(math_penalty(b_init.at[i].add(eps), theta_pop, init_s2, init_sp, omega2) - math_penalty(b_init.at[i].add(-eps), theta_pop, init_s2, init_sp, omega2)) / (2 * eps) for i in range(len(b_init))]
    np.testing.assert_allclose(grad_b_vjp, np.array(fd_b), rtol=1e-4, atol=1e-4)

    # 2. wrt theta_pop
    grad_th_vjp = jax.grad(vjp_wrapper, argnums=1)(b_init, theta_pop, init_s2, init_sp, omega2)
    fd_th = [(math_penalty(b_init, theta_pop.at[i].add(eps), init_s2, init_sp, omega2) - math_penalty(b_init, theta_pop.at[i].add(-eps), init_s2, init_sp, omega2)) / (2 * eps) for i in range(len(theta_pop))]
    np.testing.assert_allclose(grad_th_vjp, np.array(fd_th), rtol=1e-3, atol=1e-3)

    # 3. wrt sigma2_add (if active)
    if model_type in ("additive", "combined"):
        grad_s2_vjp = jax.grad(vjp_wrapper, argnums=2)(b_init, theta_pop, init_s2, init_sp, omega2)
        fd_s2 = (math_penalty(b_init, theta_pop, init_s2 + eps, init_sp, omega2) - math_penalty(b_init, theta_pop, init_s2 - eps, init_sp, omega2)) / (2 * eps)
        np.testing.assert_allclose(grad_s2_vjp[0], fd_s2, rtol=1e-4, atol=1e-5)

    # 4. wrt sigma_prop (if active)
    if model_type in ("proportional", "combined"):
        grad_sp_vjp = jax.grad(vjp_wrapper, argnums=3)(b_init, theta_pop, init_s2, init_sp, omega2)
        fd_sp = (math_penalty(b_init, theta_pop, init_s2, init_sp + eps, omega2) - math_penalty(b_init, theta_pop, init_s2, init_sp - eps, omega2)) / (2 * eps)
        np.testing.assert_allclose(grad_sp_vjp[0], fd_sp, rtol=1e-4, atol=1e-5)

    # 5. wrt omega
    grad_om_vjp = jax.grad(vjp_wrapper, argnums=4)(b_init, theta_pop, init_s2, init_sp, omega2)
    fd_om = np.zeros_like(omega2)
    for i in range(2):
        for j in range(2):
            fd_om[i, j] = (math_penalty(b_init, theta_pop, init_s2, init_sp, omega2.at[i, j].add(eps)) - math_penalty(b_init, theta_pop, init_s2, init_sp, omega2.at[i, j].add(-eps))) / (2 * eps)
    np.testing.assert_allclose(grad_om_vjp, fd_om, rtol=1e-4, atol=1e-5)


# =============================================================================
# 4. End-to-End True Laplace Objective + IFT Inner EBE Gradient Verification
# =============================================================================
def test_end_to_end_true_laplace_loss_and_ift_gradient():
    """Verify full analytical outer gradient with True Laplace and IFT against re-optimized finite differences."""
    df = load_theoph_dataset().copy()
    # Use N=3 subjects with valid DV observations
    df_3subj = df[df["ID"].isin([1, 3, 5])].copy()

    model = CompartmentalModel(
        model_name="theoph_true_laplace_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.15)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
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
        true_laplace=True,
    )

    model.fit2(df_3subj, perform_fit=False, log_to_mlflow=False)

    x0 = np.asarray(model.init_params_, dtype=np.float64)

    # 1. Analytical gradient via TrueLaplaceLoss with IFT
    val_an, grad_an = model._jax_obj_and_grad_(x0)
    loss_val = val_an[0] if isinstance(val_an, tuple) else val_an
    assert np.isfinite(loss_val)
    assert np.all(np.isfinite(grad_an))

    # 2. Central finite differences where b_i* is re-optimized at each perturbed point
    eps = 1e-4
    grad_fd = np.zeros_like(x0)
    for k in range(len(x0)):
        x_plus = x0.copy()
        x_plus[k] += eps
        x_minus = x0.copy()
        x_minus[k] -= eps

        val_plus, _ = model._jax_objective_function_(x_plus)
        val_minus, _ = model._jax_objective_function_(x_minus)

        grad_fd[k] = (val_plus - val_minus) / (2.0 * eps)

    # IFT gradient vs re-optimized finite differences matches within rtol=1e-3, atol=1e-4
    np.testing.assert_allclose(grad_an, grad_fd, rtol=1e-3, atol=1e-4)


# =============================================================================
# 5. End-to-End Optimization Step with TrueLaplaceLoss
# =============================================================================
def test_end_to_end_true_laplace_fit():
    """Verify CompartmentalModel with true_laplace=True optimizes parameters and computes standard errors."""
    df = load_theoph_dataset().copy()
    df_2subj = df[df["ID"].isin([1, 3])].copy()

    model = CompartmentalModel(
        model_name="theoph_true_laplace_fit_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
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
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        true_laplace=True,
        outer_optimizer_config=OuterOptimizerConfig(maxiter=3),
    )

    fit_res = model.fit2(df_2subj, perform_fit=True, log_to_mlflow=False)
    assert fit_res is not None
    fr = fit_res.fit_result_
    assert fr is not None
    assert np.isfinite(fr.fun)
    assert fr.param_summary is not None

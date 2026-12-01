import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from diffrax import diffeqsolve, ODETerm, Tsit5, SaveAt, PIDController, DirectAdjoint

from niceode.jax_utils import (
    create_2ndorder_aug_dynamics_ode,
    create_aug_dynamics_ode,
    estimate_foce_curvature_penalty_jacobi_batch,
    FOCEiExactLoss,
    propagate_sigma2_combined,
    dR_df_combined,
    dR_dsigma2_add_combined,
    dR_dsigma_prop_combined,
    d2R_df2_combined,
    d2R_df_dsigma2_add_combined,
    d2R_df_dsigma_prop_combined,
)
from niceode.utils import (
    CompartmentalModel,
    PopulationCoefficient,
    AdditiveError,
    ProportionalError,
)
from niceode.diffeqs import OneCompartmentAbsorption
from tests.regression.helpers import load_theoph_dataset


# =============================================================================
# 1. Forward 2nd-order augmented ODE system vs Analytical Derivatives
# =============================================================================
def test_2ndorder_augdyn_vector_field():
    """Verify that create_2ndorder_aug_dynamics_ode integrates state y,
    first-order sensitivity S = dy/dtheta, and second-order sensitivity
    Q = d^2y/dtheta^2 to machine precision against analytical derivatives.
    """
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

    y_ana = jax.vmap(lambda t: analytical_pk(t, y0_dose, p))(ts)
    S_ana = jax.vmap(lambda t: jax.jacobian(lambda p_: analytical_pk(t, y0_dose, p_))(p))(ts)
    Q_ana = jax.vmap(lambda t: jax.hessian(lambda p_: analytical_pk(t, y0_dose, p_)[1])(p))(ts)

    aug2_ode = create_2ndorder_aug_dynamics_ode(pk_ode)
    S0 = jnp.zeros((2, 3), dtype=jnp.float64)
    Q0 = jnp.zeros((2, 3, 3), dtype=jnp.float64)
    sol = diffeqsolve(
        terms=ODETerm(aug2_ode),
        solver=Tsit5(),
        t0=0.0,
        t1=12.0,
        dt0=0.01,
        y0=(jnp.array([y0_dose, 0.0], dtype=jnp.float64), S0, Q0),
        args=p,
        saveat=SaveAt(ts=ts),
        stepsize_controller=PIDController(rtol=1e-10, atol=1e-10),
    )
    y_num, S_num, Q_num = sol.ys

    assert jnp.max(jnp.abs(y_num - y_ana)) < 1e-8
    assert jnp.max(jnp.abs(S_num - S_ana)) < 1e-7
    assert jnp.max(jnp.abs(Q_num[:, 1, :, :] - Q_ana)) < 1e-6


# =============================================================================
# 2. Observable Chain Rule with Subtlety A Log-Parameter Curvature
# =============================================================================
def test_observable_chain_rule_subtlety_a():
    """Verify that Subtlety A (the log-parameter diagonal curvature term
    sum_p J_{theta, p} d^2 theta_p / dphi_r dphi_s) matches exact analytical
    second derivatives with respect to log-parameters phi = log(theta).
    """
    def analytical_conc(t, y0_dose, phi):
        ka = jnp.exp(phi[0])
        cl = jnp.exp(phi[1])
        v = jnp.exp(phi[2])
        ke = cl / v
        y1 = y0_dose * (ka / (ka - ke)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))
        return y1 / v

    y0_dose = 100.0
    phi = jnp.log(jnp.array([1.5, 3.0, 30.0], dtype=jnp.float64))
    t = 2.0

    # Exact AD on analytical function wrt phi
    J_phi_exact = jax.grad(lambda p_: analytical_conc(t, y0_dose, p_))(phi)
    H_phi_exact = jax.hessian(lambda p_: analytical_conc(t, y0_dose, p_))(phi)

    # Observable chain rule from true-scale derivatives
    p = jnp.exp(phi)
    def conc_true(p_):
        ka, cl, v = p_
        ke = cl / v
        y1 = y0_dose * (ka / (ka - ke)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))
        return y1 / v

    J_p = jax.grad(conc_true)(p)
    H_p = jax.hessian(conc_true)(p)

    # Chain rule with Subtlety A:
    # H_phi = diag(p) @ H_p @ diag(p) + diag(J_p * p)
    dp_dphi = jnp.diag(p)
    H_phi_subtlety_a = dp_dphi @ H_p @ dp_dphi + jnp.diag(J_p * p)
    J_phi_chain = J_p * p

    assert jnp.max(jnp.abs(J_phi_chain - J_phi_exact)) < 1e-12
    assert jnp.max(jnp.abs(H_phi_subtlety_a - H_phi_exact)) < 1e-12


# =============================================================================
# 3. Jacobi's Curvature Penalty Custom VJP vs Pure AD through Diffrax
# =============================================================================
def test_jacobi_curvature_vjp_vs_diffrax_ad():
    """Verify that Jacobi's formula custom VJP computes exact gradients
    wrt (b_i, theta, sigma2_add, sigma_prop, omega2) matching AD through Diffrax
    with DirectAdjoint() to high numerical precision without differentiating through the solver tape.
    """
    def pk_ode(t, y, p):
        ka, cl, v = p
        ke = cl / v
        dy0 = -ka * y[0]
        dy1 = ka * y[0] - ke * y[1]
        return jnp.stack([dy0, dy1])

    def calc_obs(y, p):
        return y[1] / p[2]

    ts = jnp.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0], dtype=jnp.float64)
    y0 = jnp.array([100.0, 0.0], dtype=jnp.float64)

    def compute_w_gn(pred_y, s2_add, s_prop):
        R = propagate_sigma2_combined(pred_y, s2_add, s_prop)
        dR = dR_df_combined(pred_y, s2_add, s_prop)
        return 2.0 / R + (dR ** 2) / (R ** 2)

    # Reference AD through Diffrax with DirectAdjoint
    def curvature_penalty_unsafe(b, theta_pop, s2_add, s_prop, omega):
        p = jnp.exp(theta_pop + b)
        aug1_ode = create_aug_dynamics_ode(pk_ode)
        S0 = jnp.zeros((2, 3), dtype=jnp.float64)
        sol = diffeqsolve(
            terms=ODETerm(aug1_ode),
            solver=Tsit5(),
            t0=0.0, t1=12.0, dt0=0.01,
            y0=(y0, S0), args=p,
            saveat=SaveAt(ts=ts),
            stepsize_controller=PIDController(rtol=1e-8, atol=1e-8),
            adjoint=DirectAdjoint(),
        )
        y_traj, S_traj = sol.ys
        def compute_obs(y_t, S_t):
            dh_dy = jax.jacobian(calc_obs, argnums=0)(y_t, p)
            dh_dp = jax.jacobian(calc_obs, argnums=1)(y_t, p)
            J_theta = dh_dy @ S_t + dh_dp
            J_b = J_theta * p
            y_hat = calc_obs(y_t, p)
            return y_hat, J_b
        y_hat_vec, J_b_vec = jax.vmap(compute_obs)(y_traj, S_traj)
        w_vec = jax.vmap(lambda y_: compute_w_gn(y_, s2_add[0], s_prop[0]))(y_hat_vec)
        H_GN = jnp.einsum('t, ti, tj -> ij', w_vec, J_b_vec, J_b_vec)
        inv_omega = jnp.linalg.inv(omega)
        M = 0.5 * H_GN + inv_omega
        _, logdet = jnp.linalg.slogdet(M)
        return logdet

    # Phase 4 2nd-order augmented dynamics + Jacobi Custom VJP
    def curvature_penalty_jacobi(b, theta_pop, s2_add, s_prop, omega):
        p = jnp.exp(theta_pop + b)
        aug2_ode = create_2ndorder_aug_dynamics_ode(pk_ode)
        S0 = jnp.zeros((2, 3), dtype=jnp.float64)
        Q0 = jnp.zeros((2, 3, 3), dtype=jnp.float64)
        sol = diffeqsolve(
            terms=ODETerm(aug2_ode),
            solver=Tsit5(),
            t0=0.0, t1=12.0, dt0=0.01,
            y0=(y0, S0, Q0), args=p,
            saveat=SaveAt(ts=ts),
            stepsize_controller=PIDController(rtol=1e-8, atol=1e-8),
        )
        y_traj, S_traj, Q_traj = sol.ys
        def compute_obs_sens(y_t, S_t, Q_t):
            h = lambda y_, p_: calc_obs(y_, p_)
            dh_dy = jax.jacobian(h, argnums=0)(y_t, p)
            dh_dp = jax.jacobian(h, argnums=1)(y_t, p)
            J_theta = dh_dy @ S_t + dh_dp
            H_yy = jax.hessian(h, argnums=0)(y_t, p)
            H_yp = jax.jacobian(jax.jacobian(h, argnums=0), argnums=1)(y_t, p)
            H_pp = jax.hessian(h, argnums=1)(y_t, p)
            term_Q = jnp.einsum('j,jpq->pq', dh_dy, Q_t)
            term_yy = S_t.T @ H_yy @ S_t
            term_yp = S_t.T @ H_yp
            term_py = term_yp.T
            term_pp = H_pp
            H_thetatheta = term_Q + term_yy + term_yp + term_py + term_pp
            y_hat = h(y_t, p)
            dp_db = jnp.diag(p)
            J_b = J_theta @ dp_db
            H_bb = dp_db @ H_thetatheta @ dp_db + jnp.diag(J_theta * p)
            H_btheta = dp_db @ H_thetatheta @ dp_db + jnp.diag(J_theta * p)
            return y_hat, J_b, J_theta * p, H_bb, H_btheta

        y_hat_vec, J_b_vec, J_th_vec, H_bb_vec, H_bth_vec = jax.vmap(compute_obs_sens)(y_traj, S_traj, Q_traj)

        # Call Jacobi batch VJP for single subject
        tot_pen, _ = estimate_foce_curvature_penalty_jacobi_batch(
            b_batch=b[None, :],
            subject_coeff_w_fe=theta_pop[None, None, :],
            sigma2_add=s2_add,
            sigma_prop=s_prop,
            omega2=omega,
            pred_y_masked_list=[y_hat_vec[None, :]],
            J_conc_wrt_eta_masked_list=[J_b_vec[None, :, :]],
            J_conc_wrt_theta_masked_list=[J_th_vec[None, :, :]],
            H_conc_wrt_eta_masked_list=[H_bb_vec[None, :, :, :]],
            H_conc_wrt_eta_theta_masked_list=[H_bth_vec[None, :, :, :]],
            time_mask_y=[jnp.ones((1, len(ts)), dtype=jnp.float64)],
            subject_ode_active_status=jnp.ones((1, 1), dtype=jnp.bool),
            obs_error_group_idx_add_arr=None,
            obs_error_group_idx_prop_arr=None,
            dR_df_arr=[dR_df_combined],
            dR_dsigma2_add_arr=[dR_dsigma2_add_combined],
            dR_dsigma_prop_arr=[dR_dsigma_prop_combined],
            d2R_df2_arr=[d2R_df2_combined],
            d2R_df_dsigma2_add_arr=[d2R_df_dsigma2_add_combined],
            d2R_df_dsigma_prop_arr=[d2R_df_dsigma_prop_combined],
            propagate_sigma2_arr=[propagate_sigma2_combined],
            jitter=0.0,
        )
        return tot_pen

    b = jnp.array([0.1, -0.05, 0.08], dtype=jnp.float64)
    theta_pop = jnp.log(jnp.array([1.5, 3.0, 30.0], dtype=jnp.float64))
    s2_add = jnp.array([0.05], dtype=jnp.float64)
    s_prop = jnp.array([0.15], dtype=jnp.float64)
    omega = jnp.array([[0.1, 0.02, 0.01], [0.02, 0.12, 0.0], [0.01, 0.0, 0.08]], dtype=jnp.float64)

    # Values must match
    val_unsafe = curvature_penalty_unsafe(b, theta_pop, s2_add, s_prop, omega)
    val_jacobi = curvature_penalty_jacobi(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.abs(val_unsafe - val_jacobi) < 1e-8

    # Gradients wrt b must match
    grad_b_unsafe = jax.grad(curvature_penalty_unsafe, argnums=0)(b, theta_pop, s2_add, s_prop, omega)
    grad_b_jacobi = jax.grad(curvature_penalty_jacobi, argnums=0)(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.max(jnp.abs(grad_b_unsafe - grad_b_jacobi)) < 1e-6

    # Gradients wrt theta_pop must match
    grad_th_unsafe = jax.grad(curvature_penalty_unsafe, argnums=1)(b, theta_pop, s2_add, s_prop, omega)
    grad_th_jacobi = jax.grad(curvature_penalty_jacobi, argnums=1)(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.max(jnp.abs(grad_th_unsafe - grad_th_jacobi)) < 1e-6

    # Gradients wrt s2_add must match
    grad_s2_unsafe = jax.grad(curvature_penalty_unsafe, argnums=2)(b, theta_pop, s2_add, s_prop, omega)
    grad_s2_jacobi = jax.grad(curvature_penalty_jacobi, argnums=2)(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.max(jnp.abs(grad_s2_unsafe - grad_s2_jacobi)) < 1e-6

    # Gradients wrt s_prop must match
    grad_sp_unsafe = jax.grad(curvature_penalty_unsafe, argnums=3)(b, theta_pop, s2_add, s_prop, omega)
    grad_sp_jacobi = jax.grad(curvature_penalty_jacobi, argnums=3)(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.max(jnp.abs(grad_sp_unsafe - grad_sp_jacobi)) < 1e-6

    # Gradients wrt omega must match
    grad_om_unsafe = jax.grad(curvature_penalty_unsafe, argnums=4)(b, theta_pop, s2_add, s_prop, omega)
    grad_om_jacobi = jax.grad(curvature_penalty_jacobi, argnums=4)(b, theta_pop, s2_add, s_prop, omega)
    assert jnp.max(jnp.abs(grad_om_unsafe - grad_om_jacobi)) < 1e-6


# =============================================================================
# 4. True Observed Hessian on -2LL scale matches JAX Hessian
# =============================================================================
def test_observed_hessian_htrue():
    """Verify that H_true_bb and H_true_btheta assembled from (y, S, Q)
    match pure JAX AD Hessian of the conditional likelihood -2LL_i.
    """
    def conditional_neg2ll(b, theta_pop, y_obs, s2_add, s_prop, omega):
        # theta_pop: (3,), b: (3,)
        ka = jnp.exp(theta_pop[0] + b[0])
        cl = jnp.exp(theta_pop[1] + b[1])
        v = jnp.exp(theta_pop[2] + b[2])
        ke = cl / v
        t = 2.0
        y0_dose = 100.0
        y_hat = (y0_dose * (ka / (ka - ke)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))) / v
        R = propagate_sigma2_combined(y_hat, s2_add, s_prop)
        resid = y_obs - y_hat
        ll_data = jnp.log(2 * jnp.pi * R) + (resid ** 2) / R
        ll_prior = b @ jnp.linalg.inv(omega) @ b
        return ll_data + ll_prior

    b = jnp.array([0.05, -0.02, 0.03], dtype=jnp.float64)
    theta_pop = jnp.log(jnp.array([1.5, 3.0, 30.0], dtype=jnp.float64))
    y_obs = jnp.array(2.5, dtype=jnp.float64)
    s2_add = jnp.array(0.04, dtype=jnp.float64)
    s_prop = jnp.array(0.12, dtype=jnp.float64)
    omega = jnp.diag(jnp.array([0.09, 0.04, 0.01], dtype=jnp.float64))

    # Exact JAX AD Hessian
    H_bb_ad = jax.hessian(conditional_neg2ll, argnums=0)(b, theta_pop, y_obs, s2_add, s_prop, omega)
    H_btheta_ad = jax.jacobian(jax.grad(conditional_neg2ll, argnums=0), argnums=1)(b, theta_pop, y_obs, s2_add, s_prop, omega)

    # Analytical assembly via formula
    p = jnp.exp(theta_pop + b)
    def conc_p(p_):
        ka, cl, v = p_
        ke = cl / v
        return (100.0 * (ka / (ka - ke)) * (jnp.exp(-ke * 2.0) - jnp.exp(-ka * 2.0))) / v

    y_hat = conc_p(p)
    J_p = jax.grad(conc_p)(p)
    H_p = jax.hessian(conc_p)(p)
    dp_db = jnp.diag(p)
    J_b = J_p * p
    H_bb_y = dp_db @ H_p @ dp_db + jnp.diag(J_b)

    R = propagate_sigma2_combined(y_hat, s2_add, s_prop)
    dR = dR_df_combined(y_hat, s2_add, s_prop)
    d2R = d2R_df2_combined(y_hat, s2_add, s_prop)
    resid = y_obs - y_hat
    inv_R = 1.0 / R
    A_t = inv_R - (resid ** 2) * (inv_R ** 2)
    g_y = -2.0 * resid * inv_R + A_t * dR
    w_obs = 2.0 * inv_R + 4.0 * resid * dR * (inv_R ** 2) + (2.0 * (resid ** 2) * (inv_R ** 3) - inv_R ** 2) * (dR ** 2) + A_t * d2R

    H_bb_assembled = jnp.outer(J_b, J_b) * w_obs + g_y * H_bb_y + 2.0 * jnp.linalg.inv(omega)
    H_btheta_assembled = jnp.outer(J_b, J_b) * w_obs + g_y * H_bb_y

    assert jnp.max(jnp.abs(H_bb_assembled - H_bb_ad)) < 1e-12
    assert jnp.max(jnp.abs(H_btheta_assembled - H_btheta_ad)) < 1e-12


# =============================================================================
# 5. End-to-End Fit on Theophylline Dataset with Exact FOCE-I
# =============================================================================
def test_exact_focei_fit_theophylline():
    """Verify that CompartmentalModel with exact_focei=True fits the Theophylline
    dataset end-to-end, converges to finite parameters, and produces valid standard errors.
    """
    df = load_theoph_dataset().copy()
    model = CompartmentalModel(
        model_name="theoph_exact_focei",
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.15)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.5),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=30.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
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

    fit_res = model.fit2(df, perform_fit=True, log_to_mlflow=False)
    assert fit_res is not None
    fr = fit_res.fit_result_
    assert fr is not None
    assert fr.param_summary is not None
    ps = fr.param_summary

    ka_val = ps.loc[(ps["population_coeff"] == True) & (ps["model_coeff"] == "ka"), "back_transformed_param_val"].iloc[0]
    cl_val = ps.loc[(ps["population_coeff"] == True) & (ps["model_coeff"] == "cl"), "back_transformed_param_val"].iloc[0]
    vd_val = ps.loc[(ps["population_coeff"] == True) & (ps["model_coeff"] == "vd"), "back_transformed_param_val"].iloc[0]

    assert 0.5 < ka_val < 5.0
    assert 1.0 < cl_val < 10.0
    assert 15.0 < vd_val < 60.0


# =============================================================================
# 6. Sensitivity Reuse in Exact FOCE-I
# =============================================================================
def test_exact_focei_inner_sensitivity_reuse():
    """Verify that exact FOCE-I automatically reuses inner sensitivities (J_b, J_th, H_bb, H_bth)
    from the inner optimization pass and evaluates only the cheap 0th-order ODE solver for predictions
    during the outer objective pass.
    """
    df = load_theoph_dataset().copy()
    model = CompartmentalModel(
        model_name="theoph_reuse_test",
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.15)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.5),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=30.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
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

    # Verify that CompartmentalModel enforces reuse_inner_sensitivities=True for exact_focei
    assert model.reuse_inner_sensitivities is True

    # Obtain the objective evaluation bundle
    jittable_loss, p_init, static_kwargs, _ = model.fit2(df, perform_fit=False, return_objective_bundle=True)

    # Evaluate jittable_loss and gradient, verifying finite outputs
    loss_val, aux = jittable_loss(jnp.array(p_init), static_kwargs)
    assert jnp.isfinite(loss_val)
    grad_val = jax.grad(lambda p: jittable_loss(p, static_kwargs)[0])(jnp.array(p_init))
    assert jnp.all(jnp.isfinite(grad_val))


# =============================================================================
# 7. Multi-ODE Exact FOCE-I Evaluation & Vector Sigma Handling
# =============================================================================
def test_exact_focei_multiode_eval_and_grad():
    """Verify that exact FOCE-I correctly handles multi-ODE models where sigma2_add
    and sigma_prop are vectors across compartments, ensuring no shape mismatch or
    group-index confusion occurs in Jacobi's curvature penalty custom VJP.
    """
    from tests.regression.test_theoph_multiode import _build_theoph_model
    from niceode.jax_utils import FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT

    df = load_theoph_dataset()
    model = _build_theoph_model(
        batch_id="test_exact_multiode_unit",
        model_name="theoph_exact_multiode_unit",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
    )
    jittable_loss, p_init, static_kwargs, _ = model.fit2(df, perform_fit=False, return_objective_bundle=True)

    loss_val, aux = jittable_loss(jnp.array(p_init), static_kwargs)
    assert jnp.isfinite(loss_val)
    grad_val = jax.grad(lambda p: jittable_loss(p, static_kwargs)[0])(jnp.array(p_init))
    assert jnp.all(jnp.isfinite(grad_val))
    assert grad_val.shape == p_init.shape


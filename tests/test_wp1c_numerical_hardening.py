"""Dedicated unit tests for WP-1C numerical robustness hardening across Stages 1-5."""

from __future__ import annotations

import warnings

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from niceode.compositional_jet_solver import (
    _solve_single_occasion_jet_2ndorder,
    _solve_single_occasion_jet_3rdorder,
    create_compositional_1storder_ode,
    create_compositional_2ndorder_ode,
)
from niceode.diffeqs import OneCompartmentBolus_CL
from niceode.jax_utils import (
    _safe_spd_inv,
    _safe_spd_logdet,
    _safe_spd_solve,
    _safe_spd_solve_and_logdet,
    _true_laplace_softplus_floor,
)
from types import SimpleNamespace

from niceode.model_assesment import (
    _build_non_analytic_hessian_bundle,
    compute_asymptotic_inference_from_hessian_bundle,
    compute_correlation_matrix,
    invert_hessian_robust,
    transform_hessian_beta_to_phi,
)
from niceode.tolerances import (
    IVPSolverConfig,
    InnerOptimizerConfig,
    check_fd_inner_solver_coupling,
    check_fd_ode_tolerance_coupling,
    get_phase_presets,
    resolve_safe_fd_eps,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    FitResult,
    PopulationCoefficient,
)


def test_wp1c_invert_hessian_equilibration_modes_and_nan_sanitization():
    """Verify Jacobi-equilibrated Cholesky handles kappa~1e14, NaN inputs, and indefinite modes."""
    # 1. Strongly multi-scale SPD matrix (kappa ~ 1e14): Cholesky succeeds via Jacobi equilibration
    H_multiscale = jnp.array([[1e7, 1e-1], [1e-1, 1e-7]], dtype=jnp.float64)
    H_inv, method = invert_hessian_robust(H_multiscale)
    assert method == "Cholesky"
    np.testing.assert_allclose(np.asarray(H_inv @ H_multiscale), np.eye(2), rtol=1e-6, atol=1e-6)

    # 2. Indefinite matrix defaults to pinv (preserving cov_r @ R == I_P), with opt-in spectral modes
    H_indef = jnp.array([[4.0, 0.0], [0.0, -2.0]], dtype=jnp.float64)
    with pytest.warns(UserWarning, match="Falling back to pinv"):
        inv_pinv, m_pinv = invert_hessian_robust(H_indef, indefinite_mode="pinv")
    assert m_pinv == "SVD"
    np.testing.assert_allclose(np.asarray(inv_pinv @ H_indef), np.eye(2), atol=1e-12)

    with pytest.warns(UserWarning, match="Falling back to spectral_floor"):
        inv_floor, m_floor = invert_hessian_robust(H_indef, indefinite_mode="spectral_floor")
    assert m_floor == "SVD"
    np.testing.assert_allclose(np.diag(np.asarray(inv_floor)), [0.25, 1e6], rtol=1e-6)

    with pytest.warns(UserWarning, match="Falling back to spectral_abs"):
        inv_abs, m_abs = invert_hessian_robust(H_indef, indefinite_mode="spectral_abs")
    assert m_abs == "SVD"
    np.testing.assert_allclose(np.diag(np.asarray(inv_abs)), [0.25, 0.5], rtol=1e-12)

    # 3. Non-finite entries warn and sanitize instead of crashing or returning raw NaNs undetected
    H_bad = jnp.array([[jnp.nan, 0.0], [0.0, 2.0]], dtype=jnp.float64)
    with pytest.warns(UserWarning, match="non-finite"):
        inv_bad, _ = invert_hessian_robust(H_bad)
    assert np.all(np.isfinite(np.asarray(inv_bad)))


def test_wp1c_transform_hessian_singular_jacobian_and_negative_variance_policies():
    """Verify singular J_{phi/beta} fallback warning and negative-variance SE policies."""
    H_b = jnp.eye(2, dtype=jnp.float64)
    g_b = jnp.zeros((2,), dtype=jnp.float64)
    J_sing = jnp.array([[1.0, 2.0], [2.0, 4.0]], dtype=jnp.float64)
    K_zero = jnp.zeros((2, 2, 2), dtype=jnp.float64)

    with pytest.warns(UserWarning, match="singular or ill-conditioned"):
        H_phi, grad_phi, J_bp = transform_hessian_beta_to_phi(H_b, g_b, J_sing, K_zero)
    assert np.all(np.isfinite(np.asarray(H_phi)))
    assert np.all(np.isfinite(np.asarray(grad_phi)))
    assert np.all(np.isfinite(np.asarray(J_bp)))

    # Construct real unpacker_static_kwargs via perform_fit=False and feed indefinite outer Hessian
    df_mini = pd.DataFrame(
        {
            "ID": [1, 1, 2, 2],
            "TIME": [0.0, 1.0, 0.0, 1.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [np.nan, 4.5, np.nan, 4.6],
        }
    )
    mini_model = CompartmentalModel(
        model_name="test_wp1c_negvar",
        groupby_col="ID",
        time_col="TIME",
        ode_t0_cols=[["AMT"]],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        pk_model_class=[OneCompartmentBolus_CL],
        population_coeff=[
            PopulationCoefficient("cl", optimization_init_val=2.0),
            PopulationCoefficient("vd", optimization_init_val=20.0),
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        verbose=False,
    )
    mini_model.fit2(df_mini, perform_fit=False)
    unpacker_static = mini_model.unpacker_static_kwargs_
    opt_p = np.asarray(mini_model.init_opt_params_jax_, dtype=np.float64)
    P = len(opt_p)
    H_indef = np.diag([4.0, -4.0] + [2.0] * (P - 2))
    g1 = np.array([1.0, 0.5] + [0.2] * (P - 2))
    g2 = np.array([-1.0, 0.5] + [-0.2] * (P - 2))
    bundle = {
        "H_unreg_beta": H_indef,
        "H_reg_beta": np.zeros((P, P), dtype=np.float64),
        "grad_i_beta": np.stack([g1, g2], axis=0),
    }

    with pytest.warns(UserWarning):
        res_zero = compute_asymptotic_inference_from_hessian_bundle(
            bundle,
            opt_p,
            unpacker_static,
            n_subjects=2,
            primary_estimator="observed_fisher",
            negative_variance_policy="warn_clamp_zero",
        )
    assert res_zero["negative_variance_mask_beta"][:2].tolist() == [False, True]
    assert res_zero["std_errors"][1] == 0.0

    with pytest.warns(UserWarning):
        res_abs = compute_asymptotic_inference_from_hessian_bundle(
            bundle,
            opt_p,
            unpacker_static,
            n_subjects=2,
            primary_estimator="observed_fisher",
            negative_variance_policy="warn_abs",
        )
    assert res_abs["std_errors"][1] > 0.0

    with pytest.warns(UserWarning):
        res_nan = compute_asymptotic_inference_from_hessian_bundle(
            bundle,
            opt_p,
            unpacker_static,
            n_subjects=2,
            primary_estimator="observed_fisher",
            negative_variance_policy="warn_nan",
        )
    assert np.isnan(res_nan["std_errors"][1])


def test_wp1c_bundle_diagnostics_and_auto_residual_on_real_model():
    """Verify Stage 2/3 OuterHessianBundle diagnostics and include_inner_grad_residual='auto'."""
    df_mini = pd.DataFrame(
        {
            "ID": [1, 1, 1, 2, 2, 2],
            "TIME": [0.0, 1.0, 4.0, 0.0, 1.0, 4.0],
            "AMT": [100.0, 0.0, 0.0, 100.0, 0.0, 0.0],
            "DV": [np.nan, 4.5, 2.8, np.nan, 4.6, 2.9],
        }
    )
    model = CompartmentalModel(
        model_name="test_wp1c_diag",
        groupby_col="ID",
        time_col="TIME",
        ode_t0_cols=[["AMT"]],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        pk_model_class=[OneCompartmentBolus_CL],
        population_coeff=[
            PopulationCoefficient("cl", optimization_init_val=2.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.2),
            PopulationCoefficient("vd", optimization_init_val=20.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        exact_focei=True,
        verbose=False,
    )
    model.fit2(df_mini, perform_fit=False)
    x0 = np.asarray(model.init_opt_params_jax_, dtype=np.float64)

    bundle = model.compute_outer_hessian(
        params=x0,
        hessian_method="hybrid_tangent_fd",
        include_inner_grad_residual="auto",
        return_bundle=True,
    )
    assert bundle["n_nonfinite_subjects"] == 0
    assert bundle["n_indefinite_inner_subjects"] >= 0
    assert "min_eig_H_true_i" in bundle and np.isfinite(bundle["min_eig_H_true_i"])
    assert "max_inner_grad_inf_norm" in bundle and np.isfinite(bundle["max_inner_grad_inf_norm"])
    assert np.asarray(bundle["subject_finite_mask"]).tolist() == [True, True]


def test_wp1c_safe_spd_helpers_and_true_laplace_softplus_floor():
    """Verify Cholesky-first SPD helper and strictly lower-bounded softplus spectral floor."""
    # Multi-scale SPD matrix uses Cholesky branch without triggering eigh fallback
    A_spd = jnp.array([[1e6, 0.5], [0.5, 1e-6]], dtype=jnp.float64)
    inv_a, logdet_a, used_fb = _safe_spd_solve_and_logdet(A_spd, eps_eig=1e-6)
    assert not bool(used_fb)
    np.testing.assert_allclose(np.asarray(inv_a @ A_spd), np.eye(2), rtol=1e-7, atol=1e-7)
    sign, ld_ref = np.linalg.slogdet(np.asarray(A_spd))
    assert sign > 0
    np.testing.assert_allclose(float(logdet_a), float(ld_ref), rtol=1e-10)

    # Indefinite matrix triggers JIT-safe eigh fallback without NaNs
    A_indef = jnp.array([[2.0, 0.0], [0.0, -5.0]], dtype=jnp.float64)
    sol_indef, ld_indef, used_fb_indef = _safe_spd_solve_and_logdet(
        A_indef, rhs=jnp.array([4.0, 2.0], dtype=jnp.float64), eps_eig=1e-6
    )
    assert bool(used_fb_indef)
    assert np.isfinite(float(ld_indef))
    np.testing.assert_allclose(np.asarray(sol_indef), [2.0, 2e6], rtol=1e-6)
    assert np.all(np.isfinite(np.asarray(_safe_spd_inv(A_indef))))
    assert np.isfinite(float(_safe_spd_logdet(A_indef)))
    assert np.all(np.isfinite(np.asarray(_safe_spd_solve(A_indef, jnp.array([1.0, 1.0])))))

    # Softplus spectral floor: strictly > eps_eig even at extreme negative lambda, monotone positive weight,
    # zero IEEE float64 cancellation, and exact convergence agreement for lambda >> eps_eig.
    evals = jnp.array([-1e4, -100.0, -1e-6, 0.0, 1e-6, 1.0, 50.0], dtype=jnp.float64)
    eps = 1e-6
    floored, deriv = _true_laplace_softplus_floor(evals, eps_eig=eps)
    floored_np = np.asarray(floored)
    weights_np = np.asarray(deriv / floored)
    assert np.all(np.isfinite(floored_np))
    assert np.all(floored_np >= eps)
    assert np.all(np.isfinite(np.log(floored_np)))
    assert np.all(weights_np >= 0.0)
    assert np.all(weights_np[2:] > 0.0)
    np.testing.assert_allclose(floored_np[-2:], [1.0, 50.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weights_np[-2:], [1.0, 1.0 / 50.0], rtol=1e-12, atol=1e-12)


def test_wp1c_positivity_preserving_compositional_fd_zero_boundary():
    """Zero initial states must never be perturbed negatively under compositional anchored_fd."""
    # Linear ODE with explicit negative-state NaN trap: dy0/dt = -0.5 * y0, dy1/dt = -k * y1 + y0
    # Wait: dy0/dt = -k*y0 + y1 with y0_0 = 0.0, y1_0 = 100.0 (oral-like absorption from compartment 1 -> 0)
    # Any negative y0_0 perturbation injects NaN via jnp.where(y[0] < 0, jnp.nan, ...).
    def nonnegative_guarded_ode(t, y, args):
        k = args[0]
        y_safe_flag = jnp.where(y[0] < -1e-15, jnp.nan, 0.0)
        dy0 = k * y[1] - 0.5 * y[0] + y_safe_flag
        dy1 = -k * y[1]
        return jnp.stack([dy0, dy1])

    comp_1st = create_compositional_1storder_ode(nonnegative_guarded_ode)
    comp_2nd = create_compositional_2ndorder_ode(nonnegative_guarded_ode)

    solver = diffrax.Tsit5()
    ctrl = diffrax.PIDController(rtol=1e-9, atol=1e-9)
    tspan = jnp.array([0.0, 2.0], dtype=jnp.float64)
    teval = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float64)
    y0_k = jnp.array([0.0, 100.0], dtype=jnp.float64)  # y0_k[0] == 0.0 boundary!
    z_k = jnp.array([jnp.log(1.2)], dtype=jnp.float64)

    y2, S2, Q2 = _solve_single_occasion_jet_2ndorder(
        y0_k=y0_k, z_k=z_k, tspan=tspan, teval=teval, dt0=0.05,
        comp_1st_ode_func=comp_1st, comp_2nd_ode_func=None,
        diffrax_solver=solver, diffrax_step_ctrl=ctrl, diffrax_max_steps=10000,
        jet_mode="anchored_fd", fd_eps=1e-5, scale_fd_step=True,
    )
    assert np.all(np.isfinite(np.asarray(y2)))
    assert np.all(np.isfinite(np.asarray(S2)))
    assert np.all(np.isfinite(np.asarray(Q2)))

    # Compare against exact analytic 2nd-order ODE
    _, S2_ref, Q2_ref = _solve_single_occasion_jet_2ndorder(
        y0_k=y0_k, z_k=z_k, tspan=tspan, teval=teval, dt0=0.05,
        comp_1st_ode_func=None, comp_2nd_ode_func=comp_2nd,
        diffrax_solver=solver, diffrax_step_ctrl=ctrl, diffrax_max_steps=10000,
        jet_mode="analytic",
    )
    np.testing.assert_allclose(np.asarray(S2), np.asarray(S2_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(Q2), np.asarray(Q2_ref), rtol=1e-5, atol=1e-5)

    # Also verify 3rd-order anchored_fd at y0_k[0] == 0.0 stays strictly finite
    y3, S3, Q3, T3 = _solve_single_occasion_jet_3rdorder(
        y0_k=y0_k, z_k=z_k, tspan=tspan, teval=teval, dt0=0.05,
        comp_2nd_ode_func=comp_2nd, comp_3rd_ode_func=None,
        diffrax_solver=solver, diffrax_step_ctrl=ctrl, diffrax_max_steps=10000,
        jet_mode="anchored_fd", fd_eps=1e-5, scale_fd_step=True,
    )
    assert np.all(np.isfinite(np.asarray(y3)))
    assert np.all(np.isfinite(np.asarray(S3)))
    assert np.all(np.isfinite(np.asarray(Q3)))
    assert np.all(np.isfinite(np.asarray(T3)))


def test_wp1c_fd_ode_tolerance_coupling_and_bundle_warning_surfaces():
    """Verify check_fd_ode_tolerance_coupling thresholds and _emit_bundle_diagnostics_warnings."""
    loose_ivp = IVPSolverConfig(atol=2.5e-5, rtol=2.5e-5)
    with pytest.warns(UserWarning, match="ODE-to-FD tolerance coupling violation"):
        diag_loose = check_fd_ode_tolerance_coupling(loose_ivp, fd_eps=1e-5, fd_order=1, emit_warning=True)
    assert diag_loose["is_coupled"] is False
    assert diag_loose["min_safe_fd_eps"] == pytest.approx((5e-5) ** (1.0 / 3.0))

    tight_ivp = IVPSolverConfig(atol=1e-16, rtol=1e-16)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        diag_tight = check_fd_ode_tolerance_coupling(tight_ivp, fd_eps=1e-4, fd_order=1, emit_warning=True)
    assert diag_tight["is_coupled"] is True
    assert not any("ODE-to-FD" in str(w.message) for w in rec)

    # Exercise _emit_bundle_diagnostics_warnings on synthetic bad bundle
    dummy = CompartmentalModel.__new__(CompartmentalModel)
    dummy.optimizer_outer_gtol_override = None
    bad_bundle = {
        "n_nonfinite_subjects": 2,
        "n_indefinite_inner_subjects": 1,
        "min_eig_H_true_i": -0.25,
        "max_inner_grad_inf_norm": 5e-2,
        "grad_beta": np.array([0.5, 0.0]),
    }
    with warnings.catch_warnings(record=True) as rec_b:
        warnings.simplefilter("always")
        dummy._emit_bundle_diagnostics_warnings(bad_bundle, check_outer_stationarity=True)
    msgs = [str(w.message) for w in rec_b]
    assert any("masked 2 active subject(s)" in m for m in msgs)
    assert any("conditional spectral flooring for 1 subject(s)" in m for m in msgs)
    assert any("inner MAP gradient infinity norm" in m for m in msgs)
    assert any("Outer gradient infinity norm" in m for m in msgs)


def test_wp1c_unidentifiable_boundary_collapse_and_null_correlation_guard():
    """Verify null-variance correlation NaN guard and unidentifiable omega_cl clip-wall detection."""
    # 1. Synthetic rank-deficient covariance with O(eps_mach^2) diagonal SVD noise on index 1
    cov_svd_noise = np.array(
        [
            [0.25, 5.4e-15, -0.24],
            [5.4e-15, 7.1e-29, -5.1e-15],
            [-0.24, -5.1e-15, 0.25],
        ],
        dtype=np.float64,
    )
    corr = compute_correlation_matrix(cov_svd_noise)
    assert corr[0, 0] == pytest.approx(1.0)
    assert corr[2, 2] == pytest.approx(1.0)
    assert corr[0, 2] == pytest.approx(-0.24 / 0.25)
    assert np.all(np.isnan(corr[1, :]))
    assert np.all(np.isnan(corr[:, 1]))

    # 2. Preserved unidentifiable 10-subject super-subject cohort: omega_cl collapses to sqrt(1e-3),
    # triggering zero Fisher row/col, pinv fallback, indefinite R_matrix warning, and NaN corr row/col.
    from tests.regression.test_meta_learning_regression import build_stage6_unidentifiable_super_subject_case

    model, df_sites = build_stage6_unidentifiable_super_subject_case()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model.fit_empirical_bayes(
            df_sites,
            ard_covariates=False,
            super_subject_groups={"SITE": "SITE_"},
            init_lambda=1.0,
            max_em_iters=3,
            log_to_mlflow=False,
            run_post_fit=True,
        )

    ci = model.fit_result_.ci
    R_mat = np.asarray(ci["r_matrix"], dtype=np.float64)
    # Row/col 2 (omega_cl) is identically zeroed at omega2_extreme_lower_clip = 1e-3
    np.testing.assert_allclose(R_mat[2, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(R_mat[:, 2], 0.0, atol=1e-12)

    corr_r = np.asarray(ci["corr_r"], dtype=np.float64)
    assert np.all(np.isnan(corr_r[2, :]))
    assert np.all(np.isnan(corr_r[:, 2]))
    assert np.isfinite(corr_r[0, 0]) and corr_r[0, 0] == pytest.approx(1.0)
    assert any("Falling back to pinv" in str(w.message) for w in rec)
    assert any("Observed Fisher Information matrix R_matrix is indefinite" in str(w.message) for w in rec)


def test_wp1c_fd_inner_solver_coupling_warning_and_ci_spec():
    """Verify check_fd_inner_solver_coupling and _resolve_sensitivity_order_spec CI FD guards."""
    # 1. Direct coupling check: loose InnerOptimizerConfig.gtol triggers violation warning
    loose_inner = InnerOptimizerConfig(gtol=5e-4)
    with pytest.warns(UserWarning, match="Inner-solver-to-FD coupling violation"):
        diag_loose = check_fd_inner_solver_coupling(loose_inner, fd_eps=1e-3, emit_warning=True)
    assert diag_loose["is_coupled"] is False
    assert diag_loose["eps_inner"] == pytest.approx(5e-4)
    assert diag_loose["min_safe_fd_eps"] == pytest.approx(5e-3)

    # 2. Direct coupling check: tight gtol overridden by larger post-convergence inner residual norm
    tight_inner = InnerOptimizerConfig(gtol=1e-13)
    with pytest.warns(UserWarning, match="Inner-solver-to-FD coupling violation"):
        diag_obs = check_fd_inner_solver_coupling(
            tight_inner, fd_eps=1e-5, observed_inner_grad_norm=3e-6, emit_warning=True
        )
    assert diag_obs["is_coupled"] is False
    assert diag_obs["eps_inner"] == pytest.approx(3e-6)
    assert diag_obs["min_safe_fd_eps"] == pytest.approx(3e-5)

    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        diag_ok = check_fd_inner_solver_coupling(
            tight_inner, fd_eps=2e-4, observed_inner_grad_norm=3e-6, emit_warning=True
        )
    assert diag_ok["is_coupled"] is True
    assert not any("Inner-solver-to-FD" in str(w.message) for w in rec_ok)

    # 3. _resolve_sensitivity_order_spec: ci_fd_eps overrides compositional_fd_eps and guards fd_exactJ
    model = CompartmentalModel(
        pk_model_class=[OneCompartmentBolus_CL],
        groupby_col="ID",
        time_col="TIME",
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["AMT"]],
        population_coeff=[
            PopulationCoefficient(
                "cl",
                optimization_init_val=2.0,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.2,
            ),
            PopulationCoefficient("vd", optimization_init_val=20.0),
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.1)],
        ivp_solver_config=IVPSolverConfig(atol=1e-13, rtol=1e-13),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-11),
        compositional_fd_eps=1e-5,
        exact_focei=True,
        verbose=False,
    )
    model.fit_result_ = SimpleNamespace(outer_hessian_bundle={"max_inner_grad_inf_norm": 3e-6})

    # Without ci_fd_eps, hybrid_ode_fd falls back to compositional_fd_eps=1e-5 < (2e-13)**(1/3)
    with warnings.catch_warnings(record=True) as rec_fallback:
        warnings.simplefilter("always")
        spec_fallback = model._resolve_sensitivity_order_spec(
            hessian_source="analytic",
            hessian_method="hybrid_ode_fd",
            context="asymptotic_ci",
            emit_warnings=True,
        )
    assert "fd_ode_tolerance_coupling_ci" in spec_fallback.warnings_emitted
    assert any("ODE-to-FD tolerance coupling violation for CI" in str(w.message) for w in rec_fallback)

    # Supplying ci_fd_eps=2e-4 clears the hybrid_ode_fd CI warning despite compositional_fd_eps=1e-5
    with warnings.catch_warnings(record=True) as rec_override:
        warnings.simplefilter("always")
        spec_override = model._resolve_sensitivity_order_spec(
            hessian_source="analytic",
            hessian_method="hybrid_ode_fd",
            context="asymptotic_ci",
            ci_fd_eps=2e-4,
            emit_warnings=True,
        )
    assert "fd_ode_tolerance_coupling_ci" not in spec_override.warnings_emitted
    assert not any("ODE-to-FD tolerance coupling violation for CI" in str(w.message) for w in rec_override)

    # Under fd_exactJ with random effects, small ci_fd_eps warns on both coupling floors while ci_fd_eps=2e-4 clears
    with warnings.catch_warnings(record=True) as rec_fd_bad:
        warnings.simplefilter("always")
        spec_fd_bad = model._resolve_sensitivity_order_spec(
            hessian_source="fd_exactJ",
            context="asymptotic_ci",
            ci_fd_eps=1e-5,
            emit_warnings=True,
        )
    bad_msgs = [str(w.message) for w in rec_fd_bad]
    assert any("Inner-solver-to-FD coupling violation for CI (fd_exactJ)" in m for m in bad_msgs)
    assert any("ODE-to-FD tolerance coupling violation for CI (fd_exactJ)" in m for m in bad_msgs)
    assert "fd_inner_solver_coupling_ci" in spec_fd_bad.warnings_emitted
    assert "fd_ode_tolerance_coupling_ci" in spec_fd_bad.warnings_emitted

    # Also verified under post_fit context
    spec_fd_post = model._resolve_sensitivity_order_spec(
        hessian_source="fd_exactJ",
        context="post_fit",
        ci_fd_eps=1e-5,
        emit_warnings=False,
    )
    assert "fd_inner_solver_coupling_ci" in spec_fd_post.warnings_emitted

    with warnings.catch_warnings(record=True) as rec_fd_good:
        warnings.simplefilter("always")
        spec_fd_good = model._resolve_sensitivity_order_spec(
            hessian_source="fd_exactJ",
            context="asymptotic_ci",
            ci_fd_eps=2e-4,
            emit_warnings=True,
        )
    assert "fd_inner_solver_coupling_ci" not in spec_fd_good.warnings_emitted
    assert not any("Inner-solver-to-FD coupling violation for CI" in str(w.message) for w in rec_fd_good)


def test_wp1c_fd_eps_forwarding_and_cache_key_validation(monkeypatch):
    """Verify fd_eps forwarding through non-analytic FD bundles, compute_asymptotic_ci cache, and post_fit."""
    import niceode.model_assesment as model_assesment_mod
    import niceode.utils as niceode_utils

    # 1. _build_non_analytic_hessian_bundle passes explicit step=float(fd_eps) to nd.Jacobian
    A = jnp.array([[4.0, 0.5], [0.5, 2.0]], dtype=jnp.float64)

    def _quad_obj(p: jnp.ndarray):
        p = jnp.asarray(p, dtype=jnp.float64)
        total = 0.5 * (p @ A @ p)
        per_subj = jnp.array([0.6 * total, 0.4 * total], dtype=jnp.float64)
        return total, {"per_subject_loss": {"loss_i": per_subj}}

    def _quad_val_grad(p: jnp.ndarray):
        p = jnp.asarray(p, dtype=jnp.float64)
        return 0.5 * (p @ A @ p), A @ p

    recorded_steps = []
    orig_jacobian = model_assesment_mod.nd.Jacobian

    def _spy_jacobian(fun, **kwargs):
        recorded_steps.append(kwargs.get("step", None))
        return orig_jacobian(fun, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(model_assesment_mod.nd, "Jacobian", _spy_jacobian)
        mp.setattr(
            model_assesment_mod,
            "_eval_exact_regularization_grad_and_hess",
            lambda **kwargs: (jnp.zeros(2, dtype=jnp.float64), jnp.zeros((2, 2), dtype=jnp.float64)),
        )

        bundle_explicit = _build_non_analytic_hessian_bundle(
            opt_params=jnp.array([0.3, -0.4], dtype=jnp.float64),
            hessian_source="fd_exactJ",
            unpacker_static_kwargs={},
            jax_objective_function_predict=_quad_obj,
            compiled_value_and_grad_fn=_quad_val_grad,
            fd_eps=2e-4,
        )
        bundle_default = _build_non_analytic_hessian_bundle(
            opt_params=jnp.array([0.3, -0.4], dtype=jnp.float64),
            hessian_source="fd_exactJ",
            unpacker_static_kwargs={},
            jax_objective_function_predict=_quad_obj,
            compiled_value_and_grad_fn=_quad_val_grad,
            fd_eps=None,
        )
    assert recorded_steps == [2e-4, None]
    np.testing.assert_allclose(bundle_explicit["H_unreg_beta"], np.asarray(A), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(bundle_default["H_unreg_beta"], np.asarray(A), rtol=1e-9, atol=1e-9)

    # 2. CompartmentalModel.compute_asymptotic_ci & post_fit forward fd_eps and key the cache on it
    df_bolus = pd.DataFrame(
        {
            "ID": [1, 1, 2, 2],
            "TIME": [0.0, 1.0, 0.0, 1.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [np.nan, 4.5, np.nan, 4.6],
        }
    )
    model = CompartmentalModel(
        pk_model_class=[OneCompartmentBolus_CL],
        groupby_col="ID",
        time_col="TIME",
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["AMT"]],
        population_coeff=[
            PopulationCoefficient("cl", optimization_init_val=2.0),
            PopulationCoefficient("vd", optimization_init_val=20.0),
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        ivp_solver_config=IVPSolverConfig(atol=1e-13, rtol=1e-13),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-11),
        compositional_fd_eps=1e-5,
        exact_focei=True,
        verbose=False,
    )
    model.fit2(df_bolus, perform_fit=False)
    n_p = len(model.unpacker_static_kwargs_["init_params_for_scaling"])
    model.fit_result_ = FitResult(
        fit_method="scipy-lbfgs",
        x=np.zeros(n_p, dtype=np.float64),
        state=None,
        b_i=np.zeros((2, 0), dtype=np.float64),
        fun=1.0,
        nit=1,
        success=True,
    )

    bundle_calls = []
    infer_calls = []
    ci_calls = []

    def _fake_non_analytic_bundle(**kwargs):
        bundle_calls.append(
            {
                "hessian_source": kwargs.get("hessian_source"),
                "fd_eps": kwargs.get("fd_eps"),
            }
        )
        return {
            "H_beta": np.eye(n_p, dtype=np.float64),
            "H_unreg_beta": np.eye(n_p, dtype=np.float64),
            "H_reg_beta": np.zeros((n_p, n_p), dtype=np.float64),
            "grad_i_beta": np.zeros((2, n_p), dtype=np.float64),
            "fd_eps_tag": kwargs.get("fd_eps"),
        }

    def _fake_infer_from_bundle(**kwargs):
        bundle = kwargs["hessian_bundle"]
        infer_calls.append(bundle)
        return {
            "hessian_bundle": bundle,
            "r_matrix": None,
            "r_matrix_natural": None,
            "s_matrix": None,
            "s_matrix_natural": None,
            "cov_r": None,
            "cov_r_natural": None,
            "cov_sandwich": None,
            "cov_sandwich_natural": None,
            "corr_r": None,
            "corr_r_natural": None,
            "corr_sandwich": None,
            "corr_sandwich_natural": None,
            "condition_number_r": None,
            "condition_number_r_natural": None,
            "collinearity_warning": False,
        }

    def _fake_get_robust_ci(*args, **kwargs):
        ci_calls.append(
            {
                "hessian_source": kwargs.get("hessian_source"),
                "fd_eps": kwargs.get("fd_eps"),
                "outer_hessian_bundle": kwargs.get("outer_hessian_bundle"),
            }
        )
        zeros = np.zeros(n_p, dtype=np.float64)
        ones = np.ones(n_p, dtype=np.float64)
        return (
            {
                "asymptotic_inference": None,
                "outer_hessian_bundle": {"dummy": True, "fd_eps_tag": kwargs.get("fd_eps")},
                "log_std_errors": ones,
                "log_lower_ci95%": zeros,
                "log_upper_ci95%": ones,
            },
            (0.05, "95%"),
        )

    monkeypatch.setattr(niceode_utils, "_build_non_analytic_hessian_bundle", _fake_non_analytic_bundle)
    monkeypatch.setattr(niceode_utils, "compute_asymptotic_inference_from_hessian_bundle", _fake_infer_from_bundle)
    monkeypatch.setattr(niceode_utils, "get_robust_ci_foce_jax", _fake_get_robust_ci)

    # fd_exactJ forwards fd_eps into _build_non_analytic_hessian_bundle and tags _hessian_config
    model.compute_asymptotic_ci(hessian_source="fd_exactJ", fd_eps=2e-4)
    assert len(bundle_calls) == 1
    assert bundle_calls[-1]["fd_eps"] == pytest.approx(2e-4)
    assert infer_calls[-1]["fd_eps_tag"] == pytest.approx(2e-4)
    assert model.fit_result_.outer_hessian_bundle["_hessian_config"]["fd_eps"] == pytest.approx(2e-4)

    # Analytic hybrid path forwards fd_eps=2e-4 into compute_outer_hessian (overriding compositional_fd_eps=1e-5)
    # and keys bundle cache reuse on fd_eps
    outer_hess_calls = []

    def _fake_compute_outer_hessian(**kwargs):
        outer_hess_calls.append(kwargs)
        eff_fd_eps = float(kwargs.get("fd_eps", model.compositional_fd_eps))
        return {
            "H_beta": np.eye(n_p, dtype=np.float64),
            "H_unreg_beta": np.eye(n_p, dtype=np.float64),
            "H_reg_beta": np.zeros((n_p, n_p), dtype=np.float64),
            "grad_i_beta": np.zeros((2, n_p), dtype=np.float64),
            "fd_eps_tag": eff_fd_eps,
            "_hessian_config": {
                "params": np.asarray(kwargs["params"], dtype=np.float64),
                "custom_b_i": False,
                "hessian_source": "analytic",
                "include_regularization": True,
                "use_gn_ift_in_hessian": False,
                "resolved_method": kwargs.get("hessian_method", "auto"),
                "omega_inv_mode": kwargs.get("omega_inv_mode", "exact"),
                "fd_eps": eff_fd_eps,
            },
        }

    monkeypatch.setattr(model, "compute_outer_hessian", _fake_compute_outer_hessian)
    model.compute_asymptotic_ci(
        hessian_source="analytic",
        hessian_method="hybrid_ode_fd",
        fd_eps=2e-4,
    )
    assert len(outer_hess_calls) == 1
    assert outer_hess_calls[-1]["fd_eps"] == pytest.approx(2e-4)
    assert model.fit_result_.outer_hessian_bundle["_hessian_config"]["fd_eps"] == pytest.approx(2e-4)

    # Matching fd_eps=2e-4 reuses the cached analytic outer_hessian_bundle
    model.compute_asymptotic_ci(
        hessian_source="analytic",
        hessian_method="hybrid_ode_fd",
        fd_eps=2e-4,
    )
    assert len(outer_hess_calls) == 1
    assert infer_calls[-1]["fd_eps_tag"] == pytest.approx(2e-4)

    # Different fd_eps=5e-4 invalidates the analytic cache and forwards fd_eps=5e-4
    model.compute_asymptotic_ci(
        hessian_source="analytic",
        hessian_method="hybrid_ode_fd",
        fd_eps=5e-4,
    )
    assert len(outer_hess_calls) == 2
    assert outer_hess_calls[-1]["fd_eps"] == pytest.approx(5e-4)
    assert model.fit_result_.outer_hessian_bundle["_hessian_config"]["fd_eps"] == pytest.approx(5e-4)

    # post_fit forwards fd_eps to get_robust_ci_foce_jax (non-analytic) and compute_outer_hessian (analytic)
    model.post_fit(
        hessian_source="fd_exactJ",
        fd_eps=3e-4,
        estimate_summary_stats=False,
        log_to_mlflow=False,
    )
    assert ci_calls[-1]["hessian_source"] == "fd_exactJ"
    assert ci_calls[-1]["fd_eps"] == pytest.approx(3e-4)
    model.post_fit(
        hessian_source="analytic",
        hessian_method="hybrid_ode_fd",
        fd_eps=2e-4,
        estimate_summary_stats=False,
        log_to_mlflow=False,
    )
    assert outer_hess_calls[-1]["fd_eps"] == pytest.approx(2e-4)
    assert ci_calls[-1]["hessian_source"] == "analytic"
    assert ci_calls[-1]["fd_eps"] == pytest.approx(2e-4)


def test_wp1c_phase_preset_defaults_emit_no_fd_coupling_warnings():
    """Verify WP-3preflight tolerance-coupled default fd_eps emits zero coupling warnings across all 7 phases."""
    df_bolus = pd.DataFrame(
        {
            "ID": [1, 1, 2, 2],
            "TIME": [0.0, 1.0, 0.0, 1.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [np.nan, 4.5, np.nan, 4.6],
        }
    )

    phases = (
        "exploratory",
        "standard",
        "asymptotic",
        "hypergradient",
        "ard",
        "meta-learning",
        "verification",
    )

    # 1. Preset bundle safe_fd_eps & tightened asymptotic preset checks
    asymp_preset = get_phase_presets("asymptotic")
    assert asymp_preset.ivp_config.atol == pytest.approx(1e-9)
    assert asymp_preset.ivp_config.rtol == pytest.approx(1e-9)
    assert asymp_preset.inner_optimizer_config.gtol == pytest.approx(1e-5)
    assert asymp_preset.safe_fd_eps == pytest.approx(
        resolve_safe_fd_eps(asymp_preset.ivp_config, include_inner=False)
    )

    # 2. All 7 phase presets with default compositional_fd_eps=None and ci_fd_eps=None
    for phase in phases:
        preset = get_phase_presets(phase)
        model = CompartmentalModel(
            pk_model_class=[OneCompartmentBolus_CL],
            groupby_col="ID",
            time_col="TIME",
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["AMT"]],
            population_coeff=[
                PopulationCoefficient(
                    "cl",
                    optimization_init_val=2.0,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.2,
                ),
                PopulationCoefficient("vd", optimization_init_val=20.0),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
            optimization_phase=phase,
            compositional_jet_mode="anchored_fd",
            exact_focei=True,
            verbose=False,
            log_to_mlflow=False,
        )
        assert model.compositional_fd_eps == pytest.approx(preset.safe_fd_eps)
        assert model._resolve_default_fd_eps(hessian_source="fd_exactJ") == pytest.approx(
            preset.safe_fd_eps_exactJ
        )

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            model.fit2(df_bolus, perform_fit=False, log_to_mlflow=False)
            for h_source, h_method in (
                ("analytic", "hybrid_tangent_fd"),
                ("analytic", "hybrid_ode_fd"),
                ("fd_exactJ", "auto"),
            ):
                spec = model._resolve_sensitivity_order_spec(
                    hessian_source=h_source,
                    hessian_method=h_method,
                    context="asymptotic_ci",
                    emit_warnings=True,
                )
                assert "fd_ode_tolerance_coupling" not in spec.warnings_emitted
                assert "fd_ode_tolerance_coupling_ci" not in spec.warnings_emitted
                assert "fd_inner_solver_coupling_ci" not in spec.warnings_emitted

        coupling_msgs = [
            str(w.message)
            for w in rec
            if "ODE-to-FD" in str(w.message) or "Inner-solver-to-FD" in str(w.message)
        ]
        assert not coupling_msgs, f"Unexpected FD coupling warnings in phase={phase}: {coupling_msgs}"

    # 3. Phase mutation via configure_optimization_phase dynamically refreshes compositional_fd_eps
    model.configure_optimization_phase("exploratory")
    assert model.compositional_fd_eps == pytest.approx(get_phase_presets("exploratory").safe_fd_eps)
    model.configure_optimization_phase("verification")
    assert model.compositional_fd_eps == pytest.approx(get_phase_presets("verification").safe_fd_eps)

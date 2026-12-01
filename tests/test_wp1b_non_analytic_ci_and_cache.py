"""WP-1B verification tests for stale outer-Hessian cache invalidation and non-analytic Stage 4 CI unification.

Covers:
1. Stale cache guard for ``b_i`` and ``omega2_inv`` in ``CompartmentalModel.compute_outer_hessian(params=...)``.
2. ``optimistix`` ``scale_params_by_grad=True`` preservation of non-unit ``scaling_factor``.
3. ``CompartmentalModel.compute_asymptotic_ci`` routing across all four ``hessian_source`` values
   (``'analytic'``, ``'fd_exactJ'``, ``'bfgs'``, ``'fisher_information'``), 2x NLL scaling parity, and
   explicit ``ValueError`` guard when ``bfgs_hess_inv`` is ``None``.
4. Exact regularization Hessian ``H_reg_beta`` across all six parameter blocks (including
   ``omega_iov`` and ``theta`` priors) and non-unit ``scaling_factor`` handling inside
   ``get_robust_ci_foce_jax`` (unified Stage 4 + legacy ``ci_method='fisher_information'``).
5. Student-t non-positive degrees-of-freedom clamping (``df = max(N - P, 1)``) with ``UserWarning``.
6. ``CompartmentalModel.post_fit`` Stage 4 attribute/column population for non-analytic sources
   alongside ``bfgs_hess_inv is None`` guard when ``ci_level is not None`` (and ``ci_level=None`` pass-through).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.stats import t as scipy_t

from niceode import (
    FitResult,
    compute_asymptotic_inference_from_hessian_bundle,
    get_robust_ci_foce_jax,
)
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ObjectiveFunctionColumn,
    OuterOptimizerConfig,
    PopulationCoefficient,
    ProportionalError,
)
from tests.regression.helpers import load_baseline, load_theoph_dataset
from tests.regression.test_theoph_multiode import _build_theoph_model as _build_theoph_12subj_model


def _make_converged_theoph_model(with_bfgs_inv: bool = False):
    """Build the 12-subject Theophylline model initialized at its converged optimum."""
    df_theoph = load_theoph_dataset()
    pb = load_baseline("theoph_exact_post_fit_default")
    model = _build_theoph_12subj_model(
        batch_id="wp1b_verification",
        model_name="theoph_exact_wp1b",
        exact_focei=True,
        log_to_mlflow=False,
    )
    model.fit2(df_theoph, perform_fit=False)
    init_scaling = np.asarray(model.unpacker_static_kwargs_["init_params_for_scaling"], dtype=np.float64)
    beta_unconstrained = np.array(
        [
            1.0245278572466971,   # cl
            0.3916267811410207,   # ka
            3.4656816087003146,   # vd
            -1.289366422914331,   # sigma_const
            -2.0107000330765605,  # sigma_prop
            -1.370119860346135,   # omega_cl
            -0.4699901802872328,  # omega_ka
            -2.0730493066891276,  # omega_vd
        ],
        dtype=np.float64,
    )
    x_opt = beta_unconstrained - init_scaling

    model.fit_result_ = FitResult(
        fit_method="jaxopt-scipy",
        x=x_opt,
        state=None,
        b_i=np.array(pb["b_i"], dtype=np.float64),
        fun=pb["fun"],
        nit=pb["nit"],
        success=True,
    )
    if with_bfgs_inv:
        bundle = model.compute_outer_hessian(params=x_opt, return_bundle=True)
        model.fit_result_.bfgs_hess_inv = np.linalg.inv(np.asarray(bundle["H_beta"], dtype=np.float64))
    return model, x_opt, np.array(pb["b_i"], dtype=np.float64), df_theoph


def test_compute_outer_hessian_stale_cache_invalidation():
    """Verify compute_outer_hessian rejects fit_result_.b_i and aux['omega2_inv'] when params != fit_result_.x."""
    model_cached, x_opt, b_i_opt, _ = _make_converged_theoph_model()
    model_clean, _, _, _ = _make_converged_theoph_model()

    # Poison fit_result_ caches on model_cached while keeping fit_result_.x == x_opt
    model_cached.fit_result_.b_i = b_i_opt + 3.5
    n_etas = b_i_opt.shape[1]
    model_cached.fit_result_.aux = {"omega2_inv": 999.0 * np.eye(n_etas, dtype=np.float64)}

    # Control model has no cached b_i or aux['omega2_inv']
    model_clean.fit_result_.b_i = None
    model_clean.fit_result_.aux = None

    alt_params = x_opt + 0.05
    b_cached_alt = model_cached.compute_outer_hessian(
        params=alt_params,
        estimate_b_i=False,
        return_bundle=True,
    )
    b_clean_alt = model_clean.compute_outer_hessian(
        params=alt_params,
        estimate_b_i=False,
        return_bundle=True,
    )
    np.testing.assert_allclose(b_cached_alt["H_beta"], b_clean_alt["H_beta"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(b_cached_alt["grad_i_beta"], b_clean_alt["grad_i_beta"], rtol=1e-10, atol=1e-10)


def test_optimistix_scale_params_by_grad_preserves_base_scaling():
    """Verify fit2() with optimistix + scale_params_by_grad=True honors non-unit base scaling_factor."""
    df_theoph = load_theoph_dataset()
    df_small = df_theoph[df_theoph["ID"].isin(df_theoph["ID"].unique()[:3])].copy()

    def _run_short_optx(base_scaling: float):
        model = _build_theoph_12subj_model(
            batch_id=f"wp1b_optx_scale_{base_scaling}",
            model_name="theoph_optx_scale",
            exact_focei=False,
            log_to_mlflow=False,
        )
        model.outer_optimizer = "optimistix-bfgs"
        model.outer_optimizer_config = OuterOptimizerConfig(
            method="optimistix-bfgs",
            maxiter=200,
        )
        model.optimistix_options = {"scale_params_by_grad": True, "max_steps": 200, "rtol": 1e-4, "atol": 1e-4}

        orig_builder = model._build_unpacker_static_kwargs

        def _builder_with_scale(*args, **kwargs):
            kwargs["scaling_factor"] = base_scaling
            return orig_builder(*args, **kwargs)

        model._build_unpacker_static_kwargs = _builder_with_scale  # type: ignore[method-assign]
        model.fit2(
            df_small,
            post_fit=False,
            log_to_mlflow=False,
        )
        assert model.fit_result_.fit_method == "optimistix"
        assert model.fit_result_.bfgs_hess_inv is None
        init_s = np.asarray(model.unpacker_static_kwargs_["init_params_for_scaling"], dtype=np.float64)
        log_params = np.asarray(model.fit_result_.x, dtype=np.float64) * base_scaling + init_s
        obj_val, _ = model.evaluate_objective(return_aux=True, use_cached_aux=False)
        return log_params, float(obj_val), float(model.fit_result_.fun)

    log_p_1, eval_1, fun_1 = _run_short_optx(1.0)
    log_p_2, eval_2, fun_2 = _run_short_optx(2.0)

    # Objective evaluated at stored fit_result_.x in base_scaling coords must match optimization final fun
    np.testing.assert_allclose(eval_1, fun_1, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(eval_2, fun_2, rtol=1e-7, atol=1e-7)
    # Both base_scaling runs must converge to the same objective and identified fixed-effect estimates
    np.testing.assert_allclose(fun_2, fun_1, rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(log_p_2[:3], log_p_1[:3], rtol=5e-2, atol=5e-2)


def test_compute_asymptotic_ci_all_hessian_sources_and_bfgs_guard():
    """Verify compute_asymptotic_ci supports analytic, bfgs, fd_exactJ, and fisher_information."""
    model, x_opt, _, _ = _make_converged_theoph_model(with_bfgs_inv=False)

    # 1. BFGS without stored bfgs_hess_inv must raise ValueError instead of silent fallback
    with pytest.raises(ValueError, match="bfgs_inv_hess"):
        model.compute_asymptotic_ci(params=x_opt, hessian_source="bfgs")

    # 2. Analytic reference
    asymp_analytic = model.compute_asymptotic_ci(
        params=x_opt,
        hessian_source="analytic",
        robust=True,
        ci_distribution="z",
    )

    # 3. BFGS routed through unified Stage 4 pipeline matches exact 2x NLL scaling (cov_r = 2 * bfgs_inv)
    bundle_a = model.compute_outer_hessian(params=x_opt, return_bundle=True)
    model.fit_result_.bfgs_hess_inv = np.linalg.inv(np.asarray(bundle_a["H_beta"], dtype=np.float64))
    asymp_bfgs = model.compute_asymptotic_ci(
        params=x_opt,
        hessian_source="bfgs",
        robust=True,
        ci_distribution="z",
    )
    np.testing.assert_allclose(asymp_bfgs["r_matrix"], asymp_analytic["r_matrix"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(asymp_bfgs["cov_r"], 2.0 * model.fit_result_.bfgs_hess_inv, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        asymp_bfgs["std_errors_natural"], asymp_analytic["std_errors_natural"], rtol=1e-3, atol=1e-4
    )

    # Confirm analytic cache is not polluted when switching back to analytic
    asymp_analytic_2 = model.compute_asymptotic_ci(
        params=x_opt,
        hessian_source="analytic",
        robust=True,
        ci_distribution="z",
    )
    np.testing.assert_allclose(asymp_analytic_2["r_matrix"], asymp_analytic["r_matrix"], rtol=1e-12, atol=1e-12)

    # 4. fd_exactJ routed through Stage 4 produces valid R = 0.5 * H_beta, exact S, and natural CIs
    asymp_analytic_fresh = model.compute_asymptotic_ci(
        params=x_opt,
        estimate_b_i=True,
        hessian_source="analytic",
        robust=True,
        ci_distribution="z",
    )
    asymp_fd = model.compute_asymptotic_ci(
        params=x_opt,
        hessian_source="fd_exactJ",
        robust=True,
        ci_distribution="z",
    )
    fd_bundle = model.fit_result_.outer_hessian_bundle
    assert fd_bundle is not None and fd_bundle.get("hessian_source") == "fd_exactJ"
    np.testing.assert_allclose(asymp_fd["s_matrix"], asymp_analytic_fresh["s_matrix"], rtol=2e-2, atol=0.1)
    np.testing.assert_allclose(asymp_fd["r_matrix"], 0.5 * fd_bundle["H_beta"], rtol=1e-10, atol=1e-10)
    assert "summary_df" in asymp_fd
    assert np.all(np.isfinite(asymp_fd["std_errors_natural"]))

    # 5. Modern fisher_information uses Empirical Fisher R == S on exact NLL scale
    asymp_fi = model.compute_asymptotic_ci(
        params=x_opt,
        hessian_source="fisher_information",
        robust=False,
        ci_distribution="z",
    )
    np.testing.assert_allclose(asymp_fi["r_matrix"], asymp_fi["s_matrix"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(asymp_fi["s_matrix"], asymp_fd["s_matrix"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(asymp_fi["s_matrix"], asymp_analytic_fresh["s_matrix"], rtol=2e-2, atol=0.1)
    np.testing.assert_allclose(asymp_fi["cov_r"], asymp_fi["cov_sandwich"], rtol=1e-4, atol=1e-4)


def test_non_analytic_full_prior_regularization_blocks_and_scaling_factor():
    """Verify exact H_reg_beta covers all 6 parameter blocks (incl. omega_iov and theta) and scaling_factor != 1."""
    df_theoph = load_theoph_dataset()
    df_2subj = df_theoph[df_theoph["ID"].isin(df_theoph["ID"].unique()[:2])].copy()
    df_2subj["OCC"] = np.where(df_2subj["TIME"] < 6.0, 1, 2)

    model = CompartmentalModel(
        model_name="wp1b_six_block_reg_test",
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
                occasion_level_intercept=True,
                occasion_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        dep_vars={
            "cl": [
                ObjectiveFunctionColumn(
                    coeff_name="cl",
                    column_name="WT",
                    model_method="allometric",
                    allometric_norm_value=70.0,
                    optimization_init_val=0.75,
                )
            ]
        },
        groupby_col="ID",
        time_col="TIME",
        occasion_col="OCC",
        log_to_mlflow=False,
    )
    model.fit2(df_2subj, perform_fit=False)

    base_unpacker = model.unpacker_static_kwargs_
    p_idx = base_unpacker["params_idx"]
    opt_idx = np.asarray(base_unpacker["opt_params_combined_params_idx"], dtype=np.int32)
    P = len(opt_idx)
    # Expect all 6 parameter classes present: pop(cl), sigma_add, sigma_prop, omega_iiv, omega_iov, theta
    assert P == 6

    weights = {
        "pop": 2.0,
        "sigma_add": 1.2,
        "sigma_prop": 1.8,
        "omega_iiv": 2.5,
        "omega_iov": 3.0,
        "theta": 1.5,
    }
    centers = {
        "pop": 0.9,
        "sigma_add": -0.4,
        "sigma_prop": -1.1,
        "omega_iiv": -0.7,
        "omega_iov": -0.9,
        "theta": 0.2,
    }

    def reg_fn(
        total_loss,
        log_pop_coeff=None,
        omega2=None,
        sigma2_add=None,
        sigma_prop=None,
        theta=None,
        **kwargs,
    ):
        log_sa = 0.5 * jnp.log(jnp.maximum(sigma2_add[0], 1e-30))
        log_sp = jnp.log(jnp.maximum(sigma_prop[0], 1e-30))
        log_om_iiv = 0.5 * jnp.log(jnp.maximum(omega2[0, 0], 1e-30))
        log_om_iov = 0.5 * jnp.log(jnp.maximum(omega2[1, 1], 1e-30))
        reg_val = (
            weights["pop"] * (log_pop_coeff[0] - centers["pop"]) ** 2
            + weights["sigma_add"] * (log_sa - centers["sigma_add"]) ** 2
            + weights["sigma_prop"] * (log_sp - centers["sigma_prop"]) ** 2
            + weights["omega_iiv"] * (log_om_iiv - centers["omega_iiv"]) ** 2
            + weights["omega_iov"] * (log_om_iov - centers["omega_iov"]) ** 2
            + weights["theta"] * (theta[0] - centers["theta"]) ** 2
        )
        return total_loss + reg_val, (reg_val, jnp.zeros(base_unpacker["total_n_params"], dtype=jnp.float64))

    loss_static = dict(model.loss_static_kwargs_)
    loss_static["objective_regularization_func"] = reg_fn

    log_delta_star = np.array([0.15, -0.1, 0.08, -0.05, 0.12, -0.2], dtype=np.float64)
    offsets = np.linspace(-0.3, 0.3, 10)[:, None] * np.ones((1, P))

    from niceode.jax_utils import _eval_regularization_penalty_beta

    def _make_fns(scale: float):
        unpacker = dict(base_unpacker)
        unpacker["scaling_factor"] = scale

        def _obj_predict(beta):
            log_d = jnp.asarray(beta, dtype=jnp.float64) * scale
            diff = log_d[None, :] - jnp.asarray(log_delta_star)[None, :] - jnp.asarray(offsets)
            loss_i = 0.5 * jnp.sum(diff ** 2, axis=1) + 1.0
            reg_val = _eval_regularization_penalty_beta(beta, unpacker, loss_static)
            total_loss = jnp.sum(loss_i) + reg_val
            return total_loss, {
                "per_subject_loss": {"loss_i": loss_i},
                "regularization_bundle": (reg_val, jnp.zeros(base_unpacker["total_n_params"], dtype=jnp.float64)),
            }

        def _val_and_grad(beta):
            return jax.value_and_grad(lambda b: _obj_predict(b)[0])(beta)

        return unpacker, _obj_predict, _val_and_grad

    up1, obj1, vg1 = _make_fns(1.0)
    up2, obj2, vg2 = _make_fns(2.5)
    beta1 = log_delta_star + 0.05
    beta2 = beta1 / 2.5

    res1 = OptimizeResult(x=beta1)
    res2 = OptimizeResult(x=beta2)
    ci1, _ = get_robust_ci_foce_jax(
        res1, up1, vg1, obj1, bfgs_inv_hess=np.eye(P), n_subjects=10,
        ci_dist="z", hessian_source="fd_exactJ", robust=False, loss_static_kwargs=loss_static,
    )
    ci2, _ = get_robust_ci_foce_jax(
        res2, up2, vg2, obj2, bfgs_inv_hess=np.eye(P), n_subjects=10,
        ci_dist="z", hessian_source="fd_exactJ", robust=False, loss_static_kwargs=loss_static,
    )

    # Natural params, natural SEs, log SEs, and opt SEs invariant across scaling_factor=1.0 vs 2.5
    np.testing.assert_allclose(ci1["natural_params"], ci2["natural_params"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ci1["natural_std_errors"], ci2["natural_std_errors"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ci1["log_std_errors"], ci2["log_std_errors"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ci1["opt_std_errors"], ci2["opt_std_errors"], rtol=1e-6, atol=1e-6)

    # Confirm exact 2 * weight curvature on every parameter block mapped via params_idx
    block_by_full_idx = {
        int(np.asarray(p_idx.pop).ravel()[0]): weights["pop"],
        int(np.asarray(p_idx.sigma_add).ravel()[0]): weights["sigma_add"],
        int(np.asarray(p_idx.sigma_prop).ravel()[0]): weights["sigma_prop"],
        int(np.asarray(p_idx.omega).ravel()[0]): weights["omega_iiv"],
        int(np.asarray(p_idx.omega_iov).ravel()[0]): weights["omega_iov"],
        int(np.asarray(p_idx.theta).ravel()[0]): weights["theta"],
    }
    expected_H_reg_diag = np.array([2.0 * block_by_full_idx[int(k)] for k in opt_idx], dtype=np.float64)
    H_reg_bundle_1 = ci1["outer_hessian_bundle"]["H_reg_beta"]
    H_reg_bundle_2 = ci2["outer_hessian_bundle"]["H_reg_beta"]
    np.testing.assert_allclose(np.diag(H_reg_bundle_1), expected_H_reg_diag, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.diag(H_reg_bundle_2), (2.5 ** 2) * expected_H_reg_diag, rtol=1e-8, atol=1e-8)

    # Confirm legacy ci_method='fisher_information' also respects H_reg_beta on omega_iov/theta and scaling_factor
    leg1, _ = get_robust_ci_foce_jax(
        res1, up1, vg1, obj1, bfgs_inv_hess=np.eye(P), n_subjects=10,
        ci_dist="z", ci_method="fisher_information", loss_static_kwargs=loss_static,
    )
    leg2, _ = get_robust_ci_foce_jax(
        res2, up2, vg2, obj2, bfgs_inv_hess=np.eye(P), n_subjects=10,
        ci_dist="z", ci_method="fisher_information", loss_static_kwargs=loss_static,
    )
    np.testing.assert_allclose(leg1["log_std_errors"], leg2["log_std_errors"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(leg1["log_params"], leg2["log_params"], rtol=1e-8, atol=1e-8)


def test_student_t_nonpositive_df_clamped_with_warning():
    """Verify df = max(N - P, 1) guard and UserWarning when n_subjects <= n_params."""
    model, x_opt, _, _ = _make_converged_theoph_model()
    bundle = model.compute_outer_hessian(params=x_opt, return_bundle=True)
    n_params = len(x_opt)
    assert n_params >= 3

    # 1. Direct Stage 4 bundle call with n_subjects == n_params (raw df = 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asymp = compute_asymptotic_inference_from_hessian_bundle(
            hessian_bundle=bundle,
            opt_params=x_opt,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            n_subjects=n_params,
            ci_level=0.95,
            ci_dist="t",
        )
    assert any("clamping df=1" in str(w.message) for w in caught)
    crit_df1 = float(scipy_t.ppf(0.975, df=1))
    np.testing.assert_allclose(
        asymp["natural_wald_upper_ci"] - asymp["natural_params"],
        crit_df1 * asymp["std_errors_natural"],
        rtol=1e-10,
        atol=1e-10,
    )

    # 2. Legacy ci_method='fisher_information' with n_subjects < n_params (raw df = -3)
    with warnings.catch_warnings(record=True) as caught_leg:
        warnings.simplefilter("always")
        ci_leg, _ = get_robust_ci_foce_jax(
            scipy_result=model.fit_result_,
            unpacker_static_kwargs=model.unpacker_static_kwargs_,
            compiled_value_and_grad_fn=model._jax_obj_and_grad_,
            jax_objective_function_predict=model._jax_objective_function_,
            bfgs_inv_hess=np.eye(n_params),
            n_subjects=n_params - 3,
            ci_dist="t",
            ci_method="fisher_information",
            loss_static_kwargs=model.loss_static_kwargs_,
        )
    assert any("clamping df=1" in str(w.message) for w in caught_leg)
    assert np.all(np.isfinite(ci_leg["opt_lower_ci95"]))
    np.testing.assert_allclose(
        ci_leg["log_upper_ci95"] - ci_leg["log_params"],
        crit_df1 * ci_leg["log_std_errors"],
        rtol=1e-10,
        atol=1e-10,
    )


def test_post_fit_non_analytic_stage4_columns_and_bfgs_guard():
    """Verify post_fit populates Stage 4 columns for non-analytic sources and guards missing bfgs_hess_inv."""
    model, _, _, _ = _make_converged_theoph_model(with_bfgs_inv=False)

    # ci_level is None + bfgs must NOT crash (preserves MLflow logging spec workflow on trust-constr/optimistix)
    model.post_fit(ci_level=None, ci_method="bfgs", log_to_mlflow=False)
    assert model.fit_result_ci_ is None

    # ci_level=0.95 + bfgs without bfgs_hess_inv must raise ValueError
    with pytest.raises(ValueError, match="bfgs_hess_inv"):
        model.post_fit(ci_level=0.95, hessian_source="bfgs", log_to_mlflow=False)

    # Non-analytic Stage 4 source via post_fit(hessian_source='fisher_information', ci_method=None)
    model.post_fit(
        hessian_source="fisher_information",
        robust=False,
        ci_distribution="z",
        log_to_mlflow=False,
    )
    summary_df = model.fit_result_.param_summary
    for col in [
        "natural_param_val",
        "natural_param_se",
        "natural_param_rse",
        "natural_wald_lower_ci95",
        "natural_wald_upper_ci95",
        "transformed_lower_ci95",
        "transformed_upper_ci95",
    ]:
        assert col in summary_df.columns
    assert model.fit_result_.r_matrix is not None
    assert model.fit_result_.cov_r is not None
    assert model.fit_result_.asymptotic_inference is not None


def test_bfgs_empty_sk_and_unconverged_fit_warnings():
    """Verify BFGS Hessian extraction warns on empty LbfgsInvHessProduct pairs and unconverged fits."""
    from jaxopt._src.scipy_wrappers import LbfgsInvHessProductPyTree

    model, x_opt, _, _ = _make_converged_theoph_model(with_bfgs_inv=False)
    n_p = len(x_opt)
    model.fit_result_.bfgs_hess_inv = LbfgsInvHessProductPyTree(
        jnp.zeros((0, n_p), dtype=jnp.float64),
        jnp.zeros((0, n_p), dtype=jnp.float64),
    )
    model.fit_result_.success = False

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ci = model.compute_asymptotic_ci(params=x_opt, hessian_source="bfgs", ci_distribution="t")

    msgs = [str(w.message) for w in rec]
    assert any("zero stored curvature pairs" in m for m in msgs), f"Missing empty-sk warning in {msgs}"
    assert any("fit_result.success=False" in m for m in msgs), f"Missing unconverged-fit warning in {msgs}"
    np.testing.assert_allclose(np.asarray(ci["r_matrix"]), 0.5 * np.eye(n_p), atol=1e-12)


def test_inner_optimizer_rtol_atol_and_maxiter_passthrough():
    """Verify InnerOptimizerConfig(rtol=..., atol=..., maxiter=...) passes through to optx.LBFGS."""
    from niceode.tolerances import IVPSolverConfig, InnerOptimizerConfig

    df_theoph = load_theoph_dataset()
    pb = load_baseline("theoph_exact_stage4_ci_default")
    x_opt = np.array(pb["opt_x"], dtype=np.float64)

    cfg = InnerOptimizerConfig(gtol=5e-4, rtol=1e-6, atol=1e-7, maxiter=210)
    assert cfg.resolved_rtol == pytest.approx(1e-6)
    assert cfg.resolved_atol == pytest.approx(1e-7)

    model = _build_theoph_12subj_model(
        batch_id="wp1b_inner_rtol_atol",
        exact_focei=True,
        inner_optimizer_config=cfg,
        ivp_solver_config=IVPSolverConfig(atol=1e-9, rtol=1e-9),
        log_to_mlflow=False,
    )
    model.fit2(df_theoph, perform_fit=False, log_to_mlflow=False)
    assert model.loss_static_kwargs_["optimizer_inner_tol"] == pytest.approx(5e-4)
    assert model.loss_static_kwargs_["optimizer_inner_rtol"] == pytest.approx(1e-6)
    assert model.loss_static_kwargs_["optimizer_inner_atol"] == pytest.approx(1e-7)
    assert model.loss_static_kwargs_["inner_optimizer_maxiter"] == 210

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bundle = model.compute_outer_hessian(params=x_opt, estimate_b_i=True, return_bundle=True)
    assert bundle["max_inner_grad_inf_norm"] < 1e-3, (
        f"Tight (rtol, atol) should drive inner MAP gradient below 1e-3, got {bundle['max_inner_grad_inf_norm']:.3e}"
    )
    assert not any("inner MAP gradient infinity norm" in str(w.message) for w in rec)


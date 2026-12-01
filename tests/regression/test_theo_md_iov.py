from __future__ import annotations

import diffrax
import numpy as np
import pytest
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    TrueLaplaceLoss,
)
from niceode.tolerances import IVPSolverConfig, InnerOptimizerConfig
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ObjectiveFunctionColumn,
    PopulationCoefficient,
    ProportionalError,
)
from tests.regression.helpers import (
    assert_fit_matches_baseline,
    assert_post_fit_matches_baseline,
    assert_stage4_ci_matches_baseline,
    build_interior_iov_occ_cov_dataset,
    load_baseline,
    load_theo_md_dataset,
)


def _build_theo_md_iov_model(
    batch_id: str = "regression_tests_theo_md_iov",
    jax_loss=None,
    **kwargs,
) -> CompartmentalModel:
    if jax_loss is None:
        if kwargs.get("true_laplace", False):
            jax_loss = TrueLaplaceLoss
        elif kwargs.get("exact_focei", False):
            jax_loss = FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT
        else:
            jax_loss = FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER
    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.2,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
    ]

    init_kwargs = dict(
        model_name="theo_md_iov_onecmpt",
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="dosing_occasion__OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.1),
        batch_id=batch_id,
        jax_loss=jax_loss,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )
    init_kwargs.update(kwargs)
    return CompartmentalModel(**init_kwargs)


@pytest.mark.quick
@pytest.mark.mlflow_name("regression_tests_theo_md_iov")
def test_theo_md_iov_focei_default(isolated_mlflow):
    """Theophylline Multi-Dose with IOV (theo_md_iov) 7-occasion FOCEi fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_iov_default")
    post_fit_baseline = load_baseline("theo_md_iov_post_fit_default")

    model = _build_theo_md_iov_model(
        batch_id="regression_tests_theo_md_iov",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )

    assert_fit_matches_baseline(fitted_model, fit_baseline, mlflow_tracking_uri=isolated_mlflow)
    assert_post_fit_matches_baseline(fitted_model, post_fit_baseline)


@pytest.mark.extended
@pytest.mark.mlflow_name("regression_tests_theo_md_iov_exact")
def test_theo_md_iov_focei_exact_default(isolated_mlflow):
    """Theophylline Multi-Dose with IOV (theo_md_iov) 7-occasion Exact FOCEi fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_iov_exact_default")
    post_fit_baseline = load_baseline("theo_md_iov_exact_post_fit_default")

    model = _build_theo_md_iov_model(
        batch_id="regression_tests_theo_md_iov_exact",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
    )
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )

    assert_fit_matches_baseline(fitted_model, fit_baseline, mlflow_tracking_uri=isolated_mlflow)
    assert_post_fit_matches_baseline(fitted_model, post_fit_baseline)


@pytest.mark.extended
@pytest.mark.mlflow_name("regression_tests_theo_md_iov_true_laplace")
def test_theo_md_iov_true_laplace_default(isolated_mlflow):
    """Theophylline Multi-Dose with IOV (theo_md_iov) 7-occasion True Laplace fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_iov_true_laplace_default")
    post_fit_baseline = load_baseline("theo_md_iov_true_laplace_post_fit_default")

    model = _build_theo_md_iov_model(
        batch_id="regression_tests_theo_md_iov_true_laplace",
        jax_loss=TrueLaplaceLoss,
        true_laplace=True,
    )
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )

    assert_fit_matches_baseline(fitted_model, fit_baseline, mlflow_tracking_uri=isolated_mlflow)
    assert_post_fit_matches_baseline(fitted_model, post_fit_baseline)


def _build_synthetic_theolike_iov_occ_cov_model(
    batch_id: str = "regression_tests_synthetic_theolike_iov_occ_cov",
    compositional_jet_mode: str = "analytic",
    compositional_fd_eps: float = 5e-4,
    **kwargs,
) -> CompartmentalModel:
    """Build 12-subject multi-occasion interior IOV + occasion-varying WT 1-compartment model."""
    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
    ]
    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn(
                coeff_name="cl",
                column_name="WT",
                model_method="linear",
                optimization_init_val=0.2,
            )
        ]
    }
    ivp_cfg = IVPSolverConfig(
        rtol=1e-11,
        atol=1e-12,
        rtol_sens=1e-11,
        atol_sens=1e-12,
        ode_stepsize_controller=diffrax.PIDController(rtol=1e-11, atol=1e-12),
        augdyn_ode_stepsize_controller=diffrax.PIDController(rtol=1e-11, atol=1e-12),
    )
    init_kwargs = dict(
        model_name="synthetic_theolike_iov_occ_cov_onecmpt",
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        dep_vars=dep_vars,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        ivp_solver_config=ivp_cfg,
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-8, maxiter=200),
        reset_state_on_occasion=False,
        compositional_jet_mode=compositional_jet_mode,
        compositional_fd_eps=compositional_fd_eps,
        batch_id=batch_id,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )
    init_kwargs.update(kwargs)
    return CompartmentalModel(**init_kwargs)


@pytest.mark.extended
@pytest.mark.mlflow_name("regression_tests_synthetic_theolike_iov_occ_cov_analytic")
def test_synthetic_theolike_iov_occ_cov_analytic(isolated_mlflow):
    """Synthetic N=12 theophylline-like IOV + occasion-varying WT covariate fit + Stage 4/5 analytic CIs."""
    df = build_interior_iov_occ_cov_dataset(12)
    fit_baseline = load_baseline("synthetic_theolike_iov_occ_cov_analytic_default")
    post_fit_baseline = load_baseline("synthetic_theolike_iov_occ_cov_analytic_post_fit_default")
    ci_baseline = load_baseline("synthetic_theolike_iov_occ_cov_analytic_stage4_ci_default")

    model = _build_synthetic_theolike_iov_occ_cov_model(
        batch_id="regression_tests_synthetic_theolike_iov_occ_cov_analytic",
        compositional_jet_mode="analytic",
    )
    fitted_model = model.fit2(
        df,
        hessian_source="analytic",
        hessian_method="auto",
        ci_distribution="t",
        robust=True,
        ci_type="both",
        debug_fit=False,
        post_fit=True,
    )

    assert_fit_matches_baseline(fitted_model, fit_baseline, mlflow_tracking_uri=isolated_mlflow)
    assert_post_fit_matches_baseline(fitted_model, post_fit_baseline)
    assert_stage4_ci_matches_baseline(fitted_model.fit_result_ci_, ci_baseline, require_pd=True)


@pytest.mark.extended
@pytest.mark.mlflow_name("regression_tests_synthetic_theolike_iov_occ_cov_anchored_fd")
def test_synthetic_theolike_iov_occ_cov_anchored_fd(isolated_mlflow):
    """Synthetic N=12 theophylline-like IOV + occasion-varying WT fit under anchored_fd must match analytic optimum & Stage 4/5 CIs."""
    df = build_interior_iov_occ_cov_dataset(12)
    fit_baseline = load_baseline("synthetic_theolike_iov_occ_cov_analytic_default")
    ci_baseline = load_baseline("synthetic_theolike_iov_occ_cov_analytic_stage4_ci_default")

    model = _build_synthetic_theolike_iov_occ_cov_model(
        batch_id="regression_tests_synthetic_theolike_iov_occ_cov_anchored_fd",
        compositional_jet_mode="anchored_fd",
    )
    fitted_model = model.fit2(
        df,
        hessian_source="analytic",
        hessian_method="auto",
        ci_distribution="t",
        robust=True,
        ci_type="both",
        debug_fit=False,
        post_fit=True,
    )

    fr = fitted_model.fit_result_
    assert fr.success
    assert model.sensitivity_order_spec_.optimization_spec.jet_eval_mode == "anchored_fd"
    assert model.sensitivity_order_spec_.ci_spec.ci_solver_jet_mode == "analytic"
    np.testing.assert_allclose(float(fr.fun), float(fit_baseline["final"]["objective"]), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(float(fr.neg2ll), float(fit_baseline["final"]["neg2_loglikelihood"]), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(fr.x, dtype=np.float64), np.asarray(ci_baseline["opt_x"], dtype=np.float64), rtol=2e-3, atol=2e-3)
    assert_stage4_ci_matches_baseline(
        fitted_model.fit_result_ci_,
        ci_baseline,
        matrix_rtol=5e-3,
        matrix_atol=5e-3,
        scalar_rtol=5e-3,
        scalar_atol=5e-3,
        require_pd=True,
    )

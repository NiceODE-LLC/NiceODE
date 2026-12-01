from __future__ import annotations

import pytest
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    TrueLaplaceLoss,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    PopulationCoefficient,
    ProportionalError,
)
from tests.regression.helpers import (
    assert_fit_matches_baseline,
    assert_post_fit_matches_baseline,
    load_baseline,
    load_theo_md_dataset,
)


def _build_theo_md_model(
    batch_id: str = "regression_tests_theo_md",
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
        PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
        PopulationCoefficient("vd", optimization_init_val=32.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
    ]

    init_kwargs = dict(
        model_name="theo_md_onecmpt",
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
@pytest.mark.mlflow_name("regression_tests_theo_md")
def test_theo_md_focei_default(isolated_mlflow):
    """Theophylline Multi-Dose (theo_md) 7-occasion FOCEi fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_default")
    post_fit_baseline = load_baseline("theo_md_post_fit_default")

    model = _build_theo_md_model(
        batch_id="regression_tests_theo_md",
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
@pytest.mark.mlflow_name("regression_tests_theo_md_exact")
def test_theo_md_focei_exact_default(isolated_mlflow):
    """Theophylline Multi-Dose (theo_md) 7-occasion Exact FOCEi fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_exact_default")
    post_fit_baseline = load_baseline("theo_md_exact_post_fit_default")

    model = _build_theo_md_model(
        batch_id="regression_tests_theo_md_exact",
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
@pytest.mark.mlflow_name("regression_tests_theo_md_true_laplace")
def test_theo_md_true_laplace_default(isolated_mlflow):
    """Theophylline Multi-Dose (theo_md) 7-occasion True Laplace fit and post-fit regression test."""
    df = load_theo_md_dataset()
    fit_baseline = load_baseline("theo_md_true_laplace_default")
    post_fit_baseline = load_baseline("theo_md_true_laplace_post_fit_default")

    model = _build_theo_md_model(
        batch_id="regression_tests_theo_md_true_laplace",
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

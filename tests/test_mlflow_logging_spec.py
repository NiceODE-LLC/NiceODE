from __future__ import annotations

import ast
from typing import Any
import mlflow
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import OneCompartmentAbsorption
from niceode.experimental.regularization import nimo_objective_regularization_func
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
    objective_l2_passthrough,
)
from niceode.mlflow_utils import (
    CustomMLflowLogger,
    LoggingInstruction,
    PostFitLoggingContext,
    StepLoggingContext,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    PopulationCoefficient,
    ProportionalError,
)
from tests.regression.helpers import load_theoph_dataset


def _build_test_theoph_model(
    batch_id: str = "test_spec_batch",
    jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    regularization_func=None,
    custom_mlflow_loggers=None,
    dep_vars=None,
) -> CompartmentalModel:
    ode_t0_cols = [
        ["IC_0", "AMT"],
        ["IC_0", "AMT"],
    ]
    return CompartmentalModel(
        model_name="test_theoph_model",
        ode_t0_cols=ode_t0_cols,
        conc_at_time_col="DV",
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        solve_ode_at_time_col=None,
        population_coeff=[
            PopulationCoefficient(
                "ka",
                optimization_init_val=1.6,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.6,
            ),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.3,
            ),
            PopulationCoefficient(
                "vd",
                optimization_init_val=35.0,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.1,
            ),
        ],
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[
            AdditiveError(optimization_init_val=0.7),
            None,
        ],
        model_error_sigma_prop=[
            ProportionalError(optimization_init_val=0.5),
            None,
        ],
        batch_id=batch_id,
        dep_vars=dep_vars,
        significant_digits=3,
        jax_loss=jax_loss,
        objective_regularization_func=regularization_func,
        custom_mlflow_loggers=custom_mlflow_loggers,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
        fit_jax_objective=True,
    )


def test_spec_and_template_populated_at_init():
    """Verify mlflow_logging_spec and fit_result_summary_template exist prior to fit2."""
    model = _build_test_theoph_model()

    assert hasattr(model, "fit_result_summary_template")
    assert isinstance(model.fit_result_summary_template, pd.DataFrame)
    assert len(model.fit_result_summary_template) > 0
    assert "log_name" in model.fit_result_summary_template.columns
    assert "init_val" in model.fit_result_summary_template.columns

    assert hasattr(model, "mlflow_logging_spec")
    spec = model.mlflow_logging_spec
    assert isinstance(spec, dict)
    for section in (
        "pre_fit_params",
        "pre_fit_artifacts",
        "step_metrics",
        "post_fit_metrics",
        "post_fit_artifacts",
    ):
        assert section in spec, f"Missing section '{section}' in logging spec"

    pre_params = spec["pre_fit_params"]
    assert pre_params["loss_definition_name"] == "FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER"
    assert isinstance(pre_params["loss_definition_hash"], str)
    assert len(pre_params["loss_definition_hash"]) == 64
    assert isinstance(pre_params["ode_definition_hash"], str)
    assert len(pre_params["ode_definition_hash"]) == 64
    assert isinstance(pre_params["parameterized_loss_hash"], str)
    assert len(pre_params["parameterized_loss_hash"]) == 64
    assert pre_params["outer_optimizer_gtol"] is not None

    step_metrics = spec["step_metrics"]
    step_metric_names = [m.name for m in step_metrics]
    assert model.fit_objective_name_ in step_metric_names
    assert "param_ka_pop_value" in step_metric_names
    assert "exp_param_ka_pop_value" in step_metric_names


def test_loss_provenance_safe_vs_unsafe():
    """Verify provenance hashes differ between safe and unsafe FOCEi losses."""
    model_safe = _build_test_theoph_model(
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER
    )
    model_unsafe = _build_test_theoph_model(
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE
    )

    spec_safe = model_safe.mlflow_logging_spec["pre_fit_params"]
    spec_unsafe = model_unsafe.mlflow_logging_spec["pre_fit_params"]

    # ODE definition hash should be identical (same ODE class)
    assert spec_safe["ode_definition_hash"] == spec_unsafe["ode_definition_hash"]

    # Loss definition hash should differ
    assert spec_safe["loss_definition_hash"] != spec_unsafe["loss_definition_hash"]
    assert spec_safe["loss_definition_name"] != spec_unsafe["loss_definition_name"]

    # Parameterized loss hash should differ
    assert spec_safe["parameterized_loss_hash"] != spec_unsafe["parameterized_loss_hash"]


def test_regularization_provenance():
    """Verify regularization provenance hash reflects changes in regularization function."""
    model_passthrough = _build_test_theoph_model(
        regularization_func=objective_l2_passthrough
    )
    model_nimo = _build_test_theoph_model(
        regularization_func=nimo_objective_regularization_func
    )

    spec_pass = model_passthrough.mlflow_logging_spec["pre_fit_params"]
    spec_nimo = model_nimo.mlflow_logging_spec["pre_fit_params"]

    assert spec_pass["regularization_definition_hash"] != spec_nimo["regularization_definition_hash"]
    assert spec_pass["parameterized_loss_hash"] != spec_nimo["parameterized_loss_hash"]


def test_provenance_artifacts_valid_python():
    """Verify extracted Python code in pre_fit_artifacts is valid syntax without error strings."""
    model = _build_test_theoph_model()
    artifacts = model.mlflow_logging_spec["pre_fit_artifacts"]

    ode_py = artifacts["ode_definition.py"]
    loss_py = artifacts["loss_definition.py"]
    reg_py = artifacts["regularization_definition.py"]

    assert not ode_py.startswith("Error:"), f"Invalid ODE source: {ode_py[:100]}"
    assert not loss_py.startswith("Error:"), f"Invalid loss source: {loss_py[:100]}"
    assert not reg_py.startswith("Error:"), f"Invalid reg source: {reg_py[:100]}"

    # Verify ast.parse succeeds
    ast.parse(ode_py)
    ast.parse(loss_py)
    ast.parse(reg_py)


def test_custom_mlflow_loggers_normalization_and_validation():
    """Verify custom loggers can be passed as dict or list and are normalized properly."""
    # 1. Dict format
    custom_dict = {
        "step_metric_a": lambda ctx: 1.0,
        "step_metric_b": lambda ctx: 2.0,
    }
    model_dict = _build_test_theoph_model(custom_mlflow_loggers=custom_dict)
    assert len(model_dict._custom_mlflow_loggers_normalized) == 2
    step_names = [m.name for m in model_dict.mlflow_logging_spec["step_metrics"]]
    post_names = [m.name for m in model_dict.mlflow_logging_spec["post_fit_metrics"]]
    assert "step_metric_a" in step_names
    assert "final_step_metric_a" in post_names

    # 2. List format with CustomMLflowLogger
    custom_list = [
        CustomMLflowLogger(
            name="custom_step_only",
            phase="step",
            fn=lambda ctx: 10.0,
        ),
        CustomMLflowLogger(
            name="custom_post_only",
            phase="post_fit",
            fn=lambda ctx: 20.0,
        ),
    ]
    model_list = _build_test_theoph_model(custom_mlflow_loggers=custom_list)
    assert len(model_list._custom_mlflow_loggers_normalized) == 2
    step_names = [m.name for m in model_list.mlflow_logging_spec["step_metrics"]]
    post_names = [m.name for m in model_list.mlflow_logging_spec["post_fit_metrics"]]
    assert "custom_step_only" in step_names
    assert "custom_step_only" not in post_names
    assert "final_custom_post_only" in post_names

    # 3. Invalid logger type raises TypeError
    with pytest.raises(TypeError):
        _build_test_theoph_model(custom_mlflow_loggers="invalid_string")

    with pytest.raises(TypeError):
        _build_test_theoph_model(custom_mlflow_loggers={"bad_logger": 12345})


def test_custom_mlflow_loggers_runtime_logging(isolated_mlflow):
    """Verify custom step and post-fit loggers execute and log to MLflow during fit2."""
    df = load_theoph_dataset()
    # Use first 2 subjects for an ultra-fast fit verification
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    step_calls = []
    postfit_calls = []

    def custom_step_fn(ctx: StepLoggingContext) -> float:
        assert isinstance(ctx.step, int)
        assert ctx.uncentered_params is not None
        assert "ka_pop" in ctx.param_values_by_name
        step_calls.append(ctx.step)
        return float(ctx.uncentered_params[0])

    def custom_postfit_fn(ctx: PostFitLoggingContext) -> float:
        assert ctx.model is not None
        assert ctx.fit_result is not None
        postfit_calls.append(True)
        return 999.0

    custom_loggers = [
        CustomMLflowLogger(name="my_uncentered_ka", phase="step", fn=custom_step_fn),
        CustomMLflowLogger(name="my_postfit_score", phase="post_fit", fn=custom_postfit_fn),
    ]

    model = _build_test_theoph_model(
        batch_id="test_custom_loggers_run",
        custom_mlflow_loggers=custom_loggers,
    )
    fitted_model = model.fit2(
        df_small,
        ci_level=None,
        ci_method="bfgs",
        debug_fit=False,
    )

    assert len(step_calls) > 0, "Custom step logger was not called"
    assert len(postfit_calls) == 1, "Custom post-fit logger was not called"

    # Query MLflow client to verify the metrics were recorded
    client = mlflow.tracking.MlflowClient(isolated_mlflow)
    run_id = fitted_model.mlflow_run_id_
    run = client.get_run(run_id)

    metrics = run.data.metrics
    params = run.data.params

    # Verify custom metrics
    assert "my_uncentered_ka" in metrics
    assert "final_my_postfit_score" in metrics
    assert metrics["final_my_postfit_score"] == 999.0

    # Verify standard pre-fit params & provenance
    assert "ode_definition_hash" in params
    assert "loss_definition_hash" in params
    assert "parameterized_loss_hash" in params
    assert params["loss_definition_name"] == "FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER"

    # Verify standard post-fit metrics
    obj_name = model.fit_objective_name_
    assert f"final_{obj_name}" in metrics
    assert "final_neg2_loglikelihood" in metrics
    assert "final_success" in metrics

    # Verify artifacts
    artifacts = [a.path for a in client.list_artifacts(run_id)]
    assert "OptimizeResult.txt" in artifacts
    assert "fit_result_summary.json" in artifacts
    assert "ode_definition.py" in artifacts
    assert "loss_definition.py" in artifacts


def test_mlflow_deferred_post_fit_and_advanced_logging(isolated_mlflow):
    """Verify MLflow logging behavior with deferred post_fit and advanced metric toggling."""
    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    model = _build_test_theoph_model(batch_id="test_deferred_mlflow_logging")

    # 1. Fit with post_fit=False
    fitted_model = model.fit2(
        df_small,
        ci_level=None,
        ci_method="bfgs",
        debug_fit=False,
        post_fit=False,
    )

    client = mlflow.tracking.MlflowClient(isolated_mlflow)
    run_id = fitted_model.mlflow_run_id_
    run = client.get_run(run_id)
    metrics = run.data.metrics
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    # Basic completion metrics and artifacts must be present
    obj_name = model.fit_objective_name_
    assert f"final_{obj_name}" in metrics
    assert "final_nit" in metrics
    assert "final_success" in metrics
    assert "OptimizeResult.txt" in artifacts

    # Post-fit diagnostics must NOT be present yet
    assert "final_neg2_loglikelihood" not in metrics
    assert "final_aic" not in metrics
    assert "final_bic" not in metrics
    assert "final_log_likelihood" not in metrics
    assert "fit_result_summary.json" not in artifacts
    assert "pred_df_ode_0.json" not in artifacts
    assert "subject_ode_params_PRED.json" not in artifacts
    assert "subject_ode_params_IPRED.json" not in artifacts

    # 2. Call post_fit with log_to_mlflow=True and log_advanced_mlflow=True
    fitted_model = fitted_model.post_fit(
        ci_level=None,
        log_to_mlflow=True,
        log_advanced_mlflow=True,
    )

    run = client.get_run(run_id)
    metrics = run.data.metrics
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    # Post-fit metrics and advanced tables must now be present
    assert "final_neg2_loglikelihood" in metrics
    assert "final_aic" in metrics
    assert "final_bic" in metrics
    assert "final_log_likelihood" in metrics
    assert "fit_result_summary.json" in artifacts
    assert "pred_df_ode_0.json" in artifacts
    assert "subject_ode_params_PRED.json" in artifacts
    assert "subject_ode_params_IPRED.json" in artifacts


def test_mlflow_post_fit_without_advanced_metrics(isolated_mlflow):
    """Verify that when log_advanced_mlflow=False, advanced metrics and tables are omitted from MLflow."""
    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    model = _build_test_theoph_model(batch_id="test_no_advanced_metrics")
    fitted_model = model.fit2(
        df_small,
        ci_level=None,
        ci_method="bfgs",
        debug_fit=False,
        post_fit=True,
        log_advanced_mlflow=False,
    )

    client = mlflow.tracking.MlflowClient(isolated_mlflow)
    run_id = fitted_model.mlflow_run_id_
    run = client.get_run(run_id)
    metrics = run.data.metrics
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    # Basic completion and standard post-fit summary
    assert "final_neg2_loglikelihood" in metrics
    assert "fit_result_summary.json" in artifacts

    # Advanced metrics and tables must NOT be logged
    assert "final_aic" not in metrics
    assert "final_bic" not in metrics
    assert "final_log_likelihood" not in metrics
    assert "pred_df_ode_0.json" not in artifacts
    assert "subject_ode_params_PRED.json" not in artifacts
    assert "subject_ode_params_IPRED.json" not in artifacts


def test_mlflow_callback_aux_diagnostics(isolated_mlflow):
    """Verify that per-step diagnostics from aux (neg2ll, shrinkage, residual RMSE, per-subject metrics) are logged to MLflow."""
    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    model = _build_test_theoph_model(batch_id="test_aux_diagnostics")
    fitted_model = model.fit2(
        df_small,
        ci_level=None,
        ci_method="bfgs",
        debug_fit=False,
        post_fit=True,
        log_advanced_mlflow=True,
    )

    client = mlflow.tracking.MlflowClient(isolated_mlflow)
    run_id = fitted_model.mlflow_run_id_
    run = client.get_run(run_id)
    metrics = run.data.metrics
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    # Verify that aux-derived per-step metrics were logged
    assert "step_neg2_loglikelihood" in metrics
    assert "diff_neg2ll_objf" in metrics
    assert "residual_rmse" in metrics
    assert "residual_max_abs" in metrics
    assert "step_curvature_penalty" in metrics
    assert "step_prior_penalty_b_i" in metrics
    assert any(k.startswith("shrinkage_pct_") for k in metrics)
    assert any(k.startswith("b_i_mean_") for k in metrics)

    # Verify cohort loss summands (terms that sum to total loss)
    assert "loss_summand_data_loss" in metrics
    assert "loss_summand_log_det_omega" in metrics
    assert "loss_summand_prior_penalty_b_i" in metrics
    assert "loss_summand_curvature_penalty" in metrics
    assert "loss_summand_regularization_penalty" in metrics

    # Verify per-subject unpacked metrics and loss summands for each subject
    for sid in two_subjects:
        assert f"loss__subj_{sid}" in metrics
        assert f"neg2ll__subj_{sid}" in metrics
        assert f"loss_summand_data_loss__subj_{sid}" in metrics
        assert f"loss_summand_log_det_omega__subj_{sid}" in metrics
        assert f"loss_summand_prior_penalty_b_i__subj_{sid}" in metrics
        assert f"loss_summand_curvature_penalty__subj_{sid}" in metrics
        assert f"curvature_penalty__subj_{sid}" in metrics
        assert f"prior_penalty_b_i__subj_{sid}" in metrics
        assert f"data_loss__subj_{sid}" in metrics
        assert f"b_i_ka__subj_{sid}" in metrics
        assert f"b_i_cl__subj_{sid}" in metrics
        assert f"b_i_vd__subj_{sid}" in metrics
        assert f"indiv_ka__subj_{sid}" in metrics
        assert f"indiv_cl__subj_{sid}" in metrics
        assert f"indiv_vd__subj_{sid}" in metrics

    # Verify cohort structural parameter summary statistics
    for coeff in ["ka", "cl", "vd"]:
        assert f"mean_indiv_{coeff}" in metrics
        assert f"std_indiv_{coeff}" in metrics
        assert f"cv_pct_indiv_{coeff}" in metrics

    # Verify interactive Plotly multi-subject dashboard was logged
    assert "subject_trajectories_dashboard.html" in artifacts


def test_mlflow_callback_theta_tracking(isolated_mlflow):
    """Verify that covariate fixed effect parameters (theta) and covariate shifts are tracked in MLflow."""
    from niceode.utils import ObjectiveFunctionColumn

    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    dep_vars = {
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

    model = _build_test_theoph_model(batch_id="test_theta_tracking", dep_vars=dep_vars)

    fitted_model = model.fit2(
        df_small,
        ci_level=None,
        ci_method="bfgs",
        debug_fit=False,
        post_fit=True,
        log_advanced_mlflow=True,
    )

    client = mlflow.tracking.MlflowClient(isolated_mlflow)
    run_id = fitted_model.mlflow_run_id_
    run = client.get_run(run_id)
    metrics = run.data.metrics

    # Verify theta parameters are tracked
    assert any("cl__WT" in k for k in metrics)
    assert any(k.startswith("theta_") and "cl__WT" in k for k in metrics)
    assert any(k.startswith("exp_param_") and "cl__WT" in k for k in metrics)

    # Verify covariate shift diagnostics
    assert any("cov_shift_" in k for k in metrics)
    for sid in two_subjects:
        assert any(f"cov_shift_cl__subj_{sid}" in k for k in metrics)


def test_mlflow_spec_captures_opt_and_ivp_configs():
    """Verify MLflow logging spec records Opt + IVP config fields and refreshes on phase updates."""
    import json
    from niceode.tolerances import IVPSolverConfig, InnerOptimizerConfig, OuterOptimizerConfig

    model = _build_test_theoph_model()
    pre = model.mlflow_logging_spec["pre_fit_params"]
    artifacts = model.mlflow_logging_spec["pre_fit_artifacts"]

    assert pre["outer_optimizer_method"] == "scipy-trust-constr"
    assert pre["inner_optimizer_method"] == "lbfgsb"
    assert pre["inner_optimizer_maxiter"] == 200
    assert pre["ivp_use_order_partitioned_norm"] is True
    assert pre["ivp_use_adjoint_seminorm"] is False
    assert pre["ivp_enable_tol_cascade"] is False
    assert isinstance(artifacts.get("minimize_options.txt", ""), str)
    assert len(artifacts["minimize_options.txt"]) > 0

    configs_json = json.loads(artifacts["solver_configs.json"])
    assert "outer_optimizer_config" in configs_json
    assert "inner_optimizer_config" in configs_json
    assert "ivp_solver_config" in configs_json
    assert configs_json["ivp_solver_config"]["use_order_partitioned_norm"] is True

    # Verify custom Opt + IVP configs propagate cleanly
    custom_model = CompartmentalModel(
        model_name="custom_config_spec",
        ode_t0_cols=["IC_0", "AMT"],
        dep_var_cols="DV",
        groupby_col="ID",
        time_col="TIME",
        pk_model_class=OneCompartmentAbsorption,
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
        ],
        model_error_sigma=AdditiveError(optimization_init_val=0.7),
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-l-bfgs-b", gtol=1e-3),
        inner_optimizer_config=InnerOptimizerConfig(method="optx-lbfgs", maxiter=80, gtol=1e-4),
        ivp_solver_config=IVPSolverConfig(
            enable_ivp_tol_cascade=True,
            inter_order_relaxation_factor=5.0,
            use_adjoint_seminorm=True,
            use_order_partitioned_norm=False,
        ),
    )
    custom_pre = custom_model.mlflow_logging_spec["pre_fit_params"]
    assert custom_pre["outer_optimizer_method"] == "scipy-l-bfgs-b"
    assert custom_pre["inner_optimizer_method"] == "optx-lbfgs"
    assert custom_pre["inner_optimizer_maxiter"] == 80
    assert custom_pre["ivp_enable_tol_cascade"] is True
    assert custom_pre["ivp_inter_order_relaxation_factor"] == 5.0
    assert custom_pre["ivp_use_adjoint_seminorm"] is True
    assert custom_pre["ivp_use_order_partitioned_norm"] is False

    # Verify phase preset mutation refreshes mlflow_logging_spec
    model.configure_optimization_phase("asymptotic")
    updated_pre = model.mlflow_logging_spec["pre_fit_params"]
    assert updated_pre["ODE_solver_atol"] == pytest.approx(1e-9)
    assert updated_pre["inner_optimizer_gtol"] == pytest.approx(1e-5)




from __future__ import annotations

import json
import math
from typing import Dict, Sequence, Tuple

import mlflow
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import OneCompartmentAbsorption
from niceode.meta_learning import (
    build_meta_regularization_spec,
    prepare_super_subject_columns,
    _run_warm_started_inner_fit,
)
from niceode.utils import (
    CompartmentalModel,
    ObjectiveFunctionColumn,
    PopulationCoefficient,
    ProportionalError,
)
from tests.regression.helpers import (
    assert_post_fit_matches_baseline,
    load_baseline,
)


def _generate_pk_cohort(
    n_subjects: int = 10,
    times: Sequence[float] = (0.5, 2.0, 6.0, 12.0),
    covariates: Dict[str, np.ndarray] | None = None,
    true_thetas: Dict[str, float] | None = None,
    cl_base: float = 3.0,
    vd_base: float = 30.0,
    ka_base: float = 1.5,
    omega_cl: float = 0.15,
    sigma_prop: float = 0.05,
    dose: float = 300.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic 1-compartment oral absorption PK cohort."""
    rng = np.random.RandomState(seed)
    eta_cl = rng.normal(0.0, omega_cl, size=n_subjects)

    rows = []
    for i in range(n_subjects):
        subjid = i + 1
        log_cov_effect = 0.0
        subj_covs = {}
        if covariates is not None:
            for cov_name, cov_vals in covariates.items():
                val = float(cov_vals[i])
                subj_covs[cov_name] = val
                if true_thetas is not None and cov_name in true_thetas:
                    log_cov_effect += float(true_thetas[cov_name]) * val

        cl_i = cl_base * np.exp(log_cov_effect + eta_cl[i])
        vd_i = vd_base
        ke_i = cl_i / vd_i

        rows.append(
            {
                "ID": subjid,
                "TIME": 0.0,
                "DV": np.nan,
                "AMT": dose,
                "IC_0": 0.0,
                **subj_covs,
            }
        )
        for t in times:
            conc = (dose / vd_i) * (ka_base / (ka_base - ke_i)) * (np.exp(-ke_i * t) - np.exp(-ka_base * t))
            err = rng.normal(0.0, sigma_prop * conc)
            dv = max(float(conc + err), 1e-4)
            rows.append(
                {
                    "ID": subjid,
                    "TIME": t,
                    "DV": dv,
                    "AMT": 0.0,
                    "IC_0": 0.0,
                    **subj_covs,
                }
            )
    return pd.DataFrame(rows)


def build_stage6_ard_screening_case(
    batch_id: str = "stage6_ard_screening_default",
) -> Tuple[CompartmentalModel, pd.DataFrame]:
    """Build compact 10-subject 1-true / 2-noise orthogonal covariate ARD case."""
    n_subjects = 10
    rng = np.random.RandomState(2026)
    x_raw = rng.randn(n_subjects, 3)
    x_raw -= np.mean(x_raw, axis=0)
    q_mat, _ = np.linalg.qr(x_raw)
    x_orth = q_mat * np.sqrt(n_subjects)

    covariates = {
        "Z_true": x_orth[:, 0],
        "Z_noise1": x_orth[:, 1],
        "Z_noise2": x_orth[:, 2],
    }
    true_thetas = {"Z_true": 0.45, "Z_noise1": 0.0, "Z_noise2": 0.0}

    df = _generate_pk_cohort(
        n_subjects=n_subjects,
        covariates=covariates,
        true_thetas=true_thetas,
        seed=2026,
    )

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "Z_true", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "Z_noise1", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "Z_noise2", model_method="linear", optimization_init_val=0.0),
        ]
    }

    model = CompartmentalModel(
        model_name="stage6_ard_screening_reg",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=True,
        batch_id=batch_id,
        exact_focei=False,
        optimization_phase="hypergradient",
    )
    return model, df


def build_stage6_unidentifiable_super_subject_case(
    batch_id: str = "stage6_unidentifiable_super_subject",
) -> Tuple[CompartmentalModel, pd.DataFrame]:
    """Build boundary-collapsing 10-subject 4-site super-subject case (omega_cl hits 1e-3 clip wall).

    Preserved intentionally for unidentifiability / zero-Fisher / pinv & NaN-correlation hardening tests.
    """
    n_subjects = 10
    site_assignment = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4]
    true_site_effects = {1: -0.18, 2: 0.22, 3: -0.10, 4: 0.08}

    df_base = _generate_pk_cohort(n_subjects=n_subjects, seed=707)
    subjid_to_site = {i + 1: site_assignment[i] for i in range(n_subjects)}
    df_base["SITE"] = df_base["ID"].map(subjid_to_site)

    for subjid, site in subjid_to_site.items():
        eff = true_site_effects[site]
        mask = (df_base["ID"] == subjid) & (df_base["TIME"] > 0)
        df_base.loc[mask, "DV"] = df_base.loc[mask, "DV"] * np.exp(-eff)

    df_sites, site_specs, _ = prepare_super_subject_columns(
        df_base, group_col="SITE", target_coeff="cl"
    )
    dep_vars = {"cl": site_specs}

    model = CompartmentalModel(
        model_name="stage6_unidentifiable_super_subject",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.06)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=False,
        optimization_phase="hypergradient",
    )
    return model, df_sites


def build_stage6_super_subject_case(
    batch_id: str = "stage6_super_subject_default",
) -> Tuple[CompartmentalModel, pd.DataFrame]:
    """Build well-identified 16-subject 4-balanced-site super-subject pooling case (omega_cl=0.30)."""
    n_subjects = 16
    site_assignment = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    true_site_effects = {1: -0.22, 2: 0.26, 3: -0.12, 4: 0.10}

    df_base = _generate_pk_cohort(n_subjects=n_subjects, omega_cl=0.30, sigma_prop=0.04, seed=707)
    subjid_to_site = {i + 1: site_assignment[i] for i in range(n_subjects)}
    df_base["SITE"] = df_base["ID"].map(subjid_to_site)

    for subjid, site in subjid_to_site.items():
        eff = true_site_effects[site]
        mask = (df_base["ID"] == subjid) & (df_base["TIME"] > 0)
        df_base.loc[mask, "DV"] = df_base.loc[mask, "DV"] * np.exp(-eff)

    df_sites, site_specs, _ = prepare_super_subject_columns(
        df_base, group_col="SITE", target_coeff="cl"
    )
    dep_vars = {"cl": site_specs}

    model = CompartmentalModel(
        model_name="stage6_super_subject_reg",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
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
        dep_vars=dep_vars,
        log_to_mlflow=True,
        batch_id=batch_id,
        exact_focei=False,
        optimization_phase="hypergradient",
    )
    return model, df_sites


def build_stage6_bilevel_case() -> Tuple[CompartmentalModel, pd.DataFrame, pd.DataFrame]:
    """Build compact 6-train / 3-val bilevel IFT hypergradient case."""
    rng = np.random.RandomState(515)
    wt_train = rng.randn(6)
    age_train = rng.randn(6)
    train_df = _generate_pk_cohort(
        n_subjects=6,
        covariates={"WT": wt_train, "AGE": age_train},
        true_thetas={"WT": 0.35, "AGE": 0.0},
        sigma_prop=0.04,
        seed=515,
    )
    wt_val = rng.randn(3)
    age_val = rng.randn(3)
    val_df = _generate_pk_cohort(
        n_subjects=3,
        covariates={"WT": wt_val, "AGE": age_val},
        true_thetas={"WT": 0.35, "AGE": 0.0},
        sigma_prop=0.04,
        seed=516,
    )
    val_df["ID"] = val_df["ID"] + 100

    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn("cl", "WT", model_method="linear", optimization_init_val=0.0),
            ObjectiveFunctionColumn("cl", "AGE", model_method="linear", optimization_init_val=0.0),
        ]
    }
    model = CompartmentalModel(
        model_name="stage6_bilevel_reg",
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.05)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                fix_param_value=False,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.15,
            ),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        dep_vars=dep_vars,
        log_to_mlflow=False,
        exact_focei=True,
        optimization_phase="hypergradient",
    )
    return model, train_df, val_df


def run_stage6_bilevel_subcase() -> dict:
    """Execute pointwise IFT hypergradient and short 2-step bilevel outer check."""
    model, train_df, val_df = build_stage6_bilevel_case()
    model.fit2(train_df, perform_fit=False, post_fit=False, log_to_mlflow=False)
    meta_spec = build_meta_regularization_spec(model, ard_covariates=["WT", "AGE"], init_lambda=1.0)
    lambda_0 = np.array([1.5, 3.0], dtype=np.float64)

    _run_warm_started_inner_fit(model, train_df, lambda_0, meta_spec, is_first_step=True)
    ift_res = model.compute_hypergradient(
        val_data=val_df,
        meta_spec=meta_spec,
        lambdas=lambda_0,
        hessian_method="analytic_3rd",
    )
    bilevel_res = model.fit_bilevel_hyperparameters(
        train_df,
        val_df,
        max_outer_iters=2,
        outer_lr=0.5,
    )
    return {
        "hypergrad_lambda": np.asarray(ift_res["hypergrad_lambda"], dtype=float).tolist(),
        "best_lambdas": np.asarray(bilevel_res["best_lambdas"], dtype=float).tolist(),
        "best_val_nll": float(bilevel_res["best_val_nll"]),
        "initial_val_nll": float(bilevel_res["history"][0]["nll_val"]),
        "final_fun": float(model.fit_result_.fun),
    }


def _assert_mlflow_meta_artifacts(
    tracking_uri: str,
    run_id: str,
    expected_artifacts: Sequence[str],
    expected_metrics: Dict[str, float],
) -> None:
    """Verify Stage 6 MLflow metrics and artifact tables were logged cleanly."""
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    for art_name in expected_artifacts:
        assert art_name in artifacts, f"Missing MLflow artifact '{art_name}' in {artifacts}"
    for metric_name, expected_val in expected_metrics.items():
        assert metric_name in run.data.metrics, f"Missing MLflow metric '{metric_name}'"
        assert math.isclose(
            float(run.data.metrics[metric_name]),
            float(expected_val),
            rel_tol=1e-3,
            abs_tol=1e-4,
        ), f"MLflow metric '{metric_name}' mismatch: got {run.data.metrics[metric_name]}, expected {expected_val}"


@pytest.mark.quick
@pytest.mark.mlflow_name("stage6_ard_screening_default")
def test_stage6_ard_screening_default(isolated_mlflow):
    """Stage 6 regression: Fast-SBL MacKay ARD screening + post-fit + MLflow telemetry."""
    post_fit_baseline = load_baseline("stage6_ard_screening_post_fit_default")
    meta_baseline = load_baseline("stage6_ard_screening_meta_default")

    model, df = build_stage6_ard_screening_case(batch_id="stage6_ard_screening_default")
    res = model.fit_empirical_bayes(
        df,
        ard_covariates=True,
        ard_prune_method="fast_sbl",
        zero_pruned_covariates=True,
        init_lambda=1.0,
        max_em_iters=3,
        log_to_mlflow=True,
        run_post_fit=True,
    )

    assert_post_fit_matches_baseline(model, post_fit_baseline)

    stage6_exp = meta_baseline["stage6"]
    ard_df = res["ard_summary_df"]
    assert ard_df["selected"].astype(bool).tolist() == [True, False, False]
    assert ard_df["pruned"].astype(bool).tolist() == [False, True, True]
    assert ard_df["selected"].astype(bool).tolist() == stage6_exp["selected"]
    assert ard_df["pruned"].astype(bool).tolist() == stage6_exp["pruned"]

    np.testing.assert_allclose(
        np.asarray(res["lambdas"], dtype=float),
        np.asarray(stage6_exp["lambdas"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(res["gamma_group"], dtype=float),
        np.asarray(stage6_exp["gamma_group"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ard_df["estimate"].to_numpy(dtype=float),
        np.asarray(stage6_exp["ard_estimates"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    assert math.isclose(
        float(res["eb_step_last"]["neg_log_evidence"]),
        float(stage6_exp["neg_log_evidence"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )
    _assert_mlflow_meta_artifacts(
        tracking_uri=isolated_mlflow,
        run_id=model.mlflow_run_id_,
        expected_artifacts=("meta_learning_ard_summary.json",),
        expected_metrics={
            "meta_n_ard_selected": 1.0,
            "meta_n_ard_pruned": 2.0,
            "meta_neg_log_evidence": float(res["em_history"][-1]["neg_log_evidence"]),
        },
    )


@pytest.mark.extended
@pytest.mark.mlflow_name("stage6_super_subject_and_bilevel_default")
def test_stage6_super_subject_and_bilevel_default(isolated_mlflow):
    """Stage 6 regression: Super-subject pooling + pointwise IFT/bilevel parity + MLflow telemetry."""
    post_fit_baseline = load_baseline("stage6_super_subject_post_fit_default")
    meta_baseline = load_baseline("stage6_super_subject_meta_default")

    model, df_sites = build_stage6_super_subject_case(batch_id="stage6_super_subject_default")
    res = model.fit_empirical_bayes(
        df_sites,
        ard_covariates=False,
        super_subject_groups={"SITE": "SITE_"},
        init_lambda=1.0,
        max_em_iters=3,
        log_to_mlflow=True,
        run_post_fit=True,
    )

    assert_post_fit_matches_baseline(model, post_fit_baseline)

    stage6_exp = meta_baseline["stage6"]
    pool_df = res["pooling_summary_df"]
    assert len(pool_df) == 1
    row_pool = pool_df.iloc[0]
    assert int(row_pool["n_levels"]) == int(stage6_exp["n_levels"])
    assert math.isclose(
        float(row_pool["omega_sd_pool"]),
        float(stage6_exp["omega_sd_pool"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )
    assert math.isclose(
        float(row_pool["gamma_total"]),
        float(stage6_exp["gamma_total"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(res["lambdas"], dtype=float),
        np.asarray(stage6_exp["lambdas"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    assert math.isclose(
        float(res["eb_step_last"]["neg_log_evidence"]),
        float(stage6_exp["neg_log_evidence"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )
    _assert_mlflow_meta_artifacts(
        tracking_uri=isolated_mlflow,
        run_id=model.mlflow_run_id_,
        expected_artifacts=("meta_learning_pooling_summary.json",),
        expected_metrics={
            "meta_neg_log_evidence": float(res["em_history"][-1]["neg_log_evidence"]),
        },
    )

    # Pointwise IFT hypergradient & 2-step bilevel outer verification
    bilevel_act = run_stage6_bilevel_subcase()
    bilevel_exp = stage6_exp["bilevel"]
    assert bilevel_act["best_val_nll"] <= bilevel_act["initial_val_nll"] + 1e-6
    np.testing.assert_allclose(
        np.asarray(bilevel_act["hypergrad_lambda"], dtype=float),
        np.asarray(bilevel_exp["hypergrad_lambda"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(bilevel_act["best_lambdas"], dtype=float),
        np.asarray(bilevel_exp["best_lambdas"], dtype=float),
        rtol=1e-3,
        atol=1e-4,
    )
    assert math.isclose(
        float(bilevel_act["best_val_nll"]),
        float(bilevel_exp["best_val_nll"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )
    assert math.isclose(
        float(bilevel_act["final_fun"]),
        float(bilevel_exp["final_fun"]),
        rel_tol=1e-3,
        abs_tol=1e-4,
    )

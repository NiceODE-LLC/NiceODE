"""Generate modern default gold standard baseline JSON files for theo_md_iov (multi-occasion with IOV).

Usage (from repo root):
    poetry run python tests/regression/tools/extract_theo_md_iov_baseline.py [--case {all,safe,exact,true_laplace,extended}]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from tests.regression.helpers import extract_model_config, load_theo_md_dataset
from tests.regression.tools.baseline_db import record_baseline

BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"


def _build_theo_md_iov_model(
    batch_id: str = "theo_md_iov_default_baseline",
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


def _serialize_post_fit(fitted_model) -> dict:
    fr = fitted_model.fit_result_
    res = {
        "fun": float(fr.fun),
        "neg2ll": float(fr.neg2ll),
        "diff_neg2ll_objf": float(fr.neg2ll) - float(fr.fun),
        "aic": float(fr.aic),
        "bic": float(fr.bic),
        "nit": int(fr.nit),
        "success": bool(fr.success),
        "b_i": np.asarray(fr.b_i).tolist(),
        "pred_y": [np.asarray(y).tolist() for y in fr.pred_y],
        "metrics": {
            k: (float(v) if pd.notnull(v) else None)
            for k, v in fr.metrics.items()
        },
        "param_summary": json.loads(fr.param_summary.to_json(orient="split")),
        "subject_ode_params_PRED": json.loads(
            fr.subject_ode_params_PRED.to_json(orient="split")
        ),
        "subject_ode_params_IPRED": json.loads(
            fr.subject_ode_params_IPRED.to_json(orient="split")
        ),
        "pred_df": [
            json.loads(df_ode.to_json(orient="split"))
            for df_ode in fr.pred_df
        ],
    }

    if hasattr(fr, "shrinkage") and fr.shrinkage is not None:
        res["shrinkage"] = {
            k: float(v) for k, v in fr.shrinkage.items() if pd.notnull(v)
        }

    if hasattr(fitted_model, "fit_result_ci_") and fitted_model.fit_result_ci_ is not None:
        ci = fitted_model.fit_result_ci_
        res["ci"] = {
            k: (np.asarray(v).tolist() if isinstance(v, (np.ndarray, jnp.ndarray, list)) else v)
            for k, v in ci.items()
        }

    return res


def _serialize_fit(fitted_model, client: mlflow.tracking.MlflowClient, batch_id: str, case_name: str, objective_key: str) -> dict:
    fr = fitted_model.fit_result_
    exp = client.get_experiment_by_name(batch_id)
    runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"])
    latest_run = runs[0]
    metrics = latest_run.data.metrics

    final_params = {
        k: float(v)
        for k, v in metrics.items()
        if k.startswith("param_") or k.startswith("exp_param_")
    }

    trajectory = {}
    for metric_name in list(final_params.keys()) + [objective_key]:
        history = client.get_metric_history(latest_run.info.run_id, metric_name)
        trajectory[metric_name] = [[h.step, float(h.value)] for h in history]

    return {
        "case": case_name,
        "source": {
            "run_uuid": latest_run.info.run_id,
            "experiment": batch_id,
            "status": latest_run.info.status,
            "default_cascade": True,
        },
        "objective_key": objective_key,
        "final": {
            "objective": float(fr.fun),
            "neg2_loglikelihood": float(fr.neg2ll),
            "diff_neg2ll_objf": float(fr.neg2ll) - float(fr.fun),
            "nit": float(fr.nit),
            "nfev": float(getattr(fr, "nfev", fr.nit)),
            "success": float(fr.success),
        },
        "final_params": final_params,
        "trajectory": trajectory,
    }


def _extract_single_case(
    client: mlflow.tracking.MlflowClient,
    df: pd.DataFrame,
    case_label: str,
    batch_id: str,
    fit_case_name: str,
    post_fit_case_name: str,
    default_obj_key: str,
    description_prefix: str,
    model_kwargs: dict,
):
    print(f"\n[Default Baseline] Fitting Theophylline Multi-Dose IOV ({case_label}) model...")
    model = _build_theo_md_iov_model(batch_id=batch_id, **model_kwargs)

    t0 = time.perf_counter()
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )
    tot_time = time.perf_counter() - t0
    opt_time = getattr(fitted_model.fit_result_, "opt_time", None) or getattr(
        fitted_model.fit_result_, "execution_time", None
    )
    cfg = extract_model_config(model)
    obj_key = getattr(fitted_model, "fit_objective_name_", default_obj_key)
    fit_data = _serialize_fit(fitted_model, client, batch_id, fit_case_name, obj_key)
    fit_data["config"] = cfg
    post_fit_data = {"case": fit_case_name, "config": cfg, **_serialize_post_fit(fitted_model)}

    # Record in SQLite baseline database
    record_baseline(
        case_name=fit_case_name,
        payload=fit_data,
        baseline_type="fit",
        description=f"{description_prefix} fit",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )
    record_baseline(
        case_name=post_fit_case_name,
        payload=post_fit_data,
        baseline_type="post_fit",
        description=f"{description_prefix} post-fit",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )

    # Save JSON files
    fit_path = BASELINE_DIR / f"{fit_case_name}.json"
    fit_path.write_text(json.dumps(fit_data, indent=2) + "\n")
    print(f"Saved: {fit_path.relative_to(REPO_ROOT)}")

    post_fit_path = BASELINE_DIR / f"{post_fit_case_name}.json"
    post_fit_path.write_text(json.dumps(post_fit_data, indent=2) + "\n")
    print(f"Saved: {post_fit_path.relative_to(REPO_ROOT)}")


def extract_theo_md_iov(tracking_uri: str, cases: tuple[str, ...] = ("safe", "exact", "true_laplace")):
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    df = load_theo_md_dataset()

    if "safe" in cases:
        _extract_single_case(
            client=client,
            df=df,
            case_label="Safe FOCEi",
            batch_id="theo_md_iov_default_baseline",
            fit_case_name="theo_md_iov_default",
            post_fit_case_name="theo_md_iov_post_fit_default",
            default_obj_key="surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER__OBJF",
            description_prefix="Theo MD IOV: 12-subject 7-occasion 1-compartment IVP chained default (Cl IOV)",
            model_kwargs={"jax_loss": FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER},
        )
    if "exact" in cases:
        _extract_single_case(
            client=client,
            df=df,
            case_label="Exact FOCEi",
            batch_id="theo_md_iov_exact_default_baseline",
            fit_case_name="theo_md_iov_exact_default",
            post_fit_case_name="theo_md_iov_exact_post_fit_default",
            default_obj_key="surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            description_prefix="Theo MD IOV Exact FOCEi: 12-subject 7-occasion 2nd-order augmented dynamics default (Cl IOV)",
            model_kwargs={
                "jax_loss": FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
                "exact_focei": True,
            },
        )
    if "true_laplace" in cases:
        _extract_single_case(
            client=client,
            df=df,
            case_label="True Laplace",
            batch_id="theo_md_iov_true_laplace_default_baseline",
            fit_case_name="theo_md_iov_true_laplace_default",
            post_fit_case_name="theo_md_iov_true_laplace_post_fit_default",
            default_obj_key="surrogate_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            description_prefix="Theo MD IOV True Laplace: 12-subject 7-occasion 3rd-order augmented dynamics default (Cl IOV)",
            model_kwargs={
                "jax_loss": TrueLaplaceLoss,
                "true_laplace": True,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=["all", "safe", "exact", "true_laplace", "extended"],
        default="all",
        help="Which theo_md_iov objective case(s) to extract.",
    )
    args = parser.parse_args()
    case_map = {
        "all": ("safe", "exact", "true_laplace"),
        "safe": ("safe",),
        "exact": ("exact",),
        "true_laplace": ("true_laplace",),
        "extended": ("exact", "true_laplace"),
    }
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{tmpdir}/mlruns"
        extract_theo_md_iov(tracking_uri, cases=case_map[args.case])

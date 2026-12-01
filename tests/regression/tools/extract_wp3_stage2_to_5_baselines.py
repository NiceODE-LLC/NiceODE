"""Generate WP-3 Stage 2-5 gold-standard baselines (JSON + SQLite).

Usage (from repo root):
    poetry run python tests/regression/tools/extract_wp3_stage2_to_5_baselines.py [--case {all,warm_ci,synthetic_theolike_iov_occ_cov,nimo_multi_occ}]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import mlflow
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from niceode.jax_utils import FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT
from tests.regression.helpers import (
    build_interior_iov_occ_cov_dataset,
    extract_model_config,
    load_nimo_dataset,
    load_nimo_multi_occ_dataset,
    load_theoph_dataset,
    nimo_objective_regularization_func,
    serialize_stage4_ci,
)
from tests.regression.test_nimotuzumab_tmdd import _build_nimo_model
from tests.regression.test_theo_md_iov import _build_synthetic_theolike_iov_occ_cov_model
from tests.regression.test_theoph_multiode import _build_theoph_model
from tests.regression.tools.baseline_db import record_baseline

BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"


def _to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return _to_json_safe(np.asarray(obj).tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    return obj


def _write_and_record(
    case_name: str,
    payload: dict,
    baseline_type: str,
    description: str,
    config: dict,
    opt_time_s: float | None = None,
    total_time_s: float | None = None,
) -> Path:
    out_path = BASELINE_DIR / f"{case_name}.json"
    out_path.write_text(json.dumps(_to_json_safe(payload), indent=2) + "\n")
    record_baseline(
        case_name=case_name,
        payload=payload,
        baseline_type=baseline_type,
        description=description,
        config=config,
        opt_time_s=opt_time_s,
        total_time_s=total_time_s,
    )
    print(f"Saved {out_path}")
    return out_path


def _serialize_fit(
    fitted_model,
    client: mlflow.tracking.MlflowClient,
    batch_id: str,
    case_name: str,
    objective_key: str,
) -> dict:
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
        "subject_ode_params_PRED": json.loads(fr.subject_ode_params_PRED.to_json(orient="split")),
        "subject_ode_params_IPRED": json.loads(fr.subject_ode_params_IPRED.to_json(orient="split")),
        "pred_df": [json.loads(df_ode.to_json(orient="split")) for df_ode in fr.pred_df],
    }
    if getattr(fitted_model, "fit_result_ci_", None) is not None:
        numeric_ci = {}
        for k, v in fitted_model.fit_result_ci_.items():
            if isinstance(v, (str, bool, dict, pd.DataFrame)) or v is None:
                continue
            try:
                arr = np.asarray(v, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            numeric_ci[k] = arr.tolist()
        res["ci"] = numeric_ci
    return _to_json_safe(res)


def _extract_warm_ci_baselines() -> None:
    df_theoph = load_theoph_dataset()

    # 1. Theoph Exact FOCE-I Stage 4 CI (diagonal Omega)
    print("\n[WP-3] Extracting theoph_exact_stage4_ci_default...")
    t0 = time.perf_counter()
    m_theoph = _build_theoph_model(
        batch_id="wp3_theoph_exact_stage4_ci",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        use_full_omega=False,
        log_to_mlflow=False,
    )
    fitted = m_theoph.fit2(df_theoph, post_fit=False, log_to_mlflow=False)
    opt_x = np.asarray(fitted.fit_result_.x, dtype=np.float64)
    ci_bundle = fitted.compute_asymptotic_ci(
        params=opt_x,
        estimate_b_i=True,
        hessian_source="analytic",
        hessian_method="auto",
        omega_scale="sd_corr",
        sigma_scale="sd",
        robust=True,
        ci_type="both",
        ci_distribution="t",
    )
    tot_t = time.perf_counter() - t0
    cfg = extract_model_config(m_theoph)
    payload = {"case": "theoph_exact_stage4_ci_default", "config": cfg, **serialize_stage4_ci(ci_bundle, opt_x=opt_x)}
    _write_and_record(
        "theoph_exact_stage4_ci_default",
        payload,
        "stage4_ci",
        "Theophylline Exact FOCE-I warm-start Stage 4 asymptotic CI baseline (t, robust, sd_corr)",
        cfg,
        total_time_s=tot_t,
    )

    # 2. Theoph Exact FOCE-I Stage 4 CI (full Omega covariance)
    print("\n[WP-3] Extracting theoph_full_omega_stage4_ci_default...")
    t0 = time.perf_counter()
    m_full = _build_theoph_model(
        batch_id="wp3_theoph_full_omega_stage4_ci",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        use_full_omega=True,
        log_to_mlflow=False,
    )
    fitted_full = m_full.fit2(df_theoph, post_fit=False, log_to_mlflow=False)
    opt_x_full = np.asarray(fitted_full.fit_result_.x, dtype=np.float64)
    ci_full = fitted_full.compute_asymptotic_ci(
        params=opt_x_full,
        estimate_b_i=True,
        hessian_source="analytic",
        hessian_method="auto",
        omega_scale="sd_corr",
        sigma_scale="sd",
        robust=True,
        ci_type="both",
        ci_distribution="t",
    )
    tot_t = time.perf_counter() - t0
    cfg_full = extract_model_config(m_full)
    payload_full = {"case": "theoph_full_omega_stage4_ci_default", "config": cfg_full, **serialize_stage4_ci(ci_full, opt_x=opt_x_full)}
    _write_and_record(
        "theoph_full_omega_stage4_ci_default",
        payload_full,
        "stage4_ci",
        "Theophylline Exact FOCE-I full-Omega warm-start Stage 4 asymptotic CI baseline",
        cfg_full,
        total_time_s=tot_t,
    )

    _extract_nimo_reg_stage4_ci_baseline()


def _extract_nimo_reg_stage4_ci_baseline() -> None:
    # 3. Single-OCC Regularized Nimotuzumab Stage 4 CI (Exact FOCE-I converged optimum)
    print("\n[WP-3] Extracting nimo_reg_stage4_ci_default...")
    df_nimo = load_nimo_dataset()
    t0 = time.perf_counter()
    m_nimo = _build_nimo_model(
        batch_id="wp3_nimo_reg_stage4_ci",
        regularization_func=nimo_objective_regularization_func,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        log_to_mlflow=False,
    )
    fitted_nimo = m_nimo.fit2(df_nimo, post_fit=False, log_to_mlflow=False)
    opt_x_nimo = np.asarray(fitted_nimo.fit_result_.x, dtype=np.float64)
    ci_nimo = fitted_nimo.compute_asymptotic_ci(
        params=opt_x_nimo,
        estimate_b_i=True,
        hessian_source="analytic",
        hessian_method="auto",
        use_gn_ift_in_hessian=False,
        ci_distribution="z",
    )
    tot_t = time.perf_counter() - t0
    cfg_nimo = extract_model_config(m_nimo)
    payload_nimo = {"case": "nimo_reg_stage4_ci_default", "config": cfg_nimo, **serialize_stage4_ci(ci_nimo, opt_x=opt_x_nimo)}
    _write_and_record(
        "nimo_reg_stage4_ci_default",
        payload_nimo,
        "stage4_ci",
        "Regularized single-OCC Nimotuzumab Exact FOCE-I warm-start Stage 4 asymptotic CI baseline (hybrid_tangent_fd)",
        cfg_nimo,
        total_time_s=tot_t,
    )


def _extract_synthetic_theolike_iov_occ_cov_baseline(client: mlflow.tracking.MlflowClient) -> None:
    print("\n[WP-3] Extracting synthetic_theolike_iov_occ_cov_analytic_* baselines...")
    df = build_interior_iov_occ_cov_dataset(12)
    batch_id = "synthetic_theolike_iov_occ_cov_analytic_baseline"
    model = _build_synthetic_theolike_iov_occ_cov_model(
        batch_id=batch_id,
        compositional_jet_mode="analytic",
    )
    t0 = time.perf_counter()
    fitted = model.fit2(
        df,
        hessian_source="analytic",
        hessian_method="auto",
        ci_distribution="t",
        robust=True,
        ci_type="both",
        debug_fit=False,
        post_fit=True,
    )
    tot_t = time.perf_counter() - t0
    opt_t = getattr(fitted.fit_result_, "opt_time", None) or getattr(fitted.fit_result_, "execution_time", None)
    cfg = extract_model_config(model)
    obj_key = getattr(
        fitted,
        "fit_objective_name_",
        "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
    )
    fit_data = _serialize_fit(fitted, client, batch_id, "synthetic_theolike_iov_occ_cov_analytic_default", obj_key)
    fit_data["config"] = cfg
    post_data = {"case": "synthetic_theolike_iov_occ_cov_analytic_default", "config": cfg, **_serialize_post_fit(fitted)}
    ci_data = {
        "case": "synthetic_theolike_iov_occ_cov_analytic_stage4_ci_default",
        "config": cfg,
        **serialize_stage4_ci(fitted.fit_result_ci_, opt_x=np.asarray(fitted.fit_result_.x, dtype=np.float64)),
    }

    _write_and_record(
        "synthetic_theolike_iov_occ_cov_analytic_default",
        fit_data,
        "fit",
        "Synthetic N=12 theophylline-like interior IOV + occasion-varying WT covariate Exact FOCE-I fit baseline (analytic)",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )
    _write_and_record(
        "synthetic_theolike_iov_occ_cov_analytic_post_fit_default",
        post_data,
        "post_fit",
        "Synthetic N=12 theophylline-like interior IOV + occasion-varying WT covariate Exact FOCE-I post-fit baseline (analytic)",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )
    _write_and_record(
        "synthetic_theolike_iov_occ_cov_analytic_stage4_ci_default",
        ci_data,
        "stage4_ci",
        "Synthetic N=12 theophylline-like interior IOV + occasion-varying WT covariate Exact FOCE-I Stage 4/5 CI baseline (analytic)",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )


def _extract_nimo_multi_occ_reg_baseline(client: mlflow.tracking.MlflowClient) -> None:
    print("\n[WP-3] Extracting nimo_multi_occ_reg_* baselines...")
    df = load_nimo_multi_occ_dataset()
    batch_id = "nimo_multi_occ_reg_baseline"
    model = _build_nimo_model(
        batch_id=batch_id,
        regularization_func=nimo_objective_regularization_func,
        occasion_col="OCC",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
    )
    t0 = time.perf_counter()
    fitted = model.fit2(
        df,
        hessian_source="analytic",
        hessian_method="auto",
        ci_distribution="z",
        robust=True,
        ci_type="both",
        debug_fit=False,
        post_fit=True,
    )
    tot_t = time.perf_counter() - t0
    opt_t = getattr(fitted.fit_result_, "opt_time", None) or getattr(fitted.fit_result_, "execution_time", None)
    cfg = extract_model_config(model)
    obj_key = getattr(
        fitted,
        "fit_objective_name_",
        "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
    )
    fit_data = _serialize_fit(fitted, client, batch_id, "nimo_multi_occ_reg_default", obj_key)
    fit_data["config"] = cfg
    post_data = {"case": "nimo_multi_occ_reg_default", "config": cfg, **_serialize_post_fit(fitted)}
    ci_data = {
        "case": "nimo_multi_occ_reg_stage4_ci_default",
        "config": cfg,
        **serialize_stage4_ci(fitted.fit_result_ci_, opt_x=np.asarray(fitted.fit_result_.x, dtype=np.float64)),
    }

    _write_and_record(
        "nimo_multi_occ_reg_default",
        fit_data,
        "fit",
        "Full multi-occasion regularized Nimotuzumab TMDD Exact FOCE-I fit baseline",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )
    _write_and_record(
        "nimo_multi_occ_reg_post_fit_default",
        post_data,
        "post_fit",
        "Full multi-occasion regularized Nimotuzumab TMDD post-fit baseline",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )
    _write_and_record(
        "nimo_multi_occ_reg_stage4_ci_default",
        ci_data,
        "stage4_ci",
        "Full multi-occasion regularized Nimotuzumab TMDD Stage 4/5 CI baseline",
        cfg,
        opt_time_s=opt_t,
        total_time_s=tot_t,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract WP-3 Stage 2-5 regression baselines.")
    parser.add_argument(
        "--case",
        choices=["all", "warm_ci", "nimo_reg_ci", "synthetic_theolike_iov_occ_cov", "nimo_multi_occ"],
        default="all",
    )
    args = parser.parse_args()

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        mlflow.set_tracking_uri(f"file://{tmpdir}/mlruns")
        client = mlflow.tracking.MlflowClient()

        if args.case in {"all", "warm_ci"}:
            _extract_warm_ci_baselines()
        elif args.case == "nimo_reg_ci":
            _extract_nimo_reg_stage4_ci_baseline()
        if args.case in {"all", "synthetic_theolike_iov_occ_cov"}:
            _extract_synthetic_theolike_iov_occ_cov_baseline(client)
        if args.case in {"all", "nimo_multi_occ"}:
            _extract_nimo_multi_occ_reg_baseline(client)


if __name__ == "__main__":
    main()

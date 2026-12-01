"""Generate modern default gold standard baseline JSON files using the current library defaults.

Usage (from repo root):
    poetry run python tests/regression/tools/extract_default_baselines.py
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

from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
    TrueLaplaceLoss,
    objective_l2_passthrough,
)
from niceode.tolerances import IVPSolverConfig
from tests.regression.helpers import (
    PUBLICATION_MODEL_KWARGS,
    extract_model_config,
    load_baseline,
    load_nimo_dataset,
    load_theoph_dataset,
    nimo_objective_regularization_func,
)
from tests.regression.tools.baseline_db import record_baseline
from tests.regression.test_theoph_multiode import _build_theoph_model
from tests.regression.test_nimotuzumab_tmdd import _build_nimo_model

BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"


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
        if history:
            trajectory[metric_name] = [[m.step, float(m.value)] for m in history]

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


def extract_theoph(tracking_uri: str, cases: tuple[str, ...] = ("safe", "unsafe", "exact", "true_laplace")):
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    df = load_theoph_dataset()

    if "safe" in cases:
        # 1. Theoph Safe Default
        print("\n[Default Baseline] Fitting Theophylline safe model with modern defaults...")
        batch_safe = "theoph_default_safe_baseline"
        model_safe = _build_theoph_model(
            batch_id=batch_safe,
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )
        t0_safe = time.perf_counter()
        fitted_safe = model_safe.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time_safe = time.perf_counter() - t0_safe
        opt_time_safe = getattr(fitted_safe.fit_result_, "opt_time", None) or getattr(
            fitted_safe.fit_result_, "execution_time", None
        )
        cfg_safe = extract_model_config(model_safe)
        obj_key = "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER__OBJF"
        fit_data = _serialize_fit(fitted_safe, client, batch_safe, "theoph_safe_default", obj_key)
        fit_data["config"] = cfg_safe
        post_fit_data = {"case": "theoph_safe_default", "config": cfg_safe, **_serialize_post_fit(fitted_safe)}

        # Record in SQLite baseline database
        record_baseline(
            case_name="theoph_safe_default",
            payload=fit_data,
            baseline_type="fit",
            description="Phase 3: Fast inner J reuse + xtol=1e-3 default fit",
            config=cfg_safe,
            opt_time_s=opt_time_safe,
            total_time_s=tot_time_safe,
        )
        record_baseline(
            case_name="theoph_safe_post_fit_default",
            payload=post_fit_data,
            baseline_type="post_fit",
            description="Phase 3: Fast inner J reuse + xtol=1e-3 default post-fit",
            config=cfg_safe,
            opt_time_s=opt_time_safe,
            total_time_s=tot_time_safe,
        )

        out_fit = BASELINE_DIR / "theoph_safe_default.json"
        out_post = BASELINE_DIR / "theoph_safe_post_fit_default.json"
        out_fit.write_text(json.dumps(fit_data, indent=2) + "\n")
        out_post.write_text(json.dumps(post_fit_data, indent=2) + "\n")
        print(f"Saved: {out_fit.relative_to(REPO_ROOT)}")
        print(f"Saved: {out_post.relative_to(REPO_ROOT)}")

    if "unsafe" in cases:
        # 2. Theoph Unsafe Default
        print("\n[Default Baseline] Fitting Theophylline unsafe model with modern defaults...")
        batch_unsafe = "theoph_default_unsafe_baseline"
        model_unsafe = _build_theoph_model(
            batch_id=batch_unsafe,
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
        )
        t0_unsafe = time.perf_counter()
        fitted_unsafe = model_unsafe.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time_unsafe = time.perf_counter() - t0_unsafe
        opt_time_unsafe = getattr(fitted_unsafe.fit_result_, "opt_time", None) or getattr(
            fitted_unsafe.fit_result_, "execution_time", None
        )
        cfg_unsafe = extract_model_config(model_unsafe)
        obj_key_unsafe = "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE__OBJF"
        fit_data_unsafe = _serialize_fit(fitted_unsafe, client, batch_unsafe, "theoph_unsafe_default", obj_key_unsafe)
        fit_data_unsafe["config"] = cfg_unsafe
        post_fit_data_unsafe = {"case": "theoph_unsafe_default", "config": cfg_unsafe, **_serialize_post_fit(fitted_unsafe)}

        record_baseline(
            case_name="theoph_unsafe_default",
            payload=fit_data_unsafe,
            baseline_type="fit",
            description="Phase 3: Fast inner J reuse + xtol=1e-3 unsafe default fit",
            config=cfg_unsafe,
            opt_time_s=opt_time_unsafe,
            total_time_s=tot_time_unsafe,
        )
        record_baseline(
            case_name="theoph_unsafe_post_fit_default",
            payload=post_fit_data_unsafe,
            baseline_type="post_fit",
            description="Phase 3: Fast inner J reuse + xtol=1e-3 unsafe default post-fit",
            config=cfg_unsafe,
            opt_time_s=opt_time_unsafe,
            total_time_s=tot_time_unsafe,
        )

        out_fit_unsafe = BASELINE_DIR / "theoph_unsafe_default.json"
        out_post_unsafe = BASELINE_DIR / "theoph_unsafe_post_fit_default.json"
        out_fit_unsafe.write_text(json.dumps(fit_data_unsafe, indent=2) + "\n")
        out_post_unsafe.write_text(json.dumps(post_fit_data_unsafe, indent=2) + "\n")
        print(f"Saved: {out_fit_unsafe.relative_to(REPO_ROOT)}")
        print(f"Saved: {out_post_unsafe.relative_to(REPO_ROOT)}")

    if "exact" in cases:
        # 3. Theoph Exact Default
        print("\n[Default Baseline] Fitting Theophylline exact model with modern defaults...")
        batch_exact = "theoph_default_exact_baseline"
        model_exact = _build_theoph_model(
            batch_id=batch_exact,
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
            exact_focei=True,
        )
        t0_exact = time.perf_counter()
        fitted_exact = model_exact.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time_exact = time.perf_counter() - t0_exact
        opt_time_exact = getattr(fitted_exact.fit_result_, "opt_time", None) or getattr(
            fitted_exact.fit_result_, "execution_time", None
        )
        cfg_exact = extract_model_config(model_exact)
        obj_key_exact = "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF"
        fit_data_exact = _serialize_fit(fitted_exact, client, batch_exact, "theoph_exact_default", obj_key_exact)
        fit_data_exact["config"] = cfg_exact
        post_fit_data_exact = {"case": "theoph_exact_default", "config": cfg_exact, **_serialize_post_fit(fitted_exact)}

        record_baseline(
            case_name="theoph_exact_default",
            payload=fit_data_exact,
            baseline_type="fit",
            description="Phase 4: Exact FOCE-I 2nd-order augmented dynamics + Jacobi trace custom VJP default fit",
            config=cfg_exact,
            opt_time_s=opt_time_exact,
            total_time_s=tot_time_exact,
        )
        record_baseline(
            case_name="theoph_exact_post_fit_default",
            payload=post_fit_data_exact,
            baseline_type="post_fit",
            description="Phase 4: Exact FOCE-I 2nd-order augmented dynamics + Jacobi trace custom VJP default post-fit",
            config=cfg_exact,
            opt_time_s=opt_time_exact,
            total_time_s=tot_time_exact,
        )

        out_fit_exact = BASELINE_DIR / "theoph_exact_default.json"
        out_post_exact = BASELINE_DIR / "theoph_exact_post_fit_default.json"
        out_fit_exact.write_text(json.dumps(fit_data_exact, indent=2) + "\n")
        out_post_exact.write_text(json.dumps(post_fit_data_exact, indent=2) + "\n")
        print(f"Saved: {out_fit_exact.relative_to(REPO_ROOT)}")
        print(f"Saved: {out_post_exact.relative_to(REPO_ROOT)}")

    if "true_laplace" in cases:
        # 4. Theoph True Laplace Default
        print("\n[Default Baseline] Fitting Theophylline True Laplace model with modern defaults...")
        batch_tl = "theoph_default_true_laplace_baseline"
        model_tl = _build_theoph_model(
            batch_id=batch_tl,
            jax_loss=TrueLaplaceLoss,
            true_laplace=True,
        )
        t0_tl = time.perf_counter()
        fitted_tl = model_tl.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time_tl = time.perf_counter() - t0_tl
        opt_time_tl = getattr(fitted_tl.fit_result_, "opt_time", None) or getattr(
            fitted_tl.fit_result_, "execution_time", None
        )
        cfg_tl = extract_model_config(model_tl)
        obj_key_tl = getattr(fitted_tl, "fit_objective_name_", "surrogate_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF")
        fit_data_tl = _serialize_fit(fitted_tl, client, batch_tl, "theoph_true_laplace_default", obj_key_tl)
        fit_data_tl["config"] = cfg_tl
        post_fit_data_tl = {"case": "theoph_true_laplace_default", "config": cfg_tl, **_serialize_post_fit(fitted_tl)}

        record_baseline(
            case_name="theoph_true_laplace_default",
            payload=fit_data_tl,
            baseline_type="fit",
            description="Stage 1: True Laplace 3rd-order augmented dynamics + Jacobi trace custom VJP default fit",
            config=cfg_tl,
            opt_time_s=opt_time_tl,
            total_time_s=tot_time_tl,
        )
        record_baseline(
            case_name="theoph_true_laplace_post_fit_default",
            payload=post_fit_data_tl,
            baseline_type="post_fit",
            description="Stage 1: True Laplace 3rd-order augmented dynamics + Jacobi trace custom VJP default post-fit",
            config=cfg_tl,
            opt_time_s=opt_time_tl,
            total_time_s=tot_time_tl,
        )

        out_fit_tl = BASELINE_DIR / "theoph_true_laplace_default.json"
        out_post_tl = BASELINE_DIR / "theoph_true_laplace_post_fit_default.json"
        out_fit_tl.write_text(json.dumps(fit_data_tl, indent=2) + "\n")
        out_post_tl.write_text(json.dumps(post_fit_data_tl, indent=2) + "\n")
        print(f"Saved: {out_fit_tl.relative_to(REPO_ROOT)}")
        print(f"Saved: {out_post_tl.relative_to(REPO_ROOT)}")


def extract_theoph_ivp_configs(tracking_uri: str):
    """Extract Theophylline default baselines for extended IVP solver configurations."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    df = load_theoph_dataset()

    specs = [
        (
            "theoph_exact_cascade_3x_default",
            "theoph_exact_cascade_3x_post_fit_default",
            "theoph_default_exact_cascade_3x_baseline",
            "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            "Theophylline Exact FOCEi with 3x IVP tolerance cascade + order-partitioned norm",
            {
                "jax_loss": FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
                "exact_focei": True,
                "ivp_solver_config": IVPSolverConfig(
                    enable_ivp_tol_cascade=True,
                    inter_order_relaxation_factor=3.0,
                    use_order_partitioned_norm=True,
                ),
            },
        ),
        (
            "theoph_exact_adjoint_seminorm_default",
            "theoph_exact_adjoint_seminorm_post_fit_default",
            "theoph_default_exact_adjoint_seminorm_baseline",
            "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            "Theophylline Exact FOCEi with adjoint seminorm (ungrouped physical-state RMS)",
            {
                "jax_loss": FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
                "exact_focei": True,
                "ivp_solver_config": IVPSolverConfig(
                    use_adjoint_seminorm=True,
                    use_order_partitioned_norm=False,
                ),
            },
        ),
        (
            "theoph_true_laplace_ungrouped_rms_default",
            "theoph_true_laplace_ungrouped_rms_post_fit_default",
            "theoph_default_true_laplace_ungrouped_rms_baseline",
            "surrogate_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            "Theophylline True Laplace with ungrouped global RMS norm (cascade off)",
            {
                "jax_loss": TrueLaplaceLoss,
                "true_laplace": True,
                "ivp_solver_config": IVPSolverConfig(
                    use_order_partitioned_norm=False,
                    enable_ivp_tol_cascade=False,
                ),
            },
        ),
        (
            "theoph_true_laplace_cascade_3x_default",
            "theoph_true_laplace_cascade_3x_post_fit_default",
            "theoph_default_true_laplace_cascade_3x_baseline",
            "surrogate_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            "Theophylline True Laplace with 3x IVP tolerance cascade + order-partitioned norm",
            {
                "jax_loss": TrueLaplaceLoss,
                "true_laplace": True,
                "ivp_solver_config": IVPSolverConfig(
                    enable_ivp_tol_cascade=True,
                    inter_order_relaxation_factor=3.0,
                    use_order_partitioned_norm=True,
                ),
            },
        ),
        (
            "theoph_true_laplace_adjoint_seminorm_default",
            "theoph_true_laplace_adjoint_seminorm_post_fit_default",
            "theoph_default_true_laplace_adjoint_seminorm_baseline",
            "surrogate_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT__OBJF",
            "Theophylline True Laplace with adjoint seminorm (ungrouped physical-state RMS)",
            {
                "jax_loss": TrueLaplaceLoss,
                "true_laplace": True,
                "ivp_solver_config": IVPSolverConfig(
                    use_adjoint_seminorm=True,
                    use_order_partitioned_norm=False,
                ),
            },
        ),
    ]

    for fit_case, post_case, batch_id, default_obj_key, desc, model_kwargs in specs:
        print(f"\n[Extended IVP Baseline] Fitting {fit_case}...")
        model = _build_theoph_model(batch_id=batch_id, **model_kwargs)
        t0 = time.perf_counter()
        fitted = model.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time = time.perf_counter() - t0
        opt_time = getattr(fitted.fit_result_, "opt_time", None) or getattr(
            fitted.fit_result_, "execution_time", None
        )
        cfg = extract_model_config(model)
        obj_key = getattr(fitted, "fit_objective_name_", default_obj_key)
        fit_data = _serialize_fit(fitted, client, batch_id, fit_case, obj_key)
        fit_data["config"] = cfg
        post_fit_data = {"case": fit_case, "config": cfg, **_serialize_post_fit(fitted)}

        record_baseline(
            case_name=fit_case,
            payload=fit_data,
            baseline_type="fit",
            description=f"{desc} fit",
            config=cfg,
            opt_time_s=opt_time,
            total_time_s=tot_time,
        )
        record_baseline(
            case_name=post_case,
            payload=post_fit_data,
            baseline_type="post_fit",
            description=f"{desc} post-fit",
            config=cfg,
            opt_time_s=opt_time,
            total_time_s=tot_time,
        )

        out_fit = BASELINE_DIR / f"{fit_case}.json"
        out_post = BASELINE_DIR / f"{post_case}.json"
        out_fit.write_text(json.dumps(fit_data, indent=2) + "\n")
        out_post.write_text(json.dumps(post_fit_data, indent=2) + "\n")
        print(f"Saved: {out_fit.relative_to(REPO_ROOT)}")
        print(f"Saved: {out_post.relative_to(REPO_ROOT)}")


def extract_nimo(tracking_uri: str, include_unregularized: bool = True):
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    df = load_nimo_dataset()
    obj_key = "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER__OBJF"

    if include_unregularized:
        # 1. Nimo Unregularized Default
        print("\n[Default Baseline] Fitting Nimotuzumab unregularized model with modern defaults...")
        batch_noreg = "nimo_default_noreg_baseline"
        model_noreg = _build_nimo_model(
            batch_id=batch_noreg,
            regularization_func=objective_l2_passthrough,
        )
        t0_noreg = time.perf_counter()
        fitted_noreg = model_noreg.fit2(
            df,
            ci_level=0.95,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time_noreg = time.perf_counter() - t0_noreg
        opt_time_noreg = getattr(fitted_noreg.fit_result_, "opt_time", None) or getattr(
            fitted_noreg.fit_result_, "execution_time", None
        )
        cfg_noreg = extract_model_config(model_noreg)
        fit_data_noreg = _serialize_fit(fitted_noreg, client, batch_noreg, "nimo_noreg_default", obj_key)
        fit_data_noreg["config"] = cfg_noreg

        record_baseline(
            case_name="nimo_noreg_default",
            payload=fit_data_noreg,
            baseline_type="fit",
            description="Phase 3: Fast inner J reuse + xtol=1e-3 unregularized default fit",
            config=cfg_noreg,
            opt_time_s=opt_time_noreg,
            total_time_s=tot_time_noreg,
        )

        out_noreg = BASELINE_DIR / "nimo_noreg_default.json"
        out_noreg.write_text(json.dumps(fit_data_noreg, indent=2) + "\n")
        print(f"Saved: {out_noreg.relative_to(REPO_ROOT)}")

    # 2. Nimo Regularized Default
    print("\n[Default Baseline] Fitting Nimotuzumab regularized model with modern defaults...")
    batch_reg = "nimo_default_reg_baseline"
    model_reg = _build_nimo_model(
        batch_id=batch_reg,
        regularization_func=nimo_objective_regularization_func,
    )
    t0_reg = time.perf_counter()
    fitted_reg = model_reg.fit2(
        df,
        ci_level=0.95,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )
    tot_time_reg = time.perf_counter() - t0_reg
    opt_time_reg = getattr(fitted_reg.fit_result_, "opt_time", None) or getattr(
        fitted_reg.fit_result_, "execution_time", None
    )
    cfg_reg = extract_model_config(model_reg)
    fit_data_reg = _serialize_fit(fitted_reg, client, batch_reg, "nimo_reg_default", obj_key)
    fit_data_reg["config"] = cfg_reg

    record_baseline(
        case_name="nimo_reg_default",
        payload=fit_data_reg,
        baseline_type="fit",
        description="Phase 3: Fast inner J reuse + xtol=1e-3 regularized default fit",
        config=cfg_reg,
        opt_time_s=opt_time_reg,
        total_time_s=tot_time_reg,
    )

    out_reg = BASELINE_DIR / "nimo_reg_default.json"
    out_reg.write_text(json.dumps(fit_data_reg, indent=2) + "\n")
    print(f"Saved: {out_reg.relative_to(REPO_ROOT)}")


def extract_nimo_pub_noreg(tracking_uri: str):
    """Extract and record publication baseline for unregularized Nimotuzumab TMDD."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    df = load_nimo_dataset()

    print("\n[Publication Baseline] Fitting Nimotuzumab unregularized model in publication_mode...")
    batch_noreg_pub = "nimo_pub_noreg_baseline"
    model_noreg_pub = _build_nimo_model(
        batch_id=batch_noreg_pub,
        regularization_func=objective_l2_passthrough,
        **PUBLICATION_MODEL_KWARGS,
    )
    t0 = time.perf_counter()
    fitted = model_noreg_pub.fit2(
        df,
        ci_level=0.95,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
        post_fit=True,
    )
    tot_time = time.perf_counter() - t0
    opt_time = getattr(fitted.fit_result_, "opt_time", None) or getattr(
        fitted.fit_result_, "execution_time", None
    )
    cfg = extract_model_config(model_noreg_pub)
    obj_key = "surrogate_FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER__OBJF"
    fit_data = _serialize_fit(fitted, client, batch_noreg_pub, "nimo_noreg", obj_key)
    fit_data["source"]["default_cascade"] = False
    fit_data["config"] = cfg

    record_baseline(
        case_name="nimo_noreg",
        payload=fit_data,
        baseline_type="fit",
        description="Publication mode unregularized fit (post-refactor XLA graph)",
        config=cfg,
        speedup_flags="[pub]",
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )

    out_path = BASELINE_DIR / "nimo_noreg.json"
    out_path.write_text(json.dumps(fit_data, indent=2) + "\n")
    print(f"Saved: {out_path.relative_to(REPO_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=[
            "all",
            "theoph",
            "theoph_exact",
            "theoph_true_laplace",
            "theoph_ivp_configs",
            "nimo",
            "nimo_reg",
            "nimo_pub_noreg",
        ],
        default="all",
        help="Which model family to extract default baselines for.",
    )
    args = parser.parse_args()

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{tmpdir}/mlruns"
        if args.case in ("all", "theoph"):
            extract_theoph(tracking_uri)
        elif args.case == "theoph_exact":
            extract_theoph(tracking_uri, cases=("exact",))
        elif args.case == "theoph_true_laplace":
            extract_theoph(tracking_uri, cases=("true_laplace",))
        if args.case in ("all", "theoph_ivp_configs"):
            extract_theoph_ivp_configs(tracking_uri)
        if args.case in ("all", "nimo"):
            extract_nimo(tracking_uri)
        elif args.case == "nimo_reg":
            extract_nimo(tracking_uri, include_unregularized=False)
        if args.case in ("all", "nimo_pub_noreg"):
            extract_nimo_pub_noreg(tracking_uri)

    print("\n[Done] All requested baselines extracted successfully.")


if __name__ == "__main__":
    main()

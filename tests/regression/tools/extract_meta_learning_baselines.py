"""Generate Stage 6 meta-learning & ARD gold-standard baselines (JSON + SQLite).

Usage (from repo root):
    poetry run python tests/regression/tools/extract_meta_learning_baselines.py
"""

from __future__ import annotations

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

from tests.regression.helpers import extract_model_config
from tests.regression.test_meta_learning_regression import (
    build_stage6_ard_screening_case,
    build_stage6_super_subject_case,
    run_stage6_bilevel_subcase,
)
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
        numeric_ci = {}
        for k, v in fitted_model.fit_result_ci_.items():
            if isinstance(v, (str, bool, dict)) or v is None:
                continue
            try:
                arr = np.asarray(v, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            numeric_ci[k] = arr.tolist()
        res["ci"] = numeric_ci
    return _to_json_safe(res)


def _save_and_record(
    case_name: str,
    payload: dict,
    baseline_type: str,
    description: str,
    config: dict,
    opt_time_s: float | None,
    total_time_s: float | None,
) -> None:
    record_baseline(
        case_name=case_name,
        payload=payload,
        baseline_type=baseline_type,
        description=description,
        config=config,
        opt_time_s=opt_time_s,
        total_time_s=total_time_s,
    )
    out_path = BASELINE_DIR / f"{case_name}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved: {out_path.relative_to(REPO_ROOT)}")


def _extract_ard_screening_baseline() -> None:
    print("\n[Stage 6 Baseline] Fitting ARD screening default case...")
    model, df = build_stage6_ard_screening_case(batch_id="stage6_ard_screening_default")

    t0 = time.perf_counter()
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
    tot_time = time.perf_counter() - t0

    fr = model.fit_result_
    opt_time = getattr(fr, "opt_time", None) or getattr(fr, "execution_time", None)
    cfg = extract_model_config(model)
    ard_df = res["ard_summary_df"]

    post_fit_payload = {
        "case": "stage6_ard_screening_default",
        "config": cfg,
        **_serialize_post_fit(model),
    }
    meta_payload = {
        "case": "stage6_ard_screening_default",
        "config": cfg,
        "final": {
            "objective": float(fr.fun),
            "neg2_loglikelihood": float(fr.neg2ll),
            "nit": int(fr.nit),
            "success": bool(fr.success),
        },
        "final_params": {
            str(row["param_name"]): float(row["estimate"])
            for _, row in ard_df.iterrows()
        },
        "stage6": {
            "method": res["method"],
            "ard_prune_method": res["ard_prune_method"],
            "param_names": ard_df["param_name"].astype(str).tolist(),
            "selected": ard_df["selected"].astype(bool).tolist(),
            "pruned": ard_df["pruned"].astype(bool).tolist(),
            "ard_estimates": ard_df["estimate"].to_numpy(dtype=float).tolist(),
            "lambdas": np.asarray(res["lambdas"], dtype=float).tolist(),
            "gamma_group": np.asarray(res["gamma_group"], dtype=float).tolist(),
            "neg_log_evidence": float(res["eb_step_last"]["neg_log_evidence"]),
            "em_iters": len(res["em_history"]),
        },
    }

    _save_and_record(
        case_name="stage6_ard_screening_post_fit_default",
        payload=post_fit_payload,
        baseline_type="post_fit",
        description="Stage 6 Fast-SBL MacKay ARD screening post-fit (N=12, 1 true + 2 noise)",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )
    _save_and_record(
        case_name="stage6_ard_screening_meta_default",
        payload=meta_payload,
        baseline_type="meta_learning",
        description="Stage 6 Fast-SBL MacKay ARD screening summary & lambdas (N=12, 1 true + 2 noise)",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )


def _extract_super_subject_and_bilevel_baseline() -> None:
    print("\n[Stage 6 Baseline] Fitting super-subject pooling + bilevel IFT case...")
    model, df_sites = build_stage6_super_subject_case(batch_id="stage6_super_subject_default")

    t0 = time.perf_counter()
    res = model.fit_empirical_bayes(
        df_sites,
        ard_covariates=False,
        super_subject_groups={"SITE": "SITE_"},
        init_lambda=1.0,
        max_em_iters=3,
        log_to_mlflow=True,
        run_post_fit=True,
    )
    bilevel_summary = run_stage6_bilevel_subcase()
    tot_time = time.perf_counter() - t0

    fr = model.fit_result_
    opt_time = getattr(fr, "opt_time", None) or getattr(fr, "execution_time", None)
    cfg = extract_model_config(model)
    pool_df = res["pooling_summary_df"]
    row_pool = pool_df.iloc[0]

    post_fit_payload = {
        "case": "stage6_super_subject_and_bilevel_default",
        "config": cfg,
        **_serialize_post_fit(model),
    }
    meta_payload = {
        "case": "stage6_super_subject_and_bilevel_default",
        "config": cfg,
        "final": {
            "objective": float(fr.fun),
            "neg2_loglikelihood": float(fr.neg2ll),
            "nit": int(fr.nit),
            "success": bool(fr.success),
        },
        "final_params": {
            "omega_sd_pool": float(row_pool["omega_sd_pool"]),
            "lambda_precision": float(row_pool["lambda_precision"]),
            "gamma_total": float(row_pool["gamma_total"]),
        },
        "stage6": {
            "method": res["method"],
            "n_levels": int(row_pool["n_levels"]),
            "omega_sd_pool": float(row_pool["omega_sd_pool"]),
            "gamma_total": float(row_pool["gamma_total"]),
            "lambdas": np.asarray(res["lambdas"], dtype=float).tolist(),
            "gamma_group": np.asarray(res["gamma_group"], dtype=float).tolist(),
            "neg_log_evidence": float(res["eb_step_last"]["neg_log_evidence"]),
            "em_iters": len(res["em_history"]),
            "bilevel": bilevel_summary,
        },
    }

    _save_and_record(
        case_name="stage6_super_subject_post_fit_default",
        payload=post_fit_payload,
        baseline_type="post_fit",
        description="Stage 6 Super-subject site pooling post-fit (N=16, 4 sites, well-identified omega_cl=0.30)",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )
    _save_and_record(
        case_name="stage6_super_subject_meta_default",
        payload=meta_payload,
        baseline_type="meta_learning",
        description="Stage 6 Super-subject site pooling & pointwise IFT/bilevel baseline",
        config=cfg,
        opt_time_s=opt_time,
        total_time_s=tot_time,
    )


def main() -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{Path(tmpdir).resolve()}/mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        _extract_ard_screening_baseline()
        _extract_super_subject_and_bilevel_baseline()


if __name__ == "__main__":
    main()

"""Generate post-fit gold standard baseline JSON files using the pre-refactor fit2 method.

Usage (from repo root):
    poetry run python tests/regression/tools/extract_post_fit_baselines.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp
import numpy as np
import pandas as pd

from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
)
from tests.regression.helpers import load_theoph_dataset
from tests.regression.test_theoph_multiode import _build_theoph_model

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"


def _serialize_post_fit(fitted_model) -> dict:
    fr = fitted_model.fit_result_
    res = {
        "fun": float(fr.fun),
        "neg2ll": float(fr.neg2ll),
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


def extract_theoph_safe():
    print("Fitting Theophylline safe model...")
    df = load_theoph_dataset()
    model = _build_theoph_model(
        batch_id="theoph_post_fit_safe_gold",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
    )
    data = {"case": "theoph_safe", **_serialize_post_fit(fitted_model)}
    out_path = BASELINE_DIR / "theoph_safe_post_fit.json"
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved: {out_path.relative_to(REPO_ROOT)}")


def extract_theoph_unsafe():
    print("Fitting Theophylline unsafe model...")
    df = load_theoph_dataset()
    model = _build_theoph_model(
        batch_id="theoph_post_fit_unsafe_gold",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
    )
    fitted_model = model.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=False,
    )
    data = {"case": "theoph_unsafe", **_serialize_post_fit(fitted_model)}
    out_path = BASELINE_DIR / "theoph_unsafe_post_fit.json"
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved: {out_path.relative_to(REPO_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=["all", "theoph_safe", "theoph_unsafe"],
        default="all",
        help="Test case to run and extract.",
    )
    args = parser.parse_args()

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    if args.case in ("all", "theoph_safe"):
        extract_theoph_safe()
    if args.case in ("all", "theoph_unsafe"):
        extract_theoph_unsafe()


if __name__ == "__main__":
    main()

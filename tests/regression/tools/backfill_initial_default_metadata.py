"""Backfill missing metadata for initial default baselines (unaccelerated default cascade).

Runs the model in unaccelerated mode (reuse_inner_sensitivities=False, reuse_omega_inversion=False)
while allowing tolerances to 'set themselves' via modern default tolerance cascade (tol_mode='1').
Updates records in regression_baselines.sqlite with exact opt_time_s, total_time_s, and config_json.

Usage:
    poetry run python tests/regression/tools/backfill_initial_default_metadata.py --case theoph
    poetry run python tests/regression/tools/backfill_initial_default_metadata.py --case nimo
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import mlflow

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
    objective_l2_passthrough,
)
from tests.regression.helpers import (
    extract_model_config,
    load_nimo_dataset,
    load_theoph_dataset,
    nimo_objective_regularization_func,
)
from tests.regression.test_nimotuzumab_tmdd import _build_nimo_model
from tests.regression.test_theoph_multiode import _build_theoph_model
from tests.regression.tools.baseline_db import DB_PATH, get_db_connection, init_db


def update_baseline_metadata(
    record_id: int,
    opt_time_s: float,
    total_time_s: float,
    config: dict,
    diff_neg2ll_objf: float,
):
    init_db()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE baselines
            SET opt_time_s = ?,
                total_time_s = ?,
                config_json = ?,
                diff_neg2ll_objf = ?,
                speedup_flags = NULL
            WHERE id = ?;
            """,
            (
                opt_time_s,
                total_time_s,
                json.dumps(config),
                diff_neg2ll_objf,
                record_id,
            ),
        )
        conn.commit()
        print(f"[Backfill] Updated record #{record_id} with opt_time={opt_time_s:.2f}s, tot_time={total_time_s:.2f}s")


def backfill_theoph():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{tmpdir}/mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        df = load_theoph_dataset()

        # 1. Theoph Safe (Record 6 & 8)
        print("\n[Backfill] Running Theophylline safe with unaccelerated default cascade...")
        model_safe = _build_theoph_model(
            batch_id="theoph_backfill_safe",
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
            publication_mode=False,
            reuse_inner_sensitivities=False,
            reuse_omega_inversion=False,
        )
        t0 = time.perf_counter()
        fitted_safe = model_safe.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time = time.perf_counter() - t0
        opt_time = getattr(fitted_safe.fit_result_, "opt_time", None) or getattr(
            fitted_safe.fit_result_, "execution_time", None
        )
        cfg = extract_model_config(model_safe)
        diff_neg2ll = float(fitted_safe.fit_result_.neg2ll) - float(fitted_safe.fit_result_.fun)

        update_baseline_metadata(6, opt_time, tot_time, cfg, diff_neg2ll)
        update_baseline_metadata(8, opt_time, tot_time, cfg, diff_neg2ll)

        # 2. Theoph Unsafe (Record 10 & 12)
        print("\n[Backfill] Running Theophylline unsafe with unaccelerated default cascade...")
        model_unsafe = _build_theoph_model(
            batch_id="theoph_backfill_unsafe",
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
            publication_mode=False,
            reuse_inner_sensitivities=False,
            reuse_omega_inversion=False,
        )
        t0 = time.perf_counter()
        fitted_unsafe = model_unsafe.fit2(
            df,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time = time.perf_counter() - t0
        opt_time = getattr(fitted_unsafe.fit_result_, "opt_time", None) or getattr(
            fitted_unsafe.fit_result_, "execution_time", None
        )
        cfg_unsafe = extract_model_config(model_unsafe)
        diff_neg2ll_unsafe = float(fitted_unsafe.fit_result_.neg2ll) - float(fitted_unsafe.fit_result_.fun)

        update_baseline_metadata(10, opt_time, tot_time, cfg_unsafe, diff_neg2ll_unsafe)
        update_baseline_metadata(12, opt_time, tot_time, cfg_unsafe, diff_neg2ll_unsafe)


def backfill_nimo():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{tmpdir}/mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        df = load_nimo_dataset()

        # 1. Nimo Unregularized (Record 2)
        print("\n[Backfill] Running Nimotuzumab unregularized with unaccelerated default cascade...")
        model_noreg = _build_nimo_model(
            batch_id="nimo_backfill_noreg",
            regularization_func=objective_l2_passthrough,
            publication_mode=False,
            reuse_inner_sensitivities=False,
            reuse_omega_inversion=False,
        )
        t0 = time.perf_counter()
        fitted_noreg = model_noreg.fit2(
            df,
            ci_level=0.95,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time = time.perf_counter() - t0
        opt_time = getattr(fitted_noreg.fit_result_, "opt_time", None) or getattr(
            fitted_noreg.fit_result_, "execution_time", None
        )
        cfg = extract_model_config(model_noreg)
        diff_neg2ll = float(fitted_noreg.fit_result_.neg2ll) - float(fitted_noreg.fit_result_.fun)
        update_baseline_metadata(2, opt_time, tot_time, cfg, diff_neg2ll)

        # 2. Nimo Regularized (Record 4)
        print("\n[Backfill] Running Nimotuzumab regularized with unaccelerated default cascade...")
        model_reg = _build_nimo_model(
            batch_id="nimo_backfill_reg",
            regularization_func=nimo_objective_regularization_func,
            publication_mode=False,
            reuse_inner_sensitivities=False,
            reuse_omega_inversion=False,
        )
        t0 = time.perf_counter()
        fitted_reg = model_reg.fit2(
            df,
            ci_level=0.95,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=False,
            post_fit=True,
        )
        tot_time = time.perf_counter() - t0
        opt_time = getattr(fitted_reg.fit_result_, "opt_time", None) or getattr(
            fitted_reg.fit_result_, "execution_time", None
        )
        cfg_reg = extract_model_config(model_reg)
        diff_neg2ll_reg = float(fitted_reg.fit_result_.neg2ll) - float(fitted_reg.fit_result_.fun)
        update_baseline_metadata(4, opt_time, tot_time, cfg_reg, diff_neg2ll_reg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=["all", "theoph", "nimo"],
        default="all",
        help="Which model family to backfill metadata for.",
    )
    args = parser.parse_args()

    if args.case in ("all", "theoph"):
        backfill_theoph()
    if args.case in ("all", "nimo"):
        backfill_nimo()

    print("\n[Done] Baseline metadata backfill completed.")


if __name__ == "__main__":
    main()

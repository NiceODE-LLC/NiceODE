from __future__ import annotations

import dataclasses
import inspect
import io
import json
import math
import os
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import joblib as jb
import numpy as np
import pandas as pd
import mlflow
from diffrax import Kvaerno5
from niceode.utils import (
    ExtremeBoundsConfig,
    ODESolverConfig,
    OptimizerConfig,
    ToleranceConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = Path(__file__).resolve().parent / "baselines"

THEOPH_DATA_PATH = REPO_ROOT / "method_comparison/theoph/pub_archive/theo_r_base.jb"
NIMO_DATA_PATH = REPO_ROOT / "method_comparison/nimo_physio/pub_archive/nimo_r_occ1.jb"
NIMO_MULTI_OCC_DATA_PATH = REPO_ROOT / "method_comparison/nimo_physio/pub_archive/nimo_r_base.jb"
THEO_MD_DATA_PATH = REPO_ROOT / "data/theo_md/theo_md_df.jb"


def load_theoph_dataset() -> pd.DataFrame:
    """Load and preprocess the Theophylline multi-ODE dataset."""
    with open(THEOPH_DATA_PATH, "rb") as f:
        df = jb.load(f)

    df.loc[df["AMT"] == 0.0, "AMT"] = pd.NA
    df["AMT"] = df["AMT"].ffill()
    df = df.loc[df["EVID"] == 0, :].copy()
    df["WITHIN_SUBJ_DOSE_OCC"] = 0

    # Split dataset into alternating even and odd subject ODE outputs
    df_evens = df.loc[df["ID"].astype(float) % 2 == 0, :].copy()
    df_evens["DV_alt"] = df_evens["DV"].copy()
    df_evens["DV"] = np.nan
    df_odds = df.loc[df["ID"].astype(float) % 2 != 0, :].copy()
    df = pd.concat([df_odds, df_evens], ignore_index=True).sort_values(
        by=["ID", "TIME"]
    )
    df["IC_0"] = 0.0
    return df


def load_nimo_dataset() -> pd.DataFrame:
    """Load and preprocess the Nimotuzumab TMDD dataset (OCC1)."""
    with open(NIMO_DATA_PATH, "rb") as f:
        nimo_occ1 = jb.load(f)

    nimo_occ1_py = nimo_occ1.copy()
    nimo_occ1_py.loc[nimo_occ1_py["EVID"] != 0, "DV"] = np.nan
    nimo_occ1_py["IC_C1_C3"] = 0.0
    return nimo_occ1_py


def load_nimo_multi_occ_dataset() -> pd.DataFrame:
    """Load and preprocess the full multi-occasion Nimotuzumab TMDD dataset (nimo_r_base)."""
    with open(NIMO_MULTI_OCC_DATA_PATH, "rb") as f:
        nimo_base = jb.load(f)

    nimo_base_py = nimo_base.copy()
    nimo_base_py.loc[nimo_base_py["EVID"] != 0, "DV"] = np.nan
    nimo_base_py["IC_C1_C3"] = 0.0
    nimo_base_py = nimo_base_py.sort_values(
        by=["ID", "OCC", "TIME"], kind="mergesort"
    ).reset_index(drop=True)
    return nimo_base_py


def build_interior_iov_occ_cov_dataset(n_subjects: int = 12) -> pd.DataFrame:
    """Construct the seeded interior N=12 multi-occasion IOV + occasion-varying WT cohort."""
    from tests.test_compositional_jet_iov_stage5 import _build_test_interior_iov_df

    return _build_test_interior_iov_df(n_subjects=n_subjects)


def load_theo_md_dataset() -> pd.DataFrame:
    """Load the preprocessed, type-cast Multiple-Dose Theophylline dataset (theo_md)."""
    if not THEO_MD_DATA_PATH.exists():
        from tests.regression.tools.prepare_theo_md import prepare_theo_md_dataset
        return prepare_theo_md_dataset(THEO_MD_DATA_PATH.parent)

    with open(THEO_MD_DATA_PATH, "rb") as f:
        df = jb.load(f)
    return df


def load_baseline(case_name: str) -> dict:
    """Load the reference baseline JSON for a test case (querying SQLite DB first, falling back to JSON)."""
    try:
        from tests.regression.tools.baseline_db import get_latest_baseline

        db_payload = get_latest_baseline(case_name)
        if db_payload is not None:
            return db_payload
    except Exception:
        pass

    path = BASELINE_DIR / f"{case_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Baseline file not found: {path}")
    with open(path) as f:
        return json.load(f)


def load_historical_baseline(case_name: str) -> dict:
    """Load the earliest (initial seeded) reference baseline for a test case."""
    try:
        from tests.regression.tools.baseline_db import get_first_baseline

        db_payload = get_first_baseline(case_name)
        if db_payload is not None:
            return db_payload
    except Exception:
        pass

    return load_baseline(case_name)


def extract_model_config(model) -> dict:
    """Extract full parameterization, solver tolerances, optimizer settings, and acceleration flags from CompartmentalModel."""
    tol_dict = {}
    tol_cfg = getattr(model, "tolerance_config", getattr(model, "tol_config", None))
    if tol_cfg is not None:
        tol_dict = {
            k: v
            for k, v in dataclasses.asdict(tol_cfg).items()
            if v is not None
        }
    ode_dict = {}
    ivp_cfg = getattr(model, "ivp_solver_config", None) or getattr(model, "ode_solver_config", None)
    if ivp_cfg is not None:
        for k, v in dataclasses.asdict(ivp_cfg).items():
            if v is not None:
                ode_dict[k] = (
                    str(v) if not isinstance(v, (int, float, bool, str)) else v
                )

    opt_dict = {}
    outer_cfg = getattr(model, "outer_optimizer_config", None) or getattr(model, "optimizer_config", None)
    if outer_cfg is not None:
        for k, v in dataclasses.asdict(outer_cfg).items():
            if v is not None:
                opt_dict[k] = (
                    str(v) if not isinstance(v, (int, float, bool, str)) else v
                )

    inner_opt_dict = {}
    inner_cfg = getattr(model, "inner_optimizer_config", None)
    if inner_cfg is not None:
        for k, v in dataclasses.asdict(inner_cfg).items():
            if v is not None:
                inner_opt_dict[k] = (
                    str(v) if not isinstance(v, (int, float, bool, str)) else v
                )

    jax_loss_obj = getattr(model, "jax_loss", None)
    jax_loss_name = getattr(jax_loss_obj, "__name__", None) or (
        str(jax_loss_obj) if jax_loss_obj is not None else None
    )

    return {
        "publication_mode": getattr(model, "publication_mode", False),
        "reuse_inner_sensitivities": getattr(model, "reuse_inner_sensitivities", True),
        "reuse_omega_inversion": getattr(model, "reuse_omega_inversion", True),
        "exact_focei": getattr(model, "exact_focei", False),
        "true_laplace": getattr(model, "true_laplace", False),
        "jax_loss": jax_loss_name,
        "tolerances": tol_dict,
        "ode_solver": ode_dict,
        "optimizer": opt_dict,
        "inner_optimizer": inner_opt_dict,
    }


def nimo_objective_regularization_func(
    total_loss, log_pop_coeff, pop_coeff_unpack_map, omega2, sigma2_add, sigma_prop
):
    """Applies weakly informative physiological L2 priors to the FOCE-I objective function."""
    penalty = 0.0

    priors = {
        "v1": (3.0, 0.1),
        "v2": (2.75, 0.2),
        "cl": (0.008, 0.1),
        "Q": (0.03, 0.2),
        "kss": (0.5, 0.5),
        "kint": (0.35, 0.2),
        "ksyn": (0.1, 0.5),
        "kdeg": (0.06, 0.2),
    }

    pop_coeff_penalty_array = jnp.zeros_like(log_pop_coeff)

    for param_name, (true_mean, log_sd) in priors.items():
        if param_name in pop_coeff_unpack_map:
            idx = pop_coeff_unpack_map[param_name]
            current_log_val = log_pop_coeff[idx]
            prior_log_mean = jnp.log(true_mean)
            lambda_weight = 1.0 / (2.0 * (log_sd**2))
            _penalty = lambda_weight * (current_log_val - prior_log_mean) ** 2
            penalty += _penalty
            pop_coeff_penalty_array = pop_coeff_penalty_array.at[idx].set(_penalty)

    omega = jnp.sqrt(jnp.diag(omega2))
    omega_priors = [
        (0.30, 0.15),  # idx 0: omega_cl
        (0.50, 0.20),  # idx 1: omega_kss
        (0.60, 0.30),  # idx 2: omega_ksyn
        (0.10, 0.05),  # idx 3: omega_v1
    ]

    omega_penalty_array = jnp.zeros(len(omega_priors))
    for i, (prior_mean, prior_sd) in enumerate(omega_priors):
        lambda_weight = 1.0 / (2.0 * (prior_sd**2))
        _penalty = lambda_weight * (omega[i] - prior_mean) ** 2
        penalty += _penalty
        omega_penalty_array = omega_penalty_array.at[i].set(_penalty)

    sigma_penalty_array = jnp.zeros(2)
    sigma = [jnp.sqrt(sigma2_add[0]), sigma_prop[0]]
    sigma_priors = [(0.20, 1.0)]
    for i, (prior_mean, prior_sd) in enumerate(sigma_priors):
        lambda_weight = 1.0 / (2.0 * (prior_sd**2))
        _penalty = lambda_weight * (sigma[i] - prior_mean) ** 2
        penalty += _penalty
        sigma_penalty_array = sigma_penalty_array.at[i].set(_penalty)

    full_penalty_array = jnp.concatenate(
        [pop_coeff_penalty_array, sigma_penalty_array, omega_penalty_array]
    )
    return total_loss + penalty, (penalty, full_penalty_array)


def extract_publication_tolerances() -> ToleranceConfig:
    """Derives publication tolerances by setting 0th-order ODE solver tolerances equal to augdyn tolerances from tol_mode='1'.

    In the publication code (prior to the default cascade refactor), the 0th-order ODE
    solver inherited the augmented dynamics tolerances (2.5e-5). This helper constructs
    a ToleranceConfig in tol_mode='1', sets ode_solver tolerances equal to augdyn tolerances,
    and returns the resulting configuration object.
    """
    return ToleranceConfig(
        tol_mode="1",
        optimizer_outer_gtol=1e-2,
        optimizer_inner_gtol=5e-4,
        optimizer_outer_xtol=1e-8,
        augdyn_ode_solver_atol=2.5e-5,
        augdyn_ode_solver_rtol=2.5e-5,
        ode_solver_atol=2.5e-5,
        ode_solver_rtol=2.5e-5,
    )


PUBLICATION_TOLERANCE_CONFIG = extract_publication_tolerances()

PUBLICATION_OPTIMIZER_CONFIG = OptimizerConfig(
    outer_optimizer="scipy-trust-constr",
    scipy_maxiter=2000,
    scipy_tol=None,
    scipy_options=None,
    outer_optimistix_options=None,
)

PUBLICATION_ODE_SOLVER_CONFIG = ODESolverConfig(
    ode_solver=Kvaerno5,
    augdyn_ode_solver=Kvaerno5,
    ode_stepsize_controller=None,
    augdyn_ode_stepsize_controller=None,
    ode_stepsize_controller_kwargs=None,
    augdyn_ode_stepsize_controller_kwargs=None,
    enable_ivp_tol_cascade=False,
    use_adjoint_seminorm=False,
    use_order_partitioned_norm=False,
    ode_dt0=0.1,
    augdyn_ode_dt0=0.1,
    ode_max_steps=10000,
    augdyn_ode_max_steps=1000000,
)

PUBLICATION_EXTREME_BOUNDS_CONFIG = ExtremeBoundsConfig(
    sigma2_add_extreme_lower_clip=None,
    sigma2_add_extreme_upper_clip=1e3,
    sigma_prop_extreme_lower_clip=None,
    sigma_prop_extreme_upper_clip=1e3,
    omega2_extreme_lower_clip=1e-3,
    omega2_extreme_upper_clip=1e4,
    log_ode_coeff_extreme_upper_clip_outer=12.0,
    log_ode_coeff_extreme_lower_clip_outer=-12.0,
    log_ode_coeff_extreme_upper_clip_inner=30.0,
    log_ode_coeff_extreme_lower_clip_inner=-25.0,
    eta_for_log_scale_coeff_upper_clip=10.0,
    eta_for_log_scale_coeff_lower_clip=-10.0,
)

PUBLICATION_MODEL_KWARGS = {
    "tolerance_config": PUBLICATION_TOLERANCE_CONFIG,
    "optimizer_config": PUBLICATION_OPTIMIZER_CONFIG,
    "ode_solver_config": PUBLICATION_ODE_SOLVER_CONFIG,
    "extreme_bounds": PUBLICATION_EXTREME_BOUNDS_CONFIG,
    "use_full_omega": False,
    "center_log_scale_params": True,
    "use_surrogate_neg2ll": True,
    "verbose": False,
    "ode_t0_time_val": 0,
    "publication_mode": True,
}

PUBLICATION_TOLERANCE_KWARGS = {
    "tolerance_config": PUBLICATION_TOLERANCE_CONFIG,
}


def _find_calling_test_info() -> Tuple[Optional[str], Optional[str]]:
    """Walk the inspect call stack to locate the calling test function and compute its AST hash."""
    from tests.regression.tools.baseline_db import compute_test_ast_hash

    for frame_info in inspect.stack():
        func_name = frame_info.function
        if func_name.startswith("test_"):
            func_obj = frame_info.frame.f_globals.get(func_name)
            ast_hash = compute_test_ast_hash(func_obj) if func_obj else None
            return func_name, ast_hash
    return None, None


def assert_fit_matches_baseline(
    model,
    baseline: dict,
    mlflow_tracking_uri: str | None = None,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
    param_rel_tol: float = 1e-3,
    param_abs_tol: float = 1e-4,
    nit_tol: int = 2,
    strict_trajectory: bool = False,
    record_run: bool = True,
    test_name: Optional[str] = None,
    test_ast_hash: Optional[str] = None,
):
    """Assert that a fitted CompartmentalModel matches the reference baseline metrics.

    Note on Baseline Comparison Tolerances (Default Cascade vs Publication):
      Historical publication baselines (e.g. theoph_safe.json, nimo_noreg.json)
      were captured under an earlier configuration where the 0th-order ODE solver
      inherited the looser augmented dynamics tolerance (2.5e-5). When testing
      models initialized with PUBLICATION_MODEL_KWARGS (or PUBLICATION_TOLERANCE_CONFIG),
      strict tolerances (rel_tol=1e-4, abs_tol=1e-4, param_rel_tol=1e-3, nit_tol=2)
      are verified against publication baselines.
      When testing models with modern library defaults, strict tolerances are
      similarly verified against the modern default baselines (*_default.json).

    Checks:
      1. Final objective function value (model.fit_result_.fun)
      2. Final -2 log-likelihood (model.fit_result_.neg2ll)
      3. Final number of iterations (model.fit_result_.nit)
      4. Final parameter values (exp_param_* in MLflow or param summary)
      5. Initial step-0 objective (evaluated prior to optimization)
      6. Per-step optimization path trajectory
    """
    fit_res = model.fit_result_
    expected_final = baseline["final"]

    skip_record = (
        not record_run
        or os.environ.get("SKIP_TEST_RECORD", "0") in ("1", "true", "True")
        or getattr(model, "debug_fit", False)
    )

    if not skip_record and test_name is None:
        caller_name, caller_hash = _find_calling_test_info()
        test_name = caller_name or "unknown_test"
        if test_ast_hash is None:
            test_ast_hash = caller_hash

    try:
        # 1. Final objective check
        assert math.isclose(
            fit_res.fun, expected_final["objective"], rel_tol=rel_tol, abs_tol=abs_tol
        ), f"Final objective mismatch: got {fit_res.fun}, expected {expected_final['objective']}"

        # 2. Final -2 log-likelihood check (if populated by post_fit)
        if fit_res.neg2ll is not None and "neg2_loglikelihood" in expected_final:
            assert math.isclose(
                fit_res.neg2ll, expected_final["neg2_loglikelihood"], rel_tol=rel_tol, abs_tol=abs_tol
            ), f"Final -2LL mismatch: got {fit_res.neg2ll}, expected {expected_final['neg2_loglikelihood']}"

            # 2b. Analytical neg2ll - OBJF offset check
            actual_diff = float(fit_res.neg2ll) - float(fit_res.fun)
            expected_diff = float(expected_final["neg2_loglikelihood"]) - float(expected_final["objective"])
            assert math.isclose(
                actual_diff, expected_diff, rel_tol=rel_tol, abs_tol=abs_tol
            ), f"Final neg2ll - OBJF mismatch: got {actual_diff}, expected {expected_diff}"

        # 3. Final nit check
        assert (
            abs(fit_res.nit - expected_final["nit"]) <= nit_tol
        ), f"Final iteration count mismatch: got {fit_res.nit}, expected {expected_final['nit']}"

        # 4. Final parameter checks (exp_param_* from baseline)
        expected_params = baseline.get("final_params", {})
        client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_tracking_uri)
        
        # Retrieve the run from the tracking store
        run_id = getattr(fit_res, "run_id", None) or getattr(model, "mlflow_run_id_", None)
        if run_id:
            latest_run = client.get_run(run_id)
        else:
            exp = client.get_experiment_by_name(model.batch_id)
            assert exp is not None, f"Experiment {model.batch_id} not found in tracking store"
            runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"])
            assert len(runs) > 0, f"No runs found for experiment {model.batch_id}"
            latest_run = runs[0]
        run_metrics = latest_run.data.metrics

        for param_key, exp_val in expected_params.items():
            if param_key in run_metrics:
                actual_val = run_metrics[param_key]
                assert math.isclose(
                    actual_val, exp_val, rel_tol=param_rel_tol, abs_tol=param_abs_tol
                ), f"Parameter {param_key} mismatch: got {actual_val}, expected {exp_val}"

        # 5. Step-0 objective verification
        obj_key = baseline["objective_key"]
        obj_history = client.get_metric_history(latest_run.info.run_id, obj_key)
        expected_obj_history = baseline["trajectory"].get(obj_key, [])

        if expected_obj_history and obj_history:
            step0_actual = obj_history[0].value
            step0_expected = expected_obj_history[0][1]
            assert math.isclose(
                step0_actual, step0_expected, rel_tol=rel_tol, abs_tol=abs_tol
            ), f"Initial step-0 objective mismatch: got {step0_actual}, expected {step0_expected}"

        # 6. Trajectory verification
        if expected_obj_history and obj_history:
            n_steps = min(len(obj_history), len(expected_obj_history))
            actual_vals = np.array([m.value for m in obj_history[:n_steps]])
            exp_vals = np.array([m[1] for m in expected_obj_history[:n_steps]])
            max_diff = np.max(np.abs(actual_vals - exp_vals))

            if max_diff > 1e-3:
                msg = f"Trajectory drifted by max |diff| = {max_diff:.4e} across first {n_steps} steps."
                if strict_trajectory:
                    raise AssertionError(msg)
                else:
                    warnings.warn(msg, UserWarning)

        if not skip_record:
            from tests.regression.tools.baseline_db import derive_speedup_flags, record_test_run
            cfg = extract_model_config(model)
            flags = derive_speedup_flags(cfg, baseline.get("case", ""))
            opt_time = getattr(fit_res, "opt_time", None) or getattr(fit_res, "execution_time", None)
            mlflow_run_id = getattr(fit_res, "run_id", None) or getattr(model, "mlflow_run_id_", None)
            mlflow_exp_name = str(getattr(model, "batch_id", ""))
            record_test_run(
                test_name=test_name,
                status="PASSED",
                case_name=baseline.get("case"),
                test_ast_hash=test_ast_hash,
                objective=float(fit_res.fun) if fit_res.fun is not None else None,
                neg2ll=float(fit_res.neg2ll) if fit_res.neg2ll is not None else None,
                nit=int(fit_res.nit) if fit_res.nit is not None else None,
                opt_time_s=opt_time,
                speedup_flags=flags,
                config=cfg,
                mlflow_run_id=mlflow_run_id,
                mlflow_experiment_name=mlflow_exp_name,
                mlflow_tracking_uri=mlflow_tracking_uri,
            )
    except AssertionError as e:
        if not skip_record:
            from tests.regression.tools.baseline_db import derive_speedup_flags, record_test_run
            cfg = extract_model_config(model)
            flags = derive_speedup_flags(cfg, baseline.get("case", ""))
            opt_time = getattr(fit_res, "opt_time", None) or getattr(fit_res, "execution_time", None)
            mlflow_run_id = getattr(fit_res, "run_id", None) or getattr(model, "mlflow_run_id_", None)
            mlflow_exp_name = str(getattr(model, "batch_id", ""))
            record_test_run(
                test_name=test_name,
                status="FAILED",
                case_name=baseline.get("case"),
                test_ast_hash=test_ast_hash,
                objective=float(fit_res.fun) if fit_res.fun is not None else None,
                neg2ll=float(fit_res.neg2ll) if fit_res.neg2ll is not None else None,
                nit=int(fit_res.nit) if fit_res.nit is not None else None,
                opt_time_s=opt_time,
                speedup_flags=flags,
                config=cfg,
                error_message=str(e),
                mlflow_run_id=mlflow_run_id,
                mlflow_experiment_name=mlflow_exp_name,
                mlflow_tracking_uri=mlflow_tracking_uri,
            )
        raise


def assert_early_trajectory_matches_historical(
    model,
    historical_baseline: dict,
    mlflow_tracking_uri: str | None = None,
    n_early_steps: int = 15,
    step0_tol: float = 1e-7,
    early_abs_tol: float = 1e-4,
):
    """Verify exact step-0 agreement, exact (neg2ll - OBJF) invariant, and strict early-step trajectory agreement against the original historical baseline.

    This ensures that code refactors or compiler/graph updates preserve the exact physics,
    parameter scaling, and analytical invariant (+130.4893 for Nimotuzumab TMDD) on ill-conditioned
    models like unregularized OCC1 Nimotuzumab prior to numerical bifurcation at later trust-region steps.
    """
    fit_res = model.fit_result_
    expected_final = historical_baseline["final"]

    # 1. Analytical neg2ll - OBJF invariant check against historical baseline
    actual_diff = float(fit_res.neg2ll) - float(fit_res.fun)
    expected_diff = float(expected_final["neg2_loglikelihood"]) - float(expected_final["objective"])
    assert math.isclose(
        actual_diff, expected_diff, rel_tol=1e-6, abs_tol=1e-4
    ), f"Historical neg2ll - OBJF invariant mismatch: got {actual_diff}, expected {expected_diff}"

    # 2. Step-0 & early trajectory check
    client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_tracking_uri)
    run_id = getattr(fit_res, "run_id", None) or getattr(model, "mlflow_run_id_", None)
    if run_id:
        latest_run = client.get_run(run_id)
    else:
        exp = client.get_experiment_by_name(model.batch_id)
        assert exp is not None, f"Experiment {model.batch_id} not found in tracking store"
        runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"])
        assert len(runs) > 0, f"No runs found for experiment {model.batch_id}"
        latest_run = runs[0]

    obj_key = historical_baseline["objective_key"]
    obj_history = client.get_metric_history(latest_run.info.run_id, obj_key)
    expected_obj_history = historical_baseline["trajectory"].get(obj_key, [])

    assert len(obj_history) >= n_early_steps and len(expected_obj_history) >= n_early_steps, (
        f"Trajectory length insufficient for {n_early_steps} early steps comparison"
    )
    assert math.isclose(
        obj_history[0].value, expected_obj_history[0][1], rel_tol=step0_tol, abs_tol=step0_tol
    ), f"Historical step-0 mismatch: got {obj_history[0].value}, expected {expected_obj_history[0][1]}"

    actual_early = np.array([m.value for m in obj_history[:n_early_steps]])
    expected_early = np.array([m[1] for m in expected_obj_history[:n_early_steps]])
    max_early_diff = float(np.max(np.abs(actual_early - expected_early)))
    assert max_early_diff <= early_abs_tol, (
        f"Early trajectory (first {n_early_steps} steps) drifted from historical baseline by "
        f"max |diff| = {max_early_diff:.4e} > {early_abs_tol:.4e}"
    )


def assert_post_fit_matches_baseline(
    model,
    baseline: dict,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
    b_i_rtol: float = 1e-4,
    b_i_atol: float = 1e-4,
    pred_df_rtol: float = 1e-4,
    pred_df_atol: float = 1e-4,
):
    """Assert that post-fit diagnostics on a fitted model match gold-standard baseline values.

    Note on Baseline Comparison Tolerances (Default Cascade vs Publication):
      When testing publication models configured with PUBLICATION_MODEL_KWARGS, strict
      tolerances (rel_tol=1e-4, abs_tol=1e-4, b_i_rtol=1e-4, pred_df_rtol=1e-4) are verified
      against publication baselines.
      When testing modern default models, strict tolerances are similarly verified
      against the modern default baselines (*_default.json).
    """
    fr = model.fit_result_
    assert fr is not None, "model.fit_result_ is None"
    assert fr.post_fit_completed is True, "post_fit_completed is False"

    # 1. Criteria
    for key in ("fun", "neg2ll", "aic", "bic"):
        actual = getattr(fr, key)
        expected = baseline[key]
        assert actual is not None, f"fit_result_.{key} is None"
        assert math.isclose(
            float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol
        ), f"Mismatch in {key}: got {actual}, expected {expected}"

    # 1b. Analytical neg2ll - OBJF offset check
    actual_diff = float(fr.neg2ll) - float(fr.fun)
    expected_diff = float(baseline["neg2ll"]) - float(baseline["fun"])
    assert math.isclose(
        actual_diff, expected_diff, rel_tol=rel_tol, abs_tol=abs_tol
    ), f"Mismatch in post-fit neg2ll - OBJF: got {actual_diff}, expected {expected_diff}"

    # 2. Metrics series
    assert fr.metrics is not None, "fit_result_.metrics is None"
    for metric_name, expected_val in baseline["metrics"].items():
        if expected_val is not None and metric_name in fr.metrics:
            actual_val = fr.metrics[metric_name]
            assert math.isclose(
                float(actual_val), float(expected_val), rel_tol=rel_tol, abs_tol=abs_tol
            ), f"Mismatch in metrics['{metric_name}']: got {actual_val}, expected {expected_val}"

    # 3. b_i (empirical Bayes estimates)
    assert fr.b_i is not None, "fit_result_.b_i is None"
    np.testing.assert_allclose(
        np.asarray(fr.b_i),
        np.asarray(baseline["b_i"]),
        rtol=b_i_rtol,
        atol=b_i_atol,
        err_msg="Mismatch in empirical Bayes estimates (b_i)",
    )

    # 4. pred_y
    assert fr.pred_y is not None, "fit_result_.pred_y is None"
    assert len(fr.pred_y) == len(baseline["pred_y"]), "pred_y length mismatch"
    for ode_idx, (y_act, y_exp) in enumerate(zip(fr.pred_y, baseline["pred_y"])):
        np.testing.assert_allclose(
            np.asarray(y_act),
            np.asarray(y_exp),
            rtol=rel_tol,
            atol=abs_tol,
            err_msg=f"Mismatch in pred_y for ODE {ode_idx}",
        )

    # 5. param_summary
    assert fr.param_summary is not None, "fit_result_.param_summary is None"
    exp_summary_df = pd.read_json(io.StringIO(json.dumps(baseline["param_summary"])), orient="split")
    for col in exp_summary_df.columns:
        if pd.api.types.is_numeric_dtype(exp_summary_df[col]):
            act_vals = fr.param_summary[col].to_numpy(dtype=float)
            exp_vals = exp_summary_df[col].to_numpy(dtype=float)
            valid = ~np.isnan(exp_vals)
            np.testing.assert_allclose(
                act_vals[valid],
                exp_vals[valid],
                rtol=rel_tol,
                atol=abs_tol,
                err_msg=f"Mismatch in param_summary column '{col}'",
            )

    # 6. CI dictionary
    if "ci" in baseline and baseline["ci"] is not None:
        act_ci = fr.ci or getattr(model, "fit_result_ci_", None)
        assert act_ci is not None, "fit_result_.ci is None but baseline has CI"
        for ci_key, exp_ci_val in baseline["ci"].items():
            if ci_key in act_ci:
                np.testing.assert_allclose(
                    np.asarray(act_ci[ci_key]),
                    np.asarray(exp_ci_val),
                    rtol=rel_tol,
                    atol=abs_tol,
                    err_msg=f"Mismatch in CI dict key '{ci_key}'",
                )

    # 7. subject_ode_params_PRED / IPRED
    for table_name in ("subject_ode_params_PRED", "subject_ode_params_IPRED"):
        act_df = getattr(fr, table_name)
        assert act_df is not None, f"fit_result_.{table_name} is None"
        exp_df = pd.read_json(io.StringIO(json.dumps(baseline[table_name])), orient="split")
        for col in exp_df.columns:
            if pd.api.types.is_numeric_dtype(exp_df[col]):
                np.testing.assert_allclose(
                    act_df[col].to_numpy(dtype=float),
                    exp_df[col].to_numpy(dtype=float),
                    rtol=rel_tol,
                    atol=abs_tol,
                    err_msg=f"Mismatch in {table_name} column '{col}'",
                )

    # 8. pred_df
    assert fr.pred_df is not None, "fit_result_.pred_df is None"
    assert len(fr.pred_df) == len(baseline["pred_df"]), "pred_df length mismatch"
    for ode_idx, (act_df_ode, exp_df_spec) in enumerate(zip(fr.pred_df, baseline["pred_df"])):
        exp_df_ode = pd.read_json(io.StringIO(json.dumps(exp_df_spec)), orient="split")
        check_cols = [
            c for c in exp_df_ode.columns
            if any(term in c for term in ("PRED", "IPRED", "CPRED", "RES", "WRES", "IRES", "IWRES", "CRES", "CWRES"))
        ]
        for c in check_cols:
            if c in act_df_ode.columns:
                act_v = act_df_ode[c].to_numpy(dtype=float)
                exp_v = exp_df_ode[c].to_numpy(dtype=float)
                valid = ~np.isnan(exp_v)
                np.testing.assert_allclose(
                    act_v[valid],
                    exp_v[valid],
                    rtol=pred_df_rtol,
                    atol=pred_df_atol,
                    err_msg=f"Mismatch in pred_df[ODE {ode_idx}] column '{c}'",
                )


def serialize_stage4_ci(ci_bundle: dict, opt_x: np.ndarray | None = None) -> dict:
    """Serialize Stage 4 compute_asymptotic_ci output into a JSON-compatible baseline dictionary."""
    out: dict = {
        "opt_x": (
            np.asarray(opt_x, dtype=np.float64).tolist()
            if opt_x is not None
            else np.asarray(ci_bundle["unconstrained_params"], dtype=np.float64).tolist()
        ),
        "natural_params": np.asarray(ci_bundle["natural_params"], dtype=np.float64).tolist(),
        "r_matrix": np.asarray(ci_bundle["r_matrix"], dtype=np.float64).tolist(),
        "s_matrix": np.asarray(ci_bundle["s_matrix"], dtype=np.float64).tolist(),
        "cov_r": np.asarray(ci_bundle["cov_r"], dtype=np.float64).tolist(),
        "cov_sandwich": np.asarray(ci_bundle["cov_sandwich"], dtype=np.float64).tolist(),
        "condition_number_r": float(ci_bundle["condition_number_r"]),
        "collinearity_warning": bool(ci_bundle.get("collinearity_warning", False)),
        "is_singular_r": bool(ci_bundle.get("hessian_conditioning", {}).get("is_singular", False)),
    }
    for key in ("r_inv_summary", "sandwich_summary"):
        if key in ci_bundle and isinstance(ci_bundle[key], dict):
            sub = ci_bundle[key]
            out[key] = {
                k: np.asarray(sub[k], dtype=np.float64).tolist()
                for k in (
                    "std_errors_beta",
                    "std_errors_natural",
                    "rse_pct_natural",
                    "natural_wald_lower_ci",
                    "natural_wald_upper_ci",
                    "transformed_lower_ci",
                    "transformed_upper_ci",
                )
                if k in sub and sub[k] is not None
            }
    if "summary_df" in ci_bundle and ci_bundle["summary_df"] is not None:
        out["summary_df"] = json.loads(ci_bundle["summary_df"].to_json(orient="split"))
    return out


def assert_stage4_ci_matches_baseline(
    ci_bundle: dict,
    baseline: dict,
    matrix_rtol: float = 1e-4,
    matrix_atol: float = 1e-4,
    scalar_rtol: float = 1e-4,
    scalar_atol: float = 1e-4,
    require_pd: bool = True,
) -> None:
    """Assert Stage 4 Observed Fisher and Sandwich matrices, SEs, and CIs match a recorded baseline."""
    for mat_key in ("r_matrix", "s_matrix", "cov_r", "cov_sandwich"):
        if mat_key in baseline:
            np.testing.assert_allclose(
                np.asarray(ci_bundle[mat_key], dtype=np.float64),
                np.asarray(baseline[mat_key], dtype=np.float64),
                rtol=matrix_rtol,
                atol=matrix_atol,
                err_msg=f"Stage 4 mismatch in '{mat_key}'",
            )

    if require_pd:
        r_mat = np.asarray(ci_bundle["r_matrix"], dtype=np.float64)
        eigs = np.linalg.eigvalsh(0.5 * (r_mat + r_mat.T))
        assert float(np.min(eigs)) > 0.0, f"Expected strictly PD r_matrix, got min_eig={float(np.min(eigs)):.3e}"

    if "natural_params" in baseline:
        np.testing.assert_allclose(
            np.asarray(ci_bundle["natural_params"], dtype=np.float64),
            np.asarray(baseline["natural_params"], dtype=np.float64),
            rtol=scalar_rtol,
            atol=scalar_atol,
            err_msg="Stage 4 mismatch in 'natural_params'",
        )

    if "condition_number_r" in baseline and np.isfinite(baseline["condition_number_r"]):
        assert math.isclose(
            float(ci_bundle["condition_number_r"]),
            float(baseline["condition_number_r"]),
            rel_tol=max(matrix_rtol, 1e-3),
            abs_tol=matrix_atol,
        ), (
            f"Stage 4 condition_number_r mismatch: got {ci_bundle['condition_number_r']}, "
            f"expected {baseline['condition_number_r']}"
        )

    if "is_singular_r" in baseline:
        act_sing = bool(ci_bundle.get("hessian_conditioning", {}).get("is_singular", False))
        assert act_sing is bool(baseline["is_singular_r"])

    for sub_key in ("r_inv_summary", "sandwich_summary"):
        if sub_key in baseline and sub_key in ci_bundle:
            for vec_key, exp_vec in baseline[sub_key].items():
                np.testing.assert_allclose(
                    np.asarray(ci_bundle[sub_key][vec_key], dtype=np.float64),
                    np.asarray(exp_vec, dtype=np.float64),
                    rtol=scalar_rtol,
                    atol=scalar_atol,
                    err_msg=f"Stage 4 mismatch in {sub_key}['{vec_key}']",
                )

    if "summary_df" in baseline and baseline["summary_df"] is not None:
        assert "summary_df" in ci_bundle and ci_bundle["summary_df"] is not None
        act_df = ci_bundle["summary_df"]
        exp_df = pd.read_json(io.StringIO(json.dumps(baseline["summary_df"])), orient="split")
        for col in exp_df.columns:
            if col in act_df.columns and pd.api.types.is_numeric_dtype(exp_df[col]):
                act_v = act_df[col].to_numpy(dtype=np.float64)
                exp_v = exp_df[col].to_numpy(dtype=np.float64)
                valid = ~np.isnan(exp_v)
                np.testing.assert_allclose(
                    act_v[valid],
                    exp_v[valid],
                    rtol=scalar_rtol,
                    atol=scalar_atol,
                    err_msg=f"Stage 4 mismatch in summary_df['{col}']",
                )

"""Reusable benchmarking, instrumentation, and numerical-verification helpers.

Centralizes JAX/Diffrax timing, PyTree synchronization, XLA retrace diagnostics,
environment provenance capture, solver-config snapshotting, matrix/SE error
metrics, and coordinate-transform utilities so benchmark scripts under
``method_comparison/`` do not re-instantiate ad-hoc copies.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def pinned_cpu_thread_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return an OS environment dict with pinned single-thread BLAS/OpenMP and XLA CPU flags.

    Prevents OpenBLAS/MKL/BLIS/Eigen/XLA thread oversubscription, OpenMP busy-wait
    spinning, and persistent on-disk JAX compilation cache bleed across benchmark cells.
    """
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["KMP_BLOCKTIME"] = "0"
    env["JAX_ENABLE_COMPILATION_CACHE"] = "false"

    existing_xla = env.get("XLA_FLAGS", "").strip()
    tokens = existing_xla.split()
    for flag in ("--xla_cpu_multi_thread_eigen=false", "intra_op_parallelism_threads=1"):
        if flag not in tokens:
            tokens.append(flag)
    env["XLA_FLAGS"] = " ".join(tokens)
    if extra_env:
        env.update(extra_env)
    return env


def get_process_memory_mb() -> Tuple[Optional[float], Optional[float]]:
    """Return ``(current_rss_mb, peak_hwm_mb)`` from ``/proc/self/status`` on Linux."""
    rss_mb: Optional[float] = None
    hwm_mb: Optional[float] = None
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 2)
                elif line.startswith("VmHWM:"):
                    hwm_mb = round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None, None
    return rss_mb, hwm_mb


def run_json_subprocess(
    cmd: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    marker: str = "__JSON_RESULT__:",
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute a child Python process and parse the JSON payload after ``marker``.

    Used for strict cold-compile isolation where process-global XLA / Equinox caches
    must start completely empty for each timed estimator cell.
    """
    proc = subprocess.run(
        list(cmd),
        env=env,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise RuntimeError(
        f"Subprocess {cmd} exited 0 without '{marker}' payload.\n"
        f"STDOUT tail:\n{proc.stdout[-1000:]}\nSTDERR tail:\n{proc.stderr[-1000:]}"
    )


def block_tree_until_ready(tree: Any) -> Any:
    """Synchronize every JAX array inside an arbitrary PyTree before stopping timers."""
    import jax

    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        tree,
    )


def get_jit_cache_size(fn: Any) -> Optional[int]:
    """Return compiled XLA cache size when exposed by a JAX jitted callable."""
    cache_fn = getattr(fn, "_cache_size", None)
    if callable(cache_fn):
        try:
            return int(cache_fn())
        except Exception:
            return None
    return None


def collect_environment_metadata(
    n_warm_schedule: Optional[Dict[str, Any]] = None,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Capture software, hardware, and replicate provenance for standalone reproducibility."""
    import diffrax
    import jax
    import jaxlib

    try:
        import optimistix

        optx_version = getattr(optimistix, "__version__", "unknown")
    except Exception:
        optx_version = "unavailable"

    try:
        import scipy

        scipy_version = getattr(scipy, "__version__", "unknown")
    except Exception:
        scipy_version = "unavailable"

    git_sha: Optional[str] = None
    git_dirty: Optional[bool] = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except Exception:
        pass

    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "jax_version": getattr(jax, "__version__", "unknown"),
        "jaxlib_version": getattr(jaxlib, "__version__", "unknown"),
        "diffrax_version": getattr(diffrax, "__version__", "unknown"),
        "optimistix_version": optx_version,
        "scipy_version": scipy_version,
        "numpy_version": getattr(np, "__version__", "unknown"),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_default_matmul_precision": getattr(jax.config, "jax_default_matmul_precision", None),
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in jax.devices()],
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "blis_num_threads": os.environ.get("BLIS_NUM_THREADS"),
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "kmp_blocktime": os.environ.get("KMP_BLOCKTIME"),
        "jax_enable_compilation_cache": os.environ.get("JAX_ENABLE_COMPILATION_CACHE"),
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "git_commit_sha": git_sha,
        "git_dirty": git_dirty,
    }
    if n_warm_schedule is not None:
        meta["n_warm_schedule"] = n_warm_schedule
    if extra:
        meta.update(extra)
    return meta


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and NumPy scalars/arrays for strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def write_strict_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write RFC-8259 compliant JSON (``allow_nan=False``) after sanitizing NaN/Inf."""
    path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False))


def clear_all_caches() -> None:
    """Clear JAX's process-global XLA cache and module-level ``lru_cache`` registries."""
    import importlib
    import jax

    jax.clear_caches()
    for mod_name in (
        "niceode.jax_utils",
        "niceode.model_assesment",
        "niceode.utils",
        "niceode.compositional_jet_solver",
        "niceode.tolerances",
        "niceode.jaxopt_utils",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
        for attr_name in dir(mod):
            obj = getattr(mod, attr_name, None)
            cache_clear = getattr(obj, "cache_clear", None)
            if callable(cache_clear):
                try:
                    cache_clear()
                except Exception:
                    pass
    gc.collect()


class _JaxCompileCounter(logging.Handler):
    """Capture XLA compilation events emitted under ``jax.log_compiles(True)``."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Compiling " in msg:
            self.events.append(msg[:180])

    def reset(self) -> int:
        n = len(self.events)
        self.events.clear()
        return n


def summarize_dataset(
    df: pd.DataFrame,
    *,
    id_col: str = "ID",
    occ_col: Optional[str] = None,
    dv_col: str = "DV",
) -> Dict[str, Any]:
    """Return explicit subject, EVID==0, multi-DV observation, row, and occasion counts."""
    n_subjects = int(df[id_col].nunique()) if id_col in df.columns else int(len(df))
    n_occ = int(df[occ_col].nunique()) if (occ_col and occ_col in df.columns) else 1
    dv_cols = [c for c in df.columns if c == dv_col or c.upper().startswith("DV")]

    if "EVID" in df.columns:
        obs_mask = df["EVID"] == 0
        n_evid0: Optional[int] = int(obs_mask.sum())
        n_obs = (
            int(df.loc[obs_mask, dv_cols].notna().any(axis=1).sum())
            if dv_cols
            else int(n_evid0)
        )
    else:
        n_evid0 = None
        n_obs = int(df[dv_cols].notna().any(axis=1).sum()) if dv_cols else int(len(df))

    return {
        "n_rows": int(len(df)),
        "n_subjects": n_subjects,
        "n_evid0_rows": n_evid0,
        "n_observations": n_obs,
        "n_dv_single_col_nonnull": int(df[dv_col].notna().sum()) if dv_col in df.columns else None,
        "dv_columns_detected": dv_cols,
        "n_occasions": n_occ,
    }


def extract_active_solver_config(model: Any) -> Dict[str, Any]:
    """Snapshot active IVP and inner-optimizer tolerances from a configured model."""
    ivp_c = getattr(model, "ivp_solver_config", None)
    in_c = getattr(model, "inner_optimizer_config", None)

    def _solver_cls_name(obj: Any) -> Optional[str]:
        if obj is None:
            return None
        return obj.__name__ if isinstance(obj, type) else type(obj).__name__

    ode_solver_obj = getattr(model, "ode_solver", None)
    if ode_solver_obj is None:
        ode_solver_obj = getattr(ivp_c, "ode_solver", None)
    aug_solver_obj = getattr(model, "augdyn_ode_solver", None)
    if aug_solver_obj is None:
        aug_solver_obj = getattr(ivp_c, "augdyn_ode_solver", None)

    return {
        "solver_type": getattr(ivp_c, "solver_type", None),
        "resolved_ode_solver": _solver_cls_name(ode_solver_obj),
        "resolved_aug_solver": _solver_cls_name(aug_solver_obj),
        "ivp_atol": getattr(ivp_c, "atol", None),
        "ivp_rtol": getattr(ivp_c, "rtol", None),
        "ivp_atol_sens": getattr(ivp_c, "atol_sens", None),
        "ivp_rtol_sens": getattr(ivp_c, "rtol_sens", None),
        "use_order_partitioned_norm": getattr(ivp_c, "use_order_partitioned_norm", None),
        "enable_ivp_tol_cascade": getattr(ivp_c, "enable_ivp_tol_cascade", None),
        "use_adjoint_seminorm": getattr(ivp_c, "use_adjoint_seminorm", None),
        "inner_gtol": getattr(in_c, "gtol", None),
        "inner_maxiter": getattr(in_c, "maxiter", None),
    }


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    n_warm: int,
    jit_target: Any = None,
    trace_counter: Optional[List[int]] = None,
    capture_warnings: bool = False,
    inter_rep_gc: bool = True,
    track_memory: bool = False,
    clear_caches_before_cold: bool = False,
    count_xla_compiles: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Time one cold call (compile + first exec) followed by ``n_warm`` steady-state calls.

    Synchronizes the full output PyTree on every call, optionally records cold-call
    warnings and peak RSS, runs ``gc.collect()`` between replicates when ``inter_rep_gc=True``,
    checks XLA cache/trace deltas or active ``jax.log_compiles(True)`` compile events for
    unintended warm retracing, and flags ``warm_median_s > cold_compile_plus_first_s`` anomalies.
    """
    if clear_caches_before_cold:
        clear_all_caches()
    else:
        gc.collect()
    cache_before = get_jit_cache_size(jit_target)
    traces_before = trace_counter[0] if trace_counter is not None else None

    jax_logger: Optional[logging.Logger] = None
    prev_level: Optional[int] = None
    compile_counter: Optional[_JaxCompileCounter] = None
    cold_compile_count: Optional[int] = None
    warm_compile_counts: List[int] = []

    if count_xla_compiles:
        import jax

        jax_logger = logging.getLogger("jax")
        prev_level = jax_logger.level
        compile_counter = _JaxCompileCounter()
        jax_logger.addHandler(compile_counter)
        if prev_level == logging.NOTSET or prev_level > logging.INFO:
            jax_logger.setLevel(logging.INFO)
        log_ctx = jax.log_compiles(True)
    else:
        from contextlib import nullcontext

        log_ctx = nullcontext()

    warning_messages: List[str] = []
    try:
        with log_ctx:
            if compile_counter is not None:
                compile_counter.reset()
            if capture_warnings:
                with warnings.catch_warnings(record=True) as wrec:
                    warnings.simplefilter("always")
                    t0 = time.perf_counter()
                    out = block_tree_until_ready(fn())
                    cold_s = time.perf_counter() - t0
                warning_messages = [str(w.message) for w in wrec]
            else:
                t0 = time.perf_counter()
                out = block_tree_until_ready(fn())
                cold_s = time.perf_counter() - t0
            if compile_counter is not None:
                cold_compile_count = compile_counter.reset()

            cache_after_cold = get_jit_cache_size(jit_target)
            traces_after_cold = trace_counter[0] if trace_counter is not None else None

            warm_reps: List[float] = []
            if capture_warnings:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(max(int(n_warm), 0)):
                        if inter_rep_gc:
                            gc.collect()
                        if compile_counter is not None:
                            compile_counter.reset()
                        t1 = time.perf_counter()
                        out = block_tree_until_ready(fn())
                        warm_reps.append(time.perf_counter() - t1)
                        if compile_counter is not None:
                            warm_compile_counts.append(compile_counter.reset())
            else:
                for _ in range(max(int(n_warm), 0)):
                    if inter_rep_gc:
                        gc.collect()
                    if compile_counter is not None:
                        compile_counter.reset()
                    t1 = time.perf_counter()
                    out = block_tree_until_ready(fn())
                    warm_reps.append(time.perf_counter() - t1)
                    if compile_counter is not None:
                        warm_compile_counts.append(compile_counter.reset())
    finally:
        if jax_logger is not None and compile_counter is not None and prev_level is not None:
            jax_logger.removeHandler(compile_counter)
            jax_logger.setLevel(prev_level)

    cache_after_warm = get_jit_cache_size(jit_target)
    traces_after_warm = trace_counter[0] if trace_counter is not None else None

    if warm_reps:
        arr = np.asarray(warm_reps, dtype=np.float64)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        warm_median: Optional[float] = float(q50)
        warm_iqr: Optional[float] = float(q75 - q25)
        warm_min: Optional[float] = float(np.min(arr))
        warm_max: Optional[float] = float(np.max(arr))
        warm_gt_cold = bool(warm_median > cold_s)
    else:
        warm_median = None
        warm_iqr = None
        warm_min = None
        warm_max = None
        warm_gt_cold = False

    warm_retrace_count: Optional[int] = None
    if count_xla_compiles:
        warm_retrace_count = int(sum(warm_compile_counts))
    elif traces_after_cold is not None and traces_after_warm is not None:
        warm_retrace_count = int(traces_after_warm - traces_after_cold)
    elif cache_after_cold is not None and cache_after_warm is not None:
        warm_retrace_count = int(cache_after_warm - cache_after_cold)

    cold_trace_delta: Optional[int] = None
    if traces_before is not None and traces_after_cold is not None:
        cold_trace_delta = int(traces_after_cold - traces_before)
    elif cache_before is not None and cache_after_cold is not None:
        cold_trace_delta = int(cache_after_cold - cache_before)
    elif cold_compile_count is not None:
        cold_trace_delta = int(cold_compile_count)

    timing: Dict[str, Any] = {
        "cold_compile_plus_first_s": round(cold_s, 6),
        "warm_median_s": round(warm_median, 6) if warm_median is not None else None,
        "warm_iqr_s": round(warm_iqr, 6) if warm_iqr is not None else None,
        "warm_min_s": round(warm_min, 6) if warm_min is not None else None,
        "warm_max_s": round(warm_max, 6) if warm_max is not None else None,
        "n_warm": int(n_warm),
        "warm_reps_s": [round(x, 6) for x in warm_reps],
        "warm_gt_cold_flag": warm_gt_cold,
        "cold_trace_delta": cold_trace_delta,
        "warm_retrace_count": warm_retrace_count,
    }
    if count_xla_compiles:
        call2_compile_count = warm_compile_counts[0] if warm_compile_counts else 0
        steady_compile_count = (
            int(sum(warm_compile_counts[1:])) if len(warm_compile_counts) > 1 else 0
        )
        timing["cold_compile_count"] = int(cold_compile_count or 0)
        timing["call2_compile_count"] = int(call2_compile_count)
        timing["steady_warm_compile_count"] = int(steady_compile_count)
        timing["warm_compile_counts"] = list(warm_compile_counts)
    if track_memory:
        rss_mb, hwm_mb = get_process_memory_mb()
        timing["rss_mb"] = rss_mb
        timing["peak_rss_mb"] = hwm_mb
    if capture_warnings:
        timing["n_warnings"] = len(warning_messages)
        timing["warning_messages"] = warning_messages
    return out, timing


def extract_max_inner_grad_inf_norm(
    bundle_or_aux: Any,
    loss_static_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Extract or compute max inner MAP gradient infinity-norm across subjects.

    Checks direct diagnostic keys first (e.g., from ``compute_outer_hessian(..., return_bundle=True)``).
    If passed an objective ``aux`` bundle from ``approx_neg2ll_loss_jax`` alongside
    ``loss_static_kwargs``, evaluates the exact inner FOCE-I / Laplace MAP gradient
    ``grad_{b_i} ell_i(b_i, beta)`` directly from the cached residuals and sensitivities.
    """
    if isinstance(bundle_or_aux, dict):
        for key in (
            "max_inner_grad_inf_norm",
            "inner_grad_inf_norm",
            "max_abs_inner_grad",
        ):
            val = bundle_or_aux.get(key)
            if val is not None:
                return float(np.max(np.abs(np.asarray(val, dtype=np.float64))))
        for key in ("inner_grad", "b_i_grad", "grad_b_i"):
            val = bundle_or_aux.get(key)
            if val is not None:
                return float(np.max(np.abs(np.asarray(val, dtype=np.float64))))

        # Compute directly from approx_neg2ll_loss_jax value_out bundle if available
        if (
            loss_static_kwargs is not None
            and "b_i" in bundle_or_aux
            and "omega2_inv" in bundle_or_aux
            and "J_conc_wrt_eta_masked" in bundle_or_aux
            and "masked_residuals" in bundle_or_aux
            and "padded_pred_y" in bundle_or_aux
        ):
            return _compute_inner_grad_inf_norm_from_loss_bundle(
                bundle_or_aux, loss_static_kwargs
            )
    elif isinstance(bundle_or_aux, (tuple, list)):
        for item in bundle_or_aux:
            val = extract_max_inner_grad_inf_norm(item, loss_static_kwargs=loss_static_kwargs)
            if val is not None:
                return val
    return None


def _compute_inner_grad_inf_norm_from_loss_bundle(
    loss_bundle: Dict[str, Any],
    loss_static_kwargs: Dict[str, Any],
) -> Optional[float]:
    """Compute max_i ||grad_{b_i} ell_i||_inf from a loss aux bundle.

    Matches the inner objective definition in ``FOCE_inner_loss_fn``:
      ell_i(b_i) = sum_ode sum_t mask_it * [ (y_it - f_it)^2 / R_it + ln R_it ]
                   + b_i^T Omega^{-1} b_i
    so grad_{b_i} ell_i = sum_ode sum_t mask_it * g_y_it * J_{it, :} + 2 * Omega^{-1} b_i,
    where g_y = -2 * r / R + (1 / R - r^2 / R^2) * dR/df (for combined/proportional error)
    and g_y = -2 * r / R for additive error.
    """
    b_i = np.asarray(loss_bundle["b_i"], dtype=np.float64)
    omega2_inv = np.asarray(loss_bundle["omega2_inv"], dtype=np.float64)
    sigma2_add = np.asarray(loss_bundle["sigma2_add"], dtype=np.float64)
    sigma_prop = np.asarray(loss_bundle["sigma_prop"], dtype=np.float64)

    J_list = loss_bundle["J_conc_wrt_eta_masked"]
    r_list = loss_bundle["masked_residuals"]
    f_list = loss_bundle["padded_pred_y"]
    mask_list = loss_static_kwargs.get("time_mask_y")
    prop_fns = loss_static_kwargs.get("propagate_sigma2_arr")
    dR_df_fns = loss_static_kwargs.get("dR_df_arr")
    if mask_list is None or prop_fns is None or dR_df_fns is None:
        return None

    # Prior term: grad_{b_i} (b_i^T Omega^{-1} b_i) = 2 * b_i @ Omega^{-1}
    # Handle 2D (n_subj, n_b) b_i with 2D (n_b, n_b) or 3D (n_subj, n_b, n_b) omega2_inv
    if omega2_inv.ndim == 2:
        grad_b = 2.0 * (b_i @ omega2_inv)
    else:
        grad_b = 2.0 * np.einsum("ij,ijk->ik", b_i, omega2_inv)

    obs_grp_add = loss_static_kwargs.get("obs_error_group_idx_add_arr")
    obs_grp_prop = loss_static_kwargs.get("obs_error_group_idx_prop_arr")
    active_status = loss_static_kwargs.get("subject_ode_active_status")
    active_np = np.asarray(active_status, dtype=bool) if active_status is not None else None

    for ode_idx in range(len(J_list)):
        J_arr = np.asarray(J_list[ode_idx], dtype=np.float64)  # (N, T, n_b)
        r_arr = np.asarray(r_list[ode_idx], dtype=np.float64)  # (N, T)
        f_arr = np.asarray(f_list[ode_idx], dtype=np.float64)  # (N, T)
        m_arr = np.asarray(mask_list[ode_idx], dtype=np.float64)  # (N, T)

        if obs_grp_add is not None and obs_grp_add[ode_idx] is not None:
            s2_a = sigma2_add[np.asarray(obs_grp_add[ode_idx], dtype=int)]
        else:
            s2_a = sigma2_add[ode_idx] if sigma2_add.ndim > 0 and len(sigma2_add) > ode_idx else sigma2_add[0]

        if obs_grp_prop is not None and obs_grp_prop[ode_idx] is not None:
            s_p = sigma_prop[np.asarray(obs_grp_prop[ode_idx], dtype=int)]
        else:
            s_p = sigma_prop[ode_idx] if sigma_prop.ndim > 0 and len(sigma_prop) > ode_idx else sigma_prop[0]

        R_val = np.asarray(prop_fns[ode_idx](f_arr, s2_a, s_p), dtype=np.float64)
        dR_val = np.asarray(dR_df_fns[ode_idx](f_arr, s2_a, s_p), dtype=np.float64)
        R_safe = np.where(m_arr > 0.0, np.maximum(R_val, 1e-30), 1.0)
        g_y = np.where(
            m_arr > 0.0,
            (-2.0 * r_arr / R_safe) + (1.0 / R_safe - (r_arr**2) / (R_safe**2)) * dR_val,
            0.0,
        )
        if active_np is not None:
            g_y = np.where(active_np[:, ode_idx : ode_idx + 1], g_y, 0.0)
        grad_b = grad_b + np.einsum("nt,ntk->nk", g_y, J_arr)

    return float(np.max(np.abs(grad_b))) if grad_b.size > 0 else 0.0


def rel_frob_err(A: np.ndarray, B: np.ndarray) -> float:
    """Relative Frobenius norm error ``||A - B||_F / ||B||_F``."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    denom = float(np.linalg.norm(B_arr, ord="fro"))
    if denom == 0.0:
        return float(np.linalg.norm(A_arr - B_arr, ord="fro"))
    return float(np.linalg.norm(A_arr - B_arr, ord="fro") / denom)


def rel_asym(M: np.ndarray) -> float:
    """Relative matrix asymmetry ``||M - M^T||_F / max(||M||_F, 1e-15)``."""
    arr = np.asarray(M, dtype=np.float64)
    denom = float(np.linalg.norm(arr, ord="fro"))
    return float(np.linalg.norm(arr - arr.T, ord="fro") / max(denom, 1e-15))


def max_se_rel_err(se: np.ndarray, se_ref: Optional[np.ndarray]) -> float:
    """Maximum elementwise relative error between two standard-error vectors."""
    if se_ref is None or len(se) == 0 or len(se) != len(se_ref):
        return float("nan")
    se_a = np.asarray(se, dtype=np.float64)
    ref_a = np.asarray(se_ref, dtype=np.float64)
    return float(np.max(np.abs(se_a - ref_a) / np.maximum(np.abs(ref_a), 1e-12)))


def matrix_diagnostics(R: np.ndarray) -> Dict[str, Any]:
    """Return compact spectral/conditioning diagnostics for an information matrix ``R``."""
    from niceode.model_assesment import compute_hessian_conditioning

    cond = compute_hessian_conditioning(R)
    return {
        "dim": int(np.asarray(R).shape[0]),
        "min_eig": float(cond["min_eigenvalue"]),
        "max_eig": float(cond["max_eigenvalue"]),
        "cond_r": float(cond["condition_number"]),
        "is_pd": bool(cond["is_positive_definite"]),
    }


def extract_se_vector(ci_res: Dict[str, Any], key: str = "r_inv_summary") -> np.ndarray:
    """Extract the natural-scale standard-error vector from a Stage 4 CI summary dict."""
    block = ci_res.get(key) or {}
    se = block.get("std_errors_natural")
    if se is None:
        se = block.get("natural_param_se")
    if se is None:
        return np.array([], dtype=np.float64)
    return np.asarray(se, dtype=np.float64)


def eval_ci_with_bundle(
    model: Any,
    params: Optional[np.ndarray],
    *,
    ci_distribution: str = "t",
    robust: bool = True,
    ci_type: str = "both",
    **kwargs: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Dispatch asymptotic CI and return ``(ci_result, fresh_bundle, dispatch_path)``.

    Explicitly clears stale outer-Hessian bundle caches on ``model`` and
    ``model.fit_result_`` before execution so neither warm benchmark replicates nor
    sequential estimator evaluations can silently inherit a cached bundle.
    """
    from niceode.model_assesment import compute_asymptotic_inference_from_hessian_bundle

    for attr in ("_cached_outer_hessian_bundle_", "_last_outer_hessian_bundle_"):
        if hasattr(model, attr):
            setattr(model, attr, None)
    fr = getattr(model, "fit_result_", None)
    if fr is not None and hasattr(fr, "outer_hessian_bundle"):
        fr.outer_hessian_bundle = None

    hess_only: Dict[str, Any] = {}
    for k in ("fd_param_scale", "scale_fd_step", "include_inner_grad_residual"):
        if k in kwargs:
            hess_only[k] = kwargs.pop(k)

    if not hess_only:
        ci_res = model.compute_asymptotic_ci(
            params=params,
            ci_distribution=ci_distribution,
            robust=robust,
            ci_type=ci_type,
            **kwargs,
        )
        bundle = (
            getattr(model, "_cached_outer_hessian_bundle_", None)
            or getattr(model, "_last_outer_hessian_bundle_", None)
            or getattr(getattr(model, "fit_result_", None), "outer_hessian_bundle", None)
            or {}
        )
        return ci_res, dict(bundle), "compute_asymptotic_ci"

    if params is None:
        params = np.asarray(model.fit_result_.x, dtype=np.float64)
    bundle = model.compute_outer_hessian(
        params=params,
        estimate_b_i=kwargs.get("estimate_b_i", True),
        include_regularization=kwargs.get("include_regularization", True),
        use_gn_ift_in_hessian=kwargs.get("use_gn_ift_in_hessian", False),
        hessian_method=kwargs.get("hessian_method", "auto"),
        omega_inv_mode=kwargs.get("omega_inv_mode", "exact"),
        fd_eps=kwargs.get("fd_eps"),
        return_bundle=True,
        **hess_only,
    )
    model._last_outer_hessian_bundle_ = bundle
    n_subjects = bundle["grad_i_beta"].shape[0]
    ci_res = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=np.asarray(params, dtype=np.float64),
        unpacker_static_kwargs=model.unpacker_static_kwargs_,
        n_subjects=n_subjects,
        ci_dist=ci_distribution,
        primary_estimator="sandwich" if robust else "observed_fisher",
        include_regularization=kwargs.get("include_regularization", True),
        ci_type=ci_type,
        omega_scale=kwargs.get("omega_scale", "sd_corr"),
        sigma_scale=kwargs.get("sigma_scale", "sd"),
    )
    return ci_res, dict(bundle), "compute_outer_hessian_bundle"


def natural_to_log_jet_1st_to_3rd(
    p: Any,
    J_p: Any,
    H_p: Any,
    T_p: Optional[Any] = None,
) -> Tuple[Any, Any, Optional[Any]]:
    """Transform 1st-3rd order natural-parameter ODE sensitivities to log-parameter coordinates.

    Given ``p = exp(phi)`` and derivatives ``(J_p, H_p, T_p)`` of an observable
    ``y(t, p)`` w.r.t. natural parameters ``p``, returns ``(J_phi, H_phi, T_phi)``
    accounting for the exact log-coordinate chain-rule curvature terms
    (``d^2 p_r / d phi_r^2 = p_r``, ``d^3 p_r / d phi_r^3 = p_r``).
    """
    import jax
    import jax.numpy as jnp

    J_phi = J_p * p[None, :]
    dp = jnp.diag(p)
    H_phi = jnp.einsum("ri,trs,sj->tij", dp, H_p, dp) + jax.vmap(jnp.diag)(J_phi)
    if T_p is None:
        return J_phi, H_phi, None
    n_p = p.shape[0]
    I_n = jnp.eye(n_p, dtype=p.dtype)
    p_b = jnp.broadcast_to(p[None, :], (T_p.shape[0], n_p))
    term_3 = jnp.einsum("ta,tb,tc->tabc", p_b, p_b, p_b)
    T_p_scaled = term_3 * T_p
    pp_H = (p[None, :, None] * p[None, None, :]) * H_p
    diag_bc = jnp.einsum("tab,bc->tabc", pp_H, I_n)
    diag_ac = jnp.einsum("tab,ac->tabc", pp_H, I_n)
    diag_ab = jnp.einsum("tac,ab->tabc", pp_H, I_n)
    diag_all = jnp.einsum("ta,ab,bc->tabc", J_phi, I_n, I_n)
    T_phi = T_p_scaled + diag_bc + diag_ac + diag_ab + diag_all
    return J_phi, H_phi, T_phi


def value_jac_hess_tensor3_fwd(fn: Callable[[Any], Any], x: Any) -> Tuple[Any, Any, Any, Any]:
    """Compute ``(fn(x), J, H, T)`` in a single fused nested forward-mode JVP pass.

    Avoids the 4-solve XLA CSE penalty of calling ``(fn, jacfwd, jacfwd^2, jacfwd^3)``
    separately on Diffrax ``while_loop`` ODE solves.
    """
    import jax
    import jax.numpy as jnp

    n = x.shape[0]
    basis = jnp.eye(n, dtype=x.dtype)

    def _val_and_j(x_):
        return jax.vmap(lambda v: jax.jvp(fn, (x_,), (v,)), out_axes=(None, -1))(basis)

    def _val_j_h(x_):
        def _step(v):
            (vals, J), (_, dJ) = jax.jvp(_val_and_j, (x_,), (v,))
            return vals, J, dJ

        return jax.vmap(_step, out_axes=(None, None, -1))(basis)

    def _step3(v):
        (vals, J, H), (_, _, dH) = jax.jvp(_val_j_h, (x,), (v,))
        return vals, J, H, dH

    vals, J, H, T = jax.vmap(_step3, out_axes=(None, None, None, -1))(basis)
    return vals, J, H, T


def value_jac_hess_tensor3_fwd_over_rev(
    fn: Callable[[Any], Any], x: Any
) -> Tuple[Any, Any, Any, Any]:
    """Compute ``(fn(x), J, H, T)`` in a single fused forward-over-reverse pass.

    Uses ``jax.vjp`` for the innermost reverse pass (1st order) and nested ``jax.jvp``
    for 2nd and 3rd orders, eliminating the redundant lower-order ODE/adjoint passes of
    calling ``(fn, jacrev, jacfwd(jacrev), jacfwd(jacfwd(jacrev)))`` separately.
    """
    import jax
    import jax.numpy as jnp

    n = x.shape[0]
    basis_in = jnp.eye(n, dtype=x.dtype)

    def _val_and_j(x_):
        vals, vjp_fn = jax.vjp(fn, x_)
        m = vals.shape[0]
        basis_out = jnp.eye(m, dtype=vals.dtype)
        (J,) = jax.vmap(vjp_fn)(basis_out)
        return vals, J

    def _val_j_h(x_):
        def _step(v):
            (vals, J), (_, dJ) = jax.jvp(_val_and_j, (x_,), (v,))
            return vals, J, dJ

        return jax.vmap(_step, out_axes=(None, None, -1))(basis_in)

    def _step3(v):
        (vals, J, H), (_, _, dH) = jax.jvp(_val_j_h, (x,), (v,))
        return vals, J, H, dH

    vals, J, H, T = jax.vmap(_step3, out_axes=(None, None, None, -1))(basis_in)
    return vals, J, H, T


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over a JSON-sanitized experiment config."""
    payload = json.dumps(sanitize_json(config_dict), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_opt_time(fit_result: Any, fallback_wall_s: float) -> Tuple[float, str]:
    """Resolve optimization time explicitly without falsy-0.0 ``or``-chaining.

    Returns ``(opt_time_s, source)`` where ``source`` is ``"opt_time"``,
    ``"execution_time"``, or ``"cold_fit_wall_fallback"``.
    """
    opt_t = getattr(fit_result, "opt_time", None)
    if opt_t is not None:
        return float(opt_t), "opt_time"
    exec_t = getattr(fit_result, "execution_time", None)
    if exec_t is not None:
        return float(exec_t), "execution_time"
    return float(fallback_wall_s), "cold_fit_wall_fallback"


def extract_opt_param_names(model: Any, n_params: int) -> Tuple[List[str], bool]:
    """Introspect canonical optimization parameter names from a ``CompartmentalModel``.

    Reads ``model.fit_result_summary_template["fit_result_summary_name"]`` indexed by
    ``model.unpacker_static_kwargs_["opt_params_combined_params_idx"]`` first, falling
    back to generic ``param_0..param_{n-1}`` only when unavailable. Returns
    ``(param_names, is_inferred)``.
    """
    unpacker = getattr(model, "unpacker_static_kwargs_", None)
    tmpl = getattr(model, "fit_result_summary_template", None)
    if isinstance(unpacker, dict) and tmpl is not None:
        opt_idx = unpacker.get("opt_params_combined_params_idx")
        if opt_idx is not None and "fit_result_summary_name" in tmpl:
            summary_names = tmpl["fit_result_summary_name"].tolist()
            if len(opt_idx) == n_params and (len(opt_idx) == 0 or max(opt_idx) < len(summary_names)):
                return [str(summary_names[i]) for i in opt_idx], False

    for attr in ("opt_param_names_", "param_names_", "fitted_param_names_"):
        val = getattr(model, attr, None)
        if val is not None and len(val) == n_params:
            return [str(v) for v in val], False
    fr = getattr(model, "fit_result_", None)
    for attr in ("param_names", "opt_param_names"):
        val = getattr(fr, attr, None) if fr is not None else None
        if val is not None and len(val) == n_params:
            return [str(v) for v in val], False

    return [f"param_{i}" for i in range(n_params)], True


@contextlib.contextmanager
def count_xla_compiles():
    """Attach ``_JaxCompileCounter`` under ``jax.log_compiles(True)`` to count XLA compiles."""
    import jax

    jax_logger = logging.getLogger("jax")
    prev_level = jax_logger.level
    counter = _JaxCompileCounter()
    jax_logger.addHandler(counter)
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        jax_logger.setLevel(logging.INFO)
    try:
        with jax.log_compiles(True):
            counter.reset()
            yield counter
    finally:
        jax_logger.removeHandler(counter)
        jax_logger.setLevel(prev_level)


@contextlib.contextmanager
def capture_clean_warm_handle():
    """Zero-overhead capture of the compiled solver invocation handle for true warm replicates.

    Records the exact already-compiled SciPy ``LoggingScipyWrapper.run`` or Optimistix
    ``optx_minimize`` call arguments without wrapping objectives or injecting callbacks,
    allowing subsequent steady-state timing replicates to execute with zero XLA retracing.
    """
    import niceode.jaxopt_utils as jaxopt_utils_mod
    import niceode.utils as utils_mod

    handle: Dict[str, Any] = {"kind": None, "callable": None}
    orig_scipy_run = utils_mod.LoggingScipyWrapper.run
    orig_optx_minimize = utils_mod.optx_minimize

    def _rec_scipy_run(self_s, *r_args, **r_kwargs):
        handle["kind"] = "scipy"
        handle["callable"] = lambda: orig_scipy_run(self_s, *r_args, **r_kwargs)
        return orig_scipy_run(self_s, *r_args, **r_kwargs)

    def _rec_optx_minimize(fn, solver, y0, *m_args, args=None, **m_kwargs):
        handle["kind"] = "optimistix"
        handle["callable"] = lambda: orig_optx_minimize(fn, solver, y0, *m_args, args=args, **m_kwargs)
        return orig_optx_minimize(fn, solver, y0, *m_args, args=args, **m_kwargs)

    utils_mod.LoggingScipyWrapper.run = _rec_scipy_run
    jaxopt_utils_mod.LoggingScipyWrapper.run = _rec_scipy_run
    utils_mod.optx_minimize = _rec_optx_minimize
    try:
        yield handle
    finally:
        utils_mod.LoggingScipyWrapper.run = orig_scipy_run
        jaxopt_utils_mod.LoggingScipyWrapper.run = orig_scipy_run
        utils_mod.optx_minimize = orig_optx_minimize


def log_progress(
    prefix: str,
    msg: str,
    t_section0: float,
    step_dt: Optional[float] = None,
) -> None:
    """Print an unbuffered progress marker with per-step and cumulative elapsed timers."""
    elapsed = time.perf_counter() - t_section0
    suffix = (
        f" (step={step_dt:.2f}s, total={elapsed:.1f}s)"
        if step_dt is not None
        else f" (t={elapsed:.1f}s)"
    )
    print(f"[{prefix}]{suffix} {msg}", flush=True)


@functools.lru_cache(maxsize=None)
def _get_traced_outer_solver_cls(solver_cls: type) -> type:
    """Return a cached Equinox-safe dynamic subclass for an Optimistix solver class."""
    import jax
    import jax.numpy as jnp

    class _TracedOuterSolver(solver_cls):
        _on_step_cb: Any = None

        def step(self, fn, y, args, options, state, tags):
            y_next, state_next, aux_next = super().step(fn, y, args, options, state, tags)
            moved = jnp.any(jnp.asarray(y_next) != jnp.asarray(y))
            jax.debug.callback(self._on_step_cb, y_next, moved)
            return y_next, state_next, aux_next

    _TracedOuterSolver.__name__ = f"_TracedOuter{solver_cls.__name__}"
    return _TracedOuterSolver


def wrap_outer_optx_solver(solver: Any, on_step_cb: Any) -> Any:
    """Wrap ONLY the outer Optimistix solver instance via a cached Equinox-safe subclass.

    Because ``type(solver).step`` is never mutated globally, nested inner MAP solvers
    (which also use ``optx.LBFGS``) remain completely untouched and PyTree ``treedef``
    identity stays stable across repeated calls.
    """
    traced_cls = _get_traced_outer_solver_cls(type(solver))
    inst = object.__new__(traced_cls)
    for k, v in solver.__dict__.items():
        object.__setattr__(inst, k, v)
    object.__setattr__(inst, "_on_step_cb", on_step_cb)
    return inst


def partition_parameter_indices(param_names: Sequence[str]) -> Dict[str, List[int]]:
    """Partition parameter indices into structural PK, residual error, and IIV/Cholesky groups."""
    pk_idx: List[int] = []
    var_idx: List[int] = []
    sigma_add_idx: Optional[int] = None
    sigma_prop_idx: Optional[int] = None
    omega_ka_idx: Optional[int] = None
    omega_vd_idx: Optional[int] = None
    omega_indices: List[int] = []

    for i, name in enumerate(param_names):
        low = str(name).lower()
        is_sigma = ("sigma" in low) or ("err" in low) or ("resid" in low)
        is_omega = (
            ("omega" in low)
            or ("iiv" in low)
            or ("iov" in low)
            or ("_sd" in low)
            or ("corr" in low)
            or ("chol" in low)
        )
        if is_sigma or is_omega:
            var_idx.append(i)
            if is_sigma:
                if ("prop" in low) and sigma_prop_idx is None:
                    sigma_prop_idx = i
                elif ("add" in low or "const" in low) and sigma_add_idx is None:
                    sigma_add_idx = i
            if is_omega:
                omega_indices.append(i)
                if "ka" in low and "corr" not in low and omega_ka_idx is None:
                    omega_ka_idx = i
                elif "vd" in low and "corr" not in low and omega_vd_idx is None:
                    omega_vd_idx = i
        else:
            pk_idx.append(i)

    if not pk_idx or not var_idx:
        pk_idx = list(range(min(3, len(param_names))))
        var_idx = list(range(min(3, len(param_names)), len(param_names)))
    if omega_ka_idx is None and len(omega_indices) >= 1:
        omega_ka_idx = omega_indices[0]
    if omega_vd_idx is None and len(omega_indices) >= 2:
        omega_vd_idx = omega_indices[-1]

    return {
        "pk": pk_idx,
        "var": var_idx,
        "sigma_add": [sigma_add_idx] if sigma_add_idx is not None else [],
        "sigma_prop": [sigma_prop_idx] if sigma_prop_idx is not None else [],
        "omega_ka": [omega_ka_idx] if omega_ka_idx is not None else [],
        "omega_vd": [omega_vd_idx] if omega_vd_idx is not None else [],
    }


def compute_convergence_milestones(
    steps: Sequence[Dict[str, Any]],
    ref_ofv: float,
    *,
    include_ofv_targets: bool = True,
) -> Dict[str, Optional[int]]:
    """Compute stopping-rule-normalized gradient-evaluation counts over moved accepted steps.

    Scans moved accepted outer steps (never rejected trial probes) using each step's
    cumulative gradient-evaluation index (``eval_idx + 1``). Set ``include_ofv_targets=False``
    for cross-preset IVP ablations where self-evaluated OFVs carry preset-dependent bias.
    """
    milestones: Dict[str, Optional[int]] = {
        "evals_to_delta_ofv_1e-1": None,
        "evals_to_delta_ofv_1e-2": None,
        "evals_to_delta_ofv_1e-3": None,
        "evals_to_grad_linf_1e-1": None,
        "evals_to_grad_linf_1e-2": None,
    }
    moved = [s for s in steps if s.get("step_moved", True)]
    if not moved:
        return milestones

    ofv_targets = [
        ("evals_to_delta_ofv_1e-1", 1e-1),
        ("evals_to_delta_ofv_1e-2", 1e-2),
        ("evals_to_delta_ofv_1e-3", 1e-3),
    ]
    grad_targets = [
        ("evals_to_grad_linf_1e-1", 1e-1),
        ("evals_to_grad_linf_1e-2", 1e-2),
    ]

    for pos, rec in enumerate(moved, start=1):
        ev_count = int(rec.get("eval_idx", pos - 1)) + 1
        f_val = rec.get("fun", float("nan"))
        g_arr = rec.get("grad")
        if include_ofv_targets and np.isfinite(ref_ofv) and np.isfinite(f_val):
            gap = abs(float(f_val) - float(ref_ofv))
            for key, tol in ofv_targets:
                if milestones[key] is None and gap <= tol:
                    milestones[key] = ev_count
        if g_arr is not None and np.all(np.isfinite(g_arr)):
            g_inf = float(np.linalg.norm(g_arr, ord=np.inf))
            for key, tol in grad_targets:
                if milestones[key] is None and g_inf <= tol:
                    milestones[key] = ev_count
    return milestones


def compute_non_conservative_diagnostics(
    steps: Sequence[Dict[str, Any]],
    *,
    rejected_tr_steps: int = 0,
    captured_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute post-hoc non-conservative gradient & curvature diagnostics on moved steps.

    Evaluated strictly over consecutive moved accepted steps ``(k -> k+1)``:
    - Secant curvature violations: ``s_k^T y_k <= 0``
    - Descent-direction sign flips: ``g_k^T s_k < 0`` while ``Delta f_k > 0``
    - Uphill moved steps: ``Delta f_k > 0``
    - Directional-derivative consistency ratio ``rho_k = Delta f_k / (g_k^T s_k)``
      (median and IQR, excluding ``|g_k^T s_k| <= 1e-14``)
    - Rejected trust-region step fraction: ``rejected_tr_steps / captured_steps``
    """
    moved = [s for s in steps if s.get("step_moved", True)]
    n_cap = int(captured_steps) if captured_steps is not None else len(steps)
    n_pairs = max(0, len(moved) - 1)

    secant_viol = 0
    sign_flips = 0
    uphill = 0
    rhos: List[float] = []

    for k in range(n_pairs):
        s_prev = moved[k]
        s_next = moved[k + 1]
        x0 = np.asarray(s_prev["x"], dtype=np.float64)
        x1 = np.asarray(s_next["x"], dtype=np.float64)
        g0 = np.asarray(s_prev["grad"], dtype=np.float64)
        g1 = np.asarray(s_next["grad"], dtype=np.float64)
        f0 = float(s_prev["fun"])
        f1 = float(s_next["fun"])
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1)) and np.all(np.isfinite(g0)) and np.all(np.isfinite(g1)) and np.isfinite(f0) and np.isfinite(f1)):
            continue
        sk = x1 - x0
        yk = g1 - g0
        df = f1 - f0
        sy = float(np.dot(sk, yk))
        gs = float(np.dot(g0, sk))
        if sy <= 0.0:
            secant_viol += 1
        if df > 0.0:
            uphill += 1
        if gs < 0.0 and df > 0.0:
            sign_flips += 1
        if abs(gs) > 1e-14:
            rhos.append(df / gs)

    rho_med = float(np.median(rhos)) if rhos else None
    rho_iqr = (
        float(np.percentile(rhos, 75) - np.percentile(rhos, 25))
        if len(rhos) >= 2
        else (0.0 if len(rhos) == 1 else None)
    )
    return {
        "n_moved_steps": len(moved),
        "n_step_pairs": n_pairs,
        "secant_violations_count": secant_viol,
        "secant_violations_frac": float(secant_viol / n_pairs) if n_pairs > 0 else 0.0,
        "descent_sign_flips_count": sign_flips,
        "descent_sign_flips_frac": float(sign_flips / n_pairs) if n_pairs > 0 else 0.0,
        "uphill_steps_count": uphill,
        "uphill_steps_frac": float(uphill / n_pairs) if n_pairs > 0 else 0.0,
        "rho_valid_count": len(rhos),
        "rho_median": rho_med,
        "rho_iqr": rho_iqr,
        "rejected_tr_steps": int(rejected_tr_steps),
        "captured_steps": n_cap,
        "rejected_tr_frac": float(rejected_tr_steps / n_cap) if n_cap > 0 else 0.0,
    }


__all__ = [
    "benchmark_callable",
    "block_tree_until_ready",
    "capture_clean_warm_handle",
    "clear_all_caches",
    "collect_environment_metadata",
    "compute_config_hash",
    "compute_convergence_milestones",
    "compute_non_conservative_diagnostics",
    "count_xla_compiles",
    "eval_ci_with_bundle",
    "extract_active_solver_config",
    "extract_max_inner_grad_inf_norm",
    "extract_opt_param_names",
    "extract_opt_time",
    "extract_se_vector",
    "get_jit_cache_size",
    "get_process_memory_mb",
    "log_progress",
    "matrix_diagnostics",
    "max_se_rel_err",
    "natural_to_log_jet_1st_to_3rd",
    "partition_parameter_indices",
    "pinned_cpu_thread_env",
    "rel_asym",
    "rel_frob_err",
    "run_json_subprocess",
    "sanitize_json",
    "summarize_dataset",
    "value_jac_hess_tensor3_fwd",
    "value_jac_hess_tensor3_fwd_over_rev",
    "wrap_outer_optx_solver",
    "write_strict_json",
]

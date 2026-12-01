"""Regression tests for fused JIT outer-Hessian compilation and zero warm retracing.

Verifies:
1. ``call1_compile_count > 0``, ``call2_compile_count == 0``, and ``warm_retrace_count == 0``
   across ``analytic_3rd``, ``hybrid_ode_fd`` (``log`` and ``true``), and
   ``hybrid_tangent_fd`` (``scaled`` and ``unscaled``).
2. Changing ``fd_eps`` across ``(1e-4, 1e-5, 1e-6)`` reuses the compiled kernel with
   zero retracing because ``fd_eps`` is passed as a traced ``float64`` scalar.
3. Numerical parity (``rel_frob_err <= 1e-13``) between the fused JIT path and eager
   ``compute_analytic_outer_hessian`` across Theophylline (diag & full-Omega),
   Compositional IOV, and Nimotuzumab 1-occ.
"""
from __future__ import annotations

import logging
from typing import List

import jax
import numpy as np
import pytest

from niceode.benchmark_utils import block_tree_until_ready, eval_ci_with_bundle, rel_frob_err
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    compute_analytic_outer_hessian,
)
from tests.regression.helpers import (
    build_interior_iov_occ_cov_dataset,
    load_baseline,
    load_nimo_dataset,
    load_theoph_dataset,
    nimo_objective_regularization_func,
)
from tests.regression.test_nimotuzumab_tmdd import _build_nimo_model
from tests.regression.test_theo_md_iov import _build_synthetic_theolike_iov_occ_cov_model
from tests.regression.test_theoph_multiode import _build_theoph_model


class _CompileLogCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Compiling " in msg or "Finished tracing" in msg:
            self.events.append(msg[:160])

    def reset(self) -> int:
        n = len(self.events)
        self.events.clear()
        return n


def _count_compiles_over_calls(fn, n_calls: int = 3) -> List[int]:
    jax_logger = logging.getLogger("jax")
    prev_level = jax_logger.level
    counter = _CompileLogCounter()
    jax_logger.addHandler(counter)
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        jax_logger.setLevel(logging.INFO)
    counts: List[int] = []
    try:
        with jax.log_compiles(True):
            for _ in range(n_calls):
                counter.reset()
                block_tree_until_ready(fn())
                counts.append(counter.reset())
    finally:
        jax_logger.removeHandler(counter)
        jax_logger.setLevel(prev_level)
    return counts


@pytest.mark.parametrize(
    "label,kw",
    [
        ("analytic_3rd", dict(hessian_source="analytic", hessian_method="analytic_3rd")),
        ("hybrid_ode_fd_log", dict(hessian_source="analytic", hessian_method="hybrid_ode_fd", fd_param_scale="log")),
        ("hybrid_ode_fd_true", dict(hessian_source="analytic", hessian_method="hybrid_ode_fd", fd_param_scale="true")),
        ("hybrid_tangent_fd_scaled", dict(hessian_source="analytic", hessian_method="hybrid_tangent_fd", scale_fd_step=True)),
        ("hybrid_tangent_fd_unscaled", dict(hessian_source="analytic", hessian_method="hybrid_tangent_fd", scale_fd_step=False)),
    ],
)
def test_outer_hessian_zero_warm_retracing(label: str, kw: dict) -> None:
    jax.clear_caches()
    df = load_theoph_dataset()
    opt_x = np.asarray(load_baseline("theoph_exact_stage4_ci_default")["opt_x"], dtype=np.float64)
    m = _build_theoph_model(
        batch_id=f"test_jit_cache_{label}",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        log_to_mlflow=False,
    )
    m.fit2(df, perform_fit=False, log_to_mlflow=False)

    counts = _count_compiles_over_calls(
        lambda: eval_ci_with_bundle(
            m,
            opt_x,
            estimate_b_i=True,
            ci_distribution="t",
            robust=True,
            ci_type="both",
            **kw,
        ),
        n_calls=3,
    )
    assert counts[0] > 0, f"{label}: expected Call #1 compiles > 0, got {counts}"
    assert counts[1] == 0, f"{label}: expected Call #2 compiles == 0, got {counts}"
    assert sum(counts[1:]) == 0, f"{label}: expected warm_retrace_count == 0, got {counts}"


def test_outer_hessian_fd_eps_sweep_zero_retracing() -> None:
    jax.clear_caches()
    df = load_theoph_dataset()
    opt_x = np.asarray(load_baseline("theoph_exact_stage4_ci_default")["opt_x"], dtype=np.float64)
    m = _build_theoph_model(
        batch_id="test_jit_cache_fd_eps",
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        log_to_mlflow=False,
    )
    m.fit2(df, perform_fit=False, log_to_mlflow=False)

    eps_iter = iter([1e-4, 1e-5, 1e-6])
    counts = _count_compiles_over_calls(
        lambda: m.compute_outer_hessian(
            params=opt_x,
            estimate_b_i=True,
            hessian_method="hybrid_tangent_fd",
            fd_eps=next(eps_iter),
            return_bundle=True,
        ),
        n_calls=3,
    )
    assert counts[0] > 0, f"fd_eps sweep: expected Call #1 compiles > 0, got {counts}"
    assert counts[1] == 0 and counts[2] == 0, f"fd_eps sweep retraced: {counts}"


def test_outer_hessian_jit_vs_eager_numerical_parity() -> None:
    def _assert_parity(m, opt_x, method: str, label: str) -> None:
        b_jit_est = m.compute_outer_hessian(
            params=opt_x,
            estimate_b_i=True,
            hessian_method=method,
            return_bundle=True,
        )
        eff_fd_eps = float(b_jit_est["_hessian_config"]["fd_eps"])
        b_fixed = b_jit_est["b_i"]
        b_jit_fixed = m.compute_outer_hessian(
            params=opt_x,
            b_i=b_fixed,
            estimate_b_i=False,
            hessian_method=method,
            fd_eps=eff_fd_eps,
            return_bundle=True,
        )
        b_eager_fixed = compute_analytic_outer_hessian(
            opt_params=opt_x,
            b_i=b_fixed,
            unpacker_static_kwargs=m.unpacker_static_kwargs_,
            loss_static_kwargs=m.loss_static_kwargs_,
            estimate_b_i=False,
            hessian_method=method,
            fd_eps=eff_fd_eps,
        )
        err_fixed = rel_frob_err(
            np.asarray(b_jit_fixed["H_beta"]), np.asarray(b_eager_fixed["H_beta"])
        )
        assert err_fixed <= 1e-13, f"{label} (fixed b_i): rel_frob_err={err_fixed:.3e} > 1e-13"

        b_eager_est = compute_analytic_outer_hessian(
            opt_params=opt_x,
            unpacker_static_kwargs=m.unpacker_static_kwargs_,
            loss_static_kwargs=m.loss_static_kwargs_,
            estimate_b_i=True,
            hessian_method=method,
            fd_eps=eff_fd_eps,
        )
        err_est = rel_frob_err(
            np.asarray(b_jit_est["H_beta"]), np.asarray(b_eager_est["H_beta"])
        )
        assert err_est <= 1e-9, f"{label} (estimate_b_i=True): rel_frob_err={err_est:.3e} > 1e-9"

    # 1. Theophylline diagonal & full-Omega
    df_th = load_theoph_dataset()
    for use_full, b_key, method in [
        (False, "theoph_exact_stage4_ci_default", "analytic_3rd"),
        (False, "theoph_exact_stage4_ci_default", "hybrid_tangent_fd"),
        (True, "theoph_full_omega_stage4_ci_default", "analytic_3rd"),
    ]:
        opt_x = np.asarray(load_baseline(b_key)["opt_x"], dtype=np.float64)
        m = _build_theoph_model(
            batch_id=f"test_parity_th_{use_full}_{method}",
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
            exact_focei=True,
            use_full_omega=use_full,
            log_to_mlflow=False,
        )
        m.fit2(df_th, perform_fit=False, log_to_mlflow=False)
        _assert_parity(m, opt_x, method, f"theoph full={use_full} {method}")

    # 2. Compositional IOV
    df_iov = build_interior_iov_occ_cov_dataset(12)
    opt_x_iov = np.asarray(
        load_baseline("synthetic_theolike_iov_occ_cov_analytic_stage4_ci_default")["opt_x"],
        dtype=np.float64,
    )
    m_iov = _build_synthetic_theolike_iov_occ_cov_model(
        batch_id="test_parity_iov",
        compositional_jet_mode="analytic",
        log_to_mlflow=False,
    )
    m_iov.fit2(df_iov, perform_fit=False, log_to_mlflow=False)
    _assert_parity(m_iov, opt_x_iov, "hybrid_ode_fd", "iov hybrid_ode_fd")

    # 3. Nimotuzumab 1-occ
    df_nimo = load_nimo_dataset()
    opt_x_nimo = np.asarray(load_baseline("nimo_reg_stage4_ci_default")["opt_x"], dtype=np.float64)
    m_nimo = _build_nimo_model(
        batch_id="test_parity_nimo",
        regularization_func=nimo_objective_regularization_func,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
        exact_focei=True,
        log_to_mlflow=False,
    )
    m_nimo.fit2(df_nimo, perform_fit=False, log_to_mlflow=False)
    _assert_parity(m_nimo, opt_x_nimo, "auto", "nimo auto")

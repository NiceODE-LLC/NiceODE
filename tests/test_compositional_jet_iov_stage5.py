"""Stage 5 Verification Suite: Compositional Sensitivity Jets & Multi-Occasion IOV/Covariates (G6-G9).

Validates the parallel compositional ODE sensitivity stack across four core guarantees:
- G6 (Module 1): 0th..3rd-order tensor parity (analytic & anchored_fd) vs nested forward-mode AD
  and full occasion-varying collapse identities on multi-occasion non-IOV models.
- G7 (Module 2): Cross-occasion IOV + occasion-varying covariate tensor parity (with inactive
  occasion padding K < K_max), carryover non-zeros, causal lower-triangular sparsity, and washout resets.
- G8 (Module 3): Exact FOCE-I & True Laplace outer gradients vs central finite differences both in
  isolation (fixed non-zero b_i, estimate_b_i_bool=False) and end-to-end through the inner IFT solver.
- G9 (Module 4): Stage 2/3 outer Hessians (analytic_3rd, hybrid_ode_fd, hybrid_tangent_fd vs central-FD
  outer gradient differences), auto-method dispatch, and Stage 4 asymptotic SEs / CIs.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

# Enable float64 for all numerical verification
jax.config.update("jax_enable_x64", True)

from niceode.diffeqs import OneCompartmentAbsorption
from niceode.jax_utils import create_jax_objective, resolve_outer_hessian_method
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    InnerOptimizerConfig,
    IVPSolverConfig,
    ObjectiveFunctionColumn,
    OuterOptimizerConfig,
    PopulationCoefficient,
)
from niceode.compositional_jet_solver import (
    solve_compositional_2ndorder_ivp_worker,
    solve_compositional_3rdorder_ivp_worker,
)


def _build_test_multi_occasion_df(
    with_occ_covs: bool = False,
    max_occ_k: int = 3,
) -> pd.DataFrame:
    r"""Construct a 3-subject multi-occasion synthetic PK dataset with exact Q12h dose carryover.

    Setup & Design Mutations:
    - Unequal occasion counts across subjects (Subject 3 always has K=2) exercise ragged
      batch padding masks (`occ_active`) alongside full-length subjects.
    - When `max_occ_k == 4` (used in Module 2 / G7), Subject 2 has 4 occasions (setting K_max=4)
      so Subject 1 has K=3 active occasions padded to K_max=4, letting us verify both multi-occasion
      carryover and inactive trailing slot k=3 masking on Subject 1.
    - When `with_occ_covs=True`, `WT` varies monotonically across occasions (+5 kg per occasion)
      and is centered/scaled (`(raw_wt - 70.0) / 10.0`) to keep outer optimization/Hessian conditioning
      well-scaled; true `cl` follows `3.0 * exp(0.2 * WT)` and analytical 1-compartment states
      `(A_c, A_g)` propagate continuously into each subsequent Q12h dosing occasion (`occ_duration = 12.0`).
    """
    if max_occ_k == 4:
        subjects_spec = [
            (1, [1, 2, 3], 70.0),
            (2, [1, 2, 3, 4], 80.0),
            (3, [1, 2], 65.0),
        ]
    else:
        subjects_spec = [
            (1, [1, 2, 3], 70.0),
            (2, [1, 2, 3], 80.0),
            (3, [1, 2], 65.0),
        ]

    tau_grid = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0]
    occ_duration = 12.0
    rows = []
    for subjid, occs, base_wt in subjects_spec:
        a_c_carry = 0.0
        a_g_carry = 0.0
        for occ_idx, occ in enumerate(occs):
            t0 = occ_idx * occ_duration
            raw_wt = (base_wt + occ_idx * 5.0) if with_occ_covs else base_wt
            wt_norm = (raw_wt - 70.0) / 10.0
            ka = 1.5
            cl = 3.0 * np.exp(0.2 * wt_norm) if with_occ_covs else 3.0
            vd = 30.0
            ke = cl / vd

            a_g0 = a_g_carry + 300.0
            a_c0 = a_c_carry
            for tau in tau_grid:
                t = t0 + tau
                amt = 300.0 if tau == 0.0 else 0.0
                a_c_tau = a_c0 * np.exp(-ke * tau) + a_g0 * (ka / (ka - ke)) * (
                    np.exp(-ke * tau) - np.exp(-ka * tau)
                )
                a_g_tau = a_g0 * np.exp(-ka * tau)
                conc = a_c_tau / vd
                dv = np.nan if tau == 0.0 else float(conc)
                rows.append({
                    "ID": subjid,
                    "OCC": occ,
                    "TIME": t,
                    "DV": dv,
                    "AMT": amt,
                    "IC_0": 0.0,
                    "WT": wt_norm,
                })
            # Propagate compartment amounts into next occasion
            a_c_carry = float(a_c_tau)
            a_g_carry = float(a_g_tau)
    return pd.DataFrame(rows)


def _build_test_interior_iov_df(n_subjects: int = 12) -> pd.DataFrame:
    r"""Construct an interior, well-identified multi-occasion IOV + WT cohort (N > P = 8).

    Stage 4 Observed Fisher covariance (R_beta^-1) requires an interior local MLE on a cohort
    with sufficient subjects (N > P) and genuine subject-level (IIV), occasion-level (IOV),
    and residual variability so R_beta is strictly positive definite (`eigvals(R) > 0`).
    """
    rng = np.random.default_rng(42)
    tau_grid = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0]
    occ_duration = 12.0
    rows = []
    for subjid in range(1, n_subjects + 1):
        eta_cl = rng.normal(0.0, 0.20)
        eta_vd = rng.normal(0.0, 0.20)
        base_wt = 70.0 + rng.normal(0.0, 8.0)
        a_c_carry = 0.0
        a_g_carry = 0.0
        for occ_idx, occ in enumerate([1, 2, 3]):
            kappa_cl = rng.normal(0.0, 0.15)
            raw_wt = base_wt + 5.0 * (occ_idx - 1)
            wt_norm = (raw_wt - 70.0) / 10.0
            ka = 1.5
            cl = 3.0 * np.exp(0.2 * wt_norm + eta_cl + kappa_cl)
            vd = 30.0 * np.exp(eta_vd)
            ke = cl / vd

            a_g0 = a_g_carry + 300.0
            a_c0 = a_c_carry
            for tau in tau_grid:
                t = occ_idx * occ_duration + tau
                amt = 300.0 if tau == 0.0 else 0.0
                a_c_tau = a_c0 * np.exp(-ke * tau) + a_g0 * (ka / (ka - ke)) * (
                    np.exp(-ke * tau) - np.exp(-ka * tau)
                )
                a_g_tau = a_g0 * np.exp(-ka * tau)
                dv = np.nan if tau == 0.0 else max(float(a_c_tau / vd + rng.normal(0.0, 0.3)), 1e-4)
                rows.append({
                    "ID": subjid,
                    "OCC": occ,
                    "TIME": t,
                    "DV": dv,
                    "AMT": amt,
                    "IC_0": 0.0,
                    "WT": wt_norm,
                })
            a_c_carry = float(a_c_tau)
            a_g_carry = float(a_g_tau)
    return pd.DataFrame(rows)


def _make_strict_ivp_config(
    rtol: float = 1e-12,
    atol: float = 1e-14,
) -> IVPSolverConfig:
    r"""Build high-precision Diffrax PIDController IVP config for tight sensitivity/FD parity checks.

    Matches both primal (`ode_stepsize_controller`) and augmented sensitivity
    (`augdyn_ode_stepsize_controller`) controllers so adaptive ODE integration noise stays
    well below the 1e-9..1e-5 derivative and finite-difference comparison thresholds.
    """
    return IVPSolverConfig(
        rtol=rtol,
        atol=atol,
        rtol_sens=rtol,
        atol_sens=atol,
        ode_stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        augdyn_ode_stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
    )


def _build_stage5_iov_model(
    true_laplace: bool = False,
    reset_state_on_occasion: bool = False,
    compositional_jet_mode: str = "analytic",
    compositional_fd_eps: float = 1e-5,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    inner_gtol: float = 1e-10,
) -> CompartmentalModel:
    r"""Construct multi-occasion IOV + occasion-varying WT 1-compartment absorption model.

    Parameterization yields 8 outer unconstrained parameters:
    - Fixed effects (4): pop_ka, pop_cl, pop_vd, and linear covariate slope theta_WT on cl.
    - Random-effect SDs (3): IIV on cl, IOV on cl, IIV on vd (total n_b = 2 + K_max per subject).
    - Residual error (1): additive sigma.
    Accepts mode toggles (`true_laplace`, `reset_state_on_occasion`, `compositional_jet_mode`)
    so Modules 2-4 can test combinatorial factorial slices without duplicating model wiring.
    """
    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
    ]
    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn(
                coeff_name="cl",
                column_name="WT",
                model_method="linear",
                optimization_init_val=0.2,
            )
        ]
    }
    return CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        dep_vars=dep_vars,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        ivp_solver_config=_make_strict_ivp_config(rtol=rtol, atol=atol),
        inner_optimizer_config=InnerOptimizerConfig(gtol=inner_gtol, maxiter=200),
        reset_state_on_occasion=reset_state_on_occasion,
        compositional_jet_mode=compositional_jet_mode,
        compositional_fd_eps=compositional_fd_eps,
        log_to_mlflow=False,
        exact_focei=True,
        true_laplace=true_laplace,
    )


def _compute_ground_truth_3rdorder_jacfwd(
    y0: jnp.ndarray,
    p_occ_nominal: jnp.ndarray,
    dose_mass: jnp.ndarray,
    next_occ_teval_idx: jnp.ndarray,
    occ_active: jnp.ndarray,
    ivp_kw: Dict[str, Any],
    iiv_idx: Tuple[int, ...],
    iov_idx: Tuple[int, ...],
    reset_state_on_occasion: bool,
    occ_varying_theta: bool,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    Dict[str, jnp.ndarray],
    Dict[str, jnp.ndarray],
    Dict[str, jnp.ndarray],
]:
    r"""Compute exact 0th..3rd-order multi-occasion reference tensors via nested jax.jacfwd.

    Uses `CompartmentalModel._solve_generic_ivp_jax_worker` with `testing_kwargs={"adjoint": ForwardMode()}`
    so Diffrax uses its forward-mode JVP solver loop (supporting arbitrary nested `jax.jacfwd` cleanly
    and efficiently, unlike `RecursiveCheckpointAdjoint` which rejects `jvp`, or `DirectAdjoint` which
    unrolls `max_steps` scan layers). Evaluates exact derivatives w.r.t. log-scale offsets
    `delta_phi = [delta_b_i, delta_theta]` around `p_occ_nominal`, mirroring the exact compositional
    bottleneck parameterization for IIV, masked IOV, and global vs per-occasion fixed effects.
    """
    n_occ, n_p = p_occ_nominal.shape
    z_bar_occ = jnp.log(p_occ_nominal)
    n_iiv = len(iiv_idx)
    n_iov = len(iov_idx)
    has_iov = n_iov > 0
    n_b = n_iiv + (n_occ * n_iov if has_iov else 0)
    n_theta_eff = (n_occ * n_p) if occ_varying_theta else n_p
    n_phi = n_b + n_theta_eff

    iiv_idx_arr = jnp.asarray(iiv_idx, dtype=jnp.int32)
    iov_idx_arr = jnp.asarray(iov_idx, dtype=jnp.int32)

    def _phi_to_p_occ(delta_phi: jnp.ndarray) -> jnp.ndarray:
        delta_b = delta_phi[:n_b]
        delta_th = delta_phi[n_b:]
        if occ_varying_theta:
            dz_occ = delta_th.reshape((n_occ, n_p))
        else:
            dz_occ = jnp.broadcast_to(delta_th[None, :], (n_occ, n_p))
        if n_iiv > 0:
            dz_occ = dz_occ.at[:, iiv_idx_arr].add(delta_b[:n_iiv][None, :])
        if has_iov:
            delta_kappa = delta_b[n_iiv:].reshape((n_occ, n_iov))
            delta_kappa = jnp.where(occ_active[:, None], delta_kappa, 0.0)
            dz_occ = dz_occ.at[:, iov_idx_arr].add(delta_kappa)
        return jnp.exp(z_bar_occ + dz_occ)

    def _fwd_state_and_conc(delta_phi: jnp.ndarray):
        return CompartmentalModel._solve_generic_ivp_jax_worker(
            y0=y0,
            args=_phi_to_p_occ(delta_phi),
            dose_mass=dose_mass,
            next_occ_teval_idx=next_occ_teval_idx,
            occ_active=occ_active,
            tspan=ivp_kw["tspan"],
            teval=ivp_kw["teval"],
            dt0=ivp_kw["dt0"],
            ode_func=ivp_kw["ode_func"],
            get_initial_state_func=ivp_kw["get_initial_state_func"],
            calc_observable_func=ivp_kw["calc_observable_func"],
            diffrax_solver=ivp_kw["diffrax_solver"],
            diffrax_step_ctrl=ivp_kw["diffrax_step_ctrl"],
            diffrax_max_steps=ivp_kw["diffrax_max_steps"],
            reset_state_on_occasion=reset_state_on_occasion,
            testing_kwargs={"adjoint": diffrax.ForwardMode()},
        )

    def _fwd_conc(delta_phi: jnp.ndarray) -> jnp.ndarray:
        return _fwd_state_and_conc(delta_phi)[1]

    def _fwd_state(delta_phi: jnp.ndarray) -> jnp.ndarray:
        return _fwd_state_and_conc(delta_phi)[0]

    @jax.jit
    def _eval_all(delta_phi_zero: jnp.ndarray):
        y_traj, y_conc = _fwd_state_and_conc(delta_phi_zero)
        J_state = jax.jacfwd(_fwd_state)(delta_phi_zero)
        J_conc_all = jax.jacfwd(_fwd_conc)(delta_phi_zero)
        H_conc_all = jax.jacfwd(jax.jacfwd(_fwd_conc))(delta_phi_zero)
        T_conc_all = jax.jacfwd(jax.jacfwd(jax.jacfwd(_fwd_conc)))(delta_phi_zero)
        return y_traj, y_conc, J_state, J_conc_all, H_conc_all, T_conc_all

    zero_phi = jnp.zeros((n_phi,), dtype=jnp.float64)
    y_traj, y_conc, J_state, J_conc_all, H_conc_all, T_conc_all = _eval_all(zero_phi)

    J_wrt_theta = J_state[:, :, n_b:]
    J_conc = {
        "J_conc_wrt_eta": J_conc_all[:, :n_b],
        "J_conc_wrt_theta": J_conc_all[:, n_b:],
    }
    H_conc = {
        "H_conc_wrt_eta": H_conc_all[:, :n_b, :n_b],
        "H_conc_wrt_eta_theta": H_conc_all[:, :n_b, n_b:],
        "H_conc_wrt_theta": H_conc_all[:, n_b:, n_b:],
    }
    T_conc = {
        "T_conc_wrt_eta": T_conc_all[:, :n_b, :n_b, :n_b],
        "T_conc_wrt_eta_eta_theta": T_conc_all[:, :n_b, :n_b, n_b:],
        "T_conc_wrt_eta_theta_theta": T_conc_all[:, :n_b, n_b:, n_b:],
        "T_conc_wrt_theta": T_conc_all[:, n_b:, n_b:, n_b:],
    }
    return y_traj, y_conc, J_wrt_theta, J_conc, H_conc, T_conc


def _assert_3rdorder_tensors_close(
    got: Tuple[Any, ...],
    ref: Tuple[Any, ...],
    tol_y: float = 1e-9,
    tol_j: float = 1e-9,
    tol_h: float = 1e-8,
    tol_t: float = 1e-7,
    jw_scale: Optional[jnp.ndarray] = None,
) -> None:
    r"""Assert full 0th..3rd-order tensor parity across concentration and sensitivity dicts.

    If `jw_scale` is supplied (monolithic augdyn solvers return `J_wrt_theta` in natural parameter
    scale `dy / dp` whereas compositional solvers and `jacfwd` return log-scale `dy / d(log p)`),
    rescales `jw_g` by `p_nominal` prior to comparing state Jacobians.
    """
    y_g, yc_g, jw_g, j_g, h_g, t_g = got
    y_r, yc_r, jw_r, j_r, h_r, t_r = ref
    jw_cmp = jw_g * jw_scale[None, None, :] if jw_scale is not None else jw_g

    np.testing.assert_allclose(np.asarray(y_g), np.asarray(y_r), rtol=tol_y, atol=tol_y)
    np.testing.assert_allclose(np.asarray(yc_g), np.asarray(yc_r), rtol=tol_y, atol=tol_y)
    np.testing.assert_allclose(np.asarray(jw_cmp), np.asarray(jw_r), rtol=tol_j, atol=tol_j)
    for key in ("J_conc_wrt_eta", "J_conc_wrt_theta"):
        np.testing.assert_allclose(np.asarray(j_g[key]), np.asarray(j_r[key]), rtol=tol_j, atol=tol_j)
    for key in ("H_conc_wrt_eta", "H_conc_wrt_eta_theta", "H_conc_wrt_theta"):
        np.testing.assert_allclose(np.asarray(h_g[key]), np.asarray(h_r[key]), rtol=tol_h, atol=tol_h)
    for key in (
        "T_conc_wrt_eta",
        "T_conc_wrt_eta_eta_theta",
        "T_conc_wrt_eta_theta_theta",
        "T_conc_wrt_theta",
    ):
        np.testing.assert_allclose(np.asarray(t_g[key]), np.asarray(t_r[key]), rtol=tol_t, atol=tol_t)


# ==============================================================================
# Test Module 1: Compositional Jet Tensor Parity on Multi-Occasion Non-IOV Models (G6)
# ==============================================================================


@pytest.mark.parametrize("reset_state", [False, True])
def test_compositional_jet_tensor_parity_multi_occ_non_iov(reset_state: bool):
    r"""Module 1 (G6): Verify compositional & monolithic 2nd/3rd-order jets vs nested jacfwd oracle.

    Purpose:
    Confirms that the parallel compositional Pass-1/Pass-2 solver reproduces both the monolithic
    augmented-dynamics solver and an independent nested `jax.jacfwd` reference through all
    derivative orders (0th..3rd) on multi-occasion data without IOV, under both state carry regimes.

    Mutations & Subtests:
    - Parametrized across `reset_state in [False, True]` (continuous Q12h dose carryover vs washout reset).
    - Subtest 1: Monolithic 2nd-order vs compositional 2nd-order (`analytic`) against `jacfwd`
      across all 6 output tensors (`y_traj`, `y_conc`, `J_wrt_theta`, `J_conc_wrt_eta/theta`,
      `H_conc_wrt_eta/eta_theta/theta`).
    - Subtest 2: Compositional 2nd-order in `anchored_fd` mode (`fd_eps=1e-5`) vs `jacfwd` (`< 1e-5`).
    - Subtest 3: Monolithic 3rd-order and compositional 3rd-order (`analytic`) vs `jacfwd` across
      all 10 output tensors (adding all four `T_conc_*` 3rd-order sensitivity tensors).
    - Subtest 4: Compositional 3rd-order in `anchored_fd` mode (`fd_eps=1e-5`) vs `jacfwd` (`< 1e-5`).
    - Subtest 5: Toggles `occ_varying_theta=True` and checks that summing over the expanded occasion
      axes reproduces `occ_varying_theta=False` to `< 1e-10` across all 6 mixed/theta tensors.
    """
    df = _build_test_multi_occasion_df(with_occ_covs=False)

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
    ]

    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        ivp_solver_config=_make_strict_ivp_config(rtol=1e-12, atol=1e-14),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-10),
        reset_state_on_occasion=reset_state,
        log_to_mlflow=False,
        exact_focei=True,
        true_laplace=True,
    )
    model.fit2(df, perform_fit=False, log_to_mlflow=False)

    model._ensure_2ndorder_solvers_compiled()
    model._ensure_3rdorder_solvers_compiled()

    solver_2nd_std = model.loss_static_kwargs_["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0]
    solver_3rd_std = model.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0]
    ivp_kw = model.loss_static_kwargs_["compiled_ivp_solver_novmap_arr"][0].keywords

    y0_s1 = model.loss_static_kwargs_["ode_t0_vals"][0][0]
    c_s1 = jnp.array([3.0, 1.5, 30.0], dtype=jnp.float64)
    c_s1_2d = jnp.broadcast_to(c_s1[None, :], (3, 3))
    dose_s1 = model.loss_static_kwargs_["dose_mass"][0][0]
    nxt_idx_s1 = model.loss_static_kwargs_["next_occ_teval_idx"][0][0]
    occ_act_s1 = model.loss_static_kwargs_["subject_occ_active_status_per_ode"][0][0]

    kw = solver_2nd_std.keywords
    kw3 = solver_3rd_std.keywords
    iiv_idx = tuple(int(x) for x in kw["pop_coeff_for_J_idx"])

    # Ground-truth nested jax.jacfwd through 0th-order worker
    gt_non_occ = _compute_ground_truth_3rdorder_jacfwd(
        y0=y0_s1,
        p_occ_nominal=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        ivp_kw=ivp_kw,
        iiv_idx=iiv_idx,
        iov_idx=(),
        reset_state_on_occasion=reset_state,
        occ_varying_theta=False,
    )
    y_gt, yc_gt, jw_gt, j_gt, h_gt, t_gt = gt_non_occ

    # 1. Monolithic 2nd-order vs ground truth and Compositional 2nd-order (analytic)
    res_2nd_std = solver_2nd_std(y0_s1, c_s1, dose_s1, nxt_idx_s1, occ_act_s1)
    res_2nd_comp = solve_compositional_2ndorder_ivp_worker(
        y0=y0_s1,
        args=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw["tspan"],
        teval=kw["teval"],
        dt0=kw["dt0"],
        comp_1st_ode_func=kw["comp_1st_ode_func"],
        comp_2nd_ode_func=kw["comp_2nd_ode_func"],
        get_initial_state_func=kw["get_initial_state_func"],
        calc_observable_func=kw["calc_observable_func"],
        diffrax_solver=kw["diffrax_solver"],
        diffrax_step_ctrl=kw["diffrax_step_ctrl"],
        diffrax_max_steps=kw["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=reset_state,
        occ_varying_theta=False,
        jet_mode="analytic",
    )
    for res_2nd, scale in ((res_2nd_std, c_s1), (res_2nd_comp, None)):
        y_2, yc_2, jw_2, j_2, h_2 = res_2nd
        jw_cmp = jw_2 * scale[None, None, :] if scale is not None else jw_2
        np.testing.assert_allclose(np.asarray(y_2), np.asarray(y_gt), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(np.asarray(yc_2), np.asarray(yc_gt), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(np.asarray(jw_cmp), np.asarray(jw_gt), rtol=1e-9, atol=1e-9)
        for key in ("J_conc_wrt_eta", "J_conc_wrt_theta"):
            np.testing.assert_allclose(np.asarray(j_2[key]), np.asarray(j_gt[key]), rtol=1e-9, atol=1e-9)
        for key in ("H_conc_wrt_eta", "H_conc_wrt_eta_theta", "H_conc_wrt_theta"):
            np.testing.assert_allclose(np.asarray(h_2[key]), np.asarray(h_gt[key]), rtol=1e-8, atol=1e-8)

    # 2. Compositional 2nd-order (anchored_fd) vs ground truth
    res_2nd_fd = solve_compositional_2ndorder_ivp_worker(
        y0=y0_s1,
        args=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw["tspan"],
        teval=kw["teval"],
        dt0=kw["dt0"],
        comp_1st_ode_func=kw["comp_1st_ode_func"],
        comp_2nd_ode_func=kw["comp_2nd_ode_func"],
        get_initial_state_func=kw["get_initial_state_func"],
        calc_observable_func=kw["calc_observable_func"],
        diffrax_solver=kw["diffrax_solver"],
        diffrax_step_ctrl=kw["diffrax_step_ctrl"],
        diffrax_max_steps=kw["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=reset_state,
        occ_varying_theta=False,
        jet_mode="anchored_fd",
        fd_eps=1e-5,
    )
    _, _, _, _, h_2_fd = res_2nd_fd
    for key in ("H_conc_wrt_eta", "H_conc_wrt_eta_theta", "H_conc_wrt_theta"):
        assert jnp.max(jnp.abs(h_2_fd[key] - h_gt[key])) < 1e-5

    # 3. Monolithic 3rd-order and Compositional 3rd-order (analytic) vs ground truth
    res_3rd_std = solver_3rd_std(y0_s1, c_s1, dose_s1, nxt_idx_s1, occ_act_s1)
    res_3rd_comp = solve_compositional_3rdorder_ivp_worker(
        y0=y0_s1,
        args=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw3["tspan"],
        teval=kw3["teval"],
        dt0=kw3["dt0"],
        comp_2nd_ode_func=kw3["comp_2nd_ode_func"],
        comp_3rd_ode_func=kw3["comp_3rd_ode_func"],
        get_initial_state_func=kw3["get_initial_state_func"],
        calc_observable_func=kw3["calc_observable_func"],
        diffrax_solver=kw3["diffrax_solver"],
        diffrax_step_ctrl=kw3["diffrax_step_ctrl"],
        diffrax_max_steps=kw3["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw3["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw3["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=reset_state,
        occ_varying_theta=False,
        jet_mode="analytic",
    )
    _assert_3rdorder_tensors_close(
        res_3rd_std, gt_non_occ, 1e-9, 1e-9, 1e-8, 1e-7, jw_scale=c_s1
    )
    _assert_3rdorder_tensors_close(res_3rd_comp, gt_non_occ, 1e-9, 1e-9, 1e-8, 1e-7)

    # 4. Compositional 3rd-order (anchored_fd) vs ground truth
    res_3rd_fd = solve_compositional_3rdorder_ivp_worker(
        y0=y0_s1,
        args=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw3["tspan"],
        teval=kw3["teval"],
        dt0=kw3["dt0"],
        comp_2nd_ode_func=kw3["comp_2nd_ode_func"],
        comp_3rd_ode_func=kw3["comp_3rd_ode_func"],
        get_initial_state_func=kw3["get_initial_state_func"],
        calc_observable_func=kw3["calc_observable_func"],
        diffrax_solver=kw3["diffrax_solver"],
        diffrax_step_ctrl=kw3["diffrax_step_ctrl"],
        diffrax_max_steps=kw3["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw3["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw3["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=reset_state,
        occ_varying_theta=False,
        jet_mode="anchored_fd",
        fd_eps=1e-5,
    )
    _assert_3rdorder_tensors_close(res_3rd_fd, gt_non_occ, 1e-9, 1e-9, 1e-8, 1e-5)

    # 5. Full Occasion-Varying Collapse Identity across ALL 6 occasion-summed tensors
    res_3rd_occ = solve_compositional_3rdorder_ivp_worker(
        y0=y0_s1,
        args=c_s1_2d,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw3["tspan"],
        teval=kw3["teval"],
        dt0=kw3["dt0"],
        comp_2nd_ode_func=kw3["comp_2nd_ode_func"],
        comp_3rd_ode_func=kw3["comp_3rd_ode_func"],
        get_initial_state_func=kw3["get_initial_state_func"],
        calc_observable_func=kw3["calc_observable_func"],
        diffrax_solver=kw3["diffrax_solver"],
        diffrax_step_ctrl=kw3["diffrax_step_ctrl"],
        diffrax_max_steps=kw3["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw3["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw3["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=reset_state,
        occ_varying_theta=True,
        jet_mode="analytic",
    )
    _, _, _, J_comp, H_comp, T_comp = res_3rd_comp
    _, _, _, J_occ, H_occ, T_occ = res_3rd_occ
    n_t = J_comp["J_conc_wrt_theta"].shape[0]
    n_b, n_k, n_p = 2, 3, 3

    J_th_sum = jnp.sum(J_occ["J_conc_wrt_theta"].reshape(n_t, n_k, n_p), axis=1)
    assert jnp.max(jnp.abs(J_comp["J_conc_wrt_theta"] - J_th_sum)) < 1e-10

    H_bth_sum = jnp.sum(H_occ["H_conc_wrt_eta_theta"].reshape(n_t, n_b, n_k, n_p), axis=2)
    assert jnp.max(jnp.abs(H_comp["H_conc_wrt_eta_theta"] - H_bth_sum)) < 1e-10

    H_th2_sum = jnp.sum(H_occ["H_conc_wrt_theta"].reshape(n_t, n_k, n_p, n_k, n_p), axis=(1, 3))
    assert jnp.max(jnp.abs(H_comp["H_conc_wrt_theta"] - H_th2_sum)) < 1e-10

    T_bbth_sum = jnp.sum(
        T_occ["T_conc_wrt_eta_eta_theta"].reshape(n_t, n_b, n_b, n_k, n_p), axis=3
    )
    assert jnp.max(jnp.abs(T_comp["T_conc_wrt_eta_eta_theta"] - T_bbth_sum)) < 1e-10

    T_bth2_sum = jnp.sum(
        T_occ["T_conc_wrt_eta_theta_theta"].reshape(n_t, n_b, n_k, n_p, n_k, n_p), axis=(2, 4)
    )
    assert jnp.max(jnp.abs(T_comp["T_conc_wrt_eta_theta_theta"] - T_bth2_sum)) < 1e-10

    T_th3_sum = jnp.sum(
        T_occ["T_conc_wrt_theta"].reshape(n_t, n_k, n_p, n_k, n_p, n_k, n_p), axis=(1, 3, 5)
    )
    assert jnp.max(jnp.abs(T_comp["T_conc_wrt_theta"] - T_th3_sum)) < 1e-10


# ==============================================================================
# Test Module 2: Cross-Occasion IOV & Occasion-Varying Covariate Sensitivity Checks (G7)
# ==============================================================================


def test_cross_occasion_iov_and_occ_covs_sensitivities():
    r"""Module 2 (G7): Verify K=3 active / K_max=4 IOV + occ-cov 3rd-order tensors vs jacfwd and causal sparsity.

    Purpose:
    Tests the compositional bottleneck when parameters truly vary per occasion via both IOV
    (`kappa_{i,k}`) and occasion-varying covariates (`WT` -> `occ_varying_theta=True`), on a
    padded subject trajectory (`K=3` active occasions out of `K_max=4`, so `n_phi = 6 + 12 = 18`).

    Mutations & Subtests:
    - Case A (`reset_state_on_occasion=False`, continuous carryover):
      1. Analytic mode: checks all 10 output tensors against independent nested `jax.jacfwd` (`< 1e-8`).
      2. Anchored-FD mode (`fd_eps=1e-5`): checks all 10 output tensors vs `jacfwd` (`< 1e-5` H, `< 1e-4` T).
      3. Carryover sensitivity check: asserts strictly non-zero cross-occasion dependencies (`> 1e-4`)
         for observations in occasions k'=1,2 w.r.t. earlier occasion kappa_0/kappa_1/kappa_2.
      4. Causal lower-triangular sparsity: asserts exact `< 1e-14` zeros for observations in earlier
         occasion k w.r.t. future occasion parameters (`kappa_{k'}`, `theta_{k'}` for `k' > k`).
      5. Padded inactive occasion masking: Subject 1's inactive k=3 slot (`occ_active[3]=False`) must
         produce exact `0.0` predictions and zero sensitivity columns (`kappa_3`, `theta_3`).
      6. Tensor symmetry check: verifies exact 2-way Hessian and 3-way+ 3rd-order symmetry (`< 1e-12`).
    - Case B (`reset_state_on_occasion=True`, washout reset):
      Rebuilds the model with state resets between occasions and verifies all cross-occasion
      derivatives (`J`, `H_eta`, `T_eta` off-diagonal occasion blocks) collapse to `< 1e-14`.
    """
    df = _build_test_multi_occasion_df(with_occ_covs=True, max_occ_k=4)

    # Case A: Continuous carryover (reset_state_on_occasion=False)
    model_cont = _build_stage5_iov_model(true_laplace=True, reset_state_on_occasion=False)
    model_cont.fit2(df, perform_fit=False, log_to_mlflow=False)
    model_cont._ensure_3rdorder_solvers_compiled()

    solver_3rd = model_cont.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0]
    ivp_kw = model_cont.loss_static_kwargs_["compiled_ivp_solver_novmap_arr"][0].keywords
    kw3 = solver_3rd.keywords

    # Subject 1 has K=3 active occasions padded to K_max=4
    y0_s1 = model_cont.loss_static_kwargs_["ode_t0_vals"][0][0]
    dose_s1 = model_cont.loss_static_kwargs_["dose_mass"][0][0]
    nxt_idx_s1 = model_cont.loss_static_kwargs_["next_occ_teval_idx"][0][0]
    occ_act_s1 = model_cont.loss_static_kwargs_["subject_occ_active_status_per_ode"][0][0]
    assert tuple(bool(x) for x in occ_act_s1) == (True, True, True, False)

    c_s1 = jnp.array(
        [
            [3.0, 1.5, 30.0],
            [3.3, 1.5, 30.0],
            [3.6, 1.5, 30.0],
            [3.0, 1.5, 30.0],
        ],
        dtype=jnp.float64,
    )

    iiv_idx = tuple(int(x) for x in kw3["pop_coeff_for_J_idx"])
    iov_idx = tuple(int(x) for x in kw3["pop_coeff_w_iov_bi_idx"])

    gt_s1 = _compute_ground_truth_3rdorder_jacfwd(
        y0=y0_s1,
        p_occ_nominal=c_s1,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        ivp_kw=ivp_kw,
        iiv_idx=iiv_idx,
        iov_idx=iov_idx,
        reset_state_on_occasion=False,
        occ_varying_theta=True,
    )

    # 1. Analytic vs ground-truth nested jax.jacfwd (phi length n_b + K_max * n_p = 6 + 12 = 18)
    res_3rd_an = solver_3rd(y0_s1, c_s1, dose_s1, nxt_idx_s1, occ_act_s1)
    _assert_3rdorder_tensors_close(res_3rd_an, gt_s1, tol_y=1e-9, tol_j=1e-8, tol_h=1e-8, tol_t=1e-8)

    # 2. Anchored FD vs ground-truth nested jax.jacfwd
    res_3rd_fd = solve_compositional_3rdorder_ivp_worker(
        y0=y0_s1,
        args=c_s1,
        dose_mass=dose_s1,
        next_occ_teval_idx=nxt_idx_s1,
        occ_active=occ_act_s1,
        tspan=kw3["tspan"],
        teval=kw3["teval"],
        dt0=kw3["dt0"],
        comp_2nd_ode_func=kw3["comp_2nd_ode_func"],
        comp_3rd_ode_func=kw3["comp_3rd_ode_func"],
        get_initial_state_func=kw3["get_initial_state_func"],
        calc_observable_func=kw3["calc_observable_func"],
        diffrax_solver=kw3["diffrax_solver"],
        diffrax_step_ctrl=kw3["diffrax_step_ctrl"],
        diffrax_max_steps=kw3["diffrax_max_steps"],
        pop_coeff_for_J_idx=kw3["pop_coeff_for_J_idx"],
        pop_coeff_w_iov_bi_idx=kw3["pop_coeff_w_iov_bi_idx"],
        reset_state_on_occasion=False,
        occ_varying_theta=True,
        jet_mode="anchored_fd",
        fd_eps=1e-5,
    )
    _assert_3rdorder_tensors_close(res_3rd_fd, gt_s1, tol_y=1e-9, tol_j=1e-8, tol_h=1e-5, tol_t=1e-4)

    _, yc_an, _, J_an, H_an, T_an = res_3rd_an
    n_tau = yc_an.shape[0] // 4
    # b_i indices: [eta_cl (0), eta_vd (1), kappa_0 (2), kappa_1 (3), kappa_2 (4), kappa_3 (5)]
    J_eta = J_an["J_conc_wrt_eta"]
    J_th = J_an["J_conc_wrt_theta"]
    H_eta = H_an["H_conc_wrt_eta"]
    T_eta = T_an["T_conc_wrt_eta"]

    assert J_eta.shape == (4 * n_tau, 6)
    assert J_th.shape == (4 * n_tau, 12)
    assert H_eta.shape == (4 * n_tau, 6, 6)
    assert T_eta.shape == (4 * n_tau, 6, 6, 6)

    # Carryover k' > k strictly non-zero: occasion 1/2 depend on kappa_0 (idx 2) and kappa_1 (idx 3)
    assert float(jnp.max(jnp.abs(J_eta[n_tau : 2 * n_tau, 2]))) > 1e-4
    assert float(jnp.max(jnp.abs(H_eta[n_tau : 3 * n_tau, 2, 3]))) > 1e-4
    assert float(jnp.max(jnp.abs(T_eta[2 * n_tau : 3 * n_tau, 2, 3, 4]))) > 1e-4

    # Exact causal lower-triangular zeros: obs in occasion k has 0 derivative wrt future active k' > k
    for k_obs in range(3):
        obs_sl = slice(k_obs * n_tau, (k_obs + 1) * n_tau)
        for k_param in range(k_obs + 1, 3):
            kap_idx = 2 + k_param
            th_sl = slice(3 * k_param, 3 * (k_param + 1))
            assert jnp.max(jnp.abs(J_eta[obs_sl, kap_idx])) < 1e-14
            assert jnp.max(jnp.abs(J_th[obs_sl, th_sl])) < 1e-14
            assert jnp.max(jnp.abs(H_eta[obs_sl, :, kap_idx])) < 1e-14
            assert jnp.max(jnp.abs(T_eta[obs_sl, :, :, kap_idx])) < 1e-14

    # Padded inactive occasion k=3 (idx 3*n_tau:4*n_tau, kappa_3 idx 5, theta_3 cols 9:12) exact 0
    assert jnp.max(jnp.abs(yc_an[3 * n_tau :])) == 0.0
    assert jnp.max(jnp.abs(J_eta[:, 5])) == 0.0
    assert jnp.max(jnp.abs(J_th[:, 9:12])) == 0.0
    assert jnp.max(jnp.abs(H_eta[:, :, 5])) == 0.0
    assert jnp.max(jnp.abs(T_eta[:, :, :, 5])) == 0.0

    # Tensor symmetry checks
    assert jnp.max(jnp.abs(H_eta - jnp.swapaxes(H_eta, -2, -1))) < 1e-12
    assert jnp.max(jnp.abs(T_eta - jnp.transpose(T_eta, (0, 1, 3, 2)))) < 1e-12
    assert jnp.max(jnp.abs(T_eta - jnp.transpose(T_eta, (0, 2, 1, 3)))) < 1e-12

    # Case B: Washout reset (reset_state_on_occasion=True) => zero cross-occasion derivatives
    model_wash = _build_stage5_iov_model(true_laplace=True, reset_state_on_occasion=True)
    model_wash.fit2(df, perform_fit=False, log_to_mlflow=False)
    model_wash._ensure_3rdorder_solvers_compiled()
    solver_3rd_wash = model_wash.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0]

    _, _, _, J_wash, H_wash, T_wash = solver_3rd_wash(y0_s1, c_s1, dose_s1, nxt_idx_s1, occ_act_s1)
    H_eta_w = H_wash["H_conc_wrt_eta"]
    T_eta_w = T_wash["T_conc_wrt_eta"]
    for i_k in range(3):
        obs_sl = slice(i_k * n_tau, (i_k + 1) * n_tau)
        for j_k in range(3):
            if i_k != j_k:
                assert jnp.max(jnp.abs(J_wash["J_conc_wrt_eta"][obs_sl, 2 + j_k])) < 1e-14
                assert jnp.max(jnp.abs(H_eta_w[:, 2 + i_k, 2 + j_k])) < 1e-14
                for m_k in range(3):
                    if len({i_k, j_k, m_k}) > 1:
                        assert jnp.max(jnp.abs(T_eta_w[:, 2 + i_k, 2 + j_k, 2 + m_k])) < 1e-14


# ==============================================================================
# Test Module 3: Exact FOCE-I & True Laplace Outer Gradients vs Central FD (G8)
# ==============================================================================


@pytest.mark.parametrize("use_true_laplace", [False, True])
@pytest.mark.parametrize("reset_state", [False, True])
@pytest.mark.parametrize("jet_mode", ["analytic", "anchored_fd"])
def test_exact_focei_and_true_laplace_outer_gradients_iov_isolated_fixed_bi(
    use_true_laplace: bool,
    reset_state: bool,
    jet_mode: str,
):
    r"""Module 3 Part A (G8): Isolated custom-VJP outer gradient at fixed non-zero b_i vs central FD.

    Purpose:
    Isolates the outer marginal negative log-likelihood gradient w.r.t. outer parameters
    `(pop_coeffs, theta_WT, omega_IIV/IOV, sigma)` WITHOUT inner optimization (`estimate_b_i_bool=False`),
    testing the custom-VJP curvature penalties and re-attached 1st-order `padded_pred_y` likelihood
    gradients when `reuse_inner=False`.

    Mutations & Subtests:
    - 2 x 2 x 2 factorial over `use_true_laplace in [False (FOCE-I), True (Laplace)]`,
      `reset_state in [False (carryover), True (washout)]`, and `jet_mode in ["analytic", "anchored_fd"]`.
    - Overrides `loss_static_kwargs_["estimate_b_i_bool"] = False` with explicit non-zero fixed
      random effects `b_fixed` (preserving `0.0` in Subject 3's inactive occasion-2 kappa slot).
    - Asserts `grad_analytic` matches central FD (`eps=1e-6`) within `1e-6` (analytic / FOCE-I FD)
      or `1e-4` (True Laplace with 3rd-order `anchored_fd`).
    """
    df = _build_test_multi_occasion_df(with_occ_covs=True)
    model = _build_stage5_iov_model(
        true_laplace=use_true_laplace,
        reset_state_on_occasion=reset_state,
        compositional_jet_mode=jet_mode,
        compositional_fd_eps=1e-5,
        rtol=1e-10,
        atol=1e-12,
    )
    model.fit2(df, perform_fit=False, log_to_mlflow=False)
    x_eval = np.asarray(model.init_opt_params_jax_, dtype=np.float64)

    # Fixed non-zero b_i respecting inactive occasion padding on Subject 3 (occ 2 inactive)
    b_fixed = np.array(
        [
            [0.08, -0.05, 0.04, -0.03, 0.02],
            [-0.06, 0.07, -0.02, 0.05, -0.04],
            [0.03, 0.04, -0.03, 0.02, 0.0],
        ],
        dtype=np.float64,
    )

    loss_static = model.loss_static_kwargs_.copy()
    loss_static["estimate_b_i_bool"] = False
    loss_static["incoming_b_i"] = jnp.asarray(b_fixed, dtype=jnp.float64)
    fit_obj_and_grad, _ = create_jax_objective(
        unpacker_static_kwargs=model.unpacker_static_kwargs_.copy(),
        loss_static_kwargs=loss_static,
        jittable_loss=model.jax_loss,
        jit_returns=True,
        return_bundle_during_fit=True,
    )
    fn_obj, _, fn_obj_and_grad = fit_obj_and_grad

    _, grad_an = fn_obj_and_grad(x_eval)
    grad_analytic = np.asarray(grad_an, dtype=np.float64)
    assert np.all(np.isfinite(grad_analytic))

    eps = 1e-6
    grad_fd = np.zeros_like(grad_analytic)
    for i in range(len(x_eval)):
        x_p = x_eval.copy()
        x_p[i] += eps
        x_m = x_eval.copy()
        x_m[i] -= eps
        l_p, _ = fn_obj(x_p)
        l_m, _ = fn_obj(x_m)
        grad_fd[i] = (float(l_p) - float(l_m)) / (2.0 * eps)

    assert np.all(np.isfinite(grad_fd))
    tol = 1e-4 if (jet_mode == "anchored_fd" and use_true_laplace) else 1e-6
    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=tol, atol=tol)


@pytest.mark.parametrize("use_true_laplace", [False, True])
def test_exact_focei_and_true_laplace_outer_gradients_iov_end_to_end_ift(use_true_laplace: bool):
    r"""Module 3 Part B (G8): End-to-end IFT outer gradient (estimate_b_i=True) vs central FD at eps=2e-4 (see D2).

    Purpose:
    Verifies the full Implicit Function Theorem (IFT) total derivative `d L / d beta` combining
    direct outer derivatives with `d b_i* / d beta` through inner empirical Bayes optimization
    for both Exact FOCE-I and True Laplace on multi-occasion IOV + covariate data.

    Mutations & Subtests:
    - Parametrized across `use_true_laplace in [False, True]` under continuous dose carryover.
    - Evaluates at an offset `x_eval` where converged `b_i* != 0` exercises non-zero IFT terms.
    - Configures tight ODE (`rtol=1e-11, atol=1e-13`) and inner mode optimization (`gtol=1e-11`)
      and compares `grad_analytic` (all 8 entries non-zero) against central FD (`eps=2e-4`, matched to
      `(atol + rtol)^(1/3)` to avoid $1/\epsilon$ amplification of inner-solve/ODE residuals)
      within `rtol=1e-5, atol=5e-5`.
    """
    df = _build_test_multi_occasion_df(with_occ_covs=True)
    model = _build_stage5_iov_model(
        true_laplace=use_true_laplace,
        reset_state_on_occasion=False,
        compositional_jet_mode="analytic",
        rtol=1e-11,
        atol=1e-13,
        inner_gtol=1e-11,
    )
    model.fit2(df, perform_fit=False, log_to_mlflow=False)
    x0 = np.asarray(model.init_opt_params_jax_, dtype=np.float64)
    # Offset from the zero-residual generating point x0 so inner modes b_i* are non-zero and IFT terms active
    x_eval = x0 + np.array([0.08, -0.05, 0.04, 0.05, -0.05, 0.05, -0.05, 0.05], dtype=np.float64)

    _, grad_an = model._jax_obj_and_grad_(x_eval)
    grad_analytic = np.asarray(grad_an, dtype=np.float64)
    assert np.all(np.isfinite(grad_analytic))
    assert np.all(np.abs(grad_analytic) > 1e-3)

    # eps=2e-4 matches the ~2e-4 cubic-root ODE/solver floor while keeping O(eps^2) truncation ~1e-8
    eps = 2e-4
    grad_fd = np.zeros_like(grad_analytic)
    for i in range(len(x_eval)):
        x_p = x_eval.copy()
        x_p[i] += eps
        x_m = x_eval.copy()
        x_m[i] -= eps
        l_p, _ = model._jax_objective_function_(x_p)
        l_m, _ = model._jax_objective_function_(x_m)
        grad_fd[i] = (float(l_p) - float(l_m)) / (2.0 * eps)

    assert np.all(np.isfinite(grad_fd))
    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-5, atol=5e-5)


# ==============================================================================
# Test Module 4: Outer Hessians & Asymptotic Inference with IOV & Occasion Covariates (G9)
# ==============================================================================


def test_outer_hessians_and_asymptotic_ci_iov():
    r"""Module 4 (G9): Stage 2/3 outer Hessians vs FD reference, auto dispatch, and Stage 4 CIs with IOV.

    Purpose:
    End-to-end verification that Stage 2 analytic outer Hessians, Stage 3 hybrid FD Hessians,
    dispatcher logic, and Stage 4 asymptotic inference all work coherently on a multi-occasion
    IOV + occasion-varying covariate model (`P = 8` outer parameters).

    Mutations & Subtests:
    - Subtests 1–4 use the compact `N = 3` derivative-parity fixture (`_build_test_multi_occasion_df`)
      at offset `x_eval != x0` with converged inner EBE modes `b_i*(x_eval) != 0`:
      - Subtest 1: Analytic 3rd-order outer Hessian (`analytic_3rd`) shape and `< 1e-10` symmetry.
      - Subtest 2: Ground-truth central-FD Hessian (`H_fd`, `eps_fd=1e-4`) of `model._jax_obj_and_grad_`
        along converged `b_i*(beta)`, asymmetry `< 2e-4`, and `H_analytic` parity (`rtol=1e-4, atol=2e-4`).
      - Subtest 3: Hybrid Method A (`hybrid_ode_fd`) and Method B (`hybrid_tangent_fd`) evaluated at
        `(x_eval, b_i_star)` symmetry (`< 1e-10`) and parity vs `H_analytic` within `rtol=1e-4, atol=1e-4`.
      - Subtest 4: Verifies `resolve_outer_hessian_method("auto", ...)` selects `"analytic_3rd"` when
        within threshold (`max_n_tilde_p=5, n_phi=14 <= 20`) and switches to `"hybrid_ode_fd"` under
        `is_comp_iov` when threshold is exceeded (`n_tilde_p_threshold=1`).
    - Subtest 5 fits a separate interior noisy `N = 12 > P = 8` cohort (`_build_test_interior_iov_df`)
      to its MLE via `fit2()` so Observed Fisher curvature `R_beta` is strictly positive definite
      (`eigvals(R) > 0`), and checks all 8 rows of `summary_df` (`iov`, `wt`), finite positive
      natural SEs, and strict CI bracketing (`lo < est_natural < hi`) for both Wald and
      transformed intervals under `R^-1` and sandwich.
    """
    df = _build_test_multi_occasion_df(with_occ_covs=True)
    model = _build_stage5_iov_model(
        true_laplace=False,
        reset_state_on_occasion=False,
        compositional_jet_mode="analytic",
        rtol=1e-11,
        atol=1e-13,
        inner_gtol=1e-11,
    )
    model.fit2(df, perform_fit=False, log_to_mlflow=False)
    x0 = np.asarray(model.init_opt_params_jax_, dtype=np.float64)
    # Evaluate at a non-degenerate offset point so converged inner modes b_i* != 0 exercise full IFT Hessian terms
    x_eval = x0 + np.array([0.08, -0.05, 0.04, 0.05, -0.05, 0.05, -0.05, 0.05], dtype=np.float64)

    # 1. Analytic 3rd-order outer Hessian evaluated at converged EBE modes b_i*(x_eval)
    bundle_an = model.compute_outer_hessian(
        params=x_eval,
        estimate_b_i=True,
        hessian_method="analytic_3rd",
        return_bundle=True,
    )
    b_i_star = bundle_an["b_i"]
    H_analytic = np.asarray(bundle_an["H_beta"], dtype=np.float64)
    assert H_analytic.shape == (len(x_eval), len(x_eval))
    assert np.all(np.isfinite(H_analytic))
    assert np.max(np.abs(H_analytic - H_analytic.T)) < 1e-10

    # 2. Ground-truth central-FD outer Hessian from IFT gradient model._jax_obj_and_grad_ (eps_fd=1e-4)
    eps_fd = 1e-4
    H_fd = np.zeros((len(x_eval), len(x_eval)), dtype=np.float64)
    for j in range(len(x_eval)):
        x_p = x_eval.copy()
        x_p[j] += eps_fd
        x_m = x_eval.copy()
        x_m[j] -= eps_fd
        _, g_p = model._jax_obj_and_grad_(x_p)
        _, g_m = model._jax_obj_and_grad_(x_m)
        H_fd[:, j] = (np.asarray(g_p, dtype=np.float64) - np.asarray(g_m, dtype=np.float64)) / (
            2.0 * eps_fd
        )
    H_fd_sym = 0.5 * (H_fd + H_fd.T)
    assert np.max(np.abs(H_fd - H_fd.T)) < 2e-4

    # 3. Hybrid Method A ("hybrid_ode_fd") & Method B ("hybrid_tangent_fd") at converged b_i_star.
    # fd_eps=3e-4 clears the ODE-to-FD coupling floor (atol + rtol)^(1/3) ~= 2.16e-4 at rtol=1e-11,
    # silencing the WP-1C coupling warning while keeping O(eps^2) truncation error well below 1e-4.
    hybrid_fd_eps = 3e-4
    H_method_a = np.asarray(
        model.compute_outer_hessian(
            params=x_eval, b_i=b_i_star, hessian_method="hybrid_ode_fd", fd_eps=hybrid_fd_eps
        ),
        dtype=np.float64,
    )
    H_method_b = np.asarray(
        model.compute_outer_hessian(
            params=x_eval, b_i=b_i_star, hessian_method="hybrid_tangent_fd", fd_eps=hybrid_fd_eps
        ),
        dtype=np.float64,
    )
    assert np.all(np.isfinite(H_method_a))
    assert np.all(np.isfinite(H_method_b))
    assert np.max(np.abs(H_method_a - H_method_a.T)) < 1e-10
    assert np.max(np.abs(H_method_b - H_method_b.T)) < 1e-10

    np.testing.assert_allclose(H_analytic, H_fd_sym, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(H_analytic, H_method_a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(H_analytic, H_method_b, rtol=1e-4, atol=1e-4)

    # 4. Verify resolve_outer_hessian_method auto-dispatch under is_comp_iov
    resolved_small, max_n_tp = resolve_outer_hessian_method("auto", model.loss_static_kwargs_)
    assert max_n_tp == 5
    assert resolved_small == "analytic_3rd"

    resolved_large, _ = resolve_outer_hessian_method(
        "auto", model.loss_static_kwargs_, n_tilde_p_threshold=1
    )
    assert resolved_large == "hybrid_ode_fd"

    # 5. Stage 4 asymptotic standard errors and CI bracketing on a converged interior N = 12 cohort
    df_ci = _build_test_interior_iov_df(n_subjects=12)
    model_ci = _build_stage5_iov_model(
        true_laplace=False,
        reset_state_on_occasion=False,
        compositional_jet_mode="analytic",
        rtol=1e-9,
        atol=1e-11,
        inner_gtol=1e-9,
    )
    model_ci.outer_optimizer_config = OuterOptimizerConfig(
        method="scipy-trust-constr",
        gtol=1e-2,
        xtol=1e-3,
        maxiter=40,
    )
    model_ci.fit2(df_ci, log_to_mlflow=False, post_fit=False)
    assert model_ci.fit_result_.success

    ci_res = model_ci.compute_asymptotic_ci(hessian_method="hybrid_ode_fd", fd_eps=1.5e-3)
    assert ci_res is not None
    assert "summary_df" in ci_res
    assert np.all(np.linalg.eigvalsh(ci_res["r_matrix"]) > 0.0)
    summary_df = ci_res["summary_df"]
    assert len(summary_df) == 8

    param_names = [str(p).lower() for p in summary_df.index]
    assert any("iov" in p for p in param_names)
    assert any("wt" in p for p in param_names)
    assert np.all(np.isfinite(ci_res["std_errors_natural"]))
    assert np.all(ci_res["std_errors_natural"] > 0)

    est = summary_df["est_natural"].to_numpy(dtype=np.float64)
    for prefix in ("wald", "transformed"):
        for suffix in ("_r", "_sandwich"):
            lo = summary_df[f"{prefix}_lower_ci95{suffix}"].to_numpy(dtype=np.float64)
            hi = summary_df[f"{prefix}_upper_ci95{suffix}"].to_numpy(dtype=np.float64)
            assert np.all(np.isfinite(lo))
            assert np.all(np.isfinite(hi))
            assert np.all(lo < est)
            assert np.all(est < hi)

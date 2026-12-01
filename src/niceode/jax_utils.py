from copy import deepcopy
from functools import partial
import math
import sys
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict, Union

from jaxtyping import Array, Bool, Float, Int, PyTree
import jax
import jax.numpy as jnp
import jaxopt
import numpy as np
import optax
import optimistix as optx
from optimistix import minimise as optx_minimize
from .compositional_jet_solver import solve_compositional_3rdorder_ivp_worker


def _safe_spd_solve_and_logdet(
    A: Float[Array, "n n"],
    rhs: Optional[Float[Array, "..."]] = None,
    eps_eig: float = 1e-6,
) -> Tuple[Float[Array, "..."], Float[Array, ""], Bool[Array, ""]]:
    r"""Jacobi-equilibrated Cholesky solve/inversion with JIT-safe conditional `eigh` fallback.

    Symmetrizes and sanitizes `A`, applies two-sided diagonal equilibration
    $D = \operatorname{diag}(\sqrt{\max(|A_{kk}|, 10^{-12})})$, attempts `cho_factor`/`cho_solve`,
    and falls back via `jax.lax.cond` to sanitized `jnp.linalg.eigh` with eigenvalue floor
    `eps_eig` if Cholesky produces non-finite entries or non-positive pivots.

    Returns
    -------
    Tuple[Array, Array, Array]
        - `sol`: $A^{-1}\text{rhs}$ (or $A^{-1}$ if `rhs is None`).
        - `logdet`: $\ln |\det(A)|$ using exact Cholesky diagonal when SPD, else $\sum \ln \max(\lambda_k, \epsilon_{\text{eig}})$.
        - `used_fallback`: Boolean scalar True when `eigh` fallback was triggered.
    """
    n = int(A.shape[0])
    dtype = A.dtype
    if n == 0:
        out = jnp.zeros((0, 0), dtype=dtype) if rhs is None else rhs
        return out, jnp.asarray(0.0, dtype=dtype), jnp.asarray(False)

    finite_in = jnp.all(jnp.isfinite(A))
    A_clean = jnp.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)
    A_sym = 0.5 * (A_clean + A_clean.T)

    d = jnp.sqrt(jnp.maximum(jnp.abs(jnp.diag(A_sym)), 1e-12))
    inv_d = 1.0 / d
    A_eq = (inv_d[:, None] * A_sym) * inv_d[None, :]
    A_eq = 0.5 * (A_eq + A_eq.T)

    L_eq, lower = jax.scipy.linalg.cho_factor(A_eq, lower=True)
    diag_L = jnp.diag(L_eq)
    spd_ok = finite_in & jnp.all(jnp.isfinite(L_eq)) & jnp.all(diag_L > 1e-15)

    def _chol_branch(_):
        logdet = 2.0 * jnp.sum(jnp.log(d)) + 2.0 * jnp.sum(jnp.log(jnp.maximum(diag_L, 1e-300)))
        if rhs is None:
            inv_eq = jax.scipy.linalg.cho_solve((L_eq, lower), jnp.eye(n, dtype=dtype))
            sol = (inv_d[:, None] * inv_eq) * inv_d[None, :]
            sol = 0.5 * (sol + sol.T)
        elif rhs.ndim == 1:
            sol_eq = jax.scipy.linalg.cho_solve((L_eq, lower), inv_d * rhs)
            sol = inv_d * sol_eq
        else:
            sol_eq = jax.scipy.linalg.cho_solve((L_eq, lower), inv_d[:, None] * rhs)
            sol = inv_d[:, None] * sol_eq
        return sol, logdet, jnp.asarray(False)

    def _eigh_branch(_):
        w, V = jnp.linalg.eigh(A_sym)
        w_safe = jnp.maximum(w, eps_eig)
        logdet = jnp.sum(jnp.log(w_safe))
        if rhs is None:
            sol = (V / w_safe) @ V.T
            sol = 0.5 * (sol + sol.T)
        elif rhs.ndim == 1:
            sol = V @ ((V.T @ rhs) / w_safe)
        else:
            sol = (V / w_safe) @ (V.T @ rhs)
        return sol, logdet, jnp.asarray(True)

    return jax.lax.cond(spd_ok, _chol_branch, _eigh_branch, operand=None)


def _safe_spd_inv(A: Float[Array, "n n"], eps_eig: float = 1e-6) -> Float[Array, "n n"]:
    """Invert a symmetric positive-definite (or near-singular) matrix via `_safe_spd_solve_and_logdet`."""
    inv_a, _, _ = _safe_spd_solve_and_logdet(A, rhs=None, eps_eig=eps_eig)
    return inv_a


def _safe_spd_solve(
    A: Float[Array, "n n"],
    rhs: Float[Array, "..."],
    eps_eig: float = 1e-6,
) -> Float[Array, "..."]:
    """Solve `A x = rhs` via Jacobi-equilibrated Cholesky with conditional `eigh` fallback."""
    sol, _, _ = _safe_spd_solve_and_logdet(A, rhs=rhs, eps_eig=eps_eig)
    return sol


def _safe_spd_logdet(A: Float[Array, "n n"], eps_eig: float = 1e-6) -> Float[Array, ""]:
    """Compute $\\ln |A|$ via Jacobi-equilibrated Cholesky with conditional `eigh` fallback."""
    _, logdet, _ = _safe_spd_solve_and_logdet(A, rhs=None, eps_eig=eps_eig)
    return logdet


def _raw_cho_inv_or_safe(A: Float[Array, "n n"], eps_eig: float = 1e-6) -> Float[Array, "n n"]:
    """Attempt raw Cholesky inversion first for exact ULP parity, falling back to `_safe_spd_inv` if non-finite."""
    n = int(A.shape[0])
    L_a, _ = jax.scipy.linalg.cho_factor(A, lower=True)
    inv_raw = jax.scipy.linalg.cho_solve((L_a, True), jnp.eye(n, dtype=A.dtype))
    return jax.lax.cond(
        jnp.all(jnp.isfinite(inv_raw)),
        lambda x: x,
        lambda _: _safe_spd_inv(A, eps_eig=eps_eig),
        inv_raw,
    )


def _raw_inv_or_safe(A: Float[Array, "n n"], eps_eig: float = 1e-6) -> Float[Array, "n n"]:
    """Attempt direct `jnp.linalg.inv` first for exact ULP parity, falling back to `_safe_spd_inv` if non-finite."""
    inv_raw = jnp.linalg.inv(A)
    return jax.lax.cond(
        jnp.all(jnp.isfinite(inv_raw)),
        lambda x: x,
        lambda _: _safe_spd_inv(A, eps_eig=eps_eig),
        inv_raw,
    )


def _true_laplace_softplus_floor(
    evals: Float[Array, "n"],
    eps_eig: float = 1e-6,
    tau: Optional[float] = None,
) -> Tuple[Float[Array, "n"], Float[Array, "n"]]:
    r"""Strictly lower-bounded $C^\infty$ monotone softplus floor $\tilde{\lambda}(\lambda) > \epsilon_{\text{eig}}$."""
    tau_val = float(eps_eig if tau is None else tau)
    scaled = (evals - eps_eig) / tau_val
    floored = eps_eig + tau_val * jax.nn.softplus(scaled)
    deriv = jax.nn.sigmoid(scaled)
    return floored, deriv


def _eval_method_a_3rdorder_fd_blocks(
    solver_2nd: Callable,
    t0: Any,
    c: Float[Array, "..."],
    d: Any,
    n_theta_i: int,
    n_b: int,
    iiv_idx: Any,
    I_p: Float[Array, "n_theta n_theta"],
    fd_eps: float,
    fd_param_scale: Literal["log", "true"],
    target_shape_y: int,
    *,
    nxt_idx: Any = None,
    occ_act: Any = None,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Shared Method A central-FD 3rd-order sensitivity jet extractor across log and true parameter scales."""
    if nxt_idx is not None:
        _, padded_pred_y, _, J_conc, H_conc = solver_2nd(t0, c, d, nxt_idx, occ_act)
        def _solve_pert(c_pert):
            return solver_2nd(t0, c_pert, d, nxt_idx, occ_act)[4]["H_conc_wrt_theta"]
    else:
        _, padded_pred_y, _, J_conc, H_conc = solver_2nd(t0, c, d)
        def _solve_pert(c_pert):
            return solver_2nd(t0, c_pert, d)[4]["H_conc_wrt_theta"]

    if fd_param_scale == "log":
        if c.ndim == 1:
            c_plus = c * jnp.exp(fd_eps * I_p)
            c_minus = c * jnp.exp(-fd_eps * I_p)
        else:
            c_plus = jnp.swapaxes(c[:, None, :] * jnp.exp(fd_eps * I_p[None, :, :]), 0, 1)
            c_minus = jnp.swapaxes(c[:, None, :] * jnp.exp(-fd_eps * I_p[None, :, :]), 0, 1)
        c_all = jnp.concatenate([c_plus, c_minus], axis=0)
        step_denom = 2.0 * fd_eps
    else:
        base_theta = c if c.ndim == 1 else c[0]
        h_w = fd_eps * jnp.maximum(jnp.abs(base_theta), 1e-12)
        if c.ndim == 1:
            c_plus = jnp.maximum(c + h_w * I_p, 1e-12)
            c_minus = jnp.maximum(c - h_w * I_p, 1e-12)
            realized_span = jnp.maximum(jnp.diag(c_plus - c_minus), 1e-30)
        else:
            shift = (h_w[:, None] * I_p)[:, None, :]
            c_plus = jnp.maximum(c[None, :, :] + shift, 1e-12)
            c_minus = jnp.maximum(c[None, :, :] - shift, 1e-12)
            realized_span = jnp.maximum(jnp.diag(c_plus[:, 0, :] - c_minus[:, 0, :]), 1e-30)
        c_all = jnp.concatenate([c_plus, c_minus], axis=0)

    all_H = jax.vmap(_solve_pert)(c_all)
    diff_H = all_H[:n_theta_i] - all_H[n_theta_i:]
    diff_H_t = jnp.transpose(diff_H, (1, 2, 3, 0))

    if fd_param_scale == "log":
        T_zzz_raw = diff_H_t / step_denom
    else:
        factors = base_theta / realized_span
        T_zzz_raw = diff_H_t * factors[None, None, None, :]

    T_zzz = (T_zzz_raw + jnp.swapaxes(T_zzz_raw, -2, -1) + jnp.swapaxes(T_zzz_raw, -3, -1)) / 3.0
    if n_b > 0:
        T_eta = T_zzz[:, iiv_idx[:, None, None], iiv_idx[None, :, None], iiv_idx[None, None, :]]
        T_eta_eta_theta = T_zzz[:, iiv_idx[:, None], iiv_idx[None, :], :]
        T_eta_theta_theta = T_zzz[:, iiv_idx, :, :]
    else:
        T_eta = jnp.zeros((target_shape_y, 0, 0, 0), dtype=T_zzz.dtype)
        T_eta_eta_theta = jnp.zeros((target_shape_y, 0, 0, n_theta_i), dtype=T_zzz.dtype)
        T_eta_theta_theta = jnp.zeros((target_shape_y, 0, n_theta_i, n_theta_i), dtype=T_zzz.dtype)

    T_conc = {
        "T_conc_wrt_eta": T_eta,
        "T_conc_wrt_eta_eta_theta": T_eta_eta_theta,
        "T_conc_wrt_eta_theta_theta": T_eta_theta_theta,
        "T_conc_wrt_theta": T_zzz,
    }
    return padded_pred_y, J_conc, H_conc, T_conc


class DynamicLossKwargs(TypedDict, total=False):
    r"""Dynamic parameter tensors unpacked from the optimizer parameter vector.

    Attributes:
        pop_coeff: Population fixed-effect log-scale parameters.
        sigma2_add: Additive residual error variances per ODE task.
        sigma_prop: Proportional residual error coefficients per ODE task.
        omega2: Covariance matrix of random effects.
        theta: Covariate fixed-effect parameter vector.
        raw_incoming_optimizer_vals: Original optimizer parameter vector.
    """
    pop_coeff: Float[Array, "n_pop_coeffs"]
    sigma2_add: Union[Float[Array, "n_odes"], Tuple[Float[Array, "..."], ...]]
    sigma_prop: Union[Float[Array, "n_odes"], Tuple[Float[Array, "..."], ...]]
    omega2: Float[Array, "n_etas n_etas"]
    omega_iov: Optional[Float[Array, "..."]]
    theta: Float[Array, "theta_total_len"]
    theta_unique: Optional[Float[Array, "n_thetas"]]
    raw_incoming_optimizer_vals: Optional[Float[Array, "n_opt_params"]]


UnpackedParams = DynamicLossKwargs


class UnpackerStaticKwargs(TypedDict, total=False):
    r"""Static configuration and index arrays for JAX parameter unpacking.

    Attributes:
        theta_total_len: Total number of fixed covariate effect parameters.
        params_idx: ParamsIdx struct mapping parameter vector slices.
        total_n_params: Total unconstrained parameter count.
        omega_diag_size: Dimension of the random-effect covariance matrix diagonal.
        theta_update_to_indices: Target index slice in full theta vector.
        theta_update_from_indices: Source index slice from incoming theta vector.
        fixed_params: Values of user-fixed parameters held constant during optimization.
        opt_params_combined_params_idx: Mapping indices from optimized slice to full parameter vector.
        fixed_params_combined_params_idx: Mapping indices from fixed slice to full parameter vector.
        init_params_for_scaling: Baseline parameter vector used for uncentering optimizer proposals.
        omega_lower_chol_idx: Row and column indices for lower Cholesky decomposition of Omega.
        use_full_omega: Whether off-diagonal covariance terms in Omega are estimated.
        optimize_sigma_on_log_scale: Whether residual error terms are optimized on the log scale.
        optimize_omega_on_log_scale: Whether random effect variances are optimized on the log scale.
        sigma2_add_extreme_lower_clip: Minimum numerical floor for additive error variance.
        sigma2_add_extreme_upper_clip: Maximum numerical ceiling for additive error variance.
        sigma_prop_extreme_lower_clip: Minimum numerical floor for proportional error standard deviation.
        sigma_prop_extreme_upper_clip: Maximum numerical ceiling for proportional error standard deviation.
        padded_y_len: Observation timepoint counts per ODE compartment.
        omega2_extreme_lower_clip: Minimum numerical floor for random effect variance.
        omega2_extreme_upper_clip: Maximum numerical ceiling for random effect variance.
        scaling_factor: Global parameter scaling factor.
        use_additive_sigma: Whether additive residual error variance is active.
        use_proportional_sigma: Whether proportional residual error variance is active.
    """
    theta_total_len: int
    params_idx: Any
    total_n_params: int
    omega_diag_size: int
    theta_update_to_indices: Int[Array, "n_updated_thetas"]
    theta_update_from_indices: Int[Array, "n_updated_thetas"]
    fixed_params: Optional[Float[Array, "n_fixed_params"]]
    opt_params_combined_params_idx: Optional[Int[Array, "n_opt_params"]]
    fixed_params_combined_params_idx: Optional[Int[Array, "n_fixed_params"]]
    init_params_for_scaling: Optional[Float[Array, "total_n_params"]]
    omega_lower_chol_idx: Optional[Tuple[Sequence[int], Sequence[int]]]
    use_full_omega: bool
    optimize_sigma_on_log_scale: bool
    optimize_omega_on_log_scale: bool
    sigma2_add_extreme_lower_clip: float
    sigma2_add_extreme_upper_clip: float
    sigma_prop_extreme_lower_clip: float
    sigma_prop_extreme_upper_clip: float
    padded_y_len: Sequence[int]
    omega2_extreme_lower_clip: float
    omega_chol_diag_extreme_lower_clip: Optional[float]
    omega2_extreme_upper_clip: float
    scaling_factor: float
    use_additive_sigma: bool
    use_proportional_sigma: bool
    n_ode: Optional[int]
    sigma_add_ode_indices: Optional[Int[Array, "n_add_odes"]]
    sigma_prop_ode_indices: Optional[Int[Array, "n_prop_odes"]]
    sigma_add_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]]
    sigma_prop_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]]
    n_occ: Optional[int]


class LossStaticKwargs(TypedDict, total=False):
    r"""Static dataset tensors, Diffrax solvers, and tolerances for objective evaluation.

    Attributes:
        theta_data: Assembled covariate design tensor per ODE compartment.
        pop_coeff_for_J_idx: Indices of population coefficients that receive random effects.
        padded_y: Batched observed dependent variable arrays padded along the time dimension.
        subject_idx: Integer array of global subject indices.
        use_jax_debug_print: Whether JAX runtime debug printing is enabled.
        subject_for_log_idx: Target subject index for verbose debug logging.
        time_mask_y: Boolean observation mask indicating valid sampling times per subject.
        time_mask_J: Boolean mask for sensitivity Jacobian evaluations.
        unpadded_y_len: Total unpadded observation count.
        ode_t0_vals: Initial compartment conditions at t0 across subjects.
        dose_mass: Dosing mass inputs across compartments.
        n_ode: Total number of ODE compartments.
        subject_ode_active_status: Boolean array tracking active ODE systems per subject.
        compiled_augdyn_ivp_solver_arr: Vmapped augmented dynamics Diffrax ODE solvers.
        compiled_augdyn_ivp_solver_novmap_arr: Single-subject augmented dynamics ODE solvers.
        compiled_2ndorder_augdyn_ivp_solver_novmap_arr: Single-subject 2nd-order augmented dynamics solvers.
        compositional_solver_configs: Explicit per-ODE compositional ODE callables and solver settings (Stage 5 G4).
        compiled_ivp_solver_arr: Vmapped state-only Diffrax ODE solvers.
        compiled_ivp_solver_novmap_arr: Single-subject state-only Diffrax ODE solvers.
        use_surrogate_neg2ll: Whether constant ln(2pi) normalization terms are omitted.
        use_full_omega: Whether full covariance matrix Omega is estimated.
        optimizer_inner_tol: Inner EBE optimizer convergence tolerance.
        inner_optimizer_maxiter: Maximum iteration limit for inner EBE optimizer.
        log_ode_coeff_extreme_upper_clip_outer: Upper clipping boundary for outer log-scale parameters.
        log_ode_coeff_extreme_lower_clip_outer: Lower clipping boundary for outer log-scale parameters.
        log_ode_coeff_extreme_upper_clip_inner: Upper clipping boundary for inner log-scale parameters.
        log_ode_coeff_extreme_lower_clip_inner: Lower clipping boundary for inner log-scale parameters.
        eta_for_log_scale_coeff_upper_clip: Upper clipping bound for random effects b_i.
        eta_for_log_scale_coeff_lower_clip: Lower clipping bound for random effects b_i.
        use_additive_sigma: Whether additive residual error variance is active.
        use_proportional_sigma: Whether proportional residual error variance is active.
        objective_regularization_func: Regularization callable for penalty evaluation.
        ode_coeffs_idx_map: Parameter index mapping dictionary.
        pop_coeff_unpack_map: Optional population parameter unpack mapping.
        omega_unpack_map: Optional Omega covariance matrix unpack mapping.
        sigma_add_unpack_map: Optional additive error unpack mapping.
        sigma_prop_unpack_map: Optional proportional error unpack mapping.
        theta_unpack_map: Optional fixed-effect covariate unpack mapping.
        estimate_b_i_bool: Whether inner optimization of b_i should be executed.
        incoming_b_i: Pre-computed or cached random effects matrix when estimate_b_i_bool is False.
    """
    theta_data: Float[Array, "..."]
    pop_coeff_for_J_idx: Int[Array, "n_etas"]
    pop_coeff_w_iov_bi_idx: Optional[Int[Array, "..."]]
    padded_y: List[Float[Array, "n_subjects n_timepoints"]]
    subject_idx: Int[Array, "n_subjects"]
    use_jax_debug_print: bool
    subject_for_log_idx: Optional[Int[Array, "1"]]
    time_mask_y: List[Bool[Array, "n_subjects n_timepoints"]]
    time_mask_J: List[Bool[Array, "n_subjects n_timepoints n_etas"]]
    unpadded_y_len: Any
    ode_t0_vals: List[Float[Array, "..."]]
    dose_mass: List[Float[Array, "..."]]
    n_ode: int
    subject_ode_active_status: Bool[Array, "n_subjects n_odes"]
    next_occ_teval_idx: Optional[List[Int[Array, "..."]]]
    subject_occ_active_status_per_ode: Optional[List[Bool[Array, "..."]]]
    obs_error_group_idx_add_arr: Optional[List[Int[Array, "n_subjects n_timepoints"]]]
    obs_error_group_idx_prop_arr: Optional[List[Int[Array, "n_subjects n_timepoints"]]]
    n_error_groups_add: Optional[Tuple[int, ...]]
    n_error_groups_prop: Optional[Tuple[int, ...]]
    sigma_add_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]]
    sigma_prop_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]]
    n_occ: Optional[int]

    compiled_augdyn_ivp_solver_arr: List[Callable]
    compiled_augdyn_ivp_solver_novmap_arr: List[Callable]
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr: Optional[List[Callable]]
    compiled_ivp_solver_arr: List[Callable]
    compiled_ivp_solver_novmap_arr: List[Callable]

    use_surrogate_neg2ll: bool
    use_full_omega: bool
    optimizer_inner_tol: Optional[float]
    optimizer_inner_rtol: Optional[float]
    optimizer_inner_atol: Optional[float]
    inner_optimizer_maxiter: Optional[int]
    log_ode_coeff_extreme_upper_clip_outer: float
    log_ode_coeff_extreme_lower_clip_outer: float
    log_ode_coeff_extreme_upper_clip_inner: float
    log_ode_coeff_extreme_lower_clip_inner: float
    eta_for_log_scale_coeff_upper_clip: float
    eta_for_log_scale_coeff_lower_clip: float
    use_additive_sigma: bool
    use_proportional_sigma: bool

    objective_regularization_func: Callable
    ode_coeffs_idx_map: Any
    pop_coeff_unpack_map: Optional[Dict[str, Any]]
    omega_unpack_map: Optional[Dict[str, Any]]
    sigma_add_unpack_map: Optional[Dict[str, Any]]
    sigma_prop_unpack_map: Optional[Dict[str, Any]]
    theta_unpack_map: Optional[Dict[str, Any]]

    estimate_b_i_bool: bool
    incoming_b_i: Optional[Float[Array, "n_subjects n_etas"]]
    reuse_inner_sensitivities: bool
    reuse_omega_inversion: bool

    propagate_sigma2_arr: Optional[Tuple[Callable, ...]]
    dR_df_arr: Optional[Tuple[Callable, ...]]
    dR_dsigma2_add_arr: Optional[Tuple[Callable, ...]]
    dR_dsigma_prop_arr: Optional[Tuple[Callable, ...]]
    publication_mode: bool = False
    d2R_df2_arr: Optional[Tuple[Callable, ...]] = None
    d2R_df_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None
    d2R_df_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None
    compiled_3rdorder_augdyn_ivp_solver_novmap_arr: Optional[List[Callable]] = None
    true_laplace: bool = False
    d3R_df3_arr: Optional[Tuple[Callable, ...]] = None
    d3R_df2_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None
    d3R_df2_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None
    d3R_df_dsigma_prop2_arr: Optional[Tuple[Callable, ...]] = None
    d2R_dsigma_prop2_arr: Optional[Tuple[Callable, ...]] = None
    compositional_solver_configs: Optional[List[Dict[str, Any]]] = None


class ObjectiveArgs(TypedDict, total=False):
    r"""Optional dynamic keyword overrides passed to objective functions."""
    unpacker_kwargs: UnpackerStaticKwargs
    loss_kwargs: LossStaticKwargs


def _apply_bounds(
    x: Float[Array, "..."],
    low: Union[Float[Array, "..."], float],
    high: Union[Float[Array, "..."], float],
    bound_mode: str = "clip",
    bound_tau: float = 1.0,
    deadzone_frac: float = 0.8,
) -> Float[Array, "..."]:
    r"""Bound `x` to `[low, high]` via hard `jnp.clip` or $C^2$ flat-interior `tanh` clamp.

    In `bound_mode="tanh"`, the central `deadzone_frac` of `[low, high]` is exact identity
    ($f(x) = x$, $f'(x) = 1$, $f''(x) = 0$ — zero IFT/Hessian distortion), transitioning
    $C^2$-smoothly via `tanh` in the outer safety buffer near `low`/`high`.
    """
    if bound_mode == "tanh":
        mid = 0.5 * (high + low)
        half = 0.5 * (high - low)
        inner_half = half * deadzone_frac
        margin = half * (1.0 - deadzone_frac)
        safe_margin = jnp.maximum(margin, 1e-12)
        u = x - mid
        hi_excess = jnp.maximum(u - inner_half, 0.0)
        lo_excess = jnp.maximum(-inner_half - u, 0.0)
        u_hi = inner_half + margin * jnp.tanh(hi_excess / (safe_margin * bound_tau))
        u_lo = -inner_half - margin * jnp.tanh(lo_excess / (safe_margin * bound_tau))
        u_bounded = jnp.where(u > inner_half, u_hi, jnp.where(u < -inner_half, u_lo, u))
        return mid + u_bounded
    return jnp.clip(x, low, high)


def _jittable_param_unpack(
    opt_params: Float[Array, "n_opt_params"],
    theta_update_to_indices: Int[Array, "n_updated_thetas"],
    theta_update_from_indices: Int[Array, "n_updated_thetas"],
    theta_total_len: int,
    params_idx: Any,
    optimize_sigma_on_log_scale: bool,
    optimize_omega_on_log_scale: bool,
    sigma2_add_extreme_lower_clip: float,
    sigma2_add_extreme_upper_clip: float,
    sigma_prop_extreme_lower_clip: float,
    sigma_prop_extreme_upper_clip: float,
    padded_y_len: Sequence[int],
    omega2_extreme_lower_clip: float,
    omega2_extreme_upper_clip: float,
    use_additive_sigma: bool,
    use_proportional_sigma: bool,
    fixed_params: Optional[Float[Array, "n_fixed_params"]] = None,
    opt_params_combined_params_idx: Optional[Int[Array, "n_opt_params"]] = None,
    fixed_params_combined_params_idx: Optional[Int[Array, "n_fixed_params"]] = None,
    total_n_params: Optional[int] = None,
    init_params_for_scaling: Optional[Float[Array, "total_n_params"]] = None,
    use_full_omega: Optional[bool] = None,
    omega_lower_chol_idx: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    omega_diag_size: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    n_ode: Optional[int] = None,
    sigma_add_ode_indices: Optional[Int[Array, "n_add_odes"]] = None,
    sigma_prop_ode_indices: Optional[Int[Array, "n_prop_odes"]] = None,
    sigma_add_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    sigma_prop_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    n_occ: Optional[int] = 1,
    omega_chol_diag_extreme_lower_clip: Optional[float] = None,
    bound_mode: str = "clip",
    bound_tau: float = 1.0,
) -> DynamicLossKwargs:
    r"""Unpack flat optimizer parameter vector into structured JAX NLME parameter components.

    Reconstructs the full parameter vector from optimized and fixed slices, undoes centering/scaling,
    and partitions the components into:
    - Population structural parameters (`pop_coeff`)
    - Additive residual error variances (`sigma2_add`)
    - Proportional residual error standard deviations (`sigma_prop`)
    - Random effect covariance matrix $\Omega$ (`omega2`) assembled from lower Cholesky factors ($L L^T$)
    - Covariate fixed effect parameters (`theta`) mapped to global feature tensor dimensions.

    Parameters
    ----------
    opt_params : Float[Array, "n_opt_params"]
        Array of currently active optimization variables.
    theta_update_to_indices : Int[Array, "n_updated_thetas"]
        Target feature tensor indices for active covariate coefficients.
    theta_update_from_indices : Int[Array, "n_updated_thetas"]
        Source indices within the optimized theta parameter block.
    theta_total_len : int
        Total length of the expanded covariate coefficient vector.
    params_idx : ParamsIdx
        PyTree struct recording start/end bounds for parameter blocks.
    optimize_sigma_on_log_scale : bool
        Whether residual error sigmas are optimized on log scale.
    optimize_omega_on_log_scale : bool
        Whether random effect variances are optimized on log scale.
    sigma2_add_extreme_lower_clip : float
        Lower clipping threshold for additive residual variance.
    sigma2_add_extreme_upper_clip : float
        Upper clipping threshold for additive residual variance.
    sigma_prop_extreme_lower_clip : float
        Lower clipping threshold for proportional residual standard deviation.
    sigma_prop_extreme_upper_clip : float
        Upper clipping threshold for proportional residual standard deviation.
    padded_y_len : Sequence[int]
        Number of timepoints per ODE task.
    omega2_extreme_lower_clip : float
        Lower clipping threshold for random effect variance.
    omega2_extreme_upper_clip : float
        Upper clipping threshold for random effect variance.
    use_additive_sigma : bool
        Whether additive residual error is estimated.
    use_proportional_sigma : bool
        Whether proportional residual error is estimated.
    fixed_params : Optional[Float[Array, "n_fixed_params"]], default=None
        Constant values for parameters held fixed.
    opt_params_combined_params_idx : Optional[Int[Array, "n_opt_params"]], default=None
        Vector indices corresponding to active optimized parameters.
    fixed_params_combined_params_idx : Optional[Int[Array, "n_fixed_params"]], default=None
        Vector indices corresponding to fixed constant parameters.
    total_n_params : Optional[int], default=None
        Total length of the complete concatenated parameter vector.
    init_params_for_scaling : Optional[Float[Array, "total_n_params"]], default=None
        Initial values used for parameter centering/scaling.
    use_full_omega : Optional[bool], default=None
        Whether full Cholesky covariance matrix ($L L^T$) is estimated.
    omega_lower_chol_idx : Optional[Tuple[Sequence[int], Sequence[int]]], default=None
        `row, col` index coordinates of lower-triangular Cholesky elements.
    omega_diag_size : Optional[int], default=None
        Dimensionality of the random effects vector $\eta$.
    scaling_factor : Optional[float], default=None
        Multiplier for unscaling normalized parameters.

    Returns
    -------
    DynamicLossKwargs
        Dictionary of dynamic parameters ready for ODE evaluation and likelihood computation.
    """
    combined_params = jnp.zeros(total_n_params)
    combined_params = combined_params.at[opt_params_combined_params_idx].set(opt_params)
    combined_params = combined_params.at[fixed_params_combined_params_idx].set(fixed_params)
    params = (combined_params * scaling_factor) + init_params_for_scaling

    #unpack pop coeffs
    pop_coeffs = params[params_idx.pop[0]:params_idx.pop[-1]]

    num_odes = n_ode if n_ode is not None else len(padded_y_len)

    #unpack sigma for each ODE, assume opt on log scale
    if use_additive_sigma:
        sigma_add = params[params_idx.sigma_add]
        if optimize_sigma_on_log_scale:
            # Bound in log-SD space BEFORE exp to avoid 0.0 * inf = NaN reverse-mode AD
            log_s_add_min = 0.5 * jnp.log(jnp.maximum(sigma2_add_extreme_lower_clip, 1e-300))
            log_s_add_max = 0.5 * jnp.log(jnp.maximum(sigma2_add_extreme_upper_clip, 1e-300))
            sigma_add = _apply_bounds(sigma_add, log_s_add_min, log_s_add_max, bound_mode=bound_mode, bound_tau=bound_tau)
            sigma2_add = jnp.exp(sigma_add)**2
        else:
            sigma2_add = _apply_bounds(sigma_add, sigma2_add_extreme_lower_clip, sigma2_add_extreme_upper_clip, bound_mode=bound_mode, bound_tau=bound_tau)
        # Slicing for group-stratified residual error models:
        # In grouped error models, each ODE compartment receives a slice of the global sigma
        # parameter vector defined by `sigma_add_ode_slices`. Each slice [sl[0]:sl[1]] corresponds
        # to the G strata of that ODE. When multiple ODEs share the same source DV, they inherit
        # the same slice tuple, ensuring parameter sharing across ODE compartments.
        # sigma2_add is packed as a tuple of 1D arrays, one per ODE compartment.
        if sigma_add_ode_slices is not None:
            sigma2_add_list = []
            for sl in sigma_add_ode_slices:
                if sl is not None and sl[1] > sl[0]:
                    sigma2_add_list.append(sigma2_add[sl[0]:sl[1]])
                else:
                    sigma2_add_list.append(jnp.zeros((0,), dtype=sigma2_add.dtype))
            sigma2_add = tuple(sigma2_add_list)
        elif sigma_add_ode_indices is not None:
            sigma2_add_full = jnp.zeros(num_odes, dtype=sigma2_add.dtype)
            sigma2_add = sigma2_add_full.at[sigma_add_ode_indices].set(sigma2_add)
    else:
        if sigma_add_ode_slices is not None:
            sigma2_add = tuple(jnp.zeros((0,), dtype=jnp.float64) for _ in range(num_odes))
        else:
            sigma2_add = jnp.zeros(num_odes, dtype=jnp.float64)

    #for now sigma_prop will not be optimizable, but this is a placeholder for when it is
    #importantly, sigma_prop is passed out as an SD, while sigma_add is passed out as sigma2_add (variance)
    if use_proportional_sigma:
        sigma_prop = params[params_idx.sigma_prop]
        if optimize_sigma_on_log_scale:
            log_s_prop_min = jnp.log(jnp.maximum(sigma_prop_extreme_lower_clip, 1e-300))
            log_s_prop_max = jnp.log(jnp.maximum(sigma_prop_extreme_upper_clip, 1e-300))
            sigma_prop = _apply_bounds(sigma_prop, log_s_prop_min, log_s_prop_max, bound_mode=bound_mode, bound_tau=bound_tau)
            sigma_prop = jnp.exp(sigma_prop)
        else:
            sigma_prop = _apply_bounds(sigma_prop, sigma_prop_extreme_lower_clip, sigma_prop_extreme_upper_clip, bound_mode=bound_mode, bound_tau=bound_tau)
        # Slicing for group-stratified proportional error models:
        # Slices the flat parameter vector into per-ODE stratum standard deviations.
        if sigma_prop_ode_slices is not None:
            sigma_prop_list = []
            for sl in sigma_prop_ode_slices:
                if sl is not None and sl[1] > sl[0]:
                    sigma_prop_list.append(sigma_prop[sl[0]:sl[1]])
                else:
                    sigma_prop_list.append(jnp.zeros((0,), dtype=sigma_prop.dtype))
            sigma_prop = tuple(sigma_prop_list)
        elif sigma_prop_ode_indices is not None:
            sigma_prop_full = jnp.zeros(num_odes, dtype=sigma_prop.dtype)
            sigma_prop = sigma_prop_full.at[sigma_prop_ode_indices].set(sigma_prop)
    else:
        if sigma_prop_ode_slices is not None:
            sigma_prop = tuple(jnp.zeros((0,), dtype=jnp.float64) for _ in range(num_odes))
        else:
            sigma_prop = jnp.zeros(num_odes, dtype=jnp.float64)

    #unpack omega, assume opt on log scale
    omega = params[params_idx.omega[0]:params_idx.omega[-1]]
    log_omega_sd_min = 0.5 * jnp.log(jnp.maximum(omega2_extreme_lower_clip, 1e-300))
    log_omega_sd_max = 0.5 * jnp.log(jnp.maximum(omega2_extreme_upper_clip, 1e-300))

    if use_full_omega and omega_lower_chol_idx is not None:
        rows, cols = omega_lower_chol_idx
        omega_lchol = jnp.zeros((omega_diag_size, omega_diag_size), dtype = np.float64)
        omega_lchol = omega_lchol.at[rows, cols].set(omega)
        omegas_diag = jnp.diag(omega_lchol)
        omegas_diag_max = jnp.sqrt(omega2_extreme_upper_clip)
        chol_diag2_min = (
            float(omega_chol_diag_extreme_lower_clip)
            if omega_chol_diag_extreme_lower_clip is not None
            else min(float(omega2_extreme_lower_clip), 1e-8)
        )
        log_chol_diag_min = 0.5 * jnp.log(jnp.maximum(chol_diag2_min, 1e-300))
        omegas_diag_min = jnp.sqrt(jnp.maximum(chol_diag2_min, 0.0))
        omega_lchol_max = omegas_diag_max
        omega_lchol_min = - omega_lchol_max

        if optimize_omega_on_log_scale:
            # Bound diagonal in log-SD space BEFORE exp to avoid 0.0 * inf = NaN in reverse-mode AD
            omegas_diag = _apply_bounds(omegas_diag, log_chol_diag_min, log_omega_sd_max, bound_mode=bound_mode, bound_tau=bound_tau)
            omegas_diag = jnp.exp(omegas_diag)
        else:
            omegas_diag = _apply_bounds(omegas_diag, omegas_diag_min, omegas_diag_max, bound_mode=bound_mode, bound_tau=bound_tau)

        omega_lchol = _apply_bounds(omega_lchol, omega_lchol_min, omega_lchol_max, bound_mode=bound_mode, bound_tau=bound_tau)
        omega_lchol = omega_lchol.at[jnp.diag_indices_from(omega_lchol)].set(omegas_diag)

        omega2 = omega_lchol @ omega_lchol.T
    else:
        if optimize_omega_on_log_scale:
            omega = _apply_bounds(omega, log_omega_sd_min, log_omega_sd_max, bound_mode=bound_mode, bound_tau=bound_tau)
            omega = jnp.exp(omega)
            omega2 = omega**2
        else:
            omega2 = _apply_bounds(omega**2, omega2_extreme_lower_clip, omega2_extreme_upper_clip, bound_mode=bound_mode, bound_tau=bound_tau)
        omega2 = jnp.diag(omega2)

    # unpack omega_iov if present and assemble augmented Omega
    omega_iov_unpacked = None
    if hasattr(params_idx, "omega_iov") and params_idx.omega_iov is not None and params_idx.omega_iov[1] > params_idx.omega_iov[0]:
        omega_iov = params[params_idx.omega_iov[0]:params_idx.omega_iov[-1]]
        if optimize_omega_on_log_scale:
            omega_iov = _apply_bounds(omega_iov, log_omega_sd_min, log_omega_sd_max, bound_mode=bound_mode, bound_tau=bound_tau)
            omega_iov = jnp.exp(omega_iov)
            omega2_iov = omega_iov ** 2
        else:
            omega2_iov = _apply_bounds(omega_iov ** 2, omega2_extreme_lower_clip, omega2_extreme_upper_clip, bound_mode=bound_mode, bound_tau=bound_tau)
        omega_iov_unpacked = omega_iov
        Omega_iov_blk = jnp.diag(omega2_iov)
        num_occ_blocks = int(n_occ) if n_occ is not None and n_occ > 0 else 1
        blocks = [omega2] + [Omega_iov_blk] * num_occ_blocks
        omega2 = jax.scipy.linalg.block_diag(*blocks)



    #unpack theta
    theta = params[params_idx.theta[0]:params_idx.theta[-1]]
    thetas_work = jnp.zeros(theta_total_len)
    thetas_work = thetas_work.at[theta_update_to_indices].set(theta[theta_update_from_indices])

    dynamic_loss_kwargs = {
        'pop_coeff':pop_coeffs,
        'sigma2_add':sigma2_add,
        'sigma_prop':sigma_prop,
        'omega2':omega2,
        'omega_iov':omega_iov_unpacked,
        'theta':thetas_work,
        'theta_unique':theta,
        "raw_incoming_optimizer_vals":opt_params

    }

    return dynamic_loss_kwargs


def _has_iov_effects(pop_coeff_w_iov_bi_idx: Optional[Array]) -> bool:
    """Return True if occasion-level random effects (IOV) are active."""
    return (
        pop_coeff_w_iov_bi_idx is not None
        and getattr(pop_coeff_w_iov_bi_idx, "shape", (0,))[0] > 0
    )


def _assemble_single_subject_log_coeffs(
    subject_coeff_w_fe_i: Array,
    b_i: Array,
    pop_coeff_w_bi_idx: Optional[Array],
    pop_coeff_w_iov_bi_idx: Optional[Array] = None,
    occ_active_i: Optional[Sequence[Optional[Array]]] = None,
) -> Array:
    """Assemble log-scale structural ODE coefficients for a single subject.

    Control Flow Notes (Compile-Time Static Branching):
    - `has_iov` and `subject_coeff_w_fe_i.ndim` are static Python properties known at
      JAX trace/compile time and never change across optimization iterations.
    - When `has_iov` is True, `b_i` is partitioned into subject-level `eta` (broadcast across
      all `K` occasions) and occasion-level `kappas` (masked to zero on inactive occasions
      via `occ_active_i`). The returned array has 3D shape `(K, n_ode, n_coeffs)`.
    - When `has_iov` is False, `b_i` contains only subject-level `eta` and is added to
      `subject_coeff_w_fe_i`, preserving its 2D `(n_ode, n_coeffs)` or 3D `(K, n_ode, n_coeffs)` shape.
    """
    has_iov = _has_iov_effects(pop_coeff_w_iov_bi_idx)
    n_iiv = pop_coeff_w_bi_idx.shape[0] if pop_coeff_w_bi_idx is not None else 0
    n_coeffs = subject_coeff_w_fe_i.shape[-1]

    if has_iov:
        n_iov = pop_coeff_w_iov_bi_idx.shape[0]
        act_0 = occ_active_i[0] if (occ_active_i is not None and len(occ_active_i) > 0) else None
        K = act_0.shape[0] if act_0 is not None else (
            subject_coeff_w_fe_i.shape[0] if subject_coeff_w_fe_i.ndim == 3 else 1
        )
        eta = b_i[:n_iiv]
        kappas = b_i[n_iiv:].reshape((K, n_iov))
        if act_0 is not None:
            kappas = kappas * act_0.astype(b_i.dtype)[:, None]
        b_work = jnp.zeros((K, n_coeffs), dtype=b_i.dtype)
        if n_iiv > 0:
            b_work = b_work.at[:, pop_coeff_w_bi_idx].add(eta[None, :])
        b_work = b_work.at[:, pop_coeff_w_iov_bi_idx].add(kappas)
        # Static rank check: if covariates vary by occasion, `subject_coeff_w_fe_i` already has
        # an occasion axis (3D: K, n_ode, n_coeffs); otherwise expand axis 0 to broadcast across K.
        if subject_coeff_w_fe_i.ndim == 3:
            return subject_coeff_w_fe_i + b_work[:, None, :]
        return subject_coeff_w_fe_i[None, :, :] + b_work[:, None, :]

    b_work = jnp.zeros((n_coeffs,), dtype=b_i.dtype)
    if n_iiv > 0:
        b_work = b_work.at[pop_coeff_w_bi_idx].set(b_i)
    return subject_coeff_w_fe_i + b_work


def _assemble_batched_log_coeffs(
    subject_coeff_w_fe: Array,
    b_i: Array,
    pop_coeff_for_J_idx: Optional[Array],
    pop_coeff_w_iov_bi_idx: Optional[Array] = None,
    subject_occ_active_status_per_ode: Optional[Sequence[Optional[Array]]] = None,
    n_occ: Optional[int] = None,
) -> Array:
    """Assemble log-scale structural ODE coefficients across a batch of subjects.

    Control Flow Notes (Compile-Time Static Branching):
    - `has_iov` and `subject_coeff_w_fe.ndim` are static at trace time.
    - When `has_iov` is True, returns a 4D tensor `(n_subjects, K, n_ode, n_coeffs)` with
      `kappas` zero-masked on inactive `(subject, occasion)` slots.
    - When `has_iov` is False, broadcasts subject-level `b_i` across the ODE (and optional
      occasion) axes, returning 4D `(n_subjects, K, n_ode, n_coeffs)` if occasion-varying
      covariates are present (`ndim == 4`) or 3D `(n_subjects, n_ode, n_coeffs)` otherwise.
    """
    has_iov = _has_iov_effects(pop_coeff_w_iov_bi_idx)
    n_subjects = subject_coeff_w_fe.shape[0]
    n_iiv = pop_coeff_for_J_idx.shape[0] if pop_coeff_for_J_idx is not None else 0
    n_coeffs = subject_coeff_w_fe.shape[-1]

    if has_iov:
        n_iov = pop_coeff_w_iov_bi_idx.shape[0]
        act_0 = (
            subject_occ_active_status_per_ode[0]
            if (subject_occ_active_status_per_ode is not None and len(subject_occ_active_status_per_ode) > 0)
            else None
        )
        n_occ_k = (
            int(n_occ)
            if (n_occ is not None and n_occ > 0)
            else (act_0.shape[1] if act_0 is not None else (subject_coeff_w_fe.shape[1] if subject_coeff_w_fe.ndim == 4 else 1))
        )
        eta = b_i[:, :n_iiv]
        kappas = b_i[:, n_iiv:].reshape((n_subjects, n_occ_k, n_iov))
        if act_0 is not None:
            kappas = kappas * act_0.astype(b_i.dtype)[:, :, None]
        b_work = jnp.zeros((n_subjects, n_occ_k, n_coeffs), dtype=b_i.dtype)
        if n_iiv > 0:
            b_work = b_work.at[:, :, pop_coeff_for_J_idx].add(eta[:, None, :])
        b_work = b_work.at[:, :, pop_coeff_w_iov_bi_idx].add(kappas)
        # Static rank check: 4D when occasion-varying covariates are present, else 3D.
        if subject_coeff_w_fe.ndim == 4:
            return subject_coeff_w_fe + b_work[:, :, None, :]
        return subject_coeff_w_fe[:, None, :, :] + b_work[:, :, None, :]

    b_work = jnp.zeros((n_subjects, n_coeffs), dtype=b_i.dtype)
    if n_iiv > 0:
        b_work = b_work.at[:, pop_coeff_for_J_idx].set(b_i)
    # Static rank check: broadcast `b_work` over `(K, n_ode)` if 4D, or `(n_ode,)` if 3D.
    if subject_coeff_w_fe.ndim == 4:
        return subject_coeff_w_fe + b_work[:, None, None, :]
    return subject_coeff_w_fe + b_work[:, None, :]


def predict_with_params(
    dynamic_params: Optional[Union[DynamicLossKwargs, Float[Array, "n_pop_coeffs"]]] = None,
    loss_static_kwargs: Optional[LossStaticKwargs] = None,
    b_i: Optional[Float[Array, "n_subjects n_etas"]] = None,
    *,
    pop_coeff: Optional[Float[Array, "n_pop_coeffs"]] = None,
    sigma2_add: Optional[Float[Array, "n_odes"]] = None,
    sigma_prop: Optional[Float[Array, "n_odes"]] = None,
    omega2: Optional[Float[Array, "n_etas n_etas"]] = None,
    theta: Optional[Float[Array, "theta_total_len"]] = None,
    theta_data: Optional[Float[Array, "n_subjects n_odes n_pop_coeffs n_features"]] = None,
    padded_y: Any = None,
    unpadded_y_len: Any = None,
    time_mask_y: Optional[List[Bool[Array, "n_subjects n_timepoints"]]] = None,
    time_mask_J: Any = None,
    compiled_augdyn_ivp_solver_arr: Any = None,
    compiled_augdyn_ivp_solver_novmap_arr: Any = None,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr: Any = None,
    compiled_ivp_solver_arr: Optional[List[Callable]] = None,
    compiled_ivp_solver_novmap_arr: Any = None,
    ode_t0_vals: Optional[List[Float[Array, "n_subjects n_states"]]] = None,
    pop_coeff_for_J_idx: Optional[Int[Array, "n_etas"]] = None,
    use_surrogate_neg2ll: bool = False,
    raw_incoming_optimizer_vals: Any = None,
    use_additive_sigma: bool = True,
    use_proportional_sigma: bool = False,
    dose_mass: Optional[List[Float[Array, "n_subjects"]]] = None,
    n_ode: Optional[int] = None,
    subject_ode_active_status: Optional[Bool[Array, "n_subjects n_odes"]] = None,
    **kwargs: Any,
) -> Tuple[
    List[Float[Array, "..."]],
    Tuple[
        List[Float[Array, "n_subjects n_timepoints"]],
        List[Bool[Array, "n_subjects n_timepoints"]],
        List[Float[Array, "n_subjects n_timepoints n_states"]],
    ],
    Dict[str, Float[Array, "..."]],
]:
    r"""Generate predicted observable concentrations and ODE state trajectories.

    Evaluates structural parameters for each individual combining population fixed effects,
    covariate shifts ($X_i \theta$), and empirical Bayes estimates ($b_i$):

    $$\theta_{i, j} = \exp(\theta_{\text{pop}, j} + X_i \theta_{\text{cov}, j} + b_{i, j})$$

    Simulates the forward IVP system via vmapped Diffrax solvers across subjects for each ODE task.
    Supports either passing typed `dynamic_params` and `loss_static_kwargs` dictionaries directly
    (which are unpacked internally), or passing individual keyword arguments for backward compatibility.

    Parameters
    ----------
    dynamic_params : Optional[Union[DynamicLossKwargs, Float[Array, "n_pop_coeffs"]]], default=None
        Dynamic parameter dictionary containing unpacked `pop_coeff`, `theta`, `omega2`,
        and error variance parameters. Unpacked internally if provided.
    loss_static_kwargs : Optional[LossStaticKwargs], default=None
        Static evaluation dictionary containing ODE solvers, initial values, time masks,
        and covariate tensors. Unpacked internally if provided.
    b_i : Optional[Float[Array, "n_subjects n_etas"]], default=None
        Individual random effect estimates $\eta_i$. If None, population predictions are evaluated ($b_i = 0$).
    pop_coeff : Optional[Float[Array, "n_pop_coeffs"]], default=None
        Population fixed-effect log-scale parameters.
    sigma2_add : Optional[Float[Array, "n_odes"]], default=None
        Additive residual variances per ODE task.
    sigma_prop : Optional[Float[Array, "n_odes"]], default=None
        Proportional residual coefficients per ODE task.
    omega2 : Optional[Float[Array, "n_etas n_etas"]], default=None
        Inter-individual variance-covariance matrix $\Omega$.
    theta : Optional[Float[Array, "theta_total_len"]], default=None
        Covariate fixed effect parameter vector.
    theta_data : Optional[Float[Array, "n_subjects n_odes n_pop_coeffs n_features"]], default=None
        4D covariate tensor mapping subject features to population parameters.
    time_mask_y : Optional[List[Bool[Array, "n_subjects n_timepoints"]]], default=None
        Boolean masks indicating observation presence per ODE task.
    compiled_ivp_solver_arr : Optional[List[Callable]], default=None
        Compiled 0th-order physics ODE solver functions per ODE task.
    ode_t0_vals : Optional[List[Float[Array, "n_subjects n_states"]]], default=None
        Initial compartment conditions per ODE task.
    pop_coeff_for_J_idx : Optional[Int[Array, "n_etas"]], default=None
        Parameter indices subject to random effects $\eta$.
    dose_mass : Optional[List[Float[Array, "n_subjects"]]], default=None
        Administered dose amounts at $t_0$ per ODE task.
    n_ode : Optional[int], default=None
        Number of ODE tasks in the model system.
    subject_ode_active_status : Optional[Bool[Array, "n_subjects n_odes"]], default=None
        Boolean flags indicating whether each subject has observations in each ODE task.
    **kwargs : Any
        Additional keyword arguments for backward compatibility.

    Returns
    -------
    Tuple[List[Float[Array, "..."]], Tuple[List[Float[Array, "..."]], ...], Dict[str, Float[Array, "..."]]]
        - `preds_out`: List of 1D arrays of unpadded predictions corresponding to valid observation points.
        - `(padded_pred_y, time_mask_y, full_padded_pred_y)`: 2D predicted observables and 3D internal ODE states.
        - `{'log_scale': log_model_coeffs_i, 'true_scale': true_scale_coeffs}`: Individual parameters per subject.
    """
    # Disambiguate if positional arguments were swapped or if dynamic_params was passed as loss_static_kwargs
    if isinstance(dynamic_params, dict) and isinstance(loss_static_kwargs, dict):
        if "time_mask_y" in dynamic_params and "time_mask_y" not in loss_static_kwargs:
            dynamic_params, loss_static_kwargs = loss_static_kwargs, dynamic_params
    elif isinstance(dynamic_params, dict) and loss_static_kwargs is None:
        if "time_mask_y" in dynamic_params and "pop_coeff" not in dynamic_params:
            loss_static_kwargs = dynamic_params
            dynamic_params = None

    # Unpack from dynamic_params if provided
    if isinstance(dynamic_params, dict):
        if pop_coeff is None:
            pop_coeff = dynamic_params.get("pop_coeff")
        if theta is None:
            theta = dynamic_params.get("theta")
        if sigma2_add is None:
            sigma2_add = dynamic_params.get("sigma2_add")
        if sigma_prop is None:
            sigma_prop = dynamic_params.get("sigma_prop")
        if omega2 is None:
            omega2 = dynamic_params.get("omega2")
        # Handle case where dynamic_params is a combined dict
        if time_mask_y is None and "time_mask_y" in dynamic_params:
            time_mask_y = dynamic_params.get("time_mask_y")
        if theta_data is None and "theta_data" in dynamic_params:
            theta_data = dynamic_params.get("theta_data")
        if compiled_ivp_solver_arr is None and "compiled_ivp_solver_arr" in dynamic_params:
            compiled_ivp_solver_arr = dynamic_params.get("compiled_ivp_solver_arr")
        if ode_t0_vals is None and "ode_t0_vals" in dynamic_params:
            ode_t0_vals = dynamic_params.get("ode_t0_vals")
        if pop_coeff_for_J_idx is None and "pop_coeff_for_J_idx" in dynamic_params:
            pop_coeff_for_J_idx = dynamic_params.get("pop_coeff_for_J_idx")
        if dose_mass is None and "dose_mass" in dynamic_params:
            dose_mass = dynamic_params.get("dose_mass")
        if n_ode is None and "n_ode" in dynamic_params:
            n_ode = dynamic_params.get("n_ode")
        if subject_ode_active_status is None and "subject_ode_active_status" in dynamic_params:
            subject_ode_active_status = dynamic_params.get("subject_ode_active_status")
        if b_i is None and "b_i" in dynamic_params:
            b_i = dynamic_params.get("b_i")
    elif dynamic_params is not None:
        if pop_coeff is None:
            pop_coeff = dynamic_params

    # Unpack from loss_static_kwargs if provided
    if isinstance(loss_static_kwargs, dict):
        if theta_data is None:
            theta_data = loss_static_kwargs.get("theta_data")
        if time_mask_y is None:
            time_mask_y = loss_static_kwargs.get("time_mask_y")
        if compiled_ivp_solver_arr is None:
            compiled_ivp_solver_arr = loss_static_kwargs.get("compiled_ivp_solver_arr")
        if ode_t0_vals is None:
            ode_t0_vals = loss_static_kwargs.get("ode_t0_vals")
        if pop_coeff_for_J_idx is None:
            pop_coeff_for_J_idx = loss_static_kwargs.get("pop_coeff_for_J_idx")
        if dose_mass is None:
            dose_mass = loss_static_kwargs.get("dose_mass")
        if n_ode is None:
            n_ode = loss_static_kwargs.get("n_ode")
        if subject_ode_active_status is None:
            subject_ode_active_status = loss_static_kwargs.get("subject_ode_active_status")
        if b_i is None and "incoming_b_i" in loss_static_kwargs:
            b_i = loss_static_kwargs.get("incoming_b_i")
        # Handle case where loss_static_kwargs is a combined dict
        if pop_coeff is None and "pop_coeff" in loss_static_kwargs:
            pop_coeff = loss_static_kwargs.get("pop_coeff")
        if theta is None and "theta" in loss_static_kwargs:
            theta = loss_static_kwargs.get("theta")
        if b_i is None and "b_i" in loss_static_kwargs:
            b_i = loss_static_kwargs.get("b_i")
        next_occ_teval_idx = loss_static_kwargs.get("next_occ_teval_idx", None)
        subject_occ_active_status_per_ode = loss_static_kwargs.get("subject_occ_active_status_per_ode", None)
    else:
        next_occ_teval_idx = None
        subject_occ_active_status_per_ode = None

    # Fallback to kwargs for any remaining values passed via **kwargs
    if next_occ_teval_idx is None and "next_occ_teval_idx" in kwargs:
        next_occ_teval_idx = kwargs["next_occ_teval_idx"]
    if subject_occ_active_status_per_ode is None and "subject_occ_active_status_per_ode" in kwargs:
        subject_occ_active_status_per_ode = kwargs["subject_occ_active_status_per_ode"]
    if pop_coeff is None and "pop_coeff" in kwargs:
        pop_coeff = kwargs["pop_coeff"]
    if theta is None and "theta" in kwargs:
        theta = kwargs["theta"]
    if theta_data is None and "theta_data" in kwargs:
        theta_data = kwargs["theta_data"]
    if time_mask_y is None and "time_mask_y" in kwargs:
        time_mask_y = kwargs["time_mask_y"]
    if compiled_ivp_solver_arr is None and "compiled_ivp_solver_arr" in kwargs:
        compiled_ivp_solver_arr = kwargs["compiled_ivp_solver_arr"]
    if ode_t0_vals is None and "ode_t0_vals" in kwargs:
        ode_t0_vals = kwargs["ode_t0_vals"]
    if pop_coeff_for_J_idx is None and "pop_coeff_for_J_idx" in kwargs:
        pop_coeff_for_J_idx = kwargs["pop_coeff_for_J_idx"]
    pop_coeff_w_iov_bi_idx = kwargs.get("pop_coeff_w_iov_bi_idx", None)
    if isinstance(loss_static_kwargs, dict) and pop_coeff_w_iov_bi_idx is None:
        pop_coeff_w_iov_bi_idx = loss_static_kwargs.get("pop_coeff_w_iov_bi_idx", None)
    if dose_mass is None and "dose_mass" in kwargs:
        dose_mass = kwargs["dose_mass"]
    if n_ode is None and "n_ode" in kwargs:
        n_ode = kwargs["n_ode"]
    if subject_ode_active_status is None and "subject_ode_active_status" in kwargs:
        subject_ode_active_status = kwargs["subject_ode_active_status"]

    if n_ode is None:
        n_ode = len(compiled_ivp_solver_arr) if compiled_ivp_solver_arr is not None else 1

    n_subjects = time_mask_y[0].shape[0]
    n_coeffs = pop_coeff.shape[0]
    n_subject_level_eff = pop_coeff_for_J_idx.shape[0] if pop_coeff_for_J_idx is not None else 0

    if theta.shape[0] == 0:
        data_contribution = jnp.zeros((n_subjects, n_ode, n_coeffs))
    else:
        data_contribution = theta @ theta_data

    subject_coeff_w_fe = data_contribution + pop_coeff
    has_iov = _has_iov_effects(pop_coeff_w_iov_bi_idx)
    if b_i is None:
        if has_iov:
            n_occ_k = (
                subject_occ_active_status_per_ode[0].shape[1]
                if (subject_occ_active_status_per_ode is not None and subject_occ_active_status_per_ode[0] is not None)
                else 1
            )
            b_i = jnp.zeros((n_subjects, n_subject_level_eff + n_occ_k * pop_coeff_w_iov_bi_idx.shape[0]))
        else:
            b_i = jnp.zeros((n_subjects, n_subject_level_eff))

    log_model_coeffs_i = _assemble_batched_log_coeffs(
        subject_coeff_w_fe=subject_coeff_w_fe,
        b_i=b_i,
        pop_coeff_for_J_idx=pop_coeff_for_J_idx,
        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
        subject_occ_active_status_per_ode=subject_occ_active_status_per_ode,
    )
    solver_coeffs = jnp.exp(log_model_coeffs_i)

    padded_pred_y = []
    preds_out = []
    full_padded_pred_y = []

    for ode_idx in range(n_ode):
        ode_i_ode_t0_vals = ode_t0_vals[ode_idx]
        ode_i_solver_coeffs = solver_coeffs[:, :, ode_idx, :] if solver_coeffs.ndim == 4 else solver_coeffs[:, ode_idx, :]
        ode_i_dose_mass = dose_mass[ode_idx]
        ode_i_time_mask_y = time_mask_y[ode_idx]
        ode_i_subject_active_status = subject_ode_active_status[:, ode_idx].astype(bool)
        ode_i_compiled_ivp_solver_arr = compiled_ivp_solver_arr[ode_idx]
        if next_occ_teval_idx is not None and next_occ_teval_idx[ode_idx] is not None:
            ode_i_padded_full_preds, ode_i_padded_pred_y = ode_i_compiled_ivp_solver_arr(
                ode_i_ode_t0_vals,
                ode_i_solver_coeffs,
                ode_i_dose_mass,
                next_occ_teval_idx[ode_idx],
                subject_occ_active_status_per_ode[ode_idx],
            )
        else:
            ode_i_padded_full_preds, ode_i_padded_pred_y = ode_i_compiled_ivp_solver_arr(
                ode_i_ode_t0_vals,
                ode_i_solver_coeffs,
                ode_i_dose_mass,
            )
        ode_i_preds_out = ode_i_padded_pred_y[ode_i_time_mask_y]
        padded_pred_y.append(ode_i_padded_pred_y)
        full_padded_pred_y.append(ode_i_padded_full_preds)
        preds_out.append(ode_i_preds_out)
    true_scale_coeffs = solver_coeffs

    return preds_out, (padded_pred_y, time_mask_y, full_padded_pred_y), {'log_scale':log_model_coeffs_i, 'true_scale':true_scale_coeffs}




def _wrap_regularization_func(
    reg_fn: Optional[Callable],
) -> Callable:
    r"""Wrap a user-supplied regularization function to guarantee keyword argument compatibility.

    Inspects `reg_fn`'s signature: if it accepts arbitrary keyword arguments (`**kwargs`)
    or explicitly takes `omega_unpack_map`, it is returned unchanged. Otherwise, wraps it
    in an adapter function that drops unneeded kwargs and passes only core parameter tensors.
    If `reg_fn` is `None`, defaults to [`objective_l2_passthrough`](#).

    Args:
        reg_fn: Optional user-defined penalty/regularization function with signature
            `reg_fn(total_loss, log_pop_coeff=..., ...)`.

    Returns:
        Callable compatible with the objective function's regularization invocation.
    """
    if reg_fn is None:
        return objective_l2_passthrough
    import inspect
    try:
        sig = inspect.signature(reg_fn)
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        param_names = set(sig.parameters.keys())
    except (ValueError, TypeError):
        has_var_keyword = True
        param_names = set()

    if has_var_keyword or "omega_unpack_map" in param_names:
        return reg_fn
    else:
        def wrapped_reg_fn(total_loss, log_pop_coeff, pop_coeff_unpack_map, omega2,
                           sigma2_add, sigma_prop, **kwargs):
            return reg_fn(total_loss, log_pop_coeff=log_pop_coeff,
                          pop_coeff_unpack_map=pop_coeff_unpack_map,
                          omega2=omega2, sigma2_add=sigma2_add,
                          sigma_prop=sigma_prop)
        return wrapped_reg_fn


def create_jax_objective(
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    jittable_loss: type,
    return_bundle_during_fit: bool = False,
    jit_returns: bool = True,
) -> Tuple[Tuple[Callable, Optional[Callable], Optional[Callable]], Tuple[Callable, Callable]]:
    r"""Construct JIT-compiled objective and gradient functions for numerical optimization.

    Wires together parameter unpacking, ODE integration, and negative log-likelihood evaluation,
    producing:
    - Primary optimization functions: `(fit_obj, fit_grad, fit_obj_and_grad)`
    - Post-fit diagnostic and prediction functions: `(predict_objective, predict_unpack)`

    Parameters
    ----------
    unpacker_static_kwargs : UnpackerStaticKwargs
        Static configuration and shapes for parameter unpacking.
    loss_static_kwargs : LossStaticKwargs
        Static solver handles, tolerances, time masks, and dataset tensors.
    jittable_loss : type
        Loss class defining the marginal likelihood objective (e.g. `FOCEiLoss`).
    return_bundle_during_fit : bool, default=False
        If True, the optimization objective function returns `(loss, aux_bundle)`.
    jit_returns : bool, default=True
        Whether to JIT-compile the resulting callable closures via `jax.jit`.

    Returns
    -------
    Tuple[Tuple[Callable, Optional[Callable], Optional[Callable]], Tuple[Callable, Callable]]
        - `(fit_obj, fit_grad, fit_obj_and_grad)`: Primary fitting callables.
        - `(predict_objective, predict_unpack)`: Diagnostic and prediction evaluation callables.
    """
    loss_static_kwargs = loss_static_kwargs.copy()
    if "objective_regularization_func" in loss_static_kwargs:
        loss_static_kwargs["objective_regularization_func"] = _wrap_regularization_func(
            loss_static_kwargs["objective_regularization_func"]
        )
    initial_loss_surrogate_status = deepcopy(loss_static_kwargs["use_surrogate_neg2ll"])
    initialized_loss = jittable_loss()
    grad_is_fdx = initialized_loss.grad_is_fdx
    jittable_loss_fn = initialized_loss.loss_fn
    _grad ,_value_and_grad = initialized_loss.grad_method()

    #the predict version of this will be called post fit to generate the fitted set of b_i, the neg2ll for reporting/model comparison, and a set of "fit preds"
    loss_static_kwargs["use_surrogate_neg2ll"] = False

    loss_static_kwargs["use_surrogate_neg2ll"] = initial_loss_surrogate_status

    if return_bundle_during_fit:
        def _jax_objective_function(opt_params, args:Optional[ObjectiveArgs] = None):

            unpacker_kwargs = unpacker_static_kwargs.copy()
            loss_kwargs = loss_static_kwargs.copy()
            if args:
                unpacker_kwargs.update(args.get('unpacker_kwargs', {}))
                loss_kwargs.update(args.get('loss_kwargs', {}))

            dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                              **unpacker_kwargs
                                                                            )

            #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
            loss, loss_bundle = jittable_loss_fn(
                    **dynamic_loss_kwargs,
                    **loss_kwargs,
                )

            return loss, loss_bundle

    else:
        def _jax_objective_function(opt_params, args:Optional[ObjectiveArgs] = None):
            unpacker_kwargs = unpacker_static_kwargs.copy()
            loss_kwargs = loss_static_kwargs.copy()
            if args:
                unpacker_kwargs.update(args.get('unpacker_kwargs', {}))
                loss_kwargs.update(args.get('loss_kwargs', {}))

            dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                              **unpacker_kwargs
                                                                            )

            #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
            loss, loss_bundle = jittable_loss_fn(
                    **dynamic_loss_kwargs,
                    **loss_kwargs,
                )

            return loss



    def _jax_objective_function_predict(opt_params, args:Optional[ObjectiveArgs] = None):

        unpacker_kwargs = unpacker_static_kwargs.copy()
        loss_kwargs = loss_static_kwargs.copy()
        if args:
            unpacker_kwargs.update(args.get('unpacker_kwargs', {}))
            loss_kwargs.update(args.get('loss_kwargs', {}))

        dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                            **unpacker_kwargs
                                                                        )

        #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
        loss, loss_bundle = jittable_loss_fn(
                **dynamic_loss_kwargs,
                **loss_kwargs,
            )

        return (loss, loss_bundle)

    def jittable_param_unpack(opt_params, args:Optional[ObjectiveArgs] = None):

        unpacker_kwargs = unpacker_static_kwargs.copy()
        if args:
            unpacker_kwargs.update(args.get('unpacker_kwargs', {}))

        dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                            **unpacker_kwargs
                                                                        )

        return dynamic_loss_kwargs



    if jit_returns:
        fit_obj = jax.jit(_jax_objective_function)
        predict_objective = jax.jit(_jax_objective_function_predict)
        if return_bundle_during_fit:
            _grad = partial(_grad, has_aux = True) if _grad is not None else None
            _value_and_grad = partial(_value_and_grad, has_aux = True) if _grad is not None else None
        if grad_is_fdx:
            fit_grad = _grad(fit_obj) if _grad is not None else None
            fit_obj_and_grad = _value_and_grad(fit_obj) if _grad is not None else None
        else:
            fit_grad = jax.jit(_grad(fit_obj)) if _grad is not None else None
            fit_obj_and_grad = jax.jit(_value_and_grad(fit_obj)) if _grad is not None else None
        predict_unpack = jax.jit(jittable_param_unpack)

    else:
        if return_bundle_during_fit:
            _grad = partial(_grad, has_aux = True) if _grad is not None else None
            _value_and_grad = partial(_value_and_grad, has_aux = True) if _grad is not None else None
        fit_obj = _jax_objective_function
        fit_grad = _grad(fit_obj) if _grad is not None else None
        fit_obj_and_grad = _value_and_grad(fit_obj) if _grad is not None else None
        predict_objective = _jax_objective_function_predict



        predict_unpack = jittable_param_unpack
    return (fit_obj, fit_grad, fit_obj_and_grad), (predict_objective, predict_unpack)


def create_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a sensitivity-augmented ODE vector field for simultaneous state and Jacobian integration.

    Given a base ODE function $f(t, y, \theta)$, constructs an augmented system evaluating both
    the physical state $y(t)$ and the forward sensitivity matrix $S(t) = \frac{\partial y}{\partial \theta}$:

    $$\frac{dy}{dt} = f(t, y, \theta)$$
    $$\frac{dS}{dt} = \frac{\partial f}{\partial y} S(t) + \frac{\partial f}{\partial \theta}$$

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, S), args)` and returning `(dy/dt, dS/dt)`.
    """

    def aug_dynamics_ode(t, aug_y, args):
        y, S = aug_y
        j_args = args

        j_ode = lambda y_in, j_args_in: diffrax_ode(t, y_in, j_args_in)


        jac_f_wrt_y = jax.jacobian(j_ode, argnums=0)(y, j_args)
        jac_f_wrt_p = jax.jacobian(j_ode, argnums=1)(y, j_args)


        dydt = diffrax_ode(t, y, args)

        dSdt = jac_f_wrt_y @ S + jac_f_wrt_p

        return (dydt, dSdt)

    return aug_dynamics_ode


def create_local_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a local variational sensitivity ODE vector field for simultaneous state,
    fundamental matrix Phi, and particular integral Psi integration.

    Given a base ODE function $f(t, y, \theta)$, constructs an augmented system evaluating:
    $$\frac{dy}{dt} = f(t, y, \theta)$$
    $$\frac{d\Phi}{dt} = \frac{\partial f}{\partial y} \Phi(t)$$
    $$\frac{d\Psi}{dt} = \frac{\partial f}{\partial y} \Psi(t) + \frac{\partial f}{\partial \theta}$$

    Initial conditions within each occasion:
        $\Phi(0) = I_{n_y}$, $\Psi(0) = 0_{n_y \times n_p}$.

    Sensitivity reconstruction:
        $S(t) = \Phi(t) S_0 + \Psi(t) D_k$.

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, Phi, Psi), args)` and returning `(dy/dt, dPhi/dt, dPsi/dt)`.
    """
    def local_aug_dynamics_ode(t, aug_y, args):
        y, Phi, Psi = aug_y
        j_ode = lambda y_in, p_in: diffrax_ode(t, y_in, p_in)

        Fy = jax.jacobian(j_ode, argnums=0)(y, args)
        Fp = jax.jacobian(j_ode, argnums=1)(y, args)

        dydt = diffrax_ode(t, y, args)
        dPhidt = Fy @ Phi
        dPsidt = Fy @ Psi + Fp

        return (dydt, dPhidt, dPsidt)

    return local_aug_dynamics_ode


def create_2ndorder_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a 2nd-order sensitivity-augmented ODE vector field for simultaneous
    state, Jacobian, and Hessian integration.

    Given a base ODE function $f(t, y, \theta)$, constructs an augmented system evaluating:
    - Physical state $y(t) \in \mathbb{R}^{n_y}$
    - Forward sensitivity matrix $S(t) = \frac{\partial y}{\partial \theta} \in \mathbb{R}^{n_y \times n_p}$
    - Second-order forward sensitivity tensor $Q(t) = \frac{\partial^2 y}{\partial \theta^2} \in \mathbb{R}^{n_y \times n_p \times n_p}$

    $$\frac{dy}{dt} = f(t, y, \theta)$$
    $$\frac{dS}{dt} = \frac{\partial f}{\partial y} S + \frac{\partial f}{\partial \theta}$$
    $$\frac{dQ_i}{dt} = \sum_j \frac{\partial f_i}{\partial y_j} Q_j + S^T \frac{\partial^2 f_i}{\partial y^2} S + S^T \frac{\partial^2 f_i}{\partial y\,\partial \theta} + \left(S^T \frac{\partial^2 f_i}{\partial y\,\partial \theta}\right)^T + \frac{\partial^2 f_i}{\partial \theta^2}$$

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, S, Q), args)` and returning `(dy/dt, dS/dt, dQ/dt)`.
    """
    def aug2_dynamics_ode(t, aug_y, args):
        y, S, Q = aug_y
        f = lambda y_in, p_in: diffrax_ode(t, y_in, p_in)
        Fy = jax.jacobian(f, argnums=0)(y, args)
        Fp = jax.jacobian(f, argnums=1)(y, args)
        dydt = diffrax_ode(t, y, args)
        dSdt = Fy @ S + Fp
        n_y = y.shape[0]

        def compute_i(i):
            f_i_func = lambda y_in, p_in: diffrax_ode(t, y_in, p_in)[i]
            H_yy = jax.hessian(f_i_func, argnums=0)(y, args)
            H_yp = jax.jacobian(jax.jacobian(f_i_func, argnums=0), argnums=1)(y, args)
            H_pp = jax.hessian(f_i_func, argnums=1)(y, args)
            term_Q = jnp.einsum('j,jpq->pq', Fy[i], Q)
            term_yy = S.T @ H_yy @ S
            term_yp = S.T @ H_yp
            term_py = term_yp.T
            term_pp = H_pp
            return term_Q + term_yy + term_yp + term_py + term_pp

        dQdt = jax.vmap(compute_i)(jnp.arange(n_y))
        return (dydt, dSdt, dQdt)

    return aug2_dynamics_ode


def create_2ndorder_local_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a local variational 2nd-order sensitivity ODE vector field for simultaneous
    state, fundamental matrix Phi, particular integral Psi, and 2nd-order sensitivity Q integration.

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, Phi, Psi, Q), args)` and returning
        `(dy/dt, dPhi/dt, dPsi/dt, dQ/dt)`.
    """
    def local_aug2_dynamics_ode(t, aug_y, args):
        y, Phi, Psi, Q = aug_y
        f = lambda y_in, p_in: diffrax_ode(t, y_in, p_in)
        Fy = jax.jacobian(f, argnums=0)(y, args)
        Fp = jax.jacobian(f, argnums=1)(y, args)
        dydt = diffrax_ode(t, y, args)
        dPhidt = Fy @ Phi
        dPsidt = Fy @ Psi + Fp
        n_y = y.shape[0]

        def compute_i(i):
            f_i_func = lambda y_in, p_in: diffrax_ode(t, y_in, p_in)[i]
            H_yy = jax.hessian(f_i_func, argnums=0)(y, args)
            H_yp = jax.jacobian(jax.jacobian(f_i_func, argnums=0), argnums=1)(y, args)
            H_pp = jax.hessian(f_i_func, argnums=1)(y, args)
            term_Q = jnp.einsum('j,jpq->pq', Fy[i], Q)
            term_yy = Psi.T @ H_yy @ Psi
            term_yp = Psi.T @ H_yp
            term_py = term_yp.T
            term_pp = H_pp
            return term_Q + term_yy + term_yp + term_py + term_pp

        dQdt = jax.vmap(compute_i)(jnp.arange(n_y))
        return (dydt, dPhidt, dPsidt, dQdt)

    return local_aug2_dynamics_ode


def create_3rdorder_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a 3rd-order sensitivity-augmented ODE vector field for simultaneous
    state y, Jacobian S, Hessian Q, and 3rd-order tensor T integration via recursive JVP pushforward.

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, S, Q, T), args)` and returning
        `(dy/dt, dS/dt, dQ/dt, dT/dt)`.
    """
    ode_2nd_fn = create_2ndorder_aug_dynamics_ode(diffrax_ode)

    def aug_dynamics_3rd_fn(t, aug_state, args):
        y, s, q, t_sens = aug_state
        if isinstance(args, (tuple, list)):
            params = args[0]
            other_args = args[1:]
            make_args = lambda p_: (p_, *other_args)
        else:
            params = args
            make_args = lambda p_: p_

        n_p = params.shape[0]
        eye_p = jnp.eye(n_p, dtype=params.dtype)

        def rhs_2nd_of_y_s_q_p(y_, s_, q_, p_):
            return ode_2nd_fn(t, (y_, s_, q_), make_args(p_))

        def jvp_along_c(s_c, q_c, t_c, e_c):
            primals, tangents = jax.jvp(
                rhs_2nd_of_y_s_q_p,
                (y, s, q, params),
                (s_c, q_c, t_c, e_c),
            )
            dy_dt, ds_dt, dq_dt = primals
            _, _, dt_c_dt = tangents
            return dy_dt, ds_dt, dq_dt, dt_c_dt

        s_cols = jnp.moveaxis(s, -1, 0)
        q_cols = jnp.moveaxis(q, -1, 0)
        t_cols = jnp.moveaxis(t_sens, -1, 0)

        dy_dt_all, ds_dt_all, dq_dt_all, dt_cols_dt = jax.vmap(jvp_along_c)(
            s_cols, q_cols, t_cols, eye_p
        )
        dy_dt = dy_dt_all[0]
        ds_dt = ds_dt_all[0]
        dq_dt = dq_dt_all[0]
        dt_dt = jnp.moveaxis(dt_cols_dt, 0, -1)
        return (dy_dt, ds_dt, dq_dt, dt_dt)

    return aug_dynamics_3rd_fn


def create_3rdorder_local_aug_dynamics_ode(
    diffrax_ode: Callable,
) -> Callable:
    r"""Construct a local variational 3rd-order sensitivity ODE vector field.

    Parameters
    ----------
    diffrax_ode : Callable
        Base ODE vector field function `f(t, y, args)`.

    Returns
    -------
    Callable
        Augmented dynamics ODE function accepting `(t, (y, Phi, Psi, Q, T), args)` and returning
        `(dy/dt, dPhi/dt, dPsi/dt, dQ/dt, dT/dt)`.
    """
    local_ode_2nd_fn = create_2ndorder_local_aug_dynamics_ode(diffrax_ode)

    def local_aug_dynamics_3rd_fn(t, aug_state, args):
        y, phi, psi, q, t_sens = aug_state
        if isinstance(args, (tuple, list)):
            params = args[0]
            other_args = args[1:]
            make_args = lambda p_: (p_, *other_args)
        else:
            params = args
            make_args = lambda p_: p_

        n_p = params.shape[0]
        eye_p = jnp.eye(n_p, dtype=params.dtype)

        def rhs_2nd_of_y_phi_psi_q_p(y_, phi_, psi_, q_, p_):
            return local_ode_2nd_fn(t, (y_, phi_, psi_, q_), make_args(p_))

        def jvp_along_c(psi_c, q_c, t_c, e_c):
            dphi_c = jnp.zeros_like(phi)
            primals, tangents = jax.jvp(
                rhs_2nd_of_y_phi_psi_q_p,
                (y, phi, psi, q, params),
                (psi_c, dphi_c, q_c, t_c, e_c),
            )
            dy_dt, dphi_dt, dpsi_dt, dq_dt = primals
            _, _, _, dt_c_dt = tangents
            return dy_dt, dphi_dt, dpsi_dt, dq_dt, dt_c_dt

        psi_cols = jnp.moveaxis(psi, -1, 0)
        q_cols = jnp.moveaxis(q, -1, 0)
        t_cols = jnp.moveaxis(t_sens, -1, 0)

        dy_all, dphi_all, dpsi_all, dq_all, dt_cols = jax.vmap(jvp_along_c)(
            psi_cols, q_cols, t_cols, eye_p
        )
        return (dy_all[0], dphi_all[0], dpsi_all[0], dq_all[0], jnp.moveaxis(dt_cols, 0, -1))

    return local_aug_dynamics_3rd_fn


def propagate_sigma2_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Union[Float[Array, "..."], float],
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
    eps_floor: float = 1e-12,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Propagate additive residual variance: $R = \sigma^2_{\text{add}}$."""
    return jnp.maximum(jnp.zeros_like(pred_y) + sigma2_add, eps_floor)


def propagate_sigma2_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
    eps_floor: float = 1e-6,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Propagate proportional residual variance with numerical floor: $R = (\sigma_{\text{prop}} \cdot \hat{y})^2 + \epsilon_{\text{floor}}$."""
    return (sigma_prop * pred_y) ** 2 + eps_floor


def propagate_sigma2_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Union[Float[Array, "..."], float],
    sigma_prop: Union[Float[Array, "..."], float],
    eps_floor: float = 1e-12,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Propagate combined residual variance: $R = (\sigma_{\text{prop}} \cdot \hat{y})^2 + \sigma^2_{\text{add}}$."""
    return jnp.maximum((sigma_prop * pred_y) ** 2 + sigma2_add, eps_floor)


def dR_df_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Derivative of additive residual variance wrt prediction $\hat{y}$: $\frac{\partial R}{\partial \hat{y}} = 0$."""
    return jnp.zeros_like(pred_y)


def dR_df_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Derivative of proportional residual variance wrt prediction $\hat{y}$: $\frac{\partial R}{\partial \hat{y}} = 2 \sigma_{\text{prop}}^2 \hat{y}$."""
    return 2.0 * (sigma_prop ** 2) * pred_y


def dR_df_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Derivative of combined residual variance wrt prediction $\hat{y}$: $\frac{\partial R}{\partial \hat{y}} = 2 \sigma_{\text{prop}}^2 \hat{y}$."""
    return 2.0 * (sigma_prop ** 2) * pred_y


def dR_dsigma2_add_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
) -> Union[Float[Array, "..."], float]:
    r"""Derivative of additive variance wrt $\sigma^2_{\text{add}}$: 1.0."""
    return 1.0


def dR_dsigma2_add_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
) -> Union[Float[Array, "..."], float]:
    r"""Derivative of proportional variance wrt $\sigma^2_{\text{add}}$: 0.0."""
    return 0.0


def dR_dsigma2_add_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
) -> Union[Float[Array, "..."], float]:
    r"""Derivative of combined variance wrt $\sigma^2_{\text{add}}$: 1.0."""
    return 1.0


def dR_dsigma_prop_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = None,
) -> Union[Float[Array, "..."], float]:
    r"""Derivative of additive variance wrt $\sigma_{\text{prop}}$: 0.0."""
    return 0.0


def dR_dsigma_prop_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Derivative of proportional variance wrt $\sigma_{\text{prop}}$: $2 \sigma_{\text{prop}} \hat{y}^2$."""
    return 2.0 * sigma_prop * (pred_y ** 2)


def dR_dsigma_prop_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Derivative of combined variance wrt $\sigma_{\text{prop}}$: $2 \sigma_{\text{prop}} \hat{y}^2$."""
    return 2.0 * sigma_prop * (pred_y ** 2)


def d2R_df2_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of additive variance wrt $\hat{y}$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_df2_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of proportional variance wrt $\hat{y}$: $2 \sigma_{\text{prop}}^2$."""
    return jnp.broadcast_to(2.0 * (sigma_prop ** 2), jnp.shape(pred_y))


def d2R_df2_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of combined variance wrt $\hat{y}$: $2 \sigma_{\text{prop}}^2$."""
    return jnp.broadcast_to(2.0 * (sigma_prop ** 2), jnp.shape(pred_y))


def d2R_df_dsigma2_add_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of additive variance wrt $\hat{y}$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_df_dsigma2_add_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of proportional variance wrt $\hat{y}$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_df_dsigma2_add_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of combined variance wrt $\hat{y}$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_df_dsigma_prop_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of additive variance wrt $\hat{y}$ and $\sigma_{\text{prop}}$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_df_dsigma_prop_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of proportional variance wrt $\hat{y}$ and $\sigma_{\text{prop}}$: $4 \sigma_{\text{prop}} \hat{y}$."""
    return 4.0 * sigma_prop * pred_y


def d2R_df_dsigma_prop_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Cross derivative of combined variance wrt $\hat{y}$ and $\sigma_{\text{prop}}$: $4 \sigma_{\text{prop}} \hat{y}$."""
    return 4.0 * sigma_prop * pred_y


def d3R_df3_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third derivative of additive variance wrt $\hat{y}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df3_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third derivative of proportional variance wrt $\hat{y}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df3_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third derivative of combined variance wrt $\hat{y}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df2_dsigma2_add_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of additive variance wrt $\hat{y}^2$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df2_dsigma2_add_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of proportional variance wrt $\hat{y}^2$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df2_dsigma2_add_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of combined variance wrt $\hat{y}^2$ and $\sigma^2_{\text{add}}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df2_dsigma_prop_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of additive variance wrt $\hat{y}^2$ and $\sigma_{\text{prop}}$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df2_dsigma_prop_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of proportional variance wrt $\hat{y}^2$ and $\sigma_{\text{prop}}$: $4 \sigma_{\text{prop}}$."""
    return jnp.broadcast_to(4.0 * sigma_prop, jnp.shape(pred_y))


def d3R_df2_dsigma_prop_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of combined variance wrt $\hat{y}^2$ and $\sigma_{\text{prop}}$: $4 \sigma_{\text{prop}}$."""
    return jnp.broadcast_to(4.0 * sigma_prop, jnp.shape(pred_y))


def d3R_df_dsigma_prop2_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of additive variance wrt $\hat{y}$ and $\sigma_{\text{prop}}^2$: 0."""
    return jnp.zeros_like(pred_y)


def d3R_df_dsigma_prop2_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of proportional variance wrt $\hat{y}$ and $\sigma_{\text{prop}}^2$: $4 \hat{y}$."""
    return 4.0 * pred_y


def d3R_df_dsigma_prop2_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Third cross derivative of combined variance wrt $\hat{y}$ and $\sigma_{\text{prop}}^2$: $4 \hat{y}$."""
    return 4.0 * pred_y


def d2R_dsigma_prop2_additive(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of additive variance wrt $\sigma_{\text{prop}}^2$: 0."""
    return jnp.zeros_like(pred_y)


def d2R_dsigma_prop2_proportional(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = None,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of proportional variance wrt $\sigma_{\text{prop}}^2$: $2 \hat{y}^2$."""
    return 2.0 * (pred_y ** 2)


def d2R_dsigma_prop2_combined(
    pred_y: Union[Float[Array, "..."], np.ndarray],
    sigma2_add: Optional[Union[Float[Array, "..."], float]] = 0.0,
    sigma_prop: Optional[Union[Float[Array, "..."], float]] = 0.0,
) -> Union[Float[Array, "..."], np.ndarray]:
    r"""Second derivative of combined variance wrt $\sigma_{\text{prop}}^2$: $2 \hat{y}^2$."""
    return 2.0 * (pred_y ** 2)


ERROR_MODEL_REGISTRY = {
    "additive": (
        propagate_sigma2_additive,
        dR_df_additive,
        dR_dsigma2_add_additive,
        dR_dsigma_prop_additive,
        d2R_df2_additive,
        d2R_df_dsigma2_add_additive,
        d2R_df_dsigma_prop_additive,
        d3R_df3_additive,
        d3R_df2_dsigma2_add_additive,
        d3R_df2_dsigma_prop_additive,
        d3R_df_dsigma_prop2_additive,
        d2R_dsigma_prop2_additive,
    ),
    "proportional": (
        propagate_sigma2_proportional,
        dR_df_proportional,
        dR_dsigma2_add_proportional,
        dR_dsigma_prop_proportional,
        d2R_df2_proportional,
        d2R_df_dsigma2_add_proportional,
        d2R_df_dsigma_prop_proportional,
        d3R_df3_proportional,
        d3R_df2_dsigma2_add_proportional,
        d3R_df2_dsigma_prop_proportional,
        d3R_df_dsigma_prop2_proportional,
        d2R_dsigma_prop2_proportional,
    ),
    "combined": (
        propagate_sigma2_combined,
        dR_df_combined,
        dR_dsigma2_add_combined,
        dR_dsigma_prop_combined,
        d2R_df2_combined,
        d2R_df_dsigma2_add_combined,
        d2R_df_dsigma_prop_combined,
        d3R_df3_combined,
        d3R_df2_dsigma2_add_combined,
        d3R_df2_dsigma_prop_combined,
        d3R_df_dsigma_prop2_combined,
        d2R_dsigma_prop2_combined,
    ),
}


def get_error_model_functions(
    model_type: str = "combined",
    variance_floor: Optional[float] = None,
) -> Tuple[Callable, ...]:
    r"""Return (propagate_sigma2, dR_df, dR_dsigma2_add, dR_dsigma_prop, d2R_df2, d2R_df_dsigma2_add, d2R_df_dsigma_prop,
    d3R_df3, d3R_df2_dsigma2_add, d3R_df2_dsigma_prop, d3R_df_dsigma_prop2, d2R_dsigma_prop2) for given model type."""
    funcs = ERROR_MODEL_REGISTRY.get(model_type, ERROR_MODEL_REGISTRY["combined"])
    if model_type == "proportional":
        floor = variance_floor if variance_floor is not None else 1e-6
        prop_fn = partial(propagate_sigma2_proportional, eps_floor=floor)
        return (prop_fn, *funcs[1:])
    return funcs


def interaction_term_objective_passthrough(
    H_foce: Float[Array, "..."],
) -> Float[Array, ""]:
    r"""Passthrough function returning a zero scalar for the FOCE-I interaction penalty.

    Args:
        H_foce: Individual Hessian matrix or tensor of second derivatives.

    Returns:
        Scalar 0.0 as a placeholder interaction penalty.
    """
    return 0.0

def estimate_b_i_vmapped_focei_ift(
    initial_b_i_batch: Float[Array, "n_subjects n_etas"],
    padded_y_batch: List[Float[Array, "n_subjects n_timepoints"]],
    ode_t0_vals_batch: List[Float[Array, "n_subjects n_states"]],
    time_mask_y_batch: List[Bool[Array, "n_subjects n_timepoints"]],
    subject_coeff_w_fe: Float[Array, "n_subjects n_odes n_pop_coeffs"],
    sigma2_add: Float[Array, "n_odes"],
    sigma_prop: Float[Array, "n_odes"],
    omega2: Float[Array, "n_etas n_etas"],
    n_random_effects: int,
    compiled_ivp_solver: List[Callable],
    compiled_augdyn_ivp_solver: List[Callable],
    compiled_2ndorder_augdyn_ivp_solver: Any,
    pop_coeff_w_bi_idx: Int[Array, "n_etas"],
    use_surrogate_neg2ll: bool,
    interaction_term_objective: Callable,
    use_full_omega: bool,
    optimizer_inner_tol: float,
    estimate_safe_log_coeffs_inner: Callable,
    log_ode_coeff_extreme_upper_clip_inner: float,
    log_ode_coeff_extreme_lower_clip_inner: float,
    eta_for_log_scale_coeff_upper_clip: float,
    eta_for_log_scale_coeff_lower_clip: float,
    subject_idx: Int[Array, "n_subjects"],
    use_jax_debug_print: bool,
    subject_for_log_idx: Any,
    use_additive_sigma: bool,
    use_proportional_sigma: bool,
    dose_mass_batch: List[Float[Array, "n_subjects"]],
    subject_ode_active_status_batch: Bool[Array, "n_subjects n_odes"],
    use_focei: bool = True,
    reuse_omega_inversion: bool = True,
    next_occ_teval_idx: Optional[List[Int[Array, "..."]]] = None,
    subject_occ_active_status_per_ode: Optional[List[Bool[Array, "..."]]] = None,
    obs_error_group_idx_add_arr: Optional[List[Int[Array, "..."]]] = None,
    obs_error_group_idx_prop_arr: Optional[List[Int[Array, "..."]]] = None,
    n_error_groups_add: Optional[Tuple[int, ...]] = None,
    n_error_groups_prop: Optional[Tuple[int, ...]] = None,
    sigma_add_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    sigma_prop_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    propagate_sigma2_arr: Optional[Tuple[Callable, ...]] = None,
    dR_df_arr: Optional[Tuple[Callable, ...]] = None,
    dR_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None,
    dR_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None,
    publication_mode: bool = False,
    d2R_df2_arr: Optional[Tuple[Callable, ...]] = None,
    d2R_df_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None,
    d2R_df_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None,
    pop_coeff_w_iov_bi_idx: Optional[Int[Array, "..."]] = None,
    compiled_3rdorder_augdyn_ivp_solver: Any = None,
    bound_mode: str = "clip",
    bound_tau: float = 1.0,
    inner_newton_polish: bool = False,
    inner_gn_max_steps: int = 12,
    inner_polish_steps: int = 4,
    inner_grad_tol: float = 1e-8,
    inner_step_tol: float = 1e-8,
    **kwargs: Any,
) -> Tuple[Float[Array, "n_subjects n_etas"], Any]:
    r"""Estimate empirical Bayes estimates ($b_i$) for all subjects via vectorized inner optimization.

    Uses `jax.vmap` to solve the individual maximum a posteriori (MAP) random effects $b_i^*$
    for each subject independently. Implements a custom Vector-Jacobian Product (VJP) using the
    Implicit Function Theorem (IFT) on the stationarity condition $\nabla_{b_i} \ell_i(b_i^*, \theta) = 0$:

    $$\frac{\partial b_i^*}{\partial \theta} = - \left( \nabla_{b_i}^2 \ell_i \right)^{-1} \nabla_\theta \nabla_{b_i} \ell_i$$

    This eliminates the need to backpropagate through inner optimization loop unrolling.

    Parameters
    ----------
    initial_b_i_batch : Float[Array, "n_subjects n_etas"]
        Initial guess for individual random effects (typically zeros).
    padded_y_batch : List[Float[Array, "n_subjects n_timepoints"]]
        Padded observed dependent variables per ODE task.
    ode_t0_vals_batch : List[Float[Array, "n_subjects n_states"]]
        Initial state values at $t_0$ per ODE task.
    time_mask_y_batch : List[Bool[Array, "n_subjects n_timepoints"]]
        Observation masks per ODE task.
    subject_coeff_w_fe : Float[Array, "n_subjects n_odes n_pop_coeffs"]
        Structural log-parameters with fixed effects ($X_i \theta$).
    sigma2_add : Float[Array, "n_odes"]
        Additive residual variances.
    sigma_prop : Float[Array, "n_odes"]
        Proportional residual coefficients.
    omega2 : Float[Array, "n_etas n_etas"]
        Random effect covariance matrix $\Omega$.
    n_random_effects : int
        Number of random effects per individual.
    use_focei : bool, default=True
        Whether interaction terms are included in inner optimization.

    Returns
    -------
    Tuple[Float[Array, "n_subjects n_etas"], Any]
        - Estimated empirical Bayes estimates $b_i^*$ across all subjects.
        - Solver diagnostic bundle.
    """
    print('Compiling `estimate_b_i_vmapped` with custom VJP')

    if propagate_sigma2_arr is None:
        propagate_sigma2_arr = tuple(propagate_sigma2_combined for _ in compiled_ivp_solver)
    if dR_df_arr is None:
        dR_df_arr = tuple(dR_df_combined for _ in compiled_ivp_solver)
    if dR_dsigma2_add_arr is None:
        dR_dsigma2_add_arr = tuple(dR_dsigma2_add_combined for _ in compiled_ivp_solver)
    if dR_dsigma_prop_arr is None:
        dR_dsigma_prop_arr = tuple(dR_dsigma_prop_combined for _ in compiled_ivp_solver)
    if d2R_df2_arr is None:
        d2R_df2_arr = tuple(d2R_df2_combined for _ in compiled_ivp_solver)
    if d2R_df_dsigma2_add_arr is None:
        d2R_df_dsigma2_add_arr = tuple(d2R_df_dsigma2_add_combined for _ in compiled_ivp_solver)
    if d2R_df_dsigma_prop_arr is None:
        d2R_df_dsigma_prop_arr = tuple(d2R_df_dsigma_prop_combined for _ in compiled_ivp_solver)

    # Vmap the single-subject optimization function with the custom VJP.
    # `in_axes` specifies which arguments to map over (0) vs. broadcast (None).

    #@jax.jit
    def estimate_single_b_i_impl(
        initial_b_i,
        padded_y_i,
        subject_coeff_w_fe_i,
        ode_t0_i,
        time_mask_y_i,
        subject_idx_i,
        dose_mass_i,
        subject_ode_active_status_i,
        group_idx_add_i,
        group_idx_prop_i,
        # Shared parameters we want to differentiate with respect to
        sigma2_add,
        sigma_prop,
        omega2,
        # Other static arguments
        pop_coeff_w_bi_idx,
        pop_coeff_w_iov_bi_idx=None,
        skip_inner_opt: bool = False,
    ):
        """The implementation of the optimization for one subject."""

        # Precompute inner inv_omega2 and log_det_omega2 once per subject using stop_gradient (Option A)
        if reuse_omega_inversion:
            omega2_stopped = jax.lax.stop_gradient(omega2)
            L_omega2_inner, _ = jax.scipy.linalg.cho_factor(omega2_stopped, lower=True)
            log_det_omega2_inner = 2.0 * jnp.sum(jnp.log(jnp.diag(L_omega2_inner)))
            identity_omega = jnp.eye(omega2_stopped.shape[0], dtype=omega2_stopped.dtype)
            inv_omega2_inner = jax.scipy.linalg.cho_solve((L_omega2_inner, True), identity_omega)
        else:
            inv_omega2_inner = None
            log_det_omega2_inner = None

        use_jaxopt = False

        if next_occ_teval_idx is not None:
            next_occ_teval_idx_i = [idx[subject_idx_i] for idx in next_occ_teval_idx]
            occ_active_i = [m[subject_idx_i] for m in subject_occ_active_status_per_ode]
        else:
            next_occ_teval_idx_i = None
            occ_active_i = None

        # -------------------------------------------------------------------------
        # Pre-Gather Error Variances for Inner Optimization (Per-Subject)
        #
        # For group-stratified residual error models, each timepoint t observes a variance
        # indexed by group level g = group_idx[t]. To keep the inner optimization loop
        # (FOCE_inner_loss_fn / L-BFGS-B / Optimistix) fast and branch-free, we pre-gather
        # the (N_timepoints,) variance arrays for each ODE compartment ONCE per subject here.
        #
        # Inactive / padded timepoints (where g < 0) are clamped to 0.0, which are later
        # masked out by time_mask_y. When the error is not grouped (scalar/unstratified),
        # the scalar is passed directly to avoid array overhead.
        # -------------------------------------------------------------------------
        s2_add_i_list = []
        s_prop_i_list = []
        for ode_idx in range(len(compiled_ivp_solver)):
            ode_i_sigma2_add = sigma2_add[ode_idx]
            ode_i_sigma_prop = sigma_prop[ode_idx]
            if group_idx_add_i is not None and ode_idx < len(group_idx_add_i) and group_idx_add_i[ode_idx] is not None:
                g_add = group_idx_add_i[ode_idx]
                s2_vec = jnp.atleast_1d(ode_i_sigma2_add)
                s2_add_i = jnp.where(g_add >= 0, s2_vec[jnp.maximum(g_add, 0)], 0.0) if s2_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
            else:
                s2_add_i = ode_i_sigma2_add
            s2_add_i_list.append(s2_add_i)

            if group_idx_prop_i is not None and ode_idx < len(group_idx_prop_i) and group_idx_prop_i[ode_idx] is not None:
                g_prop = group_idx_prop_i[ode_idx]
                sp_vec = jnp.atleast_1d(ode_i_sigma_prop)
                s_prop_i = jnp.where(g_prop >= 0, sp_vec[jnp.maximum(g_prop, 0)], 0.0) if sp_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
            else:
                s_prop_i = ode_i_sigma_prop
            s_prop_i_list.append(s_prop_i)

        if skip_inner_opt:
            estimated_b_i = initial_b_i
            is_unconverged = jnp.asarray(False, dtype=jnp.bool_)
            inner_num_steps = jnp.asarray(0, dtype=jnp.int32)
        elif use_jaxopt:
            obj_fn = lambda b_i: FOCE_inner_loss_fn(
                b_i=b_i,
                padded_y_i=padded_y_i,
                subject_coeff_w_fe_i=subject_coeff_w_fe_i,
                sigma2_add=tuple(s2_add_i_list),
                sigma_prop=tuple(s_prop_i_list),
                omega2=omega2,
                ode_t0_val_i=ode_t0_i,
                time_mask_y_i=time_mask_y_i,
                n_random_effects=n_random_effects,
                compiled_ivp_solver=compiled_ivp_solver,
                pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
                use_surrogate_neg2ll=use_surrogate_neg2ll,
                estimate_safe_log_coeffs_inner=estimate_safe_log_coeffs_inner,

                log_ode_coeff_extreme_upper_clip=log_ode_coeff_extreme_upper_clip_inner,
                log_ode_coeff_extreme_lower_clip=log_ode_coeff_extreme_lower_clip_inner,
                eta_for_log_scale_coeff_upper_clip=eta_for_log_scale_coeff_upper_clip,
                eta_for_log_scale_coeff_lower_clip=eta_for_log_scale_coeff_lower_clip,

                subject_idx_i=subject_idx_i,
                use_jax_debug_print=use_jax_debug_print,
                subject_for_log_idx=subject_for_log_idx,

                optimistix_inner_opt=False,
                inv_omega2=inv_omega2_inner,
                log_det_omega2=log_det_omega2_inner,
                next_occ_teval_idx_i=next_occ_teval_idx_i,
                occ_active_i=occ_active_i,
                propagate_sigma2_arr=propagate_sigma2_arr,
                pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
            )
            b_i_lower_bound = -8
            b_i_upper_bound = 8
            bounds_b_i = (b_i_lower_bound * jnp.ones_like(initial_b_i),
                    b_i_upper_bound * jnp.ones_like(initial_b_i))
            solver = jaxopt.LBFGSB(
                fun=obj_fn,
                tol=optimizer_inner_tol,
                maxiter=int(kwargs["inner_optimizer_maxiter"]) if kwargs.get("inner_optimizer_maxiter") is not None else 500,
            )
            solution = solver.run(initial_b_i,
                                bounds = bounds_b_i
                            )
            estimated_b_i = solution.params
            s_history = solution.state.s_history
            y_history = solution.state.y_history

        else:
            def inner_loss_for_optx(b_i, args):
                # Unpack the static arguments
                (padded_y_i, subject_coeff_w_fe_i, s2_add_args, s_prop_args, omega2,
                ode_t0_i, time_mask_y_i, subject_idx_i, n_random_effects,
                compiled_ivp_solver, pop_coeff_w_bi_idx, pop_coeff_w_iov_bi_idx_arg,
                use_surrogate_neg2ll, estimate_safe_log_coeffs_inner,
                inv_omega2_arg, log_det_omega2_arg) = args

                # Call your original loss function
                return FOCE_inner_loss_fn(
                    b_i=b_i, #shared across ODES shape: (n_eta)
                    padded_y_i=padded_y_i, #one set of y_i per ode, list n_ode log, each entry with shape (ode_i_global_n_timepoints)
                    subject_coeff_w_fe_i=subject_coeff_w_fe_i, #shape (n_ode, n_fixed_effects)
                    sigma2_add=s2_add_args, # per-ODE timepoint arrays or scalars
                    sigma_prop=s_prop_args, # per-ODE timepoint arrays or scalars
                    omega2=omega2,
                    ode_t0_val_i=ode_t0_i,
                    time_mask_y_i=time_mask_y_i,
                    n_random_effects=n_random_effects,
                    compiled_ivp_solver=compiled_ivp_solver,
                    pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
                    use_surrogate_neg2ll=use_surrogate_neg2ll,
                    estimate_safe_log_coeffs_inner=estimate_safe_log_coeffs_inner,

                    log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
                    log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
                    eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
                    eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

                    subject_idx_i=subject_idx_i,
                    use_jax_debug_print = use_jax_debug_print,
                    subject_for_log_idx = subject_for_log_idx,
                    dose_mass_i=dose_mass_i,

                    subject_ode_active_status_i=subject_ode_active_status_i,

                    optimistix_inner_opt=True,
                    inv_omega2=inv_omega2_arg,
                    log_det_omega2=log_det_omega2_arg,
                    next_occ_teval_idx_i=next_occ_teval_idx_i,
                    occ_active_i=occ_active_i,
                    propagate_sigma2_arr=propagate_sigma2_arr,
                    pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx_arg,
                    bound_mode=bound_mode,
                    bound_tau=bound_tau,
                )
            optx_args = (
                padded_y_i, subject_coeff_w_fe_i, tuple(s2_add_i_list), tuple(s_prop_i_list), omega2,
                ode_t0_i, time_mask_y_i, subject_idx_i, n_random_effects,
                compiled_ivp_solver, pop_coeff_w_bi_idx, pop_coeff_w_iov_bi_idx,
                use_surrogate_neg2ll, estimate_safe_log_coeffs_inner,
                inv_omega2_inner, log_det_omega2_inner
            )
            root_find = False
            inner_rtol_kw = kwargs.get("optimizer_inner_rtol", None)
            inner_atol_kw = kwargs.get("optimizer_inner_atol", None)
            inner_maxiter_kw = kwargs.get("inner_optimizer_maxiter", None)
            eff_inner_rtol = float(inner_rtol_kw) if inner_rtol_kw is not None else float(optimizer_inner_tol)
            eff_inner_atol = float(inner_atol_kw) if inner_atol_kw is not None else float(optimizer_inner_tol)
            solver = optx.LBFGS(rtol=eff_inner_rtol, atol=eff_inner_atol)
            if root_find:
                grad_fn = jax.grad(inner_loss_for_optx)

                sol = optx.root_find(grad_fn, solver, initial_b_i, args = optx_args)
            else:
                optx_min_kwargs: Dict[str, Any] = {"throw": False}
                if inner_maxiter_kw is not None:
                    optx_min_kwargs["max_steps"] = int(inner_maxiter_kw)
                sol = optx_minimize(inner_loss_for_optx, solver, initial_b_i, args = optx_args, **optx_min_kwargs)

            is_unconverged = (sol.result != optx.RESULTS.successful)
            estimated_b_i = sol.value
            inner_num_steps = jnp.asarray(sol.stats.get("num_steps", 0), dtype=jnp.int32)
            if use_jax_debug_print:
                jax.debug.print("""
Subject {subject_idx_i}:

estimated_b_i (b_i_for_pred):
{estimated_b_i}

status_code:
{status_code}

is_converged"
{is_unconverged}

subject_coeff_w_fe_i:
{subject_coeff_w_fe_i}

pop_coeff_w_bi_idx:
{pop_coeff_w_bi_idx}



""",
                            subject_idx_i = subject_idx_i,
                            estimated_b_i = estimated_b_i,
                            status_code = sol.result,
                            subject_coeff_w_fe_i = subject_coeff_w_fe_i,
                            pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,
                            is_unconverged = is_unconverged



                            )

        # --- Hessian and Higher-Order Sensitivity Solvers ---
        has_2ndorder = (
            compiled_2ndorder_augdyn_ivp_solver is not None
            and len(compiled_2ndorder_augdyn_ivp_solver) > 0
            and compiled_2ndorder_augdyn_ivp_solver[0] is not None
        )
        has_3rdorder = (
            compiled_3rdorder_augdyn_ivp_solver is not None
            and len(compiled_3rdorder_augdyn_ivp_solver) > 0
            and compiled_3rdorder_augdyn_ivp_solver[0] is not None
        )

        def predict_fn(b_i_for_pred):
            log_coeffs = _assemble_single_subject_log_coeffs(
                subject_coeff_w_fe_i=subject_coeff_w_fe_i,
                b_i=b_i_for_pred,
                pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
                pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                occ_active_i=occ_active_i,
            )

            log_coeffs = _apply_bounds(
                log_coeffs,
                log_ode_coeff_extreme_lower_clip_inner,
                log_ode_coeff_extreme_upper_clip_inner,
                bound_mode=bound_mode,
                bound_tau=bound_tau,
            )
            model_coeffs_i = jnp.exp(log_coeffs)
            is_bad_state = jnp.any(~jnp.isfinite(model_coeffs_i)) | jnp.any(model_coeffs_i < 1e-9)

            list_padded_pred_conc = []
            list_J_conc = []
            list_H_conc = []
            list_T_conc = []
            list_model_coeffs_i = []

            for ode_idx in range(len(compiled_ivp_solver)):

                ode_i_subject_is_active_tracer = subject_ode_active_status_i[ode_idx]

                target_y_shape = padded_y_i[ode_idx].shape
                n_t = target_y_shape[0]
                coeffs_for_ode = model_coeffs_i[:, ode_idx, :] if model_coeffs_i.ndim == 3 else (model_coeffs_i[ode_idx, :] if model_coeffs_i.ndim >= 2 else model_coeffs_i)
                n_theta_i = (coeffs_for_ode.shape[0] * coeffs_for_ode.shape[1]) if (coeffs_for_ode.ndim == 2 and subject_coeff_w_fe_i.ndim == 3 and (has_2ndorder or has_3rdorder)) else coeffs_for_ode.shape[-1]

                def compute_inactive_ode_zeros(operands):
                    z_pred = jnp.zeros(target_y_shape, dtype=jnp.float64)
                    z_J = {
                        "J_conc_wrt_eta": jnp.zeros((n_t, n_random_effects), dtype=jnp.float64),
                        "J_conc_wrt_theta": jnp.zeros((n_t, n_theta_i), dtype=jnp.float64)
                    }
                    z_H = {
                        "H_conc_wrt_eta": jnp.zeros((n_t, n_random_effects, n_random_effects), dtype=jnp.float64),
                        "H_conc_wrt_eta_theta": jnp.zeros((n_t, n_random_effects, n_theta_i), dtype=jnp.float64),
                        "H_conc_wrt_theta": jnp.zeros((n_t, n_theta_i, n_theta_i), dtype=jnp.float64),
                    }
                    z_T = {
                        "T_conc_wrt_eta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_random_effects), dtype=jnp.float64),
                        "T_conc_wrt_eta_eta_theta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_theta_i), dtype=jnp.float64),
                        "T_conc_wrt_eta_theta_theta": jnp.zeros((n_t, n_random_effects, n_theta_i, n_theta_i), dtype=jnp.float64),
                        "T_conc_wrt_theta": jnp.zeros((n_t, n_theta_i, n_theta_i, n_theta_i), dtype=jnp.float64),
                    }
                    z_coeffs = jnp.zeros_like(coeffs_for_ode)
                    return (z_pred, z_J, z_H, z_T, z_coeffs)

                def compute_active_ode_augdyn(operands):
                    (_ode_i_t0_i,
                     _ode_i_model_coeffs_i,
                     _ode_i_dose_mass_i
                     ) = operands
                    if has_3rdorder:
                        _solver_3rd = compiled_3rdorder_augdyn_ivp_solver[ode_idx]
                        if next_occ_teval_idx_i is not None and next_occ_teval_idx_i[ode_idx] is not None:
                            padded_full_preds, padded_pred_conc, J_full, J_conc, H_conc, T_conc = _solver_3rd(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i,
                                next_occ_teval_idx_i[ode_idx],
                                occ_active_i[ode_idx],
                            )
                        else:
                            padded_full_preds, padded_pred_conc, J_full, J_conc, H_conc, T_conc = _solver_3rd(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i
                            )
                    elif has_2ndorder:
                        _solver_2nd = compiled_2ndorder_augdyn_ivp_solver[ode_idx]
                        if next_occ_teval_idx_i is not None and next_occ_teval_idx_i[ode_idx] is not None:
                            padded_full_preds, padded_pred_conc, J_full, J_conc, H_conc = _solver_2nd(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i,
                                next_occ_teval_idx_i[ode_idx],
                                occ_active_i[ode_idx],
                            )
                        else:
                            padded_full_preds, padded_pred_conc, J_full, J_conc, H_conc = _solver_2nd(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i
                            )
                        T_conc = {
                            "T_conc_wrt_eta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_random_effects), dtype=jnp.float64),
                            "T_conc_wrt_eta_eta_theta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_theta_i), dtype=jnp.float64),
                            "T_conc_wrt_eta_theta_theta": jnp.zeros((n_t, n_random_effects, n_theta_i, n_theta_i), dtype=jnp.float64),
                            "T_conc_wrt_theta": jnp.zeros((n_t, n_theta_i, n_theta_i, n_theta_i), dtype=jnp.float64),
                        }
                    else:
                        _ode_i_augdyn_ivp_solver = compiled_augdyn_ivp_solver[ode_idx]
                        if next_occ_teval_idx_i is not None and next_occ_teval_idx_i[ode_idx] is not None:
                            padded_full_preds, padded_pred_conc, J_full, J_conc = _ode_i_augdyn_ivp_solver(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i,
                                next_occ_teval_idx_i[ode_idx],
                                occ_active_i[ode_idx],
                            )
                        else:
                            padded_full_preds, padded_pred_conc, J_full, J_conc = _ode_i_augdyn_ivp_solver(
                                _ode_i_t0_i,
                                _ode_i_model_coeffs_i,
                                _ode_i_dose_mass_i
                            )
                        H_conc = {
                            "H_conc_wrt_eta": jnp.zeros((n_t, n_random_effects, n_random_effects), dtype=jnp.float64),
                            "H_conc_wrt_eta_theta": jnp.zeros((n_t, n_random_effects, n_theta_i), dtype=jnp.float64),
                            "H_conc_wrt_theta": jnp.zeros((n_t, n_theta_i, n_theta_i), dtype=jnp.float64),
                        }
                        T_conc = {
                            "T_conc_wrt_eta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_random_effects), dtype=jnp.float64),
                            "T_conc_wrt_eta_eta_theta": jnp.zeros((n_t, n_random_effects, n_random_effects, n_theta_i), dtype=jnp.float64),
                            "T_conc_wrt_eta_theta_theta": jnp.zeros((n_t, n_random_effects, n_theta_i, n_theta_i), dtype=jnp.float64),
                            "T_conc_wrt_theta": jnp.zeros((n_t, n_theta_i, n_theta_i, n_theta_i), dtype=jnp.float64),
                        }
                    return padded_pred_conc, J_conc, H_conc, T_conc, _ode_i_model_coeffs_i

                operand_tuple = (
                    ode_t0_i[ode_idx],
                    coeffs_for_ode,
                    dose_mass_i[ode_idx]
                )

                (_ode_i_padded_pred_conc,
                 _ode_i_J_conc,
                 _ode_i_H_conc,
                 _ode_i_T_conc,
                 _ode_i_model_coeffs_i) = jax.lax.cond(
                    ode_i_subject_is_active_tracer,
                    compute_active_ode_augdyn,
                    compute_inactive_ode_zeros,
                    operand_tuple
                )
                list_padded_pred_conc.append(_ode_i_padded_pred_conc)
                list_J_conc.append(_ode_i_J_conc)
                list_H_conc.append(_ode_i_H_conc)
                list_T_conc.append(_ode_i_T_conc)
                list_model_coeffs_i.append(_ode_i_model_coeffs_i)

            return list_padded_pred_conc, list_J_conc, list_H_conc, list_T_conc, list_model_coeffs_i

        if skip_inner_opt:
            final_inner_loss_value = jnp.asarray(0.0, dtype=omega2.dtype)
        elif use_jaxopt:
            final_inner_loss_value = obj_fn(estimated_b_i)
        else:
            final_inner_loss_value = inner_loss_for_optx(estimated_b_i, args = optx_args)

        list_padded_pred_conc, list_J_conc, list_H_conc, list_T_conc, model_coeffs_at_opt = predict_fn(estimated_b_i)
        bwd_storage = {
            'residuals_masked': [],
            'sigma2_combined': [],
            'inv_sigma2_combined': [],
            'J_conc_masked': [],
            'c_eta_eta': [],
            'dR_df': [],
            'padded_pred_conc_masked': [],
            'group_idx_add': [],
            'group_idx_prop': [],
            's2_add_t': [],
            's_prop_t': [],
            'is_unconverged': None,
            'has_2ndorder': (has_2ndorder or has_3rdorder),
            'has_3rdorder': has_3rdorder,
            'H_true_bb': None,
            'H_conc_wrt_eta_masked': [],
            'H_conc_wrt_eta_theta_masked': [],
            'T_conc_wrt_eta_masked': [],
            'T_conc_wrt_eta_eta_theta_masked': [],
            'g_y_t': [],
            'w_obs_t': [],
        }

        H_data_total = jnp.zeros((n_random_effects, n_random_effects))
        H_extra_total = jnp.zeros((n_random_effects, n_random_effects))
        H_true_bb_total = jnp.zeros((n_random_effects, n_random_effects))

        for ode_idx in range(len(compiled_ivp_solver)):
            _ode_i_is_active = subject_ode_active_status_i[ode_idx]
            _ode_i_mask_y_i = time_mask_y_i[ode_idx]
            _ode_i_y_i = padded_y_i[ode_idx]
            _ode_i_sigma_prop = s_prop_i_list[ode_idx]
            _ode_i_sigma2_add = s2_add_i_list[ode_idx]
            g_add = group_idx_add_i[ode_idx] if group_idx_add_i is not None and ode_idx < len(group_idx_add_i) else None
            g_prop = group_idx_prop_i[ode_idx] if group_idx_prop_i is not None and ode_idx < len(group_idx_prop_i) else None

            _ode_i_mask_y_i = jnp.where(_ode_i_is_active, _ode_i_mask_y_i, 0.0)

            _ode_i_padded_pred_conc = list_padded_pred_conc[ode_idx]
            _ode_i_J_conc = list_J_conc[ode_idx]

            pred_conc_masked_i = jnp.where(_ode_i_mask_y_i, _ode_i_padded_pred_conc, 0.0)
            residuals_masked_i = jnp.where(_ode_i_mask_y_i, _ode_i_y_i - _ode_i_padded_pred_conc, 0.0)

            _ode_i_propagate_sigma2 = propagate_sigma2_arr[ode_idx]
            _ode_i_dR_df = dR_df_arr[ode_idx]

            sigma2_combined = _ode_i_propagate_sigma2(pred_conc_masked_i, _ode_i_sigma2_add, _ode_i_sigma_prop)
            inv_sigma2_combined_i = jnp.where(_ode_i_mask_y_i, 1.0 / sigma2_combined, 0.0)

            J_conc_wrt_eta = _ode_i_J_conc['J_conc_wrt_eta']
            J_conc_wrt_eta_masked = J_conc_wrt_eta * _ode_i_mask_y_i[:, None]

            J_conc_wrt_theta = _ode_i_J_conc['J_conc_wrt_theta']
            J_conc_wrt_theta_masked = J_conc_wrt_theta * _ode_i_mask_y_i[:, None]

            H_data_i = 2 * (J_conc_wrt_eta_masked.T @ (inv_sigma2_combined_i[:, None] * J_conc_wrt_eta_masked))
            dR_df = _ode_i_dR_df(pred_conc_masked_i, _ode_i_sigma2_add, _ode_i_sigma_prop)

            if use_focei:
                dR_deta_i = dR_df[:, None] * J_conc_wrt_eta_masked
                c_eta_eta_i = dR_deta_i * inv_sigma2_combined_i[:, None] # Element-wise
                H_extra_i = c_eta_eta_i.T @ c_eta_eta_i
            else:
                dR_deta_i = 0.0
                c_eta_eta_i = 0.0
                H_extra_i = 0.0

            H_data_total += jnp.where(_ode_i_is_active, H_data_i, 0.0)
            H_extra_total += jnp.where(_ode_i_is_active, H_extra_i, 0.0)

            if has_2ndorder:
                _ode_i_H_conc = list_H_conc[ode_idx]
                H_conc_wrt_eta = _ode_i_H_conc['H_conc_wrt_eta']
                H_conc_wrt_eta_masked = H_conc_wrt_eta * _ode_i_mask_y_i[:, None, None]
                H_conc_wrt_eta_theta = _ode_i_H_conc['H_conc_wrt_eta_theta']
                H_conc_wrt_eta_theta_masked = H_conc_wrt_eta_theta * _ode_i_mask_y_i[:, None, None]

                _ode_i_d2R_df2 = d2R_df2_arr[ode_idx]
                d2R_df2 = _ode_i_d2R_df2(pred_conc_masked_i, _ode_i_sigma2_add, _ode_i_sigma_prop)
                A_t = inv_sigma2_combined_i - (residuals_masked_i ** 2) * (inv_sigma2_combined_i ** 2)
                g_y_t = -2.0 * residuals_masked_i * inv_sigma2_combined_i + A_t * dR_df
                g_y_t = jnp.where(_ode_i_mask_y_i, g_y_t, 0.0)

                w_obs_t = (
                    2.0 * inv_sigma2_combined_i
                    + 4.0 * residuals_masked_i * dR_df * (inv_sigma2_combined_i ** 2)
                    + (2.0 * (residuals_masked_i ** 2) * (inv_sigma2_combined_i ** 3) - (inv_sigma2_combined_i ** 2)) * (dR_df ** 2)
                    + A_t * d2R_df2
                )
                w_obs_t = jnp.where(_ode_i_mask_y_i, w_obs_t, 0.0)

                H_true_bb_i = (
                    J_conc_wrt_eta_masked.T @ (w_obs_t[:, None] * J_conc_wrt_eta_masked)
                    + jnp.einsum('t, tij -> ij', g_y_t, H_conc_wrt_eta_masked)
                )
                H_true_bb_total += jnp.where(_ode_i_is_active, H_true_bb_i, 0.0)
                bwd_storage['H_conc_wrt_eta_masked'].append(H_conc_wrt_eta_masked)
                bwd_storage['H_conc_wrt_eta_theta_masked'].append(H_conc_wrt_eta_theta_masked)
                bwd_storage['g_y_t'].append(g_y_t)
                bwd_storage['w_obs_t'].append(w_obs_t)
            else:
                bwd_storage['H_conc_wrt_eta_masked'].append(None)
                bwd_storage['H_conc_wrt_eta_theta_masked'].append(None)
                bwd_storage['g_y_t'].append(None)
                bwd_storage['w_obs_t'].append(None)

            if has_3rdorder:
                _ode_i_T_conc = list_T_conc[ode_idx]
                T_conc_wrt_eta = _ode_i_T_conc['T_conc_wrt_eta']
                T_conc_wrt_eta_masked = T_conc_wrt_eta * _ode_i_mask_y_i[:, None, None, None]
                T_conc_wrt_eta_eta_theta = _ode_i_T_conc['T_conc_wrt_eta_eta_theta']
                T_conc_wrt_eta_eta_theta_masked = T_conc_wrt_eta_eta_theta * _ode_i_mask_y_i[:, None, None, None]
                bwd_storage['T_conc_wrt_eta_masked'].append(T_conc_wrt_eta_masked)
                bwd_storage['T_conc_wrt_eta_eta_theta_masked'].append(T_conc_wrt_eta_eta_theta_masked)
            else:
                dummy_T_eta = jnp.zeros((_ode_i_mask_y_i.shape[0], n_random_effects, n_random_effects, n_random_effects), dtype=jnp.float64)
                dummy_T_eta_theta = jnp.zeros((_ode_i_mask_y_i.shape[0], n_random_effects, n_random_effects, J_conc_wrt_theta.shape[-1]), dtype=jnp.float64)
                bwd_storage['T_conc_wrt_eta_masked'].append(dummy_T_eta)
                bwd_storage['T_conc_wrt_eta_eta_theta_masked'].append(dummy_T_eta_theta)

            bwd_storage['residuals_masked'].append(residuals_masked_i)
            bwd_storage['sigma2_combined'].append(sigma2_combined)
            bwd_storage['inv_sigma2_combined'].append(inv_sigma2_combined_i)
            bwd_storage['J_conc_masked'].append({
                'J_conc_wrt_eta_masked': J_conc_wrt_eta_masked,
                'J_conc_wrt_theta_masked': J_conc_wrt_theta_masked
            })
            bwd_storage['c_eta_eta'].append(c_eta_eta_i)
            bwd_storage['dR_df'].append(dR_df)
            bwd_storage['padded_pred_conc_masked'].append(pred_conc_masked_i)
            bwd_storage['group_idx_add'].append(g_add)
            bwd_storage['group_idx_prop'].append(g_prop)
            bwd_storage['s2_add_t'].append(_ode_i_sigma2_add)
            bwd_storage['s_prop_t'].append(_ode_i_sigma_prop)


        # GN Approx of H_conc_wrt_eta (reuse precomputed inv_omega2_inner if available)
        if inv_omega2_inner is not None:
            inv_omega2 = inv_omega2_inner
        else:
            L_omega, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
            identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
            inv_omega2 = jax.scipy.linalg.cho_solve((L_omega, True), identity)
        H_prior = 2 * inv_omega2
        H_eta_wrt_eta_masked = H_data_total + H_prior + H_extra_total
        if has_2ndorder:
            H_true_bb_total = H_true_bb_total + 2.0 * inv_omega2
            bwd_storage['H_true_bb'] = H_true_bb_total
        bwd_storage['is_unconverged'] = is_unconverged
        bwd_storage['num_steps'] = inner_num_steps if 'inner_num_steps' in locals() else jnp.asarray(0, dtype=jnp.int32)

        return (estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage,
                inv_omega2,
                )

    def _estimate_single_b_i_fwd(*args):
        # args now only contains the 9 JAX array arguments
        outputs = estimate_single_b_i_impl(*args)
        (estimated_b_i,
         H_eta_wrt_eta_masked,
         final_inner_loss,
         bwd_storage,
         inv_omega2,
         ) = outputs

        list_J_conc_wrt_eta_masked = [
            item['J_conc_wrt_eta_masked'] for item in bwd_storage['J_conc_masked']
        ]
        list_J_conc_wrt_theta_masked = [
            item['J_conc_wrt_theta_masked'] for item in bwd_storage['J_conc_masked']
        ]
        list_H_conc_wrt_eta_masked = bwd_storage['H_conc_wrt_eta_masked']
        list_H_conc_wrt_eta_theta_masked = bwd_storage['H_conc_wrt_eta_theta_masked']
        list_T_conc_wrt_eta_masked = bwd_storage['T_conc_wrt_eta_masked']
        list_T_conc_wrt_eta_eta_theta_masked = bwd_storage['T_conc_wrt_eta_eta_theta_masked']

        fwd_output = (
            estimated_b_i,
            H_eta_wrt_eta_masked,
            final_inner_loss,
            bwd_storage['is_unconverged'],
            list_J_conc_wrt_eta_masked,
            list_J_conc_wrt_theta_masked,
            list_H_conc_wrt_eta_masked,
            list_H_conc_wrt_eta_theta_masked,
            list_T_conc_wrt_eta_masked,
            list_T_conc_wrt_eta_eta_theta_masked,
            bwd_storage['num_steps'],
        )
        residuals = (estimated_b_i,
                     H_eta_wrt_eta_masked,
                     bwd_storage,
                     inv_omega2,
                     ) + args
        return fwd_output, residuals

    def _estimate_single_b_i_bwd(residuals, g):
        # =========================================================================
        # 1. UNPACKING STATE & GRADIENTS
        # residuals: Cached states from the converged inner optimization (forward pass).
        # g: Upstream gradients from the outer objective (e.g., population likelihood).
        #    g_b_i is ∂L_outer / ∂η_i*
        # =========================================================================
        estimated_b_i, H_eta_wrt_eta_masked, bwd_storage, inv_omega2, initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i, subject_idx_i, dose_mass_i, subject_ode_active_status_i, group_idx_add_i, group_idx_prop_i, sigma2_add, sigma_prop, omega2, pop_coeff_w_bi_idx, *extra_res = residuals
        g_b_i, g_H_foce, g_loss, g_unconverged, *g_rest = g

        # Regularize the inner FOCE Hessian (H_ηη) to ensure positive-definiteness
        # and invertibility for the IFT linear solve.
        has_2ndorder = bwd_storage.get('has_2ndorder', False)
        if has_2ndorder and bwd_storage.get('H_true_bb') is not None:
            H_ift = bwd_storage['H_true_bb']
        else:
            lambda_regularization = 1e-06
            H_ift = H_eta_wrt_eta_masked + lambda_regularization * jnp.eye(H_eta_wrt_eta_masked.shape[0])

        # =========================================================================
        # 2. THE BLONDEL IFT SOLVE (raw SPD solve with Jacobi+eigh XLA fallback)
        # v = [∇²_ηη l_i]⁻¹ * (∂L / ∂η_i*)
        # =========================================================================
        v_raw = jax.scipy.linalg.solve(H_ift, g_b_i, assume_a='pos')
        v = jax.lax.cond(
            jnp.all(jnp.isfinite(v_raw)),
            lambda x: x,
            lambda _: _safe_spd_solve(H_ift, g_b_i, eps_eig=1e-6),
            v_raw,
        )
        ode_bad_state_list = [jnp.any(~jnp.isfinite(H_ift)) | jnp.any(~jnp.isfinite(v)), bwd_storage['is_unconverged']]
        grad_subj_coeff_w_fe_list = []
        grad_sigma2_add_list = []
        grad_sigma_prop_list = []
        n_odes = len(bwd_storage['residuals_masked'])

        # Iterate over observation types / ODE blocks
        for ode_idx in range(n_odes):
            is_active = subject_ode_active_status_i[ode_idx]

            # J_conc_wrt_eta_masked: S^η (Sensitivities wrt random effects) -> Almquist Eq. 32
            # J_conc_wrt_theta_masked: S^θ (Sensitivities wrt fixed effects)
            J_conc_masked = bwd_storage['J_conc_masked'][ode_idx]
            J_conc_wrt_eta_masked = J_conc_masked['J_conc_wrt_eta_masked']
            J_conc_wrt_theta_masked = J_conc_masked['J_conc_wrt_theta_masked']

            residuals_masked = bwd_storage['residuals_masked'][ode_idx]
            sigma2_combined = bwd_storage['sigma2_combined'][ode_idx]
            inv_sigma2_combined = bwd_storage['inv_sigma2_combined'][ode_idx] # R⁻¹
            c_eta_eta = bwd_storage['c_eta_eta'][ode_idx] # R⁻¹ * ∂R/∂η
            dR_df = bwd_storage['dR_df'][ode_idx] # ∂R/∂ŷ
            padded_pred_conc_masked = bwd_storage['padded_pred_conc_masked'][ode_idx]
            ode_i_sigma_prop_t = bwd_storage['s_prop_t'][ode_idx]
            ode_i_sigma2_add_t = bwd_storage['s2_add_t'][ode_idx]
            ode_i_dR_dsigma2_add = dR_dsigma2_add_arr[ode_idx]
            ode_i_dR_dsigma_prop = dR_dsigma_prop_arr[ode_idx]
            ode_i_d2R_df_dsigma2_add = d2R_df_dsigma2_add_arr[ode_idx]
            ode_i_d2R_df_dsigma_prop = d2R_df_dsigma_prop_arr[ode_idx]
            delta_y_hat = J_conc_wrt_eta_masked @ v

            # =========================================================================
            # 3. GAUSS-NEWTON CROSS HESSIAN (FIXED EFFECTS)
            # Note the `2 *` multiplier: NONMEM OFV is defined as -2 log(L).
            # The derivative of (y-ŷ)ᵀ R⁻¹ (y-ŷ) yields a factor of 2.
            # H_GN = 2 * J_ηᵀ * R⁻¹ * J_θ
            # =========================================================================
            H_eta_theta_GN = 2 * (J_conc_wrt_eta_masked.T @ (inv_sigma2_combined[:, None] * J_conc_wrt_theta_masked))

            is_bad_state = jnp.any(~jnp.isfinite(H_eta_theta_GN)) | jnp.any(~jnp.isfinite(J_conc_wrt_theta_masked)) | jnp.any(~jnp.isfinite(J_conc_wrt_eta_masked))
            ode_bad_state_list.append(is_bad_state)

            # =========================================================================
            # 4. FOCEI INTERACTION TERMS (FIXED EFFECTS)
            # In FOCEi, the variance R is a function of predictions ŷ, so R depends on θ.
            # dR_dtheta computes ∂R/∂θ via chain rule: (∂R/∂ŷ) * (∂ŷ/∂θ)
            # =========================================================================
            dR_dtheta = dR_df[:, None] * J_conc_wrt_theta_masked
            c_theta = dR_dtheta * inv_sigma2_combined[:, None] # R⁻¹ * ∂R/∂θ

            if use_focei:
                # Reconstructs the trace term: Tr( R⁻¹ (∂R/∂η) R⁻¹ (∂R/∂θ) )
                # Because these are pointwise diagonal variance vectors, a simple dot product suffices.
                H_eta_theta_interaction = c_eta_eta.T @ c_theta
            else:
                H_eta_theta_interaction = 0.0

            H_eta_theta_total = H_eta_theta_GN + H_eta_theta_interaction

            # Blondel's VJP applied: ∇θ_implicit = -vᵀ @ ∇²_ηθ
            # Compile-time static rank check on `subject_coeff_w_fe_i`:
            # - 3D `(n_occ, n_odes, n_params)`: occasion-varying fixed-effect baseline;
            #   reshape the flattened time axis `(n_occ * n_tau,)` into `(n_occ, n_tau)` and
            #   contract over `n_tau` per occasion so the VJP cotangent matches `(n_occ, n_params)`.
            # - 2D `(n_odes, n_params)`: time-invariant fixed-effect baseline; contract across
            #   all timepoints via `-v @ H_eta_theta_total` to produce `(n_params,)`.
            if has_2ndorder and bwd_storage['g_y_t'][ode_idx] is not None:
                g_y_t = bwd_storage['g_y_t'][ode_idx]
                w_obs_t = bwd_storage['w_obs_t'][ode_idx]
                H_conc_wrt_eta_theta_masked = bwd_storage['H_conc_wrt_eta_theta_masked'][ode_idx]
                w_theta_t = - delta_y_hat * w_obs_t
                if subject_coeff_w_fe_i.ndim == 3:
                    n_occ_bwd = subject_coeff_w_fe_i.shape[0]
                    n_p_bwd = subject_coeff_w_fe_i.shape[2]
                    if J_conc_wrt_theta_masked.shape[-1] == n_occ_bwd * n_p_bwd:
                        term1_flat = - delta_y_hat @ (w_obs_t[:, None] * J_conc_wrt_theta_masked)
                        term2_flat = - jnp.einsum('t, i, tip -> p', g_y_t, v, H_conc_wrt_eta_theta_masked)
                        implicit_grad_subj_coeff_w_fe = (term1_flat + term2_flat).reshape(n_occ_bwd, n_p_bwd)
                    else:
                        n_params_bwd = J_conc_wrt_theta_masked.shape[-1]
                        term1 = jnp.einsum(
                            "kt, ktp -> kp",
                            w_theta_t.reshape(n_occ_bwd, -1),
                            J_conc_wrt_theta_masked.reshape(n_occ_bwd, -1, n_params_bwd),
                        )
                        term2 = - jnp.einsum(
                            "kt, i, kti p -> kp",
                            g_y_t.reshape(n_occ_bwd, -1),
                            v,
                            H_conc_wrt_eta_theta_masked.reshape(n_occ_bwd, -1, v.shape[0], n_params_bwd),
                        )
                        implicit_grad_subj_coeff_w_fe = term1 + term2
                else:
                    term1 = - delta_y_hat @ (w_obs_t[:, None] * J_conc_wrt_theta_masked)
                    term2 = - jnp.einsum('t, i, tip -> p', g_y_t, v, H_conc_wrt_eta_theta_masked)
                    implicit_grad_subj_coeff_w_fe = term1 + term2
            elif subject_coeff_w_fe_i.ndim == 3:
                n_occ_bwd = subject_coeff_w_fe_i.shape[0]
                n_params_bwd = J_conc_wrt_theta_masked.shape[-1]
                w_theta = -2.0 * delta_y_hat * inv_sigma2_combined
                if use_focei:
                    w_theta = w_theta - (c_eta_eta @ v) * dR_df * inv_sigma2_combined
                implicit_grad_subj_coeff_w_fe = jnp.einsum(
                    "kt, ktp -> kp",
                    w_theta.reshape(n_occ_bwd, -1),
                    J_conc_wrt_theta_masked.reshape(n_occ_bwd, -1, n_params_bwd),
                )
            else:
                implicit_grad_subj_coeff_w_fe = -v @ H_eta_theta_total

            # Explicit grad is 0 because this VJP's solely calculates the gradient flowing
            # *through* the b_i argmin node. Direct gradients of the outer loss wrt θ
            # are handled separately by JAX's broader AD graph.
            explicit_grad_subj_coeff_w_fe = 0.0
            grad_subj_coeff_w_fe_analytical = implicit_grad_subj_coeff_w_fe + explicit_grad_subj_coeff_w_fe
            grad_subj_coeff_w_fe_analytical = jnp.where(is_active, grad_subj_coeff_w_fe_analytical, 0.0)
            grad_subj_coeff_w_fe_list.append(grad_subj_coeff_w_fe_analytical)

            # =========================================================================
            # 5. VARIANCE PARAMETERS: SIGMA_ADD
            # ∇_η OFV contains: -2 J_ηᵀ R⁻¹ ε
            # Derivative wrt σ²_add:
            # = -2 J_ηᵀ (-R⁻² * ∂R/∂σ²_add) ε = 2 J_ηᵀ R⁻² (∂R/∂σ²_add) ε
            # =========================================================================
            dR_dsigma2_add = ode_i_dR_dsigma2_add(padded_pred_conc_masked, ode_i_sigma2_add_t, ode_i_sigma_prop_t)
            term_resid_add = dR_dsigma2_add * residuals_masked * (inv_sigma2_combined ** 2)

            if publication_mode:
                # Historical publication mode:
                # Term (a): observed residuals; Term (b): expected trace; Term (c): omitted
                w_add = 2.0 * term_resid_add
                if use_focei:
                    w_add = w_add + (inv_sigma2_combined ** 2) * dR_df * dR_dsigma2_add
            else:
                # Exact observed cross-derivative (Almquist et al. 2015):
                # Term (a): 2 * r / R^2 * dR/dsigma2_add
                # Term (b): (2*r^2/R^3 - 1/R^2) * dR/df * dR/dsigma2_add
                # Term (c): (1/R - r^2/R^2) * d2R/(df dsigma2_add) = 0
                w_add = 2.0 * term_resid_add
                if use_focei:
                    term_b_add = (2.0 * (residuals_masked ** 2) * (inv_sigma2_combined ** 3) - (inv_sigma2_combined ** 2)) * dR_df * dR_dsigma2_add
                    w_add = w_add + term_b_add

            # =========================================================================
            # Grouped Error Sensitivity Deferment & Linear Projection (Additive Error)
            #
            # Mathematical Derivation:
            # Under Blondel's IFT backward pass, the sensitivity with respect to
            # observation variance parameters enters via contraction with the adjoint:
            #   δŷ_t = J_b(t) @ v_i,   where v_i = H_foce^-1 @ grad_b_i
            #
            # Each observation timepoint t contributes scalar sensitivity:
            #   s_add(t) = - δŷ_t * w_add(t)
            #
            # Clever Deferment Strategy:
            # Instead of differentiating through categorical gather operations or maintaining
            # high-dimensional 3D tensors (N_subj x N_time x G), we compute the pointwise scalar
            # sensitivity vector s_add of shape (N_time,) directly.
            #
            # Vectorized Category Projection:
            # We then project the (N_time,) sensitivities onto the G group parameter slots
            # in a single vectorized BLAS/einsum contraction using one-hot indicator matrix M:
            #   M_{t, g} = one_hot(g_t, G)  -> shape (N_time, G)
            #   ∇_{σ²_g} = Σ_t s_add(t) * M_{t, g} = einsum("t, tg -> g", s_add, M)
            #
            # Automatic Masking:
            # Padded or inactive timepoints carry g_t = -1. JAX's `jax.nn.one_hot(-1, G)`
            # produces an all-zero row [0, ..., 0], naturally zeroing out non-observations
            # without requiring conditional branching or explicit boolean masking.
            # =========================================================================
            s_add_t = - delta_y_hat * w_add

            if isinstance(sigma2_add, tuple):
                ode_sigma2_add = sigma2_add[ode_idx]
                G_add = ode_sigma2_add.shape[0]
                if G_add > 0:
                    g_add = bwd_storage['group_idx_add'][ode_idx]
                    if g_add is not None:
                        M_add = jax.nn.one_hot(g_add, G_add, dtype=s_add_t.dtype)
                        grad_s2_add_ode = jnp.einsum("t, tg -> g", s_add_t, M_add)
                    else:
                        grad_s2_add_ode = jnp.array([jnp.sum(s_add_t)], dtype=s_add_t.dtype)
                else:
                    grad_s2_add_ode = jnp.zeros((0,), dtype=s_add_t.dtype)
                grad_sigma2_add_list.append(jnp.where(is_active, grad_s2_add_ode, jnp.zeros_like(grad_s2_add_ode)))
            else:
                grad_s2_add_ode = jnp.sum(s_add_t)
                grad_sigma2_add_list.append(jnp.where(is_active, grad_s2_add_ode, 0.0))

            # =========================================================================
            # 6. VARIANCE PARAMETERS: SIGMA_PROP
            # =========================================================================
            dR_dsigma_prop = ode_i_dR_dsigma_prop(padded_pred_conc_masked, ode_i_sigma2_add_t, ode_i_sigma_prop_t)
            term_resid_prop = 2.0 * dR_dsigma_prop * residuals_masked * (inv_sigma2_combined ** 2)

            if publication_mode:
                # Historical publication mode:
                # Term (a): observed residuals; Term (b): expected trace; Term (c): omitted
                w_prop = term_resid_prop
                if use_focei:
                    w_prop = w_prop + (inv_sigma2_combined ** 2) * dR_df * dR_dsigma_prop
            else:
                # Exact observed cross-derivative (Almquist et al. 2015):
                # Term (a): 2 * r / R^2 * dR/dsigma_prop
                # Term (b): (2*r^2/R^3 - 1/R^2) * dR/df * dR/dsigma_prop
                # Term (c): (1/R - r^2/R^2) * d2R/(df dsigma_prop)
                w_prop = term_resid_prop
                if use_focei:
                    term_b_prop = (2.0 * (residuals_masked ** 2) * (inv_sigma2_combined ** 3) - (inv_sigma2_combined ** 2)) * dR_df * dR_dsigma_prop
                    d2R_df_dsigma_prop = ode_i_d2R_df_dsigma_prop(padded_pred_conc_masked, ode_i_sigma2_add_t, ode_i_sigma_prop_t)
                    term_c_prop = (inv_sigma2_combined - (residuals_masked ** 2) * (inv_sigma2_combined ** 2)) * d2R_df_dsigma_prop
                    w_prop = w_prop + term_b_prop + term_c_prop

            # Pointwise proportional sensitivity across homogenized timepoints
            s_prop_t = - delta_y_hat * w_prop

            # Deferred Group Projection (Proportional Error):
            # Same vectorized einsum projection onto the G_prop group levels for this ODE
            if isinstance(sigma_prop, tuple):
                ode_sigma_prop = sigma_prop[ode_idx]
                G_prop = ode_sigma_prop.shape[0]
                if G_prop > 0:
                    g_prop = bwd_storage['group_idx_prop'][ode_idx]
                    if g_prop is not None:
                        M_prop = jax.nn.one_hot(g_prop, G_prop, dtype=s_prop_t.dtype)
                        grad_sigma_prop_ode = jnp.einsum("t, tg -> g", s_prop_t, M_prop)
                    else:
                        grad_sigma_prop_ode = jnp.array([jnp.sum(s_prop_t)], dtype=s_prop_t.dtype)
                else:
                    grad_sigma_prop_ode = jnp.zeros((0,), dtype=s_prop_t.dtype)
                grad_sigma_prop_list.append(jnp.where(is_active, grad_sigma_prop_ode, jnp.zeros_like(grad_sigma_prop_ode)))
            else:
                grad_sigma_prop_ode = jnp.sum(s_prop_t)
                grad_sigma_prop_list.append(jnp.where(is_active, grad_sigma_prop_ode, 0.0))

        # Mask out bad ODE states (e.g. stiffness causing Inf/NaN) or all-inactive padded subjects.
        # Static rank check: stack per-ODE gradients along axis=1 when `subject_coeff_w_fe_i`
        # is 3D `(n_occ, n_odes, n_params)`, or axis=0 when 2D `(n_odes, n_params)`.
        has_any_active_i = jnp.any(subject_ode_active_status_i)
        global_bad_state = jnp.any(jnp.array(ode_bad_state_list)) | (~has_any_active_i)
        stack_axis_fe = 1 if subject_coeff_w_fe_i.ndim == 3 else 0
        stacked_grad_fe = jnp.stack(grad_subj_coeff_w_fe_list, axis=stack_axis_fe)
        grad_subj_coeff_w_fe_analytical = jnp.where(
            global_bad_state,
            jnp.zeros_like(stacked_grad_fe),
            stacked_grad_fe,
        )
        if isinstance(sigma2_add, tuple):
            grad_s2_add_analytical = tuple(
                jnp.where(global_bad_state, jnp.zeros_like(g), g)
                for g in grad_sigma2_add_list
            )
        else:
            grad_s2_add_analytical = jnp.where(
                global_bad_state,
                jnp.zeros_like(jnp.stack(grad_sigma2_add_list)),
                jnp.stack(grad_sigma2_add_list),
            )

        if isinstance(sigma_prop, tuple):
            grad_sigma_prop_analytical = tuple(
                jnp.where(global_bad_state, jnp.zeros_like(g), g)
                for g in grad_sigma_prop_list
            )
        else:
            grad_sigma_prop_analytical = jnp.where(
                global_bad_state,
                jnp.zeros_like(jnp.stack(grad_sigma_prop_list)),
                jnp.stack(grad_sigma_prop_list),
            )

        # =========================================================================
        # 7. RANDOM EFFECTS COVARIANCE MATRIX (OMEGA)
        # The OFV penalty is: ηᵀ Ω⁻¹ η.
        # ∇_η (OFV) = 2 Ω⁻¹ η (again, due to the -2 log L scale)
        # ∇_Ω (vᵀ ∇_η OFV) = ∇_Ω (2 vᵀ Ω⁻¹ η)
        # Using matrix calculus: d(Ω⁻¹) = -Ω⁻¹ dΩ Ω⁻¹
        # ∇_Ω = -2 Ω⁻¹ (η vᵀ) Ω⁻¹
        #
        # Symmetrizing yields: -Ω⁻¹ (η vᵀ + v ηᵀ) Ω⁻¹ (the 2 is absorbed by division)
        # Since the Blondel formula is dL = -vᵀ @ H, the two negatives cancel out!
        # Resulting in the strictly positive addition implemented below.
        # =========================================================================
        term1 = inv_omega2 @ jnp.outer(v, estimated_b_i) @ inv_omega2
        term2 = inv_omega2 @ jnp.outer(estimated_b_i, v) @ inv_omega2
        implicit_grad_o2_prior_symm = term1 + term2

        explicit_grad_o2 = 0.0
        grad_omega2_analytical_prior_symm = implicit_grad_o2_prior_symm + explicit_grad_o2
        grad_omega2_analytical_prior_symm = jnp.where(global_bad_state, jnp.zeros_like(grad_omega2_analytical_prior_symm), grad_omega2_analytical_prior_symm)

        if use_full_omega:
            grad_omega2_final = grad_omega2_analytical_prior_symm
        else:
            grad_omega2_final = jnp.diag(jnp.diag(grad_omega2_analytical_prior_symm))

        list_placeholder = [None for i in range(n_odes)]

        # Return gradients mapped exactly to the signature of the forward function inputs
        # (initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i, subject_idx_i, dose_mass_i, subject_ode_active_status_i,
        #  group_idx_add_i, group_idx_prop_i, sigma2_add, sigma_prop, omega2, pop_coeff_w_bi_idx)
        return (
            None,
            list_placeholder,
            grad_subj_coeff_w_fe_analytical,
            list_placeholder,
            list_placeholder,
            None,
            list_placeholder,
            None,
            list_placeholder,
            list_placeholder,
            grad_s2_add_analytical,
            grad_sigma_prop_analytical,
            grad_omega2_final,
            None,
            None,
        )

    def _make_estimate_single_b_i_vjp(skip_inner_opt_flag: bool):
        @jax.custom_vjp
        def _estimate_single_b_i_fn(
            initial_b_i,
            padded_y_i,
            subject_coeff_w_fe_i,
            ode_t0_i,
            time_mask_y_i,
            subject_idx_i,
            dose_mass_i,
            subject_ode_active_status_i,
            group_idx_add_i,
            group_idx_prop_i,
            sigma2_add,
            sigma_prop,
            omega2,
            pop_coeff_w_bi_idx,
            pop_coeff_w_iov_bi_idx=None,
        ):
            (
                estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage,
                inv_omega2,
            ) = estimate_single_b_i_impl(
                initial_b_i,
                padded_y_i,
                subject_coeff_w_fe_i,
                ode_t0_i,
                time_mask_y_i,
                subject_idx_i,
                dose_mass_i,
                subject_ode_active_status_i,
                group_idx_add_i,
                group_idx_prop_i,
                sigma2_add,
                sigma_prop,
                omega2,
                pop_coeff_w_bi_idx,
                pop_coeff_w_iov_bi_idx,
                skip_inner_opt=skip_inner_opt_flag,
            )

            list_J_conc_wrt_eta_masked = [
                item['J_conc_wrt_eta_masked'] for item in bwd_storage['J_conc_masked']
            ]
            list_J_conc_wrt_theta_masked = [
                item['J_conc_wrt_theta_masked'] for item in bwd_storage['J_conc_masked']
            ]
            list_H_conc_wrt_eta_masked = bwd_storage['H_conc_wrt_eta_masked']
            list_H_conc_wrt_eta_theta_masked = bwd_storage['H_conc_wrt_eta_theta_masked']
            list_T_conc_wrt_eta_masked = bwd_storage['T_conc_wrt_eta_masked']
            list_T_conc_wrt_eta_eta_theta_masked = bwd_storage['T_conc_wrt_eta_eta_theta_masked']

            return (
                estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage['is_unconverged'],
                list_J_conc_wrt_eta_masked,
                list_J_conc_wrt_theta_masked,
                list_H_conc_wrt_eta_masked,
                list_H_conc_wrt_eta_theta_masked,
                list_T_conc_wrt_eta_masked,
                list_T_conc_wrt_eta_eta_theta_masked,
                bwd_storage['num_steps'],
            )

        def _fwd_fn(
            initial_b_i,
            padded_y_i,
            subject_coeff_w_fe_i,
            ode_t0_i,
            time_mask_y_i,
            subject_idx_i,
            dose_mass_i,
            subject_ode_active_status_i,
            group_idx_add_i,
            group_idx_prop_i,
            sigma2_add,
            sigma_prop,
            omega2,
            pop_coeff_w_bi_idx,
            pop_coeff_w_iov_bi_idx=None,
        ):
            if not skip_inner_opt_flag:
                return _estimate_single_b_i_fwd(
                    initial_b_i,
                    padded_y_i,
                    subject_coeff_w_fe_i,
                    ode_t0_i,
                    time_mask_y_i,
                    subject_idx_i,
                    dose_mass_i,
                    subject_ode_active_status_i,
                    group_idx_add_i,
                    group_idx_prop_i,
                    sigma2_add,
                    sigma_prop,
                    omega2,
                    pop_coeff_w_bi_idx,
                    pop_coeff_w_iov_bi_idx,
                )
            (
                estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage,
                inv_omega2,
            ) = estimate_single_b_i_impl(
                initial_b_i,
                padded_y_i,
                subject_coeff_w_fe_i,
                ode_t0_i,
                time_mask_y_i,
                subject_idx_i,
                dose_mass_i,
                subject_ode_active_status_i,
                group_idx_add_i,
                group_idx_prop_i,
                sigma2_add,
                sigma_prop,
                omega2,
                pop_coeff_w_bi_idx,
                pop_coeff_w_iov_bi_idx,
                skip_inner_opt=True,
            )
            list_J_conc_wrt_eta_masked = [
                item['J_conc_wrt_eta_masked'] for item in bwd_storage['J_conc_masked']
            ]
            list_J_conc_wrt_theta_masked = [
                item['J_conc_wrt_theta_masked'] for item in bwd_storage['J_conc_masked']
            ]
            list_H_conc_wrt_eta_masked = bwd_storage['H_conc_wrt_eta_masked']
            list_H_conc_wrt_eta_theta_masked = bwd_storage['H_conc_wrt_eta_theta_masked']
            list_T_conc_wrt_eta_masked = bwd_storage['T_conc_wrt_eta_masked']
            list_T_conc_wrt_eta_eta_theta_masked = bwd_storage['T_conc_wrt_eta_eta_theta_masked']
            primals_out = (
                estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage['is_unconverged'],
                list_J_conc_wrt_eta_masked,
                list_J_conc_wrt_theta_masked,
                list_H_conc_wrt_eta_masked,
                list_H_conc_wrt_eta_theta_masked,
                list_T_conc_wrt_eta_masked,
                list_T_conc_wrt_eta_eta_theta_masked,
                bwd_storage['num_steps'],
            )
            residuals = (
                estimated_b_i,
                H_eta_wrt_eta_masked,
                bwd_storage,
                inv_omega2,
                initial_b_i,
                padded_y_i,
                subject_coeff_w_fe_i,
                ode_t0_i,
                time_mask_y_i,
                subject_idx_i,
                dose_mass_i,
                subject_ode_active_status_i,
                group_idx_add_i,
                group_idx_prop_i,
                sigma2_add,
                sigma_prop,
                omega2,
                pop_coeff_w_bi_idx,
                pop_coeff_w_iov_bi_idx,
            )
            return primals_out, residuals

        _estimate_single_b_i_fn.defvjp(_fwd_fn, _estimate_single_b_i_bwd)
        return _estimate_single_b_i_fn

    estimate_single_b_i = _make_estimate_single_b_i_vjp(skip_inner_opt_flag=False)

    vmapped_optimizer = jax.vmap(
        estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None),
        out_axes=0
    )
    if use_jax_debug_print:
        jax.debug.print("""
                    Starting Inner Optimization
initial_b_i_batch:
{initial_b_i_batch}

padded_y_batch:
{padded_y_batch}

subject_coeff_w_fe:
{subject_coeff_w_fe}

ode_t0_vals_batch:
{ode_t0_vals_batch}

time_mask_y_batch:
{time_mask_y_batch}

dose_mass_batch:
{dose_mass_batch}

sigma2_add:
{sigma2_add}

sigma_prop:
{sigma_prop}


omega2:
{omega2}

pop_coeff_w_bi_idx:
{pop_coeff_w_bi_idx}

subject_ode_active_status_batch:
{subject_ode_active_status_batch}


                    """, initial_b_i_batch = initial_b_i_batch,
padded_y_batch = padded_y_batch,
subject_coeff_w_fe = subject_coeff_w_fe,
ode_t0_vals_batch = ode_t0_vals_batch,
time_mask_y_batch = time_mask_y_batch,
dose_mass_batch = dose_mass_batch,
sigma2_add = sigma2_add,
sigma_prop = sigma_prop,
omega2 = omega2,
pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,
subject_ode_active_status_batch = subject_ode_active_status_batch
)
    if obs_error_group_idx_add_arr is None:
        obs_error_group_idx_add_arr = [
            jnp.where(time_mask_y_batch[idx] > 0, 0, -1)
            for idx in range(len(padded_y_batch))
        ]
    else:
        obs_error_group_idx_add_arr = [
            (jnp.where(time_mask_y_batch[idx] > 0, 0, -1) if arr is None else arr)
            for idx, arr in enumerate(obs_error_group_idx_add_arr)
        ]

    if obs_error_group_idx_prop_arr is None:
        obs_error_group_idx_prop_arr = [
            jnp.where(time_mask_y_batch[idx] > 0, 0, -1)
            for idx in range(len(padded_y_batch))
        ]
    else:
        obs_error_group_idx_prop_arr = [
            (jnp.where(time_mask_y_batch[idx] > 0, 0, -1) if arr is None else arr)
            for idx, arr in enumerate(obs_error_group_idx_prop_arr)
        ]

    # Execute the vmapped function (with optional [WP-5D] batch-level damped Newton/GN-LM fast-path & polish).
    # Rationale (see docs/optimistix_cauchy_stopping_and_inner_mode_polish_analysis.md):
    #   1. optx.LBFGS resets H_0 = I on every call and uses Cauchy (Delta y / Delta f) stopping,
    #      burning 12-32 curvature-rebuild steps even from exact warm starts.
    #   2. optx.LBFGS differentiates 0th-order ODEs via RecursiveCheckpointAdjoint whereas IFT uses
    #      forward-variational J_conc_wrt_eta, leaving a ~1e-6 discretization floor.
    #   3. Running forward-variational Newton-LM (H_gn -> H_true when SPD) first and gating optx.LBFGS
    #      via a BATCH-LEVEL jax.lax.cond OUTSIDE jax.vmap avoids JAX's vmap(lax.cond)->lax.select
    #      double-execution trap, skipping optx.LBFGS completely when the batch converges.
    if inner_newton_polish:
        _has_2nd_for_newton = (
            compiled_2ndorder_augdyn_ivp_solver is not None
            and len(compiled_2ndorder_augdyn_ivp_solver) > 0
            and compiled_2ndorder_augdyn_ivp_solver[0] is not None
        )

        def _make_gn_lm_single(max_iters: int):
            def _gn_lm_single(
                b_init_i,
                padded_y_i,
                subject_coeff_w_fe_i,
                ode_t0_i,
                time_mask_y_i,
                subject_idx_i,
                dose_mass_i,
                subject_ode_active_status_i,
                group_idx_add_i,
                group_idx_prop_i,
                sigma2_add_sg,
                sigma_prop_sg,
                omega2_sg,
                pop_coeff_w_bi_idx_sg,
                pop_coeff_w_iov_bi_idx_sg,
            ):
                L_om, _ = jax.scipy.linalg.cho_factor(omega2_sg, lower=True)
                log_det_om = 2.0 * jnp.sum(jnp.log(jnp.diag(L_om)))
                eye_b = jnp.eye(n_random_effects, dtype=omega2_sg.dtype)
                inv_om = jax.scipy.linalg.cho_solve((L_om, True), eye_b)

                if next_occ_teval_idx is not None:
                    next_occ_i = [idx[subject_idx_i] for idx in next_occ_teval_idx]
                    occ_act_i = [m[subject_idx_i] for m in subject_occ_active_status_per_ode]
                else:
                    next_occ_i = None
                    occ_act_i = None

                s2_add_i_list = []
                s_prop_i_list = []
                for ode_idx in range(len(compiled_ivp_solver)):
                    ode_s2 = sigma2_add_sg[ode_idx]
                    ode_sp = sigma_prop_sg[ode_idx]
                    if group_idx_add_i is not None and ode_idx < len(group_idx_add_i) and group_idx_add_i[ode_idx] is not None:
                        g_add = group_idx_add_i[ode_idx]
                        s2_vec = jnp.atleast_1d(ode_s2)
                        s2_i = jnp.where(g_add >= 0, s2_vec[jnp.maximum(g_add, 0)], 0.0) if s2_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
                    else:
                        s2_i = ode_s2
                    s2_add_i_list.append(s2_i)

                    if group_idx_prop_i is not None and ode_idx < len(group_idx_prop_i) and group_idx_prop_i[ode_idx] is not None:
                        g_prop = group_idx_prop_i[ode_idx]
                        sp_vec = jnp.atleast_1d(ode_sp)
                        sp_i = jnp.where(g_prop >= 0, sp_vec[jnp.maximum(g_prop, 0)], 0.0) if sp_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
                    else:
                        sp_i = ode_sp
                    s_prop_i_list.append(sp_i)

                any_active = jnp.any(subject_ode_active_status_i)
                b0 = jnp.where(any_active, b_init_i, jnp.zeros_like(b_init_i))

                def _eval_loss(b_cand):
                    return FOCE_inner_loss_fn(
                        b_i=b_cand,
                        padded_y_i=padded_y_i,
                        subject_coeff_w_fe_i=subject_coeff_w_fe_i,
                        sigma2_add=tuple(s2_add_i_list),
                        sigma_prop=tuple(s_prop_i_list),
                        omega2=omega2_sg,
                        ode_t0_val_i=ode_t0_i,
                        time_mask_y_i=time_mask_y_i,
                        n_random_effects=n_random_effects,
                        compiled_ivp_solver=compiled_ivp_solver,
                        pop_coeff_w_bi_idx=pop_coeff_w_bi_idx_sg,
                        use_surrogate_neg2ll=use_surrogate_neg2ll,
                        estimate_safe_log_coeffs_inner=estimate_safe_log_coeffs_inner,
                        log_ode_coeff_extreme_upper_clip_inner=log_ode_coeff_extreme_upper_clip_inner,
                        log_ode_coeff_extreme_lower_clip_inner=log_ode_coeff_extreme_lower_clip_inner,
                        eta_for_log_scale_coeff_upper_clip=eta_for_log_scale_coeff_upper_clip,
                        eta_for_log_scale_coeff_lower_clip=eta_for_log_scale_coeff_lower_clip,
                        subject_idx_i=subject_idx_i,
                        use_jax_debug_print=False,
                        subject_for_log_idx=None,
                        dose_mass_i=dose_mass_i,
                        subject_ode_active_status_i=subject_ode_active_status_i,
                        optimistix_inner_opt=True,
                        inv_omega2=inv_om,
                        log_det_omega2=log_det_om,
                        next_occ_teval_idx_i=next_occ_i,
                        occ_active_i=occ_act_i,
                        propagate_sigma2_arr=propagate_sigma2_arr,
                        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx_sg,
                        bound_mode=bound_mode,
                        bound_tau=bound_tau,
                    )

                def _eval_grad_and_gn(b_cand):
                    b_safe, vjp_b = jax.vjp(
                        lambda x: _apply_bounds(
                            x,
                            eta_for_log_scale_coeff_lower_clip,
                            eta_for_log_scale_coeff_upper_clip,
                            bound_mode=bound_mode,
                            bound_tau=bound_tau,
                        ),
                        b_cand,
                    )
                    d_b = vjp_b(jnp.ones_like(b_safe))[0]

                    lc_raw = _assemble_single_subject_log_coeffs(
                        subject_coeff_w_fe_i=subject_coeff_w_fe_i,
                        b_i=b_safe,
                        pop_coeff_w_bi_idx=pop_coeff_w_bi_idx_sg,
                        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx_sg,
                        occ_active_i=occ_act_i,
                    )
                    lc_safe, vjp_lc = jax.vjp(
                        lambda x: _apply_bounds(
                            x,
                            log_ode_coeff_extreme_lower_clip_inner,
                            log_ode_coeff_extreme_upper_clip_inner,
                            bound_mode=bound_mode,
                            bound_tau=bound_tau,
                        ),
                        lc_raw,
                    )
                    d_lc = vjp_lc(jnp.ones_like(lc_safe))[0]
                    model_coeffs_i = jnp.exp(lc_safe)

                    g_total = (2.0 * (inv_om @ b_safe)) * d_b
                    H_gn_total = 2.0 * (d_b[:, None] * inv_om * d_b[None, :])
                    H_true_total = H_gn_total

                    for ode_idx in range(len(compiled_augdyn_ivp_solver)):
                        coeffs_ode = (
                            model_coeffs_i[:, ode_idx, :]
                            if model_coeffs_i.ndim == 3
                            else (model_coeffs_i[ode_idx, :] if model_coeffs_i.ndim >= 2 else model_coeffs_i)
                        )
                        d_lc_ode = (
                            d_lc[:, ode_idx, :]
                            if d_lc.ndim == 3
                            else (d_lc[ode_idx, :] if d_lc.ndim >= 2 else d_lc)
                        )
                        if _has_2nd_for_newton:
                            _solver_2nd = compiled_2ndorder_augdyn_ivp_solver[ode_idx]
                            if next_occ_i is not None and next_occ_i[ode_idx] is not None:
                                _, f_pred, _, J_conc, H_conc = _solver_2nd(
                                    ode_t0_i[ode_idx],
                                    coeffs_ode,
                                    dose_mass_i[ode_idx],
                                    next_occ_i[ode_idx],
                                    occ_act_i[ode_idx],
                                )
                            else:
                                _, f_pred, _, J_conc, H_conc = _solver_2nd(
                                    ode_t0_i[ode_idx],
                                    coeffs_ode,
                                    dose_mass_i[ode_idx],
                                )
                        else:
                            _solver_1st = compiled_augdyn_ivp_solver[ode_idx]
                            if next_occ_i is not None and next_occ_i[ode_idx] is not None:
                                _, f_pred, _, J_conc = _solver_1st(
                                    ode_t0_i[ode_idx],
                                    coeffs_ode,
                                    dose_mass_i[ode_idx],
                                    next_occ_i[ode_idx],
                                    occ_act_i[ode_idx],
                                )
                            else:
                                _, f_pred, _, J_conc = _solver_1st(
                                    ode_t0_i[ode_idx],
                                    coeffs_ode,
                                    dose_mass_i[ode_idx],
                                )
                            H_conc = None

                        J_eta = J_conc["J_conc_wrt_eta"]
                        # Elementwise _apply_bounds chain rule on log_coeffs & b_i
                        if d_lc_ode.ndim == 1 and pop_coeff_w_iov_bi_idx_sg is None:
                            d_lc_eta = d_lc_ode[pop_coeff_w_bi_idx_sg]
                        else:
                            d_lc_eta = jnp.ones((n_random_effects,), dtype=J_eta.dtype)
                        scale_eta = d_lc_eta * d_b
                        J_eff = J_eta * scale_eta[None, :]

                        m_t = time_mask_y_i[ode_idx] & subject_ode_active_status_i[ode_idx]
                        m_f = m_t.astype(f_pred.dtype)
                        res = jnp.where(m_t, padded_y_i[ode_idx] - f_pred, 0.0)
                        f_safe = jnp.where(m_t, f_pred, 0.0)

                        prop_fn = propagate_sigma2_arr[ode_idx]
                        dR_fn = dR_df_arr[ode_idx]
                        R = jnp.maximum(prop_fn(f_safe, s2_add_i_list[ode_idx], s_prop_i_list[ode_idx]), 1e-12)
                        inv_R = 1.0 / R
                        dR_df = dR_fn(f_safe, s2_add_i_list[ode_idx], s_prop_i_list[ode_idx])

                        A_t = inv_R - (res * res) * (inv_R * inv_R)
                        d_ell_df = m_f * (-2.0 * res * inv_R + A_t * dR_df)
                        w_gn = m_f * (2.0 * inv_R + (dR_df * inv_R) ** 2)

                        g_total = g_total + (J_eff.T @ d_ell_df)
                        H_gn_total = H_gn_total + (J_eff.T * w_gn[None, :]) @ J_eff

                        if H_conc is not None:
                            d2R_fn = d2R_df2_arr[ode_idx]
                            d2R_df2 = d2R_fn(f_safe, s2_add_i_list[ode_idx], s_prop_i_list[ode_idx])
                            w_obs = m_f * (
                                2.0 * inv_R
                                + 4.0 * res * dR_df * (inv_R * inv_R)
                                + (2.0 * (res * res) * (inv_R ** 3) - inv_R * inv_R) * (dR_df * dR_df)
                                + A_t * d2R_df2
                            )
                            H_eta_t = H_conc["H_conc_wrt_eta"] * (scale_eta[None, :, None] * scale_eta[None, None, :])
                            H_true_total = (
                                H_true_total
                                + (J_eff.T * w_obs[None, :]) @ J_eff
                                + jnp.einsum("t,tij->ij", d_ell_df, H_eta_t)
                            )
                        else:
                            H_true_total = H_gn_total

                    g_total = jnp.where(any_active, g_total, jnp.zeros_like(g_total))
                    H_gn_sym = jnp.where(any_active, 0.5 * (H_gn_total + H_gn_total.T), eye_b)
                    H_true_sym = jnp.where(any_active, 0.5 * (H_true_total + H_true_total.T), eye_b)
                    # Use exact observed Newton Hessian when strictly SPD (quadratic convergence!),
                    # falling back seamlessly to guaranteed-SPD Gauss-Newton when indefinite far from mode.
                    min_eig_true = jnp.min(jnp.linalg.eigvalsh(H_true_sym))
                    H_total = jnp.where(jnp.isfinite(min_eig_true) & (min_eig_true > 1e-6), H_true_sym, H_gn_sym)
                    return g_total, H_total

                def _cond_fn(carry):
                    _, step, _, converged, stalled = carry
                    return (~converged) & (~stalled) & (step < max_iters)

                def _body_fn(carry):
                    b_cur, step, lam, _, _ = carry
                    loss_cur = _eval_loss(b_cur)
                    g_b, H_gn = _eval_grad_and_gn(b_cur)

                    delta_0 = jnp.linalg.solve(H_gn + 1e-10 * eye_b, -g_b)
                    g_inf = jnp.max(jnp.abs(g_b))
                    d_inf = jnp.max(jnp.abs(delta_0))
                    already_conv = jnp.isfinite(g_inf) & jnp.isfinite(d_inf) & (g_inf < inner_grad_tol) & (d_inf < inner_step_tol)

                    # Fixed 5-trial LM/Armijo backtracking (branch-free)
                    def _lm_trial(t_carry, k_idx):
                        acc, b_best, lam_best = t_carry
                        lam_try = lam * (10.0 ** k_idx)
                        delta = jnp.linalg.solve(H_gn + lam_try * eye_b, -g_b)
                        d_norm = jnp.linalg.norm(delta)
                        delta = jnp.where(d_norm > 2.0, delta * (2.0 / jnp.maximum(d_norm, 1e-12)), delta)
                        b_try = b_cur + delta
                        loss_try = _eval_loss(b_try)
                        slope = jnp.dot(g_b, delta)
                        # Permit an ODE-tolerance noise margin on tiny polishing steps (||delta|| < 1e-5)
                        # where expected quadratic loss drop O(1e-18) sits below adaptive ODE jitter (~1e-9).
                        noise_floor = jnp.where(
                            d_norm < 1e-5,
                            1e-9 * jnp.maximum(jnp.abs(loss_cur), 1.0),
                            0.0,
                        )
                        ok = (
                            (~acc)
                            & jnp.all(jnp.isfinite(delta))
                            & jnp.isfinite(loss_try)
                            & (loss_try <= loss_cur + 1e-4 * jnp.minimum(slope, 0.0) + noise_floor)
                        )
                        b_best = jnp.where(ok, b_try, b_best)
                        lam_best = jnp.where(ok, lam_try, lam_best)
                        acc = acc | ok
                        return (acc, b_best, lam_best), None

                    (accepted, b_cand, lam_acc), _ = jax.lax.scan(
                        _lm_trial,
                        (jnp.asarray(False), b_cur, lam),
                        jnp.arange(5, dtype=omega2_sg.dtype),
                    )
                    b_next = jnp.where(already_conv, b_cur, jnp.where(accepted, b_cand, b_cur))
                    step_next = jnp.where(already_conv, step, jnp.where(accepted, step + 1, step))
                    lam_next = jnp.where(accepted, jnp.maximum(lam_acc * 0.2, 1e-10), jnp.minimum(lam * 10.0, 1e4))
                    stalled_next = (~already_conv) & (~accepted)
                    return (b_next, step_next, lam_next, already_conv, stalled_next)

                b_fin, steps_fin, _, conv_fin, _ = jax.lax.while_loop(
                    _cond_fn,
                    _body_fn,
                    (
                        b0,
                        jnp.asarray(0, dtype=jnp.int32),
                        jnp.asarray(1e-8, dtype=omega2_sg.dtype),
                        ~any_active,
                        jnp.asarray(False, dtype=jnp.bool_),
                    ),
                )
                # Final stationarity check if loop stopped on max_iters after an accepted step
                def _recheck(_):
                    g_f, H_f = _eval_grad_and_gn(b_fin)
                    d_f = jnp.linalg.solve(H_f + 1e-10 * eye_b, -g_f)
                    return (
                        jnp.isfinite(jnp.max(jnp.abs(g_f)))
                        & jnp.isfinite(jnp.max(jnp.abs(d_f)))
                        & (jnp.max(jnp.abs(g_f)) < inner_grad_tol)
                        & (jnp.max(jnp.abs(d_f)) < inner_step_tol)
                    )
                conv_final = jnp.where(conv_fin, jnp.asarray(True), _recheck(None))
                return jnp.where(any_active, b_fin, jnp.zeros_like(b_fin)), steps_fin, conv_final

            return jax.vmap(
                _gn_lm_single,
                in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None),
                out_axes=0,
            )

        def _run_lbfgs_only_single(
            b_init_i,
            padded_y_i,
            subject_coeff_w_fe_i,
            ode_t0_i,
            time_mask_y_i,
            subject_idx_i,
            dose_mass_i,
            subject_ode_active_status_i,
            group_idx_add_i,
            group_idx_prop_i,
            sigma2_add_sg,
            sigma_prop_sg,
            omega2_sg,
            pop_coeff_w_bi_idx_sg,
            pop_coeff_w_iov_bi_idx_sg,
        ):
            L_om, _ = jax.scipy.linalg.cho_factor(omega2_sg, lower=True)
            log_det_om = 2.0 * jnp.sum(jnp.log(jnp.diag(L_om)))
            inv_om = jax.scipy.linalg.cho_solve((L_om, True), jnp.eye(n_random_effects, dtype=omega2_sg.dtype))
            if next_occ_teval_idx is not None:
                next_occ_i = [idx[subject_idx_i] for idx in next_occ_teval_idx]
                occ_act_i = [m[subject_idx_i] for m in subject_occ_active_status_per_ode]
            else:
                next_occ_i = None
                occ_act_i = None
            s2_add_i_list, s_prop_i_list = [], []
            for ode_idx in range(len(compiled_ivp_solver)):
                ode_s2 = sigma2_add_sg[ode_idx]
                ode_sp = sigma_prop_sg[ode_idx]
                if group_idx_add_i is not None and ode_idx < len(group_idx_add_i) and group_idx_add_i[ode_idx] is not None:
                    g_add = group_idx_add_i[ode_idx]
                    s2_vec = jnp.atleast_1d(ode_s2)
                    s2_i = jnp.where(g_add >= 0, s2_vec[jnp.maximum(g_add, 0)], 0.0) if s2_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
                else:
                    s2_i = ode_s2
                s2_add_i_list.append(s2_i)
                if group_idx_prop_i is not None and ode_idx < len(group_idx_prop_i) and group_idx_prop_i[ode_idx] is not None:
                    g_prop = group_idx_prop_i[ode_idx]
                    sp_vec = jnp.atleast_1d(ode_sp)
                    sp_i = jnp.where(g_prop >= 0, sp_vec[jnp.maximum(g_prop, 0)], 0.0) if sp_vec.shape[0] > 0 else jnp.zeros_like(padded_y_i[ode_idx])
                else:
                    sp_i = ode_sp
                s_prop_i_list.append(sp_i)

            def inner_loss_for_optx(b_i, _args):
                return FOCE_inner_loss_fn(
                    b_i=b_i,
                    padded_y_i=padded_y_i,
                    subject_coeff_w_fe_i=subject_coeff_w_fe_i,
                    sigma2_add=tuple(s2_add_i_list),
                    sigma_prop=tuple(s_prop_i_list),
                    omega2=omega2_sg,
                    ode_t0_val_i=ode_t0_i,
                    time_mask_y_i=time_mask_y_i,
                    n_random_effects=n_random_effects,
                    compiled_ivp_solver=compiled_ivp_solver,
                    pop_coeff_w_bi_idx=pop_coeff_w_bi_idx_sg,
                    use_surrogate_neg2ll=use_surrogate_neg2ll,
                    estimate_safe_log_coeffs_inner=estimate_safe_log_coeffs_inner,
                    log_ode_coeff_extreme_upper_clip_inner=log_ode_coeff_extreme_upper_clip_inner,
                    log_ode_coeff_extreme_lower_clip_inner=log_ode_coeff_extreme_lower_clip_inner,
                    eta_for_log_scale_coeff_upper_clip=eta_for_log_scale_coeff_upper_clip,
                    eta_for_log_scale_coeff_lower_clip=eta_for_log_scale_coeff_lower_clip,
                    subject_idx_i=subject_idx_i,
                    use_jax_debug_print=False,
                    subject_for_log_idx=None,
                    dose_mass_i=dose_mass_i,
                    subject_ode_active_status_i=subject_ode_active_status_i,
                    optimistix_inner_opt=True,
                    inv_omega2=inv_om,
                    log_det_omega2=log_det_om,
                    next_occ_teval_idx_i=next_occ_i,
                    occ_active_i=occ_act_i,
                    propagate_sigma2_arr=propagate_sigma2_arr,
                    pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx_sg,
                    bound_mode=bound_mode,
                    bound_tau=bound_tau,
                )

            inner_rtol_kw = kwargs.get("optimizer_inner_rtol", None)
            inner_atol_kw = kwargs.get("optimizer_inner_atol", None)
            inner_maxiter_kw = kwargs.get("inner_optimizer_maxiter", None)
            eff_r = float(inner_rtol_kw) if inner_rtol_kw is not None else float(optimizer_inner_tol)
            eff_a = float(inner_atol_kw) if inner_atol_kw is not None else float(optimizer_inner_tol)
            optx_min_kw: Dict[str, Any] = {"throw": False}
            if inner_maxiter_kw is not None:
                optx_min_kw["max_steps"] = int(inner_maxiter_kw)
            sol = optx_minimize(inner_loss_for_optx, optx.LBFGS(rtol=eff_r, atol=eff_a), b_init_i, args=None, **optx_min_kw)
            any_active = jnp.any(subject_ode_active_status_i)
            b_out = jnp.where(any_active, sol.value, jnp.zeros_like(sol.value))
            steps_out = jnp.where(any_active, jnp.asarray(sol.stats.get("num_steps", 0), dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))
            unconv_out = jnp.where(any_active, sol.result != optx.RESULTS.successful, jnp.asarray(False, dtype=jnp.bool_))
            return b_out, steps_out, unconv_out

        vmapped_gn_fast = _make_gn_lm_single(max_iters=int(inner_gn_max_steps))
        vmapped_gn_polish = _make_gn_lm_single(max_iters=int(inner_polish_steps))
        vmapped_lbfgs_only = jax.vmap(
            _run_lbfgs_only_single,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None),
            out_axes=0,
        )

        # Primal-only inputs for inner mode search (outer AD flows via custom VJP below)
        sg_args = (
            jax.lax.stop_gradient(padded_y_batch),
            jax.lax.stop_gradient(subject_coeff_w_fe),
            jax.lax.stop_gradient(ode_t0_vals_batch),
            jax.lax.stop_gradient(time_mask_y_batch),
            subject_idx,
            jax.lax.stop_gradient(dose_mass_batch),
            subject_ode_active_status_batch,
            obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr,
            jax.lax.stop_gradient(sigma2_add),
            jax.lax.stop_gradient(sigma_prop),
            jax.lax.stop_gradient(omega2),
            pop_coeff_w_bi_idx,
            pop_coeff_w_iov_bi_idx,
        )
        b_gn, gn_steps, gn_conv = vmapped_gn_fast(jax.lax.stop_gradient(initial_b_i_batch), *sg_args)
        any_active_batch = jnp.any(subject_ode_active_status_batch, axis=-1)
        all_gn_converged = jnp.all(gn_conv | (~any_active_batch))

        def _fast_branch(operand):
            b_g, s_g, _ = operand
            return b_g, s_g, jnp.zeros_like(any_active_batch, dtype=jnp.bool_)

        def _fallback_branch(operand):
            b_g, s_g, _ = operand
            b_lb, s_lb, u_lb = vmapped_lbfgs_only(b_g, *sg_args)
            b_pol, s_pol, c_pol = vmapped_gn_polish(b_lb, *sg_args)
            return b_pol, s_g + s_lb + s_pol, u_lb & (~c_pol)

        # Batch-level lax.cond OUTSIDE jax.vmap so optx.LBFGS is genuinely skipped when GN converges
        b_star_sg, total_inner_steps, total_is_unconv = jax.lax.cond(
            all_gn_converged,
            _fast_branch,
            _fallback_branch,
            (b_gn, gn_steps, gn_conv),
        )

        estimate_single_b_i_skip = _make_estimate_single_b_i_vjp(skip_inner_opt_flag=True)
        vmapped_optimizer_skip = jax.vmap(
            estimate_single_b_i_skip,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None),
            out_axes=0,
        )
        (all_b_i_estimates,
         all_H_eta_wrt_eta_masked,
         all_final_inner_loss,
         _skip_unconv,
         all_J_conc_wrt_eta_masked,
         all_J_conc_wrt_theta_masked,
         all_H_conc_wrt_eta_masked,
         all_H_conc_wrt_eta_theta_masked,
         all_T_conc_wrt_eta_masked,
         all_T_conc_wrt_eta_eta_theta_masked,
         _skip_steps) = vmapped_optimizer_skip(
            b_star_sg,
            padded_y_batch,
            subject_coeff_w_fe,
            ode_t0_vals_batch,
            time_mask_y_batch,
            subject_idx,
            dose_mass_batch,
            subject_ode_active_status_batch,
            obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr,
            sigma2_add,
            sigma_prop,
            omega2,
            pop_coeff_w_bi_idx,
            pop_coeff_w_iov_bi_idx,
        )
        all_is_unconverged = total_is_unconv
        all_inner_num_steps = total_inner_steps
    else:
        (all_b_i_estimates,
         all_H_eta_wrt_eta_masked,
         all_final_inner_loss,
         all_is_unconverged,
         all_J_conc_wrt_eta_masked,
         all_J_conc_wrt_theta_masked,
         all_H_conc_wrt_eta_masked,
         all_H_conc_wrt_eta_theta_masked,
         all_T_conc_wrt_eta_masked,
         all_T_conc_wrt_eta_eta_theta_masked,
         all_inner_num_steps) = vmapped_optimizer(
            initial_b_i_batch,
            padded_y_batch,
            subject_coeff_w_fe,
            ode_t0_vals_batch,
            time_mask_y_batch,
            subject_idx,
            dose_mass_batch,
            subject_ode_active_status_batch,
            obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr,
            sigma2_add,
            sigma_prop,
            omega2,
            pop_coeff_w_bi_idx,
            pop_coeff_w_iov_bi_idx,
        )
    if use_jax_debug_print:
        jax.debug.print("""Completed Inner Optimization

all_b_i_estimates:
{all_b_i_estimates}

all_hessians:
{all_hessians}

all_final_inner_loss:
{all_final_inner_loss}

                    """, all_b_i_estimates = all_b_i_estimates,
all_hessians = all_H_eta_wrt_eta_masked,
all_final_inner_loss = all_final_inner_loss,)

    return (
        all_b_i_estimates,
        all_H_eta_wrt_eta_masked,
        all_final_inner_loss,
        all_is_unconverged,
        all_J_conc_wrt_eta_masked,
        all_J_conc_wrt_theta_masked,
        all_H_conc_wrt_eta_masked,
        all_H_conc_wrt_eta_theta_masked,
        all_T_conc_wrt_eta_masked,
        all_T_conc_wrt_eta_eta_theta_masked,
        all_inner_num_steps,
    )

def estimate_b_i_vmapped_foce_ift(
    **kwargs: Any,
) -> Tuple[
    Float[Array, "n_subjects n_etas"],
    Float[Array, "n_subjects n_etas n_etas"],
    Float[Array, "n_subjects"],
    Bool[Array, "n_subjects"],
    List[Float[Array, "n_subjects n_timepoints n_etas"]],
]:
    r"""Convenience wrapper for FOCE empirical Bayes estimation without the interaction term.

    Partials [`estimate_b_i_vmapped_focei_ift`](#) with `use_focei=False`, omitting
    the second-order sensitivities during the inner optimization.

    Args:
        **kwargs: Keyword arguments forwarded directly to [`estimate_b_i_vmapped_focei_ift`](#).

    Returns:
        Tuple of `(all_b_i_estimates, all_hessians, all_final_inner_loss, all_is_unconverged)`.
    """
    _estimate_b_i_vmapped_foce_ift = partial(
        estimate_b_i_vmapped_focei_ift,
        use_focei=False,
    )
    return _estimate_b_i_vmapped_foce_ift(**kwargs)


def ensure_log_coeffs_are_safe(
    log_coeffs: Float[Array, "..."],
) -> Float[Array, "..."]:
    r"""Softly clamp log-scale coefficients using a smooth hyperbolic tangent function.

    Constrains `log_coeffs` to the interval `(-700, 700)` via:
    $$\text{log\_coeffs\_safe} = 700 \cdot \tanh\left(\frac{\text{log\_coeffs}}{700}\right)$$
    This prevents floating-point overflow ($e^{700} \approx 10^{304}$) when evaluating
    exponential coefficient transformations $\exp(\text{log\_coeffs})$.

    Args:
        log_coeffs: Log-transformed model parameters or coefficient tensors.

    Returns:
        Smoothly bounded log-scale coefficient tensor of identical shape and dtype.
    """
    # Smooth hyperbolic tangent compression preventing floating-point overflow (exp(700))
    log_coeffs_safe = jnp.tanh(log_coeffs / 700.0) * 700.0
    return log_coeffs_safe


def ensure_log_coeffs_are_safe_passthrough(
    log_coeffs: Float[Array, "..."],
    **kwargs: Any,
) -> Float[Array, "..."]:
    r"""Passthrough function returning log-scale coefficients unadjusted without clipping.

    Args:
        log_coeffs: Log-transformed model parameters.
        **kwargs: Ignored keyword arguments for compatibility.

    Returns:
        Original unmodified `log_coeffs` tensor.
    """
    return log_coeffs


def FOCE_inner_loss_fn(
    b_i: Float[Array, "n_etas"],  # The parameters we are optimizing (random effects)
    # --- Static data for this subject (won't change during inner opt) ---
    padded_y_i: List[Float[Array, "n_timepoints"]],
    #unpadded_y_i_len,
    subject_coeff_w_fe_i: Float[Array, "n_odes n_pop_coeffs"],
    sigma2_add: Float[Array, "n_odes"],
    sigma_prop: Float[Array, "n_odes"],
    omega2: Float[Array, "n_etas n_etas"],
    ode_t0_val_i: List[Float[Array, "n_states"]],
    time_mask_y_i: List[Bool[Array, "n_timepoints"]],
    n_random_effects: int,
    compiled_ivp_solver: List[Callable],
    pop_coeff_w_bi_idx: Int[Array, "n_etas"],
    use_surrogate_neg2ll: bool,
    estimate_safe_log_coeffs_inner: Callable,
    log_ode_coeff_extreme_upper_clip_inner: float,
    log_ode_coeff_extreme_lower_clip_inner: float,
    eta_for_log_scale_coeff_upper_clip: float,
    eta_for_log_scale_coeff_lower_clip: float,
    subject_idx_i: int,
    use_jax_debug_print: bool,
    subject_for_log_idx: int,
    dose_mass_i: List[Float[Array, "..."]],
    subject_ode_active_status_i: Bool[Array, "n_odes"],
    optimistix_inner_opt: bool = True,
    inv_omega2: Optional[Float[Array, "n_etas n_etas"]] = None,
    log_det_omega2: Optional[Float[Array, ""]] = None,
    next_occ_teval_idx_i: Optional[List[Int[Array, "..."]]] = None,
    occ_active_i: Optional[List[Bool[Array, "..."]]] = None,
    propagate_sigma2_arr: Optional[Tuple[Callable, ...]] = None,
    pop_coeff_w_iov_bi_idx: Optional[Int[Array, "..."]] = None,
    bound_mode: str = "clip",
    bound_tau: float = 1.0,
) -> Float[Array, ""]:
    r"""Calculate the individual conditional negative 2 log-likelihood (-2LL) for a single subject.

    Evaluates the inner objective function for subject $i$ during Empirical Bayes Estimation (EBE)
    in FOCE/FOCE-I:
    $$\ell_i(b_i) = -2 \ln p(y_i \mid b_i, \theta, \Sigma) - 2 \ln p(b_i \mid \Omega)$$
    where:
    $$-2 \ln p(y_i \mid b_i) = \sum_{k} \left[ \sum_{t} \ln \sigma_{i,k,t}^2 + \frac{(y_{i,k,t} - \hat{y}_{i,k,t})^2}{\sigma_{i,k,t}^2} \right]$$
    and:
    $$-2 \ln p(b_i) = b_i^T \Omega^{-1} b_i + \ln |\Omega|$$

    Args:
        b_i: Current candidate random effects vector $\eta_i$ for subject $i$.
        padded_y_i: Observed dependent variables across ODE compartments for subject $i$.
        subject_coeff_w_fe_i: Subject-specific fixed-effect baseline parameters in log-space.
        sigma2_add: Additive residual error variances for each ODE.
        sigma_prop: Proportional residual error standard deviations for each ODE.
        omega2: Random-effect covariance matrix $\Omega$.
        ode_t0_val_i: Initial ODE state values at $t_0$ for subject $i$.
        time_mask_y_i: Boolean masks identifying observed time points per ODE.
        n_random_effects: Number of random effects.
        compiled_ivp_solver: Sequence of compiled Diffrax ODE forward solvers.
        pop_coeff_w_bi_idx: Integer indices indicating which parameters receive random effects.
        use_surrogate_neg2ll: If True, omits $2\pi$ normalization constants (aligns with nlmixr2).
        estimate_safe_log_coeffs_inner: Transform function ensuring finite log-parameters.
        log_ode_coeff_extreme_upper_clip_inner: Upper clipping threshold for log parameters.
        log_ode_coeff_extreme_lower_clip_inner: Lower clipping threshold for log parameters.
        eta_for_log_scale_coeff_upper_clip: Upper clipping threshold for $b_i$.
        eta_for_log_scale_coeff_lower_clip: Lower clipping threshold for $b_i$.
        subject_idx_i: Global index of the subject.
        use_jax_debug_print: Whether JAX runtime debug printing is enabled.
        subject_for_log_idx: Target subject index for verbose debug logging.
        dose_mass_i: Administered dose mass inputs per ODE.
        subject_ode_active_status_i: Boolean flags indicating which ODEs are active for subject $i$.
        optimistix_inner_opt: Whether Optimistix is executing the inner optimization.

    Returns:
        Scalar conditional negative 2 log-likelihood penalized by boundary violations.
    """

    print("Compiling `FOCE_inner_loss_fn`")
    if propagate_sigma2_arr is None:
        propagate_sigma2_arr = tuple(propagate_sigma2_combined for _ in compiled_ivp_solver)
    # Combine population and random effects to get subject-specific coefficients
    # This assumes b_i are additive adjustments on the log-scale
    b_i_unsafe = b_i
    if optimistix_inner_opt:
        if bound_mode == "tanh":
            b_i_is_unsafe = jnp.any(~jnp.isfinite(b_i_unsafe))
        else:
            b_i_is_unsafe = jnp.any(b_i_unsafe > eta_for_log_scale_coeff_upper_clip) | jnp.any(b_i_unsafe < eta_for_log_scale_coeff_lower_clip)
        b_i_safe = _apply_bounds(
            b_i_unsafe,
            eta_for_log_scale_coeff_lower_clip,
            eta_for_log_scale_coeff_upper_clip,
            bound_mode=bound_mode,
            bound_tau=bound_tau,
        )
    else:
        b_i_is_unsafe = False
        b_i_safe = b_i_unsafe

    log_coeffs_unsafe = _assemble_single_subject_log_coeffs(
        subject_coeff_w_fe_i=subject_coeff_w_fe_i,
        b_i=b_i_safe,
        pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
        occ_active_i=occ_active_i,
    )

    if bound_mode == "tanh":
        log_coeffs_are_unsafe = jnp.any(~jnp.isfinite(log_coeffs_unsafe))
    else:
        log_coeffs_are_unsafe = jnp.any(b_i_unsafe > log_ode_coeff_extreme_upper_clip_inner) | jnp.any(b_i_unsafe < log_ode_coeff_extreme_lower_clip_inner)
    log_coeffs = _apply_bounds(
        log_coeffs_unsafe,
        log_ode_coeff_extreme_lower_clip_inner,
        log_ode_coeff_extreme_upper_clip_inner,
        bound_mode=bound_mode,
        bound_tau=bound_tau,
    )

    solver_coeffs = jnp.exp(log_coeffs)
    # --- Data Likelihood Part ---
    # Solve the ODE for this individual with the current b_i guess
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)

    #_solver_model_coeffs_i = jnp.reshape(solver_coeffs, (1, -1))
    #_ode_t0_val_i = jnp.reshape(ode_t0_val_i, (1, -1))
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
    #jax.debug.print("Solving Inner Optmizer IVP . . .")
    inner_debug_print = False
    if use_jax_debug_print and inner_debug_print:
        jax.debug.print("""
Subject {subject_idx_i} ===========

ode_active_status:
{subject_ode_active_status_i}

solver_coeffs:
{solver_coeffs}


ode_t0_val_i:
{ode_t0_val_i}

dose_mass_i:
{dose_mass_i}

time_mask_y_i:
{time_mask_y_i}

padded_y_i:
{padded_y_i}

sigma2_add:
{sigma2_add}

sigma_prop:
{sigma_prop}

End Subject {subject_idx_i} =============
                    """,
            subject_ode_active_status_i = subject_ode_active_status_i,
            subject_idx_i = subject_idx_i,
            solver_coeffs = solver_coeffs,
            ode_t0_val_i = ode_t0_val_i,
            dose_mass_i = dose_mass_i,
            time_mask_y_i = time_mask_y_i,
            padded_y_i = padded_y_i,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,

                    )
    #for ode_i_ivp_solver in compiled_ivp_solver:
    total_data_loss = 0.0
    any_ode_failed = False
    ode_data_loss = jnp.zeros(subject_ode_active_status_i.shape[-1])
    for ode_idx, _ode_i_ivp_solver in enumerate(compiled_ivp_solver):
        #this control statements should be jax.lax.cond
        ode_i_subject_is_active_tracer = subject_ode_active_status_i[ode_idx]

        def compute_active_ode_loss(operands):

            (_ode_i_ode_t0_val_i,
            _ode_i_solver_coeffs,
            _ode_i_dose_mass_i,
            _ode_i_time_mask_y_i,
            _ode_i_padded_y_i,
            _ode_i_sigma2_add,
            _ode_i_sigma_prop,) = operands

            _ode_i_ode_t0_val_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_ode_t0_val_i, 0.0)
            #_ode_i_solver_coeffs = jnp.where(ode_i_subject_is_active_tracer, _ode_i_solver_coeffs, 0.0)
            _ode_i_dose_mass_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_dose_mass_i, 0.0)
            _ode_i_time_mask_y_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_time_mask_y_i, 0.0)

            if next_occ_teval_idx_i is not None and next_occ_teval_idx_i[ode_idx] is not None:
                _ode_i_padded_full_preds_i, ode_i_padded_pred_y_i = _ode_i_ivp_solver(
                    _ode_i_ode_t0_val_i,
                    _ode_i_solver_coeffs,
                    _ode_i_dose_mass_i,
                    next_occ_teval_idx_i[ode_idx],
                    occ_active_i[ode_idx],
                )
            else:
                _ode_i_padded_full_preds_i, ode_i_padded_pred_y_i = _ode_i_ivp_solver(
                    _ode_i_ode_t0_val_i,
                    _ode_i_solver_coeffs,
                    _ode_i_dose_mass_i,
                )
            #jax.debug.print("padded_preds_i shape: {s}", s = padded_pred_y_i.shape)
            #jax.debug.print("time_mask_y_i shape: {s}", s = time_mask_y_i.shape)
            #jax.debug.print("padded_y_i shape: {s}", s = padded_y_i.shape)

            is_nan_pred = jnp.isnan(ode_i_padded_pred_y_i).any() | jnp.isinf(ode_i_padded_pred_y_i).any() | ~jnp.isfinite(ode_i_padded_pred_y_i).any()
            ode_i_padded_pred_y_i = jnp.where(is_nan_pred, 0.0, ode_i_padded_pred_y_i)

            _ode_i_masked_residuals_i = jnp.where(_ode_i_time_mask_y_i, _ode_i_padded_y_i - ode_i_padded_pred_y_i, 0.0).flatten()
            # Compute residuals only for observed time points
            #jax.debug.print("masked_residuals_i shape: {s}", s = masked_residuals_i.shape)
            #n_t = unpadded_y_i_len # Number of actual observations for subject i
            #jax.debug.print("unpadded_y_i_len shape: {s}", s = unpadded_y_i_len.shape)

            #sigma2_combined is either a vector of shape n, in which case sigma_prop and sigma2_add are floats
            # or matrix of shape nxn, in which case sigma_prop and sigma2_add are nxn matrices
            #the following operations are ONLY for the vector case
            _ode_i_propagate_sigma2 = propagate_sigma2_arr[ode_idx]
            _sigma2_combined = _ode_i_propagate_sigma2(ode_i_padded_pred_y_i, _ode_i_sigma2_add, _ode_i_sigma_prop)
            #pretty sure the jnp.where clip below cannot come into play because of the clipping I do
            #during the unpacking phase.
            _sigma2_combined = jnp.where(_sigma2_combined < 1e-12, 1e-12, _sigma2_combined)

            if use_surrogate_neg2ll:
                log_likelihood_constant = jnp.log(_sigma2_combined)
            else:
                log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2_combined)
            #tmp_ll_const = jnp.repeat(log_likelihood_constant, time_mask_y_i.shape[0])
            n_t_term = jnp.sum(jnp.where(_ode_i_time_mask_y_i, log_likelihood_constant, 0.0))

            weighted_sq_resid = (_ode_i_masked_residuals_i ** 2) / _sigma2_combined
            residuals_term = jnp.sum(jnp.where(_ode_i_time_mask_y_i, weighted_sq_resid, 0.0))
            loss_data = n_t_term + residuals_term
            #loss_data = jnp.where(is_nan_pred, 1e12, loss_data)

            #below does not work when n_t is different for each subject
            #apparently this litteraly lays out a loop like 'sum jnp.log( . . . ) n_t times'
            #which means this line has a different length when n_t is not the same for all subs
            #neg2_ll_data = (n_t * jnp.log(2 * jnp.pi)
            #                + n_t * jnp.log(_sigma2)
            #                + sum_sq_residuals / _sigma2)
            if use_jax_debug_print and inner_debug_print:
                jax.debug.print("Subject {subject_idx_i} ODE{ode_idx} Inner Loss: {loss_data}", loss_data = loss_data, subject_idx_i = subject_idx_i,ode_idx=ode_idx )
            return loss_data, is_nan_pred

        # Static rank check: slice ODE axis 1 when occasion-varying (3D: K, n_ode, n_coeffs),
        # or axis 0 when constant across occasions (2D: n_ode, n_coeffs).
        coeffs_for_ode = solver_coeffs[:, ode_idx, :] if solver_coeffs.ndim == 3 else (solver_coeffs[ode_idx, :] if solver_coeffs.ndim >= 2 else solver_coeffs)
        operand_tuple = (
            ode_t0_val_i[ode_idx],
            coeffs_for_ode,
            dose_mass_i[ode_idx],
            time_mask_y_i[ode_idx],
            padded_y_i[ode_idx],
            sigma2_add[ode_idx],
            sigma_prop[ode_idx],
        )
        if use_jax_debug_print and inner_debug_print:
            jax.debug.print(
                        """
INNER PER ODE LOOP Subject {subject_idx_i} ===========

ode_idx:
{ode_idx}

ode_i_subject_is_active_tracer
{ode_i_subject_is_active_tracer}



END Subject {subject_idx_i} ===========
                        """,
                        subject_idx_i = subject_idx_i,
                        ode_idx = ode_idx,
                        ode_i_subject_is_active_tracer = ode_i_subject_is_active_tracer,


                        )

        # Control Flow: Why we use unconditional evaluation + `jnp.where` rather than `jax.lax.cond` here:
        # `FOCE_inner_loss_fn` is differentiated by Optimistix *inside* an outer `jax.vmap` across subjects
        # (`vmap(grad(FOCE_inner_loss_fn))`). Wrapping `diffeqsolve` in `jax.lax.cond` inside `vmap(grad(...))`
        # when `ode_i_subject_is_active_tracer` varies across subjects causes JAX's `_cond_transpose` +
        # `_cond_batching_rule` to `lax.select` Diffrax's `RecursiveCheckpointAdjoint` step-counter residuals
        # (`num_steps`), crashing Equinox's backward checkpoint loader with `EquinoxRuntimeError: Nonconstant batch`.
        # Instead, we evaluate `compute_active_ode_loss` unconditionally and mask both `ode_i_data_loss` (to zero
        # the scalar cotangent in reverse-mode AD) and `is_nan_pred` (so an inactive ODE failure never poisons
        # `any_ode_failed` for an active subject).
        ode_i_data_loss, is_nan_pred = compute_active_ode_loss(operand_tuple)
        ode_i_data_loss = jnp.where(ode_i_subject_is_active_tracer, ode_i_data_loss, 0.0)
        is_nan_pred = jnp.where(ode_i_subject_is_active_tracer, is_nan_pred, False)
        if use_jax_debug_print and inner_debug_print:
            jax.debug.print("""
SUBJECT {subject_idx_i} Completed Opt for ODE {ode_idx}
ode_i_data_loss:
{ode_i_data_loss}
                        """,
                        subject_idx_i = subject_idx_i,
                        ode_idx = ode_idx,
                        ode_i_data_loss = ode_i_data_loss,
                        )
        ode_data_loss = ode_data_loss.at[ode_idx].set(ode_i_data_loss)
        total_data_loss = total_data_loss + ode_i_data_loss
        any_ode_failed = any_ode_failed | is_nan_pred
    # --- Prior Penalty Part ---
    # Estimate 1x regardless the # of odes because there is only ONE omega2 matrix
    # Calculate the penalty from the random effects distribution
    # b_i.T @ inv(omega2) @ b_i + log(det(omega2))
    if inv_omega2 is not None and log_det_omega2 is not None:
        prior_penalty = b_i_safe @ (inv_omega2 @ b_i_safe)
        log_det_omega = log_det_omega2
    else:
        L, low = jax.scipy.linalg.cho_factor(omega2, lower=True)
        log_det_omega = 2 * jnp.sum(jnp.log(jnp.diag(L)))
        prior_penalty = b_i_safe @ jax.scipy.linalg.cho_solve((L, True), b_i_safe)

    if use_surrogate_neg2ll:
        loss_prior = log_det_omega + prior_penalty
    else:
        neg2ll_prior = (n_random_effects * jnp.log(2 * jnp.pi)
                        + log_det_omega
                        + prior_penalty)
        loss_prior = neg2ll_prior
    #jax.debug.print("neg2ll_prior shape: {s}", s = neg2ll_prior.shape)
    #jax.debug.print("neg2_ll_data shape: {s}", s = neg2_ll_data.shape)
    loss =  total_data_loss + loss_prior
    is_invalid_inner_state = b_i_is_unsafe | log_coeffs_are_unsafe | any_ode_failed
    loss = jnp.where(is_invalid_inner_state, 1000000000000.0, loss)

    if use_jax_debug_print and inner_debug_print:

        jax.debug.print("""
subject_idx_i:
{subject_idx_i}

subject_coeff_w_fe_i:
{subject_coeff_w_fe_i}

b_i:
{b_i}

b_i_unsafe:
{b_i_unsafe}

b_i_safe:
{b_i_safe}

b_i_work:
{b_i_work}

log_coeffs_unsafe:
{log_coeffs_unsafe}

log_coeffs:
{log_coeffs}

loss:
{loss}

total_loss_data:
{total_data_loss}

ode_data_loss:
{ode_data_loss}

loss_prior:
{loss_prior}



                   """,
    subject_idx_i = subject_idx_i,
   subject_coeff_w_fe_i = subject_coeff_w_fe_i,
log_coeffs_unsafe = log_coeffs_unsafe,
log_coeffs = log_coeffs,
b_i = b_i,
b_i_unsafe = b_i_unsafe,
b_i_work = b_i_work,
b_i_safe = b_i_safe,
loss = loss,
total_data_loss = total_data_loss,
loss_prior = loss_prior,
ode_data_loss = ode_data_loss
   )


    return loss


def estimate_foce_curvature_penalty_chol(
    all_hessians: Float[Array, "n_subjects n_etas n_etas"],
    omega2: Float[Array, "n_etas n_etas"],
    jitter: float = 1e-6,
    inv_omega2: Optional[Float[Array, "n_etas n_etas"]] = None,
    **kwargs: Any,
) -> Tuple[Float[Array, ""], Float[Array, "n_subjects"]]:
    r"""Calculate the FOCE-I Laplace approximation curvature penalty via Cholesky decomposition.

    Evaluates the sum of individual log-determinants of the second-order Hessian of the
    conditional negative log-likelihood with respect to random effects $b_i$:
    $$\sum_{i=1}^N \ln \left| \frac{1}{2} H_{i} + \Omega^{-1} \right|$$
    where $H_i = \nabla_{b_i}^2 \ell_i(b_i)$ is stabilized by adding a diagonal jitter
    matrix $\epsilon I$ to guarantee positive definiteness.

    Args:
        all_hessians: Batched array of Hessian matrices $\nabla_{b_i}^2 \ell_i(b_i)$ of shape
            `(n_subjects, n_etas, n_etas)`.
        omega2: Random-effects covariance matrix $\Omega$ of shape `(n_etas, n_etas)`.
        jitter: Small positive diagonal constant added to each Hessian for numerical stability.
        inv_omega2: Optional precomputed inverse covariance matrix $\Omega^{-1}$.
        **kwargs: Unused keyword arguments.

    Returns:
        Tuple of `(curvature_penalty, curvature_penalty_i)` where:
            - `curvature_penalty`: Total scalar interaction penalty summed across all subjects.
            - `curvature_penalty_i`: Vector of per-subject curvature penalties of shape `(n_subjects,)`.
    """
    if inv_omega2 is None:
        # Invert omega2 via Cholesky decomposition if not precomputed
        L_omega, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
        inv_omega2 = jax.scipy.linalg.cho_solve((L_omega, True), identity)

    # 1. Stabilize: Add jitter to the diagonal of each Hessian to ensure strict positive-definiteness
    num_params = all_hessians.shape[-1]
    jitter_matrix = jnp.eye(num_params) * jitter
    stable_hessians = all_hessians + jitter_matrix

    # Inner term: (1/2)*H_i + Omega^{-1}
    inner_term = (stable_hessians / 2.0) + inv_omega2

    # 2. Cholesky decomposition of stabilized individual curvature matrices
    L = jnp.linalg.cholesky(inner_term)

    # 3. Extract diagonal elements from each Cholesky factor L
    diags = jnp.diagonal(L, axis1=-2, axis2=-1)

    # 4. Compute log-determinant: ln|H| = 2 * sum(ln(diag(L)))
    curvature_penalty_i = 2 * jnp.sum(jnp.nan_to_num(jnp.log(diags), nan=0.0, neginf=0.0), axis=-1)

    # 5. Sum across all subjects for the total population interaction penalty
    curvature_penalty = jnp.sum(curvature_penalty_i)

    return curvature_penalty, curvature_penalty_i


def compute_w_gn(pred_y, s2_add, s_prop, propagate_sigma2, dR_df):
    r"""Gauss-Newton weight: w_GN = 2 / R + (dR/df)^2 / R^2."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    return 2.0 / R + (dR ** 2) / (R ** 2)


def compute_dw_df(pred_y, s2_add, s_prop, propagate_sigma2, dR_df, d2R_df2):
    r"""Derivative of w_GN wrt predicted observable f."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    d2R = d2R_df2(pred_y, s2_add, s_prop)
    return -2.0 * dR / (R ** 2) + 2.0 * dR * d2R / (R ** 2) - 2.0 * (dR ** 3) / (R ** 3)


def compute_dw_ds2_add(pred_y, s2_add, s_prop, propagate_sigma2, dR_df, dR_dsigma2_add, d2R_df_dsigma2_add):
    r"""Derivative of w_GN wrt additive variance parameter sigma2_add."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    dR_ds = dR_dsigma2_add(pred_y, s2_add, s_prop)
    d2R_dfs = d2R_df_dsigma2_add(pred_y, s2_add, s_prop)
    return -2.0 * dR_ds / (R ** 2) + 2.0 * dR * d2R_dfs / (R ** 2) - 2.0 * (dR ** 2) * dR_ds / (R ** 3)


def compute_dw_dsprop(pred_y, s2_add, s_prop, propagate_sigma2, dR_df, dR_dsigma_prop, d2R_df_dsigma_prop):
    r"""Derivative of w_GN wrt proportional error parameter sigma_prop."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    dR_ds = dR_dsigma_prop(pred_y, s2_add, s_prop)
    d2R_dfs = d2R_df_dsigma_prop(pred_y, s2_add, s_prop)
    return -2.0 * dR_ds / (R ** 2) + 2.0 * dR * d2R_dfs / (R ** 2) - 2.0 * (dR ** 2) * dR_ds / (R ** 3)


def compute_d2w_df2(pred_y, s2_add, s_prop, propagate_sigma2, dR_df, d2R_df2, d3R_df3):
    r"""Second derivative of w_GN wrt predicted observable f."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    d2R = d2R_df2(pred_y, s2_add, s_prop)
    d3R = d3R_df3(pred_y, s2_add, s_prop)
    return (
        -2.0 * d2R / (R ** 2)
        + 4.0 * (dR ** 2) / (R ** 3)
        + 2.0 * (d2R ** 2 + dR * d3R) / (R ** 2)
        - 10.0 * (dR ** 2) * d2R / (R ** 3)
        + 6.0 * (dR ** 4) / (R ** 4)
    )


def compute_d2w_df_ds2_add(
    pred_y,
    s2_add,
    s_prop,
    propagate_sigma2,
    dR_df,
    dR_dsigma2_add,
    d2R_df2,
    d2R_df_dsigma2_add,
    d3R_df2_dsigma2_add,
):
    r"""Second derivative of w_GN wrt f and additive variance sigma2_add."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    d2R = d2R_df2(pred_y, s2_add, s_prop)
    dRa = dR_dsigma2_add(pred_y, s2_add, s_prop)
    d2R_fa = d2R_df_dsigma2_add(pred_y, s2_add, s_prop)
    d3R_ffa = d3R_df2_dsigma2_add(pred_y, s2_add, s_prop)
    return (
        4.0 * dR * dRa / (R ** 3)
        - 2.0 * d2R_fa / (R ** 2)
        + 2.0 * (d2R_fa * d2R + dR * d3R_ffa) / (R ** 2)
        - (4.0 * dR * d2R * dRa + 6.0 * (dR ** 2) * d2R_fa) / (R ** 3)
        + 6.0 * (dR ** 3) * dRa / (R ** 4)
    )


def compute_d2w_df_dsprop(
    pred_y,
    s2_add,
    s_prop,
    propagate_sigma2,
    dR_df,
    dR_dsigma_prop,
    d2R_df2,
    d2R_df_dsigma_prop,
    d3R_df2_dsigma_prop,
):
    r"""Second derivative of w_GN wrt f and proportional standard deviation sigma_prop."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    d2R = d2R_df2(pred_y, s2_add, s_prop)
    dRs = dR_dsigma_prop(pred_y, s2_add, s_prop)
    d2R_fs = d2R_df_dsigma_prop(pred_y, s2_add, s_prop)
    d3R_ffs = d3R_df2_dsigma_prop(pred_y, s2_add, s_prop)
    return (
        4.0 * dR * dRs / (R ** 3)
        - 2.0 * d2R_fs / (R ** 2)
        + 2.0 * (d2R_fs * d2R + dR * d3R_ffs) / (R ** 2)
        - (4.0 * dR * d2R * dRs + 6.0 * (dR ** 2) * d2R_fs) / (R ** 3)
        + 6.0 * (dR ** 3) * dRs / (R ** 4)
    )


def compute_d2w_ds2_add2(
    pred_y, s2_add, s_prop, propagate_sigma2, dR_df, dR_dsigma2_add
):
    r"""Second derivative of w_GN wrt additive variance parameter (sigma2_add)^2."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    dRa = dR_dsigma2_add(pred_y, s2_add, s_prop)
    return 4.0 * (dRa ** 2) / (R ** 3) + 6.0 * (dR ** 2) * (dRa ** 2) / (R ** 4)


def compute_d2w_ds2_add_dsprop(
    pred_y,
    s2_add,
    s_prop,
    propagate_sigma2,
    dR_df,
    dR_dsigma2_add,
    dR_dsigma_prop,
    d2R_df_dsigma_prop,
):
    r"""Second derivative of w_GN wrt sigma2_add and sigma_prop."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    dRa = dR_dsigma2_add(pred_y, s2_add, s_prop)
    dRs = dR_dsigma_prop(pred_y, s2_add, s_prop)
    d2R_fs = d2R_df_dsigma_prop(pred_y, s2_add, s_prop)
    return (
        4.0 * dRa * dRs / (R ** 3)
        - 4.0 * dR * d2R_fs * dRa / (R ** 3)
        + 6.0 * (dR ** 2) * dRa * dRs / (R ** 4)
    )


def compute_d2w_dsprop2(
    pred_y,
    s2_add,
    s_prop,
    propagate_sigma2,
    dR_df,
    dR_dsigma_prop,
    d2R_df_dsigma_prop,
    d2R_dsigma_prop2,
    d3R_df_dsigma_prop2,
):
    r"""Second derivative of w_GN wrt proportional parameter (sigma_prop)^2."""
    R = propagate_sigma2(pred_y, s2_add, s_prop)
    dR = dR_df(pred_y, s2_add, s_prop)
    dRs = dR_dsigma_prop(pred_y, s2_add, s_prop)
    d2R_fs = d2R_df_dsigma_prop(pred_y, s2_add, s_prop)
    d2R_ss = d2R_dsigma_prop2(pred_y, s2_add, s_prop)
    d3R_fss = d3R_df_dsigma_prop2(pred_y, s2_add, s_prop)
    return (
        (4.0 * (dRs ** 2) - 2.0 * R * d2R_ss) / (R ** 3)
        + 2.0 * ((d2R_fs ** 2) + dR * d3R_fss) / (R ** 2)
        - (8.0 * dR * d2R_fs * dRs + 2.0 * (dR ** 2) * d2R_ss) / (R ** 3)
        + 6.0 * (dR ** 2) * (dRs ** 2) / (R ** 4)
    )


def make_estimate_foce_curvature_penalty_jacobi_i(
    propagate_sigma2_arr: Tuple[Callable, ...],
    dR_df_arr: Tuple[Callable, ...],
    dR_dsigma2_add_arr: Tuple[Callable, ...],
    dR_dsigma_prop_arr: Tuple[Callable, ...],
    d2R_df2_arr: Tuple[Callable, ...],
    d2R_df_dsigma2_add_arr: Tuple[Callable, ...],
    d2R_df_dsigma_prop_arr: Tuple[Callable, ...],
    jitter: float = 1e-6,
):
    @jax.custom_vjp
    def penalty_i(
        b_i,
        subject_coeff_w_fe_i,
        sigma2_add,
        sigma_prop,
        omega2,
        pred_y_masked_list,
        J_conc_wrt_eta_masked_list,
        J_conc_wrt_theta_masked_list,
        H_conc_wrt_eta_masked_list,
        H_conc_wrt_eta_theta_masked_list,
        mask_y_list,
        is_active_list,
        group_idx_add_list,
        group_idx_prop_list,
    ):
        n_odes = len(pred_y_masked_list)
        n_eta = b_i.shape[0]
        H_GN_total = jnp.zeros((n_eta, n_eta), dtype=b_i.dtype)

        for m in range(n_odes):
            is_active = is_active_list[m]
            mask_t = mask_y_list[m]
            pred_y = pred_y_masked_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]

            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                if getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] > 1 and g_add is not None:
                    s2_t = jnp.where(g_add >= 0, ode_s2[jnp.maximum(g_add, 0)], 0.0)
                elif getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] == 1:
                    s2_t = ode_s2[0]
                else:
                    s2_t = ode_s2
            else:
                s2_t = sigma2_add[m] if getattr(sigma2_add, "ndim", 0) > 0 else sigma2_add

            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                if getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] > 1 and g_prop is not None:
                    sp_t = jnp.where(g_prop >= 0, ode_sp[jnp.maximum(g_prop, 0)], 0.0)
                elif getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] == 1:
                    sp_t = ode_sp[0]
                else:
                    sp_t = ode_sp
            else:
                sp_t = sigma_prop[m] if getattr(sigma_prop, "ndim", 0) > 0 else sigma_prop

            w = compute_w_gn(pred_y, s2_t, sp_t, propagate_sigma2_arr[m], dR_df_arr[m])
            w_masked = jnp.where(mask_t, w, 0.0)
            H_m = jnp.einsum('t, ti, tj -> ij', w_masked, J_b, J_b)
            H_GN_total += jnp.where(is_active, H_m, 0.0)

        has_any_active = jnp.any(jnp.stack(is_active_list))
        inv_omega = _safe_spd_inv(omega2)
        M = 0.5 * H_GN_total + inv_omega + jitter * jnp.eye(n_eta)
        return jnp.where(has_any_active, _safe_spd_logdet(M), 0.0)

    def penalty_i_fwd(
        b_i,
        subject_coeff_w_fe_i,
        sigma2_add,
        sigma_prop,
        omega2,
        pred_y_masked_list,
        J_conc_wrt_eta_masked_list,
        J_conc_wrt_theta_masked_list,
        H_conc_wrt_eta_masked_list,
        H_conc_wrt_eta_theta_masked_list,
        mask_y_list,
        is_active_list,
        group_idx_add_list,
        group_idx_prop_list,
    ):
        val = penalty_i(
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        )
        res = (
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        )
        return val, res

    def penalty_i_bwd(res, g):
        (
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        ) = res

        n_odes = len(pred_y_masked_list)
        n_eta = b_i.shape[0]
        H_GN_total = jnp.zeros((n_eta, n_eta), dtype=b_i.dtype)

        w_list = []
        dw_df_list = []
        s2_t_list = []
        sp_t_list = []

        for m in range(n_odes):
            is_active = is_active_list[m]
            mask_t = mask_y_list[m]
            pred_y = pred_y_masked_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]

            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                if getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] > 1 and g_add is not None:
                    s2_t = jnp.where(g_add >= 0, ode_s2[jnp.maximum(g_add, 0)], 0.0)
                elif getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] == 1:
                    s2_t = ode_s2[0]
                else:
                    s2_t = ode_s2
            else:
                s2_t = sigma2_add[m] if getattr(sigma2_add, "ndim", 0) > 0 else sigma2_add

            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                if getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] > 1 and g_prop is not None:
                    sp_t = jnp.where(g_prop >= 0, ode_sp[jnp.maximum(g_prop, 0)], 0.0)
                elif getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] == 1:
                    sp_t = ode_sp[0]
                else:
                    sp_t = ode_sp
            else:
                sp_t = sigma_prop[m] if getattr(sigma_prop, "ndim", 0) > 0 else sigma_prop

            w = compute_w_gn(pred_y, s2_t, sp_t, propagate_sigma2_arr[m], dR_df_arr[m])
            w_masked = jnp.where(mask_t, w, 0.0)
            dw_df = compute_dw_df(pred_y, s2_t, sp_t, propagate_sigma2_arr[m], dR_df_arr[m], d2R_df2_arr[m])
            dw_df_masked = jnp.where(mask_t, dw_df, 0.0)

            H_m = jnp.einsum('t, ti, tj -> ij', w_masked, J_b, J_b)
            H_GN_total += jnp.where(is_active, H_m, 0.0)

            w_list.append(w_masked)
            dw_df_list.append(dw_df_masked)
            s2_t_list.append(s2_t)
            sp_t_list.append(sp_t)

        inv_omega = _safe_spd_inv(omega2)
        M = 0.5 * H_GN_total + inv_omega + jitter * jnp.eye(n_eta)
        C = _safe_spd_inv(M)

        g_b = jnp.zeros(n_eta, dtype=b_i.dtype)
        g_theta_list = []
        g_s2_list = []
        g_sp_list = []

        for m in range(n_odes):
            is_active = is_active_list[m]
            mask_t = mask_y_list[m]
            pred_y = pred_y_masked_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]
            J_th = J_conc_wrt_theta_masked_list[m]
            H_bb = H_conc_wrt_eta_masked_list[m]
            H_bth = H_conc_wrt_eta_theta_masked_list[m]

            w_masked = w_list[m]
            dw_df_masked = dw_df_list[m]
            s2_t = s2_t_list[m]
            sp_t = sp_t_list[m]

            q = jnp.einsum('ti, ij, tj -> t', J_b, C, J_b)
            term1_b = 0.5 * jnp.einsum('t, ti -> i', q * dw_df_masked, J_b)
            term2_b = jnp.einsum('t, tj, ji, tip -> p', w_masked, J_b, C, H_bb)
            g_b_m = term1_b + term2_b
            g_b += jnp.where(is_active, g_b_m, 0.0)

            if subject_coeff_w_fe_i.ndim == 3:
                n_occ_bwd = subject_coeff_w_fe_i.shape[0]
                n_p_bwd = subject_coeff_w_fe_i.shape[2]
                if J_th.shape[-1] == n_occ_bwd * n_p_bwd:
                    term1_th = 0.5 * jnp.einsum('t, tp -> p', q * dw_df_masked, J_th)
                    term2_th = jnp.einsum('t, tj, ji, tip -> p', w_masked, J_b, C, H_bth)
                    g_th_m = (term1_th + term2_th).reshape(n_occ_bwd, n_p_bwd)
                else:
                    n_params_bwd = J_th.shape[-1]
                    term1_th = 0.5 * jnp.einsum(
                        "kt, ktp -> kp",
                        (q * dw_df_masked).reshape(n_occ_bwd, -1),
                        J_th.reshape(n_occ_bwd, -1, n_params_bwd),
                    )
                    term2_th = jnp.einsum(
                        "kt, ktj, ji, ktijp -> kp",
                        w_masked.reshape(n_occ_bwd, -1),
                        J_b.reshape(n_occ_bwd, -1, n_eta),
                        C,
                        H_bth.reshape(n_occ_bwd, -1, n_eta, n_params_bwd),
                    )
                    g_th_m = term1_th + term2_th
            else:
                term1_th = 0.5 * jnp.einsum('t, tp -> p', q * dw_df_masked, J_th)
                term2_th = jnp.einsum('t, tj, ji, tip -> p', w_masked, J_b, C, H_bth)
                g_th_m = term1_th + term2_th
            g_theta_list.append(jnp.where(is_active, g_th_m, jnp.zeros_like(g_th_m)))

            dw_ds2 = compute_dw_ds2_add(pred_y, s2_t, sp_t, propagate_sigma2_arr[m], dR_df_arr[m], dR_dsigma2_add_arr[m], d2R_df_dsigma2_add_arr[m])
            dw_ds2_masked = jnp.where(mask_t, dw_ds2, 0.0)
            g_s2_t = 0.5 * q * dw_ds2_masked

            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                G_add = ode_s2.shape[0] if getattr(ode_s2, "ndim", 0) > 0 else 0
                if G_add > 1 and g_add is not None:
                    M_add = jax.nn.one_hot(g_add, G_add, dtype=g_s2_t.dtype)
                    g_s2_ode = jnp.einsum('t, tg -> g', g_s2_t, M_add)
                elif G_add == 1:
                    g_s2_ode = jnp.array([jnp.sum(g_s2_t)], dtype=g_s2_t.dtype)
                else:
                    g_s2_ode = jnp.zeros((0,), dtype=g_s2_t.dtype)
                g_s2_list.append(jnp.where(is_active, g_s2_ode, jnp.zeros_like(g_s2_ode)))
            else:
                g_s2_ode = jnp.sum(g_s2_t)
                g_s2_list.append(jnp.where(is_active, g_s2_ode, 0.0))

            dw_dsp = compute_dw_dsprop(pred_y, s2_t, sp_t, propagate_sigma2_arr[m], dR_df_arr[m], dR_dsigma_prop_arr[m], d2R_df_dsigma_prop_arr[m])
            dw_dsp_masked = jnp.where(mask_t, dw_dsp, 0.0)
            g_sp_t = 0.5 * q * dw_dsp_masked

            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                G_prop = ode_sp.shape[0] if getattr(ode_sp, "ndim", 0) > 0 else 0
                if G_prop > 1 and g_prop is not None:
                    M_prop = jax.nn.one_hot(g_prop, G_prop, dtype=g_sp_t.dtype)
                    g_sp_ode = jnp.einsum('t, tg -> g', g_sp_t, M_prop)
                elif G_prop == 1:
                    g_sp_ode = jnp.array([jnp.sum(g_sp_t)], dtype=g_sp_t.dtype)
                else:
                    g_sp_ode = jnp.zeros((0,), dtype=g_sp_t.dtype)
                g_sp_list.append(jnp.where(is_active, g_sp_ode, jnp.zeros_like(g_sp_ode)))
            else:
                g_sp_ode = jnp.sum(g_sp_t)
                g_sp_list.append(jnp.where(is_active, g_sp_ode, 0.0))

        has_any_active = jnp.any(jnp.stack(is_active_list))
        g_eff = jnp.where(has_any_active, g, 0.0)

        g_b = g_eff * g_b
        if subject_coeff_w_fe_i.ndim == 3:
            g_theta = g_eff * jnp.stack(g_theta_list, axis=1)
        elif subject_coeff_w_fe_i.ndim == 2:
            g_theta = g_eff * jnp.stack(g_theta_list, axis=0)
        else:
            g_theta = g_eff * g_theta_list[0]

        if isinstance(sigma2_add, tuple):
            g_s2 = tuple(g_eff * g_val for g_val in g_s2_list)
        elif getattr(sigma2_add, "ndim", 0) == 0:
            g_s2 = g_eff * jnp.sum(jnp.stack(g_s2_list))
        else:
            g_s2 = g_eff * jnp.stack(g_s2_list)

        if isinstance(sigma_prop, tuple):
            g_sp = tuple(g_eff * g_val for g_val in g_sp_list)
        elif getattr(sigma_prop, "ndim", 0) == 0:
            g_sp = g_eff * jnp.sum(jnp.stack(g_sp_list))
        else:
            g_sp = g_eff * jnp.stack(g_sp_list)

        g_omega = - g_eff * 0.5 * (inv_omega @ C @ inv_omega + (inv_omega @ C @ inv_omega).T)

        return (g_b, g_theta, g_s2, g_sp, g_omega, None, None, None, None, None, None, None, None, None)

    penalty_i.defvjp(penalty_i_fwd, penalty_i_bwd)
    return penalty_i


def ode_idx_has_groups(param_tuple, idx):
    if not isinstance(param_tuple, tuple) or idx >= len(param_tuple):
        return False
    val = param_tuple[idx]
    return getattr(val, "ndim", 0) > 0 and val.shape[0] > 1


def estimate_foce_curvature_penalty_jacobi_batch(
    b_batch,
    subject_coeff_w_fe,
    sigma2_add,
    sigma_prop,
    omega2,
    pred_y_masked_list,
    J_conc_wrt_eta_masked_list,
    J_conc_wrt_theta_masked_list,
    H_conc_wrt_eta_masked_list,
    H_conc_wrt_eta_theta_masked_list,
    time_mask_y,
    subject_ode_active_status,
    obs_error_group_idx_add_arr=None,
    obs_error_group_idx_prop_arr=None,
    propagate_sigma2_arr=None,
    dR_df_arr=None,
    dR_dsigma2_add_arr=None,
    dR_dsigma_prop_arr=None,
    d2R_df2_arr=None,
    d2R_df_dsigma2_add_arr=None,
    d2R_df_dsigma_prop_arr=None,
    jitter=1e-6,
    **kwargs,
):
    r"""Batched FOCE-I curvature penalty calculation via Jacobi's theorem custom VJP across all subjects."""
    penalty_i_fn = make_estimate_foce_curvature_penalty_jacobi_i(
        propagate_sigma2_arr=propagate_sigma2_arr,
        dR_df_arr=dR_df_arr,
        dR_dsigma2_add_arr=dR_dsigma2_add_arr,
        dR_dsigma_prop_arr=dR_dsigma_prop_arr,
        d2R_df2_arr=d2R_df2_arr,
        d2R_df_dsigma2_add_arr=d2R_df_dsigma2_add_arr,
        d2R_df_dsigma_prop_arr=d2R_df_dsigma_prop_arr,
        jitter=jitter,
    )

    n_subjects = b_batch.shape[0]
    n_odes = len(pred_y_masked_list)

    pred_y_stopped = [jax.lax.stop_gradient(pred_y_masked_list[m]) for m in range(n_odes)]
    J_b_stopped = [jax.lax.stop_gradient(J_conc_wrt_eta_masked_list[m]) for m in range(n_odes)]
    J_th_stopped = [jax.lax.stop_gradient(J_conc_wrt_theta_masked_list[m]) for m in range(n_odes)]
    H_bb_stopped = [jax.lax.stop_gradient(H_conc_wrt_eta_masked_list[m]) for m in range(n_odes)]
    H_bth_stopped = [jax.lax.stop_gradient(H_conc_wrt_eta_theta_masked_list[m]) for m in range(n_odes)]
    mask_stopped = [jnp.asarray(time_mask_y[m]) for m in range(n_odes)]
    act_status_jnp = jnp.asarray(subject_ode_active_status)
    act_stopped = [act_status_jnp[:, m] for m in range(n_odes)]

    g_add_stopped = [
        jnp.asarray(obs_error_group_idx_add_arr[m]) if obs_error_group_idx_add_arr is not None and m < len(obs_error_group_idx_add_arr) and obs_error_group_idx_add_arr[m] is not None else None
        for m in range(n_odes)
    ]
    g_prop_stopped = [
        jnp.asarray(obs_error_group_idx_prop_arr[m]) if obs_error_group_idx_prop_arr is not None and m < len(obs_error_group_idx_prop_arr) and obs_error_group_idx_prop_arr[m] is not None else None
        for m in range(n_odes)
    ]

    def solve_subject_k(k):
        pred_k = [pred_y_stopped[m][k] for m in range(n_odes)]
        J_b_k = [J_b_stopped[m][k] for m in range(n_odes)]
        J_th_k = [J_th_stopped[m][k] for m in range(n_odes)]
        H_bb_k = [H_bb_stopped[m][k] for m in range(n_odes)]
        H_bth_k = [H_bth_stopped[m][k] for m in range(n_odes)]
        mask_k = [mask_stopped[m][k] for m in range(n_odes)]
        act_k = [act_stopped[m][k] for m in range(n_odes)]
        g_add_k = [g_add_stopped[m][k] if g_add_stopped[m] is not None else None for m in range(n_odes)]
        g_prop_k = [g_prop_stopped[m][k] if g_prop_stopped[m] is not None else None for m in range(n_odes)]

        return penalty_i_fn(
            b_batch[k],
            subject_coeff_w_fe[k],
            sigma2_add,
            sigma_prop,
            omega2,
            pred_k,
            J_b_k,
            J_th_k,
            H_bb_k,
            H_bth_k,
            mask_k,
            act_k,
            g_add_k,
            g_prop_k,
        )

    penalties = jax.vmap(solve_subject_k)(jnp.arange(n_subjects))
    total_penalty = jnp.sum(penalties)
    return total_penalty, penalties


def compute_obs_likelihood_derivatives_t(
    res_t,
    R_t,
    dR_df_t,
    d2R_df2_t,
    d3R_df3_t,
    dR_ds2_t,
    dR_dsp_t,
    d2R_df_ds2_t,
    d2R_df_dsp_t,
    d3R_df2_ds2_t,
    d3R_df2_dsp_t,
):
    r"""Compute scalar per-observation likelihood derivatives wrt prediction f and error parameters sigma."""
    r = res_t
    R = R_t
    dR = dR_df_t
    d2R = d2R_df2_t
    d3R = d3R_df3_t

    inv_R = 1.0 / R
    inv_R2 = inv_R ** 2
    inv_R3 = inv_R ** 3
    inv_R4 = inv_R ** 4
    r2 = r ** 2
    dR2 = dR ** 2
    dR3 = dR ** 3

    g_y = -2.0 * r * inv_R - r2 * inv_R2 * dR + inv_R * dR
    w_obs = (
        2.0 * inv_R
        + 4.0 * r * inv_R2 * dR
        + 2.0 * r2 * inv_R3 * dR2
        - r2 * inv_R2 * d2R
        - inv_R2 * dR2
        + inv_R * d2R
    )
    u_obs = (
        - 6.0 * inv_R2 * dR
        - 12.0 * r * inv_R3 * dR2
        + 6.0 * r * inv_R2 * d2R
        - 6.0 * r2 * inv_R4 * dR3
        + 6.0 * r2 * inv_R3 * dR * d2R
        - r2 * inv_R2 * d3R
        + 2.0 * inv_R3 * dR3
        - 3.0 * inv_R2 * dR * d2R
        + inv_R * d3R
    )

    def _cross_sigma(R_s, dR_s, d2R_s):
        dg_s = (
            2.0 * r * inv_R2 * R_s
            + 2.0 * r2 * inv_R3 * dR * R_s
            - r2 * inv_R2 * dR_s
            - inv_R2 * dR * R_s
            + inv_R * dR_s
        )
        dw_s = (
            - 2.0 * inv_R2 * R_s
            - 8.0 * r * inv_R3 * dR * R_s
            + 4.0 * r * inv_R2 * dR_s
            - 6.0 * r2 * inv_R4 * dR2 * R_s
            + 4.0 * r2 * inv_R3 * dR * dR_s
            + 2.0 * r2 * inv_R3 * d2R * R_s
            - r2 * inv_R2 * d2R_s
            + 2.0 * inv_R3 * dR2 * R_s
            - 2.0 * inv_R2 * dR * dR_s
            - inv_R2 * d2R * R_s
            + inv_R * d2R_s
        )
        return dg_s, dw_s

    dg_y_ds2, dw_obs_ds2 = _cross_sigma(dR_ds2_t, d2R_df_ds2_t, d3R_df2_ds2_t)
    dg_y_dsp, dw_obs_dsp = _cross_sigma(dR_dsp_t, d2R_df_dsp_t, d3R_df2_dsp_t)

    return g_y, w_obs, u_obs, dg_y_ds2, dg_y_dsp, dw_obs_ds2, dw_obs_dsp


def make_estimate_laplace_curvature_penalty_jacobi_i(
    propagate_sigma2_arr: Tuple[Callable, ...],
    dR_df_arr: Tuple[Callable, ...],
    dR_dsigma2_add_arr: Tuple[Callable, ...],
    dR_dsigma_prop_arr: Tuple[Callable, ...],
    d2R_df2_arr: Tuple[Callable, ...],
    d2R_df_dsigma2_add_arr: Tuple[Callable, ...],
    d2R_df_dsigma_prop_arr: Tuple[Callable, ...],
    d3R_df3_arr: Tuple[Callable, ...],
    d3R_df2_dsigma2_add_arr: Tuple[Callable, ...],
    d3R_df2_dsigma_prop_arr: Tuple[Callable, ...],
    eps_eig: float = 1e-6,
):
    r"""Construct a custom VJP function evaluating the True Laplace curvature penalty with analytical gradients."""
    @jax.custom_vjp
    def penalty_i(
        b_i,
        subject_coeff_w_fe_i,
        sigma2_add,
        sigma_prop,
        omega2,
        y_obs_masked_list,
        pred_y_masked_list,
        J_conc_wrt_eta_masked_list,
        J_conc_wrt_theta_masked_list,
        H_conc_wrt_eta_masked_list,
        H_conc_wrt_eta_theta_masked_list,
        T_conc_wrt_eta_masked_list,
        T_conc_wrt_eta_eta_theta_masked_list,
        mask_y_list,
        is_active_list,
        group_idx_add_list,
        group_idx_prop_list,
    ):
        n_odes = len(pred_y_masked_list)
        n_eta = b_i.shape[0]
        H_true_total = jnp.zeros((n_eta, n_eta), dtype=b_i.dtype)

        for m in range(n_odes):
            is_active = is_active_list[m]
            mask_t = mask_y_list[m]
            y_obs = y_obs_masked_list[m]
            pred_y = pred_y_masked_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]
            H_bb = H_conc_wrt_eta_masked_list[m]

            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                if getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] > 1 and g_add is not None:
                    s2_t = jnp.where(g_add >= 0, ode_s2[jnp.maximum(g_add, 0)], 0.0)
                elif getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] == 1:
                    s2_t = ode_s2[0]
                else:
                    s2_t = ode_s2
            else:
                s2_t = sigma2_add[m] if getattr(sigma2_add, "ndim", 0) > 0 else sigma2_add

            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                if getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] > 1 and g_prop is not None:
                    sp_t = jnp.where(g_prop >= 0, ode_sp[jnp.maximum(g_prop, 0)], 0.0)
                elif getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] == 1:
                    sp_t = ode_sp[0]
                else:
                    sp_t = ode_sp
            else:
                sp_t = sigma_prop[m] if getattr(sigma_prop, "ndim", 0) > 0 else sigma_prop

            res_t = y_obs - pred_y
            R_t = propagate_sigma2_arr[m](pred_y, s2_t, sp_t)
            dR_t = dR_df_arr[m](pred_y, s2_t, sp_t)
            d2R_t = d2R_df2_arr[m](pred_y, s2_t, sp_t)
            d3R_t = d3R_df3_arr[m](pred_y, s2_t, sp_t)

            dR_ds2_t = dR_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            dR_dsp_t = dR_dsigma_prop_arr[m](pred_y, s2_t, sp_t)
            d2R_df_ds2_t = d2R_df_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            d2R_df_dsp_t = d2R_df_dsigma_prop_arr[m](pred_y, s2_t, sp_t)
            d3R_df2_ds2_t = d3R_df2_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            d3R_df2_dsp_t = d3R_df2_dsigma_prop_arr[m](pred_y, s2_t, sp_t)

            g_y, w_obs, _, _, _, _, _ = compute_obs_likelihood_derivatives_t(
                res_t, R_t, dR_t, d2R_t, d3R_t,
                dR_ds2_t, dR_dsp_t, d2R_df_ds2_t, d2R_df_dsp_t, d3R_df2_ds2_t, d3R_df2_dsp_t
            )

            w_masked = jnp.where(mask_t, w_obs, 0.0)
            g_y_masked = jnp.where(mask_t, g_y, 0.0)

            H_m = (
                jnp.einsum('t, ti, tj -> ij', w_masked, J_b, J_b)
                + jnp.einsum('t, tij -> ij', g_y_masked, H_bb)
            )
            H_true_total += jnp.where(is_active, H_m, 0.0)

        inv_omega = _safe_spd_inv(omega2, eps_eig=eps_eig)
        M_true = 0.5 * H_true_total + inv_omega
        M_sym = jnp.nan_to_num(0.5 * (M_true + M_true.T), nan=0.0, posinf=1e12, neginf=-1e12)
        evals, _ = jnp.linalg.eigh(M_sym)
        floored, _ = _true_laplace_softplus_floor(evals, eps_eig=eps_eig)
        logdet = jnp.sum(jnp.log(floored))
        return logdet

    def penalty_i_fwd(
        b_i,
        subject_coeff_w_fe_i,
        sigma2_add,
        sigma_prop,
        omega2,
        y_obs_masked_list,
        pred_y_masked_list,
        J_conc_wrt_eta_masked_list,
        J_conc_wrt_theta_masked_list,
        H_conc_wrt_eta_masked_list,
        H_conc_wrt_eta_theta_masked_list,
        T_conc_wrt_eta_masked_list,
        T_conc_wrt_eta_eta_theta_masked_list,
        mask_y_list,
        is_active_list,
        group_idx_add_list,
        group_idx_prop_list,
    ):
        val = penalty_i(
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            y_obs_masked_list,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            T_conc_wrt_eta_masked_list,
            T_conc_wrt_eta_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        )
        res = (
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            y_obs_masked_list,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            T_conc_wrt_eta_masked_list,
            T_conc_wrt_eta_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        )
        return val, res

    def penalty_i_bwd(res, g):
        (
            b_i,
            subject_coeff_w_fe_i,
            sigma2_add,
            sigma_prop,
            omega2,
            y_obs_masked_list,
            pred_y_masked_list,
            J_conc_wrt_eta_masked_list,
            J_conc_wrt_theta_masked_list,
            H_conc_wrt_eta_masked_list,
            H_conc_wrt_eta_theta_masked_list,
            T_conc_wrt_eta_masked_list,
            T_conc_wrt_eta_eta_theta_masked_list,
            mask_y_list,
            is_active_list,
            group_idx_add_list,
            group_idx_prop_list,
        ) = res

        n_odes = len(pred_y_masked_list)
        n_eta = b_i.shape[0]
        H_true_total = jnp.zeros((n_eta, n_eta), dtype=b_i.dtype)

        # Recompute derivatives and forward Hessian components
        w_list = []
        g_y_list = []
        u_obs_list = []
        dw_ds2_list = []
        dw_dsp_list = []
        dg_ds2_list = []
        dg_dsp_list = []
        s2_t_list = []
        sp_t_list = []

        for m in range(n_odes):
            is_active = is_active_list[m]
            mask_t = mask_y_list[m]
            y_obs = y_obs_masked_list[m]
            pred_y = pred_y_masked_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]
            H_bb = H_conc_wrt_eta_masked_list[m]

            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                if getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] > 1 and g_add is not None:
                    s2_t = jnp.where(g_add >= 0, ode_s2[jnp.maximum(g_add, 0)], 0.0)
                elif getattr(ode_s2, "ndim", 0) > 0 and ode_s2.shape[0] == 1:
                    s2_t = ode_s2[0]
                else:
                    s2_t = ode_s2
            else:
                s2_t = sigma2_add[m] if getattr(sigma2_add, "ndim", 0) > 0 else sigma2_add

            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                if getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] > 1 and g_prop is not None:
                    sp_t = jnp.where(g_prop >= 0, ode_sp[jnp.maximum(g_prop, 0)], 0.0)
                elif getattr(ode_sp, "ndim", 0) > 0 and ode_sp.shape[0] == 1:
                    sp_t = ode_sp[0]
                else:
                    sp_t = ode_sp
            else:
                sp_t = sigma_prop[m] if getattr(sigma_prop, "ndim", 0) > 0 else sigma_prop

            res_t = y_obs - pred_y
            R_t = propagate_sigma2_arr[m](pred_y, s2_t, sp_t)
            dR_t = dR_df_arr[m](pred_y, s2_t, sp_t)
            d2R_t = d2R_df2_arr[m](pred_y, s2_t, sp_t)
            d3R_t = d3R_df3_arr[m](pred_y, s2_t, sp_t)

            dR_ds2_t = dR_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            dR_dsp_t = dR_dsigma_prop_arr[m](pred_y, s2_t, sp_t)
            d2R_df_ds2_t = d2R_df_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            d2R_df_dsp_t = d2R_df_dsigma_prop_arr[m](pred_y, s2_t, sp_t)
            d3R_df2_ds2_t = d3R_df2_dsigma2_add_arr[m](pred_y, s2_t, sp_t)
            d3R_df2_dsp_t = d3R_df2_dsigma_prop_arr[m](pred_y, s2_t, sp_t)

            g_y, w_obs, u_obs, dg_s2, dg_sp, dw_s2, dw_sp = compute_obs_likelihood_derivatives_t(
                res_t, R_t, dR_t, d2R_t, d3R_t,
                dR_ds2_t, dR_dsp_t, d2R_df_ds2_t, d2R_df_dsp_t, d3R_df2_ds2_t, d3R_df2_dsp_t
            )

            w_masked = jnp.where(mask_t, w_obs, 0.0)
            g_y_masked = jnp.where(mask_t, g_y, 0.0)
            u_obs_masked = jnp.where(mask_t, u_obs, 0.0)
            dw_s2_masked = jnp.where(mask_t, dw_s2, 0.0)
            dw_sp_masked = jnp.where(mask_t, dw_sp, 0.0)
            dg_s2_masked = jnp.where(mask_t, dg_s2, 0.0)
            dg_sp_masked = jnp.where(mask_t, dg_sp, 0.0)

            H_m = (
                jnp.einsum('t, ti, tj -> ij', w_masked, J_b, J_b)
                + jnp.einsum('t, tij -> ij', g_y_masked, H_bb)
            )
            H_true_total += jnp.where(is_active, H_m, 0.0)

            w_list.append(w_masked)
            g_y_list.append(g_y_masked)
            u_obs_list.append(u_obs_masked)
            dw_ds2_list.append(dw_s2_masked)
            dw_dsp_list.append(dw_sp_masked)
            dg_ds2_list.append(dg_s2_masked)
            dg_dsp_list.append(dg_sp_masked)
            s2_t_list.append(s2_t)
            sp_t_list.append(sp_t)

        inv_omega = _safe_spd_inv(omega2, eps_eig=eps_eig)
        M_true = 0.5 * H_true_total + inv_omega
        M_sym = jnp.nan_to_num(0.5 * (M_true + M_true.T), nan=0.0, posinf=1e12, neginf=-1e12)
        evals, V = jnp.linalg.eigh(M_sym)
        floored, deriv = _true_laplace_softplus_floor(evals, eps_eig=eps_eig)
        weights = deriv / floored
        C_tilde = V @ jnp.diag(weights) @ V.T
        C_half = 0.5 * g * C_tilde

        g_b = jnp.zeros(n_eta, dtype=b_i.dtype)
        g_theta_list = []
        g_s2_list = []
        g_sp_list = []

        for m in range(n_odes):
            is_active = is_active_list[m]
            J_b = J_conc_wrt_eta_masked_list[m]
            J_th = J_conc_wrt_theta_masked_list[m]
            H_bb = H_conc_wrt_eta_masked_list[m]
            H_bth = H_conc_wrt_eta_theta_masked_list[m]
            T_bbb = T_conc_wrt_eta_masked_list[m]
            T_bbth = T_conc_wrt_eta_eta_theta_masked_list[m]

            w_obs_t = w_list[m]
            g_y_t = g_y_list[m]
            u_obs_t = u_obs_list[m]
            dw_ds2_t = dw_ds2_list[m]
            dw_dsp_t = dw_dsp_list[m]
            dg_ds2_t = dg_ds2_list[m]
            dg_dsp_t = dg_dsp_list[m]

            CJ = jnp.einsum('ab, tb -> ta', C_half, J_b)
            JCJ = jnp.einsum('ta, ta -> t', J_b, CJ)
            Tr_CH = jnp.einsum('ab, tab -> t', C_half, H_bb)
            H_th_CJ = 2.0 * jnp.einsum('tap, ta -> tp', H_bth, CJ)
            Tr_CT_th = jnp.einsum('ab, tabp -> tp', C_half, T_bbth)
            H_b_CJ = 2.0 * jnp.einsum('tac, ta -> tc', H_bb, CJ)
            Tr_CT_b = jnp.einsum('ab, tabc -> tc', C_half, T_bbb)

            g_b_t = (
                u_obs_t[:, None] * JCJ[:, None] * J_b
                + w_obs_t[:, None] * (H_b_CJ + Tr_CH[:, None] * J_b)
                + g_y_t[:, None] * Tr_CT_b
            )
            g_b += jnp.where(is_active, jnp.sum(g_b_t, axis=0), 0.0)

            g_th_t = (
                u_obs_t[:, None] * JCJ[:, None] * J_th
                + w_obs_t[:, None] * (H_th_CJ + Tr_CH[:, None] * J_th)
                + g_y_t[:, None] * Tr_CT_th
            )
            if subject_coeff_w_fe_i.ndim == 3:
                n_occ_bwd = subject_coeff_w_fe_i.shape[0]
                n_p_bwd = subject_coeff_w_fe_i.shape[2]
                if J_th.shape[-1] == n_occ_bwd * n_p_bwd:
                    g_th_m = jnp.sum(g_th_t, axis=0).reshape(n_occ_bwd, n_p_bwd)
                else:
                    n_params_bwd = J_th.shape[-1]
                    g_th_m = jnp.sum(g_th_t.reshape(n_occ_bwd, -1, n_params_bwd), axis=1)
            else:
                g_th_m = jnp.sum(g_th_t, axis=0)
            g_theta_list.append(jnp.where(is_active, g_th_m, jnp.zeros_like(g_th_m)))

            g_s2_t = dw_ds2_t * JCJ + dg_ds2_t * Tr_CH
            g_add = group_idx_add_list[m]
            if isinstance(sigma2_add, tuple):
                ode_s2 = sigma2_add[m]
                G_add = ode_s2.shape[0] if getattr(ode_s2, "ndim", 0) > 0 else 0
                if G_add > 1 and g_add is not None:
                    M_add = jax.nn.one_hot(g_add, G_add, dtype=g_s2_t.dtype)
                    g_s2_ode = jnp.einsum('t, tg -> g', g_s2_t, M_add)
                elif G_add == 1:
                    g_s2_ode = jnp.array([jnp.sum(g_s2_t)], dtype=g_s2_t.dtype)
                else:
                    g_s2_ode = jnp.zeros((0,), dtype=g_s2_t.dtype)
                g_s2_list.append(jnp.where(is_active, g_s2_ode, jnp.zeros_like(g_s2_ode)))
            else:
                g_s2_ode = jnp.sum(g_s2_t)
                g_s2_list.append(jnp.where(is_active, g_s2_ode, 0.0))

            g_sp_t = dw_dsp_t * JCJ + dg_dsp_t * Tr_CH
            g_prop = group_idx_prop_list[m]
            if isinstance(sigma_prop, tuple):
                ode_sp = sigma_prop[m]
                G_prop = ode_sp.shape[0] if getattr(ode_sp, "ndim", 0) > 0 else 0
                if G_prop > 1 and g_prop is not None:
                    M_prop = jax.nn.one_hot(g_prop, G_prop, dtype=g_sp_t.dtype)
                    g_sp_ode = jnp.einsum('t, tg -> g', g_sp_t, M_prop)
                elif G_prop == 1:
                    g_sp_ode = jnp.array([jnp.sum(g_sp_t)], dtype=g_sp_t.dtype)
                else:
                    g_sp_ode = jnp.zeros((0,), dtype=g_sp_t.dtype)
                g_sp_list.append(jnp.where(is_active, g_sp_ode, jnp.zeros_like(g_sp_ode)))
            else:
                g_sp_ode = jnp.sum(g_sp_t)
                g_sp_list.append(jnp.where(is_active, g_sp_ode, 0.0))

        if subject_coeff_w_fe_i.ndim == 3:
            g_theta = jnp.stack(g_theta_list, axis=1)
        elif subject_coeff_w_fe_i.ndim == 2:
            g_theta = jnp.stack(g_theta_list, axis=0)
        else:
            g_theta = g_theta_list[0]

        if isinstance(sigma2_add, tuple):
            g_s2 = tuple(g_val for g_val in g_s2_list)
        elif getattr(sigma2_add, "ndim", 0) == 0:
            g_s2 = jnp.sum(jnp.stack(g_s2_list))
        else:
            g_s2 = jnp.stack(g_s2_list)

        if isinstance(sigma_prop, tuple):
            g_sp = tuple(g_val for g_val in g_sp_list)
        elif getattr(sigma_prop, "ndim", 0) == 0:
            g_sp = jnp.sum(jnp.stack(g_sp_list))
        else:
            g_sp = jnp.stack(g_sp_list)

        g_omega = - 0.5 * g * (inv_omega @ C_tilde @ inv_omega + (inv_omega @ C_tilde @ inv_omega).T)

        return (
            g_b,
            g_theta,
            g_s2,
            g_sp,
            g_omega,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    penalty_i.defvjp(penalty_i_fwd, penalty_i_bwd)
    return penalty_i


def estimate_laplace_curvature_penalty_jacobi_batch(
    b_batch,
    subject_coeff_w_fe,
    sigma2_add,
    sigma_prop,
    omega2,
    padded_y,
    pred_y_masked_list,
    J_conc_wrt_eta_masked_list,
    J_conc_wrt_theta_masked_list,
    H_conc_wrt_eta_masked_list,
    H_conc_wrt_eta_theta_masked_list,
    T_conc_wrt_eta_masked_list,
    T_conc_wrt_eta_eta_theta_masked_list,
    time_mask_y,
    subject_ode_active_status,
    obs_error_group_idx_add_arr=None,
    obs_error_group_idx_prop_arr=None,
    propagate_sigma2_arr=None,
    dR_df_arr=None,
    dR_dsigma2_add_arr=None,
    dR_dsigma_prop_arr=None,
    d2R_df2_arr=None,
    d2R_df_dsigma2_add_arr=None,
    d2R_df_dsigma_prop_arr=None,
    d3R_df3_arr=None,
    d3R_df2_dsigma2_add_arr=None,
    d3R_df2_dsigma_prop_arr=None,
    eps_eig=1e-6,
    **kwargs,
):
    r"""Batched True Laplace curvature penalty calculation via exact spectral floor custom VJP across all subjects."""
    penalty_i_fn = make_estimate_laplace_curvature_penalty_jacobi_i(
        propagate_sigma2_arr=propagate_sigma2_arr,
        dR_df_arr=dR_df_arr,
        dR_dsigma2_add_arr=dR_dsigma2_add_arr,
        dR_dsigma_prop_arr=dR_dsigma_prop_arr,
        d2R_df2_arr=d2R_df2_arr,
        d2R_df_dsigma2_add_arr=d2R_df_dsigma2_add_arr,
        d2R_df_dsigma_prop_arr=d2R_df_dsigma_prop_arr,
        d3R_df3_arr=d3R_df3_arr,
        d3R_df2_dsigma2_add_arr=d3R_df2_dsigma2_add_arr,
        d3R_df2_dsigma_prop_arr=d3R_df2_dsigma_prop_arr,
        eps_eig=eps_eig,
    )

    n_subjects = b_batch.shape[0]
    n_odes = len(pred_y_masked_list)

    y_stopped = [jax.lax.stop_gradient(jnp.asarray(padded_y[m])) for m in range(n_odes)]
    pred_y_stopped = [jax.lax.stop_gradient(jnp.asarray(pred_y_masked_list[m])) for m in range(n_odes)]
    J_b_stopped = [jax.lax.stop_gradient(jnp.asarray(J_conc_wrt_eta_masked_list[m])) for m in range(n_odes)]
    J_th_stopped = [jax.lax.stop_gradient(jnp.asarray(J_conc_wrt_theta_masked_list[m])) for m in range(n_odes)]
    H_bb_stopped = [jax.lax.stop_gradient(jnp.asarray(H_conc_wrt_eta_masked_list[m])) for m in range(n_odes)]
    H_bth_stopped = [jax.lax.stop_gradient(jnp.asarray(H_conc_wrt_eta_theta_masked_list[m])) for m in range(n_odes)]
    T_bbb_stopped = [jax.lax.stop_gradient(jnp.asarray(T_conc_wrt_eta_masked_list[m])) for m in range(n_odes)]
    T_bbth_stopped = [jax.lax.stop_gradient(jnp.asarray(T_conc_wrt_eta_eta_theta_masked_list[m])) for m in range(n_odes)]
    mask_stopped = [jnp.asarray(time_mask_y[m]) for m in range(n_odes)]
    act_status_jnp = jnp.asarray(subject_ode_active_status)
    act_stopped = [act_status_jnp[:, m] for m in range(n_odes)]

    g_add_stopped = [
        jnp.asarray(obs_error_group_idx_add_arr[m]) if obs_error_group_idx_add_arr is not None and m < len(obs_error_group_idx_add_arr) and obs_error_group_idx_add_arr[m] is not None else None
        for m in range(n_odes)
    ]
    g_prop_stopped = [
        jnp.asarray(obs_error_group_idx_prop_arr[m]) if obs_error_group_idx_prop_arr is not None and m < len(obs_error_group_idx_prop_arr) and obs_error_group_idx_prop_arr[m] is not None else None
        for m in range(n_odes)
    ]

    def solve_subject_k(k):
        y_k = [y_stopped[m][k] for m in range(n_odes)]
        pred_k = [pred_y_stopped[m][k] for m in range(n_odes)]
        J_b_k = [J_b_stopped[m][k] for m in range(n_odes)]
        J_th_k = [J_th_stopped[m][k] for m in range(n_odes)]
        H_bb_k = [H_bb_stopped[m][k] for m in range(n_odes)]
        H_bth_k = [H_bth_stopped[m][k] for m in range(n_odes)]
        T_bbb_k = [T_bbb_stopped[m][k] for m in range(n_odes)]
        T_bbth_k = [T_bbth_stopped[m][k] for m in range(n_odes)]
        mask_k = [mask_stopped[m][k] for m in range(n_odes)]
        act_k = [act_stopped[m][k] for m in range(n_odes)]
        g_add_k = [g_add_stopped[m][k] if g_add_stopped[m] is not None else None for m in range(n_odes)]
        g_prop_k = [g_prop_stopped[m][k] if g_prop_stopped[m] is not None else None for m in range(n_odes)]

        return penalty_i_fn(
            b_batch[k],
            subject_coeff_w_fe[k],
            sigma2_add,
            sigma_prop,
            omega2,
            y_k,
            pred_k,
            J_b_k,
            J_th_k,
            H_bb_k,
            H_bth_k,
            T_bbb_k,
            T_bbth_k,
            mask_k,
            act_k,
            g_add_k,
            g_prop_k,
        )

    penalties = jax.vmap(solve_subject_k)(jnp.arange(n_subjects))
    total_penalty = jnp.sum(penalties)
    return total_penalty, penalties


# =============================================================================
# Stage 2: Exact FOCE-I Analytical Outer Hessian Engine
# =============================================================================

def eval_local_3rd_order_taylor_surrogate(
    delta_b: Float[Array, "n_etas"],
    delta_z_fe: Optional[Float[Array, "..."]],
    pred_y: Float[Array, "n_timepoints"],
    J_eta: Float[Array, "n_timepoints n_etas"],
    J_theta: Optional[Float[Array, "n_timepoints n_params"]],
    H_bb: Optional[Float[Array, "n_timepoints n_etas n_etas"]],
    H_bth: Optional[Float[Array, "n_timepoints n_etas n_params"]],
    H_thth: Optional[Float[Array, "n_timepoints n_params n_params"]],
    T_bbb: Optional[Float[Array, "n_timepoints n_etas n_etas n_etas"]],
    T_bbth: Optional[Float[Array, "n_timepoints n_etas n_etas n_params"]],
    T_bthth: Optional[Float[Array, "n_timepoints n_etas n_params n_params"]],
    T_ththth: Optional[Float[Array, "n_timepoints n_params n_params n_params"]],
    mask_y: Bool[Array, "n_timepoints"],
) -> Tuple[Float[Array, "n_timepoints"], Float[Array, "n_timepoints n_etas"]]:
    r"""Evaluate the local degree-3 algebraic Taylor surrogate for observable PK concentration and sensitivity.

    Around the baseline expansion point $(\bar{b}_i, \bar{z}_{\text{fe}, i})$, evaluates:
    $$\hat{y}_t^{\text{poly}}(\delta b, \delta z) = \bar{y}_t + J_\eta \delta b + J_\theta \delta z
    + \frac{1}{2} \left[ \delta b^T H_{\eta\eta} \delta b + 2 \delta b^T H_{\eta\theta} \delta z + \delta z^T H_{\theta\theta} \delta z \right]
    + \frac{1}{6} \left[ T_{\eta\eta\eta} : \delta b^{\otimes 3} + 3 T_{\eta\eta\theta} : (\delta b^{\otimes 2}, \delta z) + 3 T_{\eta\theta\theta} : (\delta b, \delta z^{\otimes 2}) + T_{\theta\theta\theta} : \delta z^{\otimes 3} \right]$$
    and its exact gradient with respect to $\delta b$:
    $$J_{\eta, t}^{\text{poly}}(\delta b, \delta z) = \nabla_{\delta b} \hat{y}_t^{\text{poly}}(\delta b, \delta z)
    = J_\eta + H_{\eta\eta} \delta b + H_{\eta\theta} \delta z
    + \frac{1}{2} \left[ T_{\eta\eta\eta} : \delta b^{\otimes 2} + 2 T_{\eta\eta\theta} : (\delta b, \delta z) + T_{\eta\theta\theta} : \delta z^{\otimes 2} \right]$$
    with zero Diffrax ODE calls.
    """
    n_time = pred_y.shape[0]
    has_theta = (
        delta_z_fe is not None
        and J_theta is not None
        and J_theta.shape[-1] > 0
    )

    y_poly = pred_y + jnp.einsum('ta, a -> t', J_eta, delta_b)
    if H_bb is not None:
        y_poly = y_poly + 0.5 * jnp.einsum('tab, a, b -> t', H_bb, delta_b, delta_b)
    if T_bbb is not None:
        y_poly = y_poly + (1.0 / 6.0) * jnp.einsum('tabc, a, b, c -> t', T_bbb, delta_b, delta_b, delta_b)

    J_poly = J_eta.copy()
    if H_bb is not None:
        J_poly = J_poly + jnp.einsum('tab, b -> ta', H_bb, delta_b)
    if T_bbb is not None:
        J_poly = J_poly + 0.5 * jnp.einsum('tabc, b, c -> ta', T_bbb, delta_b, delta_b)

    if has_theta:
        n_params = J_theta.shape[-1]
        if J_theta.shape[-1] == delta_z_fe.size:
            dz = jnp.broadcast_to(delta_z_fe.reshape(-1)[None, :], (n_time, n_params))
        elif delta_z_fe.ndim == 1:
            dz = jnp.broadcast_to(delta_z_fe[None, :], (n_time, n_params))
        elif delta_z_fe.ndim == 2:
            if delta_z_fe.shape[0] == n_time:
                dz = delta_z_fe
            else:
                n_occ = delta_z_fe.shape[0]
                n_tau = max(1, n_time // n_occ)
                dz = jnp.repeat(delta_z_fe, n_tau, axis=0)[:n_time]
        else:
            dz = jnp.reshape(delta_z_fe, (n_time, n_params))

        y_poly = y_poly + jnp.einsum('tp, tp -> t', J_theta, dz)
        if H_bth is not None:
            y_poly = y_poly + jnp.einsum('tap, a, tp -> t', H_bth, delta_b, dz)
        if H_thth is not None:
            y_poly = y_poly + 0.5 * jnp.einsum('tpq, tp, tq -> t', H_thth, dz, dz)
        if T_bbth is not None:
            y_poly = y_poly + 0.5 * jnp.einsum('tabp, a, b, tp -> t', T_bbth, delta_b, delta_b, dz)
        if T_bthth is not None:
            y_poly = y_poly + 0.5 * jnp.einsum('tapq, a, tp, tq -> t', T_bthth, delta_b, dz, dz)
        if T_ththth is not None:
            y_poly = y_poly + (1.0 / 6.0) * jnp.einsum('tpqw, tp, tq, tw -> t', T_ththth, dz, dz, dz)

        if H_bth is not None:
            J_poly = J_poly + jnp.einsum('tap, tp -> ta', H_bth, dz)
        if T_bbth is not None:
            J_poly = J_poly + jnp.einsum('tabp, b, tp -> ta', T_bbth, delta_b, dz)
        if T_bthth is not None:
            J_poly = J_poly + 0.5 * jnp.einsum('tapq, tp, tq -> ta', T_bthth, dz, dz)

    pred_y_masked = jnp.where(mask_y, y_poly, 0.0)
    J_eta_masked = jnp.where(mask_y[:, None], J_poly, 0.0)
    return pred_y_masked, J_eta_masked


def extract_2ndorder_sensitivity_jet_batch(
    b_i: Float[Array, "n_subjects n_etas"],
    subject_coeff_w_fe: Float[Array, "..."],
    loss_static_kwargs: LossStaticKwargs,
) -> Dict[str, List[Optional[Float[Array, "..."]]]]:
    r"""Extract detached 2nd-order observable PK sensitivity jets across all subjects and ODE compartments.

    Evaluates compiled 2nd-order augmented dynamics IVP solvers post-convergence once at $(\bar{b}_i, \bar{\beta})$,
    returning detached, masked arrays for the six 0th-2nd order sensitivity tensors:
    (pred_y, J_eta, J_theta, H_bb, H_bth, H_thth) with 3rd-order tensors set to [None] * n_ode.
    """
    compiled_2ndorder_solvers = loss_static_kwargs.get("compiled_2ndorder_augdyn_ivp_solver_novmap_arr")
    if compiled_2ndorder_solvers is None or any(s is None for s in compiled_2ndorder_solvers):
        raise ValueError(
            "compiled_2ndorder_augdyn_ivp_solver_novmap_arr is required to extract 2nd-order sensitivity jets. "
            "Call model._ensure_2ndorder_solvers_compiled() first."
        )

    log_coeffs_unsafe = _assemble_batched_log_coeffs(
        subject_coeff_w_fe=subject_coeff_w_fe,
        b_i=b_i,
        pop_coeff_for_J_idx=loss_static_kwargs.get("pop_coeff_for_J_idx"),
        pop_coeff_w_iov_bi_idx=loss_static_kwargs.get("pop_coeff_w_iov_bi_idx"),
        subject_occ_active_status_per_ode=loss_static_kwargs.get("subject_occ_active_status_per_ode"),
        n_occ=loss_static_kwargs.get("n_occ"),
    )
    clip_lower = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_inner", -15.0)
    clip_upper = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_inner", 15.0)
    log_coeffs = jnp.clip(log_coeffs_unsafe, clip_lower, clip_upper)
    solver_coeffs = jnp.exp(log_coeffs)

    n_subjects = b_i.shape[0]
    n_ode = len(compiled_2ndorder_solvers)
    next_occ_teval_idx = loss_static_kwargs.get("next_occ_teval_idx")
    subject_occ_active_status_per_ode = loss_static_kwargs.get("subject_occ_active_status_per_ode")
    ode_t0_vals = loss_static_kwargs["ode_t0_vals"]
    dose_mass = loss_static_kwargs["dose_mass"]
    time_mask_y = loss_static_kwargs["time_mask_y"]
    time_mask_J = loss_static_kwargs["time_mask_J"]
    subject_ode_active_status = loss_static_kwargs["subject_ode_active_status"]

    pred_y_list = []
    J_eta_list = []
    J_theta_list = []
    H_eta_list = []
    H_eta_theta_list = []
    H_theta_list = []

    for m in range(n_ode):
        solver_2nd = compiled_2ndorder_solvers[m]
        t0_batch = ode_t0_vals[m]
        coeffs_batch = (
            solver_coeffs[:, :, m, :]
            if solver_coeffs.ndim == 4
            else (solver_coeffs[:, m, :] if solver_coeffs.ndim >= 3 else solver_coeffs)
        )
        dose_batch = dose_mass[m]
        mask_y_batch = time_mask_y[m]
        mask_J_batch = time_mask_J[m]
        is_active_batch = subject_ode_active_status[:, m]

        target_shape_y = mask_y_batch.shape[1]
        n_theta_i = (coeffs_batch.shape[1] * coeffs_batch.shape[2]) if (coeffs_batch.ndim == 3 and subject_coeff_w_fe.ndim == 4) else coeffs_batch.shape[-1]
        n_eta_i = b_i.shape[-1]

        if next_occ_teval_idx is not None and next_occ_teval_idx[m] is not None:
            next_occ_teval_batch = next_occ_teval_idx[m]
            occ_active_batch = subject_occ_active_status_per_ode[m]

            def compute_active(operands):
                t0, c, d, nxt_idx, occ_act = operands
                (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc) = solver_2nd(t0, c, d, nxt_idx, occ_act)
                return padded_pred_y, J_conc, H_conc

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i)),
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H)

            def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
        else:
            def compute_active(operands):
                t0, c, d = operands
                (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc) = solver_2nd(t0, c, d)
                return padded_pred_y, J_conc, H_conc

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i)),
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H)

            def conditional_solve_fn(t0, c, d, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

        padded_pred_y_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch, padded_pred_y_batch, 0.0))
        J_eta_masked = jax.lax.stop_gradient(jnp.where(mask_J_batch, J_conc_res_batch['J_conc_wrt_eta'], 0.0))
        J_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None], J_conc_res_batch['J_conc_wrt_theta'], 0.0))
        H_eta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta'], 0.0))
        H_eta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta_theta'], 0.0))
        H_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_theta'], 0.0))

        pred_y_list.append(padded_pred_y_masked)
        J_eta_list.append(J_eta_masked)
        J_theta_list.append(J_theta_masked)
        H_eta_list.append(H_eta_masked)
        H_eta_theta_list.append(H_eta_theta_masked)
        H_theta_list.append(H_theta_masked)

    return {
        "pred_y_masked": pred_y_list,
        "J_conc_wrt_eta_masked": J_eta_list,
        "J_conc_wrt_theta_masked": J_theta_list,
        "H_conc_wrt_eta_masked": H_eta_list,
        "H_conc_wrt_eta_theta_masked": H_eta_theta_list,
        "H_conc_wrt_theta_masked": H_theta_list,
        "T_conc_wrt_eta_masked": [None] * n_ode,
        "T_conc_wrt_eta_eta_theta_masked": [None] * n_ode,
        "T_conc_wrt_eta_theta_theta_masked": [None] * n_ode,
        "T_conc_wrt_theta_masked": [None] * n_ode,
    }


def extract_anchored_fd_3rdorder_sensitivity_jet_batch(
    b_i: Float[Array, "n_subjects n_etas"],
    subject_coeff_w_fe: Float[Array, "..."],
    loss_static_kwargs: LossStaticKwargs,
    fd_eps: float = 1e-5,
    fd_param_scale: Literal["log", "true"] = "log",
    scale_fd_step: bool = True,
) -> Dict[str, List[Float[Array, "..."]]]:
    r"""Extract mode-anchored hybrid 3rd-order sensitivity jet using 2nd-order ODE solver (Method A).

    Computes 0th-, 1st-, and 2nd-order observable PK sensitivities analytically from a single nominal
    2nd-order ODE solve at (b_i*, \theta_i*), and approximates the log-parameter 3rd-order sensitivity
    tensors via parallel parameter perturbations using jax.vmap with 3-axis permutation symmetrization.
    """
    compiled_2ndorder_solvers = loss_static_kwargs.get("compiled_2ndorder_augdyn_ivp_solver_novmap_arr")
    if compiled_2ndorder_solvers is None or any(s is None for s in compiled_2ndorder_solvers):
        raise ValueError(
            "compiled_2ndorder_augdyn_ivp_solver_novmap_arr is required to extract anchored FD 3rd-order sensitivity jets. "
            "Call model._ensure_2ndorder_solvers_compiled() first."
        )

    log_coeffs_unsafe = _assemble_batched_log_coeffs(
        subject_coeff_w_fe=subject_coeff_w_fe,
        b_i=b_i,
        pop_coeff_for_J_idx=loss_static_kwargs.get("pop_coeff_for_J_idx"),
        pop_coeff_w_iov_bi_idx=loss_static_kwargs.get("pop_coeff_w_iov_bi_idx"),
        subject_occ_active_status_per_ode=loss_static_kwargs.get("subject_occ_active_status_per_ode"),
        n_occ=loss_static_kwargs.get("n_occ"),
    )
    clip_lower = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_inner", -15.0)
    clip_upper = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_inner", 15.0)
    log_coeffs = jnp.clip(log_coeffs_unsafe, clip_lower, clip_upper)
    solver_coeffs = jnp.exp(log_coeffs)

    n_subjects = b_i.shape[0]
    n_ode = len(compiled_2ndorder_solvers)
    next_occ_teval_idx = loss_static_kwargs.get("next_occ_teval_idx")
    subject_occ_active_status_per_ode = loss_static_kwargs.get("subject_occ_active_status_per_ode")
    ode_t0_vals = loss_static_kwargs["ode_t0_vals"]
    dose_mass = loss_static_kwargs["dose_mass"]
    time_mask_y = loss_static_kwargs["time_mask_y"]
    time_mask_J = loss_static_kwargs["time_mask_J"]
    subject_ode_active_status = loss_static_kwargs["subject_ode_active_status"]
    pop_coeff_for_J_idx = loss_static_kwargs.get("pop_coeff_for_J_idx")

    pred_y_list = []
    J_eta_list = []
    J_theta_list = []
    H_eta_list = []
    H_eta_theta_list = []
    H_theta_list = []
    T_eta_list = []
    T_eta_eta_theta_list = []
    T_eta_theta_theta_list = []
    T_theta_list = []

    comp_solver_configs = loss_static_kwargs.get("compositional_solver_configs")

    for m in range(n_ode):
        solver_2nd = compiled_2ndorder_solvers[m]
        comp_cfg = (
            comp_solver_configs[m]
            if (comp_solver_configs is not None and m < len(comp_solver_configs))
            else None
        )
        t0_batch = ode_t0_vals[m]
        coeffs_batch = (
            solver_coeffs[:, :, m, :]
            if solver_coeffs.ndim == 4
            else (solver_coeffs[:, m, :] if solver_coeffs.ndim >= 3 else solver_coeffs)
        )
        dose_batch = dose_mass[m]
        mask_y_batch = time_mask_y[m]
        mask_J_batch = time_mask_J[m]
        is_active_batch = subject_ode_active_status[:, m]

        target_shape_y = mask_y_batch.shape[1]
        n_theta_i = (coeffs_batch.shape[1] * coeffs_batch.shape[2]) if (coeffs_batch.ndim == 3 and subject_coeff_w_fe.ndim == 4) else coeffs_batch.shape[-1]
        n_eta_i = b_i.shape[-1]

        iiv_idx_raw = pop_coeff_for_J_idx[m] if isinstance(pop_coeff_for_J_idx, (list, tuple)) else pop_coeff_for_J_idx
        has_iiv = iiv_idx_raw is not None and getattr(iiv_idx_raw, "shape", [len(iiv_idx_raw)])[0] > 0
        iiv_idx = jnp.asarray(iiv_idx_raw, dtype=jnp.int32) if has_iiv else jnp.empty((0,), dtype=jnp.int32)
        n_b = iiv_idx.shape[0]

        pop_coeff_w_iov = loss_static_kwargs.get("pop_coeff_w_iov_bi_idx")
        has_iov = _has_iov_effects(pop_coeff_w_iov)
        has_occ_covs = (subject_coeff_w_fe.ndim == 4)
        is_comp_iov = (has_iov or has_occ_covs)
        n_b_t = n_eta_i if is_comp_iov else n_b

        I_p = jnp.eye(n_theta_i, dtype=coeffs_batch.dtype)

        if next_occ_teval_idx is not None and next_occ_teval_idx[m] is not None:
            next_occ_teval_batch = next_occ_teval_idx[m]
            occ_active_batch = subject_occ_active_status_per_ode[m]

            def compute_active(operands):
                t0, c, d, nxt_idx, occ_act = operands
                solver_kw = comp_cfg if comp_cfg is not None else getattr(solver_2nd, "keywords", {})
                if is_comp_iov and c.ndim == 2:
                    (
                        padded_full,
                        padded_pred_y,
                        J_full,
                        J_conc,
                        H_conc,
                        T_conc,
                    ) = solve_compositional_3rdorder_ivp_worker(
                        y0=t0,
                        args=c,
                        dose_mass=d,
                        next_occ_teval_idx=nxt_idx,
                        occ_active=occ_act,
                        tspan=solver_kw.get("tspan"),
                        teval=solver_kw.get("teval"),
                        dt0=solver_kw.get("dt0"),
                        ode_func=solver_kw.get("ode_func"),
                        comp_2nd_ode_func=solver_kw.get("comp_2nd_ode_func"),
                        comp_3rd_ode_func=None,
                        get_initial_state_func=solver_kw.get("get_initial_state_func"),
                        calc_observable_func=solver_kw.get("calc_observable_func"),
                        diffrax_solver=solver_kw.get("diffrax_solver"),
                        diffrax_step_ctrl=solver_kw.get("diffrax_step_ctrl"),
                        diffrax_max_steps=solver_kw.get("diffrax_max_steps"),
                        pop_coeff_for_J_idx=solver_kw.get("pop_coeff_for_J_idx"),
                        pop_coeff_w_iov_bi_idx=solver_kw.get("pop_coeff_w_iov_bi_idx"),
                        reset_state_on_occasion=solver_kw.get("reset_state_on_occasion", False),
                        occ_varying_theta=solver_kw.get("occ_varying_theta", False),
                        jet_mode="anchored_fd",
                        fd_eps=fd_eps,
                        scale_fd_step=scale_fd_step,
                        fd_param_scale=fd_param_scale,
                    )
                    return padded_pred_y, J_conc, H_conc, T_conc

                # Central FD across parameter dimensions (shared Method A kernel)
                return _eval_method_a_3rdorder_fd_blocks(
                    solver_2nd,
                    t0,
                    c,
                    d,
                    n_theta_i,
                    n_b,
                    iiv_idx,
                    I_p,
                    fd_eps,
                    fd_param_scale,
                    target_shape_y,
                    nxt_idx=nxt_idx,
                    occ_act=occ_act,
                )

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i)),
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                z_T = {
                    'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_b_t, n_b_t, n_b_t)),
                    'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_b_t, n_b_t, n_theta_i)),
                    'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_b_t, n_theta_i, n_theta_i)),
                    'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H, z_T)

            def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
        else:
            def compute_active(operands):
                t0, c, d = operands
                return _eval_method_a_3rdorder_fd_blocks(
                    solver_2nd,
                    t0,
                    c,
                    d,
                    n_theta_i,
                    n_b,
                    iiv_idx,
                    I_p,
                    fd_eps,
                    fd_param_scale,
                    target_shape_y,
                )

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i)),
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                z_T = {
                    'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_b_t, n_b_t, n_b_t)),
                    'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_b_t, n_b_t, n_theta_i)),
                    'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_b_t, n_theta_i, n_theta_i)),
                    'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H, z_T)

            def conditional_solve_fn(t0, c, d, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

        padded_pred_y_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch, padded_pred_y_batch, 0.0))
        J_eta_masked = jax.lax.stop_gradient(jnp.where(mask_J_batch, J_conc_res_batch['J_conc_wrt_eta'], 0.0))
        J_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None], J_conc_res_batch['J_conc_wrt_theta'], 0.0))
        H_eta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta'], 0.0))
        H_eta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta_theta'], 0.0))
        H_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_theta'], 0.0))
        T_eta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta'], 0.0))
        T_eta_eta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta_eta_theta'], 0.0))
        T_eta_theta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta_theta_theta'], 0.0))
        T_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_theta'], 0.0))

        pred_y_list.append(padded_pred_y_masked)
        J_eta_list.append(J_eta_masked)
        J_theta_list.append(J_theta_masked)
        H_eta_list.append(H_eta_masked)
        H_eta_theta_list.append(H_eta_theta_masked)
        H_theta_list.append(H_theta_masked)
        T_eta_list.append(T_eta_masked)
        T_eta_eta_theta_list.append(T_eta_eta_theta_masked)
        T_eta_theta_theta_list.append(T_eta_theta_theta_masked)
        T_theta_list.append(T_theta_masked)

    return {
        "pred_y_masked": pred_y_list,
        "J_conc_wrt_eta_masked": J_eta_list,
        "J_conc_wrt_theta_masked": J_theta_list,
        "H_conc_wrt_eta_masked": H_eta_list,
        "H_conc_wrt_eta_theta_masked": H_eta_theta_list,
        "H_conc_wrt_theta_masked": H_theta_list,
        "T_conc_wrt_eta_masked": T_eta_list,
        "T_conc_wrt_eta_eta_theta_masked": T_eta_eta_theta_list,
        "T_conc_wrt_eta_theta_theta_masked": T_eta_theta_theta_list,
        "T_conc_wrt_theta_masked": T_theta_list,
    }



def extract_3rdorder_sensitivity_jet_batch(
    b_i: Float[Array, "n_subjects n_etas"],
    subject_coeff_w_fe: Float[Array, "..."],
    loss_static_kwargs: LossStaticKwargs,
) -> Dict[str, List[Float[Array, "..."]]]:
    r"""Extract detached 3rd-order observable PK sensitivity jets across all subjects and ODE compartments.

    Evaluates compiled 3rd-order augmented dynamics IVP solvers post-convergence once at $(\bar{b}_i, \bar{\beta})$,
    returning detached, masked arrays for all 10 sensitivity tensors:
    (pred_y, J_eta, J_theta, H_bb, H_bth, H_thth, T_bbb, T_bbth, T_bthth, T_ththth).
    """
    compiled_3rdorder_solvers = loss_static_kwargs.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr")
    if compiled_3rdorder_solvers is None or any(s is None for s in compiled_3rdorder_solvers):
        raise ValueError(
            "compiled_3rdorder_augdyn_ivp_solver_novmap_arr is required to extract 3rd-order sensitivity jets. "
            "Call model._ensure_3rdorder_solvers_compiled() first."
        )

    log_coeffs_unsafe = _assemble_batched_log_coeffs(
        subject_coeff_w_fe=subject_coeff_w_fe,
        b_i=b_i,
        pop_coeff_for_J_idx=loss_static_kwargs.get("pop_coeff_for_J_idx"),
        pop_coeff_w_iov_bi_idx=loss_static_kwargs.get("pop_coeff_w_iov_bi_idx"),
        subject_occ_active_status_per_ode=loss_static_kwargs.get("subject_occ_active_status_per_ode"),
        n_occ=loss_static_kwargs.get("n_occ"),
    )
    clip_lower = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_inner", -15.0)
    clip_upper = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_inner", 15.0)
    log_coeffs = jnp.clip(log_coeffs_unsafe, clip_lower, clip_upper)
    solver_coeffs = jnp.exp(log_coeffs)

    n_subjects = b_i.shape[0]
    n_ode = len(compiled_3rdorder_solvers)
    next_occ_teval_idx = loss_static_kwargs.get("next_occ_teval_idx")
    subject_occ_active_status_per_ode = loss_static_kwargs.get("subject_occ_active_status_per_ode")
    ode_t0_vals = loss_static_kwargs["ode_t0_vals"]
    dose_mass = loss_static_kwargs["dose_mass"]
    time_mask_y = loss_static_kwargs["time_mask_y"]
    time_mask_J = loss_static_kwargs["time_mask_J"]
    subject_ode_active_status = loss_static_kwargs["subject_ode_active_status"]

    pred_y_list = []
    J_eta_list = []
    J_theta_list = []
    H_eta_list = []
    H_eta_theta_list = []
    H_theta_list = []
    T_eta_list = []
    T_eta_eta_theta_list = []
    T_eta_theta_theta_list = []
    T_theta_list = []

    for m in range(n_ode):
        solver_3rd = compiled_3rdorder_solvers[m]
        t0_batch = ode_t0_vals[m]
        coeffs_batch = (
            solver_coeffs[:, :, m, :]
            if solver_coeffs.ndim == 4
            else (solver_coeffs[:, m, :] if solver_coeffs.ndim >= 3 else solver_coeffs)
        )
        dose_batch = dose_mass[m]
        mask_y_batch = time_mask_y[m]
        mask_J_batch = time_mask_J[m]
        is_active_batch = subject_ode_active_status[:, m]

        target_shape_y = mask_y_batch.shape[1]
        ode_i_output_shape = t0_batch.shape[-1]
        n_theta_i = (coeffs_batch.shape[1] * coeffs_batch.shape[2]) if (coeffs_batch.ndim == 3 and subject_coeff_w_fe.ndim == 4) else coeffs_batch.shape[-1]
        n_eta_i = b_i.shape[-1]

        if next_occ_teval_idx is not None and next_occ_teval_idx[m] is not None:
            next_occ_teval_batch = next_occ_teval_idx[m]
            occ_active_batch = subject_occ_active_status_per_ode[m]

            def compute_active(operands):
                t0, c, d, nxt_idx, occ_act = operands
                (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc, T_conc) = solver_3rd(t0, c, d, nxt_idx, occ_act)
                return padded_pred_y, J_conc, H_conc, T_conc

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                z_T = {
                    'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_eta_i)),
                    'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_theta_i)),
                    'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i, n_theta_i)),
                    'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H, z_T)

            def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
        else:
            def compute_active(operands):
                t0, c, d = operands
                (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc, T_conc) = solver_3rd(t0, c, d)
                return padded_pred_y, J_conc, H_conc, T_conc

            def compute_inactive(operands):
                z_pred = jnp.zeros((target_shape_y,))
                z_J = {
                    'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                    'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                }
                z_H = {
                    'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                    'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                    'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                }
                z_T = {
                    'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_eta_i)),
                    'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_theta_i)),
                    'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i, n_theta_i)),
                    'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                }
                return (z_pred, z_J, z_H, z_T)

            def conditional_solve_fn(t0, c, d, active):
                return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

            (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch) = jax.vmap(
                conditional_solve_fn, in_axes=(0, 0, 0, 0)
            )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

        padded_pred_y_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch, padded_pred_y_batch, 0.0))
        J_eta_masked = jax.lax.stop_gradient(jnp.where(mask_J_batch, J_conc_res_batch['J_conc_wrt_eta'], 0.0))
        J_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None], J_conc_res_batch['J_conc_wrt_theta'], 0.0))
        H_eta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta'], 0.0))
        H_eta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_eta_theta'], 0.0))
        H_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None], H_conc_res_batch['H_conc_wrt_theta'], 0.0))
        T_eta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta'], 0.0))
        T_eta_eta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta_eta_theta'], 0.0))
        T_eta_theta_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_eta_theta_theta'], 0.0))
        T_theta_masked = jax.lax.stop_gradient(jnp.where(mask_y_batch[:, :, None, None, None], T_conc_res_batch['T_conc_wrt_theta'], 0.0))

        pred_y_list.append(padded_pred_y_masked)
        J_eta_list.append(J_eta_masked)
        J_theta_list.append(J_theta_masked)
        H_eta_list.append(H_eta_masked)
        H_eta_theta_list.append(H_eta_theta_masked)
        H_theta_list.append(H_theta_masked)
        T_eta_list.append(T_eta_masked)
        T_eta_eta_theta_list.append(T_eta_eta_theta_masked)
        T_eta_theta_theta_list.append(T_eta_theta_theta_masked)
        T_theta_list.append(T_theta_masked)

    return {
        "pred_y_masked": pred_y_list,
        "J_conc_wrt_eta_masked": J_eta_list,
        "J_conc_wrt_theta_masked": J_theta_list,
        "H_conc_wrt_eta_masked": H_eta_list,
        "H_conc_wrt_eta_theta_masked": H_eta_theta_list,
        "H_conc_wrt_theta_masked": H_theta_list,
        "T_conc_wrt_eta_masked": T_eta_list,
        "T_conc_wrt_eta_eta_theta_masked": T_eta_eta_theta_list,
        "T_conc_wrt_eta_theta_theta_masked": T_eta_theta_theta_list,
        "T_conc_wrt_theta_masked": T_theta_list,
    }


def _eval_regularization_penalty_beta(
    opt_params: Float[Array, "n_opt_params"],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
) -> Float[Array, ""]:
    r"""Evaluate the scalar prior regularization penalty R(beta) via algebraic AD."""
    raw_reg_fn = loss_static_kwargs.get("objective_regularization_func")
    if raw_reg_fn is None:
        return jnp.array(0.0, dtype=opt_params.dtype)
    reg_fn = _wrap_regularization_func(raw_reg_fn)
    dyn = _jittable_param_unpack(opt_params, **unpacker_static_kwargs)
    pop_coeff_map = (
        loss_static_kwargs.get("pop_coeff_unpack_map")
        if loss_static_kwargs.get("pop_coeff_unpack_map") is not None
        else loss_static_kwargs.get("ode_coeffs_idx_map")
    )
    reg_val, _ = reg_fn(
        0.0,
        log_pop_coeff=dyn["pop_coeff"],
        pop_coeff_unpack_map=pop_coeff_map,
        omega2=dyn["omega2"],
        omega_unpack_map=loss_static_kwargs.get("omega_unpack_map"),
        sigma2_add=dyn["sigma2_add"],
        sigma_add_unpack_map=loss_static_kwargs.get("sigma_add_unpack_map"),
        sigma_prop=dyn["sigma_prop"],
        sigma_prop_unpack_map=loss_static_kwargs.get("sigma_prop_unpack_map"),
        theta=dyn["theta"],
        theta_unpack_map=loss_static_kwargs.get("theta_unpack_map"),
    )
    return jnp.asarray(reg_val, dtype=opt_params.dtype)


def _calc_inv_omega2(
    dyn_omega2: Float[Array, "n_etas n_etas"],
    om2_bar: Float[Array, "n_etas n_etas"],
    om2_inv_bar: Float[Array, "n_etas n_etas"],
    mode: Literal["exact", "neumann_2nd"] = "exact",
) -> Float[Array, "n_etas n_etas"]:
    r"""Compute or approximate dyn_omega2^-1 using exact inversion or 2nd-order Neumann series expansion."""
    if dyn_omega2.shape[0] == 0:
        return dyn_omega2
    if mode == "exact":
        return jnp.linalg.inv(dyn_omega2)
    elif mode in ("neumann_2nd", "neumann"):
        delta_om = dyn_omega2 - om2_bar
        inv_d_inv = om2_inv_bar @ delta_om @ om2_inv_bar
        quad_term = inv_d_inv @ delta_om @ om2_inv_bar
        return om2_inv_bar - inv_d_inv + quad_term
    else:
        raise ValueError(f"Unknown omega_inv_mode: '{mode}'. Expected 'exact' or 'neumann_2nd'.")


def _eval_subject_nominal_quantities(
    i: int,
    bar_b_i: Float[Array, "n_etas"],
    bar_beta: Float[Array, "n_opt_params"],
    jet_batch: Dict[str, List[Optional[Float[Array, "..."]]]],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    use_gn_ift_in_hessian: bool = False,
    include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
    eps_eig: float = 1e-6,
    jitter: float = 1e-6,
    omega2_inv: Optional[Float[Array, "n_etas n_etas"]] = None,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
    return_jax_scalars: bool = False,
) -> Dict[str, Any]:
    r"""Compute analytical nominal quantities (T_l_i, U_i, v_i, H_true, H_GN, C_i, grad_i) for subject i."""
    n_odes = len(jet_batch["pred_y_masked"])
    n_eta = bar_b_i.shape[0]

    padded_y = loss_static_kwargs["padded_y"]
    time_mask_y = loss_static_kwargs["time_mask_y"]
    subject_ode_active_status = loss_static_kwargs["subject_ode_active_status"]
    theta_data = loss_static_kwargs.get("theta_data")
    use_surrogate_neg2ll = loss_static_kwargs.get("use_surrogate_neg2ll", False)
    propagate_sigma2_arr = loss_static_kwargs.get("propagate_sigma2_arr")
    dR_df_arr = loss_static_kwargs.get("dR_df_arr")
    obs_error_group_idx_add_arr = loss_static_kwargs.get("obs_error_group_idx_add_arr")
    obs_error_group_idx_prop_arr = loss_static_kwargs.get("obs_error_group_idx_prop_arr")
    clip_lo = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_outer", -15.0)
    clip_hi = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_outer", 15.0)

    def _calc_z_fe(beta_vec):
        dyn = _jittable_param_unpack(beta_vec, **unpacker_static_kwargs)
        pop_coeff = dyn["pop_coeff"]
        theta = dyn["theta"]
        if theta.shape[0] == 0 or theta_data is None:
            data_contrib = 0.0
        else:
            data_contrib = theta @ theta_data[i]
        subj_unsafe = data_contrib + pop_coeff
        subj_safe = jnp.clip(subj_unsafe, clip_lo, clip_hi)
        return subj_safe, dyn

    bar_z_fe, dyn_bar = _calc_z_fe(bar_beta)

    # Precompute / reuse omega2_inv if not passed in
    if omega2_inv is None:
        om2_bar = dyn_bar["omega2"]
        if om2_bar.shape[0] > 0:
            omega2_inv = _raw_cho_inv_or_safe(om2_bar, eps_eig=eps_eig)
        else:
            omega2_inv = jnp.zeros((0, 0), dtype=bar_beta.dtype)

    def _eval_poly_for_ode(m, b_vec, beta_vec, z_fe_vec, dyn_dict):
        delta_b = b_vec - bar_b_i
        if z_fe_vec.ndim == 3:
            delta_z_m = z_fe_vec[:, m, :] - bar_z_fe[:, m, :]
        elif z_fe_vec.ndim == 2:
            delta_z_m = z_fe_vec[m, :] - bar_z_fe[m, :]
        else:
            delta_z_m = z_fe_vec - bar_z_fe

        has_T = (
            jet_batch.get("T_conc_wrt_eta_masked") is not None
            and jet_batch["T_conc_wrt_eta_masked"][m] is not None
        )
        T_bbb = jet_batch["T_conc_wrt_eta_masked"][m][i] if has_T else None
        T_bbth = jet_batch["T_conc_wrt_eta_eta_theta_masked"][m][i] if has_T else None
        T_bthth = jet_batch["T_conc_wrt_eta_theta_theta_masked"][m][i] if has_T else None
        T_ththth = jet_batch["T_conc_wrt_theta_masked"][m][i] if has_T else None

        pred_y_m, J_eta_m = eval_local_3rd_order_taylor_surrogate(
            delta_b=delta_b,
            delta_z_fe=delta_z_m,
            pred_y=jet_batch["pred_y_masked"][m][i],
            J_eta=jet_batch["J_conc_wrt_eta_masked"][m][i],
            J_theta=jet_batch["J_conc_wrt_theta_masked"][m][i],
            H_bb=jet_batch["H_conc_wrt_eta_masked"][m][i],
            H_bth=jet_batch["H_conc_wrt_eta_theta_masked"][m][i],
            H_thth=jet_batch["H_conc_wrt_theta_masked"][m][i],
            T_bbb=T_bbb,
            T_bbth=T_bbth,
            T_bthth=T_bthth,
            T_ththth=T_ththth,
            mask_y=time_mask_y[m][i],
        )
        return pred_y_m, J_eta_m

    def _get_sigma_for_ode(m, dyn_dict):
        s2_add = dyn_dict["sigma2_add"]
        s_prop = dyn_dict["sigma_prop"]
        if obs_error_group_idx_add_arr is not None and m < len(obs_error_group_idx_add_arr) and obs_error_group_idx_add_arr[m] is not None:
            g_add = obs_error_group_idx_add_arr[m][i]
            s2_vec = jnp.atleast_1d(s2_add[m] if isinstance(s2_add, (tuple, list)) else s2_add)
            if s2_vec.shape[0] > 0:
                s2_m = jnp.where(g_add >= 0, s2_vec[jnp.maximum(g_add, 0)], 0.0)
            else:
                s2_m = 0.0
        elif isinstance(s2_add, (tuple, list)):
            s2_m = s2_add[m]
        elif getattr(s2_add, "ndim", 0) > 0 and s2_add.shape[0] > m:
            s2_m = s2_add[m]
        else:
            s2_m = s2_add

        if obs_error_group_idx_prop_arr is not None and m < len(obs_error_group_idx_prop_arr) and obs_error_group_idx_prop_arr[m] is not None:
            g_prop = obs_error_group_idx_prop_arr[m][i]
            sp_vec = jnp.atleast_1d(s_prop[m] if isinstance(s_prop, (tuple, list)) else s_prop)
            if sp_vec.shape[0] > 0:
                sp_m = jnp.where(g_prop >= 0, sp_vec[jnp.maximum(g_prop, 0)], 0.0)
            else:
                sp_m = 0.0
        elif isinstance(s_prop, (tuple, list)):
            sp_m = s_prop[m]
        elif getattr(s_prop, "ndim", 0) > 0 and s_prop.shape[0] > m:
            sp_m = s_prop[m]
        else:
            sp_m = s_prop
        return s2_m, sp_m

    def ell_inner_poly_fn(b_vec, beta_vec):
        z_fe, dyn = _calc_z_fe(beta_vec)
        sum_data = 0.0
        for m in range(n_odes):
            is_active = subject_ode_active_status[i, m]
            pred_y_m, _ = _eval_poly_for_ode(m, b_vec, beta_vec, z_fe, dyn)
            s2_m, sp_m = _get_sigma_for_ode(m, dyn)
            masked_resid = jnp.where(time_mask_y[m][i], padded_y[m][i] - pred_y_m, 0.0)
            data_loss_m, _ = estimate_data_likelihood_i(
                masked_residuals_i=masked_resid,
                pred_y_masked_i=pred_y_m,
                time_mask_y_i=time_mask_y[m][i],
                sigma2_add=s2_m,
                sigma_prop=sp_m,
                use_surrogate_neg2ll=use_surrogate_neg2ll,
                propagate_sigma2=propagate_sigma2_arr[m],
            )
            sum_data = sum_data + jnp.where(is_active, data_loss_m, 0.0)
        inv_omega2 = _calc_inv_omega2(dyn["omega2"], dyn_bar["omega2"], omega2_inv, mode=omega_inv_mode)
        b_quad = b_vec @ (inv_omega2 @ b_vec)
        return sum_data + b_quad

    def ell_non_det_poly_fn(b_vec, beta_vec):
        z_fe, dyn = _calc_z_fe(beta_vec)
        log_det_om = jnp.linalg.slogdet(dyn["omega2"])[1]
        return ell_inner_poly_fn(b_vec, beta_vec) + log_det_om

    def G_poly_fn(b_vec, beta_vec):
        return jax.grad(ell_inner_poly_fn, argnums=0)(b_vec, beta_vec)

    def pi_poly_fn(b_vec, beta_vec):
        z_fe, dyn = _calc_z_fe(beta_vec)
        H_GN_total = jnp.zeros((n_eta, n_eta), dtype=b_vec.dtype)
        for m in range(n_odes):
            is_active = subject_ode_active_status[i, m]
            pred_y_m, J_eta_m = _eval_poly_for_ode(m, b_vec, beta_vec, z_fe, dyn)
            s2_m, sp_m = _get_sigma_for_ode(m, dyn)
            w = compute_w_gn(pred_y_m, s2_m, sp_m, propagate_sigma2_arr[m], dR_df_arr[m])
            w_masked = jnp.where(time_mask_y[m][i], w, 0.0)
            H_m = jnp.einsum('t, ti, tj -> ij', w_masked, J_eta_m, J_eta_m)
            H_GN_total = H_GN_total + jnp.where(is_active, H_m, 0.0)
        inv_omega2 = _calc_inv_omega2(dyn["omega2"], dyn_bar["omega2"], omega2_inv, mode=omega_inv_mode)
        M = 0.5 * H_GN_total + inv_omega2 + jitter * jnp.eye(n_eta)
        return jnp.linalg.slogdet(M)[1]

    # Mode and Cross Derivatives at (bar_b_i, bar_beta)
    G_i_0 = jax.lax.stop_gradient(G_poly_fn(bar_b_i, bar_beta))
    H_true_i = jax.lax.stop_gradient(jax.jacfwd(G_poly_fn, argnums=0)(bar_b_i, bar_beta))
    H_bbeta_i = jax.lax.stop_gradient(jax.jacfwd(G_poly_fn, argnums=1)(bar_b_i, bar_beta))
    g_pi_b_i = jax.lax.stop_gradient(jax.grad(pi_poly_fn, argnums=0)(bar_b_i, bar_beta))

    # Gauss-Newton inner curvature at mode
    inv_omega2_bar = omega2_inv
    H_GN_data_i = jnp.zeros((n_eta, n_eta), dtype=bar_b_i.dtype)
    for m in range(n_odes):
        is_active = subject_ode_active_status[i, m]
        pred_y_m, J_eta_m = _eval_poly_for_ode(m, bar_b_i, bar_beta, bar_z_fe, dyn_bar)
        s2_m, sp_m = _get_sigma_for_ode(m, dyn_bar)
        w = compute_w_gn(pred_y_m, s2_m, sp_m, propagate_sigma2_arr[m], dR_df_arr[m])
        w_masked = jnp.where(time_mask_y[m][i], w, 0.0)
        H_m = jnp.einsum('t, ti, tj -> ij', w_masked, J_eta_m, J_eta_m)
        H_GN_data_i = H_GN_data_i + jnp.where(is_active, H_m, 0.0)
    H_GN_i = H_GN_data_i + 2.0 * inv_omega2_bar
    M_bar = 0.5 * H_GN_data_i + inv_omega2_bar + jitter * jnp.eye(n_eta)
    C_i = _raw_inv_or_safe(M_bar, eps_eig=eps_eig)

    # Invert H_IFT via sanitized symmetric eigendecomposition with spectral floor
    # (preserves exact Stage 2-6 numerical parity while surfacing `used_floor` diagnostics)
    if use_gn_ift_in_hessian:
        H_ift_mat = H_GN_i + eps_eig * jnp.eye(n_eta)
    else:
        H_ift_mat = H_true_i

    if n_eta > 0:
        H_sym = jnp.nan_to_num(0.5 * (H_ift_mat + H_ift_mat.T), nan=0.0, posinf=1e12, neginf=-1e12)
        w_eig, V_eig = jnp.linalg.eigh(H_sym)
        used_floor = jnp.any(w_eig < eps_eig)
        w_clipped = jnp.maximum(w_eig, eps_eig)
        H_ift_inv = (V_eig / w_clipped) @ V_eig.T
        H_true_clean = jnp.nan_to_num(0.5 * (H_true_i + H_true_i.T), nan=0.0, posinf=1e12, neginf=-1e12)
        min_eig_H_true_i = jnp.min(jnp.linalg.eigvalsh(H_true_clean))
        inner_grad_inf_norm = jnp.max(jnp.abs(G_i_0))
    else:
        H_ift_inv = jnp.zeros((0, 0), dtype=bar_beta.dtype)
        used_floor = jnp.asarray(False)
        min_eig_H_true_i = jnp.asarray(0.0, dtype=bar_beta.dtype)
        inner_grad_inf_norm = jnp.asarray(0.0, dtype=bar_beta.dtype)

    # First Mode Sensitivity Matrix U_i and Curvature Adjoint Vector v_i
    U_i_beta = jax.lax.stop_gradient(- H_ift_inv @ H_bbeta_i)
    v_i = jax.lax.stop_gradient(- H_ift_inv @ g_pi_b_i)

    # 1. Closed-Form Data + Prior Hessian T_l_i
    H_ell_betabeta_i = jax.hessian(ell_non_det_poly_fn, argnums=1)(bar_b_i, bar_beta)
    T_l_i_beta = H_ell_betabeta_i + 0.5 * (H_bbeta_i.T @ U_i_beta + U_i_beta.T @ H_bbeta_i)

    D_G_bar = H_bbeta_i + H_true_i @ U_i_beta
    if include_inner_grad_residual == "auto":
        res_gate = jnp.where(inner_grad_inf_norm > 1e-5, jnp.asarray(1.0, dtype=bar_beta.dtype), jnp.asarray(0.0, dtype=bar_beta.dtype))
    elif bool(include_inner_grad_residual):
        res_gate = jnp.asarray(1.0, dtype=bar_beta.dtype)
    else:
        res_gate = jnp.asarray(0.0, dtype=bar_beta.dtype)

    if (include_inner_grad_residual == "auto") or bool(include_inner_grad_residual):
        v_data = - H_ift_inv @ G_i_0
        T_res_1st = 0.5 * (U_i_beta.T @ D_G_bar + D_G_bar.T @ U_i_beta)
        T_l_i_beta = T_l_i_beta + res_gate * T_res_1st
    else:
        v_data = None

    # Subject Gradient
    grad_ell_beta = jax.grad(ell_non_det_poly_fn, argnums=1)(bar_b_i, bar_beta)
    grad_pi_beta = jax.grad(pi_poly_fn, argnums=1)(bar_b_i, bar_beta)
    grad_i_beta = grad_ell_beta + grad_pi_beta + U_i_beta.T @ (G_i_0 + g_pi_b_i)

    return {
        "T_l_i_beta": T_l_i_beta,
        "U_i_beta": U_i_beta,
        "v_i": v_i,
        "v_data": v_data,
        "D_G_bar": D_G_bar,
        "H_true_i": H_true_i,
        "H_GN_i": H_GN_i,
        "C_i": C_i,
        "H_ift_inv": H_ift_inv,
        "grad_i_beta": grad_i_beta,
        "G_i_0": G_i_0,
        "g_pi_b_i": g_pi_b_i,
        "pi_poly_fn": pi_poly_fn,
        "G_poly_fn": G_poly_fn,
        "used_floor": used_floor,
        "min_eig_H_true_i": min_eig_H_true_i,
        "inner_grad_inf_norm": inner_grad_inf_norm,
        "res_gate": res_gate,
    }


def compute_focei_outer_hessian_from_jet_batch(
    opt_params: Float[Array, "n_opt_params"],
    b_i_batch: Float[Array, "n_subjects n_etas"],
    jet_batch: Dict[str, List[Float[Array, "..."]]],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    use_gn_ift_in_hessian: bool = False,
    include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
    eps_eig: float = 1e-6,
    jitter: float = 1e-6,
    omega2_inv: Optional[Float[Array, "n_etas n_etas"]] = None,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
    return_jax_scalars: bool = False,
) -> Dict[str, Any]:
    r"""Assemble exact analytical FOCE-I outer Hessian matrices per subject and across the cohort.

    Evaluates T_l_i, T_pi_i (1st-mode and 2nd-mode scalar adjoint contractions), U_i, v_i, and C_i
    using the Diffrax-free degree-3 Taylor surrogate.
    """
    n_subjects = b_i_batch.shape[0]
    n_opt = opt_params.shape[0]
    subject_ode_active_status = loss_static_kwargs["subject_ode_active_status"]

    def compute_subject_i(i):
        bar_b_i = jax.lax.stop_gradient(b_i_batch[i])
        bar_beta = jax.lax.stop_gradient(opt_params)

        nom = _eval_subject_nominal_quantities(
            i=i,
            bar_b_i=bar_b_i,
            bar_beta=bar_beta,
            jet_batch=jet_batch,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
        )

        U_i_beta = nom["U_i_beta"]
        v_i = nom["v_i"]
        D_G_bar = nom["D_G_bar"]
        pi_poly_fn = nom["pi_poly_fn"]
        G_poly_fn = nom["G_poly_fn"]
        T_l_i_beta = nom["T_l_i_beta"]

        zeros_P = jnp.zeros((n_opt,), dtype=opt_params.dtype)

        res_gate = nom["res_gate"]
        if (include_inner_grad_residual == "auto") or bool(include_inner_grad_residual):
            v_data = nom["v_data"]
            def psi_res(delta_beta):
                G_eval = G_poly_fn(bar_b_i + U_i_beta @ delta_beta, bar_beta + delta_beta)
                return (v_data @ G_eval) - (v_data @ D_G_bar) @ delta_beta
            T_res_2nd = jax.hessian(psi_res)(zeros_P)
            T_l_i_beta = T_l_i_beta + res_gate * T_res_2nd

        # 2. Mode-Tangent Curvature Penalty Hessians
        def psi_pi_1(delta_beta):
            return pi_poly_fn(bar_b_i + U_i_beta @ delta_beta, bar_beta + delta_beta)
        T_pi_1st_mode_i = jax.hessian(psi_pi_1)(zeros_P)

        def psi_pi_2(delta_beta):
            G_eval = G_poly_fn(bar_b_i + U_i_beta @ delta_beta, bar_beta + delta_beta)
            return (v_i @ G_eval) - (v_i @ D_G_bar) @ delta_beta
        T_pi_2nd_mode_i = jax.hessian(psi_pi_2)(zeros_P)

        T_pi_i_beta = T_pi_1st_mode_i + T_pi_2nd_mode_i

        # Total Subject Hessian
        H_i_beta = 0.5 * ((T_l_i_beta + T_pi_i_beta) + (T_l_i_beta + T_pi_i_beta).T)

        grad_i_beta = nom["grad_i_beta"]

        # Mask inactive / non-finite subjects while recording visibility flags
        has_any_active = jnp.any(subject_ode_active_status[i])
        is_finite = jnp.all(jnp.isfinite(H_i_beta)) & jnp.all(jnp.isfinite(grad_i_beta)) & has_any_active
        H_i_beta = jnp.where(is_finite, H_i_beta, 0.0)
        T_l_i_beta = jnp.where(is_finite, T_l_i_beta, 0.0)
        T_pi_i_beta = jnp.where(is_finite, T_pi_i_beta, 0.0)
        T_pi_1st_mode_i = jnp.where(is_finite, T_pi_1st_mode_i, 0.0)
        T_pi_2nd_mode_i = jnp.where(is_finite, T_pi_2nd_mode_i, 0.0)
        grad_i_beta = jnp.where(is_finite, grad_i_beta, 0.0)

        return (
            H_i_beta,
            T_l_i_beta,
            T_pi_i_beta,
            T_pi_1st_mode_i,
            T_pi_2nd_mode_i,
            U_i_beta,
            v_i,
            nom["H_true_i"],
            nom["H_GN_i"],
            nom["C_i"],
            grad_i_beta,
            is_finite,
            has_any_active,
            nom["used_floor"],
            nom["min_eig_H_true_i"],
            nom["inner_grad_inf_norm"],
        )

    res = [compute_subject_i(i) for i in range(n_subjects)]
    H_i_beta_arr = jnp.stack([r[0] for r in res], axis=0)
    T_l_i_beta_arr = jnp.stack([r[1] for r in res], axis=0)
    T_pi_i_beta_arr = jnp.stack([r[2] for r in res], axis=0)
    T_pi_1st_arr = jnp.stack([r[3] for r in res], axis=0)
    T_pi_2nd_arr = jnp.stack([r[4] for r in res], axis=0)
    U_i_arr = jnp.stack([r[5] for r in res], axis=0)
    v_i_arr = jnp.stack([r[6] for r in res], axis=0)
    H_true_arr = jnp.stack([r[7] for r in res], axis=0)
    H_GN_arr = jnp.stack([r[8] for r in res], axis=0)
    C_i_arr = jnp.stack([r[9] for r in res], axis=0)
    grad_i_arr = jnp.stack([r[10] for r in res], axis=0)
    subject_finite_mask = jnp.stack([r[11] for r in res], axis=0)
    active_mask = jnp.stack([r[12] for r in res], axis=0)
    used_floor_arr = jnp.stack([r[13] for r in res], axis=0)
    min_eig_H_arr = jnp.stack([r[14] for r in res], axis=0)
    inner_grad_norm_arr = jnp.stack([r[15] for r in res], axis=0)

    n_nonfinite_arr = jnp.sum(active_mask & (~subject_finite_mask))
    n_indef_arr = jnp.sum(used_floor_arr & active_mask)
    min_eig_arr = (
        jnp.min(jnp.where(active_mask, min_eig_H_arr, jnp.inf))
        if n_subjects > 0
        else jnp.asarray(0.0, dtype=opt_params.dtype)
    )
    max_inner_grad_arr = (
        jnp.max(jnp.where(subject_finite_mask, inner_grad_norm_arr, 0.0))
        if n_subjects > 0
        else jnp.asarray(0.0, dtype=opt_params.dtype)
    )

    return {
        "H_i_beta": H_i_beta_arr,
        "T_l_i_beta": T_l_i_beta_arr,
        "T_pi_i_beta": T_pi_i_beta_arr,
        "T_pi_1st_mode_i_beta": T_pi_1st_arr,
        "T_pi_2nd_mode_i_beta": T_pi_2nd_arr,
        "U_i_beta": U_i_arr,
        "v_i": v_i_arr,
        "H_true_i": H_true_arr,
        "H_GN_i": H_GN_arr,
        "C_i": C_i_arr,
        "grad_i_beta": grad_i_arr,
        "subject_finite_mask": subject_finite_mask,
        "n_nonfinite_subjects": n_nonfinite_arr if return_jax_scalars else int(n_nonfinite_arr),
        "n_indefinite_inner_subjects": n_indef_arr if return_jax_scalars else int(n_indef_arr),
        "min_eig_H_true_i": min_eig_arr if return_jax_scalars else float(min_eig_arr),
        "max_inner_grad_inf_norm": max_inner_grad_arr if return_jax_scalars else float(max_inner_grad_arr),
    }


def _eval_subject_mode_tangent_curvature_grads_from_2nd_jet(
    opt_params_eval: Float[Array, "n_opt_params"],
    b_i_eval_batch: Float[Array, "n_subjects n_etas"],
    jet_2nd_eval_batch: Dict[str, List[Optional[Float[Array, "..."]]]],
    U_i_bar_batch: Float[Array, "n_subjects n_etas n_opt_params"],
    v_i_bar_batch: Float[Array, "n_subjects n_etas"],
    v_data_bar_batch: Optional[Float[Array, "n_subjects n_etas"]],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    include_inner_grad_residual: bool = False,
    jitter: float = 1e-6,
    omega2_inv: Optional[Float[Array, "n_etas n_etas"]] = None,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
    om2_bar: Optional[Float[Array, "n_etas n_etas"]] = None,
) -> Tuple[
    Float[Array, "n_subjects n_opt_params"],
    Float[Array, "n_subjects n_opt_params"],
    Float[Array, "n_subjects n_opt_params"],
]:
    r"""Evaluate (g_pi_1st, g_pi_2nd, g_res_2nd) across all subjects at a mode-tangent point (b_i_eval, opt_params_eval)."""
    n_subjects = b_i_eval_batch.shape[0]
    n_opt = opt_params_eval.shape[0]
    n_odes = len(jet_2nd_eval_batch["pred_y_masked"])

    padded_y = [jnp.asarray(y) for y in loss_static_kwargs["padded_y"]]
    time_mask_y = [jnp.asarray(m) for m in loss_static_kwargs["time_mask_y"]]
    subject_ode_active_status = jnp.asarray(loss_static_kwargs["subject_ode_active_status"])
    theta_data = jnp.asarray(loss_static_kwargs["theta_data"]) if loss_static_kwargs.get("theta_data") is not None else None
    use_surrogate_neg2ll = loss_static_kwargs.get("use_surrogate_neg2ll", False)
    propagate_sigma2_arr = loss_static_kwargs.get("propagate_sigma2_arr")
    dR_df_arr = loss_static_kwargs.get("dR_df_arr")
    obs_error_group_idx_add_arr = loss_static_kwargs.get("obs_error_group_idx_add_arr")
    if obs_error_group_idx_add_arr is not None:
        obs_error_group_idx_add_arr = [jnp.asarray(g) if g is not None else None for g in obs_error_group_idx_add_arr]
    obs_error_group_idx_prop_arr = loss_static_kwargs.get("obs_error_group_idx_prop_arr")
    if obs_error_group_idx_prop_arr is not None:
        obs_error_group_idx_prop_arr = [jnp.asarray(g) if g is not None else None for g in obs_error_group_idx_prop_arr]
    clip_lo = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_outer", -15.0)
    clip_hi = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_outer", 15.0)

    dyn_eval = _jittable_param_unpack(opt_params_eval, **unpacker_static_kwargs)
    if om2_bar is None:
        om2_bar = dyn_eval["omega2"]
    if omega2_inv is None:
        if om2_bar.shape[0] > 0:
            omega2_inv = _safe_spd_inv(om2_bar)
        else:
            omega2_inv = jnp.zeros((0, 0), dtype=opt_params_eval.dtype)

    def _eval_subject_i(i):
        bar_b_i = b_i_eval_batch[i]
        bar_beta = opt_params_eval
        n_eta = bar_b_i.shape[0]
        U_i_bar = U_i_bar_batch[i]
        v_i_bar = v_i_bar_batch[i]
        v_data_bar = v_data_bar_batch[i] if v_data_bar_batch is not None else None

        def _calc_z_fe(beta_vec):
            dyn = _jittable_param_unpack(beta_vec, **unpacker_static_kwargs)
            pop_coeff = dyn["pop_coeff"]
            theta = dyn["theta"]
            if theta.shape[0] == 0 or theta_data is None:
                data_contrib = 0.0
            else:
                data_contrib = theta @ theta_data[i]
            subj_unsafe = data_contrib + pop_coeff
            subj_safe = jnp.clip(subj_unsafe, clip_lo, clip_hi)
            return subj_safe, dyn

        bar_z_fe, _ = _calc_z_fe(bar_beta)

        def _eval_poly_for_ode(m, b_vec, beta_vec, z_fe_vec, dyn_dict):
            delta_b = b_vec - bar_b_i
            if z_fe_vec.ndim == 3:
                delta_z_m = z_fe_vec[:, m, :] - bar_z_fe[:, m, :]
            elif z_fe_vec.ndim == 2:
                delta_z_m = z_fe_vec[m, :] - bar_z_fe[m, :]
            else:
                delta_z_m = z_fe_vec - bar_z_fe

            pred_y_m, J_eta_m = eval_local_3rd_order_taylor_surrogate(
                delta_b=delta_b,
                delta_z_fe=delta_z_m,
                pred_y=jet_2nd_eval_batch["pred_y_masked"][m][i],
                J_eta=jet_2nd_eval_batch["J_conc_wrt_eta_masked"][m][i],
                J_theta=jet_2nd_eval_batch["J_conc_wrt_theta_masked"][m][i],
                H_bb=jet_2nd_eval_batch["H_conc_wrt_eta_masked"][m][i],
                H_bth=jet_2nd_eval_batch["H_conc_wrt_eta_theta_masked"][m][i],
                H_thth=jet_2nd_eval_batch["H_conc_wrt_theta_masked"][m][i],
                T_bbb=None,
                T_bbth=None,
                T_bthth=None,
                T_ththth=None,
                mask_y=time_mask_y[m][i],
            )
            return pred_y_m, J_eta_m

        def _get_sigma_for_ode(m, dyn_dict):
            s2_add = dyn_dict["sigma2_add"]
            s_prop = dyn_dict["sigma_prop"]
            if obs_error_group_idx_add_arr is not None and m < len(obs_error_group_idx_add_arr) and obs_error_group_idx_add_arr[m] is not None:
                g_add = obs_error_group_idx_add_arr[m][i]
                s2_vec = jnp.atleast_1d(s2_add[m] if isinstance(s2_add, (tuple, list)) else s2_add)
                if s2_vec.shape[0] > 0:
                    s2_m = jnp.where(g_add >= 0, s2_vec[jnp.maximum(g_add, 0)], 0.0)
                else:
                    s2_m = 0.0
            elif isinstance(s2_add, (tuple, list)):
                s2_m = s2_add[m]
            elif getattr(s2_add, "ndim", 0) > 0 and s2_add.shape[0] > m:
                s2_m = s2_add[m]
            else:
                s2_m = s2_add

            if obs_error_group_idx_prop_arr is not None and m < len(obs_error_group_idx_prop_arr) and obs_error_group_idx_prop_arr[m] is not None:
                g_prop = obs_error_group_idx_prop_arr[m][i]
                sp_vec = jnp.atleast_1d(s_prop[m] if isinstance(s_prop, (tuple, list)) else s_prop)
                if sp_vec.shape[0] > 0:
                    sp_m = jnp.where(g_prop >= 0, sp_vec[jnp.maximum(g_prop, 0)], 0.0)
                else:
                    sp_m = 0.0
            elif isinstance(s_prop, (tuple, list)):
                sp_m = s_prop[m]
            elif getattr(s_prop, "ndim", 0) > 0 and s_prop.shape[0] > m:
                sp_m = s_prop[m]
            else:
                sp_m = s_prop
            return s2_m, sp_m

        def ell_inner_poly_fn(b_vec, beta_vec):
            z_fe, dyn = _calc_z_fe(beta_vec)
            sum_data = 0.0
            for m in range(n_odes):
                is_active = subject_ode_active_status[i, m]
                pred_y_m, _ = _eval_poly_for_ode(m, b_vec, beta_vec, z_fe, dyn)
                s2_m, sp_m = _get_sigma_for_ode(m, dyn)
                masked_resid = jnp.where(time_mask_y[m][i], padded_y[m][i] - pred_y_m, 0.0)
                data_loss_m, _ = estimate_data_likelihood_i(
                    masked_residuals_i=masked_resid,
                    pred_y_masked_i=pred_y_m,
                    time_mask_y_i=time_mask_y[m][i],
                    sigma2_add=s2_m,
                    sigma_prop=sp_m,
                    use_surrogate_neg2ll=use_surrogate_neg2ll,
                    propagate_sigma2=propagate_sigma2_arr[m],
                )
                sum_data = sum_data + jnp.where(is_active, data_loss_m, 0.0)
            inv_omega2 = _calc_inv_omega2(dyn["omega2"], om2_bar, omega2_inv, mode=omega_inv_mode)
            b_quad = b_vec @ (inv_omega2 @ b_vec)
            return sum_data + b_quad

        def G_poly_fn(b_vec, beta_vec):
            return jax.grad(ell_inner_poly_fn, argnums=0)(b_vec, beta_vec)

        def pi_poly_fn(b_vec, beta_vec):
            z_fe, dyn = _calc_z_fe(beta_vec)
            H_GN_total = jnp.zeros((n_eta, n_eta), dtype=b_vec.dtype)
            for m in range(n_odes):
                is_active = subject_ode_active_status[i, m]
                pred_y_m, J_eta_m = _eval_poly_for_ode(m, b_vec, beta_vec, z_fe, dyn)
                s2_m, sp_m = _get_sigma_for_ode(m, dyn)
                w = compute_w_gn(pred_y_m, s2_m, sp_m, propagate_sigma2_arr[m], dR_df_arr[m])
                w_masked = jnp.where(time_mask_y[m][i], w, 0.0)
                H_m = jnp.einsum('t, ti, tj -> ij', w_masked, J_eta_m, J_eta_m)
                H_GN_total = H_GN_total + jnp.where(is_active, H_m, 0.0)
            inv_omega2 = _calc_inv_omega2(dyn["omega2"], om2_bar, omega2_inv, mode=omega_inv_mode)
            M = 0.5 * H_GN_total + inv_omega2 + jitter * jnp.eye(n_eta)
            return jnp.linalg.slogdet(M)[1]

        grad_pi_beta = jax.grad(pi_poly_fn, argnums=1)(bar_b_i, bar_beta)
        grad_pi_b = jax.grad(pi_poly_fn, argnums=0)(bar_b_i, bar_beta)
        g_pi_1st_i = grad_pi_beta + U_i_bar.T @ grad_pi_b

        def v_dot_G(b_vec, beta_vec):
            return jnp.dot(v_i_bar, G_poly_fn(b_vec, beta_vec))

        grad_vG_beta = jax.grad(v_dot_G, argnums=1)(bar_b_i, bar_beta)
        grad_vG_b = jax.grad(v_dot_G, argnums=0)(bar_b_i, bar_beta)
        g_pi_2nd_i = grad_vG_beta + U_i_bar.T @ grad_vG_b

        if include_inner_grad_residual and v_data_bar is not None:
            def v_data_dot_G(b_vec, beta_vec):
                return jnp.dot(v_data_bar, G_poly_fn(b_vec, beta_vec))
            grad_vdata_beta = jax.grad(v_data_dot_G, argnums=1)(bar_b_i, bar_beta)
            grad_vdata_b = jax.grad(v_data_dot_G, argnums=0)(bar_b_i, bar_beta)
            g_res_2nd_i = grad_vdata_beta + U_i_bar.T @ grad_vdata_b
        else:
            g_res_2nd_i = jnp.zeros_like(g_pi_1st_i)

        has_any_active = jnp.any(subject_ode_active_status[i])
        g_pi_1st_i = jnp.where(has_any_active, g_pi_1st_i, 0.0)
        g_pi_2nd_i = jnp.where(has_any_active, g_pi_2nd_i, 0.0)
        g_res_2nd_i = jnp.where(has_any_active, g_res_2nd_i, 0.0)

        return g_pi_1st_i, g_pi_2nd_i, g_res_2nd_i

    g_pi_1st_batch, g_pi_2nd_batch, g_res_2nd_batch = jax.vmap(_eval_subject_i)(jnp.arange(n_subjects))
    return g_pi_1st_batch, g_pi_2nd_batch, g_res_2nd_batch


def compute_focei_outer_hessian_hybrid_tangent_fd_batch(
    opt_params: Float[Array, "n_opt_params"],
    b_i_batch: Float[Array, "n_subjects n_etas"],
    subj_coeff_safe: Float[Array, "..."],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    use_gn_ift_in_hessian: bool = False,
    include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
    fd_eps: float = 1e-5,
    scale_fd_step: bool = True,
    eps_eig: float = 1e-6,
    jitter: float = 1e-6,
    omega2_inv: Optional[Float[Array, "n_etas n_etas"]] = None,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
    return_jax_scalars: bool = False,
) -> Dict[str, Any]:
    r"""Compute per-subject outer Hessian bundle via Method B (exact T_l_i + mode-tangent FD T_pi_i)."""
    n_subjects = b_i_batch.shape[0]
    n_opt = opt_params.shape[0]

    # Precompute / reuse omega2_inv for nominal point
    dyn_bar = _jittable_param_unpack(opt_params, **unpacker_static_kwargs)
    om2_bar = dyn_bar["omega2"]
    if omega2_inv is None:
        if om2_bar.shape[0] > 0:
            omega2_inv = _safe_spd_inv(om2_bar, eps_eig=eps_eig)
        else:
            omega2_inv = jnp.zeros((0, 0), dtype=opt_params.dtype)

    # Step 1: Nominal pass at (b_i*, beta*)
    nominal_jet = extract_2ndorder_sensitivity_jet_batch(
        b_i=b_i_batch,
        subject_coeff_w_fe=subj_coeff_safe,
        loss_static_kwargs=loss_static_kwargs,
    )

    nom_list = [
        _eval_subject_nominal_quantities(
            i=i,
            bar_b_i=jax.lax.stop_gradient(b_i_batch[i]),
            bar_beta=jax.lax.stop_gradient(opt_params),
            jet_batch=nominal_jet,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
        )
        for i in range(n_subjects)
    ]

    T_l_i_beta_arr = jnp.stack([n["T_l_i_beta"] for n in nom_list], axis=0)
    U_i_arr = jnp.stack([n["U_i_beta"] for n in nom_list], axis=0)
    v_i_arr = jnp.stack([n["v_i"] for n in nom_list], axis=0)
    v_data_arr = (
        jnp.stack([n["v_data"] for n in nom_list], axis=0)
        if include_inner_grad_residual
        else None
    )
    H_true_arr = jnp.stack([n["H_true_i"] for n in nom_list], axis=0)
    H_GN_arr = jnp.stack([n["H_GN_i"] for n in nom_list], axis=0)
    C_i_arr = jnp.stack([n["C_i"] for n in nom_list], axis=0)
    grad_i_arr = jnp.stack([n["grad_i_beta"] for n in nom_list], axis=0)

    # Step 2: Mode-tangent finite difference loop
    theta_data = loss_static_kwargs.get("theta_data")
    n_ode = len(loss_static_kwargs["ode_t0_vals"])
    clip_lo_outer = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_outer", -15.0)
    clip_hi_outer = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_outer", 15.0)

    def _calc_subj_coeff_for_beta(beta_vec):
        dyn = _jittable_param_unpack(beta_vec, **unpacker_static_kwargs)
        theta = dyn["theta"]
        if theta.shape[0] == 0 or theta_data is None:
            data_contrib = jnp.zeros((n_subjects, n_ode, dyn["pop_coeff"].shape[0]), dtype=dyn["pop_coeff"].dtype)
        else:
            data_contrib = theta @ theta_data
        subj_unsafe = data_contrib + dyn["pop_coeff"]
        return jnp.clip(subj_unsafe, clip_lo_outer, clip_hi_outer)

    P_eye = jnp.eye(n_opt, dtype=opt_params.dtype)

    res_gate_arr = jnp.stack([n["res_gate"] for n in nom_list], axis=0) if n_subjects > 0 else jnp.zeros((0,), dtype=opt_params.dtype)
    used_floor_arr = jnp.stack([n["used_floor"] for n in nom_list], axis=0) if n_subjects > 0 else jnp.zeros((0,), dtype=bool)
    min_eig_H_arr = jnp.stack([n["min_eig_H_true_i"] for n in nom_list], axis=0) if n_subjects > 0 else jnp.zeros((0,), dtype=opt_params.dtype)
    inner_grad_norm_arr = jnp.stack([n["inner_grad_inf_norm"] for n in nom_list], axis=0) if n_subjects > 0 else jnp.zeros((0,), dtype=opt_params.dtype)
    res_enabled = (include_inner_grad_residual == "auto") or bool(include_inner_grad_residual)

    def _eval_perturbation_m(m):
        e_m = P_eye[m]
        h_m_base = (fd_eps * jnp.maximum(jnp.abs(opt_params[m]), 1.0)) if scale_fd_step else fd_eps
        U_m = U_i_arr[:, :, m]  # (n_subjects, n_eta)
        max_u = jnp.maximum(jnp.max(jnp.abs(U_m)), 1e-12) if U_m.size > 0 else jnp.asarray(1e-12, dtype=opt_params.dtype)
        max_eta_step = 1e-3
        eta_step_cap = max_eta_step / max_u
        is_clamped_m = h_m_base > eta_step_cap
        h_m = jnp.minimum(h_m_base, eta_step_cap)
        beta_plus = opt_params + h_m * e_m
        beta_minus = opt_params - h_m * e_m

        b_batch_plus = b_i_batch + h_m * U_m
        b_batch_minus = b_i_batch - h_m * U_m

        subj_safe_plus = _calc_subj_coeff_for_beta(beta_plus)
        subj_safe_minus = _calc_subj_coeff_for_beta(beta_minus)

        jet_plus = extract_2ndorder_sensitivity_jet_batch(
            b_i=b_batch_plus,
            subject_coeff_w_fe=subj_safe_plus,
            loss_static_kwargs=loss_static_kwargs,
        )
        jet_minus = extract_2ndorder_sensitivity_jet_batch(
            b_i=b_batch_minus,
            subject_coeff_w_fe=subj_safe_minus,
            loss_static_kwargs=loss_static_kwargs,
        )

        g_1st_plus, g_2nd_plus, g_res_plus = _eval_subject_mode_tangent_curvature_grads_from_2nd_jet(
            opt_params_eval=beta_plus,
            b_i_eval_batch=b_batch_plus,
            jet_2nd_eval_batch=jet_plus,
            U_i_bar_batch=U_i_arr,
            v_i_bar_batch=v_i_arr,
            v_data_bar_batch=v_data_arr,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            include_inner_grad_residual=res_enabled,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
            om2_bar=om2_bar,
        )

        g_1st_minus, g_2nd_minus, g_res_minus = _eval_subject_mode_tangent_curvature_grads_from_2nd_jet(
            opt_params_eval=beta_minus,
            b_i_eval_batch=b_batch_minus,
            jet_2nd_eval_batch=jet_minus,
            U_i_bar_batch=U_i_arr,
            v_i_bar_batch=v_i_arr,
            v_data_bar_batch=v_data_arr,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            include_inner_grad_residual=res_enabled,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
            om2_bar=om2_bar,
        )

        col_1st_m = (g_1st_plus - g_1st_minus) / (2.0 * h_m)
        col_2nd_m = (g_2nd_plus - g_2nd_minus) / (2.0 * h_m)
        col_res_m = (g_res_plus - g_res_minus) / (2.0 * h_m)
        return col_1st_m, col_2nd_m, col_res_m, is_clamped_m

    cols_1st, cols_2nd, cols_res, clamped_mask = jax.vmap(_eval_perturbation_m)(jnp.arange(n_opt))
    clamped_dir_count_arr = jnp.sum(clamped_mask.astype(jnp.int32))
    raw_1st = jnp.moveaxis(cols_1st, 0, -1)  # (n_subjects, P, P)
    raw_2nd = jnp.moveaxis(cols_2nd, 0, -1)  # (n_subjects, P, P)
    raw_res = jnp.moveaxis(cols_res, 0, -1)  # (n_subjects, P, P)

    # Step 3: Symmetrization
    T_pi_1st_arr = 0.5 * (raw_1st + jnp.swapaxes(raw_1st, -2, -1))
    T_pi_2nd_arr = 0.5 * (raw_2nd + jnp.swapaxes(raw_2nd, -2, -1))
    T_pi_i_beta_arr = T_pi_1st_arr + T_pi_2nd_arr

    if res_enabled:
        T_res_2nd_arr = res_gate_arr[:, None, None] * 0.5 * (raw_res + jnp.swapaxes(raw_res, -2, -1))
        T_l_i_beta_arr = T_l_i_beta_arr + T_res_2nd_arr

    H_i_beta_arr = 0.5 * ((T_l_i_beta_arr + T_pi_i_beta_arr) + jnp.swapaxes(T_l_i_beta_arr + T_pi_i_beta_arr, -2, -1))

    # Mask inactive / non-finite subjects while recording visibility flags
    subject_ode_active_status = jnp.asarray(loss_static_kwargs["subject_ode_active_status"])
    has_any_active = jnp.any(subject_ode_active_status, axis=-1)
    is_finite = jnp.all(jnp.isfinite(H_i_beta_arr), axis=(-2, -1)) & jnp.all(jnp.isfinite(grad_i_arr), axis=-1) & has_any_active
    H_i_beta_arr = jnp.where(is_finite[:, None, None], H_i_beta_arr, 0.0)
    T_l_i_beta_arr = jnp.where(is_finite[:, None, None], T_l_i_beta_arr, 0.0)
    T_pi_i_beta_arr = jnp.where(is_finite[:, None, None], T_pi_i_beta_arr, 0.0)
    T_pi_1st_arr = jnp.where(is_finite[:, None, None], T_pi_1st_arr, 0.0)
    T_pi_2nd_arr = jnp.where(is_finite[:, None, None], T_pi_2nd_arr, 0.0)
    grad_i_arr = jnp.where(is_finite[:, None], grad_i_arr, 0.0)

    n_nonfinite_arr = jnp.sum(has_any_active & (~is_finite))
    n_indef_arr = jnp.sum(used_floor_arr & has_any_active)
    min_eig_arr = (
        jnp.min(jnp.where(has_any_active, min_eig_H_arr, jnp.inf))
        if n_subjects > 0
        else jnp.asarray(0.0, dtype=opt_params.dtype)
    )
    max_inner_grad_arr = (
        jnp.max(jnp.where(is_finite, inner_grad_norm_arr, 0.0))
        if n_subjects > 0
        else jnp.asarray(0.0, dtype=opt_params.dtype)
    )

    return {
        "H_i_beta": H_i_beta_arr,
        "T_l_i_beta": T_l_i_beta_arr,
        "T_pi_i_beta": T_pi_i_beta_arr,
        "T_pi_1st_mode_i_beta": T_pi_1st_arr,
        "T_pi_2nd_mode_i_beta": T_pi_2nd_arr,
        "U_i_beta": U_i_arr,
        "v_i": v_i_arr,
        "H_true_i": H_true_arr,
        "H_GN_i": H_GN_arr,
        "C_i": C_i_arr,
        "grad_i_beta": grad_i_arr,
        "subject_finite_mask": is_finite,
        "n_nonfinite_subjects": n_nonfinite_arr if return_jax_scalars else int(n_nonfinite_arr),
        "n_indefinite_inner_subjects": n_indef_arr if return_jax_scalars else int(n_indef_arr),
        "min_eig_H_true_i": min_eig_arr if return_jax_scalars else float(min_eig_arr),
        "max_inner_grad_inf_norm": max_inner_grad_arr if return_jax_scalars else float(max_inner_grad_arr),
        "clamped_dir_count": clamped_dir_count_arr if return_jax_scalars else int(clamped_dir_count_arr),
    }


_EXPLICIT_RK_SOLVER_NAMES = frozenset(
    {"tsit5", "dopri5", "dopri8", "bosh3", "heun", "midpoint", "euler"}
)
_IMPLICIT_SOLVER_NAMES = frozenset(
    {"kvaerno5", "kvaerno4", "kvaerno3", "kencarp5"}
)


def _classify_ode_solver_family(ode_solver: Any) -> Literal["explicit", "implicit", "unknown"]:
    """Classify a Diffrax solver instance, class, string, or IVPSolverConfig into explicit RK vs implicit."""
    if ode_solver is None:
        return "unknown"
    # Support IVPSolverConfig-like objects
    for attr in ("augdyn_ode_solver", "ode_solver", "solver_type"):
        if hasattr(ode_solver, attr):
            cand = getattr(ode_solver, attr)
            if cand is not None and cand is not ode_solver:
                fam = _classify_ode_solver_family(cand)
                if fam != "unknown":
                    return fam
    if isinstance(ode_solver, str):
        name = ode_solver.strip().lower()
    elif isinstance(ode_solver, type):
        name = ode_solver.__name__.strip().lower()
    else:
        name = type(ode_solver).__name__.strip().lower()
    if name in _EXPLICIT_RK_SOLVER_NAMES:
        return "explicit"
    if name in _IMPLICIT_SOLVER_NAMES:
        return "implicit"
    # Fallback to Diffrax abstract base classes if available
    try:
        import diffrax

        if isinstance(ode_solver, type):
            if issubclass(ode_solver, diffrax.AbstractImplicitSolver):
                return "implicit"
            if issubclass(ode_solver, diffrax.AbstractRungeKutta):
                return "explicit"
        else:
            if isinstance(ode_solver, diffrax.AbstractImplicitSolver):
                return "implicit"
            if isinstance(ode_solver, diffrax.AbstractRungeKutta):
                return "explicit"
    except Exception:
        pass
    return "unknown"


def _infer_ode_solver_from_loss_static_kwargs(loss_static_kwargs: LossStaticKwargs) -> Any:
    """Best-effort extraction of the active Diffrax solver from ``loss_static_kwargs``."""
    if not isinstance(loss_static_kwargs, dict):
        return None
    for direct_key in ("augdyn_ode_solver", "ode_solver", "solver_type"):
        val = loss_static_kwargs.get(direct_key)
        if val is not None:
            return val
    for arr_key in (
        "compiled_2ndorder_augdyn_ivp_solver_novmap_arr",
        "compiled_augdyn_ivp_solver_novmap_arr",
        "compiled_ivp_solver_novmap_arr",
    ):
        arr = loss_static_kwargs.get(arr_key)
        if arr:
            first = arr[0]
            kw = getattr(first, "keywords", None) or getattr(getattr(first, "__wrapped__", None), "keywords", None)
            if isinstance(kw, dict) and kw.get("diffrax_solver") is not None:
                return kw["diffrax_solver"]
    return None


def resolve_jet_mode_solver_aware(
    ode_solver: Any,
    n_y: int,
    n_p: int,
    order: int,
    is_comp_iov: bool = False,
) -> Literal["analytic", "anchored_fd"]:
    r"""Solver-aware variational jet mode dispatch (Innovation A).

    Parameters
    ----------
    ode_solver : Any
        Diffrax solver instance/class, solver name string, or ``IVPSolverConfig``.
    n_y : int
        Physical ODE state dimension.
    n_p : int
        Number of structural ODE parameters.
    order : int
        Requested variational derivative order (``1``, ``2``, or ``3``).
    is_comp_iov : bool, default False
        Whether compositional multi-occasion IOV / occasion-varying covariates apply
        (making the per-occasion effective parameter dimension ``n_y + n_p``).

    Returns
    -------
    Literal["analytic", "anchored_fd"]
        ``"analytic"`` for explicit RK solvers (and for implicit solvers below the dense
        Newton-LU crossover threshold), or ``"anchored_fd"`` when an implicit solver
        exceeds ``N_d > 64`` and ``(N_d ** 3) / (2 * p_eff * (N_{d-1} ** 3)) > 1.0``.
    """
    d = int(order)
    if d <= 1:
        return "analytic"
    family = _classify_ode_solver_family(ode_solver)
    if family == "explicit":
        return "analytic"
    if family == "implicit":
        p_eff = (int(n_y) + int(n_p)) if is_comp_iov else int(n_p)
        if p_eff <= 0 or int(n_y) <= 0:
            return "analytic"
        n_d = int(n_y) * math.comb(p_eff + d, d)
        n_dm1 = int(n_y) * math.comb(p_eff + d - 1, d - 1)
        denom = 2 * p_eff * (n_dm1 ** 3)
        if n_d > 64 and denom > 0 and ((n_d ** 3) / denom) > 1.0:
            return "anchored_fd"
        return "analytic"
    return "analytic"


def resolve_outer_hessian_method(
    hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"],
    loss_static_kwargs: LossStaticKwargs,
    n_tilde_p_threshold: int = 8,
    *,
    dispatch_policy: Literal["legacy", "solver_aware"] = "legacy",
    expected_evals: int = 1,
    ode_solver: Any = None,
) -> Tuple[str, int]:
    r"""Resolve 'auto' outer Hessian method under ``'legacy'`` or opt-in ``'solver_aware'`` dispatch."""
    valid_methods = {"auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"}
    if hessian_method not in valid_methods:
        raise ValueError(
            f"Invalid hessian_method: '{hessian_method}'. Must be one of {sorted(valid_methods)}."
        )
    if dispatch_policy not in ("legacy", "solver_aware"):
        raise ValueError(
            f"Invalid dispatch_policy: '{dispatch_policy}'. Must be 'legacy' or 'solver_aware'."
        )
    if int(expected_evals) < 1:
        raise ValueError(f"expected_evals must be >= 1, got {expected_evals}.")

    ode_t0_vals = loss_static_kwargs.get("ode_t0_vals", [])
    n_ode = len(ode_t0_vals)
    ode_map = loss_static_kwargs.get("ode_coeffs_idx_map") or loss_static_kwargs.get("pop_coeff_unpack_map")

    max_n_tilde_p = 0
    ode_dims: List[Tuple[int, int]] = []
    for m in range(n_ode):
        n_y_m = int(ode_t0_vals[m].shape[-1])
        if ode_map is not None:
            if isinstance(ode_map, (list, tuple)) and m < len(ode_map) and isinstance(ode_map[m], dict):
                n_p_m = len(ode_map[m])
            elif isinstance(ode_map, dict):
                n_p_m = len(ode_map)
            else:
                n_p_m = 0
        else:
            n_p_m = 0
        ode_dims.append((n_y_m, n_p_m))
        max_n_tilde_p = max(max_n_tilde_p, n_y_m + n_p_m)

    pop_coeff_w_iov = loss_static_kwargs.get("pop_coeff_w_iov_bi_idx")
    has_iov = _has_iov_effects(pop_coeff_w_iov)
    subject_coeff_w_fe = loss_static_kwargs.get("subject_coeff_w_fe_unsafe")
    has_occ_covs = (getattr(subject_coeff_w_fe, "ndim", 0) == 4)
    is_comp_iov = (has_iov or has_occ_covs)
    n_b = loss_static_kwargs.get("n_random_effects", 0)
    n_occ = loss_static_kwargs.get("n_occ", 1)

    n_phi = n_b + (n_occ * max_n_tilde_p if has_occ_covs else max_n_tilde_p)

    if hessian_method != "auto":
        return hessian_method, max_n_tilde_p

    if dispatch_policy == "solver_aware":
        eff_solver = (
            ode_solver
            if ode_solver is not None
            else _infer_ode_solver_from_loss_static_kwargs(loss_static_kwargs)
        )
        family = _classify_ode_solver_family(eff_solver)
        if family == "explicit":
            return "hybrid_tangent_fd", max_n_tilde_p
        if family == "implicit":
            reduced = any(
                resolve_jet_mode_solver_aware(
                    eff_solver, n_y_m, n_p_m, order=3, is_comp_iov=is_comp_iov
                )
                == "anchored_fd"
                for n_y_m, n_p_m in ode_dims
            )
            if reduced:
                resolved = (
                    "hybrid_tangent_fd"
                    if (int(expected_evals) == 1 and not is_comp_iov)
                    else "hybrid_ode_fd"
                )
            else:
                resolved = "analytic_3rd"
            return resolved, max_n_tilde_p

    # Legacy policy (default, and fallback if solver family cannot be inferred)
    resolved = (
        "analytic_3rd"
        if (max_n_tilde_p <= n_tilde_p_threshold and (not is_comp_iov or n_phi <= 20))
        else ("hybrid_ode_fd" if is_comp_iov else "hybrid_tangent_fd")
    )
    return resolved, max_n_tilde_p


def compute_analytic_outer_hessian(
    opt_params: Float[Array, "n_opt_params"],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    b_i: Optional[Float[Array, "n_subjects n_etas"]] = None,
    estimate_b_i: bool = False,
    include_regularization: bool = True,
    use_gn_ift_in_hessian: bool = False,
    include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
    hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "analytic_3rd",
    fd_eps: float = 1e-5,
    fd_param_scale: Literal["log", "true"] = "log",
    scale_fd_step: bool = True,
    eps_eig: float = 1e-6,
    jitter: float = 1e-6,
    omega2_inv: Optional[Float[Array, "n_etas n_etas"]] = None,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
    return_jax_scalars: bool = False,
) -> Dict[str, Any]:
    r"""Compute the exact analytical or mode-anchored hybrid FOCE-I outer Hessian matrix and diagnostic bundle.

    Returns:
        H_beta: Total outer Hessian matrix (P x P).
        H_unreg_beta: Unregularized outer Hessian matrix (P x P).
        H_reg_beta: Regularization penalty outer Hessian matrix (P x P).
        H_log: Outer Hessian on uncentered log parameter scale (s_scale^-2 * H_beta).
        R_matrix: Observed Fisher Information matrix (0.5 * H_unreg_beta).
        hessian_method: Resolved Hessian method ('analytic_3rd', 'hybrid_ode_fd', or 'hybrid_tangent_fd').
        n_tilde_p: Maximum augmented compartment dimension max_m (n_y,m + n_p,m).
        and detailed per-subject components (T_l_i, T_pi_i, U_i, v_i, C_i, grad_i).
    """
    resolved_method, max_n_tilde_p = resolve_outer_hessian_method(
        hessian_method=hessian_method,
        loss_static_kwargs=loss_static_kwargs,
    )

    opt_params_arr = jnp.asarray(opt_params, dtype=jnp.float64)
    opt_idx = unpacker_static_kwargs.get("opt_params_combined_params_idx")
    total_len = unpacker_static_kwargs.get("total_n_params")
    if opt_idx is not None and total_len is not None and opt_params_arr.shape[0] == total_len and len(opt_idx) < total_len:
        opt_params_arr = opt_params_arr[opt_idx]
    dyn = _jittable_param_unpack(opt_params_arr, **unpacker_static_kwargs)

    # 1. Resolve b_i
    if estimate_b_i or b_i is None:
        compiled_est_b_i = loss_static_kwargs.get("compiled_estimate_b_i_foce")
        if compiled_est_b_i is None:
            estimate_b_i_vmapped_ift_FOCEi = partial(
                estimate_b_i_vmapped_focei_ift,
                interaction_term_objective=interaction_term_objective_passthrough,
            )
            compiled_est_b_i = estimate_b_i_vmapped_ift_FOCEi

        theta = dyn["theta"]
        theta_data = loss_static_kwargs.get("theta_data")
        n_subjects = loss_static_kwargs["time_mask_y"][0].shape[0]
        n_coeffs = dyn["pop_coeff"].shape[0]
        n_ode = loss_static_kwargs["n_ode"]
        if theta.shape[0] == 0 or theta_data is None:
            data_contrib = jnp.zeros((n_subjects, n_ode, n_coeffs), dtype=dyn["pop_coeff"].dtype)
        else:
            data_contrib = theta @ theta_data
        subj_coeff_unsafe = data_contrib + dyn["pop_coeff"]
        clip_lo_outer = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_outer", -15.0)
        clip_hi_outer = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_outer", 15.0)
        subj_coeff_safe = jnp.clip(subj_coeff_unsafe, clip_lo_outer, clip_hi_outer)
        n_rand = dyn["omega2"].shape[0]
        b_init = jnp.zeros((n_subjects, n_rand), dtype=opt_params_arr.dtype)
        est_res = compiled_est_b_i(
            initial_b_i_batch=b_init,
            padded_y_batch=loss_static_kwargs["padded_y"],
            ode_t0_vals_batch=loss_static_kwargs["ode_t0_vals"],
            time_mask_y_batch=loss_static_kwargs["time_mask_y"],
            subject_coeff_w_fe=subj_coeff_safe,
            sigma2_add=dyn["sigma2_add"],
            sigma_prop=dyn["sigma_prop"],
            omega2=dyn["omega2"],
            n_random_effects=n_rand,
            compiled_ivp_solver=loss_static_kwargs.get("compiled_ivp_solver_novmap_arr"),
            compiled_augdyn_ivp_solver=loss_static_kwargs.get("compiled_augdyn_ivp_solver_novmap_arr"),
            compiled_2ndorder_augdyn_ivp_solver=loss_static_kwargs.get("compiled_2ndorder_augdyn_ivp_solver_novmap_arr"),
            compiled_3rdorder_augdyn_ivp_solver=loss_static_kwargs.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr"),
            pop_coeff_w_bi_idx=loss_static_kwargs.get("pop_coeff_for_J_idx"),
            pop_coeff_w_iov_bi_idx=loss_static_kwargs.get("pop_coeff_w_iov_bi_idx"),
            use_surrogate_neg2ll=loss_static_kwargs.get("use_surrogate_neg2ll", False),
            optimizer_inner_tol=loss_static_kwargs.get("optimizer_inner_tol", 1e-4),
            optimizer_inner_rtol=loss_static_kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol=loss_static_kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter=loss_static_kwargs.get("inner_optimizer_maxiter", 200),
            use_full_omega=loss_static_kwargs.get("use_full_omega", False),
            estimate_safe_log_coeffs_inner=loss_static_kwargs.get("estimate_safe_log_coeffs_inner", False),
            log_ode_coeff_extreme_upper_clip_inner=loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_inner", 15.0),
            log_ode_coeff_extreme_lower_clip_inner=loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_inner", -15.0),
            eta_for_log_scale_coeff_upper_clip=loss_static_kwargs.get("eta_for_log_scale_coeff_upper_clip", 10.0),
            eta_for_log_scale_coeff_lower_clip=loss_static_kwargs.get("eta_for_log_scale_coeff_lower_clip", -10.0),
            subject_idx=loss_static_kwargs.get("subject_idx"),
            use_jax_debug_print=False,
            subject_for_log_idx=None,
            use_additive_sigma=loss_static_kwargs.get("use_additive_sigma", True),
            use_proportional_sigma=loss_static_kwargs.get("use_proportional_sigma", False),
            dose_mass_batch=loss_static_kwargs.get("dose_mass"),
            subject_ode_active_status_batch=loss_static_kwargs.get("subject_ode_active_status"),
            reuse_omega_inversion=loss_static_kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx=loss_static_kwargs.get("next_occ_teval_idx"),
            subject_occ_active_status_per_ode=loss_static_kwargs.get("subject_occ_active_status_per_ode"),
            obs_error_group_idx_add_arr=loss_static_kwargs.get("obs_error_group_idx_add_arr"),
            obs_error_group_idx_prop_arr=loss_static_kwargs.get("obs_error_group_idx_prop_arr"),
            n_error_groups_add=loss_static_kwargs.get("n_error_groups_add"),
            n_error_groups_prop=loss_static_kwargs.get("n_error_groups_prop"),
            sigma_add_ode_slices=loss_static_kwargs.get("sigma_add_ode_slices"),
            sigma_prop_ode_slices=loss_static_kwargs.get("sigma_prop_ode_slices"),
            propagate_sigma2_arr=loss_static_kwargs.get("propagate_sigma2_arr"),
            dR_df_arr=loss_static_kwargs.get("dR_df_arr"),
            dR_dsigma2_add_arr=loss_static_kwargs.get("dR_dsigma2_add_arr"),
            dR_dsigma_prop_arr=loss_static_kwargs.get("dR_dsigma_prop_arr"),
            publication_mode=loss_static_kwargs.get("publication_mode", False),
            d2R_df2_arr=loss_static_kwargs.get("d2R_df2_arr"),
            d2R_df_dsigma2_add_arr=loss_static_kwargs.get("d2R_df_dsigma2_add_arr"),
            d2R_df_dsigma_prop_arr=loss_static_kwargs.get("d2R_df_dsigma_prop_arr"),
        )
        b_i_arr = jax.lax.stop_gradient(est_res[0])
    else:
        b_i_arr = jax.lax.stop_gradient(jnp.asarray(b_i, dtype=jnp.float64))

    # 2. Compute subject_coeff_w_fe
    theta = dyn["theta"]
    theta_data = loss_static_kwargs.get("theta_data")
    n_subjects = b_i_arr.shape[0]
    n_coeffs = dyn["pop_coeff"].shape[0]
    n_ode = loss_static_kwargs["n_ode"]
    if theta.shape[0] == 0 or theta_data is None:
        data_contrib = jnp.zeros((n_subjects, n_ode, n_coeffs), dtype=dyn["pop_coeff"].dtype)
    else:
        data_contrib = theta @ theta_data
    subj_coeff_unsafe = data_contrib + dyn["pop_coeff"]
    clip_lo_outer = loss_static_kwargs.get("log_ode_coeff_extreme_lower_clip_outer", -15.0)
    clip_hi_outer = loss_static_kwargs.get("log_ode_coeff_extreme_upper_clip_outer", 15.0)
    subj_coeff_safe = jnp.clip(subj_coeff_unsafe, clip_lo_outer, clip_hi_outer)

    # 3. Retrieve or compute omega2_inv
    if omega2_inv is None:
        omega2_inv = loss_static_kwargs.get("omega2_inv")
    if omega2_inv is None:
        om2 = dyn["omega2"]
        if om2.shape[0] > 0:
            omega2_inv = _raw_cho_inv_or_safe(om2, eps_eig=eps_eig)
        else:
            omega2_inv = jnp.zeros((0, 0), dtype=opt_params_arr.dtype)

    # 4. Method-based Jet Extraction & Hessian Assembly
    if resolved_method == "analytic_3rd":
        jet_batch = extract_3rdorder_sensitivity_jet_batch(
            b_i=b_i_arr,
            subject_coeff_w_fe=subj_coeff_safe,
            loss_static_kwargs=loss_static_kwargs,
        )
        subject_bundle = compute_focei_outer_hessian_from_jet_batch(
            opt_params=opt_params_arr,
            b_i_batch=b_i_arr,
            jet_batch=jet_batch,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
            return_jax_scalars=return_jax_scalars,
        )
    elif resolved_method == "hybrid_ode_fd":
        jet_batch = extract_anchored_fd_3rdorder_sensitivity_jet_batch(
            b_i=b_i_arr,
            subject_coeff_w_fe=subj_coeff_safe,
            loss_static_kwargs=loss_static_kwargs,
            fd_eps=fd_eps,
            fd_param_scale=fd_param_scale,
            scale_fd_step=scale_fd_step,
        )
        subject_bundle = compute_focei_outer_hessian_from_jet_batch(
            opt_params=opt_params_arr,
            b_i_batch=b_i_arr,
            jet_batch=jet_batch,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
            return_jax_scalars=return_jax_scalars,
        )
    elif resolved_method == "hybrid_tangent_fd":
        subject_bundle = compute_focei_outer_hessian_hybrid_tangent_fd_batch(
            opt_params=opt_params_arr,
            b_i_batch=b_i_arr,
            subj_coeff_safe=subj_coeff_safe,
            unpacker_static_kwargs=unpacker_static_kwargs,
            loss_static_kwargs=loss_static_kwargs,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            fd_eps=fd_eps,
            scale_fd_step=scale_fd_step,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv,
            omega_inv_mode=omega_inv_mode,
            return_jax_scalars=return_jax_scalars,
        )
    else:
        raise ValueError(f"Unknown outer Hessian method: '{resolved_method}'")

    # 4. Regularization penalty
    grad_reg_beta = jax.grad(_eval_regularization_penalty_beta, argnums=0)(
        opt_params_arr, unpacker_static_kwargs, loss_static_kwargs
    )
    H_reg_beta = jax.hessian(_eval_regularization_penalty_beta, argnums=0)(
        opt_params_arr, unpacker_static_kwargs, loss_static_kwargs
    )
    H_reg_beta = 0.5 * (H_reg_beta + H_reg_beta.T)

    # 5. Sum across subjects
    T_l_beta = jnp.sum(subject_bundle["T_l_i_beta"], axis=0)
    T_pi_beta = jnp.sum(subject_bundle["T_pi_i_beta"], axis=0)
    T_pi_1st_mode_beta = jnp.sum(subject_bundle["T_pi_1st_mode_i_beta"], axis=0)
    T_pi_2nd_mode_beta = jnp.sum(subject_bundle["T_pi_2nd_mode_i_beta"], axis=0)
    H_unreg_beta = T_l_beta + T_pi_beta
    H_unreg_beta = 0.5 * (H_unreg_beta + H_unreg_beta.T)

    if include_regularization:
        H_beta = H_unreg_beta + H_reg_beta
    else:
        H_beta = H_unreg_beta

    R_matrix = 0.5 * H_unreg_beta

    # Scaling factor for log-scale Hessian: H_log = (1 / s_scale^2) * H_beta
    scaling_factor = unpacker_static_kwargs.get("scaling_factor", 1.0)
    if scaling_factor is None or scaling_factor == 0.0:
        scaling_factor = 1.0
    H_log = (1.0 / (scaling_factor ** 2)) * H_beta

    grad_unreg_beta = jnp.sum(subject_bundle["grad_i_beta"], axis=0)
    if include_regularization:
        grad_beta = grad_unreg_beta + grad_reg_beta
    else:
        grad_beta = grad_unreg_beta

    out: Dict[str, Any] = {
        "H_beta": H_beta,
        "H_unreg_beta": H_unreg_beta,
        "H_reg_beta": H_reg_beta,
        "H_log": H_log,
        "R_matrix": R_matrix,
        "T_l_beta": T_l_beta,
        "T_pi_beta": T_pi_beta,
        "T_pi_1st_mode_beta": T_pi_1st_mode_beta,
        "T_pi_2nd_mode_beta": T_pi_2nd_mode_beta,
        "T_l_i_beta": subject_bundle["T_l_i_beta"],
        "T_pi_i_beta": subject_bundle["T_pi_i_beta"],
        "T_pi_1st_mode_i_beta": subject_bundle["T_pi_1st_mode_i_beta"],
        "T_pi_2nd_mode_i_beta": subject_bundle["T_pi_2nd_mode_i_beta"],
        "H_i_beta": subject_bundle["H_i_beta"],
        "U_i_beta": subject_bundle["U_i_beta"],
        "v_i": subject_bundle["v_i"],
        "H_true_i": subject_bundle["H_true_i"],
        "H_GN_i": subject_bundle["H_GN_i"],
        "C_i": subject_bundle["C_i"],
        "grad_beta": grad_beta,
        "grad_unreg_beta": grad_unreg_beta,
        "grad_reg_beta": grad_reg_beta,
        "grad_i_beta": subject_bundle["grad_i_beta"],
        "b_i": b_i_arr,
        "omega2_inv": omega2_inv,
        "subject_finite_mask": subject_bundle["subject_finite_mask"],
        "n_nonfinite_subjects": subject_bundle["n_nonfinite_subjects"],
        "n_indefinite_inner_subjects": subject_bundle["n_indefinite_inner_subjects"],
        "min_eig_H_true_i": subject_bundle["min_eig_H_true_i"],
        "max_inner_grad_inf_norm": subject_bundle["max_inner_grad_inf_norm"],
        "clamped_dir_count": subject_bundle.get(
            "clamped_dir_count",
            jnp.asarray(0, dtype=jnp.int32) if return_jax_scalars else 0,
        ),
    }
    if not return_jax_scalars:
        out["omega_inv_mode"] = omega_inv_mode
        out["hessian_method"] = resolved_method
        out["n_tilde_p"] = max_n_tilde_p
    return out


def create_jitted_analytic_outer_hessian(
    *,
    unpacker_static_kwargs: UnpackerStaticKwargs,
    loss_static_kwargs: LossStaticKwargs,
    estimate_b_i: bool = False,
    include_regularization: bool = True,
    use_gn_ift_in_hessian: bool = False,
    include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
    hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "analytic_3rd",
    fd_param_scale: Literal["log", "true"] = "log",
    scale_fd_step: bool = True,
    eps_eig: float = 1e-6,
    jitter: float = 1e-6,
    omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
) -> Callable[
    [
        Float[Array, "n_opt_params"],
        Optional[Float[Array, "n_subjects n_etas"]],
        Optional[Float[Array, "n_etas n_etas"]],
        Float[Array, ""],
    ],
    Dict[str, Any],
]:
    """Build a fused ``jax.jit`` outer-Hessian executable for a fixed static configuration.

    Hoists inner EBE estimation, sensitivity-jet extraction, per-subject Hessian assembly,
    and regularization Hessian evaluation into a single XLA compilation, keeping ``fd_eps``
    as a traced ``float64`` scalar so step-size sweeps reuse the compiled executable with
    zero retracing.
    """
    resolved_method, max_n_tilde_p = resolve_outer_hessian_method(
        hessian_method=hessian_method,
        loss_static_kwargs=loss_static_kwargs,
    )
    unpacker_snap = dict(unpacker_static_kwargs)
    loss_snap = dict(loss_static_kwargs)

    @jax.jit
    def _jitted_core(
        opt_params_arr: Float[Array, "n_opt_params"],
        b_i_in: Optional[Float[Array, "n_subjects n_etas"]],
        omega2_inv_in: Optional[Float[Array, "n_etas n_etas"]],
        fd_eps_arr: Float[Array, ""],
    ) -> Dict[str, Any]:
        return compute_analytic_outer_hessian(
            opt_params=opt_params_arr,
            unpacker_static_kwargs=unpacker_snap,
            loss_static_kwargs=loss_snap,
            b_i=b_i_in,
            estimate_b_i=estimate_b_i,
            include_regularization=include_regularization,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_inner_grad_residual=include_inner_grad_residual,
            hessian_method=resolved_method,
            fd_eps=fd_eps_arr,
            fd_param_scale=fd_param_scale,
            scale_fd_step=scale_fd_step,
            eps_eig=eps_eig,
            jitter=jitter,
            omega2_inv=omega2_inv_in,
            omega_inv_mode=omega_inv_mode,
            return_jax_scalars=True,
        )

    def _run(
        opt_params_arr: Float[Array, "n_opt_params"],
        b_i_in: Optional[Float[Array, "n_subjects n_etas"]],
        omega2_inv_in: Optional[Float[Array, "n_etas n_etas"]],
        fd_eps_arr: Float[Array, ""],
    ) -> Dict[str, Any]:
        raw = _jitted_core(opt_params_arr, b_i_in, omega2_inv_in, fd_eps_arr)
        bundle = dict(raw)
        bundle["omega_inv_mode"] = omega_inv_mode
        bundle["hessian_method"] = resolved_method
        bundle["n_tilde_p"] = max_n_tilde_p
        bundle["n_nonfinite_subjects"] = int(raw["n_nonfinite_subjects"])
        bundle["n_indefinite_inner_subjects"] = int(raw["n_indefinite_inner_subjects"])
        bundle["min_eig_H_true_i"] = float(raw["min_eig_H_true_i"])
        bundle["max_inner_grad_inf_norm"] = float(raw["max_inner_grad_inf_norm"])
        bundle["clamped_dir_count"] = int(raw["clamped_dir_count"])
        return bundle

    _run._jitted_core = _jitted_core  # type: ignore[attr-defined]
    return _run


compute_outer_hessian_jax = compute_analytic_outer_hessian


def estimate_GN_H_FOCEi_outer_i(
    J_i: Float[Array, "n_timepoints n_etas"],
    pred_masked_y_i: Float[Array, "n_timepoints"],
    sigma2_add: Float[Array, ""],
    sigma_prop: Float[Array, ""],
    use_unsafe_curvature_grad: bool,
    propagate_sigma2: Callable = propagate_sigma2_combined,
    dR_df_fn: Callable = dR_df_combined,
) -> Float[Array, "n_etas n_etas"]:
    r"""Estimate the individual Gauss-Newton Hessian with FOCE-I interaction term for subject $i$.

    Computes the Gauss-Newton approximation to the Hessian of the conditional likelihood:
    $$H_i \approx 2 J_i^T \Sigma_i^{-1} J_i + C_{\eta\eta, i}^T C_{\eta\eta, i}$$
    where $J_i = \frac{\partial \hat{y}_i}{\partial b_i}$ is the sensitivity Jacobian, and
    the second term accounts for the dependence of the proportional residual variance on $b_i$:
    $$C_{\eta\eta, i} = \frac{1}{\sigma_{i}^2} \frac{\partial \sigma_i^2}{\partial \hat{y}_i} J_i$$

    Args:
        J_i: Sensitivity Jacobian matrix $\frac{\partial \hat{y}_i}{\partial b_i}$.
        pred_masked_y_i: Model-predicted values $\hat{y}_i$ for observed timepoints.
        sigma2_add: Additive residual variance $\sigma_{\text{add}}^2$.
        sigma_prop: Proportional residual error standard deviation $\sigma_{\text{prop}}$.
        use_unsafe_curvature_grad: If False, applies `jax.lax.stop_gradient` to $J_i$ so the
            curvature term does not contribute higher-order derivatives to the outer optimizer.
        propagate_sigma2: Error model callable computing residual variance $R(\hat{y}, \sigma)$.
        dR_df_fn: Analytical derivative $\frac{\partial R}{\partial \hat{y}}$ callable.

    Returns:
        Gauss-Newton Hessian matrix of shape `(n_etas, n_etas)`.
    """
    if use_unsafe_curvature_grad:
        J_i_stopped = J_i
    else:
        J_i_stopped = jax.lax.stop_gradient(J_i)
    # Total combined error variance using error model closure
    sigma2_combined = propagate_sigma2(pred_masked_y_i, sigma2_add, sigma_prop)
    use_sigma2_full = False
    if use_sigma2_full:
        L_sigma2_combined, _ = jax.scipy.linalg.cho_factor(sigma2_combined, lower=True)
        identity = jnp.eye(sigma2_combined.shape[0], dtype=sigma2_combined.dtype)
        inv_sigma2_combined = jax.scipy.linalg.cho_solve((L_sigma2_combined, True), identity)
    else:
        inv_sigma2_combined = jnp.diag(1.0 / sigma2_combined)

    H_data = 2 * (J_i_stopped.T @ inv_sigma2_combined @ J_i_stopped)
    dR_df = dR_df_fn(pred_masked_y_i, sigma2_add, sigma_prop)
    dR_deta = dR_df[:, None] * J_i_stopped
    if use_sigma2_full:
        c_eta_eta = inv_sigma2_combined @ dR_deta
    else:
        c_eta_eta = dR_deta / sigma2_combined[:, None]
    H_extra = c_eta_eta.T @ c_eta_eta

    H = H_data + H_extra
    return H


def estimate_GN_H_FOCEi_outer(
    J: Float[Array, "n_subjects n_timepoints n_etas"],
    sigma2_add: Float[Array, ""],
    sigma_prop: Float[Array, ""],
    pred_y_masked: Float[Array, "n_subjects n_timepoints"],
    use_unsafe_curvature_grad: bool,
    propagate_sigma2: Callable = propagate_sigma2_combined,
    dR_df_fn: Callable = dR_df_combined,
    **kwargs: Any,
) -> Float[Array, "n_subjects n_etas n_etas"]:
    r"""Batched Gauss-Newton Hessian estimation with interaction term across all subjects.

    Vectorizes [`estimate_GN_H_FOCEi_outer_i`](#) over the subject dimension using `jax.vmap`.

    Args:
        J: Batched sensitivity Jacobians across subjects.
        sigma2_add: Additive residual variance.
        sigma_prop: Proportional residual error standard deviation.
        pred_y_masked: Batched masked model predictions.
        use_unsafe_curvature_grad: Whether to allow outer gradient flow through Jacobians.
        propagate_sigma2: Error model callable computing residual variance $R(\hat{y}, \sigma)$.
        dR_df_fn: Analytical derivative $\frac{\partial R}{\partial \hat{y}}$ callable.
        **kwargs: Unused keyword arguments.

    Returns:
        Batched Hessian matrices of shape `(n_subjects, n_etas, n_etas)`.
    """
    est_fun = partial(
        estimate_GN_H_FOCEi_outer_i,
        use_unsafe_curvature_grad=use_unsafe_curvature_grad,
        propagate_sigma2=propagate_sigma2,
        dR_df_fn=dR_df_fn,
    )
    in_axes_s2 = 0 if getattr(sigma2_add, "ndim", 0) >= 2 else None
    in_axes_sp = 0 if getattr(sigma_prop, "ndim", 0) >= 2 else None
    vmapped_estimator = jax.vmap(est_fun, in_axes=(0, 0, in_axes_s2, in_axes_sp))

    H = vmapped_estimator(J, pred_y_masked, sigma2_add, sigma_prop)
    return H


def estimate_GN_H_FOCE_outer_i(
    J_i: Float[Array, "n_timepoints n_etas"],
    pred_masked_y_i: Float[Array, "n_timepoints"],
    sigma2_add: Float[Array, ""],
    sigma_prop: Float[Array, ""],
    use_unsafe_curvature_grad: bool,
    propagate_sigma2: Callable = propagate_sigma2_combined,
) -> Float[Array, "n_etas n_etas"]:
    r"""Estimate the individual Gauss-Newton Hessian without interaction term for subject $i$.

    Computes standard FOCE Gauss-Newton curvature:
    $$H_i \approx 2 J_i^T \Sigma_i^{-1} J_i$$
    omitting the derivative of variance $\frac{\partial \Sigma_i}{\partial b_i}$.

    Args:
        J_i: Sensitivity Jacobian $\frac{\partial \hat{y}_i}{\partial b_i}$.
        pred_masked_y_i: Model-predicted values $\hat{y}_i$.
        sigma2_add: Additive residual variance.
        sigma_prop: Proportional residual error standard deviation.
        use_unsafe_curvature_grad: Whether to allow outer gradient propagation through $J_i$.
        propagate_sigma2: Error model callable computing residual variance $R(\hat{y}, \sigma)$.

    Returns:
        Gauss-Newton Hessian matrix of shape `(n_etas, n_etas)`.
    """
    if use_unsafe_curvature_grad:
        J_i_stopped = J_i
    else:
        J_i_stopped = jax.lax.stop_gradient(J_i)
    sigma2_combined = propagate_sigma2(pred_masked_y_i, sigma2_add, sigma_prop)

    use_sigma2_full = False
    if use_sigma2_full:
        L_sigma2_combined, _ = jax.scipy.linalg.cho_factor(sigma2_combined, lower=True)
        identity = jnp.eye(sigma2_combined.shape[0], dtype=sigma2_combined.dtype)
        inv_sigma2_combined = jax.scipy.linalg.cho_solve((L_sigma2_combined, True), identity)
    else:
        inv_sigma2_combined = jnp.diag(1.0 / sigma2_combined)

    H_data = 2 * (J_i_stopped.T @ inv_sigma2_combined @ J_i_stopped)
    H = H_data
    return H


def estimate_GN_H_FOCE_outer(
    J: Float[Array, "n_subjects n_timepoints n_etas"],
    sigma2_add: Float[Array, ""],
    sigma_prop: Float[Array, ""],
    pred_y_masked: Float[Array, "n_subjects n_timepoints"],
    use_unsafe_curvature_grad: bool,
    propagate_sigma2: Callable = propagate_sigma2_combined,
    **kwargs: Any,
) -> Float[Array, "n_subjects n_etas n_etas"]:
    r"""Batched Gauss-Newton Hessian estimation without interaction term across all subjects.

    Vectorizes [`estimate_GN_H_FOCE_outer_i`](#) across subjects using `jax.vmap`.

    Args:
        J: Batched sensitivity Jacobians across subjects.
        sigma2_add: Additive residual variance.
        sigma_prop: Proportional residual error standard deviation.
        pred_y_masked: Batched masked model predictions.
        use_unsafe_curvature_grad: Whether to allow outer gradient propagation through $J_i$.
        propagate_sigma2: Error model callable computing residual variance $R(\hat{y}, \sigma)$.
        **kwargs: Unused keyword arguments.

    Returns:
        Batched Hessian matrices of shape `(n_subjects, n_etas, n_etas)`.
    """
    est_fun = partial(
        estimate_GN_H_FOCE_outer_i,
        use_unsafe_curvature_grad=use_unsafe_curvature_grad,
        propagate_sigma2=propagate_sigma2,
    )
    in_axes_s2 = 0 if getattr(sigma2_add, "ndim", 0) >= 2 else None
    in_axes_sp = 0 if getattr(sigma_prop, "ndim", 0) >= 2 else None
    vmapped_estimator = jax.vmap(est_fun, in_axes=(0, 0, in_axes_s2, in_axes_sp))

    H = vmapped_estimator(J, pred_y_masked, sigma2_add, sigma_prop)
    return H


def estimate_GN_H_passthrough(
    H: Float[Array, "..."],
    **kwargs: Any,
) -> Float[Array, "..."]:
    r"""Passthrough function returning the input Hessian without modification.

    Args:
        H: Input Hessian matrix or tensor.
        **kwargs: Ignored keyword arguments.

    Returns:
        Unmodified `H` tensor.
    """
    return H


def estimate_log_det_h_passthrough(
    all_hessians: Float[Array, "..."],
    n_subjects: int,
    **kwargs: Any,
) -> Tuple[Float[Array, ""], Float[Array, "n_subjects"]]:
    r"""Passthrough function returning zero log-determinant curvature penalties.

    Used when curvature penalties are disabled (e.g., standard FO estimation).

    Args:
        all_hessians: Ignored batched Hessian tensor.
        n_subjects: Number of subjects in the dataset.
        **kwargs: Ignored keyword arguments.

    Returns:
        Tuple of `(0.0, zeros(n_subjects))` representing zero overall and per-subject penalties.
    """
    log_det_h_placeholder = 0.0
    log_det_h_i_placeholder = jnp.zeros(n_subjects)
    return log_det_h_placeholder, log_det_h_i_placeholder


def estimate_b_i_foce_passthrough(
    initial_b_i_batch: Float[Array, "n_subjects n_etas"],
    **kwargs: Any,
) -> Tuple[Float[Array, "n_subjects n_etas"], float, float, bool, Any, Any, Any, Any, Any, Any]:
    r"""Passthrough function returning input initial random effects without inner optimization.

    Args:
        initial_b_i_batch: Initial random effects matrix of shape `(n_subjects, n_etas)`.
        **kwargs: Ignored keyword arguments.

    Returns:
        Tuple of `(initial_b_i_batch, 0.0, 0.0, False, None, None, None, None, None, None)` with placeholder zero Hessian and loss.
    """
    hessian_placeholder = 0.0
    inner_loss_placeholder = 0.0
    inner_steps_placeholder = jnp.zeros((initial_b_i_batch.shape[0],), dtype=jnp.int32)
    return initial_b_i_batch, hessian_placeholder, inner_loss_placeholder, False, None, None, None, None, None, None, inner_steps_placeholder


def estimate_b_i_fo_passthrough(
    b_i: Float[Array, "n_subjects n_etas"],
    **kwargs: Any,
) -> Float[Array, "n_subjects n_etas"]:
    r"""Passthrough function returning input random effects without post-hoc estimation.

    Args:
        b_i: Input random effects array.
        **kwargs: Ignored keyword arguments.

    Returns:
        Unmodified `b_i` array.
    """
    return b_i



class FOCE_Laplace_approx_neg2ll_loss_jax_iftINNER():
    r"""Legacy First-Order Conditional Estimation (FOCE) loss specification without interaction.

    Raises `NotImplementedError` when instantiated to direct users to modern multi-ODE
    loss classes [`FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER`](#) or
    [`FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE`](#).

    Attributes:
        summary_name: Objective metric identifier string (`"neg2_loglikelihood"`).
    """
    summary_name = "neg2_loglikelihood"
    def __init__(self, bypass_notimplemented: bool = False):
        r"""Initialize the legacy FOCE loss wrapper.

        Args:
            bypass_notimplemented: If True, bypasses the `NotImplementedError` exception.
        """
        if bypass_notimplemented:
            self.loss_val_idx = 0
            self.grad_val_idx = 0
            self.grad_is_fdx = False
        else:
            raise NotImplementedError(
                f"{self.__class__.__name__} requires updates to align with the multi-ODE and safe/unsafe curvature gradient paradigm used in the FOCEi objectives. "
                "Use `FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER` or `FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE` instead."
            )
    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        r"""Return the standard JAX automatic differentiation gradient estimators."""
        return jax.grad, jax.value_and_grad
    @staticmethod
    def loss_fn(
    pop_coeff,
    sigma2_add,
    sigma_prop,
    omega2,
    theta,
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,

    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,

    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,

    use_additive_sigma,
    use_proportional_sigma,

    optimizer_inner_tol = None,
    inner_optimizer_maxiter = None,
    **kwargs,
    ):

        print("Compiling `FOCE_approx_neg2ll_loss_jax`")

        estimate_b_i_vmapped_ift_FOCE = partial(estimate_b_i_vmapped_foce_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCE,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough,
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCE_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe,
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,

            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,

            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,

            use_unsafe_curvature_grad=False,
            reuse_inner_sensitivities=kwargs.get("reuse_inner_sensitivities", True),
            reuse_omega_inversion=kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx=kwargs.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode=kwargs.get("subject_occ_active_status_per_ode", None),
            obs_error_group_idx_add_arr=kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr=kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add=kwargs.get("n_error_groups_add", None),
            n_error_groups_prop=kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices=kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices=kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr=kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr=kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr=kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr=kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode=kwargs.get("publication_mode", False),
            d2R_df2_arr=kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr=kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr=kwargs.get("d2R_df_dsigma_prop_arr", None),
            pop_coeff_w_iov_bi_idx=kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ=kwargs.get("n_occ", 1),
            lambda_vec=kwargs.get("lambda_vec", None),
        )

        return loss

class FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER():
    r"""First-Order Conditional Estimation with Interaction (FOCE-I) loss via Implicit Function Theorem (IFT).

    Primary production objective function for population non-linear mixed-effects (NLME) modeling in NiceODE
    (publicly aliased as `FOCEiLoss`). Computes the marginal negative 2 log-likelihood (-2LL) using the
    Laplace approximation with full interaction terms between random effects and residual error variance.

    Inner optimization (Empirical Bayes Estimation of subject random effects $b_i$) is performed via Optimistix,
    and gradients with respect to outer population parameters are propagated analytically using the Implicit
    Function Theorem (IFT), avoiding unrolling loops through the ODE solver iterations. Outer sensitivity
    Jacobians in the curvature penalty are guarded with `jax.lax.stop_gradient` (`use_unsafe_curvature_grad=False`).

    Attributes:
        summary_name: Objective identifier name string (`"neg2_loglikelihood"`).
        loss_val_idx: Return bundle index for the scalar loss value (0).
        grad_val_idx: Return bundle index for the parameter gradient (0).
        grad_is_fdx: Flag indicating whether gradient is estimated by finite differences (False).
    """
    summary_name = "neg2_loglikelihood"

    def __init__(self, bypass_notimplemented: bool = False):
        r"""Initialize the FOCE-I Laplace approximation objective wrapper.

        Args:
            bypass_notimplemented: Flag preserved for interface uniformity across loss classes.
        """
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        r"""Return the standard JAX automatic differentiation gradient estimators."""
        return jax.grad, jax.value_and_grad
    @staticmethod
    def loss_fn(
    pop_coeff,
    sigma2_add,
    sigma_prop,
    omega2,
    theta,
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,

    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,

    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,

    use_additive_sigma,
    use_proportional_sigma,

    dose_mass,

    n_ode,
    subject_ode_active_status,

    objective_regularization_func,
    ode_coeffs_idx_map,

    estimate_b_i_bool,
    incoming_b_i,

    pop_coeff_unpack_map = None,
    omega_unpack_map = None,
    sigma_add_unpack_map = None,
    sigma_prop_unpack_map = None,
    theta_unpack_map = None,

    optimizer_inner_tol = None,
    inner_optimizer_maxiter = None,
    **kwargs,
    ):

        print("Compiling `FOCE_approx_neg2ll_loss_jax`")

        estimate_b_i_vmapped_ift_FOCEi = partial(estimate_b_i_vmapped_focei_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough,
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe,
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,


            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,

            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,

            dose_mass = dose_mass,

            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,

            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            pop_coeff_unpack_map = pop_coeff_unpack_map,

            estimate_b_i_bool=estimate_b_i_bool,
            incoming_b_i=incoming_b_i,

            omega_unpack_map = omega_unpack_map,
            sigma_add_unpack_map = sigma_add_unpack_map,
            sigma_prop_unpack_map = sigma_prop_unpack_map,
            theta_unpack_map = theta_unpack_map,

            use_unsafe_curvature_grad=False,
            reuse_inner_sensitivities=kwargs.get("reuse_inner_sensitivities", True),
            reuse_omega_inversion=kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx=kwargs.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode=kwargs.get("subject_occ_active_status_per_ode", None),
            obs_error_group_idx_add_arr=kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr=kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add=kwargs.get("n_error_groups_add", None),
            n_error_groups_prop=kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices=kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices=kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr=kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr=kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr=kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr=kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode=kwargs.get("publication_mode", False),
            d2R_df2_arr=kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr=kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr=kwargs.get("d2R_df_dsigma_prop_arr", None),
            pop_coeff_w_iov_bi_idx=kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ=kwargs.get("n_occ", 1),
            lambda_vec=kwargs.get("lambda_vec", None),
        )

        return loss

class FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE():
    r"""FOCE-I loss allowing outer gradient flow through sensitivity Jacobians (`use_unsafe_curvature_grad=True`).

    Identical to [`FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER`](#) but enables full autodiff gradient flow
    through the outer sensitivity Jacobians $J_i = \frac{\partial \hat{y}_i}{\partial b_i}$ during curvature
    penalty computation without `stop_gradient`. Used for experimental comparison of higher-order curvature terms.

    Attributes:
        summary_name: Objective identifier name string (`"neg2_loglikelihood"`).
        loss_val_idx: Return bundle index for the scalar loss value (0).
        grad_val_idx: Return bundle index for the parameter gradient (0).
        grad_is_fdx: Flag indicating whether gradient is estimated by finite differences (False).
    """
    summary_name = "neg2_loglikelihood"

    def __init__(self, bypass_notimplemented: bool = False):
        r"""Initialize the unsafe FOCE-I Laplace approximation objective wrapper."""
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        r"""Return the standard JAX automatic differentiation gradient estimators."""
        return jax.grad, jax.value_and_grad
    @staticmethod
    def loss_fn(
    pop_coeff,
    sigma2_add,
    sigma_prop,
    omega2,
    theta,
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,

    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,

    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,

    use_additive_sigma,
    use_proportional_sigma,

    dose_mass,

    n_ode,
    subject_ode_active_status,

    objective_regularization_func,
    ode_coeffs_idx_map,

    estimate_b_i_bool,
    incoming_b_i,

    pop_coeff_unpack_map = None,
    omega_unpack_map = None,
    sigma_add_unpack_map = None,
    sigma_prop_unpack_map = None,
    theta_unpack_map = None,

    optimizer_inner_tol = None,
    inner_optimizer_maxiter = None,
    **kwargs,
    ):

        print("Compiling `FOCE_approx_neg2ll_loss_jax`")

        estimate_b_i_vmapped_ift_FOCEi = partial(estimate_b_i_vmapped_focei_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough,
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe,
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,


            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,

            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,

            dose_mass = dose_mass,

            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,

            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            pop_coeff_unpack_map = pop_coeff_unpack_map,

            estimate_b_i_bool=estimate_b_i_bool,
            incoming_b_i=incoming_b_i,

            omega_unpack_map = omega_unpack_map,
            sigma_add_unpack_map = sigma_add_unpack_map,
            sigma_prop_unpack_map = sigma_prop_unpack_map,
            theta_unpack_map = theta_unpack_map,

            use_unsafe_curvature_grad=True,
            reuse_inner_sensitivities=False,
            reuse_omega_inversion=kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx=kwargs.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode=kwargs.get("subject_occ_active_status_per_ode", None),
            obs_error_group_idx_add_arr=kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr=kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add=kwargs.get("n_error_groups_add", None),
            n_error_groups_prop=kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices=kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices=kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr=kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr=kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr=kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr=kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode=kwargs.get("publication_mode", False),
            d2R_df2_arr=kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr=kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr=kwargs.get("d2R_df_dsigma_prop_arr", None),
            pop_coeff_w_iov_bi_idx=kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ=kwargs.get("n_occ", 1),
            lambda_vec=kwargs.get("lambda_vec", None),
        )

        return loss


class FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT():
    r"""Exact FOCE-I loss via 2nd-order forward augmented dynamics and Jacobi's theorem custom VJP.

    Evaluates exact marginal negative 2 log-likelihood (-2LL) gradients using:
    - 2nd-order forward sensitivity ODE system evaluating (y, S, Q)
    - Jacobi's theorem custom VJP for the Laplace curvature penalty ln|1/2 H_GN + Omega^-1|
    - True observed Hessian H_true and cross-Hessian in the IFT backward pass with spectral floor regularization.

    Attributes:
        summary_name: Objective identifier name string (`"neg2_loglikelihood"`).
        loss_val_idx: Return bundle index for the scalar loss value (0).
        grad_val_idx: Return bundle index for the parameter gradient (0).
        grad_is_fdx: Flag indicating whether gradient is estimated by finite differences (False).
        is_exact: Flag indicating exact FOCE-I mode (True).
    """
    summary_name = "neg2_loglikelihood"
    is_exact = True

    def __init__(self, bypass_notimplemented: bool = False):
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        self.is_exact = True

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        return jax.grad, jax.value_and_grad

    @staticmethod
    def loss_fn(
        pop_coeff,
        sigma2_add,
        sigma_prop,
        omega2,
        theta,
        theta_data,
        padded_y,
        unpadded_y_len,
        time_mask_y,
        time_mask_J,
        compiled_augdyn_ivp_solver_arr,
        compiled_augdyn_ivp_solver_novmap_arr,
        compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
        compiled_ivp_solver_arr,
        compiled_ivp_solver_novmap_arr,
        ode_t0_vals,
        pop_coeff_for_J_idx,
        use_surrogate_neg2ll,
        raw_incoming_optimizer_vals,
        use_full_omega,
        log_ode_coeff_extreme_upper_clip_outer,
        log_ode_coeff_extreme_lower_clip_outer,
        log_ode_coeff_extreme_upper_clip_inner,
        log_ode_coeff_extreme_lower_clip_inner,
        eta_for_log_scale_coeff_upper_clip,
        eta_for_log_scale_coeff_lower_clip,
        subject_idx,
        use_jax_debug_print,
        subject_for_log_idx,
        use_additive_sigma,
        use_proportional_sigma,
        dose_mass,
        n_ode,
        subject_ode_active_status,
        objective_regularization_func,
        ode_coeffs_idx_map,
        estimate_b_i_bool,
        incoming_b_i,
        pop_coeff_unpack_map = None,
        omega_unpack_map = None,
        sigma_add_unpack_map = None,
        sigma_prop_unpack_map = None,
        theta_unpack_map = None,
        optimizer_inner_tol = None,
        inner_optimizer_maxiter = None,
        **kwargs,
    ):
        print("Compiling `FOCEi_approx_neg2ll_loss_jax_iftINNER_EXACT`")
        estimate_b_i_vmapped_ift_FOCEi = partial(
            estimate_b_i_vmapped_focei_ift,
            interaction_term_objective = interaction_term_objective_passthrough,
        )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough,
            jittable_estimate_curvature_penalty = estimate_foce_curvature_penalty_chol,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner = ensure_log_coeffs_are_safe,
            estimate_safe_log_coeffs_outer = ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega = use_full_omega,
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,
            dose_mass = dose_mass,
            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,
            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            pop_coeff_unpack_map = pop_coeff_unpack_map,
            estimate_b_i_bool = estimate_b_i_bool,
            incoming_b_i = incoming_b_i,
            omega_unpack_map = omega_unpack_map,
            sigma_add_unpack_map = sigma_add_unpack_map,
            sigma_prop_unpack_map = sigma_prop_unpack_map,
            theta_unpack_map = theta_unpack_map,
            use_unsafe_curvature_grad = False,
            use_exact_focei = True,
            reuse_inner_sensitivities = kwargs.get("reuse_inner_sensitivities", True),
            reuse_omega_inversion = kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx = kwargs.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode = kwargs.get("subject_occ_active_status_per_ode", None),
            obs_error_group_idx_add_arr = kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr = kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add = kwargs.get("n_error_groups_add", None),
            n_error_groups_prop = kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices = kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices = kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr = kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr = kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr = kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr = kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode = kwargs.get("publication_mode", False),
            d2R_df2_arr = kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr = kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr = kwargs.get("d2R_df_dsigma_prop_arr", None),
            pop_coeff_w_iov_bi_idx = kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ = kwargs.get("n_occ", 1),
            lambda_vec = kwargs.get("lambda_vec", None),
            bound_mode = kwargs.get("bound_mode", "clip"),
            bound_tau = kwargs.get("bound_tau", 1.0),
            inner_newton_polish = kwargs.get("inner_newton_polish", False),
            inner_gn_max_steps = kwargs.get("inner_gn_max_steps", 8),
            inner_polish_steps = kwargs.get("inner_polish_steps", 2),
            inner_grad_tol = kwargs.get("inner_grad_tol", 1e-8),
            inner_step_tol = kwargs.get("inner_step_tol", 1e-8),
        )
        return loss


FOCEiExactLoss = FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT


class Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT():
    r"""True Laplace objective using exact 3rd-order augmented dynamics and IFT reverse-mode AD."""
    summary_name = "neg2_loglikelihood"

    def __init__(self, bypass_notimplemented: bool = False):
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        return jax.grad, jax.value_and_grad

    @staticmethod
    def loss_fn(
        pop_coeff,
        sigma2_add,
        sigma_prop,
        omega2,
        theta,
        theta_data,
        padded_y,
        unpadded_y_len,
        time_mask_y,
        time_mask_J,
        compiled_augdyn_ivp_solver_arr,
        compiled_augdyn_ivp_solver_novmap_arr,
        compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
        compiled_ivp_solver_arr,
        compiled_ivp_solver_novmap_arr,
        ode_t0_vals,
        pop_coeff_for_J_idx,
        use_surrogate_neg2ll,
        use_full_omega,
        raw_incoming_optimizer_vals,
        log_ode_coeff_extreme_upper_clip_outer,
        log_ode_coeff_extreme_lower_clip_outer,
        log_ode_coeff_extreme_upper_clip_inner,
        log_ode_coeff_extreme_lower_clip_inner,
        eta_for_log_scale_coeff_upper_clip,
        eta_for_log_scale_coeff_lower_clip,
        subject_idx,
        use_jax_debug_print,
        subject_for_log_idx,
        use_additive_sigma,
        use_proportional_sigma,
        dose_mass,
        n_ode,
        subject_ode_active_status,
        objective_regularization_func,
        ode_coeffs_idx_map,
        estimate_b_i_bool,
        incoming_b_i,
        pop_coeff_unpack_map = None,
        omega_unpack_map = None,
        sigma_add_unpack_map = None,
        sigma_prop_unpack_map = None,
        theta_unpack_map = None,
        optimizer_inner_tol = None,
        inner_optimizer_maxiter = None,
        **kwargs,
    ):
        print("Compiling `Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT`")
        compiled_3rdorder = kwargs.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr", None)
        estimate_b_i_vmapped_ift_FOCEi = partial(
            estimate_b_i_vmapped_focei_ift,
            interaction_term_objective = interaction_term_objective_passthrough,
            compiled_3rdorder_augdyn_ivp_solver = compiled_3rdorder,
        )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_3rdorder_augdyn_ivp_solver_novmap_arr = compiled_3rdorder,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough,
            jittable_estimate_curvature_penalty = estimate_foce_curvature_penalty_chol,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner = ensure_log_coeffs_are_safe,
            estimate_safe_log_coeffs_outer = ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega = use_full_omega,
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,
            dose_mass = dose_mass,
            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,
            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            pop_coeff_unpack_map = pop_coeff_unpack_map,
            estimate_b_i_bool = estimate_b_i_bool,
            incoming_b_i = incoming_b_i,
            omega_unpack_map = omega_unpack_map,
            sigma_add_unpack_map = sigma_add_unpack_map,
            sigma_prop_unpack_map = sigma_prop_unpack_map,
            theta_unpack_map = theta_unpack_map,
            use_unsafe_curvature_grad = False,
            use_exact_focei = True,
            true_laplace = True,
            reuse_inner_sensitivities = kwargs.get("reuse_inner_sensitivities", True),
            reuse_omega_inversion = kwargs.get("reuse_omega_inversion", True),
            next_occ_teval_idx = kwargs.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode = kwargs.get("subject_occ_active_status_per_ode", None),
            obs_error_group_idx_add_arr = kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr = kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add = kwargs.get("n_error_groups_add", None),
            n_error_groups_prop = kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices = kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices = kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr = kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr = kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr = kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr = kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode = kwargs.get("publication_mode", False),
            d2R_df2_arr = kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr = kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr = kwargs.get("d2R_df_dsigma_prop_arr", None),
            d3R_df3_arr = kwargs.get("d3R_df3_arr", None),
            d3R_df2_dsigma2_add_arr = kwargs.get("d3R_df2_dsigma2_add_arr", None),
            d3R_df2_dsigma_prop_arr = kwargs.get("d3R_df2_dsigma_prop_arr", None),
            d3R_df_dsigma_prop2_arr = kwargs.get("d3R_df_dsigma_prop2_arr", None),
            d2R_dsigma_prop2_arr = kwargs.get("d2R_dsigma_prop2_arr", None),
            pop_coeff_w_iov_bi_idx = kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ = kwargs.get("n_occ", 1),
            lambda_vec = kwargs.get("lambda_vec", None),
        )
        return loss


TrueLaplaceLoss = Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT


class FO_approx_neg2ll_loss_jax():
    r"""First-Order (FO) approximation loss specification.

    Computes the marginal -2LL by linearizing the model around random effects $b_i = 0$.
    Currently disabled with `NotImplementedError` pending multi-ODE adaptation; users should
    use [`FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER`](#).

    Attributes:
        summary_name: Objective identifier name string (`"neg2_loglikelihood"`).
    """
    summary_name = "neg2_loglikelihood"

    def __init__(self, bypass_notimplemented: bool = False):
        r"""Initialize the FO loss wrapper.

        Args:
            bypass_notimplemented: If True, bypasses the `NotImplementedError` exception.
        """
        if bypass_notimplemented:
            self.loss_val_idx = 0
            self.grad_val_idx = 0
            self.grad_is_fdx = False
        else:
            raise NotImplementedError(
                f"{self.__class__.__name__} is not currently compatible with the multi-ODE structure of `approx_neg2ll_loss_jax`. "
                "Use `FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER` or `FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE` instead."
            )

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        r"""Return the standard JAX automatic differentiation gradient estimators."""
        return jax.grad, jax.value_and_grad

    @staticmethod
    def loss_fn(
    pop_coeff,
    sigma2_add,
    sigma_prop,
    omega2,
    theta,
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    raw_incoming_optimizer_vals,
    use_full_omega,

    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,

    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,

    use_additive_sigma,
    use_proportional_sigma,

    optimizer_inner_tol = None,
    inner_optimizer_maxiter = None,



    **kwargs,
    ):
        print("Compiling `FO_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            theta = theta,
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_foce_passthrough,
            compiled_estimate_b_i_fo = estimate_ebes_jax,
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough,
            jittable_estimate_outer_loss=outer_neg2ll_chol_jit,
            estimate_H_conc_wrt_eta = estimate_GN_H_passthrough,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe_passthrough,
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            use_full_omega = use_full_omega,
            optimizer_inner_tol = optimizer_inner_tol,
            optimizer_inner_rtol = kwargs.get("optimizer_inner_rtol", None),
            optimizer_inner_atol = kwargs.get("optimizer_inner_atol", None),
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,

            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,

            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,

            use_unsafe_curvature_grad = False,
            reuse_inner_sensitivities = False,
            reuse_omega_inversion = kwargs.get("reuse_omega_inversion", True),
            obs_error_group_idx_add_arr=kwargs.get("obs_error_group_idx_add_arr", None),
            obs_error_group_idx_prop_arr=kwargs.get("obs_error_group_idx_prop_arr", None),
            n_error_groups_add=kwargs.get("n_error_groups_add", None),
            n_error_groups_prop=kwargs.get("n_error_groups_prop", None),
            sigma_add_ode_slices=kwargs.get("sigma_add_ode_slices", None),
            sigma_prop_ode_slices=kwargs.get("sigma_prop_ode_slices", None),
            propagate_sigma2_arr=kwargs.get("propagate_sigma2_arr", None),
            dR_df_arr=kwargs.get("dR_df_arr", None),
            dR_dsigma2_add_arr=kwargs.get("dR_dsigma2_add_arr", None),
            dR_dsigma_prop_arr=kwargs.get("dR_dsigma_prop_arr", None),
            publication_mode=kwargs.get("publication_mode", False),
            d2R_df2_arr=kwargs.get("d2R_df2_arr", None),
            d2R_df_dsigma2_add_arr=kwargs.get("d2R_df_dsigma2_add_arr", None),
            d2R_df_dsigma_prop_arr=kwargs.get("d2R_df_dsigma_prop_arr", None),
            pop_coeff_w_iov_bi_idx=kwargs.get("pop_coeff_w_iov_bi_idx", None),
            n_occ=kwargs.get("n_occ", 1),
            lambda_vec=kwargs.get("lambda_vec", None),
        )

        return loss

    @staticmethod
    def grad_method() -> Tuple[Callable, Callable]:
        r"""Return the standard JAX automatic differentiation gradient estimators."""
        return jax.grad, jax.value_and_grad


def estimate_data_likelihood_i(
    masked_residuals_i: Float[Array, "n_timepoints"],
    pred_y_masked_i: Float[Array, "n_timepoints"],
    time_mask_y_i: Bool[Array, "n_timepoints"],
    sigma2_add: Float[Array, ""],
    sigma_prop: Float[Array, ""],
    use_surrogate_neg2ll: bool,
    propagate_sigma2: Callable = propagate_sigma2_combined,
) -> Tuple[Float[Array, ""], Float[Array, ""]]:
    r"""Calculate the conditional Gaussian data negative 2 log-likelihood for subject $i$.

    Computes the observation log-likelihood under a combined error model:
    $$\ell_{\text{data}, i} = \sum_{t=1}^{n_i} \left[ \ln \sigma_{i,t}^2 + \frac{(y_{i,t} - \hat{y}_{i,t})^2}{\sigma_{i,t}^2} \right]$$
    where residual variance is:
    $$\sigma_{i,t}^2 = R(\hat{y}_{i,t}, \sigma)$$

    Args:
        masked_residuals_i: Residual difference vector $y_{i,t} - \hat{y}_{i,t}$ masked to zero at unobserved points.
        pred_y_masked_i: Model predictions $\hat{y}_{i,t}$ masked to zero at unobserved points.
        time_mask_y_i: Boolean observation mask indicating valid sampling times for subject $i$.
        sigma2_add: Additive residual error variance $\sigma_{\text{add}}^2$.
        sigma_prop: Proportional residual error standard deviation $\sigma_{\text{prop}}$.
        use_surrogate_neg2ll: If True, omits constant $\ln(2\pi)$ terms to match nlmixr2 convention.
        propagate_sigma2: Error model callable computing residual variance $R(\hat{y}, \sigma)$.

    Returns:
        Tuple of `(loss_data, neg2ll_scaler)` where:
            - `loss_data`: Data negative 2 log-likelihood scalar for subject $i$.
            - `neg2ll_scaler`: Scaling constant $\sum_t \ln(2\pi)$ for restoring exact $-2\text{LL}$.
    """
    # 1. Variance Model: residual variance via error model closure
    _sigma2_combined = propagate_sigma2(pred_y_masked_i, sigma2_add, sigma_prop)

    # 2. Log-Likelihood Constant (Log Sigma term)
    if use_surrogate_neg2ll:
        log_likelihood_constant = jnp.log(_sigma2_combined)
    else:
        # Include 2pi only if exact -2LL is requested
        log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2_combined)

    n_t_term = jnp.sum(jnp.where(time_mask_y_i, log_likelihood_constant, 0.0))

    # 3. Residuals Term (Weighted Sum of Squares)
    weighted_sq_resid = masked_residuals_i ** 2 / _sigma2_combined
    residuals_term = jnp.sum(jnp.where(time_mask_y_i, weighted_sq_resid, 0.0))

    loss_data = n_t_term + residuals_term

    # 4. Scaler constant for reporting exact -2LL post-fit
    neg2ll_scaler = jnp.sum(jnp.where(time_mask_y_i, jnp.log(2 * jnp.pi), 0.0))

    return loss_data, neg2ll_scaler


def estimate_prior_loss_i(
    b_i: Float[Array, "n_etas"],
    omega2_cho_L: Optional[Float[Array, "n_etas n_etas"]] = None,
    n_random_effects: Optional[int] = None,
    inv_omega2: Optional[Float[Array, "n_etas n_etas"]] = None,
    log_det_omega2: Optional[Float[Array, ""]] = None,
) -> Tuple[Float[Array, ""], Float[Array, ""]]:
    r"""Calculate the random-effects prior density penalty for subject $i$.

    Computes the log-determinant and Mahalanobis distance under $\mathcal{N}(0, \Omega)$:
    $$\ln |\Omega| = 2 \sum_j \ln L_{jj}, \quad b_i^T \Omega^{-1} b_i$$
    where $L$ is the lower Cholesky factor of $\Omega = L L^T$.

    Args:
        b_i: Vector of random effects $\eta_i$ for subject $i$.
        omega2_cho_L: Lower triangular Cholesky factor of covariance matrix $\Omega$.
        n_random_effects: Dimension of random effects vector.
        inv_omega2: Optional precomputed inverse covariance matrix $\Omega^{-1}$.
        log_det_omega2: Optional precomputed log-determinant $\ln |\Omega|$.

    Returns:
        Tuple of `(log_det_omega2, prior_penalty)` representing the log-determinant and quadratic penalty.
    """
    # 1. Log-determinant of omega2 from diagonal of Cholesky factor (or precomputed)
    if log_det_omega2 is None:
        log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(omega2_cho_L)))

    # 2. Quadratic Form (b^T * Omega^-1 * b) via inv_omega2 or Cholesky solve
    if inv_omega2 is not None:
        prior_penalty = b_i @ (inv_omega2 @ b_i)
    else:
        prior_penalty = b_i @ jax.scipy.linalg.cho_solve((omega2_cho_L, True), b_i)

    return log_det_omega2, prior_penalty


def objective_l2_passthrough(
    loss_value: Float[Array, ""],
    log_pop_coeff: Float[Array, "..."],
    omega2: Float[Array, "n_etas n_etas"],
    sigma2_add: Optional[Float[Array, "..."]] = None,
    sigma_prop: Optional[Float[Array, "..."]] = None,
    theta: Optional[Float[Array, "..."]] = None,
    **kwargs: Any,
) -> Tuple[Float[Array, ""], Tuple[float, Float[Array, "..."]]]:
    r"""Passthrough regularization function returning unpenalized loss and zero gradients.

    Args:
        loss_value: Scalar objective loss value.
        log_pop_coeff: Population parameters on log-scale.
        omega2: Covariance matrix of random effects.
        sigma2_add: Additive error variance.
        sigma_prop: Proportional error standard deviation.
        theta: Fixed covariate effect coefficients.
        **kwargs: Ignored keyword arguments.

    Returns:
        Tuple of `(loss_value, (0.0, zeros_gradient_vector))`.
    """
    pop_zeros = jnp.zeros_like(log_pop_coeff)
    omega_zeros = jnp.zeros(omega2.shape[0])
    if sigma2_add is not None:
        if isinstance(sigma2_add, (tuple, list)):
            sigma_add_zeros = jnp.concatenate([jnp.zeros_like(s) for s in sigma2_add]) if len(sigma2_add) > 0 else jnp.zeros((0,))
        else:
            sigma_add_zeros = jnp.zeros_like(sigma2_add)
    else:
        sigma_add_zeros = jnp.zeros((1,))

    if sigma_prop is not None:
        if isinstance(sigma_prop, (tuple, list)):
            sigma_prop_zeros = jnp.concatenate([jnp.zeros_like(s) for s in sigma_prop]) if len(sigma_prop) > 0 else jnp.zeros((0,))
        else:
            sigma_prop_zeros = jnp.zeros_like(sigma_prop)
    else:
        sigma_prop_zeros = jnp.zeros((1,))

    theta_zeros = (
        jnp.zeros_like(theta)
        if theta is not None and hasattr(theta, "shape")
        else jnp.zeros((0,))
    )
    zeros_out = jnp.concatenate(
        [pop_zeros, omega_zeros, sigma_add_zeros, sigma_prop_zeros, theta_zeros]
    )
    return loss_value, (0.0, zeros_out)

def approx_neg2ll_loss_jax(
    pop_coeff: Float[Array, "n_pop_coeffs"],
    sigma2_add: Float[Array, "n_odes"],
    sigma_prop: Float[Array, "n_odes"],
    omega2: Float[Array, "n_etas n_etas"],
    theta: Float[Array, "n_thetas"],
    theta_data: Float[Array, "..."],
    padded_y: List[Float[Array, "n_subjects n_timepoints"]],
    unpadded_y_len: Any,
    time_mask_y: List[Bool[Array, "n_subjects n_timepoints"]],
    time_mask_J: List[Bool[Array, "n_subjects n_timepoints n_etas"]],
    compiled_augdyn_ivp_solver_arr: List[Callable],
    compiled_augdyn_ivp_solver_novmap_arr: List[Callable],
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr: List[Callable],
    compiled_ivp_solver_arr: List[Callable],
    compiled_ivp_solver_novmap_arr: List[Callable],
    ode_t0_vals: List[Float[Array, "n_subjects n_states"]],
    pop_coeff_for_J_idx: Int[Array, "n_etas"],
    compiled_estimate_b_i_foce: Callable,
    compiled_estimate_b_i_fo: Callable,
    jittable_estimate_curvature_penalty: Callable,
    estimate_H_conc_wrt_eta: Callable,
    estimate_safe_log_coeffs_inner: Callable,
    estimate_safe_log_coeffs_outer: Callable,
    use_surrogate_neg2ll: bool,
    optimizer_inner_tol: Optional[float],
    inner_optimizer_maxiter: Optional[int],
    raw_incoming_optimizer_vals: Any,
    use_full_omega: bool,

    log_ode_coeff_extreme_upper_clip_outer: float,
    log_ode_coeff_extreme_lower_clip_outer: float,
    log_ode_coeff_extreme_upper_clip_inner: float,
    log_ode_coeff_extreme_lower_clip_inner: float,
    eta_for_log_scale_coeff_upper_clip: float,
    eta_for_log_scale_coeff_lower_clip: float,

    subject_idx: int,
    use_jax_debug_print: bool,
    subject_for_log_idx: int,

    use_additive_sigma: bool,
    use_proportional_sigma: bool,

    dose_mass: List[Float[Array, "..."]],

    n_ode: int,
    subject_ode_active_status: Bool[Array, "n_subjects n_odes"],

    objective_regularization_func: Callable,
    ode_coeffs_idx_map: Any,

    estimate_b_i_bool: bool,
    incoming_b_i: Float[Array, "n_subjects n_etas"],

    use_unsafe_curvature_grad: bool,
    reuse_inner_sensitivities: bool = True,
    reuse_omega_inversion: bool = True,
    pop_coeff_unpack_map: Optional[Dict[str, Any]] = None,
    omega_unpack_map: Optional[Dict[str, Any]] = None,
    sigma_add_unpack_map: Optional[Dict[str, Any]] = None,
    sigma_prop_unpack_map: Optional[Dict[str, Any]] = None,
    theta_unpack_map: Optional[Dict[str, Any]] = None,
    next_occ_teval_idx: Optional[List[Int[Array, "..."]]] = None,
    subject_occ_active_status_per_ode: Optional[List[Bool[Array, "..."]]] = None,
    obs_error_group_idx_add_arr: Optional[List[Int[Array, "..."]]] = None,
    obs_error_group_idx_prop_arr: Optional[List[Int[Array, "..."]]] = None,
    n_error_groups_add: Optional[Tuple[int, ...]] = None,
    n_error_groups_prop: Optional[Tuple[int, ...]] = None,
    sigma_add_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    sigma_prop_ode_slices: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None,
    propagate_sigma2_arr: Optional[Tuple[Callable, ...]] = None,
    dR_df_arr: Optional[Tuple[Callable, ...]] = None,
    dR_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None,
    dR_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None,
    publication_mode: bool = False,
    d2R_df2_arr: Optional[Tuple[Callable, ...]] = None,
    d2R_df_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None,
    d2R_df_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None,
    d3R_df3_arr: Optional[Tuple[Callable, ...]] = None,
    d3R_df2_dsigma2_add_arr: Optional[Tuple[Callable, ...]] = None,
    d3R_df2_dsigma_prop_arr: Optional[Tuple[Callable, ...]] = None,
    d3R_df_dsigma_prop2_arr: Optional[Tuple[Callable, ...]] = None,
    d2R_dsigma_prop2_arr: Optional[Tuple[Callable, ...]] = None,
    pop_coeff_w_iov_bi_idx: Optional[Int[Array, "..."]] = None,
    n_occ: Optional[int] = 1,
    omega_iov: Optional[Float[Array, "..."]] = None,
    use_exact_focei: bool = False,
    true_laplace: bool = False,
    compiled_3rdorder_augdyn_ivp_solver_novmap_arr: Optional[List[Callable]] = None,
    lambda_vec: Optional[Float[Array, "..."]] = None,
    optimizer_inner_rtol: Optional[float] = None,
    optimizer_inner_atol: Optional[float] = None,
    bound_mode: str = "clip",
    bound_tau: float = 1.0,
    inner_newton_polish: bool = False,
    inner_gn_max_steps: int = 12,
    inner_polish_steps: int = 4,
    inner_grad_tol: float = 1e-8,
    inner_step_tol: float = 1e-8,
    **kwargs: Any,
) -> Tuple[Float[Array, ""], Dict[str, Any]]:
    r"""Universal negative 2 log-likelihood (-2LL) marginal approximation engine for FO, FOCE, and FOCE-I.

    Evaluates the population mixed-effects marginal likelihood approximation across multiple ODE compartments:
    $$\ell(\theta, \Omega, \Sigma) = \sum_{i=1}^N \left[ \ell_{\text{data}, i}(b_i^*) + \ell_{\text{prior}, i}(b_i^*) + \ln \left| \frac{1}{2} H_i(b_i^*) + \Omega^{-1} \right| \right] + \text{Pen}_{\text{reg}}$$

    Depending on the configured solver delegators:
    - **FO (First-Order)**: $b_i^*$ is fixed to zero (`compiled_estimate_b_i_foce` returns zeros), linearizing
      the model around zero random effects, and curvature terms are omitted via passthroughs.
    - **FOCE (First-Order Conditional Estimation)**: $b_i^*$ is estimated via inner empirical Bayes optimization,
      and the model is linearized around the subject EBEs with the curvature penalty omitted.
    - **FOCE-I (FOCE with Interaction)**: Includes the full log-determinant Laplace curvature penalty
      accounting for interaction between $b_i^*$ and residual variance models.

    Args:
        pop_coeff: Log-scale population baseline parameters $\theta$.
        sigma2_add: Additive residual error variances per ODE compartment.
        sigma_prop: Proportional residual error standard deviations per ODE compartment.
        omega2: Covariance matrix $\Omega$ of inter-individual random effects.
        theta: Fixed covariate effect coefficients.
        theta_data: Pre-assembled covariate design tensors per ODE compartment.
        padded_y: Batched observed dependent variable arrays padded along the time dimension.
        unpadded_y_len: Unpadded observation counts per subject.
        time_mask_y: Boolean masks marking valid observation timepoints.
        time_mask_J: Boolean masks for sensitivity Jacobians.
        compiled_augdyn_ivp_solver_arr: Vmapped augmented dynamics Diffrax ODE solvers.
        compiled_augdyn_ivp_solver_novmap_arr: Unvmapped augmented dynamics ODE solvers for single subjects.
        compiled_2ndorder_augdyn_ivp_solver_novmap_arr: Unvmapped 2nd-order augmented dynamics solvers.
        compiled_ivp_solver_arr: Vmapped state-only Diffrax ODE solvers.
        compiled_ivp_solver_novmap_arr: Unvmapped state-only Diffrax ODE solvers for single subjects.
        ode_t0_vals: Initial compartment conditions at $t_0$ across subjects.
        pop_coeff_for_J_idx: Indices of population coefficients that receive random effects.
        compiled_estimate_b_i_foce: Inner optimizer callable for estimating random effects $b_i^*$.
        compiled_estimate_b_i_fo: Post-hoc EBE estimation callable for FO models.
        jittable_estimate_curvature_penalty: Function calculating the Laplace curvature interaction penalty.
        estimate_H_conc_wrt_eta: Function calculating the Gauss-Newton Hessian with respect to $\eta$.
        estimate_safe_log_coeffs_inner: Inner transform ensuring finite log-scale parameters.
        estimate_safe_log_coeffs_outer: Outer transform ensuring finite log-scale parameters.
        use_surrogate_neg2ll: If True, omits constant $\ln(2\pi)$ terms to match nlmixr2 objective conventions.
        optimizer_inner_tol: Convergence tolerance for the inner EBE optimizer.
        inner_optimizer_maxiter: Maximum iteration limit for the inner optimizer.
        raw_incoming_optimizer_vals: Raw untransformed parameter vector from the outer optimizer for logging.
        use_full_omega: Whether full covariance matrix $\Omega$ is estimated (including off-diagonal covariances).
        log_ode_coeff_extreme_upper_clip_outer: Upper clipping boundary for outer log-scale parameters.
        log_ode_coeff_extreme_lower_clip_outer: Lower clipping boundary for outer log-scale parameters.
        log_ode_coeff_extreme_upper_clip_inner: Upper clipping boundary for inner log-scale parameters.
        log_ode_coeff_extreme_lower_clip_inner: Lower clipping boundary for inner log-scale parameters.
        eta_for_log_scale_coeff_upper_clip: Upper clipping bound for random effects $b_i$.
        eta_for_log_scale_coeff_lower_clip: Lower clipping bound for random effects $b_i$.
        subject_idx: Global subject index.
        use_jax_debug_print: Whether JAX runtime debugging is active.
        subject_for_log_idx: Target subject index for verbose debug output.
        use_additive_sigma: Whether additive residual error variance is estimated.
        use_proportional_sigma: Whether proportional residual error variance is estimated.
        dose_mass: Dosing mass inputs across compartments.
        n_ode: Number of distinct ODE systems.
        subject_ode_active_status: Boolean matrix indicating active ODE systems per subject.
        objective_regularization_func: User-specified or passthrough regularization function.
        ode_coeffs_idx_map: Parameter index mapping dictionary.
        estimate_b_i_bool: Whether inner optimization of $b_i$ should be executed.
        incoming_b_i: Cached or initial random effects matrix when `estimate_b_i_bool=False`.
        use_unsafe_curvature_grad: If True, enables outer gradient flow through sensitivity Jacobians.
        pop_coeff_unpack_map: Optional parameter unpack mapping dictionary.
        omega_unpack_map: Optional $\Omega$ covariance matrix unpack mapping.
        sigma_add_unpack_map: Optional additive error unpack mapping.
        sigma_prop_unpack_map: Optional proportional error unpack mapping.
        theta_unpack_map: Optional fixed-effect covariate unpack mapping.

    Returns:
        Tuple of `(regularized_loss, value_out)` where:
            - `regularized_loss`: Scalar regularized negative 2 log-likelihood objective value.
            - `value_out`: Comprehensive diagnostics dictionary containing predictions, residuals,
              EBEs $b_i$, Hessian approximations, and individual loss components.
    """
    print("Compiling `approx_neg2ll_loss_jax`")
    if propagate_sigma2_arr is None:
        propagate_sigma2_arr = tuple(propagate_sigma2_combined for _ in range(n_ode))
    if dR_df_arr is None:
        dR_df_arr = tuple(dR_df_combined for _ in range(n_ode))
    if dR_dsigma2_add_arr is None:
        dR_dsigma2_add_arr = tuple(dR_dsigma2_add_combined for _ in range(n_ode))
    if dR_dsigma_prop_arr is None:
        dR_dsigma_prop_arr = tuple(dR_dsigma_prop_combined for _ in range(n_ode))
    if d2R_df2_arr is None:
        d2R_df2_arr = tuple(d2R_df2_combined for _ in range(n_ode))
    if d2R_df_dsigma2_add_arr is None:
        d2R_df_dsigma2_add_arr = tuple(d2R_df_dsigma2_add_combined for _ in range(n_ode))
    if d2R_df_dsigma_prop_arr is None:
        d2R_df_dsigma_prop_arr = tuple(d2R_df_dsigma_prop_combined for _ in range(n_ode))
    if d3R_df3_arr is None:
        d3R_df3_arr = tuple(d3R_df3_combined for _ in range(n_ode))
    if d3R_df2_dsigma2_add_arr is None:
        d3R_df2_dsigma2_add_arr = tuple(d3R_df2_dsigma2_add_combined for _ in range(n_ode))
    if d3R_df2_dsigma_prop_arr is None:
        d3R_df2_dsigma_prop_arr = tuple(d3R_df2_dsigma_prop_combined for _ in range(n_ode))
    if d3R_df_dsigma_prop2_arr is None:
        d3R_df_dsigma_prop2_arr = tuple(d3R_df_dsigma_prop2_combined for _ in range(n_ode))
    if d2R_dsigma_prop2_arr is None:
        d2R_dsigma_prop2_arr = tuple(d2R_dsigma_prop2_combined for _ in range(n_ode))
    #jax.debug.print("theta shape: {s}", s = theta.shape )
    #the time masks have been prepared such that they are padded on the subject axis, thus
    #any idx of time_mask_y will have the same shape[0]
    n_subjects = time_mask_y[0].shape[0]
    n_coeffs = pop_coeff.shape[0]
    n_subject_level_eff = pop_coeff_for_J_idx.shape[0]
    #if `unpadded_y_len_batch` is needed, it should be estimated within the per ode loop?
    #unpadded_y_len_batch = jnp.sum(time_mask_y, axis = 1)
    # Step 1: Calculate covariate contributions to ODE coefficients
    if theta.shape[0] == 0:
        data_contribution = jnp.zeros((n_subjects, n_ode, n_coeffs))
    else:
        data_contribution = theta @ theta_data
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("data_contribution shape: {j}", j=data_contribution.shape)
    #jax.debug.print("pop_coeff shape: {j}", j=pop_coeff.shape)

    #estimate b_i here

    #jax.debug.print("initial_b_i_batch shape: {s}", s = b_i.shape )
    #jax.debug.print("padded_y shape: {s}", s = padded_y.shape )
    #jax.debug.print("data_contribution shape: {s}", s = data_contribution.shape )
    #jax.debug.print("ode_t0_vals shape: {s}", s = ode_t0_vals.shape )
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("unpadded_y_len_batch shape: {s}", s = unpadded_y_len_batch.shape )
    #jax.debug.print("pop_coeff shape: {s}", s = pop_coeff.shape )
    #jax.debug.print("sigma2 shape: {s}", s = sigma2.shape )
    #jax.debug.print("omega2 shape: {s}", s = omega2.shape )
    #jax.debug.print("n_subject_level_eff shape: {s}", s = n_subject_level_eff.shape )
    #jax.debug.print("pop_coeff_for_J_idx shape: {s}", s = pop_coeff_for_J_idx.shape )

    #     #jax.debug.print(
    #     """
    #     --- Calling estimate_b_i_vmapped_fdx ---
    #     initial_b_i_batch type: {b_i_type}
    #     padded_y_batch type: {padded_y_type}
    #     data_contribution_batch type: {data_contrib_type}
    #     ode_t0_vals_batch type: {ode_t0_type}
    #     time_mask_y_batch type: {time_mask_type}
    #     pop_coeff type: {pop_coeff_type}
    #     sigma2 type: {sigma2_type}
    #     n_random_effects type: {n_rand_type}
    #     compiled_ivp_solver type: {ivp_solver_type}
    #     compiled_augdyn_ivp_solver type: {augdyn_solver_type}
    #     pop_coeff_w_bi_idx type: {pc_idx_type}
    #     use_surrogate_neg2ll type: {use_surrogate_type}
    #     """,
    #     b_i_type=type(b_i),
    #     padded_y_type=type(padded_y),
    #     data_contrib_type=type(data_contribution),
    #     ode_t0_type=type(ode_t0_vals),
    #     time_mask_type=type(time_mask_y),
    #     pop_coeff_type=type(pop_coeff),
    #     sigma2_type=type(sigma2),
    #     n_rand_type=type(n_subject_level_eff),
    #     ivp_solver_type=type(compiled_ivp_solver_novmap_arr),
    #     augdyn_solver_type=type(compiled_augdyn_ivp_solver_novmap_arr),
    #     pc_idx_type=type(pop_coeff_for_J_idx),
    #     use_surrogate_type=type(use_surrogate_neg2ll)
    # )


    subject_coeff_w_fe_unsafe = data_contribution + pop_coeff

    #jax.debug.print('PRE FOCE b_i bad state status: {s}', s = is_bad_state_0)
    if bound_mode == "tanh":
        outer_step_is_unsafe_before_eta = jnp.any(~jnp.isfinite(subject_coeff_w_fe_unsafe))
    else:
        outer_step_is_unsafe_before_eta = jnp.any(subject_coeff_w_fe_unsafe > log_ode_coeff_extreme_upper_clip_outer) | jnp.any(subject_coeff_w_fe_unsafe < log_ode_coeff_extreme_lower_clip_outer)
    subject_coeff_w_fe_safe = _apply_bounds(
        subject_coeff_w_fe_unsafe,
        log_ode_coeff_extreme_lower_clip_outer,
        log_ode_coeff_extreme_upper_clip_outer,
        bound_mode=bound_mode,
        bound_tau=bound_tau,
    )
    #b_i has shape (n_subjects, n_eta)
    n_random_effects = omega2.shape[0]

    # Step 2: Inner empirical Bayes estimation of random effects b_i (EBEs)
    if estimate_b_i_bool:
        b_i = incoming_b_i if incoming_b_i is not None else jnp.zeros((n_subjects, n_random_effects), dtype=omega2.dtype)
        (
            b_i,
            H_conc_wrt_eta_masked,
            inner_loss_i,
            is_unconverged_i,
            inner_J_conc_wrt_eta_masked,
            inner_J_conc_wrt_theta_masked,
            inner_H_conc_wrt_eta_masked,
            inner_H_conc_wrt_eta_theta_masked,
            inner_T_conc_wrt_eta_masked,
            inner_T_conc_wrt_eta_eta_theta_masked,
            inner_num_steps_i,
        ) = compiled_estimate_b_i_foce(
            initial_b_i_batch=b_i,
            padded_y_batch=padded_y,
            ode_t0_vals_batch=ode_t0_vals,
            time_mask_y_batch=time_mask_y,
            # unpadded_y_len_batch = unpadded_y_len_batch,
            subject_coeff_w_fe=subject_coeff_w_fe_safe,
            sigma2_add=sigma2_add,
            sigma_prop=sigma_prop,
            omega2=omega2,
            n_random_effects=n_random_effects,
            compiled_ivp_solver=compiled_ivp_solver_novmap_arr,
            compiled_augdyn_ivp_solver=compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver=compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_3rdorder_augdyn_ivp_solver=compiled_3rdorder_augdyn_ivp_solver_novmap_arr,
            pop_coeff_w_bi_idx=pop_coeff_for_J_idx,
            pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
            optimizer_inner_tol=optimizer_inner_tol,
            optimizer_inner_rtol=optimizer_inner_rtol,
            optimizer_inner_atol=optimizer_inner_atol,
            inner_optimizer_maxiter=inner_optimizer_maxiter,
            use_full_omega = use_full_omega,
            estimate_safe_log_coeffs_inner = estimate_safe_log_coeffs_inner,

            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,

            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            use_additive_sigma = use_additive_sigma,
            use_proportional_sigma = use_proportional_sigma,

            dose_mass_batch = dose_mass,

            subject_ode_active_status_batch = subject_ode_active_status,
            reuse_omega_inversion = reuse_omega_inversion,
            next_occ_teval_idx = next_occ_teval_idx,
            subject_occ_active_status_per_ode = subject_occ_active_status_per_ode,
            obs_error_group_idx_add_arr = obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr = obs_error_group_idx_prop_arr,
            n_error_groups_add = n_error_groups_add,
            n_error_groups_prop = n_error_groups_prop,
            sigma_add_ode_slices = sigma_add_ode_slices,
            sigma_prop_ode_slices = sigma_prop_ode_slices,
            propagate_sigma2_arr = propagate_sigma2_arr,
            dR_df_arr = dR_df_arr,
            dR_dsigma2_add_arr = dR_dsigma2_add_arr,
            dR_dsigma_prop_arr = dR_dsigma_prop_arr,
            publication_mode = publication_mode,
            d2R_df2_arr = d2R_df2_arr,
            d2R_df_dsigma2_add_arr = d2R_df_dsigma2_add_arr,
            d2R_df_dsigma_prop_arr = d2R_df_dsigma_prop_arr,
            bound_mode = bound_mode,
            bound_tau = bound_tau,
            inner_newton_polish = inner_newton_polish,
            inner_gn_max_steps = inner_gn_max_steps,
            inner_polish_steps = inner_polish_steps,
            inner_grad_tol = inner_grad_tol,
            inner_step_tol = inner_step_tol,
        )
    else:
        b_i = incoming_b_i if incoming_b_i is not None else jnp.zeros((n_subjects, n_random_effects), dtype=omega2.dtype)
        H_conc_wrt_eta_masked = jnp.zeros((n_subjects, n_random_effects, n_random_effects))
        is_unconverged_i = jnp.zeros((n_subjects), dtype = jnp.bool)
        inner_num_steps_i = jnp.zeros((n_subjects,), dtype=jnp.int32)
        inner_loss_i = 0.0
        inner_J_conc_wrt_eta_masked = None
        inner_J_conc_wrt_theta_masked = None
        inner_H_conc_wrt_eta_masked = None
        inner_H_conc_wrt_eta_theta_masked = None
        inner_T_conc_wrt_eta_masked = None
        inner_T_conc_wrt_eta_eta_theta_masked = None

    log_coeffs_unsafe = _assemble_batched_log_coeffs(
        subject_coeff_w_fe=subject_coeff_w_fe_safe if bound_mode == "tanh" else subject_coeff_w_fe_unsafe,
        b_i=b_i,
        pop_coeff_for_J_idx=pop_coeff_for_J_idx,
        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
        subject_occ_active_status_per_ode=subject_occ_active_status_per_ode,
        n_occ=n_occ,
    )

    is_bad_state = jnp.any(log_coeffs_unsafe > 700) | jnp.any(log_coeffs_unsafe < -700)
    #jax.debug.print("Outer Bad State Status: {s}", s = is_bad_state)


    if bound_mode == "tanh":
        outer_step_is_unsafe_after_eta = jnp.any(~jnp.isfinite(log_coeffs_unsafe))
    else:
        outer_step_is_unsafe_after_eta = jnp.any(log_coeffs_unsafe > log_ode_coeff_extreme_upper_clip_inner) | jnp.any(log_coeffs_unsafe < log_ode_coeff_extreme_lower_clip_inner)
    log_coeffs = _apply_bounds(
        log_coeffs_unsafe,
        log_ode_coeff_extreme_lower_clip_inner,
        log_ode_coeff_extreme_upper_clip_inner,
        bound_mode=bound_mode,
        bound_tau=bound_tau,
    )

    #jax.debug.print("model_coeffs_i shape: {j}", j=model_coeffs_i.shape)
    # #jax.debug.print("""
    #                 solver_coeffs: {x}

    #                 """, x = solver_coeffs)
    solver_coeffs = jnp.exp(log_coeffs)
    #jax.debug.print("Solving outer 2nd order IVP")
    total_data_loss_i = 0.0
    ode_data_loss_i = jnp.zeros(subject_ode_active_status.shape[-1])
    total_neg2ll_scaler_i = 0.0
    padded_pred_y = []
    J_conc_wrt_eta_masked = []
    J_conc_wrt_theta_masked = []
    H_conc_wrt_eta_list = []
    H_conc_wrt_eta_theta_list = []
    T_conc_wrt_eta_list = []
    T_conc_wrt_eta_eta_theta_list = []
    masked_residuals = []
    padded_full_preds = []

    H_eta_wrt_eta_masked_total = jnp.zeros((n_subjects, n_random_effects, n_random_effects))

    # Reusing inner sensitivities (J_b, and for exact FOCE-I also J_theta, H_bb, H_btheta; and for True Laplace T_bbb, T_bbth)
    # from the inner optimization forward pass at b_i*. In all cases, Step 3 only needs the 0th-order ODE solver for predictions.
    reuse_inner = (
        estimate_b_i_bool
        and (not use_unsafe_curvature_grad)
        and (
            (true_laplace and inner_T_conc_wrt_eta_masked is not None)
            or (use_exact_focei and inner_H_conc_wrt_eta_masked is not None)
            or (reuse_inner_sensitivities and inner_J_conc_wrt_eta_masked is not None)
        )
    )

    # Step 3: Solve ODEs and assemble sensitivity Jacobians across active compartments
    for i in range(len(compiled_augdyn_ivp_solver_novmap_arr)):

        t0_batch = ode_t0_vals[i]
        # Static rank check: slice ODE axis 2 when occasion-varying (4D: n_subj, K, n_ode, n_coeffs),
        # or axis 1 when constant across occasions (3D: n_subj, n_ode, n_coeffs).
        coeffs_batch = solver_coeffs[:, :, i, :] if solver_coeffs.ndim == 4 else (solver_coeffs[:, i, :] if solver_coeffs.ndim >= 3 else solver_coeffs)
        dose_batch = dose_mass[i]
        mask_y_batch = time_mask_y[i]
        mask_J_batch = time_mask_J[i]
        y_batch = padded_y[i]
        sigma2_add_batch = sigma2_add[i]
        sigma_prop_batch = sigma_prop[i]
        # -------------------------------------------------------------------------
        # Grouped Error Variance Pre-Gathering (2D Array Expansion):
        # When residual error is group-stratified, `obs_error_group_idx_add_arr[i]` provides
        # the integer stratum indices of shape (n_subjects, n_timepoints).
        # We broadcast the stratum variances `s2_vec` into the matching 2D matrix
        # using branch-free index gathering (`jnp.where(g >= 0, s2[g], 0.0)`).
        # Inactive or padded entries (g == -1) evaluate to 0.0, cleanly masked by mask_y_batch.
        # For unstratified (scalar) models, `sigma2_add_batch` remains scalar (ndim=0).
        # -------------------------------------------------------------------------
        if obs_error_group_idx_add_arr is not None and i < len(obs_error_group_idx_add_arr) and obs_error_group_idx_add_arr[i] is not None:
            g_add_batch = obs_error_group_idx_add_arr[i]
            s2_vec = jnp.atleast_1d(sigma2_add_batch)
            if s2_vec.shape[0] > 0:
                sigma2_add_batch = jnp.where(g_add_batch >= 0, s2_vec[jnp.maximum(g_add_batch, 0)], 0.0)
            else:
                sigma2_add_batch = jnp.zeros_like(y_batch)
        elif getattr(sigma2_add_batch, "ndim", 0) == 1 and sigma2_add_batch.shape == (1,):
            sigma2_add_batch = sigma2_add_batch[0]

        if obs_error_group_idx_prop_arr is not None and i < len(obs_error_group_idx_prop_arr) and obs_error_group_idx_prop_arr[i] is not None:
            g_prop_batch = obs_error_group_idx_prop_arr[i]
            sp_vec = jnp.atleast_1d(sigma_prop_batch)
            if sp_vec.shape[0] > 0:
                sigma_prop_batch = jnp.where(g_prop_batch >= 0, sp_vec[jnp.maximum(g_prop_batch, 0)], 0.0)
            else:
                sigma_prop_batch = jnp.zeros_like(y_batch)
        elif getattr(sigma_prop_batch, "ndim", 0) == 1 and sigma_prop_batch.shape == (1,):
            sigma_prop_batch = sigma_prop_batch[0]
        is_active_batch = subject_ode_active_status[:, i]

        t0_active_mask = is_active_batch.reshape((n_subjects,) + (1,) * (t0_batch.ndim - 1))
        dose_active_mask = is_active_batch.reshape((n_subjects,) + (1,) * (dose_batch.ndim - 1))
        t0_batch = jnp.where(t0_active_mask, t0_batch, 0.0)
        dose_batch = jnp.where(dose_active_mask, dose_batch, 0.0)
        mask_y_batch = jnp.where(is_active_batch[:, None], mask_y_batch, 0.0)
        mask_J_batch = jnp.where(is_active_batch[:, None, None], mask_J_batch, 0.0)
        ode_i_output_shape = t0_batch.shape[-1]
        target_shape_y = y_batch.shape[1]      # (N_time,)
        n_theta_i = (
            (coeffs_batch.shape[1] * coeffs_batch.shape[2])
            if (
                coeffs_batch.ndim == 3
                and subject_coeff_w_fe_unsafe.ndim == 4
                and (use_exact_focei or true_laplace)
            )
            else coeffs_batch.shape[-1]
        )
        n_eta_i = n_random_effects

        if reuse_inner:
            solver_0th_single = compiled_ivp_solver_novmap_arr[i]

            if next_occ_teval_idx is not None and next_occ_teval_idx[i] is not None:
                next_occ_teval_batch = next_occ_teval_idx[i]
                occ_active_batch = subject_occ_active_status_per_ode[i]

                def compute_active_0th(operands):
                    t0, c, d, nxt_idx, occ_act = operands
                    (padded_full_preds, padded_pred_y) = solver_0th_single(t0, c, d, nxt_idx, occ_act)
                    return padded_pred_y, padded_full_preds

                def compute_inactive_0th(operands):
                    z_pred = jnp.zeros((target_shape_y,))
                    z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                    return (z_pred, z_full_pred)

                def conditional_solve_0th_fn(t0, c, d, nxt_idx, occ_act, active):
                    return jax.lax.cond(active, compute_active_0th, compute_inactive_0th, (t0, c, d, nxt_idx, occ_act))

                (padded_pred_y_batch, padded_full_preds_batch) = jax.vmap(
                    conditional_solve_0th_fn, in_axes=(0, 0, 0, 0, 0, 0)
                )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
            else:
                def compute_active_0th(operands):
                    t0, c, d = operands
                    (padded_full_preds, padded_pred_y) = solver_0th_single(t0, c, d)
                    return padded_pred_y, padded_full_preds

                def compute_inactive_0th(operands):
                    z_pred = jnp.zeros((target_shape_y,))
                    z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                    return (z_pred, z_full_pred)

                def conditional_solve_0th_fn(t0, c, d, active):
                    return jax.lax.cond(active, compute_active_0th, compute_inactive_0th, (t0, c, d))

                (padded_pred_y_batch, padded_full_preds_batch) = jax.vmap(
                    conditional_solve_0th_fn, in_axes=(0, 0, 0, 0)
                )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

            J_conc_wrt_eta_batch_masked = jnp.where(
                mask_J_batch,
                jax.lax.stop_gradient(inner_J_conc_wrt_eta_masked[i]),
                0.0,
            )
            if true_laplace:
                J_conc_wrt_theta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None],
                    jax.lax.stop_gradient(inner_J_conc_wrt_theta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None],
                    jax.lax.stop_gradient(inner_H_conc_wrt_eta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_theta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None],
                    jax.lax.stop_gradient(inner_H_conc_wrt_eta_theta_masked[i]),
                    0.0,
                )
                T_conc_wrt_eta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None, None],
                    jax.lax.stop_gradient(inner_T_conc_wrt_eta_masked[i]),
                    0.0,
                )
                T_conc_wrt_eta_eta_theta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None, None],
                    jax.lax.stop_gradient(inner_T_conc_wrt_eta_eta_theta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_list.append(H_conc_wrt_eta_batch_masked)
                H_conc_wrt_eta_theta_list.append(H_conc_wrt_eta_theta_batch_masked)
                J_conc_wrt_theta_masked.append(J_conc_wrt_theta_batch_masked)
                T_conc_wrt_eta_list.append(T_conc_wrt_eta_batch_masked)
                T_conc_wrt_eta_eta_theta_list.append(T_conc_wrt_eta_eta_theta_batch_masked)
            elif use_exact_focei:
                J_conc_wrt_theta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None],
                    jax.lax.stop_gradient(inner_J_conc_wrt_theta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None],
                    jax.lax.stop_gradient(inner_H_conc_wrt_eta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_theta_batch_masked = jnp.where(
                    mask_y_batch[:, :, None, None],
                    jax.lax.stop_gradient(inner_H_conc_wrt_eta_theta_masked[i]),
                    0.0,
                )
                H_conc_wrt_eta_list.append(H_conc_wrt_eta_batch_masked)
                H_conc_wrt_eta_theta_list.append(H_conc_wrt_eta_theta_batch_masked)
                J_conc_wrt_theta_masked.append(J_conc_wrt_theta_batch_masked)
                T_conc_wrt_eta_list.append(None)
                T_conc_wrt_eta_eta_theta_list.append(None)
            else:
                H_conc_wrt_eta_list.append(None)
                H_conc_wrt_eta_theta_list.append(None)
                J_conc_wrt_theta_masked.append(None)
                T_conc_wrt_eta_list.append(None)
                T_conc_wrt_eta_eta_theta_list.append(None)
        else:
            if true_laplace and compiled_3rdorder_augdyn_ivp_solver_novmap_arr is not None:
                solver_3rd = compiled_3rdorder_augdyn_ivp_solver_novmap_arr[i]
                if next_occ_teval_idx is not None and next_occ_teval_idx[i] is not None:
                    next_occ_teval_batch = next_occ_teval_idx[i]
                    occ_active_batch = subject_occ_active_status_per_ode[i]

                    def compute_active(operands):
                        t0, c, d, nxt_idx, occ_act = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc, T_conc) = solver_3rd(t0, c, d, nxt_idx, occ_act)
                        return padded_pred_y, J_conc, H_conc, T_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        z_H = {
                            'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                            'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                            'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                        }
                        z_T = {
                            'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_eta_i)),
                            'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_theta_i)),
                            'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i, n_theta_i)),
                            'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                        }
                        return (z_pred, z_J, z_H, z_T, z_full_pred)

                    def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

                    (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
                else:
                    def compute_active(operands):
                        t0, c, d = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc, T_conc) = solver_3rd(t0, c, d)
                        return padded_pred_y, J_conc, H_conc, T_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        z_H = {
                            'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                            'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                            'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                        }
                        z_T = {
                            'T_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_eta_i)),
                            'T_conc_wrt_eta_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i, n_theta_i)),
                            'T_conc_wrt_eta_theta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i, n_theta_i)),
                            'T_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i, n_theta_i)),
                        }
                        return (z_pred, z_J, z_H, z_T, z_full_pred)

                    def conditional_solve_fn(t0, c, d, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

                    (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, T_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

                J_conc_wrt_eta_batch = J_conc_res_batch['J_conc_wrt_eta']
                J_conc_wrt_eta_batch_masked = jnp.where(mask_J_batch, J_conc_wrt_eta_batch, 0.0)
                J_conc_wrt_theta_batch = J_conc_res_batch['J_conc_wrt_theta']
                J_conc_wrt_theta_batch_masked = jnp.where(mask_y_batch[:, :, None], J_conc_wrt_theta_batch, 0.0)
                H_conc_wrt_eta_batch = H_conc_res_batch['H_conc_wrt_eta']
                H_conc_wrt_eta_batch_masked = jnp.where(mask_y_batch[:, :, None, None], H_conc_wrt_eta_batch, 0.0)
                H_conc_wrt_eta_theta_batch = H_conc_res_batch['H_conc_wrt_eta_theta']
                H_conc_wrt_eta_theta_batch_masked = jnp.where(mask_y_batch[:, :, None, None], H_conc_wrt_eta_theta_batch, 0.0)
                T_conc_wrt_eta_batch = T_conc_res_batch['T_conc_wrt_eta']
                T_conc_wrt_eta_batch_masked = jnp.where(mask_y_batch[:, :, None, None, None], T_conc_wrt_eta_batch, 0.0)
                T_conc_wrt_eta_eta_theta_batch = T_conc_res_batch['T_conc_wrt_eta_eta_theta']
                T_conc_wrt_eta_eta_theta_batch_masked = jnp.where(mask_y_batch[:, :, None, None, None], T_conc_wrt_eta_eta_theta_batch, 0.0)

                H_conc_wrt_eta_list.append(H_conc_wrt_eta_batch_masked)
                H_conc_wrt_eta_theta_list.append(H_conc_wrt_eta_theta_batch_masked)
                J_conc_wrt_theta_masked.append(J_conc_wrt_theta_batch_masked)
                T_conc_wrt_eta_list.append(T_conc_wrt_eta_batch_masked)
                T_conc_wrt_eta_eta_theta_list.append(T_conc_wrt_eta_eta_theta_batch_masked)

            elif use_exact_focei and compiled_2ndorder_augdyn_ivp_solver_novmap_arr is not None:
                solver_2nd = compiled_2ndorder_augdyn_ivp_solver_novmap_arr[i]
                if next_occ_teval_idx is not None and next_occ_teval_idx[i] is not None:
                    next_occ_teval_batch = next_occ_teval_idx[i]
                    occ_active_batch = subject_occ_active_status_per_ode[i]

                    def compute_active(operands):
                        t0, c, d, nxt_idx, occ_act = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc) = solver_2nd(t0, c, d, nxt_idx, occ_act)
                        return padded_pred_y, J_conc, H_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        z_H = {
                            'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                            'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                            'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                        }
                        return (z_pred, z_J, z_H, z_full_pred)

                    def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

                    (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
                else:
                    def compute_active(operands):
                        t0, c, d = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc, H_conc) = solver_2nd(t0, c, d)
                        return padded_pred_y, J_conc, H_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        z_H = {
                            'H_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i, n_eta_i)),
                            'H_conc_wrt_eta_theta': jnp.zeros((target_shape_y, n_eta_i, n_theta_i)),
                            'H_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i, n_theta_i)),
                        }
                        return (z_pred, z_J, z_H, z_full_pred)

                    def conditional_solve_fn(t0, c, d, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

                    (padded_pred_y_batch, J_conc_res_batch, H_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

                J_conc_wrt_eta_batch = J_conc_res_batch['J_conc_wrt_eta']
                J_conc_wrt_eta_batch_masked = jnp.where(mask_J_batch, J_conc_wrt_eta_batch, 0.0)
                J_conc_wrt_theta_batch = J_conc_res_batch['J_conc_wrt_theta']
                J_conc_wrt_theta_batch_masked = jnp.where(mask_y_batch[:, :, None], J_conc_wrt_theta_batch, 0.0)
                H_conc_wrt_eta_batch = H_conc_res_batch['H_conc_wrt_eta']
                H_conc_wrt_eta_batch_masked = jnp.where(mask_y_batch[:, :, None, None], H_conc_wrt_eta_batch, 0.0)
                H_conc_wrt_eta_theta_batch = H_conc_res_batch['H_conc_wrt_eta_theta']
                H_conc_wrt_eta_theta_batch_masked = jnp.where(mask_y_batch[:, :, None, None], H_conc_wrt_eta_theta_batch, 0.0)
                H_conc_wrt_eta_list.append(H_conc_wrt_eta_batch_masked)
                H_conc_wrt_eta_theta_list.append(H_conc_wrt_eta_theta_batch_masked)
                J_conc_wrt_theta_masked.append(J_conc_wrt_theta_batch_masked)
                T_conc_wrt_eta_list.append(None)
                T_conc_wrt_eta_eta_theta_list.append(None)
            else:
                solver_single = compiled_augdyn_ivp_solver_novmap_arr[i]

                if next_occ_teval_idx is not None and next_occ_teval_idx[i] is not None:
                    next_occ_teval_batch = next_occ_teval_idx[i]
                    occ_active_batch = subject_occ_active_status_per_ode[i]

                    def compute_active(operands):
                        t0, c, d, nxt_idx, occ_act = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc) = solver_single(t0, c, d, nxt_idx, occ_act)
                        return padded_pred_y, J_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        return (z_pred, z_J, z_full_pred)

                    def conditional_solve_fn(t0, c, d, nxt_idx, occ_act, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d, nxt_idx, occ_act))

                    (padded_pred_y_batch, J_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, next_occ_teval_batch, occ_active_batch, is_active_batch)
                else:
                    def compute_active(operands):
                        t0, c, d = operands
                        (padded_full_preds, padded_pred_y, J_full, J_conc) = solver_single(t0, c, d)
                        return padded_pred_y, J_conc, padded_full_preds

                    def compute_inactive(operands):
                        z_pred = jnp.zeros((target_shape_y,))
                        z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
                        z_J = {
                            'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                            'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
                        }
                        return (z_pred, z_J, z_full_pred)

                    def conditional_solve_fn(t0, c, d, active):
                        return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))

                    (padded_pred_y_batch, J_conc_res_batch, padded_full_preds_batch) = jax.vmap(
                        conditional_solve_fn, in_axes=(0, 0, 0, 0)
                    )(t0_batch, coeffs_batch, dose_batch, is_active_batch)

                J_conc_wrt_eta_batch = J_conc_res_batch['J_conc_wrt_eta']
                J_conc_wrt_eta_batch_masked = jnp.where(mask_J_batch, J_conc_wrt_eta_batch, 0.0)
                H_conc_wrt_eta_list.append(None)
                H_conc_wrt_eta_theta_list.append(None)
                J_conc_wrt_theta_masked.append(None)
                T_conc_wrt_eta_list.append(None)
                T_conc_wrt_eta_eta_theta_list.append(None)

        padded_full_preds.append(padded_full_preds_batch)

        masked_residuals_batch = jnp.where(mask_y_batch, y_batch - padded_pred_y_batch, 0.0)
        masked_residuals.append(masked_residuals_batch)

        pred_y_masked_batch = jnp.where(mask_y_batch,padded_pred_y_batch, 0.0)
        padded_pred_y.append(pred_y_masked_batch)

        J_conc_wrt_eta_masked.append(J_conc_wrt_eta_batch_masked)

        H_eta_wrt_eta_batch_masked = estimate_H_conc_wrt_eta(
            J = J_conc_wrt_eta_batch_masked,
            sigma2_add = sigma2_add_batch,
            sigma_prop = sigma_prop_batch,
            pred_y_masked = pred_y_masked_batch,
            H = H_conc_wrt_eta_masked,
            use_unsafe_curvature_grad = use_unsafe_curvature_grad,
            propagate_sigma2 = propagate_sigma2_arr[i],
            dR_df_fn = dR_df_arr[i],
        )
        H_eta_wrt_eta_masked_total += jnp.where(is_active_batch[:, None, None],
                                                 H_eta_wrt_eta_batch_masked,
                                                 0.0)

        ode_i_propagate_sigma2 = propagate_sigma2_arr[i]
        est_data_ll_fn = partial(
            estimate_data_likelihood_i,
            propagate_sigma2=ode_i_propagate_sigma2,
        )
        # Dynamic in_axes for vmap:
        # When errors are group-stratified, sigma is a 2D array (n_subjects, n_timepoints)
        # mapped per subject (in_axes=0). For scalar unstratified errors, it is broadcast
        # across all subjects (in_axes=None).
        in_axes_s2 = 0 if getattr(sigma2_add_batch, "ndim", 0) >= 2 else None
        in_axes_sp = 0 if getattr(sigma_prop_batch, "ndim", 0) >= 2 else None
        jittable_estimate_data_loss_batch = jax.vmap(
            est_data_ll_fn,
            in_axes=(0, 0, 0, in_axes_s2, in_axes_sp, None) # residuals, preds, mask, s2, sp, use_surrogate
        )

        loss_data_batch, neg2ll_scaler_batch = jittable_estimate_data_loss_batch(
            masked_residuals_batch,
            pred_y_masked_batch,
            mask_y_batch,
            sigma2_add_batch,
            sigma_prop_batch,
            use_surrogate_neg2ll
        )

        total_data_loss_i += jnp.where(is_active_batch, loss_data_batch, 0.0)
        total_neg2ll_scaler_i += jnp.where(is_active_batch, neg2ll_scaler_batch, 0.0)

    # Precompute outer inv_omega2 and log_det_omega2 once
    if omega2.shape[0] > 0:
        L_omega2, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
        identity_omega = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
        inv_omega2_outer = jax.scipy.linalg.cho_solve((L_omega2, True), identity_omega)
        log_det_omega2_outer = 2.0 * jnp.sum(jnp.log(jnp.diag(L_omega2)))
        omega2_cho_L = L_omega2
    else:
        L_omega2 = jnp.zeros((0, 0), dtype=omega2.dtype)
        inv_omega2_outer = jnp.zeros((0, 0), dtype=omega2.dtype)
        log_det_omega2_outer = 0.0
        omega2_cho_L = L_omega2

    # Step 4: Laplace curvature interaction penalty: sum_i ln|0.5*H_i + Omega^-1|
    if true_laplace:
        if len(H_conc_wrt_eta_list) == 0 or H_conc_wrt_eta_list[0] is None:
            raise ValueError("True Laplace requires 2nd-order sensitivities H_conc_wrt_eta.")
        if len(T_conc_wrt_eta_list) == 0 or T_conc_wrt_eta_list[0] is None:
            raise ValueError("True Laplace requires 3rd-order sensitivities T_conc_wrt_eta.")
        curvature_penalty, curvature_penalty_i = estimate_laplace_curvature_penalty_jacobi_batch(
            b_batch = b_i,
            subject_coeff_w_fe = subject_coeff_w_fe_unsafe,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            padded_y = padded_y,
            pred_y_masked_list = padded_pred_y,
            J_conc_wrt_eta_masked_list = J_conc_wrt_eta_masked,
            J_conc_wrt_theta_masked_list = J_conc_wrt_theta_masked,
            H_conc_wrt_eta_masked_list = H_conc_wrt_eta_list,
            H_conc_wrt_eta_theta_masked_list = H_conc_wrt_eta_theta_list,
            T_conc_wrt_eta_masked_list = T_conc_wrt_eta_list,
            T_conc_wrt_eta_eta_theta_masked_list = T_conc_wrt_eta_eta_theta_list,
            time_mask_y = time_mask_y,
            subject_ode_active_status = subject_ode_active_status,
            obs_error_group_idx_add_arr = obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr = obs_error_group_idx_prop_arr,
            propagate_sigma2_arr = propagate_sigma2_arr,
            dR_df_arr = dR_df_arr,
            dR_dsigma2_add_arr = dR_dsigma2_add_arr,
            dR_dsigma_prop_arr = dR_dsigma_prop_arr,
            d2R_df2_arr = d2R_df2_arr,
            d2R_df_dsigma2_add_arr = d2R_df_dsigma2_add_arr,
            d2R_df_dsigma_prop_arr = d2R_df_dsigma_prop_arr,
            d3R_df3_arr = d3R_df3_arr,
            d3R_df2_dsigma2_add_arr = d3R_df2_dsigma2_add_arr,
            d3R_df2_dsigma_prop_arr = d3R_df2_dsigma_prop_arr,
            eps_eig = 1e-6,
        )
    elif use_exact_focei:
        if (not estimate_b_i_bool) and (incoming_b_i is None):
            raise ValueError("Exact FOCE-I requires inner empirical Bayes estimates b_i.")
        if len(H_conc_wrt_eta_list) == 0 or H_conc_wrt_eta_list[0] is None:
            raise ValueError("Exact FOCE-I requires 2nd-order sensitivities H_conc_wrt_eta.")
        curvature_penalty, curvature_penalty_i = estimate_foce_curvature_penalty_jacobi_batch(
            b_batch = b_i,
            subject_coeff_w_fe = subject_coeff_w_fe_safe if bound_mode == "tanh" else subject_coeff_w_fe_unsafe,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
            omega2 = omega2,
            pred_y_masked_list = padded_pred_y,
            J_conc_wrt_eta_masked_list = J_conc_wrt_eta_masked,
            J_conc_wrt_theta_masked_list = J_conc_wrt_theta_masked,
            H_conc_wrt_eta_masked_list = H_conc_wrt_eta_list,
            H_conc_wrt_eta_theta_masked_list = H_conc_wrt_eta_theta_list,
            time_mask_y = time_mask_y,
            subject_ode_active_status = subject_ode_active_status,
            obs_error_group_idx_add_arr = obs_error_group_idx_add_arr,
            obs_error_group_idx_prop_arr = obs_error_group_idx_prop_arr,
            propagate_sigma2_arr = propagate_sigma2_arr,
            dR_df_arr = dR_df_arr,
            dR_dsigma2_add_arr = dR_dsigma2_add_arr,
            dR_dsigma_prop_arr = dR_dsigma_prop_arr,
            d2R_df2_arr = d2R_df2_arr,
            d2R_df_dsigma2_add_arr = d2R_df_dsigma2_add_arr,
            d2R_df_dsigma_prop_arr = d2R_df_dsigma_prop_arr,
            jitter = 1e-6,
        )
    else:
        curvature_penalty, curvature_penalty_i = jittable_estimate_curvature_penalty(
            all_hessians = H_eta_wrt_eta_masked_total,
            omega2 = omega2,
            n_subjects = n_subjects,
            inv_omega2 = inv_omega2_outer,
        )

    # Padded-slot isolation: subjects inactive across ALL ODEs contribute strictly 0.0
    # to every outer term (curvature, prior, log|Omega|, and invalid-state flags).
    any_ode_active_i = jnp.any(subject_ode_active_status, axis=-1)
    curvature_penalty_i = jnp.where(any_ode_active_i, curvature_penalty_i, 0.0)

    # Step 5: Prior penalty under N(0, Omega): b_i^T * Omega^-1 * b_i + ln|Omega|
    jittable_estimate_prior_loss_batch = jax.vmap(
        estimate_prior_loss_i,
        in_axes=(0, None, None, None, None)
    )

    log_det_omega_i, prior_penalty_i = jittable_estimate_prior_loss_batch(
        b_i, L_omega2, n_random_effects, inv_omega2_outer, log_det_omega2_outer
    )
    log_det_omega_i = jnp.where(any_ode_active_i, log_det_omega_i, 0.0)
    prior_penalty_i = jnp.where(any_ode_active_i, prior_penalty_i, 0.0)


    total_loss_i = (
        total_data_loss_i +
        log_det_omega_i +
        prior_penalty_i +
        curvature_penalty_i
                    )
    outer_step_is_unsafe = (outer_step_is_unsafe_before_eta | outer_step_is_unsafe_after_eta)
    is_unconverged_active_i = jnp.where(any_ode_active_i, is_unconverged_i, False)
    is_invalid_state_i = jnp.where(
        any_ode_active_i,
        ~jnp.isfinite(total_loss_i) | is_unconverged_active_i | outer_step_is_unsafe,
        False,
    )
    total_loss_i = jnp.where(any_ode_active_i, jnp.where(is_invalid_state_i, 1e12, total_loss_i), 0.0)
    total_loss = jnp.sum(total_loss_i)


    total_neg2ll_i = total_loss_i + total_neg2ll_scaler_i
    is_invalid_neg2ll_i = jnp.where(
        any_ode_active_i,
        ~jnp.isfinite(total_neg2ll_i) | is_unconverged_active_i | outer_step_is_unsafe,
        False,
    )
    total_neg2ll_i = jnp.where(any_ode_active_i, jnp.where(is_invalid_neg2ll_i, 1e12, total_neg2ll_i), 0.0)


    # Step 6: Combine loss components and evaluate regularization penalty
    pop_coeff_map = pop_coeff_unpack_map if pop_coeff_unpack_map is not None else ode_coeffs_idx_map
    regularized_loss, reg_penalty = objective_regularization_func(
        total_loss,
        log_pop_coeff = pop_coeff,
        pop_coeff_unpack_map = pop_coeff_map,
        omega2 = omega2,
        omega_unpack_map = omega_unpack_map,
        sigma2_add = sigma2_add,
        sigma_add_unpack_map = sigma_add_unpack_map,
        sigma_prop = sigma_prop,
        sigma_prop_unpack_map = sigma_prop_unpack_map,
        theta = theta,
        theta_unpack_map = theta_unpack_map,
        lambda_vec = lambda_vec,
    )

    total_neg2ll = jnp.sum(total_neg2ll_i)

    per_subject_loss = {
        'loss_i': total_loss_i,
        'neg2ll_i': total_neg2ll_i,
        'curvature_penalty_i': curvature_penalty_i,
        'prior_penalty_i': prior_penalty_i,
        'data_loss_i': total_data_loss_i,
        'log_det_omega_i': log_det_omega_i,
    }
    #jax.debug.print("Outer Loss Out val: {s}", s = neg2_ll_out)
    H_2M_i = (
        H_eta_wrt_eta_masked_total + 2.0 * inv_omega2_outer[None, :, :]
        if n_random_effects > 0
        else H_eta_wrt_eta_masked_total
    )
    H_eta_wrt_eta_masked_out = jnp.where(
        any_ode_active_i[:, None, None],
        H_2M_i,
        jnp.eye(n_random_effects, dtype=H_eta_wrt_eta_masked_total.dtype)[None, :, :],
    )

    value_out = {
        'outer_objective_loss':regularized_loss,
        'regularized_loss':regularized_loss,
        'unregularized_loss':total_loss,
        "regularization_penalty":reg_penalty[0],
        "regularization_bundle":reg_penalty,
        'outer_neg2ll':total_neg2ll,
        'b_i':b_i,
        'omega2':omega2,
        'omega2_inv':inv_omega2_outer,
        'sigma2_add':sigma2_add,
        'sigma_prop':sigma_prop,
        'pop_coeff':pop_coeff,
        'theta':theta,
        'data_contribution_i':data_contribution,
        'padded_pred_y':padded_pred_y,
        'masked_residuals':masked_residuals,
        'padded_full_preds':padded_full_preds,
        'model_coeffs_i':log_coeffs,
        'per_subject_loss':per_subject_loss,
        'J_conc_wrt_eta_masked':J_conc_wrt_eta_masked,
        'H_conc_wrt_eta_masked':H_conc_wrt_eta_masked,
        'H_eta_wrt_eta_masked':H_eta_wrt_eta_masked_out,
        'H_gn_data_masked':H_eta_wrt_eta_masked_total,
        'is_unconverged_i':is_unconverged_active_i,
        'is_invalid_state_i':is_invalid_state_i,
        'global_bad_state':jnp.any(is_invalid_state_i),
        'inner_num_steps':jnp.where(any_ode_active_i, inner_num_steps_i, 0),
        'T_conc_wrt_eta_masked':T_conc_wrt_eta_list,
        'T_conc_wrt_eta_eta_theta_masked':T_conc_wrt_eta_eta_theta_list,
        #'J_mask':J,


    }
    if use_jax_debug_print:
        jax.debug.print("""
iter_summary = {{
Raw Optimizer Proposals: {prop}

pop_coeffs: {pop_coeffs}

omega2: {omega2}

sigma_prop: {sigma_prop}

sigma2_add: {sigma2_add}

total_loss: {regularized_loss}

unregularized_loss: {unregularized_loss}

reg_penalty: {reg_penalty}

reg_penalties: {reg_penalties}

y:
{y}

pred_y:
{pred_y}
}}
""", regularized_loss = regularized_loss,
unregularized_loss = total_loss,
reg_penalty = reg_penalty[0],
reg_penalties = reg_penalty[1],
prop = raw_incoming_optimizer_vals,
pop_coeffs = pop_coeff,
omega2 = omega2,
sigma_prop = sigma_prop,
sigma2_add = sigma2_add,
pred_y = padded_pred_y_batch,
y = padded_y


)
    return regularized_loss, value_out


# Public aliases
FOCEiLoss = FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER


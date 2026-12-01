import warnings
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
from jaxtyping import Array, Float, Int
import jax
import jax.numpy as jnp
import numdifftools as nd
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult
from scipy.stats import norm as scipy_norm, t as scipy_t

from .jax_utils import LossStaticKwargs, UnpackerStaticKwargs, _eval_regularization_penalty_beta


def _compute_critical_value(
    ci_level: float,
    ci_dist: Literal["t", "z"],
    n_subjects: int,
    n_params: int,
    warn_on_clamp: bool = True,
) -> float:
    r"""Return critical quantile with Student-t df clamping and warning when N <= P."""
    alpha = 1.0 - ci_level
    if ci_dist == "t":
        raw_df = int(n_subjects) - int(n_params)
        if raw_df < 1 and warn_on_clamp:
            warnings.warn(
                f"Degrees of freedom n_subjects - n_params = {raw_df} <= 0 for Student-t interval; "
                "clamping df=1 (intervals may be unreliable when N <= P).",
                UserWarning,
                stacklevel=3,
            )
        return float(scipy_t.ppf(1.0 - alpha / 2.0, df=max(raw_df, 1)))
    return float(scipy_norm.ppf(1.0 - alpha / 2.0))


def _eval_exact_regularization_grad_and_hess(
    opt_params: jnp.ndarray,
    unpacker_static_kwargs: UnpackerStaticKwargs,
    jax_objective_function_predict: Optional[Callable] = None,
    loss_static_kwargs: Optional[LossStaticKwargs] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Compute exact prior penalty gradient and Hessian w.r.t. unconstrained optimizer parameters."""
    p_jax = jnp.asarray(opt_params, dtype=jnp.float64)
    n_params = int(p_jax.shape[0])
    if n_params == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    if loss_static_kwargs is not None:
        def reg_scalar_fn(p: jnp.ndarray) -> jnp.ndarray:
            return _eval_regularization_penalty_beta(
                opt_params=p,
                unpacker_static_kwargs=unpacker_static_kwargs,
                loss_static_kwargs=loss_static_kwargs,
            )
    elif jax_objective_function_predict is not None:
        def reg_scalar_fn(p: jnp.ndarray) -> jnp.ndarray:
            _, b = jax_objective_function_predict(p)
            return jnp.asarray(b["regularization_bundle"][0], dtype=jnp.float64)
    else:
        return np.zeros((n_params,), dtype=np.float64), np.zeros((n_params, n_params), dtype=np.float64)

    grad_reg = np.asarray(jax.grad(reg_scalar_fn)(p_jax), dtype=np.float64)
    H_reg = np.asarray(jax.hessian(reg_scalar_fn)(p_jax), dtype=np.float64)
    H_reg = 0.5 * (H_reg + H_reg.T)
    return grad_reg, H_reg


def _build_non_analytic_hessian_bundle(
    opt_params: Union[jnp.ndarray, np.ndarray],
    hessian_source: Literal["bfgs", "fd_exactJ", "fisher_information"],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    jax_objective_function_predict: Callable,
    compiled_value_and_grad_fn: Optional[Callable] = None,
    bfgs_inv_hess: Optional[Union[Float[Array, "n n"], np.ndarray]] = None,
    loss_static_kwargs: Optional[LossStaticKwargs] = None,
    fd_eps: Optional[float] = None,
    fit_success: Optional[bool] = None,
) -> Dict[str, Any]:
    r"""Construct an NLL-scale OuterHessianBundle for non-analytic curvature estimators.

    Notice that Observed Fisher ($\mathbf{R} = \tfrac{1}{2}\mathbf{H}_\beta$), Empirical Fisher /
    Outer Product of Gradients ($\mathbf{S} = \tfrac{1}{4} J^T J$), and Expected Fisher
    ($\mathcal{I} = \mathbb{E}[-\nabla^2 \ell]$) are distinct quantities:

    - ``'fd_exactJ'``: Finite-difference Jacobian of the compiled total gradient, subtracting exact
      prior regularization $\mathbf{H}_{\text{reg},\beta}$ so $\mathbf{H}_{\text{unreg},\beta}$ is isolated.
    - ``'bfgs'``: Inverts ``bfgs_inv_hess`` ($\approx \mathbf{H}_{\text{total},\beta}^{-1}$) and
      subtracts $\mathbf{H}_{\text{reg},\beta}$.
    - ``'fisher_information'``: **Empirical Fisher / Score Cross-Product (OPG / BHHH)** computed
      purely from 1st-order per-subject likelihood gradients $g_i = \tfrac{1}{2}\nabla_\beta \mathcal{L}_i$
      ($\mathbf{S}_{\text{unreg}} = \tfrac{1}{4} J^T J$), setting $\mathbf{H}_{\text{unreg},\beta} = \tfrac{1}{2} J^T J$
      so that $\mathbf{R} \approx \mathbf{S}$ under Bartlett's identity. It does **not** differentiate
      a second time or compute observation-level Gauss-Newton residuals.
    """
    p_jax = jnp.asarray(opt_params, dtype=jnp.float64)
    p_np = np.asarray(p_jax, dtype=np.float64)
    n_params = int(p_np.shape[0])

    def _per_subject_loss_fn(p: jnp.ndarray) -> jnp.ndarray:
        _, b = jax_objective_function_predict(p)
        return jnp.asarray(b["per_subject_loss"]["loss_i"], dtype=jnp.float64)

    grad_i_beta = np.asarray(jax.jacobian(_per_subject_loss_fn)(p_jax), dtype=np.float64)
    grad_unreg_beta = np.sum(grad_i_beta, axis=0)
    grad_reg_beta, H_reg_beta = _eval_exact_regularization_grad_and_hess(
        opt_params=p_jax,
        unpacker_static_kwargs=unpacker_static_kwargs,
        jax_objective_function_predict=jax_objective_function_predict,
        loss_static_kwargs=loss_static_kwargs,
    )

    if hessian_source == "fd_exactJ":
        if compiled_value_and_grad_fn is not None:
            def grad_wrapper(p_arr: np.ndarray) -> np.ndarray:
                _, g = compiled_value_and_grad_fn(jnp.asarray(p_arr, dtype=jnp.float64))
                return np.asarray(g, dtype=np.float64)
        else:
            def grad_wrapper(p_arr: np.ndarray) -> np.ndarray:
                g = jax.grad(lambda p: jax_objective_function_predict(p)[0])(
                    jnp.asarray(p_arr, dtype=jnp.float64)
                )
                return np.asarray(g, dtype=np.float64)

        jac_eval = (
            nd.Jacobian(grad_wrapper, step=float(fd_eps))
            if fd_eps is not None
            else nd.Jacobian(grad_wrapper)
        )
        H_total = np.asarray(jac_eval(p_np), dtype=np.float64)
        H_total = 0.5 * (H_total + H_total.T)
        H_unreg_beta = H_total - H_reg_beta
    elif hessian_source == "bfgs":
        if bfgs_inv_hess is None:
            raise ValueError(
                "bfgs_inv_hess must be provided when hessian_source='bfgs'. "
                "The active optimizer did not expose an inverse Hessian approximation."
            )
        if fit_success is False:
            warnings.warn(
                "Constructing BFGS outer Hessian bundle from an unconverged fit (fit_result.success=False); "
                "inverse Hessian approximation and asymptotic standard errors may be unreliable.",
                UserWarning,
                stacklevel=2,
            )
        sk_arr = getattr(bfgs_inv_hess, "sk", None)
        if sk_arr is not None and len(getattr(sk_arr, "shape", ())) >= 1 and int(sk_arr.shape[0]) == 0:
            warnings.warn(
                "BFGS inverse Hessian product has zero stored curvature pairs (sk.shape[0] == 0); "
                "todense() falls back to the identity matrix I_p (R = 0.5 * I_p). Consider using "
                "scipy-bfgs or hessian_source='analytic' instead.",
                UserWarning,
                stacklevel=2,
            )
        raw_inv = bfgs_inv_hess.todense() if hasattr(bfgs_inv_hess, "todense") else bfgs_inv_hess
        b_inv = np.asarray(raw_inv, dtype=np.float64)
        if b_inv.shape != (n_params, n_params):
            raise ValueError(
                f"Expected bfgs_inv_hess shape {(n_params, n_params)}, got {b_inv.shape}."
            )
        b_inv = 0.5 * (b_inv + b_inv.T)
        H_total_raw, _ = invert_hessian_robust(b_inv)
        H_total = np.asarray(H_total_raw, dtype=np.float64)
        H_total = 0.5 * (H_total + H_total.T)
        H_unreg_beta = H_total - H_reg_beta
    elif hessian_source == "fisher_information":
        # Empirical Fisher score product S_unreg = 0.25 * J^T J, and R_unreg = 0.5 * H_unreg
        H_unreg_beta = 0.5 * (grad_i_beta.T @ grad_i_beta)
        H_unreg_beta = 0.5 * (H_unreg_beta + H_unreg_beta.T)
    else:
        raise ValueError(
            f"Unsupported non-analytic hessian_source='{hessian_source}'. "
            "Expected 'bfgs', 'fd_exactJ', or 'fisher_information'."
        )

    H_beta = 0.5 * ((H_unreg_beta + H_reg_beta) + (H_unreg_beta + H_reg_beta).T)
    return {
        "H_beta": H_beta,
        "H_unreg_beta": 0.5 * (H_unreg_beta + H_unreg_beta.T),
        "H_reg_beta": H_reg_beta,
        "grad_i_beta": grad_i_beta,
        "grad_unreg_beta": grad_unreg_beta,
        "grad_reg_beta": grad_reg_beta,
        "hessian_source": hessian_source,
    }


def invert_hessian_robust(
    H: Union[Float[Array, "n n"], np.ndarray],
    indefinite_mode: Literal["pinv", "spectral_floor", "spectral_abs"] = "pinv",
) -> Tuple[Union[Float[Array, "n n"], np.ndarray], Literal["Cholesky", "SVD", "Failed"]]:
    r"""Invert a Hessian matrix using Jacobi-equilibrated Cholesky with robust SVD/spectral fallback.

    Sanitizes non-finite inputs, applies two-sided Jacobi equilibration
    $D = \operatorname{diag}(\sqrt{\max(|H_{kk}|, 10^{-12})})$, and attempts Cholesky
    factorization ($H_{\text{eq}} = L L^T$). When Cholesky fails or produces non-finite
    entries (indefinite or singular matrices), falls back according to `indefinite_mode`:
    - `'pinv'` (default): Moore-Penrose pseudo-inverse (`jnp.linalg.pinv`), preserving
      $\mathbf{R}^{-1}\mathbf{R} = I_P$ for nonsingular indefinite matrices without injecting
      eigendecomposition roundoff into SPD matrices.
    - `'spectral_floor'`: Floor eigenvalues of $\frac{1}{2}(H + H^T)$ at `1e-6`.
    - `'spectral_abs'`: Floor $|\lambda_k|$ at `1e-6`.

    Parameters
    ----------
    H : Union[Float[Array, "n n"], np.ndarray]
        Square Hessian curvature matrix of shape `(n, n)`.
    indefinite_mode : Literal["pinv", "spectral_floor", "spectral_abs"], default "pinv"
        Fallback inversion policy when equilibrated Cholesky is not positive definite.

    Returns
    -------
    Tuple[Union[Float[Array, "n n"], np.ndarray], Literal["Cholesky", "SVD", "Failed"]]
        - `H_inv`: Inverted (or pseudo-inverted) covariance matrix.
        - `method`: String tag indicating whether `'Cholesky'`, `'SVD'`, or `'Failed'` was used.
    """
    if indefinite_mode not in ("pinv", "spectral_floor", "spectral_abs"):
        raise ValueError(
            f"Unsupported indefinite_mode='{indefinite_mode}'. Expected 'pinv', 'spectral_floor', or 'spectral_abs'."
        )

    H_arr = jnp.asarray(H, dtype=jnp.float64)
    n = int(H_arr.shape[0])
    if n == 0:
        return jnp.zeros((0, 0), dtype=jnp.float64), "Cholesky"

    if not bool(jnp.all(jnp.isfinite(H_arr))):
        warnings.warn(
            "Hessian contains non-finite (NaN/Inf) entries; sanitizing before inversion.",
            UserWarning,
            stacklevel=2,
        )
        H_arr = jnp.nan_to_num(H_arr, nan=0.0, posinf=1e12, neginf=-1e12)

    H_sym = 0.5 * (H_arr + H_arr.T)
    diag_scale = jnp.sqrt(jnp.maximum(jnp.abs(jnp.diag(H_sym)), 1e-12))
    inv_d = 1.0 / diag_scale
    H_eq = (inv_d[:, None] * H_sym) * inv_d[None, :]
    H_eq = 0.5 * (H_eq + H_eq.T)

    # 1. Try Jacobi-equilibrated Cholesky factorization (fast, accurate for SPD matrices)
    c, lower = jax.scipy.linalg.cho_factor(H_eq, lower=True)
    H_eq_inv = jax.scipy.linalg.cho_solve((c, lower), jnp.eye(n, dtype=jnp.float64))
    H_inv = (inv_d[:, None] * H_eq_inv) * inv_d[None, :]
    if bool(jnp.all(jnp.isfinite(H_inv))) and bool(jnp.all(jnp.diag(c) > 1e-15)):
        return 0.5 * (H_inv + H_inv.T), "Cholesky"

    # 2. Fallback for indefinite or ill-conditioned matrices
    warnings.warn(
        f"Hessian is not Positive Definite (or Cholesky produced non-finite entries). "
        f"Falling back to {indefinite_mode}.",
        UserWarning,
        stacklevel=2,
    )
    if indefinite_mode == "pinv":
        H_inv_fb = jnp.linalg.pinv(H_arr)
    else:
        evals, V = jnp.linalg.eigh(H_sym)
        if indefinite_mode == "spectral_floor":
            safe_evals = jnp.maximum(evals, 1e-6)
        else:
            safe_evals = jnp.maximum(jnp.abs(evals), 1e-6)
        H_inv_fb = (V / safe_evals) @ V.T
        H_inv_fb = 0.5 * (H_inv_fb + H_inv_fb.T)

    if bool(jnp.all(jnp.isfinite(H_inv_fb))):
        return H_inv_fb, "SVD"

    # 3. If fallback also fails, return NaNs
    warnings.warn(
        "Both Jacobi-equilibrated Cholesky and fallback inversion failed to produce a finite inverse Hessian. "
        "Standard errors and CIs will be undefined (NaN).",
        UserWarning,
        stacklevel=2,
    )
    return jnp.full_like(H_arr, jnp.nan), "Failed"


def _get_param_slice_or_idx(src_vec: jnp.ndarray, idx_spec: Any) -> jnp.ndarray:
    """Safely slice or index a 1D JAX parameter vector."""
    if idx_spec is None:
        return jnp.zeros((0,), dtype=src_vec.dtype)
    if isinstance(idx_spec, tuple):
        if len(idx_spec) == 2 and isinstance(idx_spec[0], (int, np.integer)) and isinstance(idx_spec[1], (int, np.integer)):
            if idx_spec[1] > idx_spec[0]:
                return src_vec[idx_spec[0]:idx_spec[1]]
            return jnp.zeros((0,), dtype=src_vec.dtype)
        elif len(idx_spec) == 1:
            return src_vec[idx_spec[0]]
        else:
            return src_vec[idx_spec]
    return src_vec[idx_spec]


def _set_param_slice_or_idx(target_vec: jnp.ndarray, idx_spec: Any, val: jnp.ndarray) -> jnp.ndarray:
    """Safely update a slice or indexed position in a 1D JAX parameter vector."""
    if idx_spec is None:
        return target_vec
    if isinstance(idx_spec, tuple):
        if len(idx_spec) == 2 and isinstance(idx_spec[0], (int, np.integer)) and isinstance(idx_spec[1], (int, np.integer)):
            if idx_spec[1] > idx_spec[0]:
                return target_vec.at[idx_spec[0]:idx_spec[1]].set(val)
            return target_vec
        elif len(idx_spec) == 1:
            return target_vec.at[idx_spec[0]].set(val)
        else:
            return target_vec.at[idx_spec].set(val)
    return target_vec.at[idx_spec].set(val)


def unpack_natural_param_vector_jax(
    opt_params: Float[Array, "n_opt_params"],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    pop_scale: Literal["natural", "log"] = "natural",
    omega_scale: Literal["sd_corr", "variance", "log_chol"] = "sd_corr",
    sigma_scale: Literal["sd", "variance", "log"] = "sd",
) -> Float[Array, "n_opt_params"]:
    r"""Pure JAX differentiable bijection mapping unconstrained optimizer parameters $\beta$ to natural parameters $\phi(\beta)$.

    Enables automatic forward-mode differentiation (`jax.jacfwd`, `jax.hessian`) to evaluate the exact
    transformation Jacobian $J_{\phi/\beta} = \partial \phi / \partial \beta$ and curvature tensor
    $K_{\phi/\beta} = \partial^2 \phi / \partial \beta^2$ across all population, random-effect, and residual
    error parameterizations.

    Parameters
    ----------
    opt_params : Float[Array, "n_opt_params"]
        Active unconstrained optimizer proposals $\beta$.
    unpacker_static_kwargs : UnpackerStaticKwargs
        Static unpacking configurations (slice indices, scaling factors, fixed parameter masks).
    pop_scale : Literal["natural", "log"], default="natural"
        Target scale for structural population parameters: `'natural'` ($\exp(z)$) or `'log'` ($z$).
    omega_scale : Literal["sd_corr", "variance", "log_chol"], default="sd_corr"
        Target scale for random effect covariances:
        - `'sd_corr'`: Standard deviations $\omega_k$ and off-diagonal correlations $\rho_{kl}$.
        - `'variance'`: Covariances $\Omega_{kl} = [L L^T]_{kl}$ matching NONMEM/nlmixr2 covariance scale.
        - `'log_chol'`: Raw unconstrained lower Cholesky parameters.
    sigma_scale : Literal["sd", "variance", "log"], default="sd"
        Target scale for residual errors:
        - `'sd'`: Standard deviations $\sigma$ (matching NiceODE `frs_params` and nlmixr2 `add.sd`/`prop.err`).
        - `'variance'`: Variances $\sigma^2$.
        - `'log'`: Raw log standard deviations $\ln(\sigma)$.

    Returns
    -------
    Float[Array, "n_opt_params"]
        Transformed active parameters $\phi(\beta)$ corresponding to active optimizer indices.
    """
    if len(opt_params) == 0:
        return jnp.zeros((0,), dtype=opt_params.dtype)

    total_n_params = unpacker_static_kwargs["total_n_params"]
    opt_idx = unpacker_static_kwargs["opt_params_combined_params_idx"]
    fixed_idx = unpacker_static_kwargs.get("fixed_params_combined_params_idx", None)
    fixed_params = unpacker_static_kwargs.get("fixed_params", None)
    scaling_factor = unpacker_static_kwargs.get("scaling_factor", 1.0)
    if scaling_factor is None:
        scaling_factor = 1.0
    init_params = unpacker_static_kwargs.get("init_params_for_scaling", None)

    combined_params = jnp.zeros(total_n_params, dtype=opt_params.dtype)
    combined_params = combined_params.at[opt_idx].set(opt_params)
    if fixed_idx is not None and fixed_params is not None and len(fixed_idx) > 0:
        combined_params = combined_params.at[fixed_idx].set(fixed_params)

    params = combined_params * scaling_factor
    if init_params is not None:
        params = params + init_params

    params_idx = unpacker_static_kwargs["params_idx"]

    # 1. Population parameters
    pop_slice = _get_param_slice_or_idx(params, params_idx.pop)
    pop_is_log = unpacker_static_kwargs.get("pop_is_log_transformed", True)
    if pop_scale == "natural":
        if isinstance(pop_is_log, (bool, np.bool_)):
            phi_pop = jnp.exp(pop_slice) if pop_is_log else pop_slice
        else:
            phi_pop = jnp.where(jnp.asarray(pop_is_log), jnp.exp(pop_slice), pop_slice)
    elif pop_scale == "log":
        if isinstance(pop_is_log, (bool, np.bool_)):
            phi_pop = pop_slice if pop_is_log else jnp.log(jnp.clip(pop_slice, 1e-12))
        else:
            phi_pop = jnp.where(jnp.asarray(pop_is_log), pop_slice, jnp.log(jnp.clip(pop_slice, 1e-12)))
    else:
        raise ValueError(f"Unknown pop_scale: {pop_scale}")

    # 2. Additive and Proportional Residual Errors
    use_additive_sigma = unpacker_static_kwargs.get("use_additive_sigma", False)
    use_proportional_sigma = unpacker_static_kwargs.get("use_proportional_sigma", False)
    opt_sigma_log = unpacker_static_kwargs.get("optimize_sigma_on_log_scale", True)

    if use_additive_sigma and params_idx.sigma_add is not None:
        raw_sigma_add = _get_param_slice_or_idx(params, params_idx.sigma_add)
        if sigma_scale == "sd":
            phi_sigma_add = jnp.exp(raw_sigma_add) if opt_sigma_log else raw_sigma_add
        elif sigma_scale == "variance":
            phi_sigma_add = jnp.exp(2.0 * raw_sigma_add) if opt_sigma_log else (raw_sigma_add ** 2)
        elif sigma_scale == "log":
            phi_sigma_add = raw_sigma_add if opt_sigma_log else jnp.log(jnp.clip(raw_sigma_add, 1e-12))
        else:
            raise ValueError(f"Unknown sigma_scale: {sigma_scale}")
    else:
        phi_sigma_add = jnp.zeros((0,), dtype=params.dtype)

    if use_proportional_sigma and params_idx.sigma_prop is not None:
        raw_sigma_prop = _get_param_slice_or_idx(params, params_idx.sigma_prop)
        if sigma_scale == "sd":
            phi_sigma_prop = jnp.exp(raw_sigma_prop) if opt_sigma_log else raw_sigma_prop
        elif sigma_scale == "variance":
            phi_sigma_prop = jnp.exp(2.0 * raw_sigma_prop) if opt_sigma_log else (raw_sigma_prop ** 2)
        elif sigma_scale == "log":
            phi_sigma_prop = raw_sigma_prop if opt_sigma_log else jnp.log(jnp.clip(raw_sigma_prop, 1e-12))
        else:
            raise ValueError(f"Unknown sigma_scale: {sigma_scale}")
    else:
        phi_sigma_prop = jnp.zeros((0,), dtype=params.dtype)

    # 3. Between-Subject Random Effects (Omega)
    raw_omega = _get_param_slice_or_idx(params, params_idx.omega)
    use_full_omega = unpacker_static_kwargs.get("use_full_omega", False)
    omega_lower_chol_idx = unpacker_static_kwargs.get("omega_lower_chol_idx", None)
    omega_diag_size = unpacker_static_kwargs.get("omega_diag_size", 0)
    opt_omega_log = unpacker_static_kwargs.get("optimize_omega_on_log_scale", True)

    if (
        use_full_omega
        and omega_lower_chol_idx is not None
        and omega_diag_size is not None
        and omega_diag_size > 0
    ):
        rows, cols = omega_lower_chol_idx[0], omega_lower_chol_idx[1]
        rows_arr = jnp.asarray(rows, dtype=jnp.int32)
        cols_arr = jnp.asarray(cols, dtype=jnp.int32)
        omega_lchol = jnp.zeros((omega_diag_size, omega_diag_size), dtype=opt_params.dtype)
        omega_lchol = omega_lchol.at[rows_arr, cols_arr].set(raw_omega)
        diag_entries = jnp.diag(omega_lchol)
        if opt_omega_log:
            diag_entries = jnp.exp(diag_entries)
        omega_lchol = omega_lchol.at[jnp.diag_indices(omega_diag_size)].set(diag_entries)
        omega2 = omega_lchol @ omega_lchol.T

        if omega_scale == "variance":
            phi_omega = omega2[rows_arr, cols_arr]
        elif omega_scale == "sd_corr":
            omega_sd = jnp.sqrt(jnp.maximum(jnp.diag(omega2), 1e-30))
            sd_outer = jnp.outer(omega_sd, omega_sd)
            corr_mat = omega2 / sd_outer
            M = corr_mat.at[jnp.diag_indices(omega_diag_size)].set(omega_sd)
            phi_omega = M[rows_arr, cols_arr]
        elif omega_scale == "log_chol":
            phi_omega = raw_omega
        else:
            raise ValueError(f"Unknown omega_scale: {omega_scale}")
    else:
        if omega_scale == "sd_corr":
            phi_omega = jnp.exp(raw_omega) if opt_omega_log else raw_omega
        elif omega_scale == "variance":
            phi_omega = jnp.exp(2.0 * raw_omega) if opt_omega_log else (raw_omega ** 2)
        elif omega_scale == "log_chol":
            phi_omega = raw_omega
        else:
            raise ValueError(f"Unknown omega_scale: {omega_scale}")

    # 4. Inter-Occasion Random Effects (Omega IOV)
    if (
        hasattr(params_idx, "omega_iov")
        and params_idx.omega_iov is not None
        and params_idx.omega_iov[1] > params_idx.omega_iov[0]
    ):
        raw_omega_iov = _get_param_slice_or_idx(params, params_idx.omega_iov)
        if omega_scale == "sd_corr":
            phi_omega_iov = jnp.exp(raw_omega_iov) if opt_omega_log else raw_omega_iov
        elif omega_scale == "variance":
            phi_omega_iov = jnp.exp(2.0 * raw_omega_iov) if opt_omega_log else (raw_omega_iov ** 2)
        elif omega_scale == "log_chol":
            phi_omega_iov = raw_omega_iov
        else:
            raise ValueError(f"Unknown omega_scale: {omega_scale}")
    else:
        phi_omega_iov = jnp.zeros((0,), dtype=params.dtype)

    # 5. Covariate Fixed Effects (Theta)
    if (
        hasattr(params_idx, "theta")
        and params_idx.theta is not None
        and params_idx.theta[1] > params_idx.theta[0]
    ):
        phi_theta = _get_param_slice_or_idx(params, params_idx.theta)
    else:
        phi_theta = jnp.zeros((0,), dtype=params.dtype)

    # Assemble full natural vector
    full_natural = jnp.zeros(total_n_params, dtype=opt_params.dtype)
    full_natural = _set_param_slice_or_idx(full_natural, params_idx.pop, phi_pop)
    if use_additive_sigma and params_idx.sigma_add is not None:
        full_natural = _set_param_slice_or_idx(full_natural, params_idx.sigma_add, phi_sigma_add)
    if use_proportional_sigma and params_idx.sigma_prop is not None:
        full_natural = _set_param_slice_or_idx(full_natural, params_idx.sigma_prop, phi_sigma_prop)
    if params_idx.omega[1] > params_idx.omega[0]:
        full_natural = _set_param_slice_or_idx(full_natural, params_idx.omega, phi_omega)
    if (
        hasattr(params_idx, "omega_iov")
        and params_idx.omega_iov is not None
        and params_idx.omega_iov[1] > params_idx.omega_iov[0]
    ):
        full_natural = _set_param_slice_or_idx(full_natural, params_idx.omega_iov, phi_omega_iov)
    if (
        hasattr(params_idx, "theta")
        and params_idx.theta is not None
        and params_idx.theta[1] > params_idx.theta[0]
    ):
        full_natural = _set_param_slice_or_idx(full_natural, params_idx.theta, phi_theta)

    return full_natural[opt_idx]


def _get_active_param_domain_types(
    unpacker_static_kwargs: UnpackerStaticKwargs,
    pop_scale: Literal["natural", "log"] = "natural",
    omega_scale: Literal["sd_corr", "variance", "log_chol"] = "sd_corr",
    sigma_scale: Literal["sd", "variance", "log"] = "sd",
) -> List[Literal["positive", "correlation", "unconstrained"]]:
    """Determine parameter domain type ('positive', 'correlation', 'unconstrained') for each active parameter."""
    total_n_params = unpacker_static_kwargs["total_n_params"]
    opt_idx = unpacker_static_kwargs["opt_params_combined_params_idx"]
    params_idx = unpacker_static_kwargs["params_idx"]
    use_full_omega = unpacker_static_kwargs.get("use_full_omega", False)
    omega_lower_chol_idx = unpacker_static_kwargs.get("omega_lower_chol_idx", None)

    domain_types: List[Literal["positive", "correlation", "unconstrained"]] = ["unconstrained"] * total_n_params

    # 1. Pop
    pop_dom: Literal["positive", "correlation", "unconstrained"] = "positive" if pop_scale == "natural" else "unconstrained"
    for i in range(params_idx.pop[0], params_idx.pop[1]):
        domain_types[i] = pop_dom

    # 2. Sigma add
    if unpacker_static_kwargs.get("use_additive_sigma", False) and params_idx.sigma_add is not None:
        sig_add_dom: Literal["positive", "correlation", "unconstrained"] = "positive" if sigma_scale in ("sd", "variance") else "unconstrained"
        s_add = params_idx.sigma_add
        if isinstance(s_add, tuple) and len(s_add) == 2 and isinstance(s_add[0], (int, np.integer)):
            for i in range(s_add[0], s_add[1]):
                domain_types[i] = sig_add_dom
        else:
            arr_indices = s_add[0] if (isinstance(s_add, tuple) and len(s_add) == 1) else s_add
            for i in np.asarray(arr_indices).flatten():
                domain_types[int(i)] = sig_add_dom

    # 3. Sigma prop
    if unpacker_static_kwargs.get("use_proportional_sigma", False) and params_idx.sigma_prop is not None:
        sig_prop_dom: Literal["positive", "correlation", "unconstrained"] = "positive" if sigma_scale in ("sd", "variance") else "unconstrained"
        s_prop = params_idx.sigma_prop
        if isinstance(s_prop, tuple) and len(s_prop) == 2 and isinstance(s_prop[0], (int, np.integer)):
            for i in range(s_prop[0], s_prop[1]):
                domain_types[i] = sig_prop_dom
        else:
            arr_indices = s_prop[0] if (isinstance(s_prop, tuple) and len(s_prop) == 1) else s_prop
            for i in np.asarray(arr_indices).flatten():
                domain_types[int(i)] = sig_prop_dom

    # 4. Omega
    omega_start, omega_end = params_idx.omega[0], params_idx.omega[1]
    if use_full_omega and omega_lower_chol_idx is not None:
        rows, cols = omega_lower_chol_idx[0], omega_lower_chol_idx[1]
        for k, (r, c) in enumerate(zip(rows, cols)):
            idx = omega_start + k
            if idx < total_n_params:
                if r == c:
                    domain_types[idx] = "positive" if omega_scale in ("sd_corr", "variance") else "unconstrained"
                else:
                    domain_types[idx] = "correlation" if omega_scale == "sd_corr" else "unconstrained"
    else:
        om_dom: Literal["positive", "correlation", "unconstrained"] = "positive" if omega_scale in ("sd_corr", "variance") else "unconstrained"
        for i in range(omega_start, omega_end):
            domain_types[i] = om_dom

    # 5. Omega IOV
    if (
        hasattr(params_idx, "omega_iov")
        and params_idx.omega_iov is not None
        and params_idx.omega_iov[1] > params_idx.omega_iov[0]
    ):
        om_iov_dom: Literal["positive", "correlation", "unconstrained"] = "positive" if omega_scale in ("sd_corr", "variance") else "unconstrained"
        for i in range(params_idx.omega_iov[0], params_idx.omega_iov[1]):
            domain_types[i] = om_iov_dom

    return [domain_types[int(i)] for i in np.asarray(opt_idx)]


def compute_reparameterization_derivatives(
    opt_params: Float[Array, "n_opt_params"],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    pop_scale: Literal["natural", "log"] = "natural",
    omega_scale: Literal["sd_corr", "variance", "log_chol"] = "sd_corr",
    sigma_scale: Literal["sd", "variance", "log"] = "sd",
) -> Dict[str, jnp.ndarray]:
    r"""Compute natural parameters $\phi(\beta)$, Jacobian $J_{\phi/\beta}$, and Hessian curvature tensor $K_{\phi/\beta}$ via JAX AD.

    Parameters
    ----------
    opt_params : Float[Array, "n_opt_params"]
        Unconstrained active parameters $\beta$.
    unpacker_static_kwargs : UnpackerStaticKwargs
        Static unpacking configurations.

    Returns
    -------
    Dict[str, jnp.ndarray]
        - `'phi'`: Natural parameters of shape `(P,)`.
        - `'J_phi_beta'`: Jacobian matrix $\partial \phi / \partial \beta$ of shape `(P, P)`.
        - `'K_phi_beta'`: Second-order curvature tensor $\partial^2 \phi / \partial \beta^2$ of shape `(P, P, P)`.
    """
    p_jax = jnp.asarray(opt_params, dtype=jnp.float64)
    P = p_jax.shape[0]
    if P == 0:
        return {
            "phi": jnp.zeros((0,), dtype=jnp.float64),
            "J_phi_beta": jnp.zeros((0, 0), dtype=jnp.float64),
            "K_phi_beta": jnp.zeros((0, 0, 0), dtype=jnp.float64),
        }

    def map_fn(p: jnp.ndarray) -> jnp.ndarray:
        return unpack_natural_param_vector_jax(
            opt_params=p,
            unpacker_static_kwargs=unpacker_static_kwargs,
            pop_scale=pop_scale,
            omega_scale=omega_scale,
            sigma_scale=sigma_scale,
        )

    phi = map_fn(p_jax)
    jac_fn = jax.jacfwd(map_fn)
    J_phi_beta = jac_fn(p_jax)
    K_phi_beta = jax.jacfwd(jac_fn)(p_jax)

    return {
        "phi": phi,
        "J_phi_beta": J_phi_beta,
        "K_phi_beta": K_phi_beta,
    }


def transform_hessian_beta_to_phi(
    H_beta: Float[Array, "n p"],
    grad_beta: Float[Array, "n"],
    J_phi_beta: Float[Array, "n p"],
    K_phi_beta: Float[Array, "n p p"],
    include_grad_curvature_term: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    r"""Transform unconstrained gradient and Hessian $(\nabla_\beta f, \mathbf{H}_\beta)$ to natural space $(\nabla_\phi f, \mathbf{H}_\phi)$ via Eq. 21.

    Evaluates:
    $$\nabla_\phi f = J_{\phi/\beta}^{-T} \nabla_\beta f$$
    $$\mathbf{H}_\phi = J_{\phi/\beta}^{-T} \left( \mathbf{H}_\beta - \sum_{m=1}^P (\nabla_\phi f)_m K_{\phi/\beta, m} \right) J_{\phi/\beta}^{-1}$$

    Parameters
    ----------
    H_beta : Float[Array, "n p"]
        Unconstrained Hessian $\mathbf{H}_\beta = \partial^2 f / \partial \beta^2$.
    grad_beta : Float[Array, "n"]
        Unconstrained gradient $\nabla_\beta f = \partial f / \partial \beta$.
    J_phi_beta : Float[Array, "n p"]
        Reparameterization Jacobian $J_{\phi/\beta} = \partial \phi / \partial \beta$.
    K_phi_beta : Float[Array, "n p p"]
        Reparameterization curvature tensor $K_{\phi/\beta} = \partial^2 \phi / \partial \beta^2$.
    include_grad_curvature_term : bool, default=True
        Whether to include the second-order transformation curvature correction $\sum_m (\nabla_\phi f)_m K_m$.

    Returns
    -------
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]
        - `H_phi`: Natural-scale Hessian $\mathbf{H}_\phi$ of shape `(P, P)`.
        - `grad_phi`: Natural-scale gradient $\nabla_\phi f$ of shape `(P,)`.
        - `J_beta_phi`: Inverse Jacobian $J_{\beta/\phi} = J_{\phi/\beta}^{-1}$ of shape `(P, P)`.
    """
    H_b = jnp.asarray(H_beta, dtype=jnp.float64)
    g_b = jnp.asarray(grad_beta, dtype=jnp.float64)
    J = jnp.asarray(J_phi_beta, dtype=jnp.float64)
    K = jnp.asarray(K_phi_beta, dtype=jnp.float64)

    P = H_b.shape[0]
    if P == 0:
        return (
            jnp.zeros((0, 0), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0, 0), dtype=jnp.float64),
        )

    J_beta_phi = jnp.linalg.solve(J, jnp.eye(P, dtype=jnp.float64))
    svals = jnp.linalg.svd(J, compute_uv=False)
    is_ill_cond = (svals.size > 0) and (
        float(jnp.min(svals)) < 1e-10 * max(float(jnp.max(svals)), 1e-30)
    )
    if (not bool(jnp.all(jnp.isfinite(J_beta_phi)))) or is_ill_cond:
        warnings.warn(
            "Reparameterization Jacobian J_{phi/beta} is singular or ill-conditioned; "
            "falling back to SVD pseudo-inverse (rcond=1e-10).",
            UserWarning,
            stacklevel=2,
        )
        J_beta_phi = jnp.linalg.pinv(J, rtol=1e-10)

    grad_phi = J_beta_phi.T @ g_b

    if include_grad_curvature_term and len(grad_phi) > 0:
        C_beta = jnp.tensordot(grad_phi, K, axes=(0, 0))
    else:
        C_beta = jnp.zeros_like(H_b)

    H_diff = H_b - C_beta
    H_phi = J_beta_phi.T @ H_diff @ J_beta_phi
    H_phi = 0.5 * (H_phi + H_phi.T)

    return H_phi, grad_phi, J_beta_phi


def transform_hessian_phi_to_beta(
    H_phi: Float[Array, "n p"],
    grad_phi: Float[Array, "n"],
    J_phi_beta: Float[Array, "n p"],
    K_phi_beta: Float[Array, "n p p"],
    include_grad_curvature_term: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    r"""Transform natural-space gradient and Hessian $(\nabla_\phi f, \mathbf{H}_\phi)$ to unconstrained $(\nabla_\beta f, \mathbf{H}_\beta)$ via Eq. 21.

    Evaluates (van de Beek et al. 2026, Eq. 21):
    $$\nabla_\beta f = J_{\phi/\beta}^T \nabla_\phi f$$
    $$\mathbf{H}_\beta = J_{\phi/\beta}^T \mathbf{H}_\phi J_{\phi/\beta} + \sum_{m=1}^P (\nabla_\phi f)_m K_{\phi/\beta, m}$$

    Parameters
    ----------
    H_phi : Float[Array, "n p"]
        Natural-scale Hessian $\mathbf{H}_\phi = \partial^2 f / \partial \phi^2$.
    grad_phi : Float[Array, "n"]
        Natural-scale gradient $\nabla_\phi f = \partial f / \partial \phi$.
    J_phi_beta : Float[Array, "n p"]
        Reparameterization Jacobian $J_{\phi/\beta} = \partial \phi / \partial \beta$.
    K_phi_beta : Float[Array, "n p p"]
        Reparameterization curvature tensor $K_{\phi/\beta} = \partial^2 \phi / \partial \beta^2$.
    include_grad_curvature_term : bool, default=True
        Whether to include the second-order curvature tensor term $\sum_m (\nabla_\phi f)_m K_m$.

    Returns
    -------
    Tuple[jnp.ndarray, jnp.ndarray]
        - `H_beta`: Unconstrained Hessian $\mathbf{H}_\beta$ of shape `(P, P)`.
        - `grad_beta`: Unconstrained gradient $\nabla_\beta f$ of shape `(P,)`.
    """
    H_p = jnp.asarray(H_phi, dtype=jnp.float64)
    g_p = jnp.asarray(grad_phi, dtype=jnp.float64)
    J = jnp.asarray(J_phi_beta, dtype=jnp.float64)
    K = jnp.asarray(K_phi_beta, dtype=jnp.float64)

    P = H_p.shape[0]
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.float64), jnp.zeros((0,), dtype=jnp.float64)

    grad_beta = J.T @ g_p

    if include_grad_curvature_term and len(g_p) > 0:
        C_beta = jnp.tensordot(g_p, K, axes=(0, 0))
    else:
        C_beta = jnp.zeros_like(H_p)

    H_beta = J.T @ H_p @ J + C_beta
    H_beta = 0.5 * (H_beta + H_beta.T)

    return H_beta, grad_beta


def compute_correlation_matrix(cov_matrix: Union[jnp.ndarray, np.ndarray]) -> np.ndarray:
    r"""Compute parameter correlation matrix $\mathbf{C}_{mn} = \mathbf{V}_{mn} / \sqrt{\mathbf{V}_{mm} \mathbf{V}_{nn}}$.

    Parameters
    ----------
    cov_matrix : Union[jnp.ndarray, np.ndarray]
        Covariance matrix $\mathbf{V}$ of shape `(P, P)`.

    Returns
    -------
    np.ndarray
        Correlation matrix with unit diagonal and elements bounded in `[-1.0, 1.0]`.
    """
    V = np.asarray(cov_matrix, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] != V.shape[1]:
        raise ValueError(f"cov_matrix must be square 2D, got shape {V.shape}")
    P = V.shape[0]
    if P == 0:
        return np.zeros((0, 0), dtype=np.float64)
    V_sym = 0.5 * (V + V.T)
    diag = np.diag(V_sym)
    max_diag = float(np.nanmax(np.abs(diag))) if np.any(np.isfinite(diag)) else 0.0
    # Zero Fisher / bound-clamped parameters inverted via SVD pinv retain O(eps_mach^2) ~ 1e-32..1e-28
    # diagonal roundoff and O(eps_mach) ~ 1e-15 off-diagonal roundoff; treat sub-noise variances as
    # undefined (NaN) so compute_correlation_matrix does not emit spurious +-1.0 correlations.
    var_floor = max(1e-24, 1e-24 * max_diag)
    sd = np.sqrt(np.maximum(diag, 0.0))
    sd_outer = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = V_sym / sd_outer
    valid_diag = np.isfinite(diag) & (diag > var_floor)
    for i in range(P):
        if valid_diag[i]:
            C[i, i] = 1.0
        else:
            C[i, :] = np.nan
            C[:, i] = np.nan
    np.clip(C, -1.0, 1.0, out=C)
    return C


def compute_hessian_conditioning(
    R_matrix: Union[jnp.ndarray, np.ndarray],
    collinearity_threshold: float = 1e3,
) -> Dict[str, Any]:
    r"""Compute eigenvalues, condition number $\kappa(\mathbf{R}) = \lambda_{\max} / \lambda_{\min}$, and collinearity flag.

    Parameters
    ----------
    R_matrix : Union[jnp.ndarray, np.ndarray]
        Information or Hessian matrix $\mathbf{R}$ of shape `(P, P)`.
    collinearity_threshold : float, default=1e3
        Threshold above which $\kappa(\mathbf{R})$ triggers a collinearity warning.

    Returns
    -------
    Dict[str, Any]
        Dictionary with keys `'eigenvalues'`, `'min_eigenvalue'`, `'max_eigenvalue'`,
        `'condition_number'`, `'is_positive_definite'`, and `'collinearity_warning'`.
    """
    R = np.asarray(R_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"R_matrix must be square 2D, got shape {R.shape}")
    P = R.shape[0]
    if P == 0:
        return {
            "eigenvalues": np.zeros((0,), dtype=np.float64),
            "min_eigenvalue": np.nan,
            "max_eigenvalue": np.nan,
            "condition_number": 1.0,
            "is_positive_definite": True,
            "collinearity_warning": False,
        }
    R_sym = 0.5 * (R + R.T)
    try:
        eigvals = np.linalg.eigvalsh(R_sym)
        eigvals = np.sort(eigvals)
    except Exception:
        eigvals = np.full(P, np.nan, dtype=np.float64)

    is_pd = bool(np.all(np.isfinite(eigvals)) and (eigvals[0] > 0.0))
    if is_pd:
        cond = float(eigvals[-1] / max(eigvals[0], 1e-15))
    else:
        cond = float(np.inf)

    collinear = bool((not is_pd) or (cond > collinearity_threshold))
    return {
        "eigenvalues": eigvals,
        "min_eigenvalue": float(eigvals[0]) if len(eigvals) > 0 else np.nan,
        "max_eigenvalue": float(eigvals[-1]) if len(eigvals) > 0 else np.nan,
        "condition_number": cond,
        "is_positive_definite": is_pd,
        "collinearity_warning": collinear,
    }


def decompose_prior_spectral_shift(
    hessian_bundle: Dict[str, Any],
    collinearity_threshold: float = 1e3,
) -> Dict[str, Any]:
    r"""Decompose total Observed Fisher spectrum into data vs. prior-regularization terms.

    Computes $\mathbf{R}_{\text{data}} = \tfrac{1}{2}\mathbf{H}_{\text{unreg},\beta}$,
    $\mathbf{R}_{\text{reg}} = \tfrac{1}{2}\mathbf{H}_{\text{reg},\beta}$, and
    $\mathbf{R}_{\text{total}} = \mathbf{R}_{\text{data}} + \mathbf{R}_{\text{reg}}$,
    returning eigenvalue conditioning metrics for each component via
    :func:`compute_hessian_conditioning`.
    """
    H_unreg = np.asarray(hessian_bundle["H_unreg_beta"], dtype=np.float64)
    H_reg = np.asarray(
        hessian_bundle.get("H_reg_beta", np.zeros_like(H_unreg)),
        dtype=np.float64,
    )
    R_data = 0.5 * H_unreg
    R_reg = 0.5 * H_reg
    R_total = R_data + R_reg
    spec_total = compute_hessian_conditioning(R_total, collinearity_threshold=collinearity_threshold)
    spec_data = compute_hessian_conditioning(R_data, collinearity_threshold=collinearity_threshold)
    spec_reg = compute_hessian_conditioning(R_reg, collinearity_threshold=collinearity_threshold)
    has_prior = bool(np.any(np.abs(R_reg) > 0.0))
    return {
        "has_prior_regularization": has_prior,
        "R_total": spec_total,
        "R_data": spec_data,
        "R_reg": spec_reg,
        "n_neg_eig_data": int(np.sum(spec_data["eigenvalues"] < 0.0)),
        "n_neg_eig_total": int(np.sum(spec_total["eigenvalues"] < 0.0)),
    }


def build_asymptotic_inference_summary_df(
    asymptotic_dict: Dict[str, Any],
    param_names: Optional[Sequence[str]] = None,
    alpha_label: str = "95",
) -> pd.DataFrame:
    """Build a structured pandas DataFrame summarizing asymptotic inference across both R^{-1} and Sandwich estimators."""
    r_sum = asymptotic_dict["r_inv_summary"]
    sand_sum = asymptotic_dict["sandwich_summary"]
    domain_types = asymptotic_dict.get("domain_types", [])
    P = len(asymptotic_dict.get("natural_params", []))

    if param_names is None or len(param_names) != P:
        idx_labels = [f"p{i}" for i in range(P)]
    else:
        idx_labels = list(param_names)

    data = {
        "domain_type": domain_types,
        "est_unconstrained": asymptotic_dict.get("unconstrained_params", np.zeros(P)),
        "se_unconstrained_r": r_sum["std_errors_beta"],
        "se_unconstrained_sandwich": sand_sum["std_errors_beta"],
        "est_natural": asymptotic_dict["natural_params"],
        "se_natural_r": r_sum["std_errors_natural"],
        "rse_pct_natural_r": r_sum["rse_pct_natural"],
        "se_natural_sandwich": sand_sum["std_errors_natural"],
        "rse_pct_natural_sandwich": sand_sum["rse_pct_natural"],
        f"wald_lower_ci{alpha_label}_r": r_sum["natural_wald_lower_ci"],
        f"wald_upper_ci{alpha_label}_r": r_sum["natural_wald_upper_ci"],
        f"transformed_lower_ci{alpha_label}_r": r_sum["transformed_lower_ci"],
        f"transformed_upper_ci{alpha_label}_r": r_sum["transformed_upper_ci"],
        f"wald_lower_ci{alpha_label}_sandwich": sand_sum["natural_wald_lower_ci"],
        f"wald_upper_ci{alpha_label}_sandwich": sand_sum["natural_wald_upper_ci"],
        f"transformed_lower_ci{alpha_label}_sandwich": sand_sum["transformed_lower_ci"],
        f"transformed_upper_ci{alpha_label}_sandwich": sand_sum["transformed_upper_ci"],
    }
    return pd.DataFrame(data, index=idx_labels)


def compute_asymptotic_inference_from_hessian_bundle(
    hessian_bundle: Dict[str, Any],
    opt_params: Union[jnp.ndarray, np.ndarray],
    unpacker_static_kwargs: UnpackerStaticKwargs,
    n_subjects: int,
    ci_level: float = 0.95,
    ci_dist: Literal["t", "z"] = "t",
    primary_estimator: Literal["sandwich", "observed_fisher"] = "sandwich",
    include_regularization: bool = True,
    ci_type: Literal["both", "transformed", "wald"] = "both",
    omega_scale: Literal["sd_corr", "variance"] = "sd_corr",
    sigma_scale: Literal["sd", "variance"] = "sd",
    collinearity_threshold: float = 1e3,
    param_names: Optional[Sequence[str]] = None,
    indefinite_mode: Literal["pinv", "spectral_floor", "spectral_abs"] = "pinv",
    negative_variance_policy: Literal["warn_clamp_zero", "warn_abs", "warn_nan"] = "warn_clamp_zero",
) -> Dict[str, Any]:
    r"""Compute exact Observed Fisher Information ($\mathbf{R}^{-1}$) and Huber-White Sandwich ($\mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$) asymptotic inference.

    Consumes the `OuterHessianBundle` emitted by Stages 2–3. Forms the individual NLL score vectors
    $g_{i, \beta} = \frac{1}{2} \nabla_\beta \mathcal{L}_i$ and outer score cross-product matrix
    $\mathbf{S}_\beta = \sum_{i=1}^N g_{i, \beta} g_{i, \beta}^T$ without extra ODE solves.
    Computes exact parameter uncertainties, relative standard errors, symmetric natural Wald intervals,
    and positivity-preserving transformed intervals.
    """
    opt_p = np.asarray(opt_params, dtype=np.float64)
    P = len(opt_p)

    if P == 0:
        empty_mat = np.zeros((0, 0), dtype=np.float64)
        empty_vec = np.zeros((0,), dtype=np.float64)
        empty_sum = {
            "std_errors_beta": empty_vec,
            "std_errors_natural": empty_vec,
            "rse_pct_natural": empty_vec,
            "natural_wald_lower_ci": empty_vec,
            "natural_wald_upper_ci": empty_vec,
            "transformed_lower_ci": empty_vec,
            "transformed_upper_ci": empty_vec,
            "cov_beta": empty_mat,
            "cov_natural": empty_mat,
            "corr_beta": empty_mat,
            "corr_natural": empty_mat,
        }
        return {
            "r_matrix": empty_mat,
            "r_matrix_natural": empty_mat,
            "s_matrix": empty_mat,
            "s_matrix_natural": empty_mat,
            "cov_r": empty_mat,
            "cov_r_natural": empty_mat,
            "cov_sandwich": empty_mat,
            "cov_sandwich_natural": empty_mat,
            "corr_r": empty_mat,
            "corr_r_natural": empty_mat,
            "corr_sandwich": empty_mat,
            "corr_sandwich_natural": empty_mat,
            "condition_number_r": 1.0,
            "condition_number_r_natural": 1.0,
            "collinearity_warning": False,
            "unconstrained_params": empty_vec,
            "natural_params": empty_vec,
            "domain_types": [],
            "std_errors": empty_vec,
            "std_errors_natural": empty_vec,
            "rse_pct_natural": empty_vec,
            "natural_wald_lower_ci": empty_vec,
            "natural_wald_upper_ci": empty_vec,
            "transformed_lower_ci": empty_vec,
            "transformed_upper_ci": empty_vec,
            "ci_type": ci_type,
            "lower_ci": empty_vec,
            "upper_ci": empty_vec,
            "r_inv_summary": empty_sum,
            "sandwich_summary": empty_sum,
        }

    # 1. Unconstrained Information R_beta and Score Matrix S_beta
    H_unreg_beta = np.asarray(hessian_bundle["H_unreg_beta"], dtype=np.float64)
    H_reg_beta = np.asarray(
        hessian_bundle.get("H_reg_beta", np.zeros_like(H_unreg_beta)), dtype=np.float64
    )
    R_unreg_beta = 0.5 * H_unreg_beta
    R_reg_beta = 0.5 * H_reg_beta
    R_beta = (R_unreg_beta + R_reg_beta) if include_regularization else R_unreg_beta
    R_beta = 0.5 * (R_beta + R_beta.T)

    grad_i_beta = np.asarray(hessian_bundle["grad_i_beta"], dtype=np.float64)
    grad_unreg_beta = np.asarray(
        hessian_bundle.get("grad_unreg_beta", np.sum(grad_i_beta, axis=0)), dtype=np.float64
    )
    grad_reg_beta = np.asarray(
        hessian_bundle.get("grad_reg_beta", np.zeros_like(grad_unreg_beta)), dtype=np.float64
    )
    grad_nll_beta = 0.5 * (grad_unreg_beta + (grad_reg_beta if include_regularization else 0.0))

    # Score vectors g_{i, beta} = 0.5 * grad_i_beta
    score_i_beta = 0.5 * grad_i_beta
    S_unreg_beta = score_i_beta.T @ score_i_beta
    S_beta = (S_unreg_beta + R_reg_beta) if include_regularization else S_unreg_beta
    S_beta = 0.5 * (S_beta + S_beta.T)

    # 2. Invert R_beta
    cov_r_beta, _ = invert_hessian_robust(R_beta, indefinite_mode=indefinite_mode)
    cov_r_beta = np.asarray(cov_r_beta, dtype=np.float64)
    cov_r_beta = 0.5 * (cov_r_beta + cov_r_beta.T)

    cov_sandwich_beta = cov_r_beta @ S_beta @ cov_r_beta
    cov_sandwich_beta = 0.5 * (cov_sandwich_beta + cov_sandwich_beta.T)

    # 3. Natural Scale Transformations (omega_scale, sigma_scale)
    derivs = compute_reparameterization_derivatives(
        jnp.asarray(opt_p),
        unpacker_static_kwargs,
        pop_scale="natural",
        omega_scale=omega_scale,
        sigma_scale=sigma_scale,
    )
    phi = np.asarray(derivs["phi"])
    J_phi_beta = np.asarray(derivs["J_phi_beta"])
    K_phi_beta = np.asarray(derivs["K_phi_beta"])

    R_phi, grad_nll_phi, J_beta_phi = transform_hessian_beta_to_phi(
        R_beta, grad_nll_beta, J_phi_beta, K_phi_beta, include_grad_curvature_term=True
    )
    R_phi = np.asarray(R_phi)
    J_beta_phi = np.asarray(J_beta_phi)
    S_phi = J_beta_phi.T @ S_beta @ J_beta_phi
    S_phi = 0.5 * (S_phi + S_phi.T)

    # Delta push-forward covariance to natural scale
    cov_r_phi = J_phi_beta @ cov_r_beta @ J_phi_beta.T
    cov_sandwich_phi = J_phi_beta @ cov_sandwich_beta @ J_phi_beta.T
    cov_r_phi = 0.5 * (cov_r_phi + cov_r_phi.T)
    cov_sandwich_phi = 0.5 * (cov_sandwich_phi + cov_sandwich_phi.T)

    # 4. Variance Scale Transformations (for NONMEM/nlmixr2 covariance scale comparison)
    derivs_var = compute_reparameterization_derivatives(
        jnp.asarray(opt_p),
        unpacker_static_kwargs,
        pop_scale="natural",
        omega_scale="variance",
        sigma_scale="variance",
    )
    phi_var = np.asarray(derivs_var["phi"])
    J_phi_beta_var = np.asarray(derivs_var["J_phi_beta"])
    K_phi_beta_var = np.asarray(derivs_var["K_phi_beta"])
    R_var, _, J_beta_phi_var = transform_hessian_beta_to_phi(
        R_beta, grad_nll_beta, J_phi_beta_var, K_phi_beta_var, include_grad_curvature_term=True
    )
    R_var = np.asarray(R_var)
    J_beta_phi_var = np.asarray(J_beta_phi_var)
    S_var = J_beta_phi_var.T @ S_beta @ J_beta_phi_var
    S_var = 0.5 * (S_var + S_var.T)
    cov_r_var = J_phi_beta_var @ cov_r_beta @ J_phi_beta_var.T
    cov_sandwich_var = J_phi_beta_var @ cov_sandwich_beta @ J_phi_beta_var.T
    cov_r_var = 0.5 * (cov_r_var + cov_r_var.T)
    cov_sandwich_var = 0.5 * (cov_sandwich_var + cov_sandwich_var.T)

    # 5. Conditioning & Correlation Diagnostics
    conditioning_r = compute_hessian_conditioning(R_beta, collinearity_threshold=collinearity_threshold)
    conditioning_r_natural = compute_hessian_conditioning(R_phi, collinearity_threshold=collinearity_threshold)
    if np.isfinite(conditioning_r["min_eigenvalue"]) and (
        (not conditioning_r["is_positive_definite"]) or conditioning_r["min_eigenvalue"] <= 1e-12
    ):
        warnings.warn(
            f"Observed Fisher Information matrix R_matrix is indefinite "
            f"(min_eigenvalue={conditioning_r['min_eigenvalue']:.3e} <= 1e-12). "
            f"Asymptotic standard errors and confidence intervals may be unreliable.",
            UserWarning,
            stacklevel=2,
        )
    corr_r = compute_correlation_matrix(cov_r_beta)
    corr_sandwich = compute_correlation_matrix(cov_sandwich_beta)
    corr_r_natural = compute_correlation_matrix(cov_r_phi)
    corr_sandwich_natural = compute_correlation_matrix(cov_sandwich_phi)

    # 6. Standard Errors, RSE%, and Dual-Scale Confidence Intervals
    stat_crit = _compute_critical_value(
        ci_level=ci_level,
        ci_dist=ci_dist,
        n_subjects=n_subjects,
        n_params=P,
    )

    domain_types = _get_active_param_domain_types(
        unpacker_static_kwargs,
        pop_scale="natural",
        omega_scale=omega_scale,
        sigma_scale=sigma_scale,
    )

    if negative_variance_policy not in ("warn_clamp_zero", "warn_abs", "warn_nan"):
        raise ValueError(
            f"Unsupported negative_variance_policy='{negative_variance_policy}'. "
            "Expected 'warn_clamp_zero', 'warn_abs', or 'warn_nan'."
        )

    def _diag_to_se(diag_vals: np.ndarray, scale_label: str, est_label: str) -> Tuple[np.ndarray, np.ndarray]:
        neg_mask = (~np.isfinite(diag_vals)) | (diag_vals <= 0.0)
        if np.any(neg_mask):
            warnings.warn(
                f"Covariance matrix {est_label} ({scale_label}) has {int(np.sum(neg_mask))} non-positive "
                f"or non-finite diagonal variance entry(ies) (min={np.nanmin(diag_vals):.3e}); "
                f"applying negative_variance_policy='{negative_variance_policy}'.",
                UserWarning,
                stacklevel=3,
            )
        if negative_variance_policy == "warn_abs":
            se_arr = np.sqrt(np.maximum(np.abs(diag_vals), 0.0))
        elif negative_variance_policy == "warn_nan":
            se_arr = np.where(np.isfinite(diag_vals) & (diag_vals > 0.0), np.sqrt(np.maximum(diag_vals, 0.0)), np.nan)
        else:
            se_arr = np.sqrt(np.maximum(diag_vals, 0.0))
        return se_arr, neg_mask

    def _calc_estimator_summary(V_beta: np.ndarray, V_phi: np.ndarray, est_label: str) -> Dict[str, Any]:
        se_beta, neg_mask_beta = _diag_to_se(np.diag(V_beta), "unconstrained beta", est_label)
        se_phi, neg_mask_phi = _diag_to_se(np.diag(V_phi), "natural phi", est_label)
        with np.errstate(divide="ignore", invalid="ignore"):
            rse_pct = np.where(np.abs(phi) > 1e-12, 100.0 * se_phi / np.abs(phi), np.nan)
        wald_lo = phi - stat_crit * se_phi
        wald_hi = phi + stat_crit * se_phi

        trans_lo = np.copy(wald_lo)
        trans_hi = np.copy(wald_hi)
        for m, dtype in enumerate(domain_types):
            if dtype == "positive":
                if phi[m] > 1e-12 and se_phi[m] > 0.0 and np.isfinite(se_phi[m]):
                    # Rationale: For poorly identified parameters or extreme standard error estimates
                    # (where RSE = se_phi[m] / phi[m] >> 1), computing exp(stat_crit * RSE) directly can
                    # exceed the IEEE-754 double precision limit (~709.78), triggering an exp overflow
                    # RuntimeWarning and producing non-finite inf bounds. Clipping the exponent argument
                    # to [-500.0, 500.0] ensures numerical stability while preserving mathematical limits:
                    # exp(500) ~ 1.4e217 (effectively infinite upper bound) and 1/exp(500) ~ 7.1e-218
                    # (effectively positive zero lower bound).
                    log_factor = np.clip(stat_crit * (se_phi[m] / phi[m]), -500.0, 500.0)
                    factor = np.exp(log_factor)
                    trans_lo[m] = phi[m] / factor
                    trans_hi[m] = phi[m] * factor
                else:
                    trans_lo[m] = max(wald_lo[m], 0.0)
                    trans_hi[m] = wald_hi[m]
            elif dtype == "correlation":
                rho_hat = np.clip(phi[m], -1.0 + 1e-7, 1.0 - 1e-7)
                zeta = np.arctanh(rho_hat)
                se_zeta = se_phi[m] / (1.0 - rho_hat**2)
                trans_lo[m] = np.clip(np.tanh(zeta - stat_crit * se_zeta), -1.0 + 1e-7, 1.0 - 1e-7)
                trans_hi[m] = np.clip(np.tanh(zeta + stat_crit * se_zeta), -1.0 + 1e-7, 1.0 - 1e-7)
            else:
                trans_lo[m] = wald_lo[m]
                trans_hi[m] = wald_hi[m]

        return {
            "std_errors_beta": se_beta,
            "std_errors_natural": se_phi,
            "negative_variance_mask_beta": neg_mask_beta,
            "negative_variance_mask_natural": neg_mask_phi,
            "rse_pct_natural": rse_pct,
            "natural_wald_lower_ci": wald_lo,
            "natural_wald_upper_ci": wald_hi,
            "transformed_lower_ci": trans_lo,
            "transformed_upper_ci": trans_hi,
            "cov_beta": V_beta,
            "cov_natural": V_phi,
            "corr_beta": compute_correlation_matrix(V_beta),
            "corr_natural": compute_correlation_matrix(V_phi),
        }

    r_inv_summary = _calc_estimator_summary(cov_r_beta, cov_r_phi, "cov_r")
    sandwich_summary = _calc_estimator_summary(cov_sandwich_beta, cov_sandwich_phi, "cov_sandwich")

    sel_summary = sandwich_summary if primary_estimator == "sandwich" else r_inv_summary

    primary_lower_ci = (
        sel_summary["natural_wald_lower_ci"]
        if ci_type == "wald"
        else sel_summary["transformed_lower_ci"]
    )
    primary_upper_ci = (
        sel_summary["natural_wald_upper_ci"]
        if ci_type == "wald"
        else sel_summary["transformed_upper_ci"]
    )

    result = {
        "r_matrix": R_beta,
        "r_matrix_natural": R_phi,
        "s_matrix": S_beta,
        "s_matrix_natural": S_phi,
        "cov_r": cov_r_beta,
        "cov_r_natural": cov_r_phi,
        "cov_sandwich": cov_sandwich_beta,
        "cov_sandwich_natural": cov_sandwich_phi,
        "corr_r": corr_r,
        "corr_r_natural": corr_r_natural,
        "corr_sandwich": corr_sandwich,
        "corr_sandwich_natural": corr_sandwich_natural,
        "condition_number_r": conditioning_r["condition_number"],
        "condition_number_r_natural": conditioning_r_natural["condition_number"],
        "collinearity_warning": conditioning_r["collinearity_warning"],
        "hessian_conditioning": conditioning_r,
        "hessian_conditioning_natural": conditioning_r_natural,
        "unconstrained_params": opt_p,
        "natural_params": phi,
        "domain_types": domain_types,
        "variance_scale_params": phi_var,
        "r_matrix_variance_scale": R_var,
        "s_matrix_variance_scale": S_var,
        "cov_r_variance_scale": cov_r_var,
        "cov_sandwich_variance_scale": cov_sandwich_var,
        "r_inv_summary": r_inv_summary,
        "sandwich_summary": sandwich_summary,
        # Selected primary estimator fields
        "primary_estimator": primary_estimator,
        "ci_type": ci_type,
        "std_errors": sel_summary["std_errors_beta"],
        "std_errors_natural": sel_summary["std_errors_natural"],
        "rse_pct_natural": sel_summary["rse_pct_natural"],
        "natural_wald_lower_ci": sel_summary["natural_wald_lower_ci"],
        "natural_wald_upper_ci": sel_summary["natural_wald_upper_ci"],
        "transformed_lower_ci": sel_summary["transformed_lower_ci"],
        "transformed_upper_ci": sel_summary["transformed_upper_ci"],
        "lower_ci": primary_lower_ci,
        "upper_ci": primary_upper_ci,
        "cov_selected": sel_summary["cov_beta"],
        "cov_natural_selected": sel_summary["cov_natural"],
        "negative_variance_mask_beta": sel_summary["negative_variance_mask_beta"],
        "negative_variance_mask_natural": sel_summary["negative_variance_mask_natural"],
    }

    if param_names is not None and len(param_names) == P:
        alpha_label = str(int(100 * ci_level))
        result["summary_df"] = build_asymptotic_inference_summary_df(
            result, param_names=param_names, alpha_label=alpha_label
        )

    return result


def get_robust_ci_foce_jax(
    scipy_result: OptimizeResult,
    unpacker_static_kwargs: UnpackerStaticKwargs,
    compiled_value_and_grad_fn: Callable,
    jax_objective_function_predict: Callable,
    bfgs_inv_hess: Union[Float[Array, "n n"], np.ndarray],
    n_subjects: int,
    ci_dist: Literal['t', 'z'] = 't',
    ci_level: float = 0.95,
    ci_method: Optional[Literal['bfgs', 'fd_exactJ', 'fisher_information', 'analytic_hessian', 'sandwich', 'observed_fisher', 'r_inv']] = None,
    hessian_source: Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"] = "analytic",
    robust: bool = True,
    ci_type: Literal["both", "transformed", "wald"] = "both",
    analytic_hess_fn: Optional[Callable] = None,
    outer_hessian_bundle: Optional[Dict[str, Any]] = None,
    include_regularization: bool = True,
    omega_scale: Literal["sd_corr", "variance"] = "sd_corr",
    sigma_scale: Literal["sd", "variance"] = "sd",
    collinearity_threshold: float = 1e3,
    param_names: Optional[Sequence[str]] = None,
    loss_static_kwargs: Optional[LossStaticKwargs] = None,
    fd_eps: Optional[float] = None,
) -> Tuple[Dict[str, Any], Tuple[float, int]]:
    r"""Compute standard errors and confidence intervals across unconstrained and natural parameter scales.

    Orthogonally decouples Hessian/curvature estimation (``hessian_source``), covariance formulation
    (``robust: bool``, selecting Huber-White sandwich vs. Observed Fisher), and interval style (``ci_type``).
    Routes all modern Stage 4 sources (``'analytic'``, ``'bfgs'``, ``'fd_exactJ'``, and
    ``'fisher_information'`` with ``ci_method=None``) through ``compute_asymptotic_inference_from_hessian_bundle``,
    while preserving the exact legacy contract when ``ci_method='fisher_information'``.

    Parameters
    ----------
    scipy_result : OptimizeResult
        Optimization result containing final optimized parameters ``x``.
    unpacker_static_kwargs : UnpackerStaticKwargs
        Static configuration containing parameter offsets, scaling vectors, and active masks.
    compiled_value_and_grad_fn : Callable
        Pre-compiled JAX function evaluating ``(loss, grad)``.
    jax_objective_function_predict : Callable
        JAX objective function returning loss and auxiliary diagnostic bundles per subject.
    bfgs_inv_hess : Union[Float[Array, "n n"], np.ndarray]
        Inverse Hessian approximation returned by the BFGS/L-BFGS-B optimizer.
    n_subjects : int
        Number of unique subjects in the training cohort.
    ci_dist : Literal['t', 'z'], default='t'
        Distribution for critical multiplier (``'t'`` for Student's t, ``'z'`` for standard Normal).
    ci_level : float, default=0.95
        Confidence level coverage (e.g. 0.95 for 95% CI).
    ci_method : Optional[str], default=None
        Legacy alias mapping to ``(hessian_source, robust)``. Passing
        ``ci_method='fisher_information'`` preserves legacy covariance/CI scaling.
    hessian_source : Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"], default="analytic"
        Curvature / information source:
        - ``'analytic'``: Exact Stage 2/3 2nd-order outer Hessian ($\mathbf{R} = \tfrac{1}{2}\mathbf{H}_\beta$,
          Observed Fisher; set ``use_gn_ift_in_hessian=True`` in outer Hessian calls for inner Gauss-Newton IFT).
        - ``'bfgs'``: Optimizer inverse Hessian approximation ($\mathbf{H}_\beta \approx \mathbf{B}_{\text{inv}}^{-1}$).
        - ``'fd_exactJ'``: Finite-difference Jacobian of the JIT outer gradient.
        - ``'fisher_information'``: Empirical Fisher / Outer Product of Gradients (OPG / BHHH) computed purely
          from 1st-order per-subject likelihood gradients ($\mathbf{S}_{\text{unreg}} = \tfrac{1}{4} J^T J$, setting
          $\mathbf{R} \approx \mathbf{S}$ under Bartlett's identity). Not computed from the outer Hessian or
          observation-level Gauss-Newton residuals.
    robust : bool, default=True
        Covariance estimator selection:
        - ``True``: Huber-White sandwich $\mathbf{V}_{\text{sand}} = \mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$.
        - ``False``: Model-based Observed Fisher Information $\mathbf{V}_{\mathbf{R}} = \mathbf{R}^{-1}$
          (or Empirical Fisher inverse when ``hessian_source='fisher_information'``).
    ci_type : Literal["both", "transformed", "wald"], default="both"
        Confidence interval reporting format.
    analytic_hess_fn : Optional[Callable], default=None
        Function evaluating outer Hessian matrix or bundle when ``outer_hessian_bundle`` is None.
    outer_hessian_bundle : Optional[Dict[str, Any]], default=None
        Pre-computed diagnostic OuterHessianBundle from ``compute_outer_hessian``.
    include_regularization : bool, default=True
        Whether to include prior regularization curvature in R and S.
    omega_scale : Literal["sd_corr", "variance"], default="sd_corr"
        Reporting scale for random effects in Stage 4 summaries.
    sigma_scale : Literal["sd", "variance"], default="sd"
        Reporting scale for residual errors in Stage 4 summaries.
    collinearity_threshold : float, default=1e3
        Condition-number threshold triggering a Stage 4 collinearity warning.
    param_names : Optional[Sequence[str]], default=None
        Optional active parameter names forwarded to Stage 4 ``summary_df``.
    loss_static_kwargs : Optional[LossStaticKwargs], default=None
        Static loss configuration enabling fast AD evaluation of ``_eval_regularization_penalty_beta``.
    """
    init_params_for_scaling = unpacker_static_kwargs['init_params_for_scaling']
    opt_params_idx = unpacker_static_kwargs['opt_params_combined_params_idx']
    scaling_factor = unpacker_static_kwargs.get('scaling_factor', 1.0)
    if scaling_factor is None:
        scaling_factor = 1.0
    scaling_factor_arr = np.asarray(scaling_factor, dtype=np.float64)

    init_params_for_scaling = init_params_for_scaling[opt_params_idx]
    final_params = np.asarray(scipy_result.x, dtype=np.float64)
    ci_label = int(100 * ci_level)

    # Resolve legacy ci_method to (resolved_source, resolved_robust)
    if ci_method is not None:
        if ci_method in ("observed_fisher", "r_inv"):
            resolved_source = "analytic"
            resolved_robust = False
        elif ci_method in ("analytic_hessian", "sandwich"):
            resolved_source = "analytic"
            resolved_robust = True
        elif ci_method == "fisher_information":
            resolved_source = "fisher_information"
            resolved_robust = False
        elif ci_method == "bfgs":
            resolved_source = "bfgs"
            resolved_robust = True
        elif ci_method == "fd_exactJ":
            resolved_source = "fd_exactJ"
            resolved_robust = True
        else:
            resolved_source = hessian_source
            resolved_robust = robust
    else:
        resolved_source = hessian_source
        resolved_robust = robust

    if len(final_params) == 0:
        return {
            "opt_std_errors": np.zeros((0,), dtype=np.float64),
            f"opt_lower_ci{ci_label}": np.zeros((0,), dtype=np.float64),
            f"opt_upper_ci{ci_label}": np.zeros((0,), dtype=np.float64),
            "opt_robust_cov_matrix": np.zeros((0, 0), dtype=np.float64),

            "log_params": np.zeros((0,), dtype=np.float64),
            "log_std_errors": np.zeros((0,), dtype=np.float64),
            f"log_lower_ci{ci_label}": np.zeros((0,), dtype=np.float64),
            f"log_upper_ci{ci_label}": np.zeros((0,), dtype=np.float64),

            "true_params": np.zeros((0,), dtype=np.float64),
            "true_std_errors": np.zeros((0,), dtype=np.float64),
            f"true_lower_ci{ci_label}": np.zeros((0,), dtype=np.float64),
            f"true_upper_ci{ci_label}": np.zeros((0,), dtype=np.float64),

            "r_matrix": np.zeros((0, 0), dtype=np.float64),
            "s_matrix": np.zeros((0, 0), dtype=np.float64),
            "cov_r": np.zeros((0, 0), dtype=np.float64),
            "cov_sandwich": np.zeros((0, 0), dtype=np.float64),
            "corr_r": np.zeros((0, 0), dtype=np.float64),
            "corr_sandwich": np.zeros((0, 0), dtype=np.float64),
            "condition_number_r": 1.0,
            "collinearity_warning": False,
        }, (ci_level, ci_label)

    # Preserve exact legacy contract for explicit ci_method='fisher_information' regression baselines
    if ci_method == "fisher_information":
        def vector_loss_fn(p: jnp.ndarray) -> jnp.ndarray:
            _, b = jax_objective_function_predict(p)
            return jnp.asarray(b['per_subject_loss']['loss_i'], dtype=jnp.float64)

        J = np.asarray(jax.jacobian(vector_loss_fn)(jnp.asarray(final_params, dtype=jnp.float64)), dtype=np.float64)
        G = J.T @ J
        if include_regularization:
            _, H_reg_beta = _eval_exact_regularization_grad_and_hess(
                opt_params=jnp.asarray(final_params, dtype=jnp.float64),
                unpacker_static_kwargs=unpacker_static_kwargs,
                jax_objective_function_predict=jax_objective_function_predict,
                loss_static_kwargs=loss_static_kwargs,
            )
            G = G + H_reg_beta

        H_inv, _ = invert_hessian_robust(G)
        robust_cov_matrix = np.asarray(H_inv, dtype=np.float64)
        std_errors_beta = np.sqrt(np.maximum(np.diag(robust_cov_matrix), 0.0))

        opt_std_errors = scaling_factor_arr * std_errors_beta
        params_log_scale = (final_params * scaling_factor_arr) + init_params_for_scaling
        log_std_errors = opt_std_errors
        params_true_scale = np.exp(params_log_scale)
        std_errors_true_scale = params_true_scale * log_std_errors

        stat_crit = _compute_critical_value(
            ci_level=ci_level,
            ci_dist=ci_dist,
            n_subjects=n_subjects,
            n_params=len(final_params),
        )

        lower_ci_centered = final_params - stat_crit * std_errors_beta
        upper_ci_centered = final_params + stat_crit * std_errors_beta
        lower_ci_log = params_log_scale - stat_crit * log_std_errors
        upper_ci_log = params_log_scale + stat_crit * log_std_errors
        lower_ci_true_scale = np.exp(lower_ci_log)
        upper_ci_true_scale = np.exp(upper_ci_log)

        return {
            "opt_std_errors": opt_std_errors,
            f"opt_lower_ci{ci_label}": lower_ci_centered,
            f"opt_upper_ci{ci_label}": upper_ci_centered,
            "opt_robust_cov_matrix": robust_cov_matrix,

            "log_params": params_log_scale,
            "log_std_errors": log_std_errors,
            f"log_lower_ci{ci_label}": lower_ci_log,
            f"log_upper_ci{ci_label}": upper_ci_log,

            "true_params": params_true_scale,
            "true_std_errors": std_errors_true_scale,
            f"true_lower_ci{ci_label}": lower_ci_true_scale,
            f"true_upper_ci{ci_label}": upper_ci_true_scale,

            "s_matrix": np.asarray(0.25 * G, dtype=np.float64),
            "corr_matrix": compute_correlation_matrix(robust_cov_matrix),
        }, (ci_level, ci_label)

    # Unified Stage 4 pipeline for analytic, bfgs, fd_exactJ, and modern fisher_information
    primary_estimator: Literal["sandwich", "observed_fisher"] = (
        "sandwich" if resolved_robust else "observed_fisher"
    )
    if resolved_source == "analytic":
        if outer_hessian_bundle is not None:
            bundle = outer_hessian_bundle
        elif analytic_hess_fn is not None:
            raw_eval = analytic_hess_fn(jnp.asarray(final_params))
            if isinstance(raw_eval, dict):
                bundle = raw_eval
            else:
                def vector_loss_fn(p: jnp.ndarray) -> jnp.ndarray:
                    _, b = jax_objective_function_predict(p)
                    return jnp.asarray(b['per_subject_loss']['loss_i'], dtype=jnp.float64)
                J = np.asarray(jax.jacobian(vector_loss_fn)(jnp.asarray(final_params)), dtype=np.float64)
                bundle = {
                    "H_unreg_beta": np.asarray(raw_eval, dtype=np.float64),
                    "H_reg_beta": np.zeros_like(np.asarray(raw_eval, dtype=np.float64)),
                    "grad_i_beta": J,
                    "grad_unreg_beta": np.sum(J, axis=0),
                    "grad_reg_beta": np.zeros(len(final_params), dtype=np.float64),
                }
        else:
            raise ValueError(
                f"outer_hessian_bundle or analytic_hess_fn must be provided when "
                f"hessian_source='{resolved_source}' (ci_method='{ci_method}')"
            )
    else:
        bundle = _build_non_analytic_hessian_bundle(
            opt_params=final_params,
            hessian_source=resolved_source,  # type: ignore[arg-type]
            unpacker_static_kwargs=unpacker_static_kwargs,
            jax_objective_function_predict=jax_objective_function_predict,
            compiled_value_and_grad_fn=compiled_value_and_grad_fn,
            bfgs_inv_hess=bfgs_inv_hess,
            loss_static_kwargs=loss_static_kwargs,
            fd_eps=fd_eps,
            fit_success=getattr(scipy_result, "success", None),
        )

    asymp = compute_asymptotic_inference_from_hessian_bundle(
        hessian_bundle=bundle,
        opt_params=final_params,
        unpacker_static_kwargs=unpacker_static_kwargs,
        n_subjects=n_subjects,
        ci_level=ci_level,
        ci_dist=ci_dist,
        primary_estimator=primary_estimator,
        include_regularization=include_regularization,
        ci_type=ci_type,
        omega_scale=omega_scale,
        sigma_scale=sigma_scale,
        collinearity_threshold=collinearity_threshold,
        param_names=param_names,
    )

    # Scale unconstrained SEs back to log-delta scale (opt_std_errors = s_scale * se_beta)
    se_beta = asymp["std_errors"]
    opt_std_errors = scaling_factor_arr * se_beta
    params_log_scale = (final_params * scaling_factor_arr) + init_params_for_scaling
    log_std_errors = opt_std_errors
    params_true_scale = np.exp(params_log_scale)
    std_errors_true_scale = params_true_scale * log_std_errors

    stat_crit = _compute_critical_value(
        ci_level=ci_level,
        ci_dist=ci_dist,
        n_subjects=n_subjects,
        n_params=len(final_params),
        warn_on_clamp=False,
    )

    lower_ci_centered = final_params - stat_crit * se_beta
    upper_ci_centered = final_params + stat_crit * se_beta
    lower_ci_log = params_log_scale - stat_crit * log_std_errors
    upper_ci_log = params_log_scale + stat_crit * log_std_errors
    lower_ci_true_scale = np.exp(lower_ci_log)
    upper_ci_true_scale = np.exp(upper_ci_log)

    cov_opt = asymp["cov_sandwich"] if primary_estimator == "sandwich" else asymp["cov_r"]
    corr_selected = (
        asymp["corr_sandwich"] if primary_estimator == "sandwich" else asymp["corr_r"]
    )

    ci_res: Dict[str, Any] = {
        # Legacy dictionary compatibility
        "opt_std_errors": opt_std_errors,
        f"opt_lower_ci{ci_label}": lower_ci_centered,
        f"opt_upper_ci{ci_label}": upper_ci_centered,
        "opt_robust_cov_matrix": cov_opt,

        "log_params": params_log_scale,
        "log_std_errors": log_std_errors,
        f"log_lower_ci{ci_label}": lower_ci_log,
        f"log_upper_ci{ci_label}": upper_ci_log,

        "true_params": params_true_scale,
        "true_std_errors": std_errors_true_scale,
        f"true_lower_ci{ci_label}": lower_ci_true_scale,
        f"true_upper_ci{ci_label}": upper_ci_true_scale,
        "corr_matrix": corr_selected,

        # Stage 4 outputs
        "r_matrix": asymp["r_matrix"],
        "r_matrix_natural": asymp["r_matrix_natural"],
        "s_matrix": asymp["s_matrix"],
        "s_matrix_natural": asymp["s_matrix_natural"],
        "cov_r": asymp["cov_r"],
        "cov_r_natural": asymp["cov_r_natural"],
        "cov_sandwich": asymp["cov_sandwich"],
        "cov_sandwich_natural": asymp["cov_sandwich_natural"],
        "corr_r": asymp["corr_r"],
        "corr_r_natural": asymp["corr_r_natural"],
        "corr_sandwich": asymp["corr_sandwich"],
        "corr_sandwich_natural": asymp["corr_sandwich_natural"],
        "condition_number_r": asymp["condition_number_r"],
        "condition_number_r_natural": asymp["condition_number_r_natural"],
        "collinearity_warning": asymp["collinearity_warning"],
        "natural_params": asymp["natural_params"],
        "natural_std_errors": asymp["std_errors_natural"],
        "natural_rse_pct": asymp["rse_pct_natural"],
        f"natural_wald_lower_ci{ci_label}": asymp["natural_wald_lower_ci"],
        f"natural_wald_upper_ci{ci_label}": asymp["natural_wald_upper_ci"],
        f"transformed_lower_ci{ci_label}": asymp["transformed_lower_ci"],
        f"transformed_upper_ci{ci_label}": asymp["transformed_upper_ci"],
        "ci_type": ci_type,
        f"lower_ci{ci_label}": asymp["lower_ci"],
        f"upper_ci{ci_label}": asymp["upper_ci"],
        "r_inv_summary": asymp["r_inv_summary"],
        "sandwich_summary": asymp["sandwich_summary"],
        "asymptotic_inference": asymp,
    }
    if resolved_source != "analytic":
        ci_res["outer_hessian_bundle"] = bundle
    return ci_res, (ci_level, ci_label)


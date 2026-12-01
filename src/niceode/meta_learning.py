"""Stage 6 Hyperparameter Meta-Learning: Bilevel Outer IFT Hypergradients & MacKay Empirical Bayes.

Reference Blueprint: plans/post_phase_4/niceode_post_phase_4_architecture_and_implementation_blueprint.md (Sections 1, 8, & 11)
Work Packages:
- WP-6.1: Differentiable Meta-Regularization Specification (R(beta, lambda)),
          Bilevel Outer Implicit Function Theorem (IFT) Hypergradient Engine,
          and Out-of-Sample Validation Objective Evaluator.
- WP-6.2: Single-Dataset MacKay Type-II Maximum Likelihood / Empirical Bayes EM Loop
          for Automated Relevance Determination (ARD) Covariate Screening and
          Super-Subject (SITE / INVESTIGATOR) Hierarchical Pooling.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import time
import warnings
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import chi2, t as student_t

from .jax_utils import (
    _eval_regularization_penalty_beta,
    _jittable_param_unpack,
    _wrap_regularization_func,
    objective_l2_passthrough,
)
from .jaxopt_utils import LoggingScipyWrapper
from .utils import FitResult, ObjectiveFunctionColumn


# ==============================================================================
# WP-6.1A: Data Structures & Meta-Regularization Specification
# ==============================================================================


@dataclass(frozen=True)
class HyperparameterGroupSpec:
    r"""Specification for a single scalar meta-precision hyperparameter $\lambda_m > 0$.

    Parameters
    ----------
    name : str
        Human-readable group identifier (e.g., 'cl__WT', 'SITE', 'ka_prior').
    opt_indices : Tuple[int, ...]
        Active parameter indices $k \in \{0, \dots, P-1\}$ governed by this hyperparameter.
    param_names : Tuple[str, ...]
        Human-readable parameter names for each index in `opt_indices`.
    prior_centers : Tuple[float, ...]
        Prior target centers $\beta_{0, k}$ on the uncentered scale.
    init_lambda : float, default=1.0
        Initial precision $\lambda_m^{(0)} > 0$ (variance $\omega_m^2 = 1 / \lambda_m$).
    group_type : Literal['ard_covariate', 'super_subject_pool', 'structural_prior'], default='ard_covariate'
        Structural semantics of the hyperparameter group.
    target_coeff : Optional[str], default=None
        Associated ODE model coefficient (e.g., 'cl', 'vd', 'ka').
    """

    name: str
    opt_indices: Tuple[int, ...]
    param_names: Tuple[str, ...]
    prior_centers: Tuple[float, ...]
    init_lambda: float = 1.0
    group_type: Literal["ard_covariate", "super_subject_pool", "structural_prior"] = "ard_covariate"
    target_coeff: Optional[str] = None
    var_x: float = 1.0


@dataclass
class MetaRegularizationSpec:
    r"""Complete mapping between $M$ meta-hyperparameters $\lambda$ and $P$ active parameters.

    Parameters
    ----------
    groups : Tuple[HyperparameterGroupSpec, ...]
        Sequence of hyperparameter group specifications.
    n_opt_params : int
        Dimension $P$ of the active optimizer vector `opt_params`.
    scaling_factor : float, default=1.0
        Model coordinate scaling factor $s_{\text{scale}}$.
    init_params_opt : np.ndarray
        Centering vector $\beta_{\text{init}}[\mathcal{I}_{\text{opt}}]$ for active parameters.
    unmanaged_base_reg_fn : Optional[Callable], default=None
        Optional baseline regularization function preserving existing physiological priors.
    """

    groups: Tuple[HyperparameterGroupSpec, ...]
    n_opt_params: int
    scaling_factor: float = 1.0
    init_params_opt: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    unmanaged_base_reg_fn: Optional[Callable] = None

    def init_lambda_vector(self) -> np.ndarray:
        r"""Return initial hyperparameter precision vector $\lambda^{(0)} \in \mathbb{R}_+^M$."""
        return np.array([float(g.init_lambda) for g in self.groups], dtype=np.float64)

    def group_membership_matrix(self) -> jnp.ndarray:
        r"""Binary matrix $\mathbf{A} \in \{0, 1\}^{P \times M}$ with $A_{k, m} = 1$ iff $k \in \mathcal{G}_m$."""
        M = len(self.groups)
        P = self.n_opt_params
        A = np.zeros((P, M), dtype=np.float64)
        for m, g in enumerate(self.groups):
            for k in g.opt_indices:
                if 0 <= k < P:
                    A[k, m] = 1.0
        return jnp.asarray(A, dtype=jnp.float64)

    def prior_center_vector(self) -> jnp.ndarray:
        r"""Prior center vector $\beta_0 \in \mathbb{R}^P$ on uncentered optimizer scale."""
        P = self.n_opt_params
        beta_0 = np.zeros(P, dtype=np.float64)
        for g in self.groups:
            for k, c in zip(g.opt_indices, g.prior_centers):
                if 0 <= k < P:
                    beta_0[k] = float(c)
        return jnp.asarray(beta_0, dtype=jnp.float64)

    def active_mask_vector(self) -> jnp.ndarray:
        r"""Binary indicator mask $m \in \{0, 1\}^P$ of regularized active coordinates."""
        P = self.n_opt_params
        mask = np.zeros(P, dtype=np.float64)
        for g in self.groups:
            for k in g.opt_indices:
                if 0 <= k < P:
                    mask[k] = 1.0
        return jnp.asarray(mask, dtype=jnp.float64)


def build_meta_regularization_spec(
    model: Any,
    ard_covariates: Union[bool, Sequence[str]] = True,
    super_subject_groups: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
    custom_groups: Optional[Sequence[HyperparameterGroupSpec]] = None,
    init_lambda: float = 1.0,
    preserve_existing_priors: bool = True,
    data: Optional[pd.DataFrame] = None,
) -> MetaRegularizationSpec:
    r"""Build complete `MetaRegularizationSpec` mapping active parameters to meta-precisions $\lambda$.

    Parameters
    ----------
    model : CompartmentalModel
        Configured CompartmentalModel instance.
    ard_covariates : Union[bool, Sequence[str]], default=True
        If True, creates individual $d_m = 1$ ARD hyperparameter groups for all active covariate
        slopes. If a sequence of strings, applies ARD only to matching covariate names.
    super_subject_groups : Optional[Dict[str, Union[str, Sequence[str]]]], default=None
        Mapping from group identifier (e.g., 'SITE') to column names or prefix string.
        All matching columns are tied into a single shared precision $\lambda_{\text{group}}$.
    custom_groups : Optional[Sequence[HyperparameterGroupSpec]], default=None
        Explicit user-provided hyperparameter group specifications.
    init_lambda : float, default=1.0
        Initial precision value for created groups.
    preserve_existing_priors : bool, default=True
        Whether to retain existing physiological priors as `unmanaged_base_reg_fn`.

    Returns
    -------
    MetaRegularizationSpec
    """
    if not hasattr(model, "_opt_params_combined_params_idx"):
        raise ValueError("Model has not been initialized with parameters. Call model._initialize_fit_parameters() or model.fit2(..., perform_fit=False).")

    opt_indices = np.asarray(model._opt_params_combined_params_idx, dtype=np.int32)
    P = len(opt_indices)
    fit_template = model.fit_result_summary_template
    s_scale = float(getattr(model, "scaling_factor", 1.0) or 1.0)
    init_params_opt = np.asarray(model._init_params_for_scaling[opt_indices], dtype=np.float64)

    claimed_indices = set()
    all_groups: List[HyperparameterGroupSpec] = []

    # 1. Custom groups
    if custom_groups is not None:
        for cg in custom_groups:
            all_groups.append(cg)
            claimed_indices.update(cg.opt_indices)

    # 2. Super-Subject groups (tied variance pooling across levels)
    if super_subject_groups is not None:
        for group_name, members in super_subject_groups.items():
            matched_k = []
            matched_names = []
            target_coeff = None

            for k in range(P):
                if k in claimed_indices:
                    continue
                g_idx = int(opt_indices[k])
                row = fit_template.iloc[g_idx]
                p_name = str(row.get("fit_result_summary_name", ""))
                dep_name = str(row.get("model_coeff_dep_var", ""))
                log_name = str(row.get("log_name", ""))
                m_coeff = str(row.get("model_coeff", ""))

                matched = False
                if isinstance(members, str):
                    if p_name.startswith(members) or dep_name.startswith(members) or log_name.startswith(members):
                        matched = True
                elif isinstance(members, (list, tuple, set)):
                    if (p_name in members) or (dep_name in members) or (log_name in members):
                        matched = True

                if matched:
                    matched_k.append(k)
                    matched_names.append(p_name)
                    if target_coeff is None:
                        target_coeff = m_coeff

            if len(matched_k) > 0:
                spec = HyperparameterGroupSpec(
                    name=group_name,
                    opt_indices=tuple(matched_k),
                    param_names=tuple(matched_names),
                    prior_centers=tuple([0.0] * len(matched_k)),
                    init_lambda=float(init_lambda),
                    group_type="super_subject_pool",
                    target_coeff=target_coeff,
                )
                all_groups.append(spec)
                claimed_indices.update(matched_k)

    # 3. ARD Covariate screening (individual d_m = 1 groups)
    if ard_covariates:
        for k in range(P):
            if k in claimed_indices:
                continue
            g_idx = int(opt_indices[k])
            row = fit_template.iloc[g_idx]
            is_cov = bool(row.get("coeff_dep_var", False))
            p_name = str(row.get("fit_result_summary_name", ""))
            dep_name = str(row.get("model_coeff_dep_var", ""))
            log_name = str(row.get("log_name", ""))
            m_coeff = str(row.get("model_coeff", ""))

            matched = False
            if is_cov:
                if ard_covariates is True:
                    matched = True
                elif isinstance(ard_covariates, (list, tuple, set)):
                    if (p_name in ard_covariates) or (dep_name in ard_covariates) or (log_name in ard_covariates):
                        matched = True

            if matched:
                group_id = log_name if log_name else f"{m_coeff}__{p_name}"
                var_x_val = 1.0
                if data is not None:
                    for candidate_col in [p_name, dep_name, p_name.split("__")[-1]]:
                        if candidate_col in data.columns:
                            try:
                                col_var = float(np.var(data[candidate_col].dropna()))
                                if col_var > 0:
                                    var_x_val = col_var
                                    break
                            except Exception:
                                pass
                spec = HyperparameterGroupSpec(
                    name=group_id,
                    opt_indices=(k,),
                    param_names=(p_name,),
                    prior_centers=(0.0,),
                    init_lambda=float(init_lambda),
                    group_type="ard_covariate",
                    target_coeff=m_coeff,
                    var_x=var_x_val,
                )
                all_groups.append(spec)
                claimed_indices.update([k])

    # 4. Existing parameter priors
    unmanaged_base_reg_fn = None
    if preserve_existing_priors:
        auto_prior = getattr(model, "auto_prior_regularization_func_", None)
        if auto_prior is not None and auto_prior != objective_l2_passthrough:
            unmanaged_base_reg_fn = auto_prior
        elif getattr(model, "objective_regularization_func", None) is not None:
            existing_fn = model.objective_regularization_func
            if existing_fn != objective_l2_passthrough and not getattr(existing_fn, "_is_meta_learning_closure", False):
                unmanaged_base_reg_fn = existing_fn

    # Sort groups in natural order of active parameter index
    all_groups.sort(key=lambda g: min(g.opt_indices) if len(g.opt_indices) > 0 else 999999)

    return MetaRegularizationSpec(
        groups=tuple(all_groups),
        n_opt_params=P,
        scaling_factor=s_scale,
        init_params_opt=init_params_opt,
        unmanaged_base_reg_fn=unmanaged_base_reg_fn,
    )


# ==============================================================================
# WP-6.1B: Exact NLL Penalty Evaluation & Regularization Closures
# ==============================================================================


def _sync_meta_optimization_phase(
    model: Any,
    optimization_phase: Optional[str] = None,
) -> None:
    r"""Synchronize optimization phase or warn when outer `gtol` exceeds `1e-4`."""
    if hasattr(model, "_sync_meta_optimization_phase"):
        model._sync_meta_optimization_phase(optimization_phase)
        return
    if optimization_phase is not None and hasattr(model, "configure_optimization_phase"):
        model.configure_optimization_phase(optimization_phase)
    elif hasattr(model, "optimizer_outer_gtol") and float(model.optimizer_outer_gtol) > 1e-4:
        warnings.warn(
            f"Outer optimizer gradient tolerance (gtol={float(model.optimizer_outer_gtol):.2e}) is coarse for ARD/hypergradient optimization (> 1e-4). "
            "Consider configuring model with optimization_phase='hypergradient' or outer_optimizer_config=OuterOptimizerConfig(gtol=1e-5) for optimal sparsity and hypergradient accuracy.",
            UserWarning,
            stacklevel=2,
        )


def _eval_unmanaged_base_prior_nll_and_hessian(
    model: Any,
    opt_params: Union[np.ndarray, jnp.ndarray],
    meta_spec: MetaRegularizationSpec,
) -> Tuple[Optional[jnp.ndarray], Optional[jnp.ndarray]]:
    r"""Evaluate unmanaged baseline prior NLL (0.5 * R_base) and loss-scale Hessian `H_base_reg_beta`."""
    base_fn = getattr(meta_spec, "unmanaged_base_reg_fn", None)
    if base_fn is None or base_fn == objective_l2_passthrough:
        return None, None
    unpacker_static = getattr(model, "unpacker_static_kwargs_", None)
    loss_static = getattr(model, "loss_static_kwargs_", None)
    if not isinstance(unpacker_static, dict) or not isinstance(loss_static, dict):
        return None, None

    opt_params_arr = jnp.asarray(opt_params, dtype=jnp.float64)
    base_loss_static = loss_static.copy()
    base_loss_static["objective_regularization_func"] = _wrap_regularization_func(base_fn)
    base_pen_loss = _eval_regularization_penalty_beta(
        opt_params_arr, unpacker_static, base_loss_static
    )
    H_base_reg_beta = jax.hessian(_eval_regularization_penalty_beta, argnums=0)(
        opt_params_arr, unpacker_static, base_loss_static
    )
    H_base_reg_beta = 0.5 * (H_base_reg_beta + H_base_reg_beta.T)
    return 0.5 * base_pen_loss, H_base_reg_beta


def eval_meta_regularization_nll(
    opt_params: Union[np.ndarray, jnp.ndarray],
    lambdas: Union[np.ndarray, jnp.ndarray],
    meta_spec: MetaRegularizationSpec,
    model: Optional[Any] = None,
) -> jnp.ndarray:
    r"""Evaluate the NLL-scale meta-regularization penalty $\mathcal{R}_{\text{NLL}}(\beta, \lambda)$.

    $$\mathcal{R}_{\text{NLL}}(\beta, \lambda) = \frac{1}{2} \sum_{m=0}^{M-1} \lambda_m \sum_{k \in \mathcal{G}_m} (\beta_{\text{unc}, k} - \beta_{0, k})^2 + \mathcal{R}_{\text{base, NLL}}(\beta)$$

    Parameters
    ----------
    opt_params : Union[np.ndarray, jnp.ndarray]
        Active optimizer parameter vector $\beta \in \mathbb{R}^P$.
    lambdas : Union[np.ndarray, jnp.ndarray]
        Meta-precision vector $\lambda \in \mathbb{R}_+^M$.
    meta_spec : MetaRegularizationSpec
        Meta-regularization specification.
    model : Optional[Any], default=None
        Optional model providing parameter unpacking metadata (`unpacker_static_kwargs_`,
        `loss_static_kwargs_`) needed to include `meta_spec.unmanaged_base_reg_fn`.
        When `None`, only the managed quadratic meta-regularization term is evaluated.

    Returns
    -------
    jnp.ndarray
        Scalar penalty on the NLL scale.
    """
    opt_params_arr = jnp.asarray(opt_params, dtype=jnp.float64)
    lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)

    s_scale = float(meta_spec.scaling_factor)
    beta_init = jnp.asarray(meta_spec.init_params_opt, dtype=jnp.float64)
    beta_unc = s_scale * opt_params_arr + beta_init
    beta_0 = meta_spec.prior_center_vector()
    Delta = beta_unc - beta_0

    A = meta_spec.group_membership_matrix()  # (P, M)
    p_lambda = A @ lambdas_arr  # (P,)
    nll_penalty = 0.5 * jnp.sum(p_lambda * (Delta ** 2))

    if model is not None and meta_spec.unmanaged_base_reg_fn is not None:
        base_nll, _ = _eval_unmanaged_base_prior_nll_and_hessian(model, opt_params_arr, meta_spec)
        if base_nll is not None:
            nll_penalty = nll_penalty + base_nll

    return nll_penalty


def _flatten_sigma_tensor(
    sigma_val: Any,
    ode_indices: Optional[Any] = None,
) -> Optional[jnp.ndarray]:
    """Flatten scalar/tuple/array residual error values into a 1D vector in model stratum order."""
    if sigma_val is None:
        return None
    if isinstance(sigma_val, (tuple, list)):
        parts = [
            jnp.atleast_1d(jnp.asarray(s, dtype=jnp.float64)).ravel()
            for s in sigma_val
            if s is not None and jnp.asarray(s).size > 0
        ]
        if len(parts) == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        return jnp.concatenate(parts)
    arr = jnp.atleast_1d(jnp.asarray(sigma_val, dtype=jnp.float64)).ravel()
    if ode_indices is not None:
        arr = arr[jnp.asarray(ode_indices, dtype=jnp.int32)]
    return arr


def make_objective_regularization_func_for_lambda(
    model: Any,
    meta_spec: MetaRegularizationSpec,
    lambdas: Union[np.ndarray, jnp.ndarray],
) -> Callable:
    r"""Construct a NiceODE-compatible `-2LL`-scale regularization closure for fixed $\lambda$.

    The closure evaluates:
    $$\mathcal{R}_{\text{loss}}(\beta, \lambda) = 2 \mathcal{R}_{\text{NLL}}(\beta, \lambda) = \sum_{m=0}^{M-1} \lambda_m \sum_{k \in \mathcal{G}_m} (\beta_{\text{unc}, k} - \beta_{0, k})^2$$
    across `theta`, `pop`, `omega`, `omega_iov`, `sigma_add`, and `sigma_prop` parameter blocks,
    ensuring that $\frac{1}{2}\mathbf{H}_{\text{reg}, \beta} = s_{\text{scale}}^2 \operatorname{diag}(\mathbf{A}\lambda)$ to machine precision.

    Parameters
    ----------
    model : CompartmentalModel
        Fitted or configured model providing parameter layout indexing.
    meta_spec : MetaRegularizationSpec
        Meta-regularization specification.
    lambdas : Union[np.ndarray, jnp.ndarray]
        Meta-precision vector $\lambda \in \mathbb{R}_+^M$.

    Returns
    -------
    Callable
        Regularization closure matching `objective_regularization_func` signature.
    """
    lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)
    P = meta_spec.n_opt_params
    A = jnp.asarray(meta_spec.group_membership_matrix(), dtype=jnp.float64)  # (P, M)
    beta_0 = jnp.asarray(meta_spec.prior_center_vector(), dtype=jnp.float64)  # (P,)

    opt_indices = np.asarray(model._opt_params_combined_params_idx, dtype=np.int32)
    params_idx = getattr(model, "params_idx_", {})
    get_sl = (lambda k: params_idx.get(k)) if isinstance(params_idx, dict) else (lambda k: getattr(params_idx, k, None))
    theta_slice = get_sl("theta")
    pop_slice = get_sl("pop")
    omega_slice = get_sl("omega")
    omega_iov_slice = get_sl("omega_iov")

    def _bounds(sl):
        return (int(sl[0]), int(sl[-1])) if (sl is not None and len(sl) >= 2 and sl[-1] > sl[0]) else (-1, -1)

    theta_start, theta_end = _bounds(theta_slice)
    pop_start, pop_end = _bounds(pop_slice)
    omega_start, omega_end = _bounds(omega_slice)
    omega_iov_start, omega_iov_end = _bounds(omega_iov_slice)

    # Resolve global indices for sigma_add vs sigma_prop
    params_idx_struct = getattr(model, "params_idx_struct_", None)
    sig_add_pos_map: Dict[int, int] = {}
    sig_prop_pos_map: Dict[int, int] = {}
    if params_idx_struct is not None:
        sa_raw = getattr(params_idx_struct, "sigma_add", None)
        if sa_raw is not None:
            sa_arr = np.asarray(sa_raw[0] if isinstance(sa_raw, (tuple, list)) else sa_raw, dtype=np.int32).ravel()
            sig_add_pos_map = {int(g_idx): pos for pos, g_idx in enumerate(sa_arr)}
        sp_raw = getattr(params_idx_struct, "sigma_prop", None)
        if sp_raw is not None:
            sp_arr = np.asarray(sp_raw[0] if isinstance(sp_raw, (tuple, list)) else sp_raw, dtype=np.int32).ravel()
            sig_prop_pos_map = {int(g_idx): pos for pos, g_idx in enumerate(sp_arr)}

    theta_k_list, theta_j_list = [], []
    pop_k_list, pop_j_list = [], []
    omega_k_list, omega_j_list = [], []
    omega_iov_k_list, omega_iov_j_list = [], []
    sig_add_k_list, sig_add_j_list = [], []
    sig_prop_k_list, sig_prop_j_list = [], []

    for k in range(P):
        g = int(opt_indices[k])
        if theta_start <= g < theta_end:
            theta_k_list.append(k)
            theta_j_list.append(g - theta_start)
        elif pop_start <= g < pop_end:
            pop_k_list.append(k)
            pop_j_list.append(g - pop_start)
        elif omega_start <= g < omega_end:
            omega_k_list.append(k)
            omega_j_list.append(g - omega_start)
        elif omega_iov_start <= g < omega_iov_end:
            omega_iov_k_list.append(k)
            omega_iov_j_list.append(g - omega_iov_start)
        elif g in sig_add_pos_map:
            sig_add_k_list.append(k)
            sig_add_j_list.append(sig_add_pos_map[g])
        elif g in sig_prop_pos_map:
            sig_prop_k_list.append(k)
            sig_prop_j_list.append(sig_prop_pos_map[g])

    j_theta = jnp.array(theta_j_list, dtype=jnp.int32)
    k_theta = jnp.array(theta_k_list, dtype=jnp.int32)
    c_theta = beta_0[k_theta] if len(theta_k_list) > 0 else jnp.zeros((0,))

    j_pop = jnp.array(pop_j_list, dtype=jnp.int32)
    k_pop = jnp.array(pop_k_list, dtype=jnp.int32)
    c_pop = beta_0[k_pop] if len(pop_k_list) > 0 else jnp.zeros((0,))

    j_omega = jnp.array(omega_j_list, dtype=jnp.int32)
    k_omega = jnp.array(omega_k_list, dtype=jnp.int32)
    c_omega = beta_0[k_omega] if len(omega_k_list) > 0 else jnp.zeros((0,))

    j_omega_iov = jnp.array(omega_iov_j_list, dtype=jnp.int32)
    k_omega_iov = jnp.array(omega_iov_k_list, dtype=jnp.int32)
    c_omega_iov = beta_0[k_omega_iov] if len(omega_iov_k_list) > 0 else jnp.zeros((0,))

    j_sig_add = jnp.array(sig_add_j_list, dtype=jnp.int32)
    k_sig_add = jnp.array(sig_add_k_list, dtype=jnp.int32)
    c_sig_add = beta_0[k_sig_add] if len(sig_add_k_list) > 0 else jnp.zeros((0,))

    j_sig_prop = jnp.array(sig_prop_j_list, dtype=jnp.int32)
    k_sig_prop = jnp.array(sig_prop_k_list, dtype=jnp.int32)
    c_sig_prop = beta_0[k_sig_prop] if len(sig_prop_k_list) > 0 else jnp.zeros((0,))

    opt_omega_log = bool(getattr(model, "optimize_omega_on_log_scale", True))
    opt_sigma_log = bool(getattr(model, "optimize_sigma_on_log_scale", True))
    use_full_omega = bool(getattr(model, "use_full_omega", False))
    omega_lower_chol_idx = getattr(model, "omega_lower_chol_idx_", None)
    if omega_lower_chol_idx is None and hasattr(model, "unpacker_static_kwargs_"):
        omega_lower_chol_idx = model.unpacker_static_kwargs_.get("omega_lower_chol_idx")
    omega_diag_size = getattr(model, "n_subject_level_intercept_sds", None)
    if omega_diag_size is None and hasattr(model, "unpacker_static_kwargs_"):
        omega_diag_size = model.unpacker_static_kwargs_.get("omega_diag_size")

    sigma_add_ode_indices = getattr(model, "sigma_add_ode_indices_", None)
    sigma_prop_ode_indices = getattr(model, "sigma_prop_ode_indices_", None)
    n_omega_block = max(omega_end - omega_start, 0)
    n_omega_iov_block = max(omega_iov_end - omega_iov_start, 0)

    base_reg_fn = meta_spec.unmanaged_base_reg_fn

    def meta_objective_regularization_func(
        total_loss: jnp.ndarray,
        log_pop_coeff: jnp.ndarray,
        pop_coeff_unpack_map: Optional[Dict[str, Any]] = None,
        omega2: Optional[jnp.ndarray] = None,
        omega_unpack_map: Optional[Dict[str, Any]] = None,
        sigma2_add: Optional[jnp.ndarray] = None,
        sigma_add_unpack_map: Optional[Dict[str, Any]] = None,
        sigma_prop: Optional[jnp.ndarray] = None,
        sigma_prop_unpack_map: Optional[Dict[str, Any]] = None,
        theta: Optional[jnp.ndarray] = None,
        theta_unpack_map: Optional[Dict[str, Any]] = None,
        lambda_vec: Optional[jnp.ndarray] = None,
        **kwargs: Any,
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
        active_lambdas = lambda_vec if lambda_vec is not None else lambdas_arr
        p_lambda = A @ active_lambdas
        w_theta = p_lambda[k_theta] if len(theta_k_list) > 0 else jnp.zeros((0,))
        w_pop = p_lambda[k_pop] if len(pop_k_list) > 0 else jnp.zeros((0,))
        w_omega = p_lambda[k_omega] if len(omega_k_list) > 0 else jnp.zeros((0,))
        w_omega_iov = p_lambda[k_omega_iov] if len(omega_iov_k_list) > 0 else jnp.zeros((0,))
        w_sig_add = p_lambda[k_sig_add] if len(sig_add_k_list) > 0 else jnp.zeros((0,))
        w_sig_prop = p_lambda[k_sig_prop] if len(sig_prop_k_list) > 0 else jnp.zeros((0,))

        # 1. Meta penalty on theta (covariates, super-subject effects)
        th_pen_arr = jnp.zeros_like(theta) if (theta is not None and hasattr(theta, "shape")) else jnp.zeros((0,))
        if len(theta_j_list) > 0 and theta is not None and hasattr(theta, "shape"):
            th_sq = w_theta * ((theta[j_theta] - c_theta) ** 2)
            pen_theta = jnp.sum(th_sq)
            th_pen_arr = th_pen_arr.at[j_theta].set(th_sq)
        else:
            pen_theta = 0.0

        # 2. Meta penalty on pop_coeffs
        pop_pen_arr = (
            jnp.zeros_like(log_pop_coeff)
            if (log_pop_coeff is not None and hasattr(log_pop_coeff, "shape"))
            else jnp.zeros((0,))
        )
        if len(pop_j_list) > 0 and log_pop_coeff is not None and hasattr(log_pop_coeff, "shape"):
            pop_sq = w_pop * ((log_pop_coeff[j_pop] - c_pop) ** 2)
            pen_pop = jnp.sum(pop_sq)
            pop_pen_arr = pop_pen_arr.at[j_pop].set(pop_sq)
        else:
            pen_pop = 0.0

        # 3. Meta penalty on omega & omega_iov (recovering unscaled optimizer coordinates)
        n_iiv_diag = int(omega_diag_size) if (omega_diag_size is not None and omega_diag_size > 0) else (omega2.shape[0] if omega2 is not None else 0)
        omega_pen_arr = jnp.zeros((omega2.shape[0],), dtype=jnp.float64) if omega2 is not None else jnp.zeros((0,), dtype=jnp.float64)
        pen_omega = 0.0
        if len(omega_j_list) > 0 and omega2 is not None:
            if use_full_omega and omega_lower_chol_idx is not None:
                rows, cols = omega_lower_chol_idx
                rows_arr = np.asarray(rows)
                cols_arr = np.asarray(cols)
                L_chol = jnp.linalg.cholesky(omega2[:n_iiv_diag, :n_iiv_diag] + 1e-18 * jnp.eye(n_iiv_diag))
                om_raw = L_chol[rows_arr, cols_arr]
                if opt_omega_log:
                    diag_mask = jnp.asarray(rows_arr == cols_arr)
                    om_raw = jnp.where(diag_mask, jnp.log(jnp.maximum(om_raw, 1e-15)), om_raw)
            else:
                om_sd = jnp.sqrt(jnp.maximum(jnp.diag(omega2)[:n_omega_block], 1e-30))
                om_raw = jnp.log(om_sd) if opt_omega_log else om_sd
            om_sq = w_omega * ((om_raw[j_omega] - c_omega) ** 2)
            pen_omega = jnp.sum(om_sq)
            if not use_full_omega and n_omega_block <= omega_pen_arr.shape[0]:
                omega_pen_arr = omega_pen_arr.at[j_omega].set(om_sq)

        pen_omega_iov = 0.0
        if len(omega_iov_j_list) > 0 and omega2 is not None and n_omega_iov_block > 0:
            om_iov_sd = jnp.sqrt(jnp.maximum(jnp.diag(omega2)[n_iiv_diag : n_iiv_diag + n_omega_iov_block], 1e-30))
            om_iov_raw = jnp.log(om_iov_sd) if opt_omega_log else om_iov_sd
            om_iov_sq = w_omega_iov * ((om_iov_raw[j_omega_iov] - c_omega_iov) ** 2)
            pen_omega_iov = jnp.sum(om_iov_sq)
            if n_iiv_diag + n_omega_iov_block <= omega_pen_arr.shape[0]:
                omega_pen_arr = omega_pen_arr.at[n_iiv_diag + j_omega_iov].set(om_iov_sq)

        # 4. Meta penalty on sigma_add and sigma_prop
        sig_add_vec = _flatten_sigma_tensor(sigma2_add, sigma_add_ode_indices)
        sig_add_pen_arr = jnp.zeros_like(sig_add_vec) if sig_add_vec is not None else jnp.zeros((0,), dtype=jnp.float64)
        pen_sig_add = 0.0
        if len(sig_add_j_list) > 0 and sig_add_vec is not None and sig_add_vec.size > 0:
            sig_add_raw = (
                0.5 * jnp.log(jnp.maximum(sig_add_vec, 1e-30))
                if opt_sigma_log
                else jnp.sqrt(jnp.maximum(sig_add_vec, 1e-30))
            )
            sig_add_sq = w_sig_add * ((sig_add_raw[j_sig_add] - c_sig_add) ** 2)
            pen_sig_add = jnp.sum(sig_add_sq)
            sig_add_pen_arr = sig_add_pen_arr.at[j_sig_add].set(sig_add_sq)

        sig_prop_vec = _flatten_sigma_tensor(sigma_prop, sigma_prop_ode_indices)
        sig_prop_pen_arr = jnp.zeros_like(sig_prop_vec) if sig_prop_vec is not None else jnp.zeros((0,), dtype=jnp.float64)
        pen_sig_prop = 0.0
        if len(sig_prop_j_list) > 0 and sig_prop_vec is not None and sig_prop_vec.size > 0:
            sig_prop_raw = jnp.log(jnp.maximum(sig_prop_vec, 1e-30)) if opt_sigma_log else sig_prop_vec
            sig_prop_sq = w_sig_prop * ((sig_prop_raw[j_sig_prop] - c_sig_prop) ** 2)
            pen_sig_prop = jnp.sum(sig_prop_sq)
            sig_prop_pen_arr = sig_prop_pen_arr.at[j_sig_prop].set(sig_prop_sq)

        meta_pen = pen_theta + pen_pop + pen_omega + pen_omega_iov + pen_sig_add + pen_sig_prop
        meta_full_arr = jnp.concatenate([pop_pen_arr, omega_pen_arr, sig_add_pen_arr, sig_prop_pen_arr, th_pen_arr])

        # 5. Combine with unmanaged base priors if present
        if base_reg_fn is not None:
            base_loss, (base_pen, base_full_arr) = base_reg_fn(
                total_loss,
                log_pop_coeff=log_pop_coeff,
                pop_coeff_unpack_map=pop_coeff_unpack_map,
                omega2=omega2,
                omega_unpack_map=omega_unpack_map,
                sigma2_add=sigma2_add,
                sigma_add_unpack_map=sigma_add_unpack_map,
                sigma_prop=sigma_prop,
                sigma_prop_unpack_map=sigma_prop_unpack_map,
                theta=theta,
                theta_unpack_map=theta_unpack_map,
                lambda_vec=lambda_vec,
                **kwargs,
            )
            total_pen = meta_pen + base_pen
            reg_loss = base_loss + meta_pen
            if hasattr(base_full_arr, "shape") and base_full_arr.shape == meta_full_arr.shape:
                combined_full_arr = base_full_arr + meta_full_arr
            else:
                combined_full_arr = meta_full_arr
            return reg_loss, (total_pen, combined_full_arr)
        else:
            reg_loss = total_loss + meta_pen
            return reg_loss, (meta_pen, meta_full_arr)

    meta_objective_regularization_func._is_meta_learning_closure = True
    meta_objective_regularization_func._lambdas = lambdas_arr
    meta_objective_regularization_func._meta_spec = meta_spec
    return meta_objective_regularization_func


# ==============================================================================
# WP-6.1C: Validation Objective Evaluator & Bilevel Outer IFT Hypergradients
# ==============================================================================


def evaluate_validation_nll_and_grad(
    model: Any,
    opt_params: Union[np.ndarray, jnp.ndarray],
    val_data: Optional[pd.DataFrame] = None,
    val_subject_indices: Optional[Sequence[int]] = None,
    val_model_cache: Optional[Any] = None,
) -> Tuple[float, jnp.ndarray, Any]:
    r"""Evaluate unregularized out-of-sample validation NLL and its exact gradient $\nabla_\beta \text{NLL}_{\text{val}}$.

    $$\text{NLL}_{\text{val}}(\beta) = \frac{1}{2}\mathcal{L}_{\text{val}}(\beta), \qquad \nabla_\beta \text{NLL}_{\text{val}}(\beta) = \frac{1}{2}\nabla_\beta \mathcal{L}_{\text{val}}(\beta)$$

    Parameters
    ----------
    model : CompartmentalModel
        Primary model providing configuration and scaling coordinates.
    opt_params : Union[np.ndarray, jnp.ndarray]
        Active optimizer vector $\beta \in \mathbb{R}^P$.
    val_data : Optional[pd.DataFrame], default=None
        Held-out validation subjects DataFrame.
    val_subject_indices : Optional[Sequence[int]], default=None
        Subject indices within the existing compiled model dataset.
    val_model_cache : Optional[CompartmentalModel], default=None
        Cached lightweight validation model clone to eliminate recompilation.

    Returns
    -------
    Tuple[float, jnp.ndarray, CompartmentalModel]
        `(val_nll, grad_val_beta, val_model_cache)`.
    """
    opt_params_arr = jnp.asarray(opt_params, dtype=jnp.float64)

    if val_data is not None:
        if val_model_cache is None:
            val_model = deepcopy(model)
            val_model.objective_regularization_func = objective_l2_passthrough
            val_model.log_to_mlflow = False
            # Recompile lightweight JAX objective on val_data with perform_fit=False
            val_model.fit2(val_data, perform_fit=False, post_fit=False, log_to_mlflow=False)
            val_model_cache = val_model

        eval_out = val_model_cache._jax_obj_and_grad_(opt_params_arr)
        if isinstance(eval_out[0], tuple):
            loss_val = float(eval_out[0][0])
        else:
            loss_val = float(eval_out[0])
        grad_val = jnp.asarray(eval_out[1], dtype=jnp.float64)

        val_nll = 0.5 * loss_val
        grad_val_beta = 0.5 * grad_val
        return val_nll, grad_val_beta, val_model_cache

    elif val_subject_indices is not None:
        bundle = model.compute_outer_hessian(
            params=opt_params_arr,
            include_regularization=False,
            return_bundle=True,
        )
        val_idx = np.asarray(list(val_subject_indices), dtype=np.int32)
        grad_i = bundle["grad_i_beta"]
        loss_i = bundle.get("subject_bundle", {}).get("loss_i", None)
        if loss_i is None and getattr(model, "_jax_obj_and_grad_", None) is not None:
            eval_out = model._jax_obj_and_grad_(opt_params_arr)
            if isinstance(eval_out[0], tuple) and len(eval_out[0]) >= 2 and isinstance(eval_out[0][1], dict):
                loss_i = eval_out[0][1].get("per_subject_loss", {}).get("loss_i", None)
        if loss_i is not None:
            val_loss = float(jnp.sum(loss_i[val_idx]))
        elif "unregularized_loss" in bundle:
            val_loss = float(bundle["unregularized_loss"]) * (len(val_idx) / float(grad_i.shape[0]))
        elif getattr(model, "fit_result_", None) is not None and getattr(model.fit_result_, "fun", None) is not None:
            val_loss = float(model.fit_result_.fun) * (len(val_idx) / float(grad_i.shape[0]))
        else:
            val_loss = 0.0

        val_grad = jnp.sum(grad_i[val_idx], axis=0)
        val_nll = 0.5 * val_loss
        grad_val_beta = 0.5 * val_grad
        return val_nll, grad_val_beta, model

    else:
        raise ValueError("Must provide either `val_data` (DataFrame) or `val_subject_indices` (Sequence[int]).")


def compute_outer_ift_hypergradient(
    opt_params_star: Union[np.ndarray, jnp.ndarray],
    lambdas: Union[np.ndarray, jnp.ndarray],
    meta_spec: MetaRegularizationSpec,
    R_train_beta: Union[np.ndarray, jnp.ndarray],
    grad_val_beta: Union[np.ndarray, jnp.ndarray],
    eig_floor: float = 1e-6,
    H_base_reg_beta: Optional[Union[np.ndarray, jnp.ndarray]] = None,
) -> Dict[str, Any]:
    r"""Compute analytical bilevel outer IFT hypergradients $\nabla_\lambda \text{NLL}_{\text{val}}$.

    At outer training stationarity $\nabla_\beta \text{NLL}_{\text{train}}(\hat{\beta}^*) + \nabla_\beta \mathcal{R}_{\text{NLL}}(\hat{\beta}^*, \lambda) = 0$:
    $$\left(\mathbf{R}_{\text{train}} + s_{\text{scale}}^2 \operatorname{diag}(\mathbf{A}\lambda)\right) w_{\text{adj}} = \nabla_\beta \text{NLL}_{\text{val}}(\hat{\beta}^*)$$
    $$\nabla_\lambda \text{NLL}_{\text{val}} = - \mathbf{J}_{\beta\lambda}^T w_{\text{adj}}, \qquad \frac{d\hat{\beta}^*}{d\lambda} = - \mathbf{H}_{\text{total}, \text{NLL}}^{-1} \mathbf{J}_{\beta\lambda}$$

    Parameters
    ----------
    opt_params_star : Union[np.ndarray, jnp.ndarray]
        Converged optimizer parameter vector $\hat{\beta}^* \in \mathbb{R}^P$.
    lambdas : Union[np.ndarray, jnp.ndarray]
        Meta-precision vector $\lambda \in \mathbb{R}_+^M$.
    meta_spec : MetaRegularizationSpec
        Meta-regularization specification.
    R_train_beta : Union[np.ndarray, jnp.ndarray]
        Observed Fisher Information matrix $\mathbf{R}_{\text{train}} = \frac{1}{2}\mathbf{H}_{\text{unreg}, \beta} \in \mathbb{R}^{P \times P}$.
    grad_val_beta : Union[np.ndarray, jnp.ndarray]
        Validation NLL gradient $\nabla_\beta \text{NLL}_{\text{val}}(\hat{\beta}^*) \in \mathbb{R}^P$.
    eig_floor : float, default=1e-6
        Spectral floor applied to $\mathbf{R}_{\text{train}}$.
    H_base_reg_beta : Optional[Union[np.ndarray, jnp.ndarray]], default=None
        Optional baseline regularization Hessian $\mathbf{H}_{\text{base\_reg}, \beta}$.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing `"hypergrad_lambda"`, `"hypergrad_log_lambda"`, `"adjoint_w"`,
        `"dbeta_dlambda"`, `"H_total_nll"`, and `"J_beta_lambda"`.
    """
    opt_params_arr = jnp.asarray(opt_params_star, dtype=jnp.float64)
    lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)
    grad_val_arr = jnp.asarray(grad_val_beta, dtype=jnp.float64)
    R_train_arr = jnp.asarray(R_train_beta, dtype=jnp.float64)
    R_train_sym = 0.5 * (R_train_arr + R_train_arr.T)

    if H_base_reg_beta is not None:
        R_train_sym = R_train_sym + 0.5 * jnp.asarray(H_base_reg_beta, dtype=jnp.float64)

    # 1. Spectral floor on R_train
    eigvals, V = jnp.linalg.eigh(R_train_sym)
    floored_eigvals = jnp.maximum(eigvals, eig_floor)
    R_train_floored = V @ jnp.diag(floored_eigvals) @ V.T

    # 2. Total outer Hessian on NLL scale
    s_scale = float(meta_spec.scaling_factor)
    A = meta_spec.group_membership_matrix()  # (P, M)
    P_lambda = (s_scale ** 2) * jnp.diag(A @ lambdas_arr)  # (P, P)
    H_total_nll = R_train_floored + P_lambda  # (P, P)

    # 3. Jacobi-equilibrated adjoint & sensitivity linear solves with explicit finite-check fallback.
    # Equilibration keeps Cholesky well-conditioned across mixed active/pruned coordinates (lambda spanning 1e-6..1e6),
    # and the finite check handles JAX/XLA Cholesky returning NaNs without raising a Python Exception.
    diag_raw = jnp.nan_to_num(jnp.diag(H_total_nll), nan=1.0, posinf=1e12, neginf=0.0)
    diag_scale = jnp.sqrt(jnp.maximum(diag_raw, max(float(eig_floor), 1e-12)))
    H_scaled = 0.5 * (H_total_nll + H_total_nll.T) / jnp.outer(diag_scale, diag_scale)

    def _solve_spd_equilibrated(rhs: jnp.ndarray) -> jnp.ndarray:
        rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
        rhs_scaled = rhs_arr / diag_scale if rhs_arr.ndim == 1 else rhs_arr / diag_scale[:, None]
        sol_scaled = jax.scipy.linalg.solve(H_scaled, rhs_scaled, assume_a="pos")

        def _fallback_eigh(_):
            eigvals_h, V_h = jnp.linalg.eigh(jnp.nan_to_num(H_scaled, nan=0.0, posinf=1e12, neginf=0.0))
            eigvals_h_safe = jnp.maximum(eigvals_h, 1e-8)
            rhs_clean = jnp.nan_to_num(rhs_scaled, nan=0.0)
            scale_div = eigvals_h_safe if rhs_arr.ndim == 1 else eigvals_h_safe[:, None]
            return V_h @ ((V_h.T @ rhs_clean) / scale_div)

        sol_scaled = jax.lax.cond(
            jnp.all(jnp.isfinite(sol_scaled)),
            lambda x: x,
            _fallback_eigh,
            sol_scaled,
        )
        return sol_scaled / diag_scale if rhs_arr.ndim == 1 else sol_scaled / diag_scale[:, None]

    w_adj = _solve_spd_equilibrated(grad_val_arr)

    # 4. Mixed derivative Jacobian J_beta_lambda = s_scale * (beta_unc - beta_0) * A
    beta_init = jnp.asarray(meta_spec.init_params_opt, dtype=jnp.float64)
    beta_unc = s_scale * opt_params_arr + beta_init
    beta_0 = meta_spec.prior_center_vector()
    Delta = beta_unc - beta_0  # (P,)
    J_beta_lambda = s_scale * (Delta[:, None] * A)  # (P, M)

    # 5. Contract hypergradient and parameter sensitivities
    hypergrad_lambda = - (J_beta_lambda.T @ w_adj)  # (M,)
    hypergrad_log_lambda = lambdas_arr * hypergrad_lambda  # (M,)
    dbeta_dlambda = - _solve_spd_equilibrated(J_beta_lambda)

    return {
        "hypergrad_lambda": hypergrad_lambda,
        "hypergrad_log_lambda": hypergrad_log_lambda,
        "adjoint_w": w_adj,
        "dbeta_dlambda": dbeta_dlambda,
        "H_total_nll": H_total_nll,
        "J_beta_lambda": J_beta_lambda,
    }


def optimize_hyperparameters_bilevel(
    model: Any,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    meta_spec: Optional[MetaRegularizationSpec] = None,
    ard_covariates: Union[bool, Sequence[str]] = True,
    super_subject_groups: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
    init_lambda: float = 1.0,
    max_outer_iters: int = 10,
    outer_lr: float = 0.5,
    outer_tol: float = 1e-4,
    hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
    eig_floor: float = 1e-6,
    lambda_bounds: Tuple[float, float] = (1e-6, 1e6),
    outer_method: Literal["line_search_gd", "lbfgsb"] = "line_search_gd",
    max_backtrack: int = 3,
    optimization_phase: Optional[
        Literal[
            "exploratory",
            "standard",
            "asymptotic",
            "verification",
            "hypergradient",
            "ard",
            "meta-learning",
        ]
    ] = None,
) -> Dict[str, Any]:
    r"""Optimize meta-hyperparameters $\lambda$ against validation loss via Bilevel Outer IFT.

    Parameters
    ----------
    model : CompartmentalModel
        Configured CompartmentalModel instance.
    train_data : pd.DataFrame
        Training dataset.
    val_data : pd.DataFrame
        Held-out validation dataset.
    meta_spec : Optional[MetaRegularizationSpec], default=None
        Meta-regularization specification. If None, built automatically.
    ard_covariates : Union[bool, Sequence[str]], default=True
        ARD covariate configuration.
    super_subject_groups : Optional[Dict[str, Union[str, Sequence[str]]]], default=None
        Super-subject grouping configuration.
    init_lambda : float, default=1.0
        Initial precision.
    max_outer_iters : int, default=10
        Maximum outer meta-iterations.
    outer_lr : float, default=0.5
        Initial step size / learning rate on log-scale hyperparameters $\tau = \ln \lambda$.
    outer_tol : float, default=1e-4
        Termination tolerance on $\|\nabla_\tau \text{NLL}_{\text{val}}\|_\infty$.
    hessian_method : Literal['auto', 'analytic_3rd', 'hybrid_ode_fd', 'hybrid_tangent_fd'], default='auto'
        Outer Hessian calculation method.
    eig_floor : float, default=1e-6
        Spectral floor on $\mathbf{R}_{\text{train}}$.
    lambda_bounds : Tuple[float, float], default=(1e-6, 1e6)
        Precision clipping bounds $[\lambda_{\min}, \lambda_{\max}]$.
    outer_method : Literal['line_search_gd', 'lbfgsb'], default='line_search_gd'
        Outer log-hyperparameter optimizer: backtracking gradient descent or `L-BFGS-B`.
    max_backtrack : int, default=3
        Maximum backtracking step-size halvings per outer step under `line_search_gd`.
    optimization_phase : Optional[str], default=None
        Optional optimization phase preset passed to `model.configure_optimization_phase`.

    Returns
    -------
    Dict[str, Any]
        Optimization results dictionary.
    """
    _sync_meta_optimization_phase(model, optimization_phase)

    if hasattr(model, "optimizer_outer_gtol") and float(outer_tol) < 5.0 * float(model.optimizer_outer_gtol):
        outer_gtol_val = float(model.optimizer_outer_gtol)
        warnings.warn(
            f"Doubly-outer hyperparameter tolerance (outer_tol={float(outer_tol):.2e}) is tighter than "
            f"5x Level-2 outer MAP tolerance (5 * {outer_gtol_val:.2e} = {5.0 * outer_gtol_val:.2e}). "
            "Hypergradient optimization over lambda may stall on inner-fit stationarity noise.",
            UserWarning,
            stacklevel=2,
        )

    if meta_spec is None:
        if not hasattr(model, "fit_result_summary_template"):
            model.fit2(train_data, perform_fit=False, post_fit=False, log_to_mlflow=False)
        meta_spec = build_meta_regularization_spec(
            model,
            ard_covariates=ard_covariates,
            super_subject_groups=super_subject_groups,
            init_lambda=init_lambda,
            data=train_data,
        )

    lambdas = meta_spec.init_lambda_vector()
    log_lmin, log_lmax = float(np.log(lambda_bounds[0])), float(np.log(lambda_bounds[1]))
    tau = np.clip(np.log(np.clip(lambdas, lambda_bounds[0], lambda_bounds[1])), log_lmin, log_lmax)
    val_model_cache = None
    history: List[Dict[str, Any]] = []
    state: Dict[str, Any] = {
        "prev_lambdas": None,
        "prev_R_train": None,
        "prev_H_base_reg": None,
    }

    def _eval_outer_iterate(iter_idx: int, tau_vec: np.ndarray) -> Dict[str, Any]:
        nonlocal val_model_cache
        curr_l = np.exp(tau_vec)
        _run_warm_started_inner_fit(
            model,
            train_data,
            curr_l,
            meta_spec,
            is_first_step=(state["prev_lambdas"] is None),
            prev_lambdas=state["prev_lambdas"],
            prev_R_train=state["prev_R_train"],
            H_base_reg_beta=state["prev_H_base_reg"],
        )

        bundle = model.compute_outer_hessian(
            include_regularization=False,
            hessian_method=hessian_method,
            return_bundle=True,
        )
        R_train = bundle["R_matrix"]
        _, H_base_reg_beta = _eval_unmanaged_base_prior_nll_and_hessian(
            model, model.fit_result_.x, meta_spec
        )
        state["prev_lambdas"] = curr_l.copy()
        state["prev_R_train"] = R_train
        state["prev_H_base_reg"] = H_base_reg_beta

        if getattr(model, "fit_result_", None) is not None and getattr(model.fit_result_, "fun", None) is not None:
            nll_train = 0.5 * float(model.fit_result_.fun)
        elif "subject_bundle" in bundle and "loss_i" in bundle["subject_bundle"]:
            nll_train = 0.5 * float(jnp.sum(bundle["subject_bundle"]["loss_i"]))
        elif "unregularized_loss" in bundle:
            nll_train = 0.5 * float(bundle["unregularized_loss"])
        else:
            nll_train = 0.0

        val_nll, grad_val, val_model_cache = evaluate_validation_nll_and_grad(
            model,
            model.fit_result_.x,
            val_data=val_data,
            val_model_cache=val_model_cache,
        )

        ift_res = compute_outer_ift_hypergradient(
            model.fit_result_.x,
            curr_l,
            meta_spec,
            R_train,
            grad_val,
            eig_floor=eig_floor,
            H_base_reg_beta=H_base_reg_beta,
        )
        grad_tau = np.asarray(ift_res["hypergrad_log_lambda"], dtype=np.float64)
        grad_norm = float(np.max(np.abs(grad_tau)))
        return {
            "iter": iter_idx,
            "lambdas": curr_l.copy(),
            "tau": tau_vec.copy(),
            "nll_train": nll_train,
            "nll_val": val_nll,
            "grad_tau": grad_tau.copy(),
            "grad_norm": grad_norm,
        }

    if outer_method == "lbfgsb":
        eval_counter = {"n": 0}

        def _lbfgsb_obj_and_grad(tau_vec: np.ndarray) -> Tuple[float, np.ndarray]:
            rec = _eval_outer_iterate(eval_counter["n"], np.asarray(tau_vec, dtype=np.float64))
            eval_counter["n"] += 1
            history.append(rec)
            return float(rec["nll_val"]), rec["grad_tau"]

        bounds = [(log_lmin, log_lmax)] * len(tau)
        scipy_minimize(
            _lbfgsb_obj_and_grad,
            tau,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max(1, max_outer_iters), "gtol": outer_tol, "ftol": 1e-10},
        )
        if len(history) == 0:
            history.append(_eval_outer_iterate(0, tau))
    else:
        curr_rec = _eval_outer_iterate(0, tau)
        history.append(curr_rec)

        for t in range(max_outer_iters - 1):
            if curr_rec["grad_norm"] < outer_tol:
                break

            grad_tau = curr_rec["grad_tau"]
            grad_norm = curr_rec["grad_norm"]
            dir_tau = grad_tau / max(grad_norm, 1.0)
            curr_tau = curr_rec["tau"]
            accepted_rec = None
            best_trial_rec = None

            for ls_i in range(max_backtrack + 1):
                alpha = outer_lr * (0.5 ** ls_i)
                tau_trial = np.clip(curr_tau - alpha * dir_tau, log_lmin, log_lmax)
                if np.allclose(tau_trial, curr_tau, atol=1e-12):
                    break
                trial_rec = _eval_outer_iterate(t + 1, tau_trial)
                if best_trial_rec is None or trial_rec["nll_val"] < best_trial_rec["nll_val"]:
                    best_trial_rec = trial_rec
                if trial_rec["nll_val"] <= curr_rec["nll_val"] + 1e-9:
                    accepted_rec = trial_rec
                    break

            if accepted_rec is None:
                if best_trial_rec is None:
                    break
                accepted_rec = best_trial_rec

            history.append(accepted_rec)
            curr_rec = accepted_rec

    # Identify best iterate by validation NLL
    best_idx = int(np.argmin([h["nll_val"] for h in history]))
    best_lambdas = history[best_idx]["lambdas"]
    last_lambdas = history[-1]["lambdas"]

    # Refit model at best lambdas if not already there
    if not np.allclose(best_lambdas, last_lambdas, rtol=1e-5):
        _run_warm_started_inner_fit(
            model,
            train_data,
            best_lambdas,
            meta_spec,
            is_first_step=False,
            prev_lambdas=state["prev_lambdas"],
            prev_R_train=state["prev_R_train"],
            H_base_reg_beta=state["prev_H_base_reg"],
        )

    result = {
        "best_lambdas": best_lambdas,
        "best_val_nll": history[best_idx]["nll_val"],
        "history": history,
        "meta_spec": meta_spec,
        "method": "bilevel_outer_ift",
        "outer_method": outer_method,
    }
    if getattr(model, "fit_result_", None) is not None:
        model.fit_result_.meta_learning = result
    model.meta_learning_result_ = result
    return result


# ==============================================================================
# WP-6.2: MacKay Empirical Bayes EM Loop & Super-Subject Pooling
# ==============================================================================


def _compute_cluster_score_outer_product(
    grad_i_beta: Optional[Union[np.ndarray, jnp.ndarray]],
    min_clusters: int = 10,
    emit_warning: bool = True,
) -> Optional[np.ndarray]:
    r"""Compute cluster score outer product $S_{\text{train}} = \sum_i s_i s_i^T$ where $s_i = \frac{1}{2} g_i$."""
    if grad_i_beta is None:
        return None
    grad_i_arr = np.asarray(grad_i_beta, dtype=np.float64)
    if grad_i_arr.ndim != 2:
        return None
    n_clusters, P = grad_i_arr.shape
    if n_clusters < min_clusters or n_clusters <= P:
        if emit_warning:
            warnings.warn(
                f"Cluster sample size (N={n_clusters}, P={P}) is insufficient for cluster-robust sandwich covariance "
                f"(requires N >= {min_clusters} and N > P). Falling back to sbl_marginal pruning.",
                UserWarning,
                stacklevel=2,
            )
        return None
    score_i = 0.5 * grad_i_arr
    return score_i.T @ score_i


def _extract_target_omega2_dict(model: Any) -> Dict[str, float]:
    r"""Extract inter-individual random effect variances $\omega_{\text{target}}^2$ from model metadata."""
    res: Dict[str, float] = {}
    if getattr(model, "_predict_unpack_", None) is not None and getattr(model, "fit_result_", None) is not None:
        unpacked = model._predict_unpack_(model.fit_result_.x)
        omega2_mat = np.asarray(unpacked.get("omega2", []))
        if hasattr(model, "omega_diag_names_jax_") and model.omega_diag_names_jax_:
            for k, pair in enumerate(model.omega_diag_names_jax_):
                coeff = pair[0][0] if getattr(model, "use_full_omega", False) else pair[0]
                if k < omega2_mat.shape[0]:
                    res[coeff] = float(omega2_mat[k, k])
            return res

    if hasattr(model, "fit_result_summary_template"):
        summary = model.fit_result_summary_template
        for _, row in summary.iterrows():
            log_name = str(row.get("log_name", ""))
            if log_name.startswith("omega_"):
                coeff = str(row.get("model_coeff", ""))
                if coeff:
                    val_log = float(row.get("init_val", 0.0))
                    res[coeff] = float(np.exp(val_log) ** 2)
    return res


def mackay_empirical_bayes_step(
    opt_params_star: Union[np.ndarray, jnp.ndarray],
    lambdas: Union[np.ndarray, jnp.ndarray],
    meta_spec: MetaRegularizationSpec,
    R_train_beta: Union[np.ndarray, jnp.ndarray],
    nll_train: float,
    eps_eb: float = 1e-8,
    eig_floor: float = 1e-6,
    gamma_min: float = 1e-6,
    lambda_bounds: Tuple[float, float] = (1e-6, 1e6),
    damping: float = 1.0,
    S_train: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    n_clusters: Optional[int] = None,
    ard_prune_method: Literal["fast_sbl", "cluster_robust", "variance_explained", "sbl_marginal"] = "fast_sbl",
    evidence_margin: float = 0.0,
    omega2_target_dict: Optional[Dict[str, float]] = None,
    bonferroni_correction: bool = True,
    alpha_cluster: float = 0.05,
    min_variance_explained: float = 0.25,
    min_clusters_for_sandwich: int = 10,
) -> Dict[str, Any]:
    r"""Execute a single closed-form Gull & MacKay Type-II Maximum Likelihood update.

    $$\mathbf{\Sigma}_{\text{post}} = \left(\tilde{\mathbf{R}}_{\text{train}, \text{unc}} + \operatorname{diag}(\mathbf{A}\lambda)\right)^{-1}$$
    $$\gamma_m = d_m - \lambda_m \sum_{k \in \mathcal{G}_m} [\mathbf{\Sigma}_{\text{post}}]_{kk}, \qquad \lambda_m^{\text{new}} = \frac{\gamma_m}{\sum_{k \in \mathcal{G}_m} (\hat{\beta}_{\text{unc}, k}^* - \beta_{0, k})^2 + d_m \epsilon_{\text{EB}}}$$

    Parameters
    ----------
    opt_params_star : Union[np.ndarray, jnp.ndarray]
        Active optimizer parameters at MAP stationarity $\hat{\beta}^* \in \mathbb{R}^P$.
    lambdas : Union[np.ndarray, jnp.ndarray]
        Current meta-precision vector $\lambda^{(t)} \in \mathbb{R}_+^M$.
    meta_spec : MetaRegularizationSpec
        Meta-regularization specification.
    R_train_beta : Union[np.ndarray, jnp.ndarray]
        Observed Fisher Information matrix $\mathbf{R}_{\text{train}} = \frac{1}{2}\mathbf{H}_{\text{unreg}, \beta} \in \mathbb{R}^{P \times P}$.
    nll_train : float
        Unregularized training NLL value $\frac{1}{2}\mathcal{L}_{\text{train}}(\hat{\beta}^*)$.
    eps_eb : float, default=1e-8
        Numerical floor on squared deviation denominator.
    eig_floor : float, default=1e-6
        Spectral floor on $\mathbf{R}_{\text{train}, \text{unc}}$.
    gamma_min : float, default=1e-6
        Lower floor on effective degrees of freedom $\gamma_m$.
    lambda_bounds : Tuple[float, float], default=(1e-6, 1e6)
        Precision bounds $[\lambda_{\min}, \lambda_{\max}]$.
    damping : float, default=1.0
        Log-space update damping factor ($1.0$ = full Gull-MacKay step).
    S_train : Optional[Union[np.ndarray, jnp.ndarray]], default=None
        Subject-level score outer product matrix $\mathbf{S} = \sum_{i=1}^N g_i g_i^T$.
    n_clusters : Optional[int], default=None
        Number of independent subject clusters $N$ for small-sample CR1 scaling and Student's $t$ critical threshold.
    ard_prune_method : Literal['fast_sbl', 'cluster_robust', 'variance_explained', 'sbl_marginal'], default='fast_sbl'
        Noise pruning criterion to resolve pseudoreplication harmonic stalls (Investigation 6, Section 6.4):
        - 'fast_sbl': Tipping & Faul (2003) fast marginal-likelihood SBL with start-sparse coordinate updates (Option 3A).
        - 'cluster_robust': Sandwich Wald statistic with CR1 correction and Student's t threshold (Option 3B).
        - 'variance_explained': Dimensionless variance explained ratio $\beta^2 / \omega^2$ (Deprecated).
        - 'sbl_marginal': Classical Tipping Sparse Bayesian Learning condition.
    omega2_target_dict : Optional[Dict[str, float]], default=None
        Dictionary mapping structural parameters to their inter-individual variance $\omega^2$.
    bonferroni_correction : bool, default=True
        Whether to apply Bonferroni correction ($\alpha / M$) to the cluster-robust critical threshold.
    alpha_cluster : float, default=0.05
        Significance level for cluster-robust Wald test.
    min_variance_explained : float, default=0.25
        Minimum fraction of random effect variance explained required to retain a covariate under Option 2.
    min_clusters_for_sandwich : int, default=10
        Minimum cluster sample size required for sandwich covariance estimation.

    Returns
    -------
    Dict[str, Any]
        Dictionary of updated precisions, degrees of freedom, and diagnostics.
    """
    if ard_prune_method == "variance_explained":
        warnings.warn(
            "ard_prune_method='variance_explained' is deprecated pending further investigation "
            "due to susceptibility to omega2-collapse. Consider 'cluster_robust' or 'fast_sbl'.",
            UserWarning,
            stacklevel=2,
        )

    s_scale = float(meta_spec.scaling_factor)
    beta_init = jnp.asarray(meta_spec.init_params_opt, dtype=jnp.float64)
    beta_unc = s_scale * jnp.asarray(opt_params_star, dtype=jnp.float64) + beta_init
    beta_0 = meta_spec.prior_center_vector()
    Delta = beta_unc - beta_0  # (P,)

    # 1. Transform R_train to uncentered parameter scale
    R_train_arr = jnp.asarray(R_train_beta, dtype=jnp.float64)
    R_train_unc = (1.0 / (s_scale ** 2)) * 0.5 * (R_train_arr + R_train_arr.T)

    # 2. Decompose and floor eigenvalues
    eigvals, V = jnp.linalg.eigh(R_train_unc)
    floored_eigvals = jnp.maximum(eigvals, eig_floor)
    R_train_unc_floored = V @ jnp.diag(floored_eigvals) @ V.T

    # 3. Posterior regularized information matrix & covariance
    A = meta_spec.group_membership_matrix()  # (P, M)
    lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)
    p_lambda = A @ lambdas_arr  # (P,)
    M_EB = R_train_unc_floored + jnp.diag(p_lambda)  # (P, P)

    # Note from user: Im not sure this patter is valid in jax, although this func blends numpy and jax . . . 
    # Note on R1.2: jnp.linalg.cholesky returns NaNs on non-PD matrices rather than raising Python exceptions.
    # We explicitly verify finite Cholesky factor before using triangular solve, falling back to eigendecomposition.
    L = jnp.linalg.cholesky(M_EB)
    if jnp.all(jnp.isfinite(L)):
        log_det_M_EB = 2.0 * float(jnp.sum(jnp.log(jnp.diag(L))))
        L_inv = jax.scipy.linalg.solve_triangular(L, jnp.eye(M_EB.shape[0]), lower=True)
        Sigma_post = L_inv.T @ L_inv
    else:
        warnings.warn(
            "Posterior regularized information M_EB is not positive definite (Cholesky produced NaNs). "
            "Falling back to eigenvalue decomposition with spectral floor.",
            UserWarning,
            stacklevel=2,
        )
        eigvals_m, V_m = jnp.linalg.eigh(M_EB)
        eigvals_m_floored = jnp.maximum(eigvals_m, max(float(eig_floor), 1e-6))
        Sigma_post = V_m @ jnp.diag(1.0 / eigvals_m_floored) @ V_m.T
        log_det_M_EB = float(jnp.sum(jnp.log(eigvals_m_floored)))

    sigma_post_kk = jnp.diag(Sigma_post)  # (P,)
    sigma_post_kk_np = np.asarray(sigma_post_kk, dtype=np.float64)
    Delta_np = np.asarray(Delta, dtype=np.float64)

    P = meta_spec.n_opt_params
    c_cr1 = 1.0
    if n_clusters is not None and n_clusters > P:
        c_cr1 = float(n_clusters) / float(n_clusters - P)

    # 3b. Evaluate cluster-robust sandwich covariance if S_train is provided
    V_sandwich_np = None
    if S_train is not None:
        S_train_arr = np.asarray(S_train, dtype=np.float64)
        S_train_unc = (1.0 / (s_scale ** 2)) * 0.5 * (S_train_arr + S_train_arr.T)
        Sigma_post_np = np.asarray(Sigma_post, dtype=np.float64)
        V_sandwich_np = c_cr1 * (Sigma_post_np @ S_train_unc @ Sigma_post_np)

    # 4. Gull-MacKay fixed-point update per group
    M = len(meta_spec.groups)
    gamma_group = np.zeros(M, dtype=np.float64)
    lambdas_raw = np.zeros(M, dtype=np.float64)
    d_m = np.zeros(M, dtype=np.float64)
    S2_m = np.zeros(M, dtype=np.float64)

    # Critical value for cluster-robust Wald test (Student's t_{N - P} if n_clusters > P else chi2_1)
    num_ard = sum(1 for g in meta_spec.groups if g.group_type == "ard_covariate")
    M_eff = max(num_ard if bonferroni_correction else 1, 1)
    alpha_eff = alpha_cluster / M_eff
    if n_clusters is not None and n_clusters > P:
        df_sand = n_clusters - P
        t_crit = float(student_t.ppf(1.0 - alpha_eff / 2.0, df=df_sand))
        z_crit_sq = t_crit ** 2
    else:
        z_crit_sq = float(chi2.ppf(1.0 - alpha_eff, df=1))

    for m, g in enumerate(meta_spec.groups):
        indices = list(g.opt_indices)
        dim_m = float(len(indices))
        d_m[m] = dim_m
        sum_sq = float(np.sum(Delta_np[indices] ** 2))
        S2_m[m] = sum_sq

        # Degrees of freedom: gamma_m = dim_m - lambda_m * sum_{k in G_m} Sigma_post[k, k]
        sigma_sum = float(np.sum(sigma_post_kk_np[indices]))
        gamma_val = float(dim_m - lambdas_arr[m] * sigma_sum)
        gamma_val = float(np.clip(gamma_val, gamma_min, dim_m))
        gamma_group[m] = gamma_val

        # Gull-MacKay / ARD covariate pruning logic
        if g.group_type == "ard_covariate":
            should_prune = False

            if ard_prune_method == "fast_sbl":
                k = indices[0]
                s_k = float(max(1.0 / sigma_post_kk_np[k] - lambdas_arr[m], 1e-12))
                q_k = float(Delta_np[k] / sigma_post_kk_np[k])
                q_sq = q_k ** 2
                if q_sq <= s_k:
                    should_prune = True
                else:
                    dL = 0.5 * ((q_sq - s_k) / s_k + np.log(s_k / q_sq))
                    if dL <= evidence_margin:
                        should_prune = True
                    else:
                        lambda_star = (s_k ** 2) / (q_sq - s_k)
                        lambdas_raw[m] = float(np.clip(lambda_star, lambda_bounds[0], min(lambda_bounds[1], 1e6)))
            else:
                # Gull-MacKay / Tipping Sparse Bayesian Learning update
                # By Tipping & Faul (2003, Theorem 1), for ARD covariates (dim_m == 1), when sum_sq <= sigma_sum,
                # the marginal likelihood has no interior stationary point and is strictly maximized at lambda -> infty.
                # We cap at min(lambda_bounds[1], 1e6) to maintain numerical conditioning (kappa <= 100) for inner quasi-Newton solvers.
                # Universal baseline: Tipping condition evaluated across other methods (R1.4)
                if dim_m == 1 and sum_sq <= sigma_sum:
                    should_prune = True
                elif ard_prune_method == "cluster_robust" and V_sandwich_np is not None:
                    k = indices[0]
                    v_sand_kk = max(float(V_sandwich_np[k, k]), 1e-12)
                    z_sand_sq = sum_sq / v_sand_kk
                    if z_sand_sq < z_crit_sq:
                        should_prune = True
                elif ard_prune_method == "variance_explained":
                    warnings.warn(
                        "ard_prune_method='variance_explained' is deprecated pending further investigation "
                        "due to susceptibility to omega2-collapse. Consider 'cluster_robust' or 'fast_sbl'.",
                        UserWarning,
                        stacklevel=2,
                    )
                    if omega2_target_dict is not None:
                        omega2_target = omega2_target_dict.get(g.target_coeff, None)
                        if omega2_target is not None and omega2_target > 0:
                            var_x = float(getattr(g, "var_x", 1.0))
                            r_cov_sq = (sum_sq * var_x) / omega2_target
                            if r_cov_sq < min_variance_explained:
                                should_prune = True
                elif ard_prune_method == "sbl_marginal":
                    # Already verified by universal Tipping check above
                    pass

            if should_prune:
                lambdas_raw[m] = float(min(lambda_bounds[1], 1e6))
            elif ard_prune_method != "fast_sbl":
                lambdas_raw[m] = gamma_val / (sum_sq + dim_m * eps_eb)
        else:
            lambdas_raw[m] = gamma_val / (sum_sq + dim_m * eps_eb)

    # 5. Damping in log-precision space and clipping
    log_curr = np.log(np.asarray(lambdas_arr))
    log_raw = np.log(np.clip(lambdas_raw, 1e-12, 1e12))
    log_new = (1.0 - damping) * log_curr + damping * log_raw
    lambdas_new = np.clip(np.exp(log_new), lambda_bounds[0], lambda_bounds[1])

    # For ARD covariates that hit the pruning condition, bypass damping so noise is eliminated immediately
    for m, g in enumerate(meta_spec.groups):
        if g.group_type == "ard_covariate" and lambdas_raw[m] >= min(lambda_bounds[1], 1e6):
            lambdas_new[m] = lambdas_raw[m]

    omega2_new = 1.0 / lambdas_new

    # 6. Outer Laplace negative log-evidence approximation
    pen_m = 0.5 * np.sum(np.asarray(lambdas_arr) * S2_m)
    log_lambda_term = 0.5 * np.sum(d_m * np.log(np.maximum(np.asarray(lambdas_arr), 1e-12)))
    neg_log_evidence = float(nll_train + pen_m - log_lambda_term + 0.5 * log_det_M_EB)

    # Parameter-level degrees of freedom
    gamma_param = np.clip(1.0 - np.asarray(p_lambda * sigma_post_kk), 0.0, 1.0)

    return {
        "lambdas_new": lambdas_new,
        "omega2_new": omega2_new,
        "gamma_group": gamma_group,
        "gamma_param": gamma_param,
        "neg_log_evidence": neg_log_evidence,
        "Sigma_post": Sigma_post,
        "sum_sq_dev": S2_m,
    }


def _run_warm_started_inner_fit(
    model: Any,
    data: pd.DataFrame,
    lambdas: Union[np.ndarray, jnp.ndarray],
    meta_spec: MetaRegularizationSpec,
    is_first_step: bool = False,
    prev_lambdas: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    prev_R_train: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    max_step_norm: float = 2.0,
    H_base_reg_beta: Optional[Union[np.ndarray, jnp.ndarray]] = None,
) -> Any:
    r"""Run warm-started inner parameter fit with updated regularization closure.

    When `not is_first_step` and both `prev_lambdas` and `prev_R_train` are available,
    applies the first-order implicit tangent Newton predictor step:
        \Delta \beta = - (\mathbf{R}_{\text{train}} + \frac{1}{2}\mathbf{H}_{\text{base\_reg}} + s_{\text{scale}}^2 \operatorname{diag}(\mathbf{A}\lambda))^{-1} \mathbf{J}_{\beta\lambda} \Delta\lambda
    to jump directly to the predicted quadratic minimum under the updated hyperparameter vector \lambda.
    This provides a truly warm start with \mathcal{O}(\|\Delta\lambda\|^2) residual gradient,
    bypassing the slow unconditioned curvature rebuilding in quasi-Newton optimizers.
    """
    reg_fn = _wrap_regularization_func(
        make_objective_regularization_func_for_lambda(model, meta_spec, lambdas)
    )
    model.objective_regularization_func = reg_fn

    outer_opt_name = str(getattr(model, "outer_optimizer", ""))
    if outer_opt_name.startswith("optimistix"):
        raise NotImplementedError(
            "`fit_empirical_bayes` and `fit_bilevel_hyperparameters` currently support SciPy outer "
            f"optimizers only (received '{outer_opt_name}'). Configure "
            "`outer_optimizer_config=OuterOptimizerConfig(method='scipy-l-bfgs-b')` or pass "
            "`optimization_phase='hypergradient'`."
        )

    orig_xtol = getattr(model, "optimizer_outer_xtol", None)
    orig_outer_cfg = getattr(model, "outer_optimizer_config", None)
    orig_scipy_opts = getattr(model, "scipy_options", None)
    min_m = str(getattr(model, "minimize_method", "trust-constr"))
    if orig_xtol is not None and float(orig_xtol) > 1e-5:
        model.optimizer_outer_xtol = 1e-5
    if orig_outer_cfg is not None and float(orig_outer_cfg.xtol) > 1e-5:
        tightened_cfg = replace(
            orig_outer_cfg,
            xtol=1e-5,
            linear_step_tol=None,
            optimizer_outer_xtol=None,
        )
        model.outer_optimizer_config = tightened_cfg
        model.scipy_options = tightened_cfg.to_scipy_options(min_m)
    elif orig_scipy_opts is not None and float(orig_scipy_opts.get("xtol", 0.0)) > 1e-5:
        updated_opts = dict(orig_scipy_opts)
        updated_opts["xtol"] = 1e-5
        model.scipy_options = updated_opts

    try:
        if is_first_step or not hasattr(model, "loss_static_kwargs_"):
            lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)
            model._fit_args_ = {"loss_kwargs": {"lambda_vec": lambdas_arr}}
            model.fit2(data, warm_start=False, perform_fit=True, post_fit=False, log_to_mlflow=False)
        else:
            beta_start = np.asarray(model.fit_result_.x, dtype=np.float64).copy()
            H_total_nll = None

            # Tangent Newton predictor warm start
            if (
                prev_lambdas is not None
                and prev_R_train is not None
                and getattr(model, "fit_result_", None) is not None
                and getattr(model.fit_result_, "x", None) is not None
            ):
                try:
                    beta_prev = np.asarray(model.fit_result_.x, dtype=np.float64)
                    curr_l = np.asarray(lambdas, dtype=np.float64)
                    prev_l = np.asarray(prev_lambdas, dtype=np.float64)
                    delta_l = curr_l - prev_l

                    A = meta_spec.group_membership_matrix()  # (P, M)
                    s_scale = float(meta_spec.scaling_factor)
                    beta_0 = np.asarray(meta_spec.prior_center_vector(), dtype=np.float64)

                    p_lambda_curr = A @ curr_l
                    H_reg_curr = (s_scale ** 2) * np.diag(p_lambda_curr)

                    R_sym = 0.5 * (np.asarray(prev_R_train, dtype=np.float64) + np.asarray(prev_R_train, dtype=np.float64).T)
                    if H_base_reg_beta is not None:
                        H_base_arr = np.asarray(H_base_reg_beta, dtype=np.float64)
                        R_sym = R_sym + 0.25 * (H_base_arr + H_base_arr.T)
                    H_total_nll = R_sym + H_reg_curr + 1e-6 * np.eye(len(beta_prev))

                    delta_grad_reg = (s_scale ** 2) * (A @ delta_l) * (beta_prev - beta_0)
                    delta_beta = - np.linalg.solve(H_total_nll, delta_grad_reg)

                    if np.all(np.isfinite(delta_beta)):
                        step_norm = float(np.linalg.norm(delta_beta))
                        if step_norm > max_step_norm:
                            delta_beta = delta_beta * (max_step_norm / step_norm)
                        beta_warm = beta_prev + delta_beta
                        if np.all(np.isfinite(beta_warm)):
                            beta_start = beta_warm
                except (np.linalg.LinAlgError, FloatingPointError) as exc:
                    warnings.warn(
                        f"Tangent Newton predictor step failed with numerical error ({exc}). "
                        "Falling back to previous MAP estimate warm-start.",
                        UserWarning,
                        stacklevel=2,
                    )

            extra_options: Dict[str, Any] = {}
            outer_opt = str(getattr(model, "outer_optimizer", ""))
            if H_total_nll is not None and "bfgs" in outer_opt.lower() and "l-bfgs" not in outer_opt.lower() and "l-bfgs" not in min_m.lower():
                try:
                    eig_h, V_h = np.linalg.eigh(0.5 * (H_total_nll + H_total_nll.T))
                    H_bfgs_pd = V_h @ np.diag(np.maximum(eig_h, 1e-6)) @ V_h.T
                    extra_options["hess_inv0"] = 0.5 * np.linalg.inv(H_bfgs_pd)
                except Exception:
                    pass

            lambdas_arr = jnp.asarray(lambdas, dtype=jnp.float64)
            fit_args = {"loss_kwargs": {"lambda_vec": lambdas_arr}}
            model._fit_args_ = fit_args
            if hasattr(model.objective_regularization_func, "_lambdas"):
                model.objective_regularization_func._lambdas = lambdas_arr

            # Run outer optimizer using the shared solver/callback builder without recompilation
            t0_opt = time.perf_counter()
            if hasattr(model, "_build_scipy_solver_and_callback"):
                solver, log_step_cb = model._build_scipy_solver_and_callback(
                    obj_and_grad_fn=model._jax_obj_and_grad_,
                    extra_options=extra_options or None,
                    has_aux=True,
                    jit_override=False,
                )
            else:
                options = model.outer_optimizer_config.to_scipy_options(min_m)
                if getattr(model, "scipy_options", None) is not None:
                    options.update(model.scipy_options)
                options.update(extra_options)
                solver = LoggingScipyWrapper(
                    method=model.minimize_method,
                    dtype=np.float64,
                    fun=model._jax_obj_and_grad_,
                    maxiter=model.scipy_maxiter,
                    tol=None,
                    options=options,
                    value_and_grad=True,
                    jit=False,
                    callback=None,
                    has_aux=True,
                )
                log_step_cb = None

            res = solver.run(jnp.asarray(beta_start, dtype=jnp.float64), None, fit_args)
            opt_time = time.perf_counter() - t0_opt
            fitted_params, fitted_state = res

            bfgs_hess_inv = getattr(fitted_state, "hess_inv", None)
            fun_val = float(fitted_state.fun_val) if hasattr(fitted_state, "fun_val") else float(fitted_state.fun)
            fit_success = bool(fitted_state.success)
            if log_step_cb is not None and log_step_cb.termination_requested:
                fit_success = True
            model.fit_result_ = FitResult(
                fit_method="jaxopt-scipy",
                x=fitted_params,
                state=fitted_state,
                fun=fun_val,
                nfev=int(getattr(fitted_state, "num_fun_eval", getattr(fitted_state, "nfev", 0))),
                nit=int(getattr(fitted_state, "iter_num", getattr(fitted_state, "nit", 0))),
                success=fit_success,
                aux=getattr(fitted_state, "aux", None),
                bfgs_hess_inv=bfgs_hess_inv,
                run_id=model.mlflow_run_id_,
                fit_id=model.fit_id,
                opt_time=opt_time,
                execution_time=getattr(fitted_state, "execution_time", None),
            )
            if getattr(model.fit_result_, "aux", None) is not None and isinstance(model.fit_result_.aux, dict) and "b_i" in model.fit_result_.aux:
                model.fit_result_.b_i = np.asarray(model.fit_result_.aux["b_i"])
    finally:
        if orig_xtol is not None:
            model.optimizer_outer_xtol = orig_xtol
        if orig_outer_cfg is not None:
            model.outer_optimizer_config = orig_outer_cfg
        model.scipy_options = orig_scipy_opts

    return model


def fit_empirical_bayes(
    model: Any,
    data: pd.DataFrame,
    meta_spec: Optional[MetaRegularizationSpec] = None,
    ard_covariates: Union[bool, Sequence[str]] = True,
    super_subject_groups: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
    init_lambda: float = 1.0,
    max_em_iters: int = 5,
    gamma_prune_threshold: float = 0.05,
    em_tol: float = 1e-3,
    hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
    eps_eb: float = 1e-8,
    eig_floor: float = 1e-6,
    lambda_bounds: Tuple[float, float] = (1e-6, 1e6),
    damping: float = 1.0,
    zero_pruned_covariates: bool = False,
    run_post_fit: bool = True,
    log_to_mlflow: Optional[bool] = None,
    ard_prune_method: Literal["fast_sbl", "cluster_robust", "variance_explained", "sbl_marginal"] = "fast_sbl",
    start_sparse: Optional[bool] = None,
    evidence_margin: Optional[float] = None,
    bonferroni_correction: bool = True,
    alpha_cluster: float = 0.05,
    min_variance_explained: float = 0.25,
    min_clusters_for_sandwich: int = 10,
    optimization_phase: Optional[
        Literal[
            "exploratory",
            "standard",
            "asymptotic",
            "verification",
            "hypergradient",
            "ard",
            "meta-learning",
        ]
    ] = None,
) -> Dict[str, Any]:
    r"""Fit model with MacKay Type-II Maximum Likelihood EM for ARD covariate screening & super-subject pooling.

    Parameters
    ----------
    model : CompartmentalModel
        Configured CompartmentalModel instance.
    data : pd.DataFrame
        Observed pharmacokinetic dataset.
    meta_spec : Optional[MetaRegularizationSpec], default=None
        Meta-regularization specification. If None, built automatically.
    ard_covariates : Union[bool, Sequence[str]], default=True
        ARD covariate configuration.
    super_subject_groups : Optional[Dict[str, Union[str, Sequence[str]]]], default=None
        Super-subject grouping configuration.
    init_lambda : float, default=1.0
        Initial precision for created hyperparameter groups.
    max_em_iters : int, default=5
        Maximum MacKay EM outer iterations.
    gamma_prune_threshold : float, default=0.05
        Degrees of freedom threshold below which covariates are flagged as pruned.
    em_tol : float, default=1e-3
        Termination tolerance on $\max_m |\gamma_m^{(t)} - \gamma_m^{(t-1)}|$.
    hessian_method : Literal['auto', 'analytic_3rd', 'hybrid_ode_fd', 'hybrid_tangent_fd'], default='auto'
        Outer Hessian calculation engine.
    eps_eb : float, default=1e-8
        Numerical floor on squared deviation denominator.
    eig_floor : float, default=1e-6
        Spectral floor on $\mathbf{R}_{\text{train}}$.
    lambda_bounds : Tuple[float, float], default=(1e-6, 1e6)
        Precision bounds $[\lambda_{\min}, \lambda_{\max}]$.
    damping : float, default=1.0
        Log-space update damping factor.
    zero_pruned_covariates : bool, default=False
        If True, zeroes out pruned covariates in the final model fit.
    run_post_fit : bool, default=True
        Whether to execute `model.post_fit(...)` upon convergence.
    log_to_mlflow : Optional[bool], default=None
        MLflow logging toggle.
    ard_prune_method : Literal['fast_sbl', 'cluster_robust', 'variance_explained', 'sbl_marginal'], default='fast_sbl'
        Pruning criterion to resolve pseudoreplication harmonic stalls (Investigation 6, Section 6.4):
        - 'fast_sbl': Tipping & Faul (2003) fast marginal-likelihood SBL with start-sparse initialization (Option 3A).
        - 'cluster_robust': Sandwich Wald test with small-sample CR1 scaling and Student's t threshold (Option 3B).
        - 'variance_explained': Dimensionless variance explained ratio $\beta^2 / \omega^2$ (Deprecated).
        - 'sbl_marginal': Classical Tipping Sparse Bayesian Learning condition.
    start_sparse : Optional[bool], default=None
        Whether to start with all ARD covariate precisions initialized at lambda_max (defaults to True under 'fast_sbl').
    bonferroni_correction : bool, default=True
        Whether to apply Bonferroni correction to the cluster-robust critical threshold.
    alpha_cluster : float, default=0.05
        Significance level for cluster-robust Wald test.
    min_variance_explained : float, default=0.25
        Minimum fraction of random effect variance explained required to retain a covariate under Option 2.
    min_clusters_for_sandwich : int, default=10
        Minimum cluster sample size required for sandwich covariance estimation.

    Returns
    -------
    Dict[str, Any]
        Complete meta-learning diagnostics dictionary including summary DataFrames.
    """
    if ard_prune_method == "variance_explained":
        warnings.warn(
            "ard_prune_method='variance_explained' is deprecated pending further investigation "
            "due to susceptibility to omega2-collapse. Consider 'cluster_robust' or 'fast_sbl'.",
            UserWarning,
            stacklevel=2,
        )

    # 0. Synchronize optimization phase and tolerances
    _sync_meta_optimization_phase(model, optimization_phase)

    # 1. Initialize parameters and build spec if needed
    if meta_spec is None:
        if not hasattr(model, "fit_result_summary_template"):
            model.fit2(data, perform_fit=False, post_fit=False, log_to_mlflow=False)
        meta_spec = build_meta_regularization_spec(
            model,
            ard_covariates=ard_covariates,
            super_subject_groups=super_subject_groups,
            init_lambda=init_lambda,
            data=data,
        )

    lambdas = meta_spec.init_lambda_vector().copy()
    use_start_sparse = (ard_prune_method == "fast_sbl") if start_sparse is None else bool(start_sparse)
    if use_start_sparse:
        for m, g in enumerate(meta_spec.groups):
            if g.group_type == "ard_covariate":
                lambdas[m] = float(min(lambda_bounds[1], 1e6))

    em_history = []
    last_eb_step = None
    prev_lambdas = None
    prev_R_train = None
    prev_H_base_reg = None
    prev_beta = None

    def _compute_eb_curvature_and_nll(bundle: Dict[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        R_base = np.asarray(bundle["R_matrix"], dtype=np.float64)
        base_nll, H_base_reg_beta = _eval_unmanaged_base_prior_nll_and_hessian(
            model, model.fit_result_.x, meta_spec
        )
        R_eff = R_base
        if H_base_reg_beta is not None:
            H_base_arr = np.asarray(H_base_reg_beta, dtype=np.float64)
            R_eff = R_base + 0.25 * (H_base_arr + H_base_arr.T)

        fit_aux = getattr(getattr(model, "fit_result_", None), "aux", None)
        if isinstance(fit_aux, dict) and "unregularized_loss" in fit_aux:
            nll_eff = 0.5 * float(fit_aux["unregularized_loss"]) + (float(base_nll) if base_nll is not None else 0.0)
        elif getattr(model, "fit_result_", None) is not None and getattr(model.fit_result_, "fun", None) is not None:
            nll_eff = 0.5 * float(model.fit_result_.fun)
        elif "subject_bundle" in bundle and "loss_i" in bundle["subject_bundle"]:
            nll_eff = 0.5 * float(jnp.sum(bundle["subject_bundle"]["loss_i"])) + (float(base_nll) if base_nll is not None else 0.0)
        elif "unregularized_loss" in bundle:
            nll_eff = 0.5 * float(bundle["unregularized_loss"]) + (float(base_nll) if base_nll is not None else 0.0)
        else:
            nll_eff = float(base_nll) if base_nll is not None else 0.0
        return R_eff, (np.asarray(H_base_reg_beta, dtype=np.float64) if H_base_reg_beta is not None else None), nll_eff

    # 2. Outer MacKay EM loop
    for t in range(max_em_iters):
        if getattr(model, "fit_result_", None) is not None and getattr(model.fit_result_, "x", None) is not None:
            prev_beta = np.asarray(model.fit_result_.x, dtype=np.float64).copy()

        _run_warm_started_inner_fit(
            model,
            data,
            lambdas,
            meta_spec,
            is_first_step=(t == 0),
            prev_lambdas=prev_lambdas,
            prev_R_train=prev_R_train,
            H_base_reg_beta=prev_H_base_reg,
        )

        # Evaluate Observed Fisher Information (+ unmanaged base prior curvature if active)
        bundle = model.compute_outer_hessian(
            include_regularization=False,
            hessian_method=hessian_method,
            return_bundle=True,
        )
        R_train_eff, H_base_reg_curr, nll_train_eff = _compute_eb_curvature_and_nll(bundle)
        prev_lambdas = lambdas.copy()
        prev_R_train = bundle["R_matrix"]
        prev_H_base_reg = H_base_reg_curr

        # Extract cluster scores S_train = sum_i s_i s_i^T only when sandwich inference is requested
        S_train = _compute_cluster_score_outer_product(
            bundle.get("grad_i_beta", None),
            min_clusters=min_clusters_for_sandwich,
            emit_warning=(t == 0 and ard_prune_method == "cluster_robust"),
        )

        n_clusters_val = None
        if "grad_i_beta" in bundle and bundle["grad_i_beta"] is not None:
            n_clusters_val = int(bundle["grad_i_beta"].shape[0])

        margin_val = 0.0
        if evidence_margin is not None:
            margin_val = float(evidence_margin)
        elif ard_prune_method == "fast_sbl" and n_clusters_val is not None and n_clusters_val > 1:
            margin_val = 0.5 * float(np.log(n_clusters_val))

        omega2_target_dict = _extract_target_omega2_dict(model)

        # Closed-form Gull & MacKay EM step
        eb_step = mackay_empirical_bayes_step(
            model.fit_result_.x,
            lambdas,
            meta_spec,
            R_train_eff,
            nll_train_eff,
            eps_eb=eps_eb,
            eig_floor=eig_floor,
            gamma_min=1e-6,
            lambda_bounds=lambda_bounds,
            damping=damping,
            S_train=S_train,
            n_clusters=n_clusters_val,
            ard_prune_method=ard_prune_method,
            evidence_margin=margin_val,
            omega2_target_dict=omega2_target_dict,
            bonferroni_correction=bonferroni_correction,
            alpha_cluster=alpha_cluster,
            min_variance_explained=min_variance_explained,
        )
        last_eb_step = eb_step

        em_history.append({
            "iter": t,
            "lambdas": lambdas.copy(),
            "gamma_group": eb_step["gamma_group"].copy(),
            "neg_log_evidence": eb_step["neg_log_evidence"],
            "nll_train": nll_train_eff,
        })

        # Check convergence: do not break early if any ARD covariate has an intermediate degree of freedom (0.05 < gamma < 0.85)
        # while parameters are still moving. Uses (delta_gamma < em_tol and delta_beta < 1e-4) in place of relative lambda delta
        # because pruned ARD precisions can jump across Tipping boundaries without moving beta or gamma.
        has_unpruned_intermediate = False
        for m, g in enumerate(meta_spec.groups):
            if g.group_type == "ard_covariate":
                g_val = float(eb_step["gamma_group"][m])
                if 0.05 < g_val < 0.85:
                    has_unpruned_intermediate = True
                    break

        if t >= 1 and not has_unpruned_intermediate:
            delta_gamma = float(np.max(np.abs(eb_step["gamma_group"] - em_history[t - 1]["gamma_group"])))
            delta_beta = (
                float(np.max(np.abs(model.fit_result_.x - prev_beta)))
                if (prev_beta is not None and getattr(model, "fit_result_", None) is not None and getattr(model.fit_result_, "x", None) is not None)
                else 1.0
            )
            if delta_gamma < em_tol and delta_beta < 1e-4:
                lambdas = eb_step["lambdas_new"]
                break

        lambdas = eb_step["lambdas_new"]

    # 3. Final parameter refinement at converged lambdas
    _run_warm_started_inner_fit(
        model,
        data,
        lambdas,
        meta_spec,
        is_first_step=False,
        prev_lambdas=prev_lambdas,
        prev_R_train=prev_R_train,
        H_base_reg_beta=prev_H_base_reg,
    )

    # Re-evaluate final empirical Bayes degrees of freedom and diagnostics under converged lambdas
    bundle_final = model.compute_outer_hessian(
        include_regularization=False,
        return_bundle=True,
        hessian_method=hessian_method,
    )
    R_train_final_eff, _, nll_train_final_eff = _compute_eb_curvature_and_nll(bundle_final)
    S_train_final = _compute_cluster_score_outer_product(
        bundle_final.get("grad_i_beta", None),
        min_clusters=min_clusters_for_sandwich,
        emit_warning=False,
    )

    omega2_dict_final = _extract_target_omega2_dict(model)
    n_clusters_final = None
    if "grad_i_beta" in bundle_final and bundle_final["grad_i_beta"] is not None:
        n_clusters_final = int(bundle_final["grad_i_beta"].shape[0])

    margin_final = 0.0
    if evidence_margin is not None:
        margin_final = float(evidence_margin)
    elif ard_prune_method == "fast_sbl" and n_clusters_final is not None and n_clusters_final > 1:
        margin_final = 0.5 * float(np.log(n_clusters_final))

    last_eb_step = mackay_empirical_bayes_step(
        model.fit_result_.x,
        lambdas,
        meta_spec,
        R_train_final_eff,
        nll_train_final_eff,
        eps_eb=eps_eb,
        eig_floor=eig_floor,
        gamma_min=1e-6,
        lambda_bounds=lambda_bounds,
        damping=damping,
        S_train=S_train_final,
        n_clusters=n_clusters_final,
        ard_prune_method=ard_prune_method,
        evidence_margin=margin_final,
        omega2_target_dict=omega2_dict_final,
        bonferroni_correction=bonferroni_correction,
        alpha_cluster=alpha_cluster,
        min_variance_explained=min_variance_explained,
    )

    # 4. Construct ARD summary DataFrame
    s_scale = float(meta_spec.scaling_factor)
    beta_init = np.asarray(meta_spec.init_params_opt, dtype=np.float64)
    beta_star = np.asarray(model.fit_result_.x, dtype=np.float64)
    beta_unc = s_scale * beta_star + beta_init
    beta_0 = np.asarray(meta_spec.prior_center_vector(), dtype=np.float64)

    x_zeroed = beta_star.copy() if zero_pruned_covariates else None
    any_zeroed = False

    ard_rows = []
    for m, g in enumerate(meta_spec.groups):
        if g.group_type == "ard_covariate":
            k = g.opt_indices[0]
            p_name = g.param_names[0]
            est_val = float(beta_unc[k])
            gamma_val = float(last_eb_step["gamma_group"][m])
            prec_val = float(lambdas[m])
            prior_sd = float(1.0 / np.sqrt(prec_val))
            pruned = bool(gamma_val < gamma_prune_threshold or prec_val >= 0.99 * min(lambda_bounds[1], 1e6))
            selected = not pruned

            if zero_pruned_covariates and pruned and x_zeroed is not None:
                x_zeroed[k] = (float(beta_0[k]) - float(beta_init[k])) / s_scale
                est_val = float(beta_0[k])
                any_zeroed = True

            ard_rows.append({
                "group_name": g.name,
                "param_name": p_name,
                "target_coeff": g.target_coeff,
                "group_type": g.group_type,
                "estimate": est_val,
                "prior_center": float(beta_0[k]),
                "gamma": gamma_val,
                "lambda_precision": prec_val,
                "prior_sd": prior_sd,
                "selected": selected,
                "pruned": pruned,
            })

    if zero_pruned_covariates and any_zeroed and x_zeroed is not None:
        model.fit_result_.x = x_zeroed
        if callable(getattr(model, "_jax_objective_function_", None)):
            try:
                fit_args = getattr(model, "_fit_args_", None)
                eval_out = (
                    model._jax_objective_function_(jnp.asarray(x_zeroed, dtype=jnp.float64), fit_args)
                    if fit_args is not None
                    else model._jax_objective_function_(jnp.asarray(x_zeroed, dtype=jnp.float64))
                )
                if isinstance(eval_out, tuple) and len(eval_out) == 2:
                    eval_loss, eval_aux = eval_out
                    model.fit_result_.fun = float(eval_loss)
                    model.fit_result_.aux = eval_aux
                    if isinstance(eval_aux, dict) and "b_i" in eval_aux:
                        model.fit_result_.b_i = np.asarray(eval_aux["b_i"])
                else:
                    model.fit_result_.fun = float(eval_out)
            except Exception:
                pass

    ard_summary_df = pd.DataFrame(ard_rows) if len(ard_rows) > 0 else pd.DataFrame(
        columns=["group_name", "param_name", "target_coeff", "group_type", "estimate", "prior_center", "gamma", "lambda_precision", "prior_sd", "selected", "pruned"]
    )

    # 5. Construct Pooling summary DataFrame
    pool_rows = []
    for m, g in enumerate(meta_spec.groups):
        if g.group_type == "super_subject_pool":
            n_levels = len(g.opt_indices)
            gamma_tot = float(last_eb_step["gamma_group"][m])
            mean_gamma = gamma_tot / float(n_levels)
            prec_val = float(lambdas[m])
            omega2_pool = float(1.0 / prec_val)
            omega_sd = float(np.sqrt(omega2_pool))
            level_ests = [float(beta_unc[k]) for k in g.opt_indices]
            emp_var = float(np.var(level_ests))
            shrinkage_ratio = float(emp_var / (omega2_pool + 1e-12))

            pool_rows.append({
                "group_name": g.name,
                "target_coeff": g.target_coeff,
                "n_levels": n_levels,
                "gamma_total": gamma_tot,
                "mean_gamma_per_level": mean_gamma,
                "lambda_precision": prec_val,
                "omega2_pool": omega2_pool,
                "omega_sd_pool": omega_sd,
                "empirical_var_levels": emp_var,
                "shrinkage_ratio": shrinkage_ratio,
            })

    pooling_summary_df = pd.DataFrame(pool_rows) if len(pool_rows) > 0 else pd.DataFrame(
        columns=["group_name", "target_coeff", "n_levels", "gamma_total", "mean_gamma_per_level", "lambda_precision", "omega2_pool", "omega_sd_pool", "empirical_var_levels", "shrinkage_ratio"]
    )

    result = {
        "lambdas": lambdas,
        "omega2": 1.0 / lambdas,
        "gamma_group": last_eb_step["gamma_group"] if last_eb_step is not None else np.zeros((0,)),
        "ard_summary_df": ard_summary_df,
        "pooling_summary_df": pooling_summary_df,
        "em_history": em_history,
        "meta_spec": meta_spec,
        "eb_step_last": last_eb_step,
        "method": "mackay_empirical_bayes_em",
        "ard_prune_method": ard_prune_method,
    }
    if getattr(model, "fit_result_", None) is not None:
        model.fit_result_.meta_learning = result
    model.meta_learning_result_ = result

    # 6. Execute post-fit (attaching meta_learning first so MLflow post_fit logs Stage 6 artifacts)
    log_to_mlflow_eff = (
        bool(getattr(model, "log_to_mlflow", False))
        if log_to_mlflow is None
        else bool(log_to_mlflow)
    )
    if run_post_fit:
        if log_to_mlflow_eff and getattr(model, "mlflow_run_id_", None) is None:
            import mlflow
            if hasattr(model, "_initalize_mlflow_experiment"):
                model._initalize_mlflow_experiment()
            active_run = mlflow.active_run()
            if active_run is not None:
                model.mlflow_run_id_ = active_run.info.run_id
                model.post_fit(hessian_method=hessian_method, log_to_mlflow=True)
            else:
                run_name = (
                    model._generate_fitted_model_name(ignore_fit_status=True)
                    if hasattr(model, "_generate_fitted_model_name")
                    else "empirical_bayes"
                )
                with mlflow.start_run(run_name=run_name) as run:
                    model.mlflow_run_id_ = run.info.run_id
                    model.post_fit(hessian_method=hessian_method, log_to_mlflow=True)
        else:
            model.post_fit(hessian_method=hessian_method, log_to_mlflow=log_to_mlflow_eff)

    return result


def prepare_super_subject_columns(
    df: pd.DataFrame,
    group_col: str,
    target_coeff: str,
    prefix: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[ObjectiveFunctionColumn], List[str]]:
    r"""Prepare one-hot indicator columns and ObjectiveFunctionColumn specs for super-subject pooling.

    Parameters
    ----------
    df : pd.DataFrame
        Observed clinical dataset containing grouping column `group_col`.
    group_col : str
        Categorical or integer column name (e.g., 'SITE' or 'INVESTIGATOR').
    target_coeff : str
        Target structural parameter affected by the group effect (e.g., 'cl').
    prefix : Optional[str], default=None
        Prefix for generated indicator columns (defaults to `group_col`).

    Returns
    -------
    Tuple[pd.DataFrame, List[ObjectiveFunctionColumn], List[str]]
        - `df_with_dummies`: DataFrame containing added binary indicator columns.
        - `cov_column_specs`: List of ObjectiveFunctionColumn specs ready for `dep_vars`.
        - `col_names`: List of generated column names.
    """
    df_out = df.copy()
    prefix_str = str(prefix) if prefix is not None else str(group_col)
    unique_levels = sorted(df[group_col].dropna().unique())

    col_names = []
    cov_specs = []

    for level in unique_levels:
        c_name = f"{prefix_str}_{level}"
        df_out[c_name] = (df_out[group_col] == level).astype(np.float64)
        col_names.append(c_name)
        cov_specs.append(
            ObjectiveFunctionColumn(
                coeff_name=target_coeff,
                column_name=c_name,
                model_method="linear",
                optimization_init_val=0.0,
            )
        )

    return df_out, cov_specs, col_names

from __future__ import annotations

from contextlib import nullcontext
import mlflow.data.pandas_dataset
from scipy.integrate import solve_ivp
import numpy as np
import scipy.optimize
from tqdm import tqdm
from scipy.optimize import minimize
from joblib import dump, load
from functools import partial
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Callable, Dict, List, Literal, Optional, Self, Sequence, Tuple, Type, Union
from joblib import Parallel, delayed
from numba import njit
from scipy.special import huber
import os
import time
import warnings
import inspect
import ast
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import approx_fprime
from line_profiler import profile
from typing import Literal, Tuple, Union
import scipy
from scipy.optimize._minimize import MINIMIZE_METHODS_NEW_CB
import joblib as jb
from typing import Self
from .diffeqs import PKBaseODE
import uuid
import mlflow
import multiprocessing
import jax.numpy as jnp
from itertools import product
from .jax_utils import (
    create_jax_objective,
    create_aug_dynamics_ode,
    create_local_aug_dynamics_ode,
    create_2ndorder_aug_dynamics_ode,
    create_2ndorder_local_aug_dynamics_ode,
    create_3rdorder_aug_dynamics_ode,
    create_3rdorder_local_aug_dynamics_ode,
    predict_with_params,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEiLoss,
    FOCEiExactLoss,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    TrueLaplaceLoss,
    Laplace_approx_neg2ll_loss_jax_iftINNER_EXACT,
    UnpackerStaticKwargs,
    LossStaticKwargs,
    DynamicLossKwargs,
    UnpackedParams,
    ObjectiveArgs,
    get_error_model_functions,
    propagate_sigma2_combined,
    propagate_sigma2_additive,
    propagate_sigma2_proportional,
    compute_analytic_outer_hessian,
    create_jitted_analytic_outer_hessian,
    extract_3rdorder_sensitivity_jet_batch,
    compute_focei_outer_hessian_from_jet_batch,
    extract_2ndorder_sensitivity_jet_batch,
    extract_anchored_fd_3rdorder_sensitivity_jet_batch,
    compute_focei_outer_hessian_hybrid_tangent_fd_batch,
    resolve_jet_mode_solver_aware,
    resolve_outer_hessian_method,
    compute_outer_hessian_jax,
)
from .compositional_jet_solver import (
    create_compositional_1storder_ode,
    create_compositional_2ndorder_ode,
    create_compositional_3rdorder_ode,
    solve_compositional_2ndorder_ivp_worker,
    solve_compositional_3rdorder_ivp_worker,
)
import jaxopt
from mlflow.data.pandas_dataset import from_pandas
from .mlflow_utils import (
    get_class_source_without_docstrings,
    generate_class_contents_hash,
    get_function_source_without_docstrings_or_comments,
    JaxMLflowCallbackFactory,
    MLflowRunManager,
    CustomMLflowLogger,
    build_mlflow_logging_spec,
)
from typing import Type
from .pd_templates import InitValsPdCols
from warnings import warn
import diffrax
import flax.struct
from diffrax import (ODETerm, SaveAt, diffeqsolve,
                     Kvaerno5, Tsit5, PIDController, BacksolveAdjoint,
                     RecursiveCheckpointAdjoint
                     )
import jax
from io import BytesIO
from .model_assesment import (
    _build_non_analytic_hessian_bundle,
    build_asymptotic_inference_summary_df,
    compute_asymptotic_inference_from_hessian_bundle,
    compute_correlation_matrix,
    compute_hessian_conditioning,
    compute_reparameterization_derivatives,
    decompose_prior_spectral_shift,
    get_robust_ci_foce_jax,
    invert_hessian_robust,
    transform_hessian_beta_to_phi,
    transform_hessian_phi_to_beta,
    unpack_natural_param_vector_jax,
)
import re
import optax
import jaxopt
from scipy.optimize import OptimizeResult
from .jaxopt_utils import LoggingScipyWrapper
from textwrap import dedent
import optimistix as optx
from optimistix import minimise as optx_minimize, Solution
from jax import lax
import equinox as eqx
from jaxtyping import Array, Float, PyTree, Bool, Int
from typing import Optional
from .jax_utils import objective_l2_passthrough
import scipy.linalg as la
from scipy.optimize import Bounds
import sys
import warnings

# Assuming these are imported from diffrax
from diffrax import (

    RESULTS,
    AbstractStepSizeController # For type hinting
)

# Diffrax's singleton sentinel `use_stepsize_tol` does not implement __deepcopy__,
# causing identity checks (`rf.rtol is use_stepsize_tol`) to fail after deepcopy.
# Registering __deepcopy__ to return the singleton preserves sentinel identity across copies.
try:
    from diffrax._root_finder import use_stepsize_tol
    type(use_stepsize_tol).__deepcopy__ = lambda self, memo: self
except (ImportError, AttributeError):
    pass

def debug_print(print_obj: Any, debug: bool = False) -> None:
    """
    Conditionally prints a debug message if debug logging is enabled.

    Parameters
    ----------
    print_obj : Any
        Object or message to print. Only printed if `print_obj` is a string.
    debug : bool, default False
        Whether debug printing is enabled.
    """
    if debug:
        if isinstance(print_obj, str):
            print(print_obj)


class PopCoeffUnpackMap(dict):
    """Index mapping for population coefficients in `log_pop_coeff`.

    This dictionary maps parameter string names to their zero-based integer index
    in the 1D JAX array `log_pop_coeff` (which contains natural log-transformed
    ODE coefficients in sorted order).

    Keys:
      - `<param_name>` (e.g., `'ka'`, `'cl'`, `'vd'`): The primary ODE parameter name
        as defined in the `PKBaseODE` subclass and declared in `PopulationCoefficient`.
      - `<log_name>` (e.g., `'ka_pop'`, `'cl_pop'`): The logging name used in parameter
        summaries and MLflow logs.

    Values:
      - `int`: Zero-based position in `log_pop_coeff` (i.e. `0 <= idx < len(log_pop_coeff)`).

    Example:
      >>> pop_idx = pop_coeff_unpack_map["cl"]
      >>> cl_log_val = log_pop_coeff[pop_idx]
      >>> cl_true_scale = jnp.exp(cl_log_val)
    """
    pass


class OmegaUnpackMap(dict):
    """Index mapping for between-subject random effect variances in `omega2`.

    This dictionary maps random-effect parameter names to their zero-based integer
    index along the diagonal of the covariance matrix `omega2` (shape `(n_omega, n_omega)`).

    Keys:
      - `<param_name>` (e.g., `'ka'`, `'cl'`): The ODE parameter name associated with
        the random intercept.
      - `<omega_name>` (e.g., `'omega_ka'`, `'omega_cl'`): The random effect standard deviation name
        as declared in `PopulationCoefficient.subject_level_intercept_sd_name`.

    Values:
      - `int`: Zero-based diagonal index in `omega2` (i.e., `0 <= idx < omega2.shape[0]`).
        `omega2[idx, idx]` is the variance omega^2, and `jnp.sqrt(omega2[idx, idx])` is
        the standard deviation omega.

    Example:
      >>> omega_idx = omega_unpack_map["cl"]
      >>> cl_omega_sd = jnp.sqrt(omega2[omega_idx, omega_idx])
    """
    pass


class SigmaAddUnpackMap(dict):
    """Index mapping for additive (constant) residual error variances in `sigma2_add`.

    This dictionary maps ODE and error identifiers to their zero-based integer index
    in the 1D JAX array `sigma2_add` (shape `(n_ode,)`).

    Keys:
      - `<ode_idx>` (`int`, e.g., `0`, `1`): The zero-based integer index of the ODE / occasion.
      - `'ode_<idx>'` (e.g., `'ode_0'`, `'ode_1'`): Standardized ODE string identifier.
      - `<log_name>` (e.g., `'sigma_ode0_const'`, `'sigma'`): The logging name assigned to
        the `AdditiveError` declaration.
      - `<dep_var>` (e.g., `'DV'`): The dependent variable column name corresponding to the ODE.

    Values:
      - `int`: Zero-based index into `sigma2_add` (i.e., `0 <= idx < len(sigma2_add)`).
        `sigma2_add[idx]` is the additive variance sigma_add^2, and
        `jnp.sqrt(sigma2_add[idx])` is the standard deviation sigma_add.

    Example:
      >>> add_idx = sigma_add_unpack_map["ode_0"]
      >>> sigma_add_sd = jnp.sqrt(sigma2_add[add_idx])
    """
    pass


class SigmaPropUnpackMap(dict):
    """Index mapping for proportional residual errors in `sigma_prop`.

    This dictionary maps ODE and error identifiers to their zero-based integer index
    in the 1D JAX array `sigma_prop` (shape `(n_ode,)`).

    Keys:
      - `<ode_idx>` (`int`, e.g., `0`, `1`): The zero-based integer index of the ODE / occasion.
      - `'ode_<idx>'` (e.g., `'ode_0'`, `'ode_1'`): Standardized ODE string identifier.
      - `<log_name>` (e.g., `'sigma_ode0_prop'`, `'sigma'`): The logging name assigned to
        the `ProportionalError` declaration.
      - `<dep_var>` (e.g., `'DV'`): The dependent variable column name corresponding to the ODE.

    Values:
      - `int`: Zero-based index into `sigma_prop` (i.e., `0 <= idx < len(sigma_prop)`).
        `sigma_prop[idx]` is the proportional standard deviation sigma_prop.

    Example:
      >>> prop_idx = sigma_prop_unpack_map["DV"]
      >>> sigma_prop_sd = sigma_prop[prop_idx]
    """
    pass


@dataclass(frozen=True)
class OptimizationSensitivitySpec:
    """Resolved sensitivity derivative and compiled ODE specification for optimization (`fit2`)."""

    objective_type: Literal["safe_focei", "exact_focei", "true_laplace"]
    required_tensor_order: int
    requested_jet_eval_mode: Literal["analytic", "anchored_fd"]
    jet_eval_mode: Literal["analytic", "anchored_fd"]
    compiled_ode_order: int
    is_multi_occ: bool
    has_iov: bool
    has_occasion_varying_covariates: bool
    is_compositional_iov: bool
    p_dims: Tuple[int, ...]
    aug_state_dims: Tuple[Tuple[int, ...], ...]
    max_n3_dim: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON/MLflow-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CISensitivitySpec:
    """Resolved sensitivity and outer-Hessian specification for post-fit asymptotic inference."""

    hessian_source: Literal["analytic", "fd_exactJ", "bfgs", "fisher_information", "none"]
    requested_hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"]
    resolved_hessian_method: Optional[Literal["analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"]]
    target_hessian_objective: Literal[
        "exact_focei",
        "safe_focei_gn_ift",
        "true_laplace",
        "empirical_bfgs",
        "empirical_fisher",
        "none",
    ]
    required_tensor_order_ci: int
    compiled_ode_order_ci: int
    ci_solver_jet_mode: Literal["analytic", "anchored_fd"]
    use_gn_ift_in_hessian: bool
    aug_state_dims_ci: Tuple[Tuple[int, ...], ...]
    max_n3_dim_ci: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON/MLflow-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SensitivityOrderSpec:
    """Unified, inspectable order and jet-mode specification across estimation and inference."""

    optimization_spec: OptimizationSensitivitySpec
    ci_spec: Optional[CISensitivitySpec]
    max_compiled_ode_order: int
    warnings_emitted: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize nested specifications to a plain dictionary."""
        return {
            "optimization_spec": self.optimization_spec.to_dict(),
            "ci_spec": self.ci_spec.to_dict() if self.ci_spec is not None else None,
            "max_compiled_ode_order": self.max_compiled_ode_order,
            "warnings_emitted": list(self.warnings_emitted),
        }


class ThetaUnpackMap(dict):
    """Index mapping for fixed effect covariate coefficients in `theta`.

    This dictionary maps covariate and parameter interaction identifiers to their
    zero-based integer index in the 1D JAX array `theta` (shape `(theta_total_len,)`).

    Keys:
      - `'<coeff_name>__<col_name>'` (e.g., `'cl__WT'`, `'vd__WT'`): The canonical interaction
        key formed by ODE parameter name and covariate data column name.
      - `('<coeff_name>', '<col_name>')` (tuple of str): Tuple representation of the interaction.
      - `'<col_name>'` (e.g., `'WT'`): The data column name (available if the covariate is uniquely
        associated with a single ODE parameter).

    Values:
      - `int`: Zero-based index into `theta` (i.e., `0 <= idx < len(theta)`).
        `theta[idx]` is the linear or allometric coefficient multiplying the corresponding
        feature column in `theta_data`.

    Example:
      >>> theta_idx = theta_unpack_map["cl__WT"]
      >>> cl_wt_coeff = theta[theta_idx]
    """
    pass


def _make_pytree_unflatten(cls: Type[Any]) -> Callable[[Tuple[Tuple[str, Any], ...], Tuple[()]], Any]:
    """
    Factory creating a JAX PyTree unflattening callback for dictionary unpack maps.

    Parameters
    ----------
    cls : Type[Any]
        Class constructor expecting an iterable of key-value tuples.

    Returns
    -------
    Callable
        Function mapping `(aux_data, children)` back to a reconstructed instance of `cls`.
    """
    return lambda aux, children: cls(aux)


for _map_cls in (PopCoeffUnpackMap, OmegaUnpackMap, SigmaAddUnpackMap, SigmaPropUnpackMap, ThetaUnpackMap):
    jax.tree_util.register_pytree_node(
        _map_cls,
        lambda d: ((), tuple(d.items())),
        _make_pytree_unflatten(_map_cls),
    )


@dataclass
class ParsedPriorSpec:
    """
    Standardized prior specification container for a model parameter.

    Parameters
    ----------
    param_name : str
        Name of the model parameter.
    frequentist_compatible : bool
        Whether the prior distribution can be mapped to an equivalent quadratic
        L2 penalty (e.g. Gaussian prior in log-parameter space).
    prior_mean : Optional[float], default None
        Prior mean on the natural or log scale.
    prior_sd : Optional[float], default None
        Prior standard deviation.
    is_log_scale_mean : bool, default False
        Whether `prior_mean` is specified on the natural log scale.
    pymc_dist : Optional[Any], default None
        Original PyMC distribution instance, if supplied.
    dist_name : str, default "none"
        Identifier name of the distribution family (e.g. "normal", "lognormal").
    incompatibility_reason : Optional[str], default None
        Explanation string if `frequentist_compatible` is False.
    """
    param_name: str
    frequentist_compatible: bool
    prior_mean: Optional[float] = None
    prior_sd: Optional[float] = None
    is_log_scale_mean: bool = False
    pymc_dist: Optional[Any] = None
    dist_name: str = "none"
    incompatibility_reason: Optional[str] = None


@dataclass
class ExtremeBoundsConfig:
    r"""
    Numerical bounds and safety clipping thresholds for optimizer parameters.

    Parameters
    ----------
    sigma2_add_extreme_lower_clip : Optional[float], default None
        Lower bound clipping for additive residual variance $\sigma_{\text{add}}^2$.
        Defaults to 1e-3 if additive error is enabled, else 1e-8.
    sigma2_add_extreme_upper_clip : float, default 1e3
        Upper bound clipping for additive residual variance $\sigma_{\text{add}}^2$.
    sigma_prop_extreme_lower_clip : Optional[float], default None
        Lower bound clipping for proportional residual standard deviation $\sigma_{\text{prop}}$.
        Defaults to 1e-3 if proportional error is enabled, else 0.0.
    sigma_prop_extreme_upper_clip : float, default 1e3
        Upper bound clipping for proportional residual standard deviation $\sigma_{\text{prop}}$.
    omega2_extreme_lower_clip : float, default 1e-3
        Lower bound clipping for between-subject random effect variances $\omega^2$ (diagonal $\Omega$).
    omega_chol_diag_extreme_lower_clip : Optional[float], default None
        Lower bound clipping for squared Cholesky diagonal entries $L_{ii}^2$ when ``use_full_omega=True``.
        Because $L_{ii}^2 = \Omega_{ii}(1 - R_i^2)$ is a conditional residual variance (which can be much
        smaller than the marginal variance $\Omega_{ii}$ under strong random-effect correlations), ``None``
        defaults to ``min(omega2_extreme_lower_clip, 1e-8)`` ($L_{ii} \ge 10^{-4}$) rather than clamping
        $L_{ii}$ at $\sqrt{10^{-3}} \approx 0.0316$.
    omega2_extreme_upper_clip : float, default 1e4
        Upper bound clipping for between-subject random effect variances $\omega^2$.
    log_ode_coeff_extreme_upper_clip_outer : float, default 12.0
        Upper bound clipping for population ODE log-coefficients in the outer optimizer.
    log_ode_coeff_extreme_lower_clip_outer : float, default -12.0
        Lower bound clipping for population ODE log-coefficients in the outer optimizer.
    log_ode_coeff_extreme_upper_clip_inner : float, default 30.0
        Upper bound clipping for individual subject ODE log-coefficients in the inner optimizer.
    log_ode_coeff_extreme_lower_clip_inner : float, default -25.0
        Lower bound clipping for individual subject ODE log-coefficients in the inner optimizer.
    eta_for_log_scale_coeff_upper_clip : float, default 10.0
        Maximum upper clip for random effects $\eta_i$.
    eta_for_log_scale_coeff_lower_clip : float, default -10.0
        Minimum lower clip for random effects $\eta_i$.
    """
    sigma2_add_extreme_lower_clip: Optional[float] = None
    sigma2_add_extreme_upper_clip: float = 1e3
    sigma_prop_extreme_lower_clip: Optional[float] = None
    sigma_prop_extreme_upper_clip: float = 1e3
    omega2_extreme_lower_clip: float = 1e-3
    omega_chol_diag_extreme_lower_clip: Optional[float] = None
    omega2_extreme_upper_clip: float = 1e4
    log_ode_coeff_extreme_upper_clip_outer: float = 12.0
    log_ode_coeff_extreme_lower_clip_outer: float = -12.0
    log_ode_coeff_extreme_upper_clip_inner: float = 30.0
    log_ode_coeff_extreme_lower_clip_inner: float = -25.0
    eta_for_log_scale_coeff_upper_clip: float = 10.0
    eta_for_log_scale_coeff_lower_clip: float = -10.0


class _LiveConfigOptionsDict(dict):
    """Live dict view mirroring config-derived options while forwarding mutations to an override dict."""

    def __init__(self, initial: Dict[str, Any], override_store: Dict[str, Any]):
        super().__init__(initial)
        self._override_store = override_store

    def __setitem__(self, key: str, value: Any) -> None:
        self._override_store[key] = value
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        self._override_store.pop(key, None)
        super().__delitem__(key)

    def update(self, *args: Any, **kwargs: Any) -> None:
        other = dict(*args, **kwargs)
        self._override_store.update(other)
        super().update(other)

    def pop(self, key: str, *args: Any) -> Any:
        self._override_store.pop(key, *args)
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self._override_store[key] = default
        return super().setdefault(key, default)

    def clear(self) -> None:
        self._override_store.clear()
        super().clear()


from .tolerances import (
    IVPSolverConfig,
    InnerOptimizerConfig,
    LogScaleRelativeStepCallback,
    ODESolverConfig,
    OptimizerConfig,
    OptimizerTolConfig,
    OptimizerTolsConfig,
    OuterOptimizerConfig,
    PhasePresetBundle,
    PUBLICATION_INNER_OPTIMIZER_CONFIG,
    PUBLICATION_IVP_SOLVER_CONFIG,
    PUBLICATION_ODE_SOLVER_CONFIG,
    PUBLICATION_OPTIMIZER_CONFIG,
    PUBLICATION_OPTIMIZER_TOL_CONFIG,
    PUBLICATION_OUTER_OPTIMIZER_CONFIG,
    PUBLICATION_TOLERANCE_CONFIG,
    ToleranceConfig,
    check_coupling_floor,
    check_fd_inner_solver_coupling,
    check_fd_ode_tolerance_coupling,
    compute_effective_gradient_floor,
    get_phase_presets,
    resolve_safe_fd_eps,
    canonicalize_outer_optimizer_name,
)


OUTER_OPTIMIZER_METHODS = (
    "scipy-trust-constr",
    "scipy-l-bfgs-b",
    "scipy-bfgs",
    "scipy-nelder-mead",
    "scipy-powell",
    "scipy-cg",
    "scipy-newton-cg",
    "scipy-tnc",
    "scipy-cobyla",
    "scipy-slsqp",
    "scipy-dogleg",
    "scipy-trust-ncg",
    "scipy-trust-exact",
    "scipy-trust-krylov",
    "optimistix-lbfgs",
    "optimistix-bfgs",
    *MINIMIZE_METHODS_NEW_CB,
)



def _eval_pt_scalar(val: Any) -> float:
    """
    Extracts a scalar float value from a numeric constant, NumPy array, or PyTensor constant.

    Parameters
    ----------
    val : Any
        Input scalar, NumPy array, or PyTensor/PyMC variable.

    Returns
    -------
    float
        Extracted floating-point value.
    """
    if isinstance(val, (int, float, np.number)):
        return float(val)
    if hasattr(val, "data") and val.data is not None:
        return float(np.asarray(val.data).item())
    if hasattr(val, "eval"):
        return float(np.asarray(val.eval()).item())
    return float(val)


def is_pymc_dist_tensor(obj: Any) -> bool:
    """
    Checks whether an object is a PyMC distribution or PyTensor random variable.

    Parameters
    ----------
    obj : Any
        Object to inspect.

    Returns
    -------
    bool
        True if the object is a PyMC distribution or PyTensor variable, False otherwise.
    """
    if obj is None:
        return False
    return (
        hasattr(obj, "owner")
        and obj.owner is not None
        and hasattr(obj.owner, "op")
        and obj.owner.op is not None
        and (
            obj.owner.op.__class__.__name__.endswith("RV")
            or hasattr(obj.owner.op, "rng_fn")
            or "pytensor" in getattr(type(obj), "__module__", "")
            or "pymc" in getattr(type(obj), "__module__", "")
        )
    )


def parse_prior_specification(
    prior_spec: Any,
    param_name: str,
    is_log_scale_pop_coeff: bool = False,
    prior_on_log_scale: bool = False,
) -> Optional[ParsedPriorSpec]:
    """
    Parses a prior specification into a standardized ParsedPriorSpec container.

    Supports prior specifications declared as `(mean, sd)` tuples/lists or PyMC
    distributions (`Normal`, `LogNormal`, `StudentT`, `Gamma`, `TruncatedNormal`).
    Distributions with analytic Gaussian equivalents or large-sample CLT asymptotic
    approximations are converted to quadratic penalties for frequentist L2 regularization.

    Parameters
    ----------
    prior_spec : Any
        Prior distribution object, `(mean, sd)` tuple/list, or None.
    param_name : str
        Parameter name for error logging and identification.
    is_log_scale_pop_coeff : bool, default False
        Whether the underlying parameter is log-transformed during optimization.
    prior_on_log_scale : bool, default False
        Whether the user-specified prior mean is already on the natural log scale.

    Returns
    -------
    Optional[ParsedPriorSpec]
        Parsed prior container, or None if `prior_spec` is None.

    Raises
    ------
    ValueError
        If a tuple/list prior specification has invalid length or non-positive standard deviation.
    TypeError
        If `prior_spec` is not a recognized tuple, list, or PyMC distribution.
    """
    if prior_spec is None:
        return None

    if isinstance(prior_spec, (tuple, list)):
        if len(prior_spec) not in (2, 3):
            raise ValueError(
                f"Prior specification tuple for '{param_name}' must have length 2 (mean, sd) or 3 (mean, sd, is_log_scale), got {prior_spec}"
            )
        mean_val = float(prior_spec[0])
        sd_val = float(prior_spec[1])
        is_log_scale = bool(prior_spec[2]) if len(prior_spec) == 3 else prior_on_log_scale
        if sd_val <= 0:
            raise ValueError(f"Prior standard deviation for '{param_name}' must be positive, got {sd_val}")
        return ParsedPriorSpec(
            param_name=param_name,
            frequentist_compatible=True,
            prior_mean=mean_val,
            prior_sd=sd_val,
            is_log_scale_mean=is_log_scale,
            pymc_dist=None,
            dist_name="tuple",
        )

    if is_pymc_dist_tensor(prior_spec):
        op = prior_spec.owner.op
        op_name = getattr(op, "name", op.__class__.__name__).lower()
        inputs = prior_spec.owner.inputs

        if op_name == "normal" or op.__class__.__name__ == "NormalRV":
            mu = _eval_pt_scalar(inputs[2])
            sigma = _eval_pt_scalar(inputs[3])
            return ParsedPriorSpec(
                param_name=param_name,
                frequentist_compatible=True,
                prior_mean=mu,
                prior_sd=sigma,
                is_log_scale_mean=prior_on_log_scale,
                pymc_dist=prior_spec,
                dist_name="normal",
            )
        elif op_name == "lognormal" or op.__class__.__name__ == "LogNormalRV":
            mu = _eval_pt_scalar(inputs[2])
            sigma = _eval_pt_scalar(inputs[3])
            if is_log_scale_pop_coeff:
                warnings.warn(
                    f"PyMC LogNormal prior on '{param_name}' converted to exact log-space Normal(mu={mu}, sigma={sigma}) for frequentist regularization.",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=True,
                    prior_mean=mu,
                    prior_sd=sigma,
                    is_log_scale_mean=True,
                    pymc_dist=prior_spec,
                    dist_name="lognormal",
                )
            else:
                mu_approx = float(np.exp(mu))
                sigma_approx = float(np.exp(mu) * sigma)
                warnings.warn(
                    f"PyMC LogNormal prior on '{param_name}' asymptotically approximated as Normal(mu={mu_approx:.4g}, sigma={sigma_approx:.4g}) for frequentist regularization.",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=True,
                    prior_mean=mu_approx,
                    prior_sd=sigma_approx,
                    is_log_scale_mean=False,
                    pymc_dist=prior_spec,
                    dist_name="lognormal",
                )
        elif op_name == "t" or op.__class__.__name__ == "StudentTRV":
            nu = _eval_pt_scalar(inputs[2])
            mu = _eval_pt_scalar(inputs[3])
            sigma = _eval_pt_scalar(inputs[4])
            if nu > 2.0:
                sigma_approx = float(sigma * np.sqrt(nu / (nu - 2.0)))
                warnings.warn(
                    f"PyMC StudentT(nu={nu}, mu={mu}, sigma={sigma}) prior on '{param_name}' converted via asymptotic Normal approximation to Normal(mu={mu}, sigma={sigma_approx:.4g}) for frequentist regularization.",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=True,
                    prior_mean=mu,
                    prior_sd=sigma_approx,
                    is_log_scale_mean=prior_on_log_scale,
                    pymc_dist=prior_spec,
                    dist_name="student_t",
                )
            else:
                reason = f"StudentT distribution with nu <= 2 (nu={nu}) has infinite/undefined variance and cannot be converted to a Normal prior."
                warnings.warn(
                    f"Prior distribution 'StudentT(nu={nu})' on '{param_name}' is not compatible with the frequentist framework: {reason}",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=False,
                    pymc_dist=prior_spec,
                    dist_name="student_t",
                    incompatibility_reason=reason,
                )
        elif op_name == "gamma" or op.__class__.__name__ == "GammaRV":
            alpha = _eval_pt_scalar(inputs[2])
            scale = _eval_pt_scalar(inputs[3])
            if alpha > 1.0:
                mu_approx = float(alpha * scale)
                sigma_approx = float(np.sqrt(alpha) * scale)
                warnings.warn(
                    f"PyMC Gamma(alpha={alpha}) prior on '{param_name}' converted via asymptotic Central Limit Theorem approximation to Normal(mu={mu_approx:.4g}, sigma={sigma_approx:.4g}) for frequentist regularization.",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=True,
                    prior_mean=mu_approx,
                    prior_sd=sigma_approx,
                    is_log_scale_mean=prior_on_log_scale,
                    pymc_dist=prior_spec,
                    dist_name="gamma",
                )
            else:
                reason = f"Gamma distribution with alpha <= 1 (alpha={alpha}) has no interior mode and cannot be asymptotically approximated as Normal."
                warnings.warn(
                    f"Prior distribution 'Gamma(alpha={alpha})' on '{param_name}' is not compatible with the frequentist framework: {reason}",
                    UserWarning,
                )
                return ParsedPriorSpec(
                    param_name=param_name,
                    frequentist_compatible=False,
                    pymc_dist=prior_spec,
                    dist_name="gamma",
                    incompatibility_reason=reason,
                )
        elif "truncated_normal" in op_name or "TruncatedNormalRV" in op.__class__.__name__:
            mu = _eval_pt_scalar(inputs[2])
            sigma = _eval_pt_scalar(inputs[3])
            warnings.warn(
                f"PyMC TruncatedNormal prior on '{param_name}' converted to untruncated Normal(mu={mu}, sigma={sigma}) for frequentist regularization.",
                UserWarning,
            )
            return ParsedPriorSpec(
                param_name=param_name,
                frequentist_compatible=True,
                prior_mean=mu,
                prior_sd=sigma,
                is_log_scale_mean=prior_on_log_scale,
                pymc_dist=prior_spec,
                dist_name="truncated_normal",
            )
        else:
            reason = f"PyMC distribution '{op.__class__.__name__}' on '{param_name}' is non-Normal and not compatible with frequentist optimization; it can only be used in PyMC (`make_pymc_model`)."
            warnings.warn(reason, UserWarning)
            return ParsedPriorSpec(
                param_name=param_name,
                frequentist_compatible=False,
                pymc_dist=prior_spec,
                dist_name=op_name,
                incompatibility_reason=reason,
            )

    raise TypeError(
        f"Unsupported prior specification for '{param_name}': {prior_spec}. Expected a (mean, sd) tuple/list or a PyMC .dist(...) distribution."
    )


@dataclass
class ObjectiveFunctionColumn:
    r"""
    Defines a covariate effect and its functional relationship to an ODE parameter.

    Parameters
    ----------
    coeff_name : str
        Target ODE parameter name (e.g. `'cl'`, `'vd'`).
    column_name : str
        Data column name in the dataset containing the covariate values (e.g. `'WT'`).
    log_name : Optional[str], default None
        Logging and tracking name. Defaults to `'<coeff_name>__<column_name>'`.
    allometric_norm_value : Optional[float], default None
        Reference/normalization value for allometric scaling (e.g. 70.0 for weight).
        Required when `model_method='allometric'`.
    model_method : Literal['linear', 'allometric'], default 'linear'
        Mathematical formulation of the covariate effect:
        - `'linear'`: $\theta \cdot \text{covariate}$
        - `'allometric'`: $\theta \cdot \ln(\text{covariate} / \text{norm\_value})$
    optimization_init_val : Optional[np.float64], default 0.0
        Initial value for the covariate coefficient $\theta$.
    optimization_history : list[np.float64], default_factory=list
        History of evaluated parameter values across iterations.
    fix_param_value : bool, default False
        Whether to fix the covariate coefficient during optimization.
    prior : Optional[Any], default None
        Prior distribution on $\theta$, specified as a `(mean, sd)` tuple or PyMC distribution.
    """
    coeff_name: str
    column_name: str
    log_name: str = None
    allometric_norm_value: float = None
    model_method: Literal['linear', 'allometric'] = "linear"
    optimization_init_val: Optional[np.float64] = 0.0
    optimization_history: list[np.float64] = field(default_factory=list)
    fix_param_value: bool = False
    prior: Optional[Any] = None

    def __post_init__(self):
        log_name = self.coeff_name + '__' + self.column_name
        self.log_name = log_name if self.log_name is None else log_name
        # Define the allowed methods.
        allowed_methods = ["linear", "allometric"]

        method_str = self.model_method if isinstance(self.model_method, str) else getattr(self.model_method, "__name__", str(self.model_method))
        if method_str not in allowed_methods:
            raise ValueError(
                f"Method '{method_str}' is not an allowed method. Allowed methods are: {allowed_methods}"
            )
        if self.model_method == "allometric" and self.allometric_norm_value is None:
            raise ValueError(
                f"Method '{method_str}' is not allowed without providing the `allometric_norm_value`"
            )
        self.allometric = (True
                        if self.model_method == 'allometric'
                        else False)

        if is_pymc_dist_tensor(self.optimization_init_val) and self.prior is None:
            self.prior = self.optimization_init_val
            self.optimization_init_val = None

        self.parsed_prior_ = parse_prior_specification(
            self.prior,
            param_name=self.log_name,
            is_log_scale_pop_coeff=False,
            prior_on_log_scale=False,
        )
        if self.optimization_init_val is None:
            if self.parsed_prior_ is not None and self.parsed_prior_.prior_mean is not None:
                self.optimization_init_val = float(self.parsed_prior_.prior_mean)
            else:
                self.optimization_init_val = 0.0
        else:
            self.optimization_init_val = float(self.optimization_init_val)


@dataclass
class PopulationCoefficient:
    r"""
    Defines a structural pharmacokinetic parameter and its population distribution.

    Parameters
    ----------
    coeff_name : str
        Primary parameter name matching the differential equation arguments (e.g. `'cl'`, `'vd'`, `'ka'`).
    log_name : Optional[str], default None
        Logging and summary table display name. Defaults to `'<coeff_name>_pop'`.
    optimization_init_val : Optional[np.float64], default None
        Initial parameter estimate on the natural scale (or log scale if `log_transform_init_val=False`).
        If None, initialized randomly or from prior mean.
    log_transform_init_val : bool, default True
        Whether the parameter is log-transformed during optimization to enforce positivity.
    optimization_history : list[np.float64], default_factory=list
        History of evaluated parameter values across iterations.
    subject_level_intercept : bool, default False
        Whether to estimate an individual random effect ($\eta_i \sim \mathcal{N}(0, \omega^2)$).
    subject_level_intercept_sd_name : Optional[str], default None
        Parameter name for the random effect standard deviation $\omega$. Defaults to `'omega_<coeff_name>'`.
    subject_level_intercept_sd_init_val : Optional[np.float64], default None
        Initial standard deviation $\omega$ for the subject-level random effect.
    subject_level_intercept_opt_step_size : Optional[np.float64], default None
        Step size override for the random effect parameter.
    subject_level_intercept_init_vals_column_name : Optional[str], default None
        Optional dataset column containing subject-specific starting estimates for $\eta_i$.
    fix_param_value : bool, default False
        Whether to hold the population parameter fixed at its initial value.
    fix_subject_level_effect : bool, default False
        Whether to hold the between-subject variance $\omega^2$ fixed.
    occasion_level_intercept : bool, default False
        Whether to estimate an inter-occasion random effect ($\kappa_{i,k} \sim \mathcal{N}(0, \Omega_{\text{IOV}})$).
    occasion_level_intercept_sd_name : Optional[str], default None
        Parameter name for the inter-occasion random effect standard deviation $\omega_{\text{IOV}}$.
        Defaults to `'omega_iov_<coeff_name>'`.
    occasion_level_intercept_sd_init_val : Optional[np.float64], default None
        Initial standard deviation $\omega_{\text{IOV}}$ for the occasion-level random effect.
    fix_occasion_level_effect : bool, default False
        Whether to hold the inter-occasion variance fixed.
    occasion_level_intercept_sd_prior : Optional[Any], default None
        Prior distribution on the inter-occasion standard deviation $\omega_{\text{IOV}}$.
    aux_hierarchy_levels : bool, default False
        Whether multi-level hierarchical random effects (e.g., occasion, center) are defined.
    aux_hierarchy_names : list[str], default_factory=list
        Names of auxiliary hierarchical random effect levels.
    aux_hierarchy_group_by_cols : list[str], default_factory=list
        Grouping column names for auxiliary hierarchy levels.
    aux_hierarchy_init_vals : list[np.float64], default_factory=list
        Initial standard deviations for auxiliary hierarchy levels.
    prior : Optional[Any], default None
        Prior distribution on the population parameter, specified as a `(mean, sd)` tuple or PyMC distribution.
    prior_on_log_scale : bool, default False
        Whether the prior mean is specified directly in natural log space.
    subject_level_intercept_sd_prior : Optional[Any], default None
        Prior distribution on the between-subject standard deviation $\omega$.
    """
    coeff_name: str
    log_name: str = None
    optimization_init_val: Optional[float] = None
    log_transform_init_val: bool = True
    optimization_history: list[float] = field(default_factory=list)
    subject_level_intercept: bool = False
    subject_level_intercept_sd_name: str = None
    subject_level_intercept_sd_init_val: Optional[float] = None
    subject_level_intercept_opt_step_size: Optional[float] = None
    subject_level_intercept_init_vals_column_name: str = None
    fix_param_value: bool = False
    fix_subject_level_effect: bool = False
    occasion_level_intercept: bool = False
    occasion_level_intercept_sd_name: str = None
    occasion_level_intercept_sd_init_val: Optional[float] = None
    fix_occasion_level_effect: bool = False
    occasion_level_intercept_sd_prior: Optional[Any] = None

    aux_hierarchy_levels: bool = False
    aux_hierarchy_names: list[str] = field(default_factory=list)
    aux_hierarchy_group_by_cols: list[str] = field(default_factory=list)
    aux_hierarchy_init_vals: list[float] = field(default_factory=list)

    prior: Optional[Any] = None
    prior_on_log_scale: bool = False
    subject_level_intercept_sd_prior: Optional[Any] = None

    def __post_init__(self):
        self.log_name = (self.coeff_name + "_pop"
                         if self.log_name is None
                         else self.log_name)

        if is_pymc_dist_tensor(self.optimization_init_val) and self.prior is None:
            self.prior = self.optimization_init_val
            self.optimization_init_val = None

        if is_pymc_dist_tensor(self.subject_level_intercept_sd_init_val) and self.subject_level_intercept_sd_prior is None:
            self.subject_level_intercept_sd_prior = self.subject_level_intercept_sd_init_val
            self.subject_level_intercept_sd_init_val = None

        self.parsed_prior_ = parse_prior_specification(
            self.prior,
            param_name=self.log_name,
            is_log_scale_pop_coeff=self.log_transform_init_val,
            prior_on_log_scale=self.prior_on_log_scale,
        )

        if self.optimization_init_val is None:
            if self.parsed_prior_ is not None and self.parsed_prior_.prior_mean is not None:
                if self.parsed_prior_.is_log_scale_mean and self.log_transform_init_val:
                    self.optimization_init_val = float(np.exp(self.parsed_prior_.prior_mean))
                else:
                    self.optimization_init_val = float(self.parsed_prior_.prior_mean)
            else:
                self.optimization_init_val = float(np.random.rand() + 1e-6)

        self.optimization_init_val = (
            float(np.log(self.optimization_init_val))
            if self.log_transform_init_val
            else float(self.optimization_init_val)
        )

        c1 = self.subject_level_intercept_sd_init_val is None
        c2 = self.subject_level_intercept
        c3 = self.subject_level_intercept_sd_name is None
        if (c2 or self.subject_level_intercept_sd_prior is not None) and c3:
            self.subject_level_intercept_sd_name = f"omega_{self.coeff_name}"

        if self.subject_level_intercept or self.subject_level_intercept_sd_prior is not None:
            self.parsed_subject_level_sd_prior_ = parse_prior_specification(
                self.subject_level_intercept_sd_prior,
                param_name=self.subject_level_intercept_sd_name,
                is_log_scale_pop_coeff=False,
                prior_on_log_scale=False,
            )
            if self.subject_level_intercept_sd_init_val is None:
                if (
                    self.parsed_subject_level_sd_prior_ is not None
                    and self.parsed_subject_level_sd_prior_.prior_mean is not None
                ):
                    self.subject_level_intercept_sd_init_val = float(
                        self.parsed_subject_level_sd_prior_.prior_mean
                    )
                elif c2:
                    self.subject_level_intercept_sd_init_val = float(np.random.rand() + 1e-6)
        else:
            self.parsed_subject_level_sd_prior_ = None

        if is_pymc_dist_tensor(self.occasion_level_intercept_sd_init_val) and self.occasion_level_intercept_sd_prior is None:
            self.occasion_level_intercept_sd_prior = self.occasion_level_intercept_sd_init_val
            self.occasion_level_intercept_sd_init_val = None

        c_iov2 = self.occasion_level_intercept
        c_iov3 = self.occasion_level_intercept_sd_name is None
        if (c_iov2 or self.occasion_level_intercept_sd_prior is not None) and c_iov3:
            self.occasion_level_intercept_sd_name = f"omega_iov_{self.coeff_name}"

        if self.occasion_level_intercept or self.occasion_level_intercept_sd_prior is not None:
            self.parsed_occasion_level_sd_prior_ = parse_prior_specification(
                self.occasion_level_intercept_sd_prior,
                param_name=self.occasion_level_intercept_sd_name,
                is_log_scale_pop_coeff=False,
                prior_on_log_scale=False,
            )
            if self.occasion_level_intercept_sd_init_val is None:
                if (
                    self.parsed_occasion_level_sd_prior_ is not None
                    and self.parsed_occasion_level_sd_prior_.prior_mean is not None
                ):
                    self.occasion_level_intercept_sd_init_val = float(
                        self.parsed_occasion_level_sd_prior_.prior_mean
                    )
                elif c_iov2:
                    self.occasion_level_intercept_sd_init_val = float(np.random.rand() + 1e-6)
        else:
            self.parsed_occasion_level_sd_prior_ = None

        required_aux_fields = [self.aux_hierarchy_names, self.aux_hierarchy_init_vals, self.aux_hierarchy_group_by_cols]
        len_aux0 = len(required_aux_fields[0])
        aux_lens_match = [len(i) == len_aux0 for i in required_aux_fields]
        if not aux_lens_match:
            raise ValueError("""The number of provided `aux_hierarchy_names` does not match the number of `aux_hierarchy_init_vals`
                             and/or `aux_hierarchy_group_by_cols`.""")


PopulationCoeffcient = PopulationCoefficient


def _is_single_prior_spec(p: Any) -> bool:
    if p is None:
        return True
    if is_pymc_dist_tensor(p):
        return True
    if isinstance(p, (tuple, list)) and len(p) in (2, 3) and all(isinstance(x, (int, float, np.number, bool)) for x in p):
        return True
    return False


def _setup_residual_error_spec(self, is_proportional: bool = False):
    cls_name = "ProportionalError" if is_proportional else "AdditiveError"
    if self.subject_level_intercept:
        raise ValueError(f"{cls_name} does not support subject_level_intercept random effects.")

    self.error_type_suffix = "_prop" if is_proportional else "_const"
    self.log_name = (self.coeff_name + self.error_type_suffix
                     if self.log_name is None
                     else self.log_name)

    if self.group_by is None:
        if isinstance(self.optimization_init_val, (dict, list, tuple)):
            raise ValueError(f"List or dict specification for `optimization_init_val` requires `group_by` in {cls_name}.")
        if isinstance(self.fix_param_value, (dict, list, tuple)):
            raise ValueError(f"List or dict specification for `fix_param_value` requires `group_by` in {cls_name}.")
        if not _is_single_prior_spec(self.prior):
            raise ValueError(f"List or dict specification for `prior` requires `group_by` in {cls_name}.")
        super(type(self), self).__post_init__()
        return

    if not isinstance(self.group_by, str) or not self.group_by.strip():
        raise ValueError("`group_by` must be a non-empty string column name or None.")

    # 1. Check dict specifications for levels
    if isinstance(self.optimization_init_val, dict):
        d_levels = list(self.optimization_init_val.keys())
        if self.levels is None:
            self.levels = d_levels
        elif set(self.levels) != set(d_levels):
            raise ValueError(f"Specified `levels` ({self.levels}) does not match keys of `optimization_init_val` ({d_levels}).")

    if isinstance(self.fix_param_value, dict):
        d_levels = list(self.fix_param_value.keys())
        if self.levels is None:
            self.levels = d_levels
        elif set(self.levels) != set(d_levels):
            raise ValueError(f"Specified `levels` ({self.levels}) does not match keys of `fix_param_value` ({d_levels}).")

    if isinstance(self.prior, dict):
        d_levels = list(self.prior.keys())
        if self.levels is None:
            self.levels = d_levels
        elif set(self.levels) != set(d_levels):
            raise ValueError(f"Specified `levels` ({self.levels}) does not match keys of `prior` ({d_levels}).")

    # 2. Check list specifications for levels
    has_list_spec = (
        isinstance(self.optimization_init_val, (list, tuple))
        or isinstance(self.fix_param_value, (list, tuple))
        or (isinstance(self.prior, (list, tuple)) and not _is_single_prior_spec(self.prior))
    )
    if has_list_spec and self.levels is None:
        raise ValueError(
            "When `optimization_init_val`, `fix_param_value`, or `prior` is specified as a list, "
            "`levels` must be explicitly provided in the error specification."
        )

    if self.levels is not None:
        if isinstance(self.optimization_init_val, (list, tuple)):
            if len(self.optimization_init_val) != len(self.levels):
                raise ValueError(
                    f"Length of `optimization_init_val` ({len(self.optimization_init_val)}) does not match "
                    f"length of `levels` ({len(self.levels)})."
                )
        if isinstance(self.fix_param_value, (list, tuple)):
            if len(self.fix_param_value) != len(self.levels):
                raise ValueError(
                    f"Length of `fix_param_value` ({len(self.fix_param_value)}) does not match "
                    f"length of `levels` ({len(self.levels)})."
                )
        if isinstance(self.prior, (list, tuple)) and not _is_single_prior_spec(self.prior):
            if len(self.prior) != len(self.levels):
                raise ValueError(
                    f"Length of `prior` ({len(self.prior)}) does not match "
                    f"length of `levels` ({len(self.levels)})."
                )

        # Standardize fix_param_value to dict {lvl: bool}
        if isinstance(self.fix_param_value, dict):
            self.fix_param_value = {lvl: bool(self.fix_param_value[lvl]) for lvl in self.levels}
        elif isinstance(self.fix_param_value, (list, tuple)):
            self.fix_param_value = {lvl: bool(val) for lvl, val in zip(self.levels, self.fix_param_value)}
        else:
            self.fix_param_value = {lvl: bool(self.fix_param_value) for lvl in self.levels}

        # Parse priors
        if isinstance(self.prior, dict):
            self.parsed_priors_ = {
                lvl: parse_prior_specification(
                    self.prior[lvl],
                    param_name=f"{self.log_name}_{lvl}",
                    is_log_scale_pop_coeff=False,
                    prior_on_log_scale=self.prior_on_log_scale,
                )
                for lvl in self.levels
            }
            self.parsed_prior_ = None
        elif isinstance(self.prior, (list, tuple)) and not _is_single_prior_spec(self.prior):
            self.parsed_priors_ = {
                lvl: parse_prior_specification(
                    p_spec,
                    param_name=f"{self.log_name}_{lvl}",
                    is_log_scale_pop_coeff=False,
                    prior_on_log_scale=self.prior_on_log_scale,
                )
                for lvl, p_spec in zip(self.levels, self.prior)
            }
            self.parsed_prior_ = None
        elif self.prior is not None:
            single_p = parse_prior_specification(
                self.prior,
                param_name=self.log_name,
                is_log_scale_pop_coeff=False,
                prior_on_log_scale=self.prior_on_log_scale,
            )
            self.parsed_prior_ = single_p
            self.parsed_priors_ = {lvl: single_p for lvl in self.levels}
        else:
            self.parsed_prior_ = None
            self.parsed_priors_ = None

        # Standardize optimization_init_val to dict {lvl: float}
        if self.optimization_init_val is None:
            if self.parsed_priors_ is not None:
                self.optimization_init_val = {
                    lvl: float(self.parsed_priors_[lvl].prior_mean)
                    if self.parsed_priors_[lvl] is not None and self.parsed_priors_[lvl].prior_mean is not None
                    else 0.04
                    for lvl in self.levels
                }
            else:
                self.optimization_init_val = {lvl: 0.04 for lvl in self.levels}
        elif isinstance(self.optimization_init_val, dict):
            self.optimization_init_val = {lvl: float(self.optimization_init_val[lvl]) for lvl in self.levels}
        elif isinstance(self.optimization_init_val, (list, tuple)):
            self.optimization_init_val = {lvl: float(val) for lvl, val in zip(self.levels, self.optimization_init_val)}
        else:
            self.optimization_init_val = {lvl: float(self.optimization_init_val) for lvl in self.levels}
    else:
        # levels is None, scalar case for dynamic discovery
        if self.prior is not None:
            self.parsed_prior_ = parse_prior_specification(
                self.prior,
                param_name=self.log_name,
                is_log_scale_pop_coeff=False,
                prior_on_log_scale=self.prior_on_log_scale,
            )
        else:
            self.parsed_prior_ = None
        self.parsed_priors_ = None
        if self.optimization_init_val is None:
            if self.parsed_prior_ is not None and self.parsed_prior_.prior_mean is not None:
                self.optimization_init_val = float(self.parsed_prior_.prior_mean)
            else:
                self.optimization_init_val = 0.04
        else:
            self.optimization_init_val = float(self.optimization_init_val)
        self.fix_param_value = bool(self.fix_param_value)


@dataclass
class AdditiveError(PopulationCoefficient):
    r"""
    Defines a constant additive residual error variance parameter ($\sigma_{\text{add}}^2$).

    In the residual error model, $y_{ij} = \hat{y}_{ij} + \epsilon_{\text{add}, ij}$,
    where $\epsilon_{\text{add}, ij} \sim \mathcal{N}(0, \sigma_{\text{add}}^2)$.

    Parameters
    ----------
    coeff_name : str, default "sigma"
        Parameter name identifier.
    log_transform_init_val : bool, default False
        Whether the additive variance is optimized on the log scale.
    subject_level_intercept : bool, default False
        Residual errors do not support subject-level random effects; must be False.
    group_by : Optional[str], default None
        Dataset column name for group-stratified residual error (e.g. 'SITE', 'ASSAY', 'OCC').
        If specified, distinct variance parameters are estimated for each active group level.
    levels : Optional[List[Any]], default None
        Optional explicit sequence of category levels for the group-stratified error. If None,
        levels are discovered dynamically from active observations during data preparation.
    """
    coeff_name: str = "sigma"
    log_transform_init_val: bool = False
    subject_level_intercept: bool = False
    group_by: Optional[str] = None
    levels: Optional[List[Any]] = None
    optimization_init_val: Optional[Union[float, Sequence[float], Dict[Any, float]]] = None
    fix_param_value: Union[bool, Sequence[bool], Dict[Any, bool]] = False
    prior: Optional[Union[Any, Sequence[Any], Dict[Any, Any]]] = None

    def __post_init__(self):
        _setup_residual_error_spec(self, is_proportional=False)


@dataclass
class ProportionalError(PopulationCoefficient):
    r"""
    Defines a proportional residual error standard deviation parameter ($\sigma_{\text{prop}}$).

    In the residual error model, $y_{ij} = \hat{y}_{ij} \cdot (1 + \epsilon_{\text{prop}, ij})$,
    where $\epsilon_{\text{prop}, ij} \sim \mathcal{N}(0, \sigma_{\text{prop}}^2)$.

    Parameters
    ----------
    coeff_name : str, default "sigma"
        Parameter name identifier.
    log_transform_init_val : bool, default False
        Whether proportional error is optimized on the log scale.
    subject_level_intercept : bool, default False
        Residual errors do not support subject-level random effects; must be False.
    variance_floor : float, default 1e-6
        Numerical variance floor applied in `propagate_sigma2_proportional` to avoid division
        by zero or singular likelihoods at small or zero predicted concentrations.
    group_by : Optional[str], default None
        Dataset column name for group-stratified residual error (e.g. 'SITE', 'ASSAY', 'OCC').
        If specified, distinct proportional error parameters are estimated for each active group level.
    levels : Optional[List[Any]], default None
        Optional explicit sequence of category levels for the group-stratified error. If None,
        levels are discovered dynamically from active observations during data preparation.
    optimization_init_val : Optional[Union[float, Sequence[float], Dict[Any, float]]], default None
        Initial parameter estimate. For group-stratified models, may be a sequence (matching `levels`)
        or dict mapping levels to values.
    fix_param_value : Union[bool, Sequence[bool], Dict[Any, bool]], default False
        Whether to hold parameter fixed. For group-stratified models, may be a sequence or dict.
    prior : Optional[Union[Any, Sequence[Any], Dict[Any, Any]]], default None
        Prior distribution(s). For group-stratified models, may be a sequence or dict.
    """
    coeff_name: str = "sigma"
    log_transform_init_val: bool = False
    subject_level_intercept: bool = False
    variance_floor: float = 1e-6
    group_by: Optional[str] = None
    levels: Optional[List[Any]] = None
    optimization_init_val: Optional[Union[float, Sequence[float], Dict[Any, float]]] = None
    fix_param_value: Union[bool, Sequence[bool], Dict[Any, bool]] = False
    prior: Optional[Union[Any, Sequence[Any], Dict[Any, Any]]] = None

    def __post_init__(self):
        _setup_residual_error_spec(self, is_proportional=True)


def safe_signed_log(x: Union[float, np.ndarray, jnp.ndarray]) -> Union[float, np.ndarray, jnp.ndarray]:
    r"""
    Computes a symmetric, signed logarithm $\text{sign}(x) \cdot \ln(1 + |x|)$.

    Guarantees finite real outputs for zero, positive, and negative values.

    Parameters
    ----------
    x : Union[float, np.ndarray, jnp.ndarray]
        Input scalar or array.

    Returns
    -------
    Union[float, np.ndarray, jnp.ndarray]
        Signed log-transformed value or array.
    """
    sign = np.sign(x)
    return sign * np.log1p(np.abs(x))


@dataclass
class FitResult:
    """
    A data class to store the results of a fitting procedure and post-fit diagnostics.
    """
    # --- Core Optimizer Outputs (populated during fit2) ---
    fit_method: Literal['scipy', 'jaxopt', 'optax', 'optimistix', 'jaxopt-scipy']
    """The optimization library used for the fit."""

    x: jnp.ndarray | np.ndarray
    """The optimized parameters, as either a JAX or NumPy array."""

    state: Tuple | OptimizeResult | Any
    """
    The final state of the optimizer. This can be a tuple for stateful
    optimizers like optax or a Scipy `OptimizeResult` object.
    """

    fun: np.float64 | jnp.float64 | float
    """Final objective function value."""

    nit: np.int32 | jnp.int32 | int
    """Number of optimizer iterations."""

    success: bool
    """Whether the optimizer exited successfully."""

    nfev: Optional[np.int32 | jnp.int32 | int] = None
    """Number of objective function evaluations."""

    aux: Optional[dict] = field(default=None, repr=False)
    """Auxiliary dictionary returned by the objective function at the solution."""

    optx_result: Optional[eqx.Enumeration] = None
    """Optimistix result enumeration (when fit_method == 'optimistix')."""

    optx_sol: Optional[optx.Solution] = field(default=None, repr=False)
    """Full Optimistix solution object (when fit_method == 'optimistix')."""

    bfgs_hess_inv: Optional[Any] = field(default=None, repr=False)
    """Inverse Hessian approximation from SciPy BFGS/L-BFGS-B solver, used for Stage 4 CI estimation when hessian_source='bfgs'."""

    run_id: Optional[str] = None
    """MLflow run ID associated with this fit."""

    fit_id: Optional[uuid.UUID] = None
    """Unique identifier for this fit execution."""

    opt_time: Optional[float] = None
    """Pure optimization wall-clock execution time in seconds."""

    execution_time: Optional[float] = None
    """SciPy solver execution_time if reported by optimizer (e.g. trust-constr)."""

    # --- Post-Fit Diagnostics & Summary Outputs (populated by post_fit) ---
    post_fit_completed: bool = False
    """Whether post_fit() diagnostics have been computed and populated."""

    neg2ll: Optional[np.float64 | jnp.float64 | float] = None
    """Final -2 log-likelihood value."""

    aic: Optional[np.float64 | jnp.float64 | float] = None
    """Akaike Information Criterion."""

    bic: Optional[np.float64 | jnp.float64 | float] = None
    """Bayesian Information Criterion."""

    metrics: Optional[pd.Series] = None
    """Summary series containing OBJF, Negative 2 Log-Likelihood, Log-Likelihood, AIC, and BIC."""

    param_summary: Optional[pd.DataFrame] = field(default=None, repr=False)
    """Parameter summary DataFrame with fitted values, standard errors, RSE%, CIs, and back-transformed values."""

    ci: Optional[dict] = field(default=None, repr=False)
    """Confidence interval and standard error dictionary produced by get_robust_ci_foce_jax."""

    alpha_info: Optional[Tuple[float, str]] = None
    """Tuple of (alpha, alpha_label) for confidence intervals, e.g. (0.05, '95')."""

    unpacked_params: Optional[dict] = field(default=None, repr=False)
    """Unpacked parameter dictionary ('pop_coeff', 'sigma2_add', 'sigma_prop', 'omega2', 'theta')."""

    b_i: Optional[jnp.ndarray | np.ndarray] = field(default=None, repr=False)
    """Empirical Bayes estimates (individual random effects eta_i) of shape (n_subjects, n_omega)."""

    pred_y: Optional[List[jnp.ndarray | np.ndarray]] = field(default=None, repr=False)
    """List of unpadded observation predictions per ODE."""

    pred_df: Optional[List[pd.DataFrame]] = field(default=None, repr=False)
    """List of diagnostic prediction DataFrames per ODE (PRED, IPRED, CPRED, RES, WRES, IRES, IWRES, CRES, CWRES)."""

    subject_ode_params_PRED: Optional[pd.DataFrame] = field(default=None, repr=False)
    """Subject-level ODE parameters without random effects (population PRED parameters)."""

    subject_ode_params_IPRED: Optional[pd.DataFrame] = field(default=None, repr=False)
    """Subject-level ODE parameters with individual random effects (IPRED parameters)."""

    subject_pk_params_PRED: Optional[pd.DataFrame | Dict[int, pd.DataFrame]] = field(default=None, repr=False)
    """Subject-level secondary PK summary parameters at population level (when estimate_summary_stats=True)."""

    subject_pk_params_IPRED: Optional[pd.DataFrame | Dict[int, pd.DataFrame]] = field(default=None, repr=False)
    """Subject-level secondary PK summary parameters at individual level (when estimate_summary_stats=True)."""

    _loss_bundle: Optional[Tuple] = field(default=None, repr=False)
    """Raw (loss, aux_dict) bundle evaluated at the final fitted parameters."""

    shrinkage: Optional[pd.Series] = field(default=None, repr=False)
    """Eta-shrinkage percentages per random effect (1.0 - SD(eta_i)/omega) * 100."""

    residual_stats: Optional[pd.DataFrame] = field(default=None, repr=False)
    """Summary of residual statistics (Mean, MAE, RMS, Variance) for each residual type."""

    outer_hessian_bundle: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Full OuterHessianBundle from compute_outer_hessian (Stage 2/3) or unified Stage 4 non-analytic estimators (WP-1B)."""

    r_matrix: Optional[np.ndarray] = field(default=None, repr=False)
    """Observed Fisher Information matrix R = 0.5 * H_outer (or Empirical Fisher S under hessian_source='fisher_information') on unconstrained scale (P, P)."""

    r_matrix_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Information matrix R_phi on natural parameter scale via Eq. 21 (P, P)."""

    s_matrix: Optional[np.ndarray] = field(default=None, repr=False)
    """Outer cross-product of individual NLL score vectors S = sum_i g_i g_i^T (g_i = 0.5 * grad_i) (+ R_reg when regularized) on unconstrained scale (P, P)."""

    s_matrix_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Outer cross-product of individual score vectors S_phi on natural parameter scale (P, P)."""

    cov_r: Optional[np.ndarray] = field(default=None, repr=False)
    """Asymptotic covariance matrix V_R = R^{-1} on unconstrained optimizer scale (P, P)."""

    cov_r_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Asymptotic covariance matrix V_{R, phi} on natural parameter scale (P, P)."""

    cov_sandwich: Optional[np.ndarray] = field(default=None, repr=False)
    """Huber-White sandwich covariance matrix V_sand = R^{-1} S R^{-1} on unconstrained scale (P, P)."""

    cov_sandwich_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Huber-White sandwich covariance matrix V_{sand, phi} on natural parameter scale (P, P)."""

    corr_r: Optional[np.ndarray] = field(default=None, repr=False)
    """Parameter correlation matrix derived from cov_r (P, P)."""

    corr_r_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Parameter correlation matrix derived from cov_r_natural (P, P)."""

    corr_sandwich: Optional[np.ndarray] = field(default=None, repr=False)
    """Parameter correlation matrix derived from cov_sandwich (P, P)."""

    corr_sandwich_natural: Optional[np.ndarray] = field(default=None, repr=False)
    """Parameter correlation matrix derived from cov_sandwich_natural (P, P)."""

    condition_number_r: Optional[float] = None
    """Spectral condition number kappa(R) = lambda_max(R) / lambda_min(R) on unconstrained scale."""

    condition_number_r_natural: Optional[float] = None
    """Spectral condition number kappa(R_phi) on natural parameter scale."""

    collinearity_warning: Optional[bool] = None
    """True if kappa(R) > 10^3 or R is not positive-definite."""

    asymptotic_inference: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Complete asymptotic inference dictionary (SEs, %RSE, natural Wald & transformed CIs)."""

    summary_df: Optional[Any] = field(default=None, repr=False)
    """Structured asymptotic inference DataFrame (Observed Fisher and Huber-White sandwich SEs, %RSE, Wald & transformed CIs)."""

    hessian_conditioning: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Spectral conditioning metrics for the Observed Fisher matrix R = 0.5 * H_beta (eigenvalues, condition number, and positive-definiteness)."""

    prior_spectral_shift: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Eigenvalue conditioning breakdown of R_total = R_data + R_reg into unregularized data curvature and prior regularization curvature."""

    meta_learning: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Stage 6 hyperparameter meta-learning diagnostics (MacKay Empirical Bayes ARD / super-subject pooling or bilevel IFT)."""

@flax.struct.dataclass
class ParamsIdx:
    """
    PyTree structure defining integer index slices for parameter blocks in JAX arrays.

    Attributes
    ----------
    pop : tuple
        Start and end slice indices for population ODE parameters (`log_pop_coeff`).
    sigma_add : tuple
        Start and end slice indices for additive error variance parameters (`sigma2_add`).
    sigma_prop : tuple
        Start and end slice indices for proportional error parameters (`sigma_prop`).
    omega : tuple
        Start and end slice indices for random effect covariance parameters (`omega2`).
    theta : tuple
        Start and end slice indices for fixed-effect covariate parameters (`theta`).
    """
    pop: tuple
    sigma_add: tuple
    sigma_prop: tuple
    omega: tuple
    theta: tuple
    omega_iov: tuple = (0, 0)


def calculate_cwres_cpred(
    value_out: Dict[str, Any],
    loss_static_kwargs: LossStaticKwargs,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    r"""Post-process auxiliary FOCEi objective outputs to compute CPRED and CWRES.

    Calculates Conditional Population Predictions (CPRED) and Conditional Weighted Residuals (CWRES)
    using the Lindstrom-Bates first-order Taylor expansion (Hooker et al. 2007).

    Parameters
    ----------
    value_out : Dict[str, Any]
        The auxiliary dictionary returned by `approx_neg2ll_loss_jax`, containing
        `b_i`, `omega2`, `sigma2_add`, `sigma_prop`, `padded_pred_y`, and `J_conc_wrt_eta_masked`.
    loss_static_kwargs : LossStaticKwargs
        Static evaluation dictionary containing `padded_y`, `time_mask_y`, and
        `subject_ode_active_status`.

    Returns
    -------
    Tuple[List[np.ndarray], List[np.ndarray]]
        `(cpred_padded, cwres_padded)` where:
        - `cpred_padded`: List of arrays matching `padded_y` shape containing CPREDs.
        - `cwres_padded`: List of arrays matching `padded_y` shape containing CWRES.
    """

    padded_y = loss_static_kwargs['padded_y']
    time_mask_y = loss_static_kwargs['time_mask_y']
    subject_ode_active_status = loss_static_kwargs['subject_ode_active_status']

    # Extract components from the JAX output dictionary
    b_i = np.array(value_out['b_i'])                                # Shape: (n_subjects, n_eta)
    omega2 = np.array(value_out['omega2'])                          # Shape: (n_eta, n_eta)
    sigma2_add = np.array(value_out['sigma2_add'])                  # Additive error variance
    sigma_prop = np.array(value_out['sigma_prop'])                  # Proportional error variance
    padded_pred_y = value_out['padded_pred_y']                      # IPRED batches
    J_conc_wrt_eta_masked = value_out['J_conc_wrt_eta_masked']      # Jacobian batches

    n_batches = len(padded_pred_y)
    n_subjects = b_i.shape[0]

    propagate_sigma2_arr = loss_static_kwargs.get("propagate_sigma2_arr", None)

    # Initialize output lists with the exact same padded shapes
    cpred_padded_list = [np.zeros_like(y) for y in padded_y]
    cwres_padded_list = [np.zeros_like(y) for y in padded_y]

    for batch_idx in range(n_batches):
        ode_i_sigma_prop = sigma_prop[batch_idx]
        ode_i_sigma2_add = sigma2_add[batch_idx]
        if propagate_sigma2_arr is not None and batch_idx < len(propagate_sigma2_arr):
            ode_i_propagate_sigma2 = propagate_sigma2_arr[batch_idx]
        else:
            ode_i_propagate_sigma2 = propagate_sigma2_combined
        for subj_idx in range(n_subjects):
            # Skip if this subject is not active in this batch/occasion
            if not subject_ode_active_status[subj_idx, batch_idx]:
                continue

            # 1. Extract valid (unmasked) data for this specific subject
            mask = np.array(time_mask_y[batch_idx][subj_idx], dtype=bool)
            if not np.any(mask):
                continue # No valid observations for this subject in this batch

            dv_i = np.array(padded_y[batch_idx][subj_idx][mask])
            ipred_i = np.array(padded_pred_y[batch_idx][subj_idx][mask])
            J_i = np.array(J_conc_wrt_eta_masked[batch_idx][subj_idx][mask, :])
            eta_i = b_i[subj_idx]

            # 2. Calculate FOCE Conditional Prediction (CPRED)
            # E[y] approx = IPRED - J * eta
            cpred_i = ipred_i - (J_i @ eta_i)

            # 3. Calculate the Residual Error Variance Matrix (Sigma_i)
            # Diagonal matrix based on error model evaluated at IPRED
            g_add_arr = loss_static_kwargs.get("obs_error_group_idx_add_arr", None)
            g_prop_arr = loss_static_kwargs.get("obs_error_group_idx_prop_arr", None)
            if g_add_arr is not None and batch_idx < len(g_add_arr) and g_add_arr[batch_idx] is not None:
                g_add_i = np.array(g_add_arr[batch_idx][subj_idx][mask])
                s2_vec = np.atleast_1d(ode_i_sigma2_add)
                s2_add_eval = s2_vec[np.maximum(g_add_i, 0)] if s2_vec.shape[0] > 0 else 0.0
            else:
                s2_add_eval = ode_i_sigma2_add

            if g_prop_arr is not None and batch_idx < len(g_prop_arr) and g_prop_arr[batch_idx] is not None:
                g_prop_i = np.array(g_prop_arr[batch_idx][subj_idx][mask])
                sp_vec = np.atleast_1d(ode_i_sigma_prop)
                sp_eval = sp_vec[np.maximum(g_prop_i, 0)] if sp_vec.shape[0] > 0 else 0.0
            else:
                sp_eval = ode_i_sigma_prop

            var_res_i = np.asarray(ode_i_propagate_sigma2(ipred_i, s2_add_eval, sp_eval))
            Sigma_i = np.diag(var_res_i)

            # 4. Calculate the FOCE Marginal Variance Matrix (V_i)
            # V = J * Omega * J^T + Sigma
            V_i = (J_i @ omega2 @ J_i.T) + Sigma_i

            # 5. Cholesky Decomposition
            # Factor V_i into L * L^T (lower=True means we want the lower triangular L)
            L = la.cholesky(V_i, lower=True)

            # 6. Calculate CWRES via Forward Substitution
            # We want x such that L * x = res_foce_i
            # This mathematically evaluates to x = L^-1 * res_foce_i
            res_foce_i = dv_i - cpred_i
            cwres_i = la.solve_triangular(L, res_foce_i, lower=True)

            # 7. Map unmasked arrays back to the padded structures
            cpred_padded_list[batch_idx][subj_idx, mask] = cpred_i
            cwres_padded_list[batch_idx][subj_idx, mask] = cwres_i

    return cpred_padded_list, cwres_padded_list


def _normalize_param_str(val: Any) -> str:
    """Normalize optimizer and solver method names for conflict comparison."""
    s = str(val).lower()
    for prefix in ("scipy-", "scipy_", "optimistix-", "optimistix_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.replace("-", "").replace("_", "")


def _collect_and_validate_parameter(
    param_name: str,
    sources_and_values: List[Tuple[str, Any]],
    canonical_spec: str,
    is_numeric: bool = True,
    default_val: Any = None,
) -> Any:
    """Collect parameter values from multiple incoming sources, validating consistency.

    If no source provides a value, returns default_val.
    If exactly one source provides a value, returns that value.
    If multiple sources provide values:
      - Validates that all values agree (via np.isclose for numeric or normalized equality for strings).
      - If they agree, returns the agreed value.
      - If they conflict, raises a descriptive ValueError pointing to canonical_spec.
    """
    valid_entries = [(src, val) for src, val in sources_and_values if val is not None]
    if not valid_entries:
        return default_val
    if len(valid_entries) == 1:
        return valid_entries[0][1]

    first_src, first_val = valid_entries[0]
    for src, val in valid_entries[1:]:
        if is_numeric:
            try:
                matches = bool(np.isclose(float(first_val), float(val), rtol=1e-4, atol=1e-12))
            except (ValueError, TypeError):
                matches = False
        else:
            matches = (_normalize_param_str(first_val) == _normalize_param_str(val))
        if not matches:
            summary = "\n".join(f"  - `{s}` = {v}" for s, v in valid_entries)
            raise ValueError(
                f"Conflicting configuration values provided for `{param_name}` across multiple pathways:\n"
                f"{summary}\n"
                f"To resolve this ambiguity and ensure safe solver execution, please configure `{param_name}` "
                f"exclusively via `{canonical_spec}`."
            )
    return first_val


class CompartmentalModel:
    """
    Non-linear mixed-effects (NLME) pharmacokinetic and pharmacodynamic compartmental model.

    Integrates systems of ordinary differential equations (ODEs) using Diffrax and JAX,
    parameterizing population fixed effects, covariate relationships, between-subject
    random effects, and residual error structures. Fits models via First-Order Conditional
    Estimation with Interaction (FOCE-I) Laplace approximation with exact implicit function
    theorem (IFT) sensitivities or forward sensitivity equations.

    Key Methods:
      - `fit2`: Fits model parameters to pharmacokinetic datasets using outer/inner optimization.
      - `post_fit`: Computes standard errors, confidence intervals, residuals, and diagnostic summaries.
      - `predict`: Simulates population (PRED) and individual (IPRED) concentration profiles on arbitrary grids.
      - `evaluate_objective`: Evaluates the objective function / -2LL loss bundle at arbitrary parameters.
      - `get_final_params`: Returns final parameter vectors on centered or natural log scales.
      - `get_diagnostic_df`: Extracts standardized observed, predicted, and residual diagnostic DataFrames.
      - `format_parameter_table`: Builds publication- or analytical-style parameter comparison tables.
      - `residual_summary`: Computes summary residual metrics and paired statistical hypothesis tests.
      - `plot_gof`: Generates 3-panel Goodness-of-Fit plots (DV vs PRED, CPRED, IPRED).
      - `plot_residuals`: Generates 3-panel residual diagnostics (vs Time, vs Prediction, Violin/Boxplot).
      - `plot_subject_profiles`: Overlays observed subject data with continuous prediction curves.
    """
    init_vals_pd_cols = InitValsPdCols()

    def __init__(
        self,
        model_name: Optional[str] = None,
        groupby_col: str = "SUBJID",
        occasion_col: Optional[str] = None,
        reset_state_on_occasion: bool = False,
        dep_var_cols: str | List[str] = "DV",
        dep_var_cols_src: Optional[str | List[str]] = None,
        dose_col: str = "AMT",
        time_col: str = "TIME",
        pk_model_class: List[Type[PKBaseODE]] | Type[PKBaseODE] = None,
        ode_t0_cols: List[str] | List[List[str]] = None,
        ode_t0_time_val: int | float = 0,
        population_coeff: Optional[List[PopulationCoefficient]] = None,
        dep_vars: Optional[Dict[str, List[ObjectiveFunctionColumn]]] = None,
        loss_summary_name: Optional[str] = None,
        model_error_sigma: Optional[PopulationCoefficient | List[PopulationCoefficient]] = None,
        model_error_sigma_prop: Optional[PopulationCoefficient | List[PopulationCoefficient]] = None,
        verbose: bool = False,
        batch_id: Optional[uuid.UUID] = None,
        use_full_omega: bool = False,
        center_log_scale_params: bool = True,
        use_surrogate_neg2ll: bool = True,
        jax_loss: Callable = FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        objective_regularization_func: Optional[Callable] = None,
        custom_mlflow_loggers: Optional[Any] = None,
        outer_optimizer_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        inner_optimizer_config: Optional[Union[InnerOptimizerConfig, Dict[str, Any]]] = None,
        ivp_solver_config: Optional[Union[IVPSolverConfig, Dict[str, Any]]] = None,
        inner_optimizer_gtol: Optional[float] = None,
        inner_optimizer_maxiter: Optional[int] = None,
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
        extreme_bounds: Optional[Union[ExtremeBoundsConfig, Dict[str, float]]] = None,
        publication_mode: bool = False,
        reuse_inner_sensitivities: Optional[bool] = None,
        reuse_omega_inversion: Optional[bool] = None,
        exact_focei: bool = False,
        true_laplace: bool = False,
        log_to_mlflow: bool = True,
        compositional_jet_mode: Literal["analytic", "anchored_fd"] = "analytic",
        compositional_fd_eps: Optional[float] = None,
        compositional_scale_fd_step: bool = True,
        # Legacy/compatibility aliases
        optimizer_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        optimizer_tol_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        tolerance_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        ode_solver_config: Optional[Union[IVPSolverConfig, Dict[str, Any]]] = None,
        **deprecated_kwargs,
    ):
        """Workhorse class for parameterizing and fitting the parameters of an ODE to data.

        Args:
            model_name (str, optional): The name of the model used for logging. Defaults to None.
            groupby_col (str, optional): Column name in DataFrame identifying groups/subjects. Defaults to "SUBJID".
            occasion_col (str, optional): Column name in DataFrame identifying dosing occasions (OCC).
                When specified, relative evaluation grids are homogenized and sequential per-occasion
                IVP solves are chained via jax.lax.scan. Defaults to None.
            dep_var_cols (str | List[str], optional): Dependent variable column name(s) per ODE. Defaults to "DV".
            dep_var_cols_src (str | List[str], optional): Source column name(s) for dependent variables. Defaults to dep_var_cols.
            dose_col (str, optional): Column name for initial dose mass. Defaults to "AMT".
            time_col (str, optional): Column name for timepoints. Defaults to "TIME".
            pk_model_class (Type[PKBaseODE] | List[Type[PKBaseODE]], optional): ODE model class(es). Defaults to None.
            ode_t0_cols (List[str] | List[List[str]], optional): Column name(s) for ODE initial conditions.
            ode_t0_time_val (int | float, optional): Initial time value. Defaults to 0.
            population_coeff (List[PopulationCoefficient], optional): Specification of ODE parameter distributions.
            dep_vars (Dict[str, List[ObjectiveFunctionColumn]], optional): Fixed-effect covariate relationships.
            loss_summary_name (str, optional): Name of objective in reporting/MLflow. Inherited from jax_loss if None.
            model_error_sigma (PopulationCoefficient | List[PopulationCoefficient], optional): Additive error specification.
            model_error_sigma_prop (PopulationCoefficient | List[PopulationCoefficient], optional): Proportional error specification.
            verbose (bool, optional): Controls verbosity of the outer optimizer where supported. Defaults to False.
            batch_id (uuid.UUID, optional): Identifier for batch / MLflow experiment. Defaults to new UUID.
            use_full_omega (bool, optional): Whether to estimate full Cholesky covariance matrix for random effects. Defaults to False.
            center_log_scale_params (bool, optional): Center log-scale parameters at 0 during optimization. Defaults to True.
            use_surrogate_neg2ll (bool, optional): Omit constant terms during optimization. Defaults to True.
            jax_loss (Callable, optional): Loss function callable. Defaults to FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER.
            objective_regularization_func (Callable, optional): Custom penalty/regularization function.
            custom_mlflow_loggers (dict | list, optional): Custom MLflow loggers.
            outer_optimizer_config (OuterOptimizerConfig | dict, optional): Outer population parameter optimizer configuration.
            inner_optimizer_config (InnerOptimizerConfig | dict, optional): Inner individual MAP optimizer configuration.
            ivp_solver_config (IVPSolverConfig | dict, optional): Diffrax IVP solver configuration for forward and augmented ODEs.
            inner_optimizer_gtol (float, optional): Inner optimizer gradient convergence stopping tolerance.
            inner_optimizer_maxiter (int, optional): Maximum iteration limit for inner individual MAP solve.
            optimization_phase (Literal["exploratory", "standard", "asymptotic", "verification", "hypergradient", "ard", "meta-learning"], optional):
                Coordinated multi-phase optimization and IVP solver precision preset.
            extreme_bounds (ExtremeBoundsConfig | dict, optional): Extreme bounds clipping configuration.
            optimizer_config (OuterOptimizerConfig | dict, optional): Deprecated alias for outer_optimizer_config.
            optimizer_tol_config (OuterOptimizerConfig | dict, optional): Deprecated alias for outer_optimizer_config.
            tolerance_config (OuterOptimizerConfig | dict, optional): Deprecated alias for outer_optimizer_config.
            ode_solver_config (IVPSolverConfig | dict, optional): Deprecated alias for ivp_solver_config.

        Note:
            Optimizer and IVP settings on `outer_optimizer_config`, `inner_optimizer_config`, and
            `ivp_solver_config` act as live single sources of truth: derived model attributes
            (`outer_optimizer`, `minimize_method`, `scipy_options`, `optimistix_options`, `ode_solver`,
            tolerances, etc.) are exposed as live properties backed by these config objects. Caller-supplied
            config objects and model structural definitions (`population_coeff`, `dep_vars`) are deep-copied
            during `__init__` so shared preset/config instances are never mutated across models.
        """
        self._scipy_options_override: Dict[str, Any] = {}
        self._optimistix_options_override: Dict[str, Any] = {}
        self._resolved_ivp_snapshot_: Optional[Tuple[Any, ...]] = None

        (
            groupby_col,
            occasion_col,
            self._outer_optimizer_config,
            self._inner_optimizer_config,
            self._ivp_solver_config,
        ) = self._handle_deprecated_init_kwargs(
            deprecated_kwargs,
            groupby_col=groupby_col,
            occasion_col=occasion_col,
            outer_optimizer_config=outer_optimizer_config,
            inner_optimizer_config=inner_optimizer_config,
            ivp_solver_config=ivp_solver_config,
            publication_mode=publication_mode,
            optimizer_config=optimizer_config,
            optimizer_tol_config=optimizer_tol_config,
            tolerance_config=tolerance_config,
            ode_solver_config=ode_solver_config,
            inner_optimizer_gtol=inner_optimizer_gtol,
            inner_optimizer_maxiter=inner_optimizer_maxiter,
        )

        # Multi-ODE detection
        if isinstance(pk_model_class, list):
            self._n_ode = len(pk_model_class)
        else:
            self._n_ode = 1
            pk_model_class = [pk_model_class]

        self.exact_focei = exact_focei
        self.true_laplace = true_laplace
        if self.true_laplace:
            self.exact_focei = True
            if jax_loss in (FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER, FOCEiExactLoss):
                self.jax_loss = TrueLaplaceLoss
            else:
                self.jax_loss = jax_loss
        elif exact_focei and jax_loss is FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER:
            self.jax_loss = FOCEiExactLoss
        else:
            self.jax_loss = jax_loss
        self.use_full_omega = use_full_omega
        self.loss_summary_name = (
            loss_summary_name
            if loss_summary_name is not None
            else getattr(self.jax_loss, "summary_name", "neg2_loglikelihood")
        )
        self.batch_id = uuid.uuid4() if batch_id is None else batch_id
        self.model_name = model_name
        self.center_log_scale_params = center_log_scale_params
        self.use_surrogate_neg2ll = use_surrogate_neg2ll
        self.verbose = verbose
        self.publication_mode = publication_mode
        if publication_mode:
            self.reuse_inner_sensitivities = False if reuse_inner_sensitivities is None else reuse_inner_sensitivities
            self.reuse_omega_inversion = False if reuse_omega_inversion is None else reuse_omega_inversion
        else:
            self.reuse_inner_sensitivities = True if reuse_inner_sensitivities is None else reuse_inner_sensitivities
            self.reuse_omega_inversion = True if reuse_omega_inversion is None else reuse_omega_inversion
        if self.exact_focei:
            self.reuse_inner_sensitivities = True
        if self.true_laplace:
            self.publication_mode = False
            self.reuse_inner_sensitivities = True

        self.log_to_mlflow = bool(log_to_mlflow)
        self.compositional_jet_mode = compositional_jet_mode
        self._user_compositional_fd_eps = (
            float(compositional_fd_eps) if compositional_fd_eps is not None else None
        )
        self.compositional_scale_fd_step = compositional_scale_fd_step
        self.optimize_omega_on_log_scale = True
        self.optimize_sigma_on_log_scale = True

        # Uninitialized pk_model_class for inspection/hashing
        self._pk_model_class = pk_model_class
        # Initialized pk_model_class for ivp solving
        self.pk_model_class = [i() for i in pk_model_class]
        self.dose_col = dose_col
        dep_vars = {} if dep_vars is None else dep_vars
        population_coeff = [] if population_coeff is None else population_coeff

        if model_error_sigma is None:
            self.model_error_sigma = [None] * self._n_ode
        elif isinstance(model_error_sigma, list):
            self.model_error_sigma = model_error_sigma
        else:
            self.model_error_sigma = [model_error_sigma]

        if model_error_sigma_prop is None:
            self.model_error_sigma_prop = [None] * self._n_ode
        elif isinstance(model_error_sigma_prop, list):
            self.model_error_sigma_prop = model_error_sigma_prop
        else:
            self.model_error_sigma_prop = [model_error_sigma_prop]

        for item in self.model_error_sigma:
            if isinstance(item, ProportionalError):
                raise TypeError("model_error_sigma cannot be a ProportionalError instance; use AdditiveError.")
            if isinstance(item, (list, tuple)):
                raise ValueError("Cannot specify multiple additive error models on the same ODE (simultaneously global and group-stratified error is not identifiable).")
        for item in self.model_error_sigma_prop:
            if isinstance(item, AdditiveError):
                raise TypeError("model_error_sigma_prop cannot be an AdditiveError instance; use ProportionalError.")
            if isinstance(item, (list, tuple)):
                raise ValueError("Cannot specify multiple proportional error models on the same ODE (simultaneously global and group-stratified error is not identifiable).")

        if len(self.model_error_sigma) > self._n_ode:
            raise ValueError(
                f"Length of model_error_sigma ({len(self.model_error_sigma)}) exceeds number of ODEs ({self._n_ode}). "
                "Simultaneously global and group-stratified additive error on the same ODE is not identifiable."
            )
        if len(self.model_error_sigma_prop) > self._n_ode:
            raise ValueError(
                f"Length of model_error_sigma_prop ({len(self.model_error_sigma_prop)}) exceeds number of ODEs ({self._n_ode}). "
                "Simultaneously global and group-stratified proportional error on the same ODE is not identifiable."
            )

        self.ode_error_models_ = ()
        self.propagate_sigma2_arr_ = ()
        self.dR_df_arr_ = ()
        self.dR_dsigma2_add_arr_ = ()
        self.dR_dsigma_prop_arr_ = ()
        self.d2R_df2_arr_ = ()
        self.d2R_df_dsigma2_add_arr_ = ()
        self.d2R_df_dsigma_prop_arr_ = ()

        self.error_group_encoders_ = {}
        self.error_group_levels_ = {}
        self.obs_error_group_idx_add_ = ()
        self.obs_error_group_idx_prop_ = ()
        self.n_error_groups_add_ = ()
        self.n_error_groups_prop_ = ()
        self.sigma_add_ode_slices_ = None
        self.sigma_prop_ode_slices_ = None

        ode_t0_cols = (
            ode_t0_cols
            if (isinstance(ode_t0_cols, list) and len(ode_t0_cols) > 0 and isinstance(ode_t0_cols[0], list))
            else [ode_t0_cols]
        )
        self.ode_t0_cols = ode_t0_cols
        self.ode_output_names = deepcopy([ode_func.ode_output_names for ode_func in self.pk_model_class])

        self.groupby_col = groupby_col
        self.occasion_col = occasion_col
        self.reset_state_on_occasion = bool(reset_state_on_occasion)
        self.dep_var_cols = dep_var_cols if isinstance(dep_var_cols, list) else [dep_var_cols]
        if dep_var_cols_src is None:
            self.dep_var_cols_src = deepcopy(self.dep_var_cols)
        else:
            self.dep_var_cols_src = dep_var_cols_src if isinstance(dep_var_cols_src, list) else [dep_var_cols_src]

        self.conc_at_time_col = self.dep_var_cols[0]
        self.time_col = time_col
        self.ode_t0_time_val = ode_t0_time_val

        # ExtremeBoundsConfig
        if extreme_bounds is None:
            self.extreme_bounds_config = ExtremeBoundsConfig()
        elif isinstance(extreme_bounds, ExtremeBoundsConfig):
            self.extreme_bounds_config = deepcopy(extreme_bounds)
        elif isinstance(extreme_bounds, dict):
            valid_fields = set(f.name for f in fields(ExtremeBoundsConfig))
            invalid = set(extreme_bounds.keys()) - valid_fields
            if invalid:
                raise ValueError(f"Invalid keys in extreme_bounds: {invalid}. Expected subset of {valid_fields}")
            self.extreme_bounds_config = ExtremeBoundsConfig(**extreme_bounds)
        else:
            raise TypeError(f"extreme_bounds must be ExtremeBoundsConfig or dict, got {type(extreme_bounds)}")

        _all_pk_func_args = []
        for model_class in self.pk_model_class:
            _single_pk_func_args = np.array(model_class.ordered_str_params)
            _all_pk_func_args.append(_single_pk_func_args)
        _combined_pk_func_args = np.unique(np.concat(_all_pk_func_args))
        self.pk_args_diffeq = _combined_pk_func_args.tolist()

        sorted_pk_args = [None for i in self.pk_args_diffeq]
        known_pk_args = [(i.coeff_name, idx) for idx, i in enumerate(population_coeff)]
        for arg_name_idx, arg_name in enumerate(self.pk_args_diffeq):
            if arg_name in [i[0] for i in known_pk_args]:
                pop_coeff_obj_idx = [i[1] for i in known_pk_args if i[0] == arg_name]
                assert len(pop_coeff_obj_idx) == 1
                pop_coeff_obj_idx = pop_coeff_obj_idx[0]
                pop_coeff_obj = population_coeff[pop_coeff_obj_idx]
            else:
                pop_coeff_obj = PopulationCoefficient(arg_name)
            sorted_pk_args[arg_name_idx] = deepcopy(pop_coeff_obj)
        population_coeff = deepcopy(sorted_pk_args)

        for coef_obj in population_coeff:
            c = coef_obj.coeff_name
            if c not in (i for i in dep_vars):
                dep_vars[c] = []
        sorted_dep_vars = {}
        for tmp_obj in population_coeff:
            sorted_dep_vars[tmp_obj.coeff_name] = deepcopy(dep_vars[tmp_obj.coeff_name])
        dep_vars = deepcopy(sorted_dep_vars)
        assert [i.coeff_name for i in population_coeff] == [i for i in dep_vars]

        self.population_coeff = population_coeff
        self.dep_vars = dep_vars

        self._validate_parameterization()

        # Canonicalize and propagate residual error models for ODEs sharing the same source DV
        for err_type, err_list in [("additive", self.model_error_sigma), ("proportional", self.model_error_sigma_prop)]:
            first_error_for_dv = {}
            for ode_idx, dv_src in enumerate(self.dep_var_cols_src):
                err = err_list[ode_idx]
                if dv_src not in first_error_for_dv:
                    if err is not None:
                        first_error_for_dv[dv_src] = err
                else:
                    first_err = first_error_for_dv[dv_src]
                    if err is not None and err is not first_err:
                        warnings.warn(
                            f"Multiple {err_type} error models were specified for source DV '{dv_src}' "
                            f"(ODE {ode_idx} specified a conflicting error). Only one error model can apply "
                            f"to a given measurement source; the first specified error model will be used "
                            f"and will overwrite subsequent specifications for this DV.",
                            UserWarning,
                            stacklevel=2,
                        )
                    err_list[ode_idx] = first_err

        self._unpack_init_vals()
        self._initialize_tols()

        # Resolve stepsize controllers with computed tolerances
        self._resolve_stepsize_controllers()

        if optimization_phase is not None:
            self.configure_optimization_phase(optimization_phase)

        # Container for fit results
        self.fit_result_ = None
        self._user_provided_regularization_func = objective_regularization_func

        if objective_regularization_func is None:
            self.objective_regularization_func = objective_l2_passthrough
        else:
            self.objective_regularization_func = objective_regularization_func

        self._custom_mlflow_loggers_normalized: List[CustomMLflowLogger] = []
        if custom_mlflow_loggers is not None:
            if isinstance(custom_mlflow_loggers, dict):
                for k, v in custom_mlflow_loggers.items():
                    if isinstance(v, CustomMLflowLogger):
                        self._custom_mlflow_loggers_normalized.append(v)
                    elif callable(v):
                        self._custom_mlflow_loggers_normalized.append(
                            CustomMLflowLogger(name=k, fn=v, phase=("step", "post_fit"))
                        )
                    else:
                        raise TypeError(f"Expected callable or CustomMLflowLogger for '{k}', got {type(v)}")
            elif isinstance(custom_mlflow_loggers, (list, tuple)):
                for item in custom_mlflow_loggers:
                    if isinstance(item, CustomMLflowLogger):
                        self._custom_mlflow_loggers_normalized.append(item)
                    elif isinstance(item, dict):
                        self._custom_mlflow_loggers_normalized.append(CustomMLflowLogger(**item))
                    else:
                        raise TypeError(f"Expected CustomMLflowLogger or dict, got {type(item)}")
            else:
                raise TypeError(f"custom_mlflow_loggers must be dict or list, got {type(custom_mlflow_loggers)}")

        self._prepare_parameter_structures()

    @staticmethod
    def _handle_deprecated_init_kwargs(
        deprecated_kwargs: Dict[str, Any],
        groupby_col: str,
        occasion_col: Optional[str] = None,
        outer_optimizer_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        inner_optimizer_config: Optional[Union[InnerOptimizerConfig, Dict[str, Any]]] = None,
        ivp_solver_config: Optional[Union[IVPSolverConfig, Dict[str, Any]]] = None,
        publication_mode: bool = False,
        optimizer_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        optimizer_tol_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        tolerance_config: Optional[Union[OuterOptimizerConfig, Dict[str, Any]]] = None,
        ode_solver_config: Optional[Union[IVPSolverConfig, Dict[str, Any]]] = None,
        inner_optimizer_gtol: Optional[float] = None,
        inner_optimizer_maxiter: Optional[int] = None,
    ) -> Tuple[str, Optional[str], OuterOptimizerConfig, InnerOptimizerConfig, IVPSolverConfig]:
        """Process legacy/deprecated keyword arguments and resolve configuration objects."""
        # 1. Alias subject_id_col -> groupby_col
        if "subject_id_col" in deprecated_kwargs:
            warnings.warn(
                "`subject_id_col` is deprecated and will be removed in a future release; use `groupby_col` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            groupby_col = deprecated_kwargs.pop("subject_id_col")

        # Alias occ_col / within_subj_dose_occ_col -> occasion_col
        for alias in ("occ_col", "within_subj_dose_occ_col"):
            if alias in deprecated_kwargs:
                warnings.warn(
                    f"`{alias}` is deprecated and will be removed in a future release; use `occasion_col` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                if occasion_col is None:
                    occasion_col = deprecated_kwargs.pop(alias)
                else:
                    deprecated_kwargs.pop(alias)

        # 2. Removed legacy kwargs
        removed_legacy = {
            "aux_group_by_cols": "Hierarchical MCMC groups should be specified via PopulationCoefficient.",
            "conc_at_time_col": "Use `dep_var_cols` instead.",
            "dep_var_cols_ode_output_idx": "Observation mapping is handled by PKBaseODE.calc_observable_dv.",
            "solve_ode_at_time_col": "Mask censored rows with NaN in dep_var_cols instead.",
            "significant_digits": "Pass `significant_digits` to post_fit() instead.",
            "model_id": "Use `model_name` or `batch_id` instead.",
            "stiff_ode": "Stiffness is controlled by ode_solver in IVPSolverConfig.",
            "jit_jax_ivp_solver": "JIT compilation is controlled by debug_fit in fit2().",
            "jit_jax_loss": "JIT compilation is controlled by debug_fit in fit2().",
            "fit_jax_objective": "All fitting is now performed via JAX.",
            "optimize_omega_on_log_scale": "Omega is always optimized on the log scale.",
            "optimize_sigma_on_log_scale": "Sigma is always optimized on the log scale.",
        }
        for rem_kw, rem_reason in removed_legacy.items():
            if rem_kw in deprecated_kwargs:
                deprecated_kwargs.pop(rem_kw)
                warnings.warn(
                    f"`{rem_kw}` is deprecated/removed and has no effect. {rem_reason}",
                    DeprecationWarning,
                    stacklevel=3,
                )

        # 3. Inner optimizer kwargs and config
        inner_config_was_explicit = (
            (inner_optimizer_config is not None)
            or (inner_optimizer_gtol is not None)
            or (inner_optimizer_maxiter is not None)
            or any(k in deprecated_kwargs for k in ("optimizer_inner_gtol", "optimizer_inner_tol", "inner_optimizer_gtol", "inner_optimizer_maxiter"))
        )
        inner_gtol_sources = []
        if inner_optimizer_gtol is not None:
            inner_gtol_sources.append(("inner_optimizer_gtol_param", inner_optimizer_gtol))

        for alias_kw in ("optimizer_inner_gtol", "optimizer_inner_tol", "inner_optimizer_gtol"):
            if alias_kw in deprecated_kwargs:
                if alias_kw != "inner_optimizer_gtol":
                    warnings.warn(
                        f"Passing `{alias_kw}` directly to CompartmentalModel is deprecated; "
                        "use `inner_optimizer_config=InnerOptimizerConfig(gtol=...)` or `inner_optimizer_gtol=...` instead.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                inner_gtol_sources.append((alias_kw, deprecated_kwargs.pop(alias_kw)))

        if isinstance(inner_optimizer_config, InnerOptimizerConfig):
            inner_gtol_sources.append(("inner_optimizer_config.gtol", inner_optimizer_config.gtol))
        elif isinstance(inner_optimizer_config, dict) and "gtol" in inner_optimizer_config:
            inner_gtol_sources.append(("inner_optimizer_config['gtol']", inner_optimizer_config["gtol"]))

        inner_maxiter_sources = []
        if inner_optimizer_maxiter is not None:
            inner_maxiter_sources.append(("inner_optimizer_maxiter_param", inner_optimizer_maxiter))

        if "inner_optimizer_maxiter" in deprecated_kwargs:
            warnings.warn(
                "Passing `inner_optimizer_maxiter` directly to CompartmentalModel is deprecated; "
                "use `inner_optimizer_config=InnerOptimizerConfig(maxiter=...)` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            inner_maxiter_sources.append(("inner_optimizer_maxiter", deprecated_kwargs.pop("inner_optimizer_maxiter")))

        if isinstance(inner_optimizer_config, InnerOptimizerConfig):
            inner_maxiter_sources.append(("inner_optimizer_config.maxiter", inner_optimizer_config.maxiter))
        elif isinstance(inner_optimizer_config, dict) and "maxiter" in inner_optimizer_config:
            inner_maxiter_sources.append(("inner_optimizer_config['maxiter']", inner_optimizer_config["maxiter"]))

        inner_gtol_val = _collect_and_validate_parameter(
            "inner_gtol", inner_gtol_sources, "inner_optimizer_config=InnerOptimizerConfig(gtol=...)", default_val=None
        )
        inner_maxiter_val = _collect_and_validate_parameter(
            "inner_maxiter", inner_maxiter_sources, "inner_optimizer_config=InnerOptimizerConfig(maxiter=...)", default_val=None
        )

        if inner_optimizer_config is None:
            if publication_mode and inner_gtol_val is None and inner_maxiter_val is None:
                resolved_inner_opt = deepcopy(PUBLICATION_INNER_OPTIMIZER_CONFIG)
            else:
                resolved_inner_opt = InnerOptimizerConfig(
                    gtol=inner_gtol_val if inner_gtol_val is not None else 5e-4,
                    maxiter=inner_maxiter_val if inner_maxiter_val is not None else 200,
                )
        elif isinstance(inner_optimizer_config, InnerOptimizerConfig):
            resolved_inner_opt = deepcopy(inner_optimizer_config)
            if inner_gtol_val is not None:
                resolved_inner_opt.gtol = float(inner_gtol_val)
            if inner_maxiter_val is not None:
                resolved_inner_opt.maxiter = int(inner_maxiter_val)
        elif isinstance(inner_optimizer_config, dict):
            cfg_dict = deepcopy(inner_optimizer_config)
            if inner_gtol_val is not None:
                cfg_dict["gtol"] = float(inner_gtol_val)
            if inner_maxiter_val is not None:
                cfg_dict["maxiter"] = int(inner_maxiter_val)
            resolved_inner_opt = InnerOptimizerConfig(**cfg_dict)
        else:
            raise TypeError(f"inner_optimizer_config must be InnerOptimizerConfig or dict, got {type(inner_optimizer_config)}")

        # 4. Outer optimizer kwargs and config
        if outer_optimizer_config is None:
            if optimizer_tol_config is not None:
                outer_optimizer_config = optimizer_tol_config
            elif tolerance_config is not None:
                warnings.warn(
                    "`tolerance_config` is deprecated and will be removed in a future release; use `outer_optimizer_config` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                outer_optimizer_config = tolerance_config
            elif optimizer_config is not None:
                warnings.warn(
                    "`optimizer_config` is deprecated and will be removed in a future release; use `outer_optimizer_config` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                outer_optimizer_config = optimizer_config

        for alias_kw in ("tolerance_config", "optimizer_tol_config", "optimizer_config"):
            if alias_kw in deprecated_kwargs:
                warnings.warn(
                    f"`{alias_kw}` is deprecated and will be removed in a future release; use `outer_optimizer_config` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                val = deprecated_kwargs.pop(alias_kw)
                if outer_optimizer_config is None:
                    outer_optimizer_config = val

        outer_kwargs = {}
        outer_keys = {
            "tol_mode", "base_tol", "tol_cascade_factors", "optimizer_outer_gtol",
            "optimizer_outer_xtol", "initial_tr_radius", "gradient_tol", "linear_step_tol",
            "function_tol", "exploration_radius", "relative_step_tol", "minimize_method",
            "outer_optimizer", "scipy_maxiter", "scipy_tol", "scipy_options",
            "optimistix_options", "outer_optimistix_options",
            "augdyn_ode_solver_atol", "augdyn_ode_solver_rtol", "ode_solver_atol", "ode_solver_rtol"
        }
        for k in outer_keys:
            if k in deprecated_kwargs:
                if k == "tol_mode":
                    warnings.warn(
                        "Passing `tol_mode` directly to CompartmentalModel is deprecated; "
                        "use `optimization_phase` (e.g. 'standard', 'exploratory', 'asymptotic', 'verification') "
                        "or `outer_optimizer_config=OuterOptimizerConfig(...)` instead.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                elif k in ("base_tol", "tol_cascade_factors"):
                    warnings.warn(
                        f"Passing `{k}` directly to CompartmentalModel is deprecated; "
                        "the legacy tolerance cascade has been superseded by `optimization_phase` and explicit "
                        "`outer_optimizer_config=OuterOptimizerConfig(...)` settings.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                else:
                    warnings.warn(
                        f"Passing `{k}` directly to CompartmentalModel is deprecated; pass via `outer_optimizer_config=OuterOptimizerConfig({k}=...)` instead.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                target_k = "outer_optimistix_options" if k == "optimistix_options" else k
                outer_kwargs[target_k] = deprecated_kwargs.pop(k)

        # Validate outer optimizer parameters across sources
        chosen_method: Optional[str] = None
        if isinstance(outer_optimizer_config, OuterOptimizerConfig):
            gtol_sources = [("outer_optimizer_config.gtol", outer_optimizer_config.gtol)]
            for k in ("optimizer_outer_gtol", "gradient_tol"):
                if k in outer_kwargs:
                    gtol_sources.append((k, outer_kwargs[k]))
            if len(gtol_sources) > 1:
                _collect_and_validate_parameter("gtol", gtol_sources, "outer_optimizer_config=OuterOptimizerConfig(gtol=...)")

            xtol_sources = [("outer_optimizer_config.xtol", outer_optimizer_config.xtol)]
            for k in ("optimizer_outer_xtol", "linear_step_tol"):
                if k in outer_kwargs:
                    xtol_sources.append((k, outer_kwargs[k]))
            if len(xtol_sources) > 1:
                _collect_and_validate_parameter("xtol", xtol_sources, "outer_optimizer_config=OuterOptimizerConfig(xtol=...)")

            tr_sources = [("outer_optimizer_config.initial_tr_radius", outer_optimizer_config.initial_tr_radius)]
            for k in ("initial_tr_radius", "exploration_radius"):
                if k in outer_kwargs:
                    tr_sources.append((k, outer_kwargs[k]))
            if len(tr_sources) > 1:
                _collect_and_validate_parameter("initial_tr_radius", tr_sources, "outer_optimizer_config=OuterOptimizerConfig(initial_tr_radius=...)")

            method_sources = []
            if getattr(outer_optimizer_config, "_method_explicit", False):
                method_sources.append(("outer_optimizer_config.method", outer_optimizer_config.method))
            for k in ("outer_optimizer", "minimize_method"):
                if k in outer_kwargs:
                    method_sources.append((k, outer_kwargs[k]))
            if len(method_sources) > 1:
                chosen_method = _collect_and_validate_parameter("method", method_sources, "outer_optimizer_config=OuterOptimizerConfig(method=...)", is_numeric=False)
            elif method_sources:
                chosen_method = method_sources[0][1]
            for k in ("outer_optimizer", "minimize_method"):
                outer_kwargs.pop(k, None)

        if outer_optimizer_config is None:
            if publication_mode and not outer_kwargs:
                resolved_outer = deepcopy(PUBLICATION_OUTER_OPTIMIZER_CONFIG)
            else:
                resolved_outer = OuterOptimizerConfig(**outer_kwargs)
        elif isinstance(outer_optimizer_config, OuterOptimizerConfig):
            resolved_outer = deepcopy(outer_optimizer_config)
            if chosen_method is not None:
                resolved_outer.method = chosen_method
            for k, v in outer_kwargs.items():
                setattr(resolved_outer, k, deepcopy(v) if isinstance(v, dict) else v)
        elif isinstance(outer_optimizer_config, dict):
            cfg_dict = deepcopy(outer_optimizer_config)
            cfg_dict.update(outer_kwargs)
            resolved_outer = OuterOptimizerConfig(**cfg_dict)
        else:
            raise TypeError(f"outer_optimizer_config must be OuterOptimizerConfig or dict, got {type(outer_optimizer_config)}")

        # 5. IVP solver kwargs and config
        ivp_config_was_explicit = (
            (ivp_solver_config is not None)
            or (ode_solver_config is not None)
            or ("ode_solver_config" in deprecated_kwargs)
            or ("ivp_solver_config" in deprecated_kwargs)
            or any(k in deprecated_kwargs for k in ("ode_solver_atol", "ode_solver_rtol", "augdyn_ode_solver_atol", "augdyn_ode_solver_rtol", "atol", "rtol", "atol_sens", "rtol_sens"))
        )
        if ivp_solver_config is None and ode_solver_config is not None:
            warnings.warn(
                "`ode_solver_config` is deprecated and will be removed in a future release; use `ivp_solver_config` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            ivp_solver_config = ode_solver_config

        for alias_kw in ("ode_solver_config", "ivp_solver_config"):
            if alias_kw in deprecated_kwargs:
                if alias_kw == "ode_solver_config":
                    warnings.warn(
                        "`ode_solver_config` is deprecated and will be removed in a future release; use `ivp_solver_config` instead.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                val = deprecated_kwargs.pop(alias_kw)
                if ivp_solver_config is None:
                    ivp_solver_config = val

        ivp_kwargs = {}
        ivp_keys = {
            "ode_solver", "augdyn_ode_solver", "ode_stepsize_controller", "augdyn_ode_stepsize_controller",
            "ode_stepsize_controller_kwargs", "augdyn_ode_stepsize_controller_kwargs",
            "ode_dt0", "augdyn_ode_dt0", "dt0", "ode_max_steps", "augdyn_ode_max_steps",
            "solver_type", "use_adjoint_seminorm", "use_order_partitioned_norm",
            "atol", "rtol", "atol_sens", "rtol_sens", "order_atols", "order_rtols",
        }
        for k in ivp_keys:
            if k in deprecated_kwargs:
                warnings.warn(
                    f"Passing `{k}` directly to CompartmentalModel is deprecated; pass via `ivp_solver_config=IVPSolverConfig({k}=...)` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                ivp_kwargs[k] = deprecated_kwargs.pop(k)

        # Validate IVP solver parameters across sources
        if isinstance(ivp_solver_config, IVPSolverConfig):
            atol_sources = [("ivp_solver_config.atol", ivp_solver_config.atol)]
            for k in ("ode_solver_atol", "atol"):
                if k in ivp_kwargs:
                    atol_sources.append((k, ivp_kwargs[k]))
            if len(atol_sources) > 1:
                _collect_and_validate_parameter("ode_atol", atol_sources, "ivp_solver_config=IVPSolverConfig(atol=...)")

            rtol_sources = [("ivp_solver_config.rtol", ivp_solver_config.rtol)]
            for k in ("ode_solver_rtol", "rtol"):
                if k in ivp_kwargs:
                    rtol_sources.append((k, ivp_kwargs[k]))
            if len(rtol_sources) > 1:
                _collect_and_validate_parameter("ode_rtol", rtol_sources, "ivp_solver_config=IVPSolverConfig(rtol=...)")

        if ivp_solver_config is None:
            if publication_mode and not ivp_kwargs:
                resolved_ivp = deepcopy(PUBLICATION_IVP_SOLVER_CONFIG)
            else:
                resolved_ivp = IVPSolverConfig(**ivp_kwargs)
        elif isinstance(ivp_solver_config, IVPSolverConfig):
            resolved_ivp = deepcopy(ivp_solver_config)
            for k, v in ivp_kwargs.items():
                setattr(resolved_ivp, k, deepcopy(v) if isinstance(v, dict) else v)
        elif isinstance(ivp_solver_config, dict):
            cfg_dict = deepcopy(ivp_solver_config)
            cfg_dict.update(ivp_kwargs)
            resolved_ivp = IVPSolverConfig(**cfg_dict)
        else:
            raise TypeError(f"ivp_solver_config must be IVPSolverConfig or dict, got {type(ivp_solver_config)}")

        # Synchronize and validate legacy cross-config parameters
        if not ivp_config_was_explicit:
            if resolved_outer.ode_solver_atol is not None:
                resolved_ivp.atol = resolved_outer.ode_solver_atol
            if resolved_outer.ode_solver_rtol is not None:
                resolved_ivp.rtol = resolved_outer.ode_solver_rtol
            if resolved_outer.augdyn_ode_solver_atol is not None:
                resolved_ivp.atol_sens = resolved_outer.augdyn_ode_solver_atol
            if resolved_outer.augdyn_ode_solver_rtol is not None:
                resolved_ivp.rtol_sens = resolved_outer.augdyn_ode_solver_rtol
        else:
            atol_sync = [
                ("ivp_solver_config.atol", getattr(resolved_ivp, "atol", None)),
                ("outer_optimizer_config.ode_solver_atol", getattr(resolved_outer, "ode_solver_atol", None)),
            ]
            resolved_ivp.atol = _collect_and_validate_parameter(
                "ode_solver_atol", atol_sync, "ivp_solver_config=IVPSolverConfig(atol=...)", default_val=resolved_ivp.atol
            )

            rtol_sync = [
                ("ivp_solver_config.rtol", getattr(resolved_ivp, "rtol", None)),
                ("outer_optimizer_config.ode_solver_rtol", getattr(resolved_outer, "ode_solver_rtol", None)),
            ]
            resolved_ivp.rtol = _collect_and_validate_parameter(
                "ode_solver_rtol", rtol_sync, "ivp_solver_config=IVPSolverConfig(rtol=...)", default_val=resolved_ivp.rtol
            )

            atol_sens_sync = [
                ("ivp_solver_config.atol_sens", getattr(resolved_ivp, "atol_sens", None)),
                ("outer_optimizer_config.augdyn_ode_solver_atol", getattr(resolved_outer, "augdyn_ode_solver_atol", None)),
            ]
            resolved_ivp.atol_sens = _collect_and_validate_parameter(
                "augdyn_ode_solver_atol", atol_sens_sync, "ivp_solver_config=IVPSolverConfig(atol_sens=...)", default_val=resolved_ivp.atol_sens
            )

            rtol_sens_sync = [
                ("ivp_solver_config.rtol_sens", getattr(resolved_ivp, "rtol_sens", None)),
                ("outer_optimizer_config.augdyn_ode_solver_rtol", getattr(resolved_outer, "augdyn_ode_solver_rtol", None)),
            ]
            resolved_ivp.rtol_sens = _collect_and_validate_parameter(
                "augdyn_ode_solver_rtol", rtol_sens_sync, "ivp_solver_config=IVPSolverConfig(rtol_sens=...)", default_val=resolved_ivp.rtol_sens
            )

        if not inner_config_was_explicit:
            if resolved_outer.optimizer_inner_gtol is not None:
                resolved_inner_opt.gtol = float(resolved_outer.optimizer_inner_gtol)
        else:
            inner_sync = [
                ("inner_optimizer_config.gtol", getattr(resolved_inner_opt, "gtol", None)),
                ("outer_optimizer_config.optimizer_inner_gtol", getattr(resolved_outer, "optimizer_inner_gtol", None)),
            ]
            resolved_inner_opt.gtol = _collect_and_validate_parameter(
                "inner_optimizer_gtol", inner_sync, "inner_optimizer_config=InnerOptimizerConfig(gtol=...)", default_val=resolved_inner_opt.gtol
            )

        # 6. Reject unknown kwargs
        if deprecated_kwargs:
            unexpected = list(deprecated_kwargs.keys())
            raise TypeError(f"CompartmentalModel.__init__() got unexpected keyword argument(s): {unexpected}")

        return groupby_col, occasion_col, resolved_outer, resolved_inner_opt, resolved_ivp

    def _refresh_mlflow_spec_if_initialized(self) -> None:
        if getattr(self, "mlflow_logging_spec", None) is not None:
            self.mlflow_logging_spec = build_mlflow_logging_spec(self)

    def _set_outer_optimizer_config(self, val: Union[OuterOptimizerConfig, Dict[str, Any]]) -> None:
        if isinstance(val, dict):
            val = OuterOptimizerConfig(**deepcopy(val))
        elif not isinstance(val, OuterOptimizerConfig):
            raise TypeError(f"outer_optimizer_config must be OuterOptimizerConfig or dict, got {type(val)}")
        self._outer_optimizer_config = val
        self._scipy_options_override = {}
        self._optimistix_options_override = {}
        self._refresh_mlflow_spec_if_initialized()

    def _invalidate_ivp_closures(self) -> None:
        """Invalidate compiled JAX/Diffrax IVP closures so subsequent fits recompile."""
        if hasattr(self, "ivp_solvers_"):
            self.ivp_solvers_ = None
        loss_kw = getattr(self, "loss_static_kwargs_", None)
        if isinstance(loss_kw, dict):
            loss_kw["compiled_ivp_solver_arr"] = None
            loss_kw["compiled_ivp_solver_novmap_arr"] = None
            loss_kw["compiled_augdyn_ivp_solver_arr"] = None
            loss_kw["compiled_augdyn_ivp_solver_novmap_arr"] = None
            loss_kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"] = None
            loss_kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"] = None
            loss_kw["compositional_solver_configs"] = None

    def _post_fit_loss_config_snapshot(self) -> Tuple[Any, ...]:
        """Return a hashable snapshot of post-fit loss/IVP/inner/bounds configuration settings."""
        eb = getattr(self, "extreme_bounds_config", None)
        eb_snap = (
            None
            if eb is None
            else (
                eb.log_ode_coeff_extreme_upper_clip_outer,
                eb.log_ode_coeff_extreme_lower_clip_outer,
                eb.log_ode_coeff_extreme_upper_clip_inner,
                eb.log_ode_coeff_extreme_lower_clip_inner,
                eb.eta_for_log_scale_coeff_upper_clip,
                eb.eta_for_log_scale_coeff_lower_clip,
            )
        )
        return (
            self._ivp_snapshot(),
            float(self._inner_optimizer_config.gtol),
            float(self._inner_optimizer_config.resolved_rtol),
            float(self._inner_optimizer_config.resolved_atol),
            int(self._inner_optimizer_config.maxiter),
            eb_snap,
        )

    def _ensure_post_fit_closures_and_loss_kwargs(self, *, recompile_objective: bool = False) -> None:
        """Keep `loss_static_kwargs_`, 0th/1st-order IVP solvers, and compiled objectives aligned with live configs."""
        self._ensure_stepsize_controllers_fresh()
        loss_kw = getattr(self, "loss_static_kwargs_", None)
        if not isinstance(loss_kw, dict):
            return

        need_ivp = (
            getattr(self, "ivp_solvers_", None) is None
            or loss_kw.get("compiled_ivp_solver_arr") is None
        )
        if need_ivp:
            pop_coeffs_for_J_idx = getattr(self, "pop_coeffs_for_J_idx_", None)
            if pop_coeffs_for_J_idx is None:
                pop_coeffs_for_J_idx = loss_kw.get("pop_coeff_for_J_idx")
            ode_coeffs_idx_map = getattr(self, "ode_coeffs_idx_map_", None)
            if ode_coeffs_idx_map is None:
                ode_coeffs_idx_map = loss_kw.get("ode_coeffs_idx_map")
            order_spec = getattr(self, "sensitivity_order_spec_", None)
            max_order = getattr(order_spec, "max_compiled_ode_order", 1) if order_spec is not None else 1
            if getattr(self, "ivp_solvers_", None) is None:
                self.ivp_solvers_ = self._compile_jax_ivp_solvers(
                    pop_coeffs_for_J_idx=pop_coeffs_for_J_idx,
                    ode_coeffs_idx_map=ode_coeffs_idx_map,
                    compile_augdyn=True,
                    compile_2ndorder=bool(max_order >= 2),
                )
            loss_kw["compiled_ivp_solver_arr"] = [s.get("jax_generic_ivp_stiff_jittable_") for s in self.ivp_solvers_]
            loss_kw["compiled_ivp_solver_novmap_arr"] = [s.get("jax_generic_ivp_stiff_jittable_novmap_") for s in self.ivp_solvers_]
            if self.ivp_solvers_ and "jax_generic_augdyn_ivp_stiff_jittable_" in self.ivp_solvers_[0]:
                loss_kw["compiled_augdyn_ivp_solver_arr"] = [s.get("jax_generic_augdyn_ivp_stiff_jittable_") for s in self.ivp_solvers_]
                loss_kw["compiled_augdyn_ivp_solver_novmap_arr"] = [s.get("jax_generic_augdyn_ivp_stiff_jittable_novmap_") for s in self.ivp_solvers_]

        loss_kw["optimizer_inner_tol"] = float(self._inner_optimizer_config.gtol)
        loss_kw["optimizer_inner_rtol"] = float(self._inner_optimizer_config.resolved_rtol)
        loss_kw["optimizer_inner_atol"] = float(self._inner_optimizer_config.resolved_atol)
        loss_kw["inner_optimizer_maxiter"] = int(self._inner_optimizer_config.maxiter)
        eb = getattr(self, "extreme_bounds_config", None)
        if eb is not None:
            for attr in (
                "log_ode_coeff_extreme_upper_clip_outer",
                "log_ode_coeff_extreme_lower_clip_outer",
                "log_ode_coeff_extreme_upper_clip_inner",
                "log_ode_coeff_extreme_lower_clip_inner",
                "eta_for_log_scale_coeff_upper_clip",
                "eta_for_log_scale_coeff_lower_clip",
            ):
                loss_kw[attr] = getattr(eb, attr)

        if (
            recompile_objective
            and getattr(self, "_jax_objective_function_", None) is not None
            and getattr(self, "unpacker_static_kwargs_", None) is not None
            and getattr(self, "jax_loss", None) is not None
        ):
            live_snap = self._post_fit_loss_config_snapshot()
            if getattr(self, "_compiled_objective_snapshot_", None) != live_snap:
                fit_obj_and_grad, predict_obj_and_unpack = create_jax_objective(
                    unpacker_static_kwargs=self.unpacker_static_kwargs_,
                    loss_static_kwargs=loss_kw,
                    jittable_loss=self.jax_loss,
                    jit_returns=True,
                    return_bundle_during_fit=True,
                )
                self._jax_objective_function_predict_, self._predict_unpack_ = predict_obj_and_unpack
                (
                    self._jax_objective_function_,
                    self._jax_objective_grad_,
                    self._jax_obj_and_grad_,
                ) = fit_obj_and_grad
                self._compiled_objective_snapshot_ = live_snap

    @staticmethod
    def _freeze_mapping(mapping: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, str], ...]:
        if not mapping:
            return ()
        return tuple((str(k), repr(v)) for k, v in sorted(mapping.items()))

    def _ivp_snapshot(self) -> Tuple[Any, ...]:
        cfg = self._ivp_solver_config
        return (
            cfg.ode_solver,
            cfg.augdyn_ode_solver,
            cfg.atol,
            cfg.rtol,
            cfg.atol_sens,
            cfg.rtol_sens,
            cfg.ode_stepsize_controller,
            cfg.augdyn_ode_stepsize_controller,
            self._freeze_mapping(cfg.ode_stepsize_controller_kwargs),
            self._freeze_mapping(cfg.augdyn_ode_stepsize_controller_kwargs),
            cfg.ode_dt0,
            cfg.augdyn_ode_dt0,
            cfg.ode_max_steps,
            cfg.augdyn_ode_max_steps,
            cfg.solver_type,
            cfg.use_adjoint_seminorm,
            cfg.use_order_partitioned_norm,
            tuple(cfg.order_atols) if cfg.order_atols is not None else None,
            tuple(cfg.order_rtols) if cfg.order_rtols is not None else None,
            cfg.enable_ivp_tol_cascade,
            cfg.inter_order_relaxation_factor,
            self._freeze_mapping(getattr(cfg, "testing_kwargs", None)),
        )

    def _ensure_stepsize_controllers_fresh(self) -> None:
        """Re-resolve stepsize controllers and invalidate closures if `ivp_solver_config` mutated."""
        if getattr(self, "_resolved_ivp_snapshot_", None) != self._ivp_snapshot():
            self._resolve_stepsize_controllers()
            self._invalidate_ivp_closures()

    def _set_ivp_solver_config(self, val: Union[IVPSolverConfig, Dict[str, Any]]) -> None:
        if isinstance(val, dict):
            val = IVPSolverConfig(**deepcopy(val))
        elif not isinstance(val, IVPSolverConfig):
            raise TypeError(f"ivp_solver_config must be IVPSolverConfig or dict, got {type(val)}")
        self._ivp_solver_config = val
        self._resolve_stepsize_controllers()
        self._invalidate_ivp_closures()
        self._refresh_mlflow_spec_if_initialized()

    def _set_ivp_field(self, attr: str, value: Any) -> None:
        setattr(self._ivp_solver_config, attr, value)
        self._ensure_stepsize_controllers_fresh()

    @property
    def outer_optimizer_config(self) -> OuterOptimizerConfig:
        """Primary outer population optimizer configuration."""
        return self._outer_optimizer_config

    @outer_optimizer_config.setter
    def outer_optimizer_config(self, val: OuterOptimizerConfig) -> None:
        self._set_outer_optimizer_config(val)

    @property
    def optimizer_tol_config(self) -> OuterOptimizerConfig:
        """Alias for outer_optimizer_config for backwards compatibility."""
        return self._outer_optimizer_config

    @optimizer_tol_config.setter
    def optimizer_tol_config(self, val: OuterOptimizerConfig) -> None:
        self._set_outer_optimizer_config(val)

    @property
    def tolerance_config(self) -> OuterOptimizerConfig:
        """Alias for outer_optimizer_config for backwards compatibility."""
        return self._outer_optimizer_config

    @tolerance_config.setter
    def tolerance_config(self, val: OuterOptimizerConfig) -> None:
        self._set_outer_optimizer_config(val)

    @property
    def optimizer_config(self) -> OuterOptimizerConfig:
        """Alias for outer_optimizer_config for backwards compatibility."""
        return self._outer_optimizer_config

    @optimizer_config.setter
    def optimizer_config(self, val: OuterOptimizerConfig) -> None:
        self._set_outer_optimizer_config(val)

    @property
    def inner_optimizer_config(self) -> InnerOptimizerConfig:
        """Primary inner MAP optimizer configuration."""
        return self._inner_optimizer_config

    @inner_optimizer_config.setter
    def inner_optimizer_config(self, val: Union[InnerOptimizerConfig, Dict[str, Any]]) -> None:
        if isinstance(val, dict):
            val = InnerOptimizerConfig(**deepcopy(val))
        elif not isinstance(val, InnerOptimizerConfig):
            raise TypeError(f"inner_optimizer_config must be InnerOptimizerConfig or dict, got {type(val)}")
        self._inner_optimizer_config = val
        self._refresh_mlflow_spec_if_initialized()

    @property
    def ivp_solver_config(self) -> IVPSolverConfig:
        """Primary Diffrax IVP solver configuration."""
        return self._ivp_solver_config

    @ivp_solver_config.setter
    def ivp_solver_config(self, val: IVPSolverConfig) -> None:
        self._set_ivp_solver_config(val)

    @property
    def ode_solver_config(self) -> IVPSolverConfig:
        """Alias for ivp_solver_config for backwards compatibility."""
        return self._ivp_solver_config

    @ode_solver_config.setter
    def ode_solver_config(self, val: IVPSolverConfig) -> None:
        self._set_ivp_solver_config(val)

    @property
    def outer_optimizer(self) -> str:
        """Canonical outer population optimizer identifier."""
        return self._outer_optimizer_config.method

    @outer_optimizer.setter
    def outer_optimizer(self, val: str) -> None:
        self._outer_optimizer_config.method = val

    @property
    def minimize_method(self) -> str:
        """Normalized outer solver method name."""
        return self._outer_optimizer_config.minimize_method

    @minimize_method.setter
    def minimize_method(self, val: str) -> None:
        self._outer_optimizer_config.method = val

    @property
    def optimizer_outer_gtol(self) -> float:
        """Gradient convergence tolerance for the outer optimizer."""
        return float(self._outer_optimizer_config.gtol)

    @optimizer_outer_gtol.setter
    def optimizer_outer_gtol(self, val: float) -> None:
        self._outer_optimizer_config.gtol = float(val)

    @property
    def optimizer_outer_xtol(self) -> float:
        """Parameter step tolerance for the outer optimizer."""
        return float(self._outer_optimizer_config.xtol)

    @optimizer_outer_xtol.setter
    def optimizer_outer_xtol(self, val: float) -> None:
        self._outer_optimizer_config.xtol = float(val)

    @property
    def initial_tr_radius(self) -> float:
        """Initial trust-region radius for outer trust-region optimization."""
        return float(self._outer_optimizer_config.initial_tr_radius)

    @initial_tr_radius.setter
    def initial_tr_radius(self, val: float) -> None:
        self._outer_optimizer_config.initial_tr_radius = float(val)

    @property
    def scipy_maxiter(self) -> int:
        """Maximum iteration limit for SciPy outer optimization."""
        return int(self._outer_optimizer_config.maxiter)

    @scipy_maxiter.setter
    def scipy_maxiter(self, val: int) -> None:
        self._outer_optimizer_config.maxiter = int(val)

    @property
    def scipy_tol(self) -> Optional[float]:
        """Legacy unified SciPy tolerance backed by OuterOptimizerConfig."""
        return self._outer_optimizer_config.scipy_tol

    @scipy_tol.setter
    def scipy_tol(self, val: Optional[float]) -> None:
        self._outer_optimizer_config.scipy_tol = val

    @property
    def tol_mode(self) -> str:
        """Passive legacy tolerance mode label stored on OuterOptimizerConfig."""
        return self._outer_optimizer_config.tol_mode

    @tol_mode.setter
    def tol_mode(self, val: str) -> None:
        self._outer_optimizer_config.tol_mode = val

    @property
    def base_tol(self) -> Optional[float]:
        """Passive legacy base tolerance field stored on OuterOptimizerConfig."""
        return self._outer_optimizer_config.base_tol

    @base_tol.setter
    def base_tol(self, val: Optional[float]) -> None:
        self._outer_optimizer_config.base_tol = val

    @property
    def tol_cascade_factors(self) -> Optional[Union[float, Dict[str, float]]]:
        """Passive legacy cascade factor field stored on OuterOptimizerConfig."""
        return self._outer_optimizer_config.tol_cascade_factors

    @tol_cascade_factors.setter
    def tol_cascade_factors(self, val: Optional[Union[float, Dict[str, float]]]) -> None:
        self._outer_optimizer_config.tol_cascade_factors = val

    @property
    def scipy_options(self) -> Dict[str, Any]:
        """Live SciPy options dictionary backed by OuterOptimizerConfig and user overrides."""
        opts = self._outer_optimizer_config.to_scipy_options(self.minimize_method)
        opts.update(self._scipy_options_override)
        return _LiveConfigOptionsDict(opts, self._scipy_options_override)

    @scipy_options.setter
    def scipy_options(self, val: Optional[Dict[str, Any]]) -> None:
        self._scipy_options_override = dict(val) if val is not None else {}

    @property
    def optimistix_options(self) -> Dict[str, Any]:
        """Live Optimistix options dictionary backed by OuterOptimizerConfig and user overrides."""
        opts = self._outer_optimizer_config.to_optimistix_options()
        opts.update(self._optimistix_options_override)
        return _LiveConfigOptionsDict(opts, self._optimistix_options_override)

    @optimistix_options.setter
    def optimistix_options(self, val: Optional[Dict[str, Any]]) -> None:
        self._optimistix_options_override = dict(val) if val is not None else {}

    @property
    def ode_solver(self) -> Any:
        """Resolved Diffrax solver instance for 0th-order ODE integration."""
        return self._resolve_diffrax_solver(self._ivp_solver_config.ode_solver)

    @ode_solver.setter
    def ode_solver(self, val: Any) -> None:
        self._set_ivp_field("ode_solver", val)

    @property
    def augdyn_ode_solver(self) -> Any:
        """Resolved Diffrax solver instance for augmented dynamics integration."""
        return self._resolve_diffrax_solver(self._ivp_solver_config.augdyn_ode_solver)

    @augdyn_ode_solver.setter
    def augdyn_ode_solver(self, val: Any) -> None:
        self._set_ivp_field("augdyn_ode_solver", val)

    @property
    def ode_dt0(self) -> Optional[float]:
        """Initial step size for 0th-order IVP integration."""
        return self._ivp_solver_config.ode_dt0

    @ode_dt0.setter
    def ode_dt0(self, val: Optional[float]) -> None:
        self._set_ivp_field("ode_dt0", val)

    @property
    def augdyn_ode_dt0(self) -> Optional[float]:
        """Initial step size for augmented dynamics IVP integration."""
        return self._ivp_solver_config.augdyn_ode_dt0

    @augdyn_ode_dt0.setter
    def augdyn_ode_dt0(self, val: Optional[float]) -> None:
        self._set_ivp_field("augdyn_ode_dt0", val)

    @property
    def ode_max_steps(self) -> int:
        """Maximum step limit for 0th-order IVP integration."""
        return int(self._ivp_solver_config.ode_max_steps)

    @ode_max_steps.setter
    def ode_max_steps(self, val: int) -> None:
        self._set_ivp_field("ode_max_steps", int(val))

    @property
    def augdyn_ode_max_steps(self) -> int:
        """Maximum step limit for augmented dynamics IVP integration."""
        return int(self._ivp_solver_config.augdyn_ode_max_steps)

    @augdyn_ode_max_steps.setter
    def augdyn_ode_max_steps(self, val: int) -> None:
        self._set_ivp_field("augdyn_ode_max_steps", int(val))

    @property
    def ode_stepsize_controller_kwargs(self) -> Optional[Dict[str, Any]]:
        """Keyword arguments for the 0th-order Diffrax stepsize controller."""
        return self._ivp_solver_config.ode_stepsize_controller_kwargs

    @ode_stepsize_controller_kwargs.setter
    def ode_stepsize_controller_kwargs(self, val: Optional[Dict[str, Any]]) -> None:
        self._set_ivp_field("ode_stepsize_controller_kwargs", val)

    @property
    def augdyn_ode_stepsize_controller_kwargs(self) -> Optional[Dict[str, Any]]:
        """Keyword arguments for the augmented dynamics Diffrax stepsize controller."""
        return self._ivp_solver_config.augdyn_ode_stepsize_controller_kwargs

    @augdyn_ode_stepsize_controller_kwargs.setter
    def augdyn_ode_stepsize_controller_kwargs(self, val: Optional[Dict[str, Any]]) -> None:
        self._set_ivp_field("augdyn_ode_stepsize_controller_kwargs", val)

    @property
    def ode_solver_atol(self) -> float:
        """Absolute error tolerance for the 0th-order IVP solver."""
        return float(self._ivp_solver_config.atol)

    @ode_solver_atol.setter
    def ode_solver_atol(self, val: float) -> None:
        self._set_ivp_field("atol", float(val))

    @property
    def ode_solver_rtol(self) -> float:
        """Relative error tolerance for the 0th-order IVP solver."""
        return float(self._ivp_solver_config.rtol)

    @ode_solver_rtol.setter
    def ode_solver_rtol(self, val: float) -> None:
        self._set_ivp_field("rtol", float(val))

    @property
    def augdyn_ode_solver_atol(self) -> float:
        """Absolute error tolerance for sensitivity IVP integration."""
        val = self._ivp_solver_config.atol_sens
        return float(val if val is not None else self._ivp_solver_config.atol)

    @augdyn_ode_solver_atol.setter
    def augdyn_ode_solver_atol(self, val: Optional[float]) -> None:
        self._set_ivp_field("atol_sens", None if val is None else float(val))

    @property
    def augdyn_ode_solver_rtol(self) -> float:
        """Relative error tolerance for sensitivity IVP integration."""
        val = self._ivp_solver_config.rtol_sens
        return float(val if val is not None else self._ivp_solver_config.rtol)

    @augdyn_ode_solver_rtol.setter
    def augdyn_ode_solver_rtol(self, val: Optional[float]) -> None:
        self._set_ivp_field("rtol_sens", None if val is None else float(val))

    @property
    def optimizer_inner_gtol(self) -> float:
        """Gradient convergence tolerance for the inner MAP optimizer."""
        return float(self._inner_optimizer_config.gtol)

    @optimizer_inner_gtol.setter
    def optimizer_inner_gtol(self, val: float) -> None:
        self._inner_optimizer_config.gtol = float(val)

    @property
    def inner_optimizer_gtol(self) -> float:
        """Gradient convergence tolerance for the inner MAP optimizer."""
        return float(self._inner_optimizer_config.gtol)

    @inner_optimizer_gtol.setter
    def inner_optimizer_gtol(self, val: float) -> None:
        self._inner_optimizer_config.gtol = float(val)

    @property
    def inner_optimizer_maxiter(self) -> int:
        """Maximum iteration limit for the inner MAP optimizer."""
        return int(self._inner_optimizer_config.maxiter)

    @inner_optimizer_maxiter.setter
    def inner_optimizer_maxiter(self, val: int) -> None:
        self._inner_optimizer_config.maxiter = int(val)

    @property
    def occ_col(self) -> Optional[str]:
        """Alias for occasion_col for backwards compatibility."""
        return self.occasion_col

    @occ_col.setter
    def occ_col(self, val: Optional[str]):
        self.occasion_col = val

    @property
    def within_subj_dose_occ_col(self) -> Optional[str]:
        """Alias for occasion_col for backwards compatibility."""
        return self.occasion_col

    @within_subj_dose_occ_col.setter
    def within_subj_dose_occ_col(self, val: Optional[str]):
        self.occasion_col = val

    @property
    def subject_id_col(self) -> str:
        """Alias for groupby_col for backwards compatibility."""
        return self.groupby_col

    @subject_id_col.setter
    def subject_id_col(self, val: str):
        self.groupby_col = val

    @property
    def fit_result_summary_(self) -> Optional[pd.DataFrame]:
        """Parameter summary DataFrame stored on fit_result_."""
        return self.fit_result_.param_summary if self.fit_result_ is not None else None

    @fit_result_summary_.setter
    def fit_result_summary_(self, val: Optional[pd.DataFrame]):
        if self.fit_result_ is not None:
            self.fit_result_.param_summary = val

    @property
    def fit_result_ci_(self) -> Optional[Dict[str, Any]]:
        """Confidence interval and standard error dictionary stored on fit_result_."""
        return self.fit_result_.ci if self.fit_result_ is not None else None

    @fit_result_ci_.setter
    def fit_result_ci_(self, val: Optional[Dict[str, Any]]):
        if self.fit_result_ is not None:
            self.fit_result_.ci = val

    @property
    def fit_result_predict_input_params_(self) -> Optional[Dict[str, Any]]:
        """Unpacked parameters dictionary stored on fit_result_."""
        return self.fit_result_.unpacked_params if self.fit_result_ is not None else None

    @fit_result_predict_input_params_.setter
    def fit_result_predict_input_params_(self, val: Optional[Dict[str, Any]]):
        if self.fit_result_ is not None:
            self.fit_result_.unpacked_params = val

    @property
    def fit_result_subject_ode_params_(self) -> Optional[Dict[str, pd.DataFrame]]:
        """Dictionary of subject ODE parameters for population ('no_me') and individual ('with_me') predictions."""
        if (
            self.fit_result_ is not None
            and getattr(self.fit_result_, "subject_ode_params_PRED", None) is not None
        ):
            return {
                "no_me": self.fit_result_.subject_ode_params_PRED,
                "with_me": self.fit_result_.subject_ode_params_IPRED,
            }
        return None

    @fit_result_subject_ode_params_.setter
    def fit_result_subject_ode_params_(self, val: Optional[Dict[str, pd.DataFrame]]):
        if self.fit_result_ is not None and isinstance(val, dict):
            if "no_me" in val:
                self.fit_result_.subject_ode_params_PRED = val["no_me"]
            if "with_me" in val:
                self.fit_result_.subject_ode_params_IPRED = val["with_me"]

    @property
    def n_lower_omega_lower_chol(self) -> int:
        """Total number of elements in the lower Cholesky factor of Omega."""
        return len(self.omega_lower_chol_idx) if hasattr(self, "omega_lower_chol_idx") else 0

    def _validate_parameterization(self):
        """Validate that all dimensional configurations align with the number of ODEs."""
        errors = []
        if self.model_error_sigma is not None and len(self.model_error_sigma) != self._n_ode:
            errors.append(
                f"`model_error_sigma` length ({len(self.model_error_sigma)}) does not match "
                f"the number of ODEs ({self._n_ode})."
            )
        if self.model_error_sigma_prop is not None and len(self.model_error_sigma_prop) != self._n_ode:
            errors.append(
                f"`model_error_sigma_prop` length ({len(self.model_error_sigma_prop)}) does not match "
                f"the number of ODEs ({self._n_ode})."
            )
        if len(self.dep_var_cols) != self._n_ode:
            errors.append(
                f"`dep_var_cols` length ({len(self.dep_var_cols)}) does not match "
                f"the number of ODEs ({self._n_ode})."
            )
        if len(self.dep_var_cols_src) != self._n_ode:
            errors.append(
                f"`dep_var_cols_src` length ({len(self.dep_var_cols_src)}) does not match "
                f"the number of ODEs ({self._n_ode})."
            )
        if len(self.ode_t0_cols) != self._n_ode:
            errors.append(
                f"`ode_t0_cols` length ({len(self.ode_t0_cols)}) does not match "
                f"the number of ODEs ({self._n_ode})."
            )
        if errors:
            raise ValueError(
                f"Parameterization validation failed for {self._n_ode}-ODE CompartmentalModel:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def _initialize_tols(self) -> None:
        """Validate the IVP/inner coupling floor and clamp outer gtol above ODE noise."""
        check_coupling_floor(self._ivp_solver_config.atol, self._inner_optimizer_config)
        self._outer_optimizer_config.gtol = compute_effective_gradient_floor(
            self._ivp_solver_config,
            self._inner_optimizer_config,
            self._outer_optimizer_config.gtol,
        )

    def _resolve_stepsize_controllers(self) -> None:
        """Instantiate 0th-order and derivative-order-specific Diffrax stepsize controllers from IVPSolverConfig."""
        ctrl_kwargs = (
            deepcopy(self.ode_stepsize_controller_kwargs)
            if self.ode_stepsize_controller_kwargs
            else {}
        )
        aug_ctrl_kwargs = (
            deepcopy(self.augdyn_ode_stepsize_controller_kwargs)
            if self.augdyn_ode_stepsize_controller_kwargs
            else {}
        )
        base_aug_atol = (
            self.augdyn_ode_solver_atol
            if getattr(self.ivp_solver_config, "atol_sens", None) is None
            else self.ode_solver_atol
        )
        base_aug_rtol = (
            self.augdyn_ode_solver_rtol
            if getattr(self.ivp_solver_config, "rtol_sens", None) is None
            else self.ode_solver_rtol
        )

        self.ode_stepsize_controller = self.ivp_solver_config.build_stepsize_controller(
            order=0,
            override_controller=self.ivp_solver_config.ode_stepsize_controller,
            controller_kwargs=ctrl_kwargs,
            base_atol=self.ode_solver_atol,
            base_rtol=self.ode_solver_rtol,
        )
        aug_override = self.ivp_solver_config.augdyn_ode_stepsize_controller
        self.augdyn_ode_stepsize_controller = self.ivp_solver_config.build_stepsize_controller(
            order=1,
            override_controller=aug_override,
            controller_kwargs=aug_ctrl_kwargs,
            base_atol=base_aug_atol,
            base_rtol=base_aug_rtol,
        )
        self.augdyn_local_ode_stepsize_controller = self.ivp_solver_config.build_stepsize_controller(
            order=1,
            leaf_orders=(0, 1, 1),
            override_controller=aug_override,
            controller_kwargs=aug_ctrl_kwargs,
            base_atol=base_aug_atol,
            base_rtol=base_aug_rtol,
        )
        self.augdyn_2ndorder_ode_stepsize_controller = self.ivp_solver_config.build_stepsize_controller(
            order=2,
            override_controller=aug_override,
            controller_kwargs=aug_ctrl_kwargs,
            base_atol=base_aug_atol,
            base_rtol=base_aug_rtol,
        )
        self.augdyn_3rdorder_ode_stepsize_controller = self.ivp_solver_config.build_stepsize_controller(
            order=3,
            override_controller=aug_override,
            controller_kwargs=aug_ctrl_kwargs,
            base_atol=base_aug_atol,
            base_rtol=base_aug_rtol,
        )
        self._resolved_ivp_snapshot_ = self._ivp_snapshot()

    @staticmethod
    def _compute_aug_state_dims(n_y: int, p_dim: int, max_order: int) -> Tuple[int, ...]:
        """Return cumulative augmented ODE state dimensions `(N_0, ..., N_{max_order})`."""
        dims: List[int] = []
        cum_sens = 0
        for order in range(max_order + 1):
            if order == 0:
                cum_sens += 1
            elif p_dim > 0:
                cum_sens += math.comb(p_dim + order - 1, order)
            dims.append(int(n_y * cum_sens))
        return tuple(dims)

    @property
    def compositional_fd_eps(self) -> float:
        """Central-FD step used by anchored_fd and hybrid Hessian defaults (coupled to IVP tolerances unless set explicitly)."""
        user_eps = getattr(self, "_user_compositional_fd_eps", None)
        if user_eps is not None:
            return float(user_eps)
        return resolve_safe_fd_eps(self._ivp_solver_config, include_inner=False)

    @compositional_fd_eps.setter
    def compositional_fd_eps(self, value: Optional[float]) -> None:
        self._user_compositional_fd_eps = float(value) if value is not None else None

    def _resolve_default_fd_eps(
        self,
        *,
        hessian_source: str = "analytic",
        observed_inner_grad_norm: Optional[float] = None,
        anchored_hybrid: bool = False,
    ) -> float:
        """Return the tolerance-coupled default FD step for estimation or Stage 3/4 inference."""
        if hessian_source == "fd_exactJ":
            obs_grad = observed_inner_grad_norm
            if obs_grad is None:
                cached_bundle = getattr(getattr(self, "fit_result_", None), "outer_hessian_bundle", None)
                obs_grad = (
                    cached_bundle.get("max_inner_grad_inf_norm")
                    if isinstance(cached_bundle, dict)
                    else None
                )
            return resolve_safe_fd_eps(
                self._ivp_solver_config,
                inner_config=getattr(self, "_inner_optimizer_config", None),
                observed_inner_grad_norm=obs_grad,
                include_inner=True,
            )
        if anchored_hybrid:
            return resolve_safe_fd_eps(
                self._ivp_solver_config,
                include_inner=False,
                anchored_hybrid=True,
            )
        return float(self.compositional_fd_eps)

    def _emit_sensitivity_warning_once(self, warning_key: Tuple[Any, ...], message: str) -> None:
        """Emit a `UserWarning` at most once per model configuration key."""
        seen = getattr(self, "_emitted_sensitivity_warnings_", None)
        if seen is None:
            seen = set()
            self._emitted_sensitivity_warnings_ = seen
        if warning_key not in seen:
            seen.add(warning_key)
            warnings.warn(message, UserWarning, stacklevel=3)

    def _resolve_sensitivity_order_spec(
        self,
        hessian_source: Optional[Literal["analytic", "fd_exactJ", "bfgs", "fisher_information", "none"]] = None,
        hessian_method: Optional[Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"]] = None,
        use_gn_ift_in_hessian: Optional[bool] = None,
        include_ci_spec: bool = True,
        emit_warnings: bool = True,
        context: Literal["init", "fit", "outer_hessian", "asymptotic_ci", "post_fit"] = "init",
        ci_fd_eps: Optional[float] = None,
        dispatch_policy: Literal["legacy", "solver_aware"] = "legacy",
        expected_evals: int = 1,
        anchored_step_law: bool = False,
    ) -> SensitivityOrderSpec:
        """Compose, validate, and store `self.sensitivity_order_spec_` for estimation and inference.

        Centralizes required tensor derivative orders, highest compiled variational ODE orders,
        decoupled optimization vs. post-fit jet evaluation modes, and proactive state-explosion
        or objective-surrogate warnings in a single inspectable specification.
        """
        valid_sources = {"analytic", "fd_exactJ", "bfgs", "fisher_information", "none"}
        if hessian_source is not None and hessian_source not in valid_sources:
            raise ValueError(
                f"Invalid hessian_source: '{hessian_source}'. Must be one of {sorted(valid_sources)}."
            )
        valid_methods = {"auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"}
        if hessian_method is not None and hessian_method not in valid_methods:
            raise ValueError(
                f"Invalid hessian_method: '{hessian_method}'. Must be one of {sorted(valid_methods)}."
            )

        loss_kw = getattr(self, "loss_static_kwargs_", None)
        n_ode = int(getattr(self, "_n_ode", len(getattr(self, "ode_t0_cols", [])) or 1))

        # 1. Per-ODE physical state (n_y) and structural parameter (n_p) counts
        n_y_list: List[int] = []
        n_p_list: List[int] = []
        ode_t0_vals_kw = loss_kw.get("ode_t0_vals") if isinstance(loss_kw, dict) else None
        ode_map = (
            (loss_kw.get("ode_coeffs_idx_map") if isinstance(loss_kw, dict) else None)
            or getattr(self, "ode_coeffs_idx_map_", None)
            or getattr(self, "pop_coeff_unpack_map_", None)
        )
        for m in range(n_ode):
            if ode_t0_vals_kw is not None and m < len(ode_t0_vals_kw):
                n_y_m = int(ode_t0_vals_kw[m].shape[-1])
            elif hasattr(self, "ode_t0_cols") and m < len(self.ode_t0_cols):
                n_y_m = len(self.ode_t0_cols[m])
            else:
                n_y_m = 0

            if isinstance(ode_map, (list, tuple)) and m < len(ode_map) and isinstance(ode_map[m], dict):
                n_p_m = len(ode_map[m])
            elif isinstance(ode_map, dict):
                n_p_m = len(ode_map)
            elif hasattr(self, "pop_coeffs_"):
                n_p_m = len(self.pop_coeffs_.columns)
            else:
                n_p_m = 0

            n_y_list.append(n_y_m)
            n_p_list.append(n_p_m)

        is_multi_occ = bool(
            getattr(self, "is_multi_occ", False)
            or (getattr(self, "occasion_col", None) is not None and getattr(self, "n_occ", 1) > 1)
        )
        pop_iov = (
            loss_kw.get("pop_coeff_w_iov_bi_idx")
            if isinstance(loss_kw, dict) and loss_kw.get("pop_coeff_w_iov_bi_idx") is not None
            else getattr(self, "pop_coeffs_w_iov_bi_idx_", None)
        )
        has_iov = bool(pop_iov is not None and len(pop_iov) > 0)
        has_occ_covs = bool(getattr(self, "_has_occasion_varying_covariates_", False))
        is_comp_iov = bool(is_multi_occ and (has_iov or has_occ_covs))

        # 2. Optimization specification (fit2)
        if getattr(self, "true_laplace", False):
            objective_type: Literal["safe_focei", "exact_focei", "true_laplace"] = "true_laplace"
            req_order_opt = 3
        elif getattr(self, "exact_focei", False) or getattr(getattr(self, "jax_loss", None), "is_exact", False):
            objective_type = "exact_focei"
            req_order_opt = 2
        else:
            objective_type = "safe_focei"
            req_order_opt = 1

        requested_jet: Literal["analytic", "anchored_fd"] = getattr(self, "compositional_jet_mode", "analytic")
        if objective_type == "safe_focei":
            eff_jet_opt: Literal["analytic", "anchored_fd"] = "analytic"
            comp_order_opt = 1
        elif objective_type == "exact_focei":
            if requested_jet == "anchored_fd":
                eff_jet_opt = "anchored_fd"
                comp_order_opt = 1
            else:
                eff_jet_opt = "analytic"
                comp_order_opt = 2
        else:  # true_laplace
            if requested_jet == "anchored_fd":
                eff_jet_opt = "anchored_fd"
                comp_order_opt = 2
            else:
                eff_jet_opt = "analytic"
                comp_order_opt = 3

        p_dims = tuple((n_y + n_p) if is_comp_iov else n_p for n_y, n_p in zip(n_y_list, n_p_list))
        max_dim_order_opt = max(req_order_opt, comp_order_opt)
        aug_state_dims_opt = tuple(
            self._compute_aug_state_dims(n_y, p_dim, max_dim_order_opt)
            for n_y, p_dim in zip(n_y_list, p_dims)
        )
        max_n3_dim_opt = max((dims[3] for dims in aug_state_dims_opt if len(dims) > 3), default=0)

        opt_spec = OptimizationSensitivitySpec(
            objective_type=objective_type,
            required_tensor_order=req_order_opt,
            requested_jet_eval_mode=requested_jet,
            jet_eval_mode=eff_jet_opt,
            compiled_ode_order=comp_order_opt,
            is_multi_occ=is_multi_occ,
            has_iov=has_iov,
            has_occasion_varying_covariates=has_occ_covs,
            is_compositional_iov=is_comp_iov,
            p_dims=p_dims,
            aug_state_dims=aug_state_dims_opt,
            max_n3_dim=max_n3_dim_opt,
        )

        # 3. Post-fit CI / Outer Hessian specification
        ci_spec: Optional[CISensitivitySpec] = None
        if include_ci_spec:
            req_source: Literal["analytic", "fd_exactJ", "bfgs", "fisher_information", "none"] = (
                hessian_source if hessian_source is not None else "analytic"
            )
            req_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = (
                hessian_method if hessian_method is not None else "auto"
            )
            gn_ift = bool(use_gn_ift_in_hessian) if use_gn_ift_in_hessian is not None else False

            resolved_method: Optional[Literal["analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"]] = None
            if req_source == "analytic":
                active_aug_solver = getattr(self, "augdyn_ode_solver", None)
                if isinstance(loss_kw, dict) and loss_kw.get("ode_t0_vals"):
                    resolved_method_str, _ = resolve_outer_hessian_method(
                        hessian_method=req_method,
                        loss_static_kwargs=loss_kw,
                        dispatch_policy=dispatch_policy,
                        expected_evals=expected_evals,
                        ode_solver=active_aug_solver,
                    )
                    resolved_method = resolved_method_str  # type: ignore[assignment]
                else:
                    max_n_tilde_p = max((n_y + n_p for n_y, n_p in zip(n_y_list, n_p_list)), default=0)
                    n_iiv = len(getattr(self, "subject_level_intercept_sds", pd.DataFrame()).columns)
                    n_occ = int(getattr(self, "n_occ", 1) if getattr(self, "occasion_col", None) is not None else 1)
                    n_iov = len(pop_iov) if pop_iov is not None else 0
                    n_b = n_iiv + (n_occ * n_iov if (is_multi_occ and has_iov) else 0)
                    n_phi = n_b + (n_occ * max_n_tilde_p if has_occ_covs else max_n_tilde_p)
                    if req_method == "auto":
                        if dispatch_policy == "solver_aware" and active_aug_solver is not None:
                            synth_kw = {
                                "ode_t0_vals": [np.zeros((1, max(n_y, 0))) for n_y in n_y_list],
                                "ode_coeffs_idx_map": [{str(j): j for j in range(max(n_p, 0))} for n_p in n_p_list],
                                "pop_coeff_w_iov_bi_idx": pop_iov if has_iov else [],
                                "subject_coeff_w_fe_unsafe": np.zeros((1, 1, 1, 1)) if has_occ_covs else None,
                                "n_random_effects": n_b,
                                "n_occ": n_occ,
                            }
                            resolved_method_str, _ = resolve_outer_hessian_method(
                                hessian_method="auto",
                                loss_static_kwargs=synth_kw,
                                dispatch_policy="solver_aware",
                                expected_evals=expected_evals,
                                ode_solver=active_aug_solver,
                            )
                            resolved_method = resolved_method_str  # type: ignore[assignment]
                        else:
                            resolved_method = (
                                "analytic_3rd"
                                if (max_n_tilde_p <= 8 and (not is_comp_iov or n_phi <= 20))
                                else ("hybrid_ode_fd" if is_comp_iov else "hybrid_tangent_fd")
                            )
                    else:
                        resolved_method = req_method

                if resolved_method == "analytic_3rd":
                    req_order_ci = 3
                    comp_order_ci = 3
                    ci_jet_mode: Literal["analytic", "anchored_fd"] = "analytic"
                elif resolved_method == "hybrid_ode_fd":
                    req_order_ci = 3
                    comp_order_ci = 2
                    ci_jet_mode = "anchored_fd" if is_comp_iov else "analytic"
                else:  # hybrid_tangent_fd
                    req_order_ci = 2
                    comp_order_ci = 2
                    ci_jet_mode = "analytic"
                target_obj: Literal[
                    "exact_focei",
                    "safe_focei_gn_ift",
                    "true_laplace",
                    "empirical_bfgs",
                    "empirical_fisher",
                    "none",
                ] = "safe_focei_gn_ift" if gn_ift else "exact_focei"
            elif req_source == "fd_exactJ":
                req_order_ci = req_order_opt
                comp_order_ci = comp_order_opt
                ci_jet_mode = eff_jet_opt
                target_obj = objective_type
            else:
                req_order_ci = 1
                comp_order_ci = 1
                ci_jet_mode = "analytic"
                target_obj = (
                    "empirical_bfgs"
                    if req_source == "bfgs"
                    else ("empirical_fisher" if req_source == "fisher_information" else "none")
                )

            max_dim_order_ci = max(req_order_ci, comp_order_ci)
            aug_state_dims_ci = tuple(
                self._compute_aug_state_dims(n_y, p_dim, max_dim_order_ci)
                for n_y, p_dim in zip(n_y_list, p_dims)
            )
            max_n3_dim_ci = max((dims[3] for dims in aug_state_dims_ci if len(dims) > 3), default=0)

            ci_spec = CISensitivitySpec(
                hessian_source=req_source,
                requested_hessian_method=req_method,
                resolved_hessian_method=resolved_method,
                target_hessian_objective=target_obj,
                required_tensor_order_ci=req_order_ci,
                compiled_ode_order_ci=comp_order_ci,
                ci_solver_jet_mode=ci_jet_mode,
                use_gn_ift_in_hessian=gn_ift,
                aug_state_dims_ci=aug_state_dims_ci,
                max_n3_dim_ci=max_n3_dim_ci,
            )

        # Determine highest ODE order needed cleanly across active context
        if context == "fit" or ci_spec is None:
            max_compiled_order = comp_order_opt
        else:
            max_compiled_order = max(comp_order_opt, ci_spec.compiled_ode_order_ci)

        # 4. Informative validations & warnings
        warnings_list: List[str] = []

        if requested_jet == "anchored_fd" and objective_type == "safe_focei":
            code = "anchored_fd_inactive_safe_focei"
            warnings_list.append(code)
            if emit_warnings:
                self._emit_sensitivity_warning_once(
                    (code,),
                    "compositional_jet_mode='anchored_fd' has no effect when exact_focei=False and "
                    "true_laplace=False (Safe FOCE-I only uses 1st-order sensitivities).",
                )

        if comp_order_opt == 3 and max_n3_dim_opt > 250:
            code = "large_n3_state_dim_opt"
            warnings_list.append(code)
            if emit_warnings:
                self._emit_sensitivity_warning_once(
                    (code, max_n3_dim_opt),
                    f"3rd-order analytic ODE compilation has large augmented state dimension N_3={max_n3_dim_opt} (> 250). "
                    f"Consider compositional_jet_mode='anchored_fd' to reduce compilation overhead.",
                )

        if context == "fit" and eff_jet_opt == "anchored_fd":
            fd_diag = check_fd_ode_tolerance_coupling(
                self._ivp_solver_config,
                fd_eps=float(getattr(self, "compositional_fd_eps", 1e-5)),
                fd_order=1,
                emit_warning=False,
            )
            if not fd_diag["is_coupled"]:
                code = "fd_ode_tolerance_coupling_opt"
                warnings_list.append(code)
                if emit_warnings:
                    self._emit_sensitivity_warning_once(
                        (code, fd_diag["fd_eps"], fd_diag["eps_ode"]),
                        f"ODE-to-FD tolerance coupling violation: compositional_fd_eps={fd_diag['fd_eps']:.2e} < "
                        f"(atol + rtol)^(1/3)={fd_diag['min_safe_fd_eps']:.2e}. Adaptive ODE step rejections may "
                        f"amplify estimation FD noise; tighten IVPSolverConfig tolerances or increase fd_eps.",
                    )

        if ci_spec is not None and context in ("outer_hessian", "asymptotic_ci", "post_fit"):
            uses_ci_fd = (
                ci_spec.hessian_source == "fd_exactJ"
                or (
                    ci_spec.hessian_source == "analytic"
                    and ci_spec.resolved_hessian_method in ("hybrid_ode_fd", "hybrid_tangent_fd")
                )
            )
            if uses_ci_fd:
                is_anchored_hybrid = bool(
                    anchored_step_law
                    and ci_spec.hessian_source == "analytic"
                    and ci_spec.resolved_hessian_method in ("hybrid_ode_fd", "hybrid_tangent_fd")
                )
                if ci_fd_eps is not None:
                    eff_ci_fd_eps = float(ci_fd_eps)
                else:
                    eff_ci_fd_eps = self._resolve_default_fd_eps(
                        hessian_source=ci_spec.hessian_source,
                        anchored_hybrid=is_anchored_hybrid,
                    )

                fd_diag_ci = check_fd_ode_tolerance_coupling(
                    self._ivp_solver_config,
                    fd_eps=eff_ci_fd_eps,
                    fd_order=1,
                    emit_warning=False,
                    anchored_hybrid=is_anchored_hybrid,
                )
                if not fd_diag_ci["is_coupled"]:
                    code = "fd_ode_tolerance_coupling_ci"
                    warnings_list.append(code)
                    if emit_warnings:
                        self._emit_sensitivity_warning_once(
                            (code, fd_diag_ci["fd_eps"], fd_diag_ci["eps_ode"], ci_spec.resolved_hessian_method),
                            f"ODE-to-FD tolerance coupling violation for CI ({ci_spec.resolved_hessian_method or ci_spec.hessian_source}): "
                            f"fd_eps={fd_diag_ci['fd_eps']:.2e} < (atol + rtol)^(1/3)={fd_diag_ci['min_safe_fd_eps']:.2e}. "
                            f"Tighten IVPSolverConfig tolerances, increase fd_eps >= {fd_diag_ci['min_safe_fd_eps']:.2e}, "
                            f"or leave fd_eps=None for automatic tolerance-coupled sizing.",
                        )

                if ci_spec.hessian_source == "fd_exactJ":
                    n_re = int(
                        (loss_kw.get("n_random_effects", 0) if isinstance(loss_kw, dict) else 0)
                        or getattr(self, "n_random_effects", 0)
                        or len(getattr(self, "random_effects_", []))
                        or sum(
                            bool(
                                getattr(p, "subject_level_intercept", False)
                                or getattr(p, "subject_level_intercept_sd_prior", None) is not None
                            )
                            + bool(
                                getattr(p, "occasion_level_intercept", False)
                                or getattr(p, "occasion_level_intercept_sd_prior", None) is not None
                            )
                            for p in (getattr(self, "population_coeff", None) or [])
                        )
                    )
                    if n_re > 0:
                        cached_bundle = getattr(getattr(self, "fit_result_", None), "outer_hessian_bundle", None)
                        obs_inner_grad = (
                            cached_bundle.get("max_inner_grad_inf_norm")
                            if isinstance(cached_bundle, dict)
                            else None
                        )
                        inner_diag_ci = check_fd_inner_solver_coupling(
                            self._inner_optimizer_config,
                            fd_eps=eff_ci_fd_eps,
                            observed_inner_grad_norm=obs_inner_grad,
                            emit_warning=False,
                        )
                        if not inner_diag_ci["is_coupled"]:
                            code = "fd_inner_solver_coupling_ci"
                            warnings_list.append(code)
                            if emit_warnings:
                                self._emit_sensitivity_warning_once(
                                    (code, inner_diag_ci["fd_eps"], inner_diag_ci["eps_inner"]),
                                    f"Inner-solver-to-FD coupling violation for CI (fd_exactJ): "
                                    f"fd_eps={inner_diag_ci['fd_eps']:.2e} < 10 * eps_inner={inner_diag_ci['min_safe_fd_eps']:.2e} "
                                    f"(eps_inner={inner_diag_ci['eps_inner']:.2e}). Inner EBE residual jitter may amplify FD Hessian noise; "
                                    f"tighten InnerOptimizerConfig.gtol, increase fd_eps, or prefer hessian_source='analytic'.",
                                )

            if ci_spec.hessian_source == "analytic" and ci_spec.compiled_ode_order_ci == 3 and ci_spec.max_n3_dim_ci > 250:
                code = "large_n3_state_dim_ci"
                warnings_list.append(code)
                if emit_warnings:
                    self._emit_sensitivity_warning_once(
                        (code, ci_spec.max_n3_dim_ci, ci_spec.resolved_hessian_method),
                        f"Post-fit hessian_method='{ci_spec.resolved_hessian_method}' compiles 3rd-order analytic ODEs "
                        f"with N_3={ci_spec.max_n3_dim_ci} (> 250). Consider hessian_method='hybrid_ode_fd' or 'hybrid_tangent_fd'.",
                    )

            if objective_type == "true_laplace" and ci_spec.hessian_source == "analytic":
                code = "true_laplace_analytic_hessian_surrogate"
                warnings_list.append(code)
                if emit_warnings:
                    self._emit_sensitivity_warning_once(
                        (code, ci_spec.resolved_hessian_method, ci_spec.use_gn_ift_in_hessian),
                        "Model was fitted with true_laplace=True, but hessian_source='analytic' evaluates the "
                        f"FOCE-I outer Hessian (target_hessian_objective='{ci_spec.target_hessian_objective}') "
                        "as a surrogate at the True Laplace optimum. Use hessian_source='fd_exactJ' for genuine True Laplace curvature.",
                    )

            if objective_type == "safe_focei" and ci_spec.hessian_source == "analytic" and not ci_spec.use_gn_ift_in_hessian:
                code = "safe_focei_exact_hessian_mismatch"
                warnings_list.append(code)
                if emit_warnings:
                    self._emit_sensitivity_warning_once(
                        (code, ci_spec.resolved_hessian_method),
                        "Model was fitted with Safe FOCE-I (exact_focei=False), while compute_outer_hessian(..., "
                        "use_gn_ift_in_hessian=False) evaluates the Exact FOCE-I Hessian and score. Detached-gradient "
                        "truncation can produce non-zero outer gradients and indefinite R_matrix at convergence; "
                        "spectral flooring cannot repair this mismatch. Consider use_gn_ift_in_hessian=True or exact_focei=True.",
                    )

        if context == "fit" and str(getattr(self, "outer_optimizer", "")).startswith("optimistix"):
            opt_idx_fn = getattr(self, "_get_opt_log_param_indices", None)
            total_opt = int(getattr(self, "n_optimized_coeff", 0) or 0)
            if callable(opt_idx_fn) and total_opt > 0:
                log_indices = opt_idx_fn()
                if 0 < len(log_indices) < total_opt:
                    code = "optimistix_missing_relative_step_callback"
                    warnings_list.append(code)
                    if emit_warnings:
                        self._emit_sensitivity_warning_once(
                            (code, str(getattr(self, "outer_optimizer", ""))),
                            "Using optimistix with mixed log-PK and linear parameters does not attach SciPy "
                            "trust-constr's LogScaleRelativeStepCallback step-scale safeguard.",
                        )

        spec = SensitivityOrderSpec(
            optimization_spec=opt_spec,
            ci_spec=ci_spec,
            max_compiled_ode_order=max_compiled_order,
            warnings_emitted=tuple(warnings_list),
        )
        self.sensitivity_order_spec_ = spec
        if hasattr(self, "mlflow_logging_spec") and getattr(self, "mlflow_logging_spec", None) is not None:
            self.mlflow_logging_spec = build_mlflow_logging_spec(self)
        return spec

    def configure_optimization_phase(
        self,
        phase: Literal[
            "exploratory",
            "standard",
            "asymptotic",
            "verification",
            "hypergradient",
            "ard",
            "meta-learning",
        ] = "standard",
    ) -> "CompartmentalModel":
        r"""Configure coordinated multi-phase optimization and IVP solver tolerances.

        Adjusts both IVP solver tolerances and optimizer tolerances in unison to satisfy
        the cascading coupling floor assertion (atol_ODE <= 0.1 * inner_gtol) and dynamic
        noise floor bounds.

        Parameters
        ----------
        phase : Literal["exploratory", "standard", "asymptotic", "verification", "hypergradient", "ard", "meta-learning"], default "standard"
            Target optimization phase:
            - 'exploratory': 3x-5x faster initial parameter search (atol=1e-4, inner_gtol=2e-3).
            - 'standard': Balanced estimation precision (atol=2.5e-5, inner_gtol=5e-4).
            - 'asymptotic': High precision for asymptotic SEs & outer Hessians (atol=1e-9, rtol=1e-9, inner_gtol=1e-5).
            - 'verification': Near-machine precision offline benchmarking (atol=1e-12, inner_gtol=1e-5).
            - 'hypergradient' (aliases 'ard', 'meta-learning'): Strict stationarity for ARD shrinkage and
              IFT hypergradients (atol=1e-7, inner_gtol=1e-5, outer_gtol=1e-5, xtol=1e-8, ftol=1e-10, maxiter=3000).

        Returns
        -------
        CompartmentalModel
            Self, with reconfigured tolerances and stepsize controllers.
        """
        preset = deepcopy(get_phase_presets(phase))
        self.optimization_phase = str(phase)
        self.ivp_solver_config = preset.ivp_solver_config
        self.outer_optimizer_config = preset.outer_optimizer_config
        self.inner_optimizer_config = preset.inner_optimizer_config

        check_coupling_floor(self.ode_solver_atol, self.inner_optimizer_config)
        self.optimizer_outer_gtol = compute_effective_gradient_floor(
            self.ivp_solver_config,
            self.inner_optimizer_config,
            self.optimizer_outer_gtol,
        )
        if hasattr(self, "pop_coeffs_"):
            self._resolve_sensitivity_order_spec(include_ci_spec=True, emit_warnings=False, context="init")
        elif hasattr(self, "mlflow_logging_spec"):
            self.mlflow_logging_spec = build_mlflow_logging_spec(self)
        return self

    def _get_opt_log_param_indices(self) -> List[int]:
        """Return indices within _opt_params that belong to multiplicative log-scale parameters (P_log)."""
        if not hasattr(self, "_opt_params_combined_params_idx") or self._opt_params_combined_params_idx is None:
            return []
        if not hasattr(self, "fit_result_summary_template") or self.fit_result_summary_template is None:
            return list(range(len(self._opt_params_combined_params_idx)))

        log_indices = []
        for opt_idx, g_idx in enumerate(self._opt_params_combined_params_idx):
            row = self.fit_result_summary_template.iloc[g_idx]
            # Covariate slopes (coeff_dep_var) and signed off-diagonal Cholesky correlation
            # parameters (corr_b_i_*) are unconstrained linear-scale parameters, not P_log.
            is_cov = bool(row.get("coeff_dep_var", False))
            summary_name = str(row.get("fit_result_summary_name", ""))
            is_off_diag_chol = summary_name.startswith("corr_b_i_")
            if not is_cov and not is_off_diag_chol:
                log_indices.append(opt_idx)
        return log_indices

    def _resolve_diffrax_solver(self, solver: Any) -> Any:
        """
        Resolves or instantiates a Diffrax solver, restoring sentinel identity if deepcopied.

        Parameters
        ----------
        solver : Any
            Diffrax solver class or instance.

        Returns
        -------
        Any
            Instantiated Diffrax solver.
        """
        if solver is None:
            return Kvaerno5()
        if isinstance(solver, type):
            return solver()
        # Diffrax root_finder tolerances rely on identity checks (is use_stepsize_tol).
        # If solver was deepcopied, the sentinel object identity is broken; reinstantiating
        # ensures Diffrax's identity check succeeds and tolerances are correctly propagated.
        if hasattr(solver, "root_finder"):
            from diffrax._root_finder import use_stepsize_tol
            rf = solver.root_finder
            atol_broken = str(getattr(rf, "atol", "")) == str(use_stepsize_tol) and rf.atol is not use_stepsize_tol
            rtol_broken = str(getattr(rf, "rtol", "")) == str(use_stepsize_tol) and rf.rtol is not use_stepsize_tol
            if atol_broken or rtol_broken:
                return type(solver)()
        return solver

    def _initalize_mlflow_experiment(self) -> None:
        """Initializes or activates the MLflow experiment corresponding to batch_id."""
        mlflow.set_experiment(experiment_name=str(self.batch_id))

    def _unpack_init_vals(self) -> np.ndarray:
        """
        Unpacks parameter definitions into the structured initial values DataFrame (`init_vals_pd`).

        Returns
        -------
        np.ndarray
            1D array of initial parameter values on their respective optimization scales.
        """
        init_vals = [obj.optimization_init_val for obj in self.population_coeff]
        init_vals_pd = []
        cols = self.init_vals_pd_cols
        subject_intercept_detected = False
        #unpack the information related to each ODE parameter
        for pop_coeff in self.population_coeff:
            if pop_coeff.subject_level_intercept:
                subject_intercept_detected = True
            init_vals_pd.append(
                {
                #the name of the ODE parameter
                cols.model_coeff: pop_coeff.coeff_name,
                #the name of the population component of the parameter's variance
                cols.log_name: pop_coeff.log_name if getattr(pop_coeff, "log_name", None) is not None else pop_coeff.coeff_name + "_pop",
                cols.model_coeff_dep_var: None,
                cols.population_coeff: True,
                cols.model_error: False,
                cols.model_error_additive:False,
                cols.model_error_proportional:False,
                cols.init_val: pop_coeff.optimization_init_val,
                cols.fix_param_value: pop_coeff.fix_param_value,
                cols.allometric: False,
                cols.allometric_norm_value: None,
                cols.subject_level_intercept: pop_coeff.subject_level_intercept,
                cols.subject_level_intercept_name: pop_coeff.subject_level_intercept_sd_name,
                cols.subject_level_intercept_sd_init_val: pop_coeff.subject_level_intercept_sd_init_val,
                cols.fix_subject_level_effect: pop_coeff.fix_subject_level_effect,
                cols.subject_level_intercept_init_vals_column_name: pop_coeff.subject_level_intercept_init_vals_column_name,
                cols.occasion_level_intercept: pop_coeff.occasion_level_intercept,
                cols.occasion_level_intercept_name: pop_coeff.occasion_level_intercept_sd_name,
                cols.occasion_level_intercept_sd_init_val: pop_coeff.occasion_level_intercept_sd_init_val,
                cols.fix_occasion_level_effect: pop_coeff.fix_occasion_level_effect,
                cols.aux_hierarchy_levels: pop_coeff.aux_hierarchy_levels,
                cols.aux_hierarchy_names: pop_coeff.aux_hierarchy_names,
                cols.aux_hierarchy_group_by_cols: pop_coeff.aux_hierarchy_group_by_cols,
                cols.aux_hierarchy_init_vals: pop_coeff.aux_hierarchy_init_vals,
                }
            )
        self.sigma_types = []
        if any([i is not None for i in self.model_error_sigma]):
            self.sigma_types.append('add')
            seen_dep_vars = {}
            sigma_add_unpack_map = {}
            # Unpack additive residual error parameters:
            # In group-stratified models, a separate parameter is unpacked for each stratum level
            # (named f"{coeff_name}_ode{ode_idx}_{lvl}").
            # When multiple ODEs observe the same source DV (`dep_var_cols_src`), the measurement process
            # is shared; subsequent ODEs reuse the first ODE's parameter indices via `seen_dep_vars`
            # without allocating redundant parameters in the optimizer vector.
            for ode_idx, ode_sigma_add in enumerate(self.model_error_sigma):
                suffix = getattr(ode_sigma_add, "error_type_suffix", "_const")
                corresponding_dep_var = self.dep_var_cols_src[ode_idx] if ode_idx < len(self.dep_var_cols_src) else None
                if corresponding_dep_var in seen_dep_vars:
                    update_idx = seen_dep_vars[corresponding_dep_var][0]
                    existing_local_idx = seen_dep_vars[corresponding_dep_var][1]
                    str_to_update = seen_dep_vars[corresponding_dep_var][2]
                    if str_to_update is not None:
                        str_to_update[1] = str_to_update[1] + f"_ode{ode_idx}"
                        _model_coeff_str = "".join(str_to_update)
                        init_vals_pd[update_idx][cols.model_coeff] = _model_coeff_str
                        init_vals_pd[update_idx][cols.log_name] = _model_coeff_str + suffix
                    sigma_add_unpack_map[ode_idx] = {'local':existing_local_idx, "global":update_idx}
                elif ode_sigma_add is not None:
                    group_by = getattr(ode_sigma_add, "group_by", None)
                    if group_by is not None:
                        init_vals_idx = len(init_vals_pd)
                        local_idx = len(seen_dep_vars)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, local_idx, None)
                        sigma_add_unpack_map[ode_idx] = {'local':local_idx, "global":init_vals_idx}
                        levels = getattr(self, "error_group_levels_", {}).get(ode_idx, {}).get("add", None)
                        if levels is None:
                            levels = getattr(ode_sigma_add, "levels", None)
                        if levels is None:
                            if isinstance(ode_sigma_add.optimization_init_val, dict):
                                levels = list(ode_sigma_add.optimization_init_val.keys())
                            else:
                                levels = [None]
                        for lvl in levels:
                            lvl_str = f"_{lvl}" if lvl is not None else ""
                            model_coeff_str = f"{ode_sigma_add.coeff_name}_ode{ode_idx}{lvl_str}"
                            log_name_str = f"{model_coeff_str}{suffix}"

                            if isinstance(ode_sigma_add.optimization_init_val, dict):
                                init_v = float(ode_sigma_add.optimization_init_val.get(lvl, 0.04))
                            else:
                                init_v = float(ode_sigma_add.optimization_init_val)

                            if isinstance(ode_sigma_add.fix_param_value, dict):
                                fix_v = bool(ode_sigma_add.fix_param_value.get(lvl, False))
                            else:
                                fix_v = bool(ode_sigma_add.fix_param_value)

                            init_vals_pd.append({
                                cols.model_coeff: model_coeff_str,
                                cols.log_name: log_name_str,
                                cols.model_coeff_dep_var: None,
                                cols.population_coeff: False,
                                cols.model_error: True,
                                cols.model_error_additive: True,
                                cols.model_error_proportional: False,
                                cols.init_val: init_v,
                                cols.fix_param_value: fix_v,
                                cols.allometric: False,
                                cols.allometric_norm_value: None,
                                cols.subject_level_intercept: ode_sigma_add.subject_level_intercept,
                                cols.subject_level_intercept_name: ode_sigma_add.subject_level_intercept_sd_name,
                                cols.subject_level_intercept_sd_init_val: ode_sigma_add.subject_level_intercept_sd_init_val,
                                cols.fix_subject_level_effect: ode_sigma_add.fix_subject_level_effect,
                                cols.subject_level_intercept_init_vals_column_name: ode_sigma_add.subject_level_intercept_init_vals_column_name,
                                cols.aux_hierarchy_levels: ode_sigma_add.aux_hierarchy_levels,
                                cols.aux_hierarchy_names: ode_sigma_add.aux_hierarchy_names,
                                cols.aux_hierarchy_group_by_cols: ode_sigma_add.aux_hierarchy_group_by_cols,
                                cols.aux_hierarchy_init_vals: ode_sigma_add.aux_hierarchy_init_vals,
                            })
                    else:
                        init_vals_idx = len(init_vals_pd)
                        ode_idx_str = f"_ode{ode_idx}"
                        model_coeff_str = [ode_sigma_add.coeff_name, ode_idx_str]
                        _model_coeff_str = "".join(model_coeff_str)
                        local_idx = len(seen_dep_vars)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, local_idx, model_coeff_str)
                        sigma_add_unpack_map[ode_idx] = {'local':local_idx, "global":init_vals_idx}
                        init_vals_pd.append(
                            {
                                cols.model_coeff:_model_coeff_str ,
                                cols.log_name:_model_coeff_str + suffix,
                                cols.model_coeff_dep_var: None,
                                cols.population_coeff: False,
                                cols.model_error: True,
                                cols.model_error_additive:True,
                                cols.model_error_proportional:False,
                                cols.init_val: ode_sigma_add.optimization_init_val,
                                cols.fix_param_value: ode_sigma_add.fix_param_value,
                                cols.allometric: False,
                                cols.allometric_norm_value: None,
                                cols.subject_level_intercept: ode_sigma_add.subject_level_intercept,
                                cols.subject_level_intercept_name: ode_sigma_add.subject_level_intercept_sd_name,
                                cols.subject_level_intercept_sd_init_val: ode_sigma_add.subject_level_intercept_sd_init_val,
                                cols.fix_subject_level_effect: ode_sigma_add.fix_subject_level_effect,
                                cols.subject_level_intercept_init_vals_column_name: ode_sigma_add.subject_level_intercept_init_vals_column_name,
                                cols.aux_hierarchy_levels: ode_sigma_add.aux_hierarchy_levels,
                                cols.aux_hierarchy_names: ode_sigma_add.aux_hierarchy_names,
                                cols.aux_hierarchy_group_by_cols: ode_sigma_add.aux_hierarchy_group_by_cols,
                                cols.aux_hierarchy_init_vals: ode_sigma_add.aux_hierarchy_init_vals,
                            }
                        )
            self.sigma_add_unpack_map = deepcopy(sigma_add_unpack_map)

        if any([i is not None for i in self.model_error_sigma_prop]):
            self.sigma_types.append("prop")
            seen_dep_vars = {}
            sigma_prop_unpack_map = {}
            # Unpack proportional residual error parameters:
            # Handles group-stratified proportional error levels and parameter reuse for shared source DVs.
            for ode_idx, ode_sigma_prop in enumerate(self.model_error_sigma_prop):
                suffix = getattr(ode_sigma_prop, "error_type_suffix", "_prop")
                corresponding_dep_var = self.dep_var_cols_src[ode_idx] if ode_idx < len(self.dep_var_cols_src) else None
                if corresponding_dep_var is not None and corresponding_dep_var in seen_dep_vars:
                    update_idx = seen_dep_vars[corresponding_dep_var][0]
                    existing_local_idx = seen_dep_vars[corresponding_dep_var][1]
                    str_to_update = seen_dep_vars[corresponding_dep_var][2]
                    if str_to_update is not None:
                        str_to_update[1] = str_to_update[1] + f"_ode{ode_idx}"
                        _model_coeff_str = "".join(str_to_update)
                        init_vals_pd[update_idx][cols.model_coeff] = _model_coeff_str
                        init_vals_pd[update_idx][cols.log_name] = _model_coeff_str + suffix
                    sigma_prop_unpack_map[ode_idx] = {'local':existing_local_idx, "global":update_idx}
                elif ode_sigma_prop is not None:
                    group_by = getattr(ode_sigma_prop, "group_by", None)
                    if group_by is not None:
                        init_vals_idx = len(init_vals_pd)
                        local_idx = len(seen_dep_vars)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, local_idx, None)
                        sigma_prop_unpack_map[ode_idx] = {'local':local_idx, "global":init_vals_idx}
                        levels = getattr(self, "error_group_levels_", {}).get(ode_idx, {}).get("prop", None)
                        if levels is None:
                            levels = getattr(ode_sigma_prop, "levels", None)
                        if levels is None:
                            if isinstance(ode_sigma_prop.optimization_init_val, dict):
                                levels = list(ode_sigma_prop.optimization_init_val.keys())
                            else:
                                levels = [None]
                        for lvl in levels:
                            lvl_str = f"_{lvl}" if lvl is not None else ""
                            model_coeff_str = f"{ode_sigma_prop.coeff_name}_ode{ode_idx}{lvl_str}"
                            log_name_str = f"{model_coeff_str}{suffix}"

                            if isinstance(ode_sigma_prop.optimization_init_val, dict):
                                init_v = float(ode_sigma_prop.optimization_init_val.get(lvl, 0.04))
                            else:
                                init_v = float(ode_sigma_prop.optimization_init_val)

                            if isinstance(ode_sigma_prop.fix_param_value, dict):
                                fix_v = bool(ode_sigma_prop.fix_param_value.get(lvl, False))
                            else:
                                fix_v = bool(ode_sigma_prop.fix_param_value)

                            init_vals_pd.append({
                                cols.model_coeff: model_coeff_str,
                                cols.log_name: log_name_str,
                                cols.model_coeff_dep_var: None,
                                cols.population_coeff: False,
                                cols.model_error: True,
                                cols.model_error_additive: False,
                                cols.model_error_proportional: True,
                                cols.init_val: init_v,
                                cols.fix_param_value: fix_v,
                                cols.allometric: False,
                                cols.allometric_norm_value: None,
                                cols.subject_level_intercept: ode_sigma_prop.subject_level_intercept,
                                cols.subject_level_intercept_name: ode_sigma_prop.subject_level_intercept_sd_name,
                                cols.subject_level_intercept_sd_init_val: ode_sigma_prop.subject_level_intercept_sd_init_val,
                                cols.fix_subject_level_effect: ode_sigma_prop.fix_subject_level_effect,
                                cols.subject_level_intercept_init_vals_column_name: ode_sigma_prop.subject_level_intercept_init_vals_column_name,
                                cols.aux_hierarchy_levels: ode_sigma_prop.aux_hierarchy_levels,
                                cols.aux_hierarchy_names: ode_sigma_prop.aux_hierarchy_names,
                                cols.aux_hierarchy_group_by_cols: ode_sigma_prop.aux_hierarchy_group_by_cols,
                                cols.aux_hierarchy_init_vals: ode_sigma_prop.aux_hierarchy_init_vals,
                            })
                    else:
                        init_vals_idx = len(init_vals_pd)
                        ode_idx_str = f"_ode{ode_idx}"
                        model_coeff_str = [ode_sigma_prop.coeff_name, ode_idx_str]
                        _model_coeff_str = "".join(model_coeff_str)
                        local_idx = len(seen_dep_vars)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, local_idx, model_coeff_str)
                        sigma_prop_unpack_map[ode_idx] = {'local':local_idx, "global":init_vals_idx}
                        init_vals_pd.append(
                            {
                                cols.model_coeff: _model_coeff_str,
                                cols.log_name:_model_coeff_str + suffix,
                                cols.model_coeff_dep_var: None,
                                cols.population_coeff: False,
                                cols.model_error: True,
                                cols.model_error_additive:False,
                                cols.model_error_proportional:True,
                                cols.init_val: ode_sigma_prop.optimization_init_val,
                                cols.fix_param_value: ode_sigma_prop.fix_param_value,
                                cols.allometric: False,
                                cols.allometric_norm_value: None,
                                cols.subject_level_intercept: ode_sigma_prop.subject_level_intercept,
                                cols.subject_level_intercept_name: ode_sigma_prop.subject_level_intercept_sd_name,
                                cols.subject_level_intercept_sd_init_val: ode_sigma_prop.subject_level_intercept_sd_init_val,
                                cols.fix_subject_level_effect: ode_sigma_prop.fix_subject_level_effect,
                                cols.subject_level_intercept_init_vals_column_name: ode_sigma_prop.subject_level_intercept_init_vals_column_name,
                                cols.aux_hierarchy_levels: ode_sigma_prop.aux_hierarchy_levels,
                                cols.aux_hierarchy_names: ode_sigma_prop.aux_hierarchy_names,
                                cols.aux_hierarchy_group_by_cols: ode_sigma_prop.aux_hierarchy_group_by_cols,
                                cols.aux_hierarchy_init_vals: ode_sigma_prop.aux_hierarchy_init_vals,
                            }
                        )
            self.sigma_prop_unpack_map = deepcopy(sigma_prop_unpack_map)
        # unpack the dep vars for the population coeffs
        for model_coeff in self.dep_vars:
            coeff_dep_vars = self.dep_vars[model_coeff]
            init_vals.extend(
                [
                    coeff_obj.optimization_init_val
                    for coeff_obj in coeff_dep_vars
                    if isinstance(coeff_obj, ObjectiveFunctionColumn)
                ]
            )
            for coeff_dep_var in coeff_dep_vars:
                init_vals_pd.append(
                    {
                        cols.model_coeff: model_coeff,
                        cols.log_name: coeff_dep_var.log_name if getattr(coeff_dep_var, "log_name", None) is not None else (model_coeff + '__' + coeff_dep_var.column_name),
                        cols.model_coeff_dep_var: coeff_dep_var.column_name,
                        cols.population_coeff: False,
                        cols.model_error: False,
                        cols.model_error_additive:False,
                        cols.model_error_proportional:False,
                        cols.init_val: coeff_dep_var.optimization_init_val,
                        cols.fix_param_value: coeff_dep_var.fix_param_value,
                        cols.allometric: True
                        if coeff_dep_var.model_method == 'allometric'
                        else False,
                        cols.allometric_norm_value: coeff_dep_var.allometric_norm_value,
                        cols.subject_level_intercept: False,
                        cols.subject_level_intercept_name: None,
                        cols.subject_level_intercept_sd_init_val: None,
                        cols.fix_subject_level_effect: None,
                        cols.subject_level_intercept_init_vals_column_name: None,
                        cols.aux_hierarchy_levels: None,
                        cols.aux_hierarchy_names: None,
                        cols.aux_hierarchy_group_by_cols: None,
                        cols.aux_hierarchy_init_vals: None,
                    }
                )
        self.init_vals_pd = pd.DataFrame(init_vals_pd)
        dup_mask = self.init_vals_pd[cols.log_name].duplicated()
        if dup_mask.any():
            dup_names = self.init_vals_pd.loc[dup_mask, cols.log_name].unique().tolist()
            raise ValueError(
                f"Duplicate log_name(s) detected across model parameters: {dup_names}. "
                f"All parameter log_name attributes must be unique."
            )
        self.n_optimized_coeff = len(init_vals)
        return np.array(init_vals, dtype=np.float64)



    #@profile
    def _homongenize_timepoints(
        self,
        ode_data: List[Dict[str, Any]],
        subject_data: List[Dict[str, Any]],
        subject_id_c: str,
        time_col: str,
    ) -> Dict[str, Any]:
        """
        Homogenizes observation timepoints across subjects and ODEs to construct evaluation grids.

        Parameters
        ----------
        ode_data : List[Dict[str, Any]]
            Per-ODE observation datasets and metadata.
        subject_data : List[Dict[str, Any]]
            Subject-level sliced datasets.
        subject_id_c : str
            Column name identifying subjects.
        time_col : str
            Column name identifying timepoints.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing `time_mask`, `time_mask_subject_id`, `global_tp_eval`,
            `global_t0_eval`, `global_tf_eval`, `global_tspan_eval`, and `global_tspan_init`.
        """
        if self.occasion_col is not None and getattr(self, "occ_t0_offsets", None) is not None:
            time_mask: List[np.ndarray] = []
            global_tp_eval: List[np.ndarray] = []
            global_t0_eval: List[np.float64] = []
            global_tf_eval: List[np.float64] = []
            global_tspan_eval: List[np.ndarray] = []
            global_tspan_init: List[np.ndarray] = []
            time_mask_subject_id: List[np.ndarray] = []
            padded_y_list: List[np.ndarray] = []
            next_occ_teval_idx_list: List[np.ndarray] = []
            obs_error_group_idx_add_list: List[np.ndarray] = []
            obs_error_group_idx_prop_list: List[np.ndarray] = []

            for ode_idx, _ode_data_and_key in enumerate(ode_data):
                _ode_data = _ode_data_and_key['padded_data']
                _ode_data_y_col = _ode_data_and_key['y']
                offsets = self.occ_t0_offsets[ode_idx]
                durations = self.occ_durations[ode_idx]
                all_occasions = self.all_occasions
                n_occ = self.n_occ
                subjects = self.unique_groups[ode_idx]
                n_subj = len(subjects)
                subj_to_i = {s: i for i, s in enumerate(subjects)}
                occ_to_k = {o: k for k, o in enumerate(all_occasions)}

                err_add = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
                err_prop = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None

                obs_df = _ode_data.loc[~_ode_data[_ode_data_y_col].isnull() & (_ode_data['subject_is_active'] == 1.0), :]

                tau_obs = []
                for _, row in obs_df.iterrows():
                    s = row[subject_id_c]
                    o = row[self.occasion_col]
                    t = float(row[time_col])
                    i = subj_to_i[s]
                    k = occ_to_k[o]
                    tau = t - offsets[i, k]
                    tau_obs.append(tau)

                durations_pos = durations[durations > 0]
                _global_tp_eval = np.unique(np.concatenate([[0.0], tau_obs, durations_pos]))
                _global_tp_eval = np.sort(_global_tp_eval.astype(np.float64))
                n_tau = len(_global_tp_eval)

                next_occ_teval_idx = np.searchsorted(_global_tp_eval, durations).astype(np.int32)

                time_mask_3d = np.zeros((n_subj, n_occ, n_tau), dtype=bool)
                padded_y_3d = np.zeros((n_subj, n_occ, n_tau), dtype=np.float64)
                group_idx_add_3d = np.full((n_subj, n_occ, n_tau), -1, dtype=np.int32)
                group_idx_prop_3d = np.full((n_subj, n_occ, n_tau), -1, dtype=np.int32)

                for _, row in obs_df.iterrows():
                    s = row[subject_id_c]
                    o = row[self.occasion_col]
                    t = float(row[time_col])
                    y_val = float(row[_ode_data_y_col])
                    i = subj_to_i[s]
                    k = occ_to_k[o]
                    tau = t - offsets[i, k]
                    tau_idx = int(np.searchsorted(_global_tp_eval, tau))
                    time_mask_3d[i, k, tau_idx] = True
                    padded_y_3d[i, k, tau_idx] = y_val

                    if err_add is not None and getattr(err_add, "group_by", None) is not None:
                        encoder_add = self.error_group_encoders_.get(ode_idx, {}).get("add", {})
                        group_idx_add_3d[i, k, tau_idx] = encoder_add.get(row[err_add.group_by], -1)
                    else:
                        group_idx_add_3d[i, k, tau_idx] = 0

                    if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                        encoder_prop = self.error_group_encoders_.get(ode_idx, {}).get("prop", {})
                        group_idx_prop_3d[i, k, tau_idx] = encoder_prop.get(row[err_prop.group_by], -1)
                    else:
                        group_idx_prop_3d[i, k, tau_idx] = 0

                time_mask_2d = time_mask_3d.reshape((n_subj, n_occ * n_tau))
                padded_y_2d = padded_y_3d.reshape((n_subj, n_occ * n_tau))
                group_idx_add_2d = group_idx_add_3d.reshape((n_subj, n_occ * n_tau))
                group_idx_prop_2d = group_idx_prop_3d.reshape((n_subj, n_occ * n_tau))

                time_mask.append(time_mask_2d)
                padded_y_list.append(padded_y_2d)
                obs_error_group_idx_add_list.append(group_idx_add_2d)
                obs_error_group_idx_prop_list.append(group_idx_prop_2d)
                next_occ_teval_idx_list.append(next_occ_teval_idx)
                time_mask_subject_id.append(np.array(subjects))
                global_tp_eval.append(_global_tp_eval)
                global_t0_eval.append(_global_tp_eval[0])
                global_tf_eval.append(_global_tp_eval[-1])
                global_tspan_eval.append(np.array([_global_tp_eval[0], _global_tp_eval[-1]], dtype=np.float64))
                global_tspan_init.append(np.array([0.0, _global_tp_eval[-1]], dtype=np.float64))

            return {
                'time_mask': time_mask,
                'time_mask_subject_id': time_mask_subject_id,
                'global_tp_eval': global_tp_eval,
                'global_t0_eval': global_t0_eval,
                'global_tf_eval': global_tf_eval,
                'global_tspan_eval': global_tspan_eval,
                'global_tspan_init': global_tspan_init,
                'padded_y': padded_y_list,
                'next_occ_teval_idx': next_occ_teval_idx_list,
                'obs_error_group_idx_add': obs_error_group_idx_add_list,
                'obs_error_group_idx_prop': obs_error_group_idx_prop_list,
            }

        time_mask: List[np.ndarray] = []
        global_tp_eval: List[np.ndarray] = []
        global_t0_eval: List[np.float64] = []
        global_tf_eval: List[np.float64] = []
        global_tspan_eval: List[np.ndarray] = []
        global_tspan_init: List[np.ndarray] = []
        time_mask_subject_id: List[np.ndarray] = []
        for _ode_data_and_key in ode_data:
            _ode_data = _ode_data_and_key['padded_data']
            _ode_data_y_col = _ode_data_and_key['y']
            data = _ode_data.copy()
            data["tmp"] = 1
            time_mask_df = data.pivot(
                index=subject_id_c, columns=time_col, values="tmp"
            ).fillna(0)
            time_mask_subject_id.append(time_mask_df.index.values)
            time_mask.append(time_mask_df.to_numpy().astype(bool))
            #diffrax saveat times, that is: `diffeqsolve(saveat = self.global_tp_eval)`
            _global_tp_eval = np.array(time_mask_df.columns.values, dtype=np.float64)
            global_tp_eval.append(_global_tp_eval)
            #jax wants the saveat times as a list containing
            # all times where the ODE should be eval'd and reported at
            # so these three below are not relevant
            global_t0_eval.append(_global_tp_eval[0])
            global_tf_eval.append(_global_tp_eval[-1])
            global_tspan_eval.append(np.array(
                [_global_tp_eval[0], _global_tp_eval[-1]], dtype=np.float64
            ))
            # this assumes that all of the subjects have the ODE init
            #diffrax t0 and t1, that is:
            #`diffeqsolve(t0 = self.global_tspan_init[0],t1 = self.global_tspan_init[0] )`
            global_tspan_init.append(np.array(
                [self.ode_t0_time_val, _global_tp_eval[-1]], dtype=np.float64
            ))
        return {'time_mask':time_mask,
                'time_mask_subject_id':time_mask_subject_id,
            'global_tp_eval':global_tp_eval,
            'global_t0_eval':global_t0_eval,
            'global_tf_eval':global_tf_eval,
            'global_tspan_eval':global_tspan_eval,
            'global_tspan_init':global_tspan_init,
         }



    def _unpack_prepare_thetas(
        self,
        model_param_dep_vars: pd.DataFrame,
        subject_data: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
        """
        Unpacks covariate specifications into coefficient DataFrames and feature matrices.

        Parameters
        ----------
        model_param_dep_vars : pd.DataFrame
            Subset of `init_vals_pd` containing covariate definitions.
        subject_data : Optional[List[Dict[str, Any]]], default None
            Subject-level data structures across ODEs.

        Returns
        -------
        Tuple[pd.DataFrame, List[pd.DataFrame]]
            `(thetas_out, theta_datas_out)` containing initial coefficient values and
            subject-level transformed covariate data tensors.
        """
        self.theta_fix_status = []
        theta_datas_out = []
        thetas = pd.DataFrame()
        theta_fix_status = {}
        ivc = self.init_vals_pd_cols
        for idx, row in model_param_dep_vars.iterrows():
            coeff_name = row[ivc.model_coeff]
            theta_name = row[ivc.model_coeff_dep_var]
            theta_is_allometric = row[ivc.allometric]
            col = (coeff_name, theta_name)
            if col not in thetas.columns:
                thetas[col] = [np.nan]
                thetas[col] = thetas[col].astype(pd.Float64Dtype())
            thetas[col] = [row[ivc.init_val]]
            theta_fix_status[col] = row[ivc.fix_param_value]
        thetas.columns = (
                pd.MultiIndex.from_tuples(thetas.columns)
                if len(thetas.columns) > 0
                else thetas.columns
            )
        self.theta_fix_status = deepcopy(theta_fix_status)
        thetas_out = thetas.copy()

        if subject_data is None:
            return thetas_out, theta_datas_out

        for subj_data_entry in subject_data:
            #each subj_data_entry is a pd.DataFrame with the same columns, but different rows based on which column
            #corresponds to the dep var, as the rows present in each df are the first rows per subject among those rows
            #where that subject has ODE data, sorted by time in ascending order (thus the first row is the row from the data corresponding to the first
            # t0 per subject, in the future this part will possibly be expanded to allow new data per dosing in repeated dosing data (so each ode with its
            # internal t0 at global t0 > 0 would be solved with the state of the prior
            # ode endpoint, and the new subject data)). The index of each _subject_data is the
            _subject_data, _subject_data_y_col, _padded_subject_data = subj_data_entry['data'], subj_data_entry['y'], subj_data_entry['padded_data']

            theta_data = pd.DataFrame()
            #because each _subject_data has the same columns, the original input data columns, the constructed theta_data will have shape,
            # (n_subj_relevant to ODE, n_total_indep_vars), even when certain indep vars are not part of a a given ode,
            #concating the theta_datas_out without sorting will thus give a combined theta_data suitable for multiplying by the complete set of
            #inpep
            for idx, row in model_param_dep_vars.iterrows():
                coeff_name = row[ivc.model_coeff]
                theta_name = row[ivc.model_coeff_dep_var]
                theta_is_allometric = row[ivc.allometric]
                col = (coeff_name, theta_name)
                #add the column
                if col not in theta_data.columns:
                    theta_data[col] = np.repeat(np.nan, len(_padded_subject_data))
                    theta_data[col] = thetas[col].astype(pd.Float64Dtype())
                #add the data
                if theta_is_allometric:
                    theta_data_col = safe_signed_log(
                        _padded_subject_data[theta_name].values / row[ivc.allometric_norm_value]
                    )

                else:
                    theta_data_col = _padded_subject_data[theta_name].values
                theta_data[col] = theta_data_col


            theta_data.columns = (
                pd.MultiIndex.from_tuples(theta_data.columns)
                if len(theta_data.columns) > 0
                else theta_data.columns
            )


            theta_datas_out.append(theta_data.copy())



        return thetas_out, theta_datas_out


    #@profile
    def _unpack_prepare_pop_coeffs(
        self, model_params: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Tuple[pd.DataFrame, List[pd.DataFrame]]]:
        r"""Unpack and organize population parameters, random effects, and error models.

        Parses the model parameter rows from the initialization DataFrame, separating
        population-level fixed effects ($\theta_{\text{pop}}$), subject-level random effect
        variances/standard deviations ($\omega$), and residual unexplained variability parameters
        ($\sigma$).

        Parameters
        ----------
        model_params : pd.DataFrame
            Subset of `init_vals_pd` containing parameters marked as population coefficients.

        Returns
        -------
        Tuple[pd.DataFrame, Tuple[pd.DataFrame, List[pd.DataFrame]]]
            A tuple of:
            - `pop_coeffs`: DataFrame of initial population fixed-effect and residual values.
            - `subject_level_intercept_info`: Tuple of:
              - `subject_level_intercept_sds`: DataFrame of initial inter-individual random effect standard deviations ($\omega$).
              - `subject_level_intercept_init_vals`: List of DataFrames (one per subject data partition)
                containing empirical Bayes estimate initial values ($b_i$).
        """
        pop_coeffs = pd.DataFrame()
        pop_coeff_fix_status = {}
        subject_level_intercept_sds = pd.DataFrame(dtype=pd.Float64Dtype())
        subject_level_effect_fix_status = {}
        occasion_level_intercept_sds = pd.DataFrame(dtype=pd.Float64Dtype())
        occasion_level_effect_fix_status = {}
        subj_data = getattr(self, "subject_data", None) or []
        subject_level_intercept_init_vals = [pd.DataFrame(dtype=pd.Float64Dtype()) for _ in subj_data]
        sigma_fix_status = {}
        sigma_types = []
        ivc = self.init_vals_pd_cols
        for idx, row in model_params.iterrows():
            pop_coeff_name = row[ivc.log_name]
            coeff_name = row[ivc.model_coeff]
            col_outer = (coeff_name, pop_coeff_name)
            if coeff_name not in pop_coeffs.columns:
                pop_coeffs[col_outer] = [np.nan]
                pop_coeffs[col_outer] = pop_coeffs[col_outer].astype(
                    pd.Float64Dtype()
                )
            pop_coeffs[col_outer] = [row[ivc.init_val]]
            pop_coeff_fix_status[col_outer] = row[ivc.fix_param_value]
            if row[ivc.subject_level_intercept]:
                omega_name = row[ivc.subject_level_intercept_name]
                col = (coeff_name, omega_name)
                if col not in subject_level_intercept_sds.columns:
                    subject_level_intercept_sds[col] = [np.nan]
                    subject_level_intercept_sds[col] = subject_level_intercept_sds[
                        col
                    ].astype(pd.Float64Dtype())
                subject_level_intercept_sds[col] = [
                    row[ivc.subject_level_intercept_sd_init_val]
                ]  # this is terrible, referencing the names like this
                subject_level_effect_fix_status[col] = row[ivc.fix_subject_level_effect]
                init_vals_col = row[ivc.subject_level_intercept_init_vals_column_name]
                for _idx, _subject_data_bundle in enumerate(subj_data):
                    _subject_data = _subject_data_bundle['data']
                    if init_vals_col in _subject_data.columns:
                        subject_level_intercept_init_vals[_idx][col] = (
                            _subject_data[init_vals_col]
                            .copy()
                            .astype(pd.Float64Dtype())
                        )
            if row.get(ivc.occasion_level_intercept, False):
                omega_iov_name = row[ivc.occasion_level_intercept_name]
                col_iov = (coeff_name, omega_iov_name)
                if col_iov not in occasion_level_intercept_sds.columns:
                    occasion_level_intercept_sds[col_iov] = [np.nan]
                    occasion_level_intercept_sds[col_iov] = occasion_level_intercept_sds[col_iov].astype(pd.Float64Dtype())
                occasion_level_intercept_sds[col_iov] = [row[ivc.occasion_level_intercept_sd_init_val]]
                occasion_level_effect_fix_status[col_iov] = row[ivc.fix_occasion_level_effect]
        pop_coeffs.columns = pd.MultiIndex.from_tuples(pop_coeffs.columns)

        occasion_level_intercept_sds.columns = (
            pd.MultiIndex.from_tuples(occasion_level_intercept_sds.columns)
            if len(occasion_level_intercept_sds.columns) > 0
            else occasion_level_intercept_sds.columns
        )
        self.occasion_level_intercept_sds = deepcopy(occasion_level_intercept_sds)
        self.occasion_level_effect_fix_status = deepcopy(occasion_level_effect_fix_status)

        subject_level_intercept_sds.columns = (
            pd.MultiIndex.from_tuples(subject_level_intercept_sds.columns)
            if len(subject_level_intercept_sds.columns) > 0
            else subject_level_intercept_sds.columns
        )
        for _idx, _df in enumerate(subject_level_intercept_init_vals):
            _df.columns = (
                pd.MultiIndex.from_tuples(_df.columns)
                if len(_df.columns) > 0
                else _df.columns
            )
            subject_level_intercept_init_vals[_idx] = _df.copy()

        #unpack from the full model parameters rather than from the init vals objects
        model_error_params = self.init_vals_pd.copy()
        model_error_params = model_error_params.loc[model_error_params[ivc.model_error], :]

        for _idx, _row in model_error_params.iterrows():
            coeff_name = _row[ivc.log_name]
            if coeff_name not in pop_coeffs.columns:
                pop_coeffs[coeff_name] = [np.nan]
                pop_coeffs[coeff_name] = pop_coeffs[coeff_name].astype(
                    pd.Float64Dtype()
                )
            if self.optimize_sigma_on_log_scale:
                sigma_tmp = np.log(_row[ivc.init_val])
            else:
                sigma_tmp = _row[ivc.init_val]
            if _row[ivc.model_error_additive]:
                sigma_types.append(('additive', {
                    ivc.model_error_additive:_row[ivc.model_error_additive],
                    ivc.model_error_proportional:_row[ivc.model_error_proportional]
                }))
            elif _row[ivc.model_error_proportional]:
                sigma_types.append(('proportional',
                                    #could have done this like _row[[ivc.model_error_additive, ivc.model_error_proportional]]
                                    #is this better?
                                    {
                    ivc.model_error_additive:_row[ivc.model_error_additive],
                    ivc.model_error_proportional:_row[ivc.model_error_proportional]
                }))
            pop_coeffs[coeff_name] = sigma_tmp
            pop_coeff_fix_status[coeff_name] = _row[ivc.fix_param_value]
            sigma_fix_status[coeff_name] = _row[ivc.fix_param_value]
        self._sigma_types_unpack = deepcopy(sigma_types)





        self.sigma_fix_status = deepcopy(sigma_fix_status)
        self.pop_coeff_fix_status = deepcopy(pop_coeff_fix_status)
        self.omega_diag_subject_level_effect_fix_status = deepcopy(subject_level_effect_fix_status)


        return pop_coeffs, (
            subject_level_intercept_sds,
            subject_level_intercept_init_vals,
        )

    def _prepare_parameter_structures(self) -> None:
        r"""Prepare data-independent parameter structures, indices, templates, and logging specs.

        Prepares all structural components of the compartmental model prior to data binding or
        fitting, including:
        - Parameter indexing maps and offsets (`params_idx_`, `ParamsIdx` PyTree struct).
        - MultiIndex columns for fixed effects, random effect covariance factors, and residuals.
        - Initial value arrays and fix masks (`init_params_`, `_opt_params_combined_params_idx`).
        - Parameter summary templates (`fit_result_summary_template`).
        - MLflow metric logging specifications (`mlflow_logging_spec`).
        - Auto-prior physiological L2 regularization functions.
        """
        ivc = self.init_vals_pd_cols
        init_vals = self.init_vals_pd.copy()
        init_vals[ivc.init_val] = init_vals[ivc.init_val].fillna(0.0)
        model_params = init_vals.loc[init_vals[ivc.population_coeff], :]
        self.n_population_coeff = len(model_params)
        model_param_dep_vars = init_vals.loc[
            (init_vals[ivc.population_coeff] == False)
            & (init_vals[ivc.model_error] == False),
            :,
        ]

        thetas, _ = self._unpack_prepare_thetas(model_param_dep_vars, subject_data=None)
        pop_coeffs, subject_level_intercept_info = self._unpack_prepare_pop_coeffs(model_params)
        subject_level_intercept_sds = subject_level_intercept_info[0]

        if self.optimize_omega_on_log_scale:
            subject_level_intercept_sds = np.log(subject_level_intercept_sds)
            if hasattr(self, "occasion_level_intercept_sds") and len(self.occasion_level_intercept_sds.columns) > 0:
                self.occasion_level_intercept_sds = np.log(self.occasion_level_intercept_sds)

        self.n_subject_level_intercept_sds = len(subject_level_intercept_sds.columns)
        self.subject_level_intercept_sds = deepcopy(subject_level_intercept_sds)
        self.subject_level_lower_chol = self._construct_init_omega_lower_chol(
            self.subject_level_intercept_sds
        )
        self.init_thetas = deepcopy(thetas)

        self.model_has_subj_level_effects = False
        if self.use_full_omega:
            omegas = self.subject_level_lower_chol.copy()
            self.subject_level_effect_fix_status = deepcopy(self.full_omega_subject_level_effect_fix_status)
        else:
            omegas = self.subject_level_intercept_sds.copy()
            self.subject_level_effect_fix_status = deepcopy(self.omega_diag_subject_level_effect_fix_status)

        _pop_coeffs_fix_status = [self.pop_coeff_fix_status[i] for i in self.pop_coeff_fix_status]
        theta_fix_status = [self.theta_fix_status[i] for i in self.theta_fix_status]
        subject_level_effect_fix_status = [self.subject_level_effect_fix_status[i] for i in self.subject_level_effect_fix_status]

        has_grouped_errors = any(
            getattr(err, "group_by", None) is not None
            for err in self.model_error_sigma + self.model_error_sigma_prop
            if err is not None
        )
        if has_grouped_errors:
            n_optd_sigma_add = init_vals.loc[init_vals[ivc.model_error_additive], :].shape[0]
            n_optd_sigma_prop = init_vals.loc[init_vals[ivc.model_error_proportional], :].shape[0]
        else:
            if hasattr(self, 'sigma_add_unpack_map') and self.sigma_add_unpack_map:
                n_optd_sigma_add = pd.DataFrame([self.sigma_add_unpack_map[k] for k in self.sigma_add_unpack_map]).drop_duplicates().shape[0]
            else:
                n_optd_sigma_add = 0
            if hasattr(self, 'sigma_prop_unpack_map') and self.sigma_prop_unpack_map:
                n_optd_sigma_prop = pd.DataFrame([self.sigma_prop_unpack_map[k] for k in self.sigma_prop_unpack_map]).drop_duplicates().shape[0]
            else:
                n_optd_sigma_prop = 0
        n_sigma = n_optd_sigma_add + n_optd_sigma_prop
        if n_sigma > 0:
            sigma = pop_coeffs.iloc[:, -n_sigma:]
            sigma_fix_status = _pop_coeffs_fix_status[-n_sigma:]
            sigma_fix_status = [sigma_fix_status] if isinstance(sigma_fix_status, bool) else sigma_fix_status
            pop_coeffs = pop_coeffs.iloc[:, :-n_sigma]
            pop_coeffs_fix_status = _pop_coeffs_fix_status[:-n_sigma]
        else:
            sigma = pd.DataFrame(index=pop_coeffs.index)
            sigma_fix_status = []
            pop_coeffs_fix_status = _pop_coeffs_fix_status

        params_idx, next_start_idx = self._record_params_idx(pop_coeffs, 'pop')
        init_params = [
            pop_coeffs.values,
        ]
        init_params_fix_status = pop_coeffs_fix_status
        init_params_jax = pop_coeffs.to_dict(orient='list')
        init_params_jax = {i: np.array(init_params_jax[i]) for i in init_params_jax}
        pop_coeffs_jax = deepcopy(init_params_jax)
        param_names = [
            {
                "model_coeff": c[0],
                "log_name": c[1],
                "population_coeff": True,
                "model_error": False,
                "model_error_type": None,
                "model_error_additive": False,
                "model_error_proportional": False,
                "subject_level_intercept": False,
                "coeff_dep_var": False,
                "model_coeff_dep_var": None,
                "subject_level_intercept_name": None,
                "fit_result_summary_name": c[1],
            }
            for c in pop_coeffs.columns
        ]
        if n_sigma > 0:
            init_params.append(sigma.values.reshape(1, -1))
            init_params_fix_status.extend(sigma_fix_status)
            sigma_jax = sigma.to_dict(orient='list')
            sigma_jax = {(i, i): np.array(sigma_jax[i]) for i in sigma_jax}
            init_params_jax.update(sigma_jax)
            param_names.extend(
                [
                    {
                        "model_coeff": c[0],
                        "log_name": c[0],
                        "population_coeff": False,
                        "model_error": True,
                        "model_error_type": error_type[0],
                        "model_error_additive": error_type[1]["model_error_additive"],
                        "model_error_proportional": error_type[1]["model_error_proportional"],
                        "subject_level_intercept": False,
                        "coeff_dep_var": False,
                        "model_coeff_dep_var": None,
                        "subject_level_intercept_name": None,
                        "fit_result_summary_name": c[0],
                    }
                    for c, error_type in zip(sigma.columns, self._sigma_types_unpack)
                ]
            )
            params_idx, next_start_idx = self._record_params_idx(sigma, 'sigma', next_start_idx, params_idx)

        if len(omegas.values) > 0:
            self.model_has_subj_level_effects = True
            init_params.append(omegas.values)
            init_params_fix_status.extend(subject_level_effect_fix_status)
            omega_jax = omegas.to_dict(orient='list')
            omega_jax = {i: np.array(omega_jax[i]) for i in omega_jax}
            if self.use_full_omega:
                omega_diag_names_jax = [i for i in omegas.columns if i[0] == i[1]]
            else:
                omega_diag_names_jax = [i for i in omegas.columns]
            init_params_jax.update(omega_jax)
            if self.use_full_omega:
                param_names.extend(
                    [
                        {
                            "model_coeff": c_tuple[0][0] if c_tuple[0][1] == c_tuple[1][1] else f"{c_tuple[0][0]}_{c_tuple[1][0]}",
                            "log_name": f"lchol_omega_{c_tuple[0][1]}_{c_tuple[1][1]}",
                            "population_coeff": False,
                            "model_error": False,
                            "model_error_type": None,
                            "model_error_additive": False,
                            "model_error_proportional": False,
                            "subject_level_intercept": True,
                            "coeff_dep_var": False,
                            "model_coeff_dep_var": None,
                            "subject_level_intercept_name": f"lchol_omega_{c_tuple[0][1]}_{c_tuple[1][1]}",
                            "fit_result_summary_name": c_tuple[0][1] if c_tuple[0][1] == c_tuple[1][1] else f"corr_b_i_{c_tuple[0][0]}_b_i_{c_tuple[1][0]}",
                        }
                        for c_tuple in omegas.columns.to_list()
                    ]
                )
            else:
                param_names.extend(
                    [
                        {
                            "model_coeff": c_tuple[0],
                            "log_name": c_tuple[1],
                            "population_coeff": False,
                            "model_error": False,
                            "model_error_type": None,
                            "model_error_additive": False,
                            "model_error_proportional": False,
                            "subject_level_intercept": True,
                            "coeff_dep_var": False,
                            "model_coeff_dep_var": None,
                            "subject_level_intercept_name": c_tuple[1],
                            "fit_result_summary_name": c_tuple[1],
                        }
                        for c_tuple in omegas.columns.to_list()
                    ]
                )
            params_idx, next_start_idx = self._record_params_idx(omegas, 'omega', next_start_idx, params_idx)
        else:
            omega_diag_names_jax = []

        if hasattr(self, "occasion_level_intercept_sds") and len(self.occasion_level_intercept_sds.columns) > 0:
            omegas_iov = self.occasion_level_intercept_sds.copy()
            init_params.append(omegas_iov.values)
            init_params_fix_status.extend([self.occasion_level_effect_fix_status[c] for c in omegas_iov.columns])
            omega_iov_jax = omegas_iov.to_dict(orient='list')
            omega_iov_jax = {i: np.array(omega_iov_jax[i]) for i in omega_iov_jax}
            init_params_jax.update(omega_iov_jax)
            param_names.extend(
                [
                    {
                        "model_coeff": c_tuple[0],
                        "log_name": c_tuple[1],
                        "population_coeff": False,
                        "model_error": False,
                        "model_error_type": None,
                        "model_error_additive": False,
                        "model_error_proportional": False,
                        "subject_level_intercept": False,
                        "occasion_level_intercept": True,
                        "coeff_dep_var": False,
                        "model_coeff_dep_var": None,
                        "subject_level_intercept_name": None,
                        "occasion_level_intercept_name": c_tuple[1],
                        "fit_result_summary_name": c_tuple[1],
                    }
                    for c_tuple in omegas_iov.columns.to_list()
                ]
            )
            params_idx, next_start_idx = self._record_params_idx(omegas_iov, 'omega_iov', next_start_idx, params_idx)
            self.omegas_iov_ = omegas_iov
        else:
            self.omegas_iov_ = pd.DataFrame()

        if len(thetas.values) > 0:
            init_params.append(thetas.values)
            init_params_fix_status.extend(theta_fix_status)
            theta_jax = thetas.to_dict(orient='list')
            theta_jax = {i: np.array(theta_jax[i]) for i in theta_jax}
            init_params_jax.update(theta_jax)
            param_names.extend(
                [
                    {
                        "model_coeff": c_tuple[0],
                        "log_name": c_tuple[0] + "__" + c_tuple[1],
                        "population_coeff": False,
                        "model_error": False,
                        "model_error_type": None,
                        "model_error_additive": False,
                        "model_error_proportional": False,
                        "subject_level_intercept": False,
                        "coeff_dep_var": True,
                        "model_coeff_dep_var": c_tuple[1],
                        "subject_level_intercept_name": None,
                        "fit_result_summary_name": c_tuple[1],
                    }
                    for c_tuple in thetas.columns.to_list()
                ]
            )
            params_idx, next_start_idx = self._record_params_idx(thetas, 'theta', next_start_idx, params_idx)
        else:
            theta_jax = None

        self.params_idx_ = deepcopy(params_idx)

        fit_result_summary_template = pd.DataFrame(param_names)

        init_params = np.concatenate(init_params, axis=1, dtype=np.float64).flatten()
        if self.center_log_scale_params:
            init_params_for_scaling = np.copy(init_params)
            _init_params = np.zeros_like(init_params)
        else:
            init_params_for_scaling = np.zeros_like(init_params)
            _init_params = np.copy(init_params)
        self._init_params_for_scaling = init_params_for_scaling

        _total_n_params = len(_init_params)
        self._total_n_params = _total_n_params
        init_params_fix_status = np.array(init_params_fix_status)
        self._fixed_params = _init_params[init_params_fix_status]
        self._fixed_params_combined_params_idx = np.argwhere(init_params_fix_status).flatten()
        self._opt_params_combined_params_idx = np.argwhere(~init_params_fix_status).flatten()
        self.n_optimized_coeff = len(self._opt_params_combined_params_idx)
        fit_result_summary_template['init_val'] = init_params
        self.fit_result_summary_template = fit_result_summary_template
        self.init_params_ = init_params
        self.init_params_jax_ = init_params_jax
        self.pop_coeffs_ = pop_coeffs
        self.pop_coeffs_jax_ = pop_coeffs_jax
        self.omega_diag_names_jax_ = omega_diag_names_jax
        self.theta_jax_ = theta_jax
        self.sigma_ = sigma
        self.omegas_ = omegas

        # Construct ParamsIdx struct for JAX
        params_idx_jax = deepcopy(params_idx)
        required_keys = ['pop', 'sigma', 'omega', 'theta', 'omega_iov']
        for k in required_keys:
            if k not in params_idx_jax:
                params_idx_jax[k] = (0, 0)
        if has_grouped_errors:
            sigma_add_ode_slices = []
            n_error_groups_add = []
            cur_offset_add = 0
            seen_dv_add = {}
            for ode_idx in range(self._n_ode):
                err = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
                dv_src = self.dep_var_cols_src[ode_idx] if ode_idx < len(self.dep_var_cols_src) else None
                if dv_src in seen_dv_add:
                    prev_slice, prev_G = seen_dv_add[dv_src]
                    sigma_add_ode_slices.append(prev_slice)
                    n_error_groups_add.append(prev_G)
                elif err is not None:
                    if getattr(err, "group_by", None) is not None:
                        lvls = getattr(self, "error_group_levels_", {}).get(ode_idx, {}).get("add", None)
                        if lvls is None and getattr(err, "levels", None) is not None:
                            lvls = err.levels
                        if lvls is None and isinstance(err.optimization_init_val, dict):
                            lvls = list(err.optimization_init_val.keys())
                        G = len(lvls) if lvls is not None else 1
                    else:
                        G = 1
                    ode_slice = (cur_offset_add, cur_offset_add + G)
                    sigma_add_ode_slices.append(ode_slice)
                    n_error_groups_add.append(G)
                    cur_offset_add += G
                    if dv_src is not None:
                        seen_dv_add[dv_src] = (ode_slice, G)
                else:
                    sigma_add_ode_slices.append((cur_offset_add, cur_offset_add))
                    n_error_groups_add.append(0)
            self.sigma_add_ode_slices_ = tuple(sigma_add_ode_slices)
            self.n_error_groups_add_ = tuple(n_error_groups_add)

            sigma_prop_ode_slices = []
            n_error_groups_prop = []
            cur_offset_prop = 0
            seen_dv_prop = {}
            for ode_idx in range(self._n_ode):
                err = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None
                dv_src = self.dep_var_cols_src[ode_idx] if ode_idx < len(self.dep_var_cols_src) else None
                if dv_src in seen_dv_prop:
                    prev_slice, prev_G = seen_dv_prop[dv_src]
                    sigma_prop_ode_slices.append(prev_slice)
                    n_error_groups_prop.append(prev_G)
                elif err is not None:
                    if getattr(err, "group_by", None) is not None:
                        lvls = getattr(self, "error_group_levels_", {}).get(ode_idx, {}).get("prop", None)
                        if lvls is None and getattr(err, "levels", None) is not None:
                            lvls = err.levels
                        if lvls is None and isinstance(err.optimization_init_val, dict):
                            lvls = list(err.optimization_init_val.keys())
                        G = len(lvls) if lvls is not None else 1
                    else:
                        G = 1
                    ode_slice = (cur_offset_prop, cur_offset_prop + G)
                    sigma_prop_ode_slices.append(ode_slice)
                    n_error_groups_prop.append(G)
                    cur_offset_prop += G
                    if dv_src is not None:
                        seen_dv_prop[dv_src] = (ode_slice, G)
                else:
                    sigma_prop_ode_slices.append((cur_offset_prop, cur_offset_prop))
                    n_error_groups_prop.append(0)
            self.sigma_prop_ode_slices_ = tuple(sigma_prop_ode_slices)
            self.n_error_groups_prop_ = tuple(n_error_groups_prop)

            sigma_start = params_idx_jax['sigma'][0]
            if n_optd_sigma_add > 0:
                sigma_add_unpack = (jnp.arange(sigma_start, sigma_start + n_optd_sigma_add, dtype=jnp.int32),)
            else:
                sigma_add_unpack = None
            if n_optd_sigma_prop > 0:
                sigma_prop_unpack = jnp.arange(sigma_start + n_optd_sigma_add, sigma_start + n_sigma, dtype=jnp.int32)
            else:
                sigma_prop_unpack = None
            self.sigma_add_ode_indices_ = None
            self.sigma_prop_ode_indices_ = None
        else:
            self.sigma_add_ode_slices_ = None
            self.sigma_prop_ode_slices_ = None
            self.n_error_groups_add_ = tuple(1 if err is not None else 0 for err in self.model_error_sigma)
            self.n_error_groups_prop_ = tuple(1 if err is not None else 0 for err in self.model_error_sigma_prop)
            sigma_add_ode_indices = None
            if hasattr(self, 'sigma_add_unpack_map') and self.sigma_add_unpack_map:
                sigma_add_unpack = (jnp.array([self.sigma_add_unpack_map[i]['global'] for i in self.sigma_add_unpack_map]),)
                add_odes = list(self.sigma_add_unpack_map.keys())
                if len(add_odes) < self._n_ode:
                    sigma_add_ode_indices = jnp.array(add_odes, dtype=jnp.int32)
            else:
                sigma_add_unpack = None

            sigma_prop_ode_indices = None
            if hasattr(self, 'sigma_prop_unpack_map') and self.sigma_prop_unpack_map:
                sigma_prop_unpack = jnp.array([self.sigma_prop_unpack_map[i]['global'] for i in self.sigma_prop_unpack_map])
                prop_odes = list(self.sigma_prop_unpack_map.keys())
                if len(prop_odes) < self._n_ode:
                    sigma_prop_ode_indices = jnp.array(prop_odes, dtype=jnp.int32)
            else:
                sigma_prop_unpack = None

            self.sigma_add_ode_indices_ = sigma_add_ode_indices
            self.sigma_prop_ode_indices_ = sigma_prop_ode_indices

        self.params_idx_struct_ = ParamsIdx(
            pop=params_idx_jax["pop"],
            sigma_add=sigma_add_unpack,
            sigma_prop=sigma_prop_unpack,
            omega=params_idx_jax['omega'],
            theta=params_idx_jax['theta'],
            omega_iov=params_idx_jax.get('omega_iov', (0, 0)),
        )

        # Determine fit_objective_name_
        if self.jax_loss is not None:
            if self.use_surrogate_neg2ll:
                self.fit_objective_name_ = f"surrogate_{self.jax_loss.__name__}__OBJF"
            else:
                self.fit_objective_name_ = self.jax_loss.__name__
        else:
            self.fit_objective_name_ = self.loss_summary_name

        # Build MLflow Logging Spec
        self.mlflow_logging_spec = build_mlflow_logging_spec(self)

        # ------------------- Phase 5+ Unpacking Maps -------------------
        # ode_coeffs_idx_map maps just the base coefficient name (e.g. 'ka')
        # to its index for ODE solvers and summary calculations.
        # pop_coeff_unpack_map is a typed PopCoeffUnpackMap mapping both base and
        # log-scale names (e.g. 'ka' and 'ka_pop') for priors and regularization.
        ode_coeffs_idx_map = {}
        pop_coeff_unpack_map = {}
        for idx, col in enumerate(pop_coeffs.columns):
            coeff_name, log_name = col
            ode_coeffs_idx_map[coeff_name] = idx
            pop_coeff_unpack_map[coeff_name] = idx
            pop_coeff_unpack_map[log_name] = idx
        self.ode_coeffs_idx_map_ = ode_coeffs_idx_map
        self.pop_coeff_unpack_map_ = PopCoeffUnpackMap(pop_coeff_unpack_map)

        omega_unpack_map = {}
        for idx, col in enumerate(self.subject_level_intercept_sds.columns):
            coeff_name, omega_name = col
            omega_unpack_map[coeff_name] = idx
            omega_unpack_map[omega_name] = idx
            omega_unpack_map[f"omega_{coeff_name}"] = idx
            omega_unpack_map[f"omega2_{coeff_name}"] = idx
        omega_iov_unpack_map = {}
        if hasattr(self, "occasion_level_intercept_sds"):
            for idx, col in enumerate(self.occasion_level_intercept_sds.columns):
                coeff_name, omega_name = col
                omega_unpack_map[f"iov_{coeff_name}"] = idx
                omega_unpack_map[omega_name] = idx
                omega_unpack_map[f"omega_iov_{coeff_name}"] = idx
                omega_unpack_map[f"omega2_iov_{coeff_name}"] = idx
                omega_iov_unpack_map[coeff_name] = idx
                omega_iov_unpack_map[omega_name] = idx
                omega_iov_unpack_map[f"omega_iov_{coeff_name}"] = idx
                omega_iov_unpack_map[f"omega2_iov_{coeff_name}"] = idx
        self.omega_unpack_map_ = OmegaUnpackMap(omega_unpack_map)
        self.omega_iov_unpack_map_ = OmegaUnpackMap(omega_iov_unpack_map)

        if hasattr(self, "occasion_level_intercept_sds") and len(self.occasion_level_intercept_sds.columns) > 0:
            self.pop_coeffs_w_iov_bi_idx_ = np.array([
                self.pop_coeff_unpack_map_[col[0]]
                for col in self.occasion_level_intercept_sds.columns
            ], dtype=np.int32)
        else:
            self.pop_coeffs_w_iov_bi_idx_ = None

        self._resolve_sensitivity_order_spec(include_ci_spec=True, emit_warnings=False, context="init")
        self.mlflow_logging_spec = build_mlflow_logging_spec(self)

        sigma_add_idx_map = {}
        for ode_idx in range(self._n_ode):
            sigma_add_idx_map[ode_idx] = ode_idx
            sigma_add_idx_map[f"ode_{ode_idx}"] = ode_idx
            if ode_idx < len(self.dep_var_cols):
                sigma_add_idx_map[self.dep_var_cols[ode_idx]] = ode_idx
            if ode_idx < len(self.model_error_sigma) and self.model_error_sigma[ode_idx] is not None:
                err_obj = self.model_error_sigma[ode_idx]
                if getattr(err_obj, "log_name", None):
                    sigma_add_idx_map[err_obj.log_name] = ode_idx
                if getattr(err_obj, "coeff_name", None):
                    sigma_add_idx_map[err_obj.coeff_name] = ode_idx
                ode_idx_str = f"_ode{ode_idx}"
                sigma_add_idx_map[f"{err_obj.coeff_name}{ode_idx_str}_const"] = ode_idx
                sigma_add_idx_map[f"{err_obj.coeff_name}{ode_idx_str}"] = ode_idx
        if self._n_ode == 1:
            sigma_add_idx_map["sigma"] = 0
        self.sigma_add_idx_map_ = SigmaAddUnpackMap(sigma_add_idx_map)

        sigma_prop_idx_map = {}
        for ode_idx in range(self._n_ode):
            sigma_prop_idx_map[ode_idx] = ode_idx
            sigma_prop_idx_map[f"ode_{ode_idx}"] = ode_idx
            if ode_idx < len(self.dep_var_cols):
                sigma_prop_idx_map[self.dep_var_cols[ode_idx]] = ode_idx
            if ode_idx < len(self.model_error_sigma_prop) and self.model_error_sigma_prop[ode_idx] is not None:
                err_obj = self.model_error_sigma_prop[ode_idx]
                if getattr(err_obj, "log_name", None):
                    sigma_prop_idx_map[err_obj.log_name] = ode_idx
                if getattr(err_obj, "coeff_name", None):
                    sigma_prop_idx_map[err_obj.coeff_name] = ode_idx
                ode_idx_str = f"_ode{ode_idx}"
                sigma_prop_idx_map[f"{err_obj.coeff_name}{ode_idx_str}_prop"] = ode_idx
                sigma_prop_idx_map[f"{err_obj.coeff_name}{ode_idx_str}"] = ode_idx
        if self._n_ode == 1:
            sigma_prop_idx_map["sigma"] = 0
        self.sigma_prop_idx_map_ = SigmaPropUnpackMap(sigma_prop_idx_map)

        unique_pop_params = [c[0] for c in self.pop_coeffs_.columns]
        theta_cols = list(self.init_thetas.columns)
        new_cols = list(theta_cols)
        theta_params = [i[0] for i in new_cols]
        last_seen_param = None
        for p_idx, p in enumerate(unique_pop_params):
            if p not in np.unique(theta_params):
                c_new = (p, f'{p}_zero_feature')
                if last_seen_param is None:
                    insert_idx = 0
                else:
                    insert_idx_tmp = [idx for idx, i in enumerate(theta_params) if i == last_seen_param]
                    insert_idx = insert_idx_tmp[-1] + 1
                new_cols = new_cols[:insert_idx] + [c_new] + new_cols[insert_idx:]
                theta_params = [i[0] for i in new_cols]
            last_seen_param = p
        td_tensor_cols = tuple(new_cols)

        theta_unpack_map = {}
        all_col_names = [col_tuple[1] for col_tuple in self.init_thetas.columns]
        for tensor_idx, col_tuple in enumerate(td_tensor_cols):
            coeff_name, col_name = col_tuple
            theta_unpack_map[f"{coeff_name}__{col_name}"] = tensor_idx
            theta_unpack_map[(coeff_name, col_name)] = tensor_idx
            if all_col_names.count(col_name) == 1:
                theta_unpack_map[col_name] = tensor_idx
        self.theta_unpack_map_ = ThetaUnpackMap(theta_unpack_map)

        # ------------------- Auto-Prior Regularization -------------------
        prior_specs = {}
        incompatible_frequentist_priors = []

        theta_priors = {}
        omega_priors = {}
        sigma_add_priors = {}
        sigma_prop_priors = {}
        fe_theta_priors = {}

        for pop_obj in self.population_coeff:
            if getattr(pop_obj, "parsed_prior_", None) is not None:
                p = pop_obj.parsed_prior_
                prior_specs[pop_obj.log_name] = p
                prior_specs[pop_obj.coeff_name] = p
                if not p.frequentist_compatible:
                    incompatible_frequentist_priors.append(p)
                elif p.prior_mean is not None and p.prior_sd is not None:
                    theta_priors[pop_obj.coeff_name] = (p.prior_mean, p.prior_sd, p.is_log_scale_mean)

            if getattr(pop_obj, "parsed_subject_level_sd_prior_", None) is not None:
                p = pop_obj.parsed_subject_level_sd_prior_
                prior_specs[pop_obj.subject_level_intercept_sd_name] = p
                prior_specs[f"omega2_{pop_obj.coeff_name}"] = p
                prior_specs[f"omega_{pop_obj.coeff_name}"] = p
                if not p.frequentist_compatible:
                    incompatible_frequentist_priors.append(p)
                elif p.prior_mean is not None and p.prior_sd is not None:
                    omega_priors[pop_obj.coeff_name] = (p.prior_mean, p.prior_sd)

        for ode_idx, err_obj in enumerate(self.model_error_sigma):
            if err_obj is not None and getattr(err_obj, "parsed_prior_", None) is not None:
                p = err_obj.parsed_prior_
                prior_specs[err_obj.log_name] = p
                prior_specs[f"sigma_ode{ode_idx}_const"] = p
                prior_specs["sigma_additive"] = p
                if not p.frequentist_compatible:
                    incompatible_frequentist_priors.append(p)
                elif p.prior_mean is not None and p.prior_sd is not None:
                    sigma_add_priors[ode_idx] = (p.prior_mean, p.prior_sd)

        for ode_idx, err_obj in enumerate(self.model_error_sigma_prop):
            if err_obj is not None and getattr(err_obj, "parsed_prior_", None) is not None:
                p = err_obj.parsed_prior_
                prior_specs[err_obj.log_name] = p
                prior_specs[f"sigma_ode{ode_idx}_prop"] = p
                prior_specs["sigma_proportional"] = p
                if not p.frequentist_compatible:
                    incompatible_frequentist_priors.append(p)
                elif p.prior_mean is not None and p.prior_sd is not None:
                    sigma_prop_priors[ode_idx] = (p.prior_mean, p.prior_sd)

        for model_coeff, col_list in self.dep_vars.items():
            for col_obj in col_list:
                if getattr(col_obj, "parsed_prior_", None) is not None:
                    p = col_obj.parsed_prior_
                    prior_specs[col_obj.log_name] = p
                    prior_specs[f"theta_{model_coeff}_{col_obj.column_name}"] = p
                    if not p.frequentist_compatible:
                        incompatible_frequentist_priors.append(p)
                    elif p.prior_mean is not None and p.prior_sd is not None:
                        fe_theta_priors[col_obj.log_name] = (p.prior_mean, p.prior_sd)

        self.prior_specs_ = prior_specs
        self._incompatible_frequentist_priors = incompatible_frequentist_priors

        has_priors = bool(theta_priors or omega_priors or sigma_add_priors or sigma_prop_priors or fe_theta_priors)
        if has_priors:
            from .experimental.regularization import build_physiological_l2_regularization
            self.auto_prior_regularization_func_ = build_physiological_l2_regularization(
                theta_priors=theta_priors if theta_priors else None,
                omega_priors=omega_priors if omega_priors else None,
                sigma_add_priors=sigma_add_priors if sigma_add_priors else None,
                sigma_prop_priors=sigma_prop_priors if sigma_prop_priors else None,
                fe_theta_priors=fe_theta_priors if fe_theta_priors else None,
            )
            if self._user_provided_regularization_func is None or self._user_provided_regularization_func is objective_l2_passthrough:
                self.objective_regularization_func = self.auto_prior_regularization_func_
            else:
                warnings.warn(
                    "Both parameter-level `prior` declarations and a custom `objective_regularization_func` were provided. "
                    "The custom `objective_regularization_func` will replace the auto-generated prior regularization function.",
                    UserWarning,
                )
                self.objective_regularization_func = self._user_provided_regularization_func

        # ------------------- Error Model Closures -------------------
        ode_error_models = []
        propagate_sigma2_arr = []
        dR_df_arr = []
        dR_dsigma2_add_arr = []
        dR_dsigma_prop_arr = []
        d2R_df2_arr = []
        d2R_df_dsigma2_add_arr = []
        d2R_df_dsigma_prop_arr = []
        d3R_df3_arr = []
        d3R_df2_dsigma2_add_arr = []
        d3R_df2_dsigma_prop_arr = []
        d3R_df_dsigma_prop2_arr = []
        d2R_dsigma_prop2_arr = []
        for ode_idx in range(self._n_ode):
            # Resolve error model through source DV (the first ODE defining that dep_var_cols_src)
            src_dv = self.dep_var_cols_src[ode_idx] if hasattr(self, "dep_var_cols_src") and ode_idx < len(self.dep_var_cols_src) else None
            src_ode_idx = next(
                (
                    i
                    for i in range(self._n_ode)
                    if self.dep_var_cols_src[i] == src_dv
                    and (
                        (i < len(self.model_error_sigma) and self.model_error_sigma[i] is not None)
                        or (i < len(self.model_error_sigma_prop) and self.model_error_sigma_prop[i] is not None)
                    )
                ),
                ode_idx,
            ) if src_dv is not None else ode_idx

            has_add = (
                (ode_idx in self.sigma_add_unpack_map)
                if hasattr(self, "sigma_add_unpack_map") and self.sigma_add_unpack_map
                else ((src_ode_idx < len(self.model_error_sigma)) and (self.model_error_sigma[src_ode_idx] is not None))
            )
            has_prop = (
                (ode_idx in self.sigma_prop_unpack_map)
                if hasattr(self, "sigma_prop_unpack_map") and self.sigma_prop_unpack_map
                else ((src_ode_idx < len(self.model_error_sigma_prop)) and (self.model_error_sigma_prop[src_ode_idx] is not None))
            )
            prop_obj = (
                self.model_error_sigma_prop[src_ode_idx]
                if (src_ode_idx < len(self.model_error_sigma_prop) and self.model_error_sigma_prop[src_ode_idx] is not None)
                else None
            )
            floor_val = getattr(prop_obj, "variance_floor", 1e-6) if prop_obj is not None else 1e-6
            if has_add and has_prop:
                err_type = "combined"
            elif has_prop:
                err_type = "proportional"
            else:
                err_type = "additive"
            ode_error_models.append(err_type)
            (
                p_fn, df_fn, ds2_add_fn, ds_prop_fn,
                d2f2_fn, d2f_ds2_add_fn, d2f_ds_prop_fn,
                d3f3_fn, d3f2_ds2_add_fn, d3f2_ds_prop_fn,
                d3f_ds_prop2_fn, d2_ds_prop2_fn,
            ) = get_error_model_functions(err_type, variance_floor=floor_val)
            propagate_sigma2_arr.append(p_fn)
            dR_df_arr.append(df_fn)
            dR_dsigma2_add_arr.append(ds2_add_fn)
            dR_dsigma_prop_arr.append(ds_prop_fn)
            d2R_df2_arr.append(d2f2_fn)
            d2R_df_dsigma2_add_arr.append(d2f_ds2_add_fn)
            d2R_df_dsigma_prop_arr.append(d2f_ds_prop_fn)
            d3R_df3_arr.append(d3f3_fn)
            d3R_df2_dsigma2_add_arr.append(d3f2_ds2_add_fn)
            d3R_df2_dsigma_prop_arr.append(d3f2_ds_prop_fn)
            d3R_df_dsigma_prop2_arr.append(d3f_ds_prop2_fn)
            d2R_dsigma_prop2_arr.append(d2_ds_prop2_fn)

        self.ode_error_models_ = tuple(ode_error_models)
        self.propagate_sigma2_arr_ = tuple(propagate_sigma2_arr)
        self.dR_df_arr_ = tuple(dR_df_arr)
        self.dR_dsigma2_add_arr_ = tuple(dR_dsigma2_add_arr)
        self.dR_dsigma_prop_arr_ = tuple(dR_dsigma_prop_arr)
        self.d2R_df2_arr_ = tuple(d2R_df2_arr)
        self.d2R_df_dsigma2_add_arr_ = tuple(d2R_df_dsigma2_add_arr)
        self.d2R_df_dsigma_prop_arr_ = tuple(d2R_df_dsigma_prop_arr)
        self.d3R_df3_arr_ = tuple(d3R_df3_arr)
        self.d3R_df2_dsigma2_add_arr_ = tuple(d3R_df2_dsigma2_add_arr)
        self.d3R_df2_dsigma_prop_arr_ = tuple(d3R_df2_dsigma_prop_arr)
        self.d3R_df_dsigma_prop2_arr_ = tuple(d3R_df_dsigma_prop2_arr)
        self.d2R_dsigma_prop2_arr_ = tuple(d2R_dsigma_prop2_arr)

    def _setup_error_groups(self, data: pd.DataFrame) -> None:
        """Validates and configures residual error grouping structures.

        Ensures identifiability by validating grouping columns, rejecting unseen categories,
        verifying that every stratum has at least one active observation in its compartment,
        and building group encoders.
        """
        needs_param_rebuild = False
        error_group_encoders = {}
        error_group_levels = {}

        for ode_idx in range(self._n_ode):
            error_group_encoders[ode_idx] = {}
            error_group_levels[ode_idx] = {}
            dep_col = self.dep_var_cols[ode_idx] if ode_idx < len(self.dep_var_cols) else None
            if dep_col is not None and dep_col in data.columns:
                active_mask = ~data[dep_col].isnull()
            else:
                active_mask = pd.Series(True, index=data.index)

            # 1. Additive error
            err_add = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
            if err_add is not None and getattr(err_add, "group_by", None) is not None:
                grp_col = err_add.group_by
                if grp_col not in data.columns:
                    raise ValueError(f"Residual error group_by column '{grp_col}' not found in data.")

                active_grp = data.loc[active_mask, grp_col]
                if active_grp.isnull().any():
                    raise ValueError(f"Missing values found in residual error group_by column '{grp_col}' for active observations in ODE {ode_idx}.")

                active_lvls = list(dict.fromkeys(active_grp.dropna().tolist()))
                if len(active_lvls) == 0:
                    raise ValueError(f"No active observations found for grouped residual error column '{grp_col}' in ODE {ode_idx}.")

                if err_add.levels is not None:
                    unseen = set(active_lvls) - set(err_add.levels)
                    if unseen:
                        raise ValueError(f"Data contains unexpected group levels {unseen} not present in specified error levels {err_add.levels} for column '{grp_col}'.")
                    unused = set(err_add.levels) - set(active_lvls)
                    if unused:
                        raise ValueError(f"Specified error group level(s) {unused} have zero active observations in ODE {ode_idx}. Strata with zero active observations are not identifiable.")
                    lvls = list(err_add.levels)
                else:
                    lvls = sorted(active_lvls, key=lambda x: str(x))
                    err_add.levels = lvls
                    init_v = err_add.optimization_init_val if isinstance(err_add.optimization_init_val, (int, float, np.number)) else 0.04
                    err_add.optimization_init_val = {lvl: float(init_v) for lvl in lvls}
                    err_add.fix_param_value = {lvl: bool(err_add.fix_param_value) for lvl in lvls}
                    needs_param_rebuild = True

                encoder = {lvl: idx for idx, lvl in enumerate(lvls)}
                error_group_encoders[ode_idx]["add"] = encoder
                error_group_levels[ode_idx]["add"] = lvls

            # 2. Proportional error
            err_prop = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None
            if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                grp_col = err_prop.group_by
                if grp_col not in data.columns:
                    raise ValueError(f"Residual error group_by column '{grp_col}' not found in data.")

                active_grp = data.loc[active_mask, grp_col]
                if active_grp.isnull().any():
                    raise ValueError(f"Missing values found in residual error group_by column '{grp_col}' for active observations in ODE {ode_idx}.")

                active_lvls = list(dict.fromkeys(active_grp.dropna().tolist()))
                if len(active_lvls) == 0:
                    raise ValueError(f"No active observations found for grouped residual error column '{grp_col}' in ODE {ode_idx}.")

                if err_prop.levels is not None:
                    unseen = set(active_lvls) - set(err_prop.levels)
                    if unseen:
                        raise ValueError(f"Data contains unexpected group levels {unseen} not present in specified error levels {err_prop.levels} for column '{grp_col}'.")
                    unused = set(err_prop.levels) - set(active_lvls)
                    if unused:
                        raise ValueError(f"Specified error group level(s) {unused} have zero active observations in ODE {ode_idx}. Strata with zero active observations are not identifiable.")
                    lvls = list(err_prop.levels)
                else:
                    lvls = sorted(active_lvls, key=lambda x: str(x))
                    err_prop.levels = lvls
                    init_v = err_prop.optimization_init_val if isinstance(err_prop.optimization_init_val, (int, float, np.number)) else 0.04
                    err_prop.optimization_init_val = {lvl: float(init_v) for lvl in lvls}
                    err_prop.fix_param_value = {lvl: bool(err_prop.fix_param_value) for lvl in lvls}
                    needs_param_rebuild = True

                encoder = {lvl: idx for idx, lvl in enumerate(lvls)}
                error_group_encoders[ode_idx]["prop"] = encoder
                error_group_levels[ode_idx]["prop"] = lvls

        self.error_group_encoders_ = error_group_encoders
        self.error_group_levels_ = error_group_levels

        if needs_param_rebuild:
            self._unpack_init_vals()
            self._prepare_parameter_structures()

    #@profile
    def _assemble_pred_matrices(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
        r"""Assemble subject-level prediction matrices, time masks, and initial conditions.

        Partitions and organizes the training DataFrame by subject and ODE task, homogenizes
        observation timepoints across multiple tasks using `_homongenize_timepoints`, extracts
        dosing vectors and ODE initial states ($t_0$), and prepares initial parameter structures
        for both population and individual random effects.

        Parameters
        ----------
        data : pd.DataFrame
            Input dataset sorted by subject identifier and observation time.

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]
            A tuple of:
            - `pop_coeffs`: Initial population fixed-effect and residual parameters.
            - `omegas_out`: Initial random effect covariance parameters (diagonal or lower Cholesky).
            - `thetas`: Covariate effect parameters ($\theta$).
            - `theta_data`: List of covariate DataFrames aligned per ODE task.
        """
        subject_id_c = self.groupby_col

        conc_at_time_c = self.dep_var_cols
        time_col = deepcopy(self.time_col)
        data = data.reset_index(drop=True).copy()
        self.data = data.copy()
        self._setup_error_groups(data)

        init_vals = self.init_vals_pd.copy()
        ivc = self.init_vals_pd_cols
        #init_val should never be null, but just to be safe
        init_vals[ivc.init_val] = init_vals[ivc.init_val].fillna(0.0)
        model_params = init_vals.loc[init_vals[ivc.population_coeff], :]
        self.n_population_coeff = len(model_params)
        model_param_dep_vars = init_vals.loc[
            (init_vals[ivc.population_coeff] == False)
            & (init_vals[ivc.model_error] == False),
            :,
        ]
        cov_cols = list(dict.fromkeys(model_param_dep_vars[ivc.model_coeff_dep_var].to_list()))
        # Estimator data-prep validation: user covariates must be complete (non-NaN) prior to fitting.
        if len(cov_cols) > 0:
            missing_cov_cols = [c for c in cov_cols if c not in data.columns]
            if missing_cov_cols:
                raise ValueError(
                    f"Covariate column(s) {missing_cov_cols} not found in data columns: {list(data.columns)}"
                )
            nan_cov_cols = [c for c in cov_cols if data[c].isnull().any()]
            if nan_cov_cols:
                raise ValueError(
                    f"Covariate column(s) {nan_cov_cols} contain missing (NaN) values. "
                    "Following the estimator data-preparation contract, missing or event-varying covariates "
                    "must be imputed or forward-filled by the user prior to passing `data` to the model."
                )
        required_cols = list(dict.fromkeys(cov_cols + [time_col]))

        self.subject_data:List[Dict] = []
        ode_data_index_combined = []
        subject_data_index_combined = []
        subjects_combined = []
        for _ode_data_col in self.dep_var_cols:
            _tmp_data = data.loc[~data[_ode_data_col].isnull(), :]
            ode_data_index_combined.append(_tmp_data.index.values)
            active_subs = _tmp_data[subject_id_c].unique()
            subject_data = data.loc[data[subject_id_c].isin(active_subs)].drop_duplicates(subset=subject_id_c, keep="first").copy()
            _subject_data = subject_data.reset_index(drop = True).copy()
            subs = _subject_data[subject_id_c].to_numpy()
            subjects_combined.append(subs)
            subject_data_index_combined.append(subject_data.index.values)
            subject_data_alt = data.loc[data[self.time_col] == 0, :].copy()
            self.subject_data.append({'data':subject_data.copy(), 'y':deepcopy(_ode_data_col), 'subjects':subs})

        all_required_subjects = np.unique(np.concatenate(subjects_combined))
        input_subjects = data[subject_id_c].unique()
        dropped_subjects = np.setdiff1d(input_subjects, all_required_subjects)
        if len(dropped_subjects) > 0:
            warnings.warn(
                f"Subjects {dropped_subjects.tolist()} have no non-null observations in any modeled dependent variable columns "
                f"({self.dep_var_cols}) and are excluded from model fitting and evaluation.",
                UserWarning,
                stacklevel=2,
            )
        all_required_subjects = pd.DataFrame(all_required_subjects, dtype = data[subject_id_c].dtype, columns = [subject_id_c])

        subject_ode_active_status = np.zeros((len(all_required_subjects), len(self.subject_data)))
        subject_ode_lookup_idx = np.zeros((len(all_required_subjects), len(self.subject_data))) - 1
        global_stack_counter = 0.0
        for ode_idx, ode_subject_data in enumerate(self.subject_data):
            _combined_df = all_required_subjects.copy()
            _tmp_data = ode_subject_data['data'].copy()
            _tmp_data['subject_is_active'] = 1.0
            n_active_in_task =  len(_tmp_data)
            current_idx = np.arange(global_stack_counter, global_stack_counter + n_active_in_task)
            _tmp_data['integer_idx'] = current_idx
            _combined_df = _combined_df.merge(_tmp_data, how = 'left', on = subject_id_c)
            _combined_df['subject_is_active'] = _combined_df['subject_is_active'].fillna(0.0)
            _combined_df['integer_idx'] = _combined_df['integer_idx'].fillna(-1.0)
            _combined_df[required_cols] = _combined_df[required_cols].fillna(0.0)
            ode_subject_data['padded_data'] = _combined_df.copy()
            subject_ode_active_status[:, ode_idx] = _combined_df['subject_is_active'].to_numpy()
            subject_ode_lookup_idx[:, ode_idx] =  _combined_df['integer_idx'].to_numpy()
            global_stack_counter = global_stack_counter + n_active_in_task

        self._subject_data_lookup = {
            'active_status':deepcopy(subject_ode_active_status),
            'idx':deepcopy(subject_ode_lookup_idx),
            'unique_subjects':all_required_subjects.to_numpy()

        }
        _n_ode = self._n_ode
        _subject_data_lookup_df = pd.DataFrame(self._subject_data_lookup['unique_subjects'], columns = ['global_unique_subject_id'])
        for ode_i in range(_n_ode):
            _subject_data_lookup_df[f"subject_is_active_ode_{ode_i}"] = self._subject_data_lookup['active_status'][:,ode_i]
            _subject_data_lookup_df[f"subject_global_idx_{ode_i}"] = self._subject_data_lookup['idx'][:,ode_i]




        #construct ode_data and required lookup idx
        #ode_data is the data at which the ode will be solved
        #When the initial concentration is known (eg. absorption models)
        #the ode_data is just the data, when the initial concentration is
        #unknown then the ode_data starts at the first tp with known conc
        ode_data = data.copy()
        ic_data = data.copy()
        # ode data is the slices of the data where the ODE's dep var is not null
        #TODO: Below loop only makes sense when the min time_col is zero. I think perhaps padded_data should be disregarded.
        self.ode_data:List[Dict] = []
        for _ode_data_col in self.dep_var_cols:
            _tmp_data = ode_data.loc[~ode_data[_ode_data_col].isnull(), :].copy()
            _tmp_data['subject_is_active'] = 1.0
            _padded_df = all_required_subjects.copy()
            #_padded_df[time_col] = _tmp_data[time_col].min()
            _padded_df = _padded_df.merge(_tmp_data, how = 'outer', on = [subject_id_c])#, time_col])
            _padded_df[_ode_data_col] = _padded_df[_ode_data_col].fillna(0.0)
            _padded_df[time_col] = _padded_df[time_col].fillna(_tmp_data[time_col].min())
            _padded_df['subject_is_active'] = _padded_df['subject_is_active'].fillna(0.0)
            self.ode_data.append({'data':_tmp_data.copy(), 'padded_data':_padded_df.copy(), 'y':deepcopy(_ode_data_col), 'ic':ic_data})

        self.unique_groups = [subject_data['padded_data'][
            subject_id_c
        ].unique() for subject_data in self.subject_data]  # list of unique subjects in order
        self.y_groups = [ode_data['padded_data'][
            subject_id_c
        ].to_numpy() for ode_data in self.ode_data]  # subjects in order, repeated n timepoints time per subject

        self.y = [ode_data['padded_data'][ode_data['y']].dropna().to_numpy(dtype=np.float64) for ode_data in self.ode_data]

        self.unpadded_ode_y_lookup = []
        for ode_idx, _ in enumerate(self.ode_data):
            ode_y_i_sub = pd.DataFrame(self.y_groups[ode_idx], columns = ['global_unique_subject_id'])
            ode_y_i_sub = ode_y_i_sub.merge(_subject_data_lookup_df, how = 'left', on = 'global_unique_subject_id')
            ode_y_i_sub['unpadded_y_idx'] = ode_y_i_sub.index.values
            self.unpadded_ode_y_lookup.append(ode_y_i_sub.copy())

        ode_init_val_cols = self.ode_t0_cols

        has_collinear_iov = any(
            getattr(p, "subject_level_intercept", False) and getattr(p, "occasion_level_intercept", False)
            for p in (self.population_coeff or [])
        )
        if has_collinear_iov:
            if self.occasion_col is None or self.occasion_col not in data.columns:
                max_k = 1
            else:
                occ_counts = data.groupby(self.groupby_col, sort=False)[self.occasion_col].nunique()
                max_k = int(occ_counts.max()) if len(occ_counts) > 0 else 0
            if max_k <= 1:
                raise ValueError(
                    f"Structural identifiability error: every subject in the dataset has at most 1 active occasion "
                    f"(max_i K_i = {max_k} <= 1), while parameter(s) specify both subject_level_intercept and "
                    f"occasion_level_intercept. Between-subject and between-occasion variances are collinear."
                )

        if self.occasion_col is not None:
            all_occasions = np.sort(data[self.occasion_col].unique())
            n_occ = len(all_occasions)
            self.all_occasions = all_occasions
            self.n_occ = n_occ

            first_rows_dict = {
                (row[subject_id_c], row[self.occasion_col]): row
                for _, row in data.drop_duplicates(subset=[subject_id_c, self.occasion_col], keep="first").iterrows()
            }

            ode_t0_vals_list = []
            dose_t0_list = []
            occ_t0_offsets_list = []
            occ_active_list = []
            occ_durations_list = []

            for ode_idx in range(self._n_ode):
                _cols = ode_init_val_cols[ode_idx]
                n_states = len(_cols)
                subjects = self.unique_groups[ode_idx]
                n_subj = len(subjects)

                ode_t0_arr = np.zeros((n_subj, n_occ, n_states), dtype=np.float64)
                dose_t0_arr = np.zeros((n_subj, n_occ), dtype=np.float64)
                occ_t0_offsets_arr = np.zeros((n_subj, n_occ), dtype=np.float64)
                occ_active_arr = np.zeros((n_subj, n_occ), dtype=bool)
                occ_durations_arr = np.zeros((n_subj, n_occ), dtype=np.float64)

                for i, subj in enumerate(subjects):
                    for k, occ in enumerate(all_occasions):
                        row = first_rows_dict.get((subj, occ))
                        if row is not None:
                            occ_active_arr[i, k] = True
                            occ_t0_offsets_arr[i, k] = float(row[time_col])
                            dose_t0_arr[i, k] = float(row[self.dose_col]) if pd.notnull(row[self.dose_col]) else 0.0
                            ode_t0_arr[i, k, :] = [float(row[c]) if pd.notnull(row[c]) else 0.0 for c in _cols]

                for i, subj in enumerate(subjects):
                    active_indices = np.where(occ_active_arr[i])[0]
                    for idx_pos in range(len(active_indices) - 1):
                        curr_k = active_indices[idx_pos]
                        next_k = active_indices[idx_pos + 1]
                        occ_durations_arr[i, curr_k] = occ_t0_offsets_arr[i, next_k] - occ_t0_offsets_arr[i, curr_k]

                ode_t0_vals_list.append(ode_t0_arr)
                dose_t0_list.append(dose_t0_arr)
                occ_t0_offsets_list.append(occ_t0_offsets_arr)
                occ_active_list.append(occ_active_arr)
                occ_durations_list.append(occ_durations_arr)

            self.ode_t0_vals = ode_t0_vals_list
            self.dose_t0 = dose_t0_list
            self.occ_t0_offsets = occ_t0_offsets_list
            self.occ_durations = occ_durations_list
            self.subject_occ_active_status_per_ode = occ_active_list
            self.ode_t0_vals_nondim = None
            # Detect whether any covariate column varies across occasions for any subject.
            if len(cov_cols) > 0:
                occ_starts_df = data.drop_duplicates(subset=[subject_id_c, self.occasion_col], keep="first")
                self._has_occasion_varying_covariates_ = bool(
                    (occ_starts_df.groupby(subject_id_c, sort=False)[cov_cols].nunique() > 1).any().any()
                )
            else:
                self._has_occasion_varying_covariates_ = False
        else:
            self._has_occasion_varying_covariates_ = False
            self.all_occasions = None
            self.n_occ = 1
            self.occ_t0_offsets = None
            self.occ_durations = None
            self.subject_occ_active_status_per_ode = None
            self.next_occ_teval_idx = None
            self.padded_y = None

            #initial conditions for the ODE solver
            self.ode_t0_vals  = [subject_data['padded_data'][_cols].reset_index(drop=True).fillna(0.0).copy() for _cols, subject_data in zip(ode_init_val_cols, self.subject_data) ]
            ode_t0_vals_nondim = [ode_t0_vals.copy() for ode_t0_vals in self.ode_t0_vals]
            for _df in ode_t0_vals_nondim:
                _df[[self.dose_col]] = 1.0
            self.ode_t0_vals_nondim = deepcopy(ode_t0_vals_nondim)

            self.dose_t0 = [ode_t0_vals[self.dose_col].copy() for ode_t0_vals in self.ode_t0_vals]

        tmp_htp = self._homongenize_timepoints(self.ode_data,
                                     self.subject_data,
                                     subject_id_c,
                                     time_col)

        self.time_mask = deepcopy(tmp_htp["time_mask"])
        self.global_tp_eval = deepcopy(tmp_htp["global_tp_eval"])
        self.global_t0_eval = deepcopy(tmp_htp["global_t0_eval"])
        self.global_tf_eval = deepcopy(tmp_htp["global_tf_eval"])
        self.global_tspan_init  = deepcopy(tmp_htp["global_tspan_init"])
        if "padded_y" in tmp_htp and tmp_htp["padded_y"]:
            self.padded_y = deepcopy(tmp_htp["padded_y"])
        if "next_occ_teval_idx" in tmp_htp and tmp_htp["next_occ_teval_idx"]:
            self.next_occ_teval_idx = deepcopy(tmp_htp["next_occ_teval_idx"])
        if "obs_error_group_idx_add" in tmp_htp and tmp_htp["obs_error_group_idx_add"]:
            self.obs_error_group_idx_add_ = deepcopy(tmp_htp["obs_error_group_idx_add"])
        if "obs_error_group_idx_prop" in tmp_htp and tmp_htp["obs_error_group_idx_prop"]:
            self.obs_error_group_idx_prop_ = deepcopy(tmp_htp["obs_error_group_idx_prop"])

        #`thetas` and `theta_data` are a list with length n_ode and  entries of length n_total_eta, perhaps slice the
        #df up more later, perphaps pad and pull from the just 1st one. Note that the subject_data is the
        #subject data for the ode dep var, so it could be a subset of the whole dataset, in terms of subjects
        #and in terms of timepoints.
        thetas, theta_data = self._unpack_prepare_thetas(
            model_param_dep_vars, self.subject_data
        )
        #I think these can be left the shape n_pop_coefs, as the same coeffs are used btwn the odes based on the unpacker
        pop_coeffs, subject_level_intercept_info = self._unpack_prepare_pop_coeffs(
            model_params
        )

        subject_level_intercept_sds = subject_level_intercept_info[0]
        subject_level_intercept_init_vals = subject_level_intercept_info[
            1
        ]  # this is so bad, fast tho
        if self.optimize_omega_on_log_scale:
            subject_level_intercept_sds = np.log(subject_level_intercept_sds)
        #self.subject_level_intercept_init_vals are the previously solved for b_i for use in FOCE
        self.subject_level_intercept_init_vals = (
            subject_level_intercept_init_vals.copy()
        )
        #These are the omegas
        self.n_subject_level_intercept_sds = len(subject_level_intercept_sds.columns)
        self.subject_level_intercept_sds = deepcopy(subject_level_intercept_sds)

        self.subject_level_lower_chol = self._construct_init_omega_lower_chol(
            self.subject_level_intercept_sds)
        self.init_pop_coeffs = deepcopy(pop_coeffs)
        self.init_thetas = deepcopy(thetas)
        # this is too many things to return in this manner
        if self.use_full_omega:
            omegas_out = self.subject_level_lower_chol.copy()
            self.subject_level_effect_fix_status = deepcopy(self.full_omega_subject_level_effect_fix_status)
        else:
            omegas_out = self.subject_level_intercept_sds.copy()
            self.subject_level_effect_fix_status = deepcopy(self.omega_diag_subject_level_effect_fix_status)
        return (
            pop_coeffs.copy(),
            omegas_out.copy(),
            thetas.copy(),
            theta_data.copy(),
        )

    def _construct_init_omega_lower_chol(
        self, subject_level_effect_sd: pd.DataFrame
    ) -> pd.DataFrame:
        r"""Construct initial lower Cholesky factor matrix for full $\Omega$ covariance.

        Transforms diagonal random-effect standard deviations into a lower-triangular Cholesky
        factor $L$ such that $\Omega = L L^T$. Initializes off-diagonal correlation elements to
        zero and establishes fix statuses for optimization.

        Parameters
        ----------
        subject_level_effect_sd : pd.DataFrame
            Single-row DataFrame containing diagonal inter-individual standard deviations ($\omega$).

        Returns
        -------
        pd.DataFrame
            Single-row DataFrame with MultiIndex columns containing the flattened lower-triangular
            Cholesky elements.
        """
        subject_level_effect_fix_status = {}
        diag_eff = np.diag(subject_level_effect_sd.to_numpy().flatten())
        flat_lower_diag_idx = np.tril_indices_from(diag_eff)
        flat_lower_diag = diag_eff[flat_lower_diag_idx]
        rows, cols = flat_lower_diag_idx
        lotril_no_diag_idx = np.tril_indices_from(diag_eff, k=-1)
        ltril_rows, ltril_cols = lotril_no_diag_idx
        ltril_rnames = subject_level_effect_sd.columns[ltril_rows]
        ltril_cnames = subject_level_effect_sd.columns[ltril_cols]
        ltril_names = tuple(zip(ltril_rnames, ltril_cnames))
        self.omega_lower_chol_idx = list(zip(rows, cols))
        row_names = subject_level_effect_sd.columns[rows]
        col_names = subject_level_effect_sd.columns[cols]
        cell_names = tuple(zip(row_names, col_names))
        flat_lower_diag = pd.DataFrame(flat_lower_diag.reshape(1,-1))
        flat_lower_diag.columns = (
            pd.MultiIndex.from_tuples(cell_names)
            if len(cell_names) > 0
            else pd.MultiIndex(levels=[[], []], codes=[[], []])
        )
        self.cb_omega_diag_names = [f"omega_{i[0]}" for i in list(subject_level_effect_sd.columns)]
        self.cb_omega_ltri_nodiag_names = [
            f"cor_omega{i[0][0]}_omega{i[1][0]}" for i in ltril_names
        ]
        for n in cell_names:
            if n[0] == n[1]:
                subject_level_effect_fix_status[n] = self.omega_diag_subject_level_effect_fix_status[n[0]]
            else:
                subject_level_effect_fix_status[n] = False #There is currently not a way to parameterize these, thus have to let them opt from zero.
        self.full_omega_subject_level_effect_fix_status = deepcopy(subject_level_effect_fix_status)
        return flat_lower_diag

    def _assemble_pred_matrices_jax(
        self,
        init_params: Union[np.ndarray, Sequence[Any]],
        theta_data: List[pd.DataFrame],
        params_idx: Dict[str, Tuple[int, int]],
    ) -> Dict[str, Any]:
        r"""Assemble JAX-compatible padded observation matrices, time masks, and covariate tensors.

        Constructs rectangular evaluation structures for vectorized Diffrax ODE solving across
        multiple subjects and tasks. Prepares masks and indices for unpadding predictions during
        likelihood computation.

        Parameters
        ----------
        init_params : Union[np.ndarray, Sequence[Any]]
            Combined parameter vector or sequence of initial parameters.
        theta_data : List[pd.DataFrame]
            Covariate DataFrames per ODE task.
        params_idx : Dict[str, Tuple[int, int]]
            Mapping of parameter block names to start/end slice indices.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing:
            - `'td_tensor'`: Float64 4D covariate tensor `(n_subjects, n_odes, n_pop_coeffs, n_features)`.
            - `'td_tensor_cols'`: Tuple of MultiIndex column tuples for the covariate tensor.
            - `'padded_y'`: List of 2D numpy arrays of observations padded to continuous evaluation grids.
            - `'time_mask_y'`: List of boolean masks indicating valid observation timepoints.
            - `'unpadded_y_len'`: List of integer lengths for unpadded observations per ODE task.
            - `'time_mask_J'`: List of boolean masks expanded across random effect dimensions.
        """
        jax_bundle_out = {}
        n_pop_e = self.n_population_coeff
        #`n_subj_e` is the diag of omega
        n_subj_e = self.n_subject_level_intercept_sds
        unique_groups = self.unique_groups
        groups_idx = self.y_groups
        y = self.y #PADDED y per ODE
        unpadded_y_len = [len(ode_y) for ode_y in y]
        #`expected_len_out` is the expected number of ODE coeffs sets (the number of subjects)
        expected_len_out =  len(unique_groups)
        time_mask = self.time_mask
        time_mask_y = []
        time_mask_J = []
        #mask_df = []
        padded_y = []
        obs_error_group_idx_add_list = []
        obs_error_group_idx_prop_list = []
        for ode_idx, ode_i_time_mask in enumerate(time_mask):
            ode_i_time_mask_y = np.array(ode_i_time_mask)
            time_mask_y.append(np.copy(ode_i_time_mask_y))

            n_iov = len(getattr(self, "occasion_level_intercept_sds", pd.DataFrame()).columns)
            n_occ_k = getattr(self, "n_occ", 1) if (getattr(self, "occasion_col", None) is not None) else 1
            n_b_total = n_subj_e + n_occ_k * n_iov
            if n_b_total > 0:
                ode_i_time_mask_J = [ode_i_time_mask.reshape((ode_i_time_mask.shape[0], ode_i_time_mask.shape[1], 1)) for n in range(n_b_total)]
                ode_i_time_mask_J = np.array(np.concatenate(ode_i_time_mask_J, axis = 2))
            else:
                ode_i_time_mask_J = np.zeros((*ode_i_time_mask.shape, 0), dtype=bool)
            time_mask_J.append(np.copy(ode_i_time_mask_J))

            err_add = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
            err_prop = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None

            if self.occasion_col is not None and getattr(self, "obs_error_group_idx_add_", None) is not None:
                padded_y.append(np.copy(self.padded_y[ode_idx]))
                obs_error_group_idx_add_list.append(np.copy(self.obs_error_group_idx_add_[ode_idx]))
                obs_error_group_idx_prop_list.append(np.copy(self.obs_error_group_idx_prop_[ode_idx]))
            else:
                ode_i_unique_groups = unique_groups[ode_idx]
                ode_i_global_tp_eval = self.global_tp_eval[ode_idx]
                ode_i_y = y[ode_idx]
                ode_i_groups_idx = groups_idx[ode_idx]
                ode_i_data = self.ode_data[ode_idx]['padded_data']

                mask_df = []
                for row in range(ode_i_time_mask.shape[0]):
                    inner_df = pd.DataFrame()
                    id = ode_i_unique_groups[row]
                    dat = ode_i_time_mask[row]
                    inner_df['mask'] = dat
                    inner_df['id'] = id
                    inner_df['time'] = ode_i_global_tp_eval
                    mask_df.append(inner_df)
                mask_df = pd.concat(mask_df)

                tmp_y = pd.DataFrame()
                tmp_y['y'] = ode_i_y
                tmp_y['id'] = ode_i_groups_idx
                tmp_y['time'] = ode_i_data[self.time_col]
                if err_add is not None and getattr(err_add, "group_by", None) is not None:
                    tmp_y['_grp_add'] = ode_i_data[err_add.group_by].values
                if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                    tmp_y['_grp_prop'] = ode_i_data[err_prop.group_by].values

                masked_y = mask_df.merge(tmp_y, how = 'left', on = ['id', 'time'])
                masked_y['y'] = masked_y['y'].fillna(0.0)
                padded_y.append(np.copy(
                    masked_y['y']
                    .to_numpy()
                    .reshape(len(ode_i_unique_groups), len(ode_i_global_tp_eval))
                    ))

                grid_shape = (len(ode_i_unique_groups), len(ode_i_global_tp_eval))
                if err_add is not None and getattr(err_add, "group_by", None) is not None:
                    enc_add = self.error_group_encoders_.get(ode_idx, {}).get("add", {})
                    mapped_add = masked_y['_grp_add'].map(enc_add).fillna(-1).astype(np.int32).to_numpy()
                    mapped_add[~masked_y['mask'].to_numpy(dtype=bool)] = -1
                    obs_error_group_idx_add_list.append(mapped_add.reshape(grid_shape))
                else:
                    mapped_add = np.where(masked_y['mask'].to_numpy(dtype=bool), 0, -1).astype(np.int32)
                    obs_error_group_idx_add_list.append(mapped_add.reshape(grid_shape))

                if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                    enc_prop = self.error_group_encoders_.get(ode_idx, {}).get("prop", {})
                    mapped_prop = masked_y['_grp_prop'].map(enc_prop).fillna(-1).astype(np.int32).to_numpy()
                    mapped_prop[~masked_y['mask'].to_numpy(dtype=bool)] = -1
                    obs_error_group_idx_prop_list.append(mapped_prop.reshape(grid_shape))
                else:
                    mapped_prop = np.where(masked_y['mask'].to_numpy(dtype=bool), 0, -1).astype(np.int32)
                    obs_error_group_idx_prop_list.append(mapped_prop.reshape(grid_shape))

        self.obs_error_group_idx_add_ = [jnp.asarray(arr, dtype=jnp.int32) for arr in obs_error_group_idx_add_list]
        self.obs_error_group_idx_prop_ = [jnp.asarray(arr, dtype=jnp.int32) for arr in obs_error_group_idx_prop_list]
        jax_bundle_out['obs_error_group_idx_add'] = self.obs_error_group_idx_add_
        jax_bundle_out['obs_error_group_idx_prop'] = self.obs_error_group_idx_prop_

        unpack_names = False
        if unpack_names:
            pop_coeff_names = [i for idx, i in enumerate(init_params) if idx < n_pop_e ]
            start_idx = n_pop_e
            end_idx = start_idx + 1
            sigma_names = [i for idx, i in enumerate(init_params) if idx >= start_idx and idx < end_idx ]
            start_idx = end_idx
            end_idx = start_idx + n_subj_e
            omega_names =   [i for idx, i in enumerate(init_params) if idx >= start_idx and idx < end_idx ]
            start_idx = end_idx
            theta_names = [i for idx, i in enumerate(init_params) if idx >= start_idx ]

        td_tensor, td_tensor_cols = self._build_theta_data_tensor(theta_data, n_pop_e, init_params)
        jax_bundle_out['td_tensor'] = deepcopy(td_tensor)
        jax_bundle_out['td_tensor_cols'] = deepcopy(td_tensor_cols)
        jax_bundle_out['padded_y'] = deepcopy(padded_y)
        jax_bundle_out['time_mask_y'] = deepcopy(time_mask_y)
        jax_bundle_out['unpadded_y_len'] = deepcopy(unpadded_y_len)
        jax_bundle_out['time_mask_J'] = deepcopy(time_mask_J)

        return deepcopy(jax_bundle_out)

    def _build_theta_data_tensor(
        self,
        theta_data: Sequence[Any],
        n_pop_e: int,
        init_params: Union[np.ndarray, Sequence[Any], Dict[str, Any]],
        data: Optional[pd.DataFrame] = None,
        subjects_per_ode: Optional[Sequence[Sequence[Any]]] = None,
        all_occasions: Optional[Sequence[Any]] = None,
    ) -> Tuple[np.ndarray, Tuple[Tuple[str, str], ...]]:
        r"""Construct the covariate design tensor mapping subject/occasion features to population parameters.

        Always constructs a unified 5D tensor of shape `(n_subjects, n_occ, n_odes, n_features, n_pop_coeffs)`
        across occasions `k in range(n_occ)` (where `n_occ = 1` for single-occasion models), and then
        slices down to 4D `(n_subjects, n_odes, n_features, n_pop_coeffs)` via `td_tensor_5d[:, 0, ...]`
        when covariates are occasion-invariant before passing into JAX.
        """
        unique_pop_params = [i[0] for idx, i in enumerate(init_params) if idx < n_pop_e]

        def _build_single_occ_slice(occ_theta_data: Sequence[Any]) -> Tuple[np.ndarray, Tuple[Tuple[str, str], ...]]:
            slice_per_ode = []
            cols_out = ()
            for ode_i_theta_data in occ_theta_data:
                td_df = pd.DataFrame(ode_i_theta_data)
                theta_params = [i[0] for i in pd.DataFrame(td_df).columns]

                # Align covariate features with population parameters, inserting zero-feature
                # placeholders for any parameters without covariate dependencies.
                last_seen_param = None
                new_td_df = td_df.copy()
                for p in unique_pop_params:
                    if p not in np.unique(theta_params):
                        c_new = (p, f'{p}_zero_feature')
                        if last_seen_param is None:
                            insert_idx = 0
                        else:
                            insert_idx_tmp = [idx for idx, i in enumerate(theta_params) if i == last_seen_param]
                            insert_idx = insert_idx_tmp[-1] + 1
                        d_new = np.zeros((td_df.shape[0], 1))
                        old_cols = list(new_td_df.columns)
                        oc_pre = old_cols[:insert_idx]
                        oc_post = old_cols[insert_idx:]
                        new_cols = oc_pre + [c_new] + oc_post
                        new_tmp_pre = new_td_df.copy().to_numpy()[:, :insert_idx]
                        new_tmp_post = new_td_df.to_numpy()[:, insert_idx:]
                        new_tmp = np.concatenate([new_tmp_pre, d_new, new_tmp_post], axis=1)
                        new_td_df = pd.DataFrame(new_tmp, columns=new_cols)
                        theta_params = [i[0] for i in new_td_df.columns]
                    last_seen_param = p

                # Build parameter-isolated slices for 3D stacking per ODE task
                ode_i_td_tensor = []
                for p in unique_pop_params:
                    tmp_df = new_td_df.copy()
                    other_cols = [i for i in tmp_df.columns if i[0] != p]
                    tmp_df[other_cols] = 0.0
                    ode_i_td_tensor.append(tmp_df.to_numpy())
                cols_out = tuple(tmp_df.columns)
                slice_per_ode.append(np.stack(ode_i_td_tensor, axis=2))
            return np.stack(slice_per_ode, axis=1, dtype=np.float64), cols_out

        ivc = self.init_vals_pd_cols
        model_param_dep_vars = self.init_vals_pd.loc[
            (self.init_vals_pd[ivc.population_coeff] == False)
            & (self.init_vals_pd[ivc.model_error] == False),
            :,
        ]
        cov_cols = list(dict.fromkeys(model_param_dep_vars[ivc.model_coeff_dep_var].to_list()))

        if data is None:
            data = getattr(self, "data", None)
        if subjects_per_ode is None:
            subjects_per_ode = getattr(self, "unique_groups", None)
        if all_occasions is None and getattr(self, "occasion_col", None) is not None and data is not None and self.occasion_col in data.columns:
            all_occasions = np.sort(data[self.occasion_col].unique())

        # Static control flow: build per-occasion slices across `all_occasions` when multi-occasion
        # covariates are present; otherwise build a 1-occasion slice from `theta_data`.
        if len(cov_cols) > 0 and all_occasions is not None and len(all_occasions) > 0 and data is not None and subjects_per_ode is not None:
            occ_starts = data.drop_duplicates(subset=[self.groupby_col, self.occasion_col], keep="first")
            keep_occasion_axis = bool(
                getattr(self, "_has_occasion_varying_covariates_", False)
                or (occ_starts.groupby(self.groupby_col, sort=False)[cov_cols].nunique() > 1).any().any()
            )
            subj_baseline_dict = {
                row[self.groupby_col]: row
                for _, row in data.drop_duplicates(subset=[self.groupby_col], keep="first").iterrows()
            }
            first_rows_dict = {
                (row[self.groupby_col], row[self.occasion_col]): row
                for _, row in occ_starts.iterrows()
            }

            td_tensors_per_occ = []
            td_tensor_cols = ()
            for occ in all_occasions:
                occ_subj_data = []
                active_masks_ode = []
                for ode_idx in range(self._n_ode):
                    subjects = subjects_per_ode[ode_idx]
                    rows_list = []
                    act_mask = np.zeros(len(subjects), dtype=bool)
                    for i, subj in enumerate(subjects):
                        row = first_rows_dict.get((subj, occ))
                        if row is not None:
                            act_mask[i] = True
                            rows_list.append({c: float(row[c]) for c in cov_cols})
                        else:
                            # Use subject baseline row when occasion-invariant (`keep_occasion_axis=False`),
                            # or zero out after transformation when occasion-varying (`keep_occasion_axis=True`).
                            base_row = subj_baseline_dict.get(subj)
                            rows_list.append({
                                c: float(base_row[c]) if base_row is not None else 1.0
                                for c in cov_cols
                            })
                    df_occ = pd.DataFrame(rows_list)
                    occ_subj_data.append({
                        'data': df_occ,
                        'padded_data': df_occ,
                        'y': self.dep_var_cols[ode_idx],
                    })
                    active_masks_ode.append(act_mask)

                _, theta_data_list_k = self._unpack_prepare_thetas(model_param_dep_vars, occ_subj_data)
                if keep_occasion_axis:
                    for ode_idx, td_df in enumerate(theta_data_list_k):
                        inactive_rows = ~active_masks_ode[ode_idx]
                        if np.any(inactive_rows):
                            td_df.loc[inactive_rows, :] = 0.0
                theta_data_jax_k = [
                    {col: np.asarray(td_df[col], dtype=np.float64) for col in td_df.columns}
                    for td_df in theta_data_list_k
                ]
                slice_4d, td_tensor_cols = _build_single_occ_slice(theta_data_jax_k)
                td_tensors_per_occ.append(slice_4d)
            td_tensor_5d = np.stack(td_tensors_per_occ, axis=1, dtype=np.float64)
        else:
            keep_occasion_axis = False
            slice_4d, td_tensor_cols = _build_single_occ_slice(theta_data)
            td_tensor_5d = np.stack([slice_4d], axis=1, dtype=np.float64)

        # Post-prep slicing: if covariates are occasion-invariant, slice axis 1 down to 4D
        # `(n_subjects, n_odes, n_features, n_pop_coeffs)` before passing into JAX.
        td_tensor = td_tensor_5d if keep_occasion_axis else td_tensor_5d[:, 0, :, :, :]
        if td_tensor.size == 0:
            td_tensor_cols = ()
        return td_tensor, td_tensor_cols



    @staticmethod
    def _solve_augdyn_generic_ivp_jax_worker(
        y0: Float[Array, "..."],
        args: Float[Array, "n_params"],
        dose_mass: Union[Float[Array, "..."], float],
        next_occ_teval_idx: Optional[Int[Array, "..."]] = None,
        occ_active: Optional[Bool[Array, "..."]] = None,
        tspan: Optional[Float[Array, "2"]] = None,
        teval: Optional[Float[Array, "n_timepoints"]] = None,
        dt0: Optional[float] = None,
        aug_ode_func: Optional[Callable] = None,
        get_initial_state_func: Optional[Callable] = None,
        calc_observable_func: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
        pop_coeff_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
        pop_coeff_w_iov_bi_idx: Optional[Union[Int[Array, "..."], Sequence[int]]] = None,
        reset_state_on_occasion: bool = False,
        testing_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[
        Float[Array, "..."],
        Float[Array, "..."],
        Float[Array, "..."],
        Dict[str, Float[Array, "..."]],
    ]:
        r"""Solve forward ODE trajectory and forward-mode sensitivity equations simultaneously.

        Integrates the coupled physics state $y(t)$ and state sensitivity matrix
        $S(t) = \partial y / \partial \theta$ via Diffrax. Evaluates observable predictions
        and propagates exact sensitivities via the total derivative chain rule:

        $$\frac{d\,\text{Obs}}{d\theta} = \frac{\partial\,\text{Obs}}{\partial y}\,S(t) + \frac{\partial\,\text{Obs}}{\partial\theta}$$

        Scales sensitivities to inter-individual random effects ($\eta$) for FOCE-I optimization:
        $J_{\eta} = J_{\theta} \cdot \theta$.

        Parameters
        ----------
        y0 : Float[Array, "n_states"] or Float[Array, "n_occ n_states"]
            Initial compartment state amounts at $t_0$.
        args : Float[Array, "n_params"]
            True-scale individual pharmacokinetic parameters.
        dose_mass : Union[Float[Array, ""], float, Float[Array, "n_occ"]]
            Administered dose amount(s).
        next_occ_teval_idx : Optional[Int[Array, "n_occ"]], default=None
            Indices into teval where each occasion ends.
        occ_active : Optional[Bool[Array, "n_occ"]], default=None
            Active status flags per occasion.
        tspan : Optional[Float[Array, "2"]], default=None
            Integration interval `[t0, tf]`.
        teval : Optional[Float[Array, "n_timepoints"]], default=None
            Discrete timepoints at which solution states and observables are recorded.
        dt0 : Optional[float], default=None
            Initial step size for adaptive ODE stepping.
        aug_ode_func : Optional[Callable], default=None
            Augmented dynamics ODE function evaluating coupled state and sensitivity vector fields.
        get_initial_state_func : Optional[Callable], default=None
            Computes initial compartment states from doses and parameters.
        calc_observable_func : Optional[Callable], default=None
            Computes observable concentrations/signals from compartment amounts and parameters.
        diffrax_solver : Optional[diffrax.AbstractSolver], default=None
            Diffrax numerical ODE solver instance (e.g. `Kvaerno5`, `Tsit5`).
        diffrax_step_ctrl : Optional[diffrax.AbstractStepSizeController], default=None
            Step size controller (e.g. `PIDController`).
        diffrax_max_steps : Optional[int], default=None
            Maximum integration steps allowed per solve.
        pop_coeff_for_J_idx : Optional[Union[Int[Array, "n_etas"], Sequence[int]]], default=None
            Indices of structural parameters subject to random effects $\eta$.
        pop_coeff_w_iov_bi_idx : Optional[Union[Int[Array, "..."], Sequence[int]]], default=None
            Indices of structural parameters subject to occasion-level random effects $\kappa$.
        reset_state_on_occasion : bool, default=False
            Whether to reset compartment states to zero at occasion boundaries (washout).

        Returns
        -------
        Tuple[Float[Array, "..."], Float[Array, "..."], Float[Array, "..."], Dict[str, Float[Array, "..."]]]
            - `y_trajectory`: Compartment state trajectory across evaluation timepoints.
            - `y_conc_trajectory`: Observable concentration trajectory across time.
            - `J_wrt_theta`: State sensitivity tensor $\partial y / \partial \theta$.
            - `J_conc`: Dictionary with observable Jacobians `J_conc_wrt_eta` and `J_conc_wrt_theta`.
        """
        true_scale_params = args
        _adjoint_override = testing_kwargs.get("adjoint") if isinstance(testing_kwargs, dict) else None
        _diffeq_adjoint_kw = {"adjoint": _adjoint_override} if _adjoint_override is not None else {}

        if y0.ndim == 1:
            # 1. Calculate Initial States (y0) and Initial Sensitivities (S0)
            y0_in = y0
            y0 = get_initial_state_func(true_scale_params, dose_mass, y0_in)
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S0 = S0_func(true_scale_params, dose_mass, y0_in)

            augmented_y0 = (y0, S0)
            ode_term = ODETerm(aug_ode_func)

            # 2. Run the Augmented ODE Solver (Pure Physics + Sensitivities)
            solution = diffeqsolve(
                terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                y0=augmented_y0, args=true_scale_params, max_steps=diffrax_max_steps,
                saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
                **_diffeq_adjoint_kw,
            )

            y_trajectory, J_wrt_theta = solution.ys

            # 3. The Universal Chain Rule Block (The "Magic" Step)
            def compute_observable_and_jacobian(y_t, S_t, params):
                dObs_dy = jax.jacobian(calc_observable_func, argnums=0)(y_t, params)
                dObs_dtheta = jax.jacobian(calc_observable_func, argnums=1)(y_t, params)
                total_J_t = jnp.dot(dObs_dy, S_t) + dObs_dtheta
                obs_val_t = calc_observable_func(y_t, params)
                return obs_val_t, total_J_t

            vmap_obs_jacobian = jax.vmap(compute_observable_and_jacobian, in_axes=(0, 0, None))
            y_conc_trajectory, J_conc_wrt_theta = vmap_obs_jacobian(y_trajectory, J_wrt_theta, true_scale_params)

            # 4. Chain Rule to Eta: d(Obs)/d(eta) = (d(Obs)/d(p_IIV)) * (d(p_IIV)/d(eta))
            J_conc_wrt_p_iiv = J_conc_wrt_theta[:, pop_coeff_for_J_idx]
            dp_deta = true_scale_params[pop_coeff_for_J_idx]
            J_conc_wrt_eta = J_conc_wrt_p_iiv * dp_deta[None, :]

            J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc)

        # Multi-occasion sequential IVP sensitivity solve via local variational dynamics
        n_occ = y0.shape[0]
        n_states = y0.shape[1]
        n_params = true_scale_params.shape[-1]
        n_tau = len(teval)

        n_iiv = len(pop_coeff_for_J_idx) if pop_coeff_for_J_idx is not None else 0
        n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
        has_iov = (n_iov > 0)

        # Compile-time static control flow:
        # Branch 1: Multi-occasion with time-invariant subject parameters (no IOV and 1D `true_scale_params`).
        # Integrates coupled (y, S_theta) directly via `create_aug_dynamics_ode`, avoiding the n_states x n_states
        # fundamental matrix Phi_k and preserving exact solver step-size norms for non-IOV models.
        if not has_iov and true_scale_params.ndim == 1:
            y_base = get_initial_state_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S_base = S0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            ode_term = ODETerm(aug_ode_func)

            def compute_observable_and_jacobian(y_t, S_t, params):
                dObs_dy = jax.jacobian(calc_observable_func, argnums=0)(y_t, params)
                dObs_dtheta = jax.jacobian(calc_observable_func, argnums=1)(y_t, params)
                total_J_t = jnp.dot(dObs_dy, S_t) + dObs_dtheta
                obs_val_t = calc_observable_func(y_t, params)
                return obs_val_t, total_J_t

            vmap_obs_jacobian = jax.vmap(compute_observable_and_jacobian, in_axes=(0, 0, None))

            def scan_step_standard(carry, k):
                y_carry, S_carry = carry
                active = occ_active[k] if occ_active is not None else True

                def solve_active(_):
                    y_with_dose = get_initial_state_func(true_scale_params, dose_mass[k], y0[k])
                    S_with_dose = S0_func(true_scale_params, dose_mass[k], y0[k])
                    # Static compile-time flag: reset states at occasion boundaries (washout) vs continuous carryover.
                    if reset_state_on_occasion:
                        y0_k = y_with_dose
                        S0_k = S_with_dose
                    else:
                        delta_y = y_with_dose - y_base
                        y0_k = y_carry + delta_y
                        delta_S = S_with_dose - S_base
                        S0_k = S_carry + delta_S

                    augmented_y0_k = (y0_k, S0_k)
                    solution = diffeqsolve(
                        terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                        y0=augmented_y0_k, args=true_scale_params, max_steps=diffrax_max_steps,
                        saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
                        **_diffeq_adjoint_kw,
                    )
                    y_traj_k, J_wrt_theta_k = solution.ys
                    y_conc_k, J_conc_wrt_theta_k = vmap_obs_jacobian(y_traj_k, J_wrt_theta_k, true_scale_params)
                    idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
                    next_carry = (y_traj_k[idx], J_wrt_theta_k[idx])
                    return next_carry, (y_traj_k, y_conc_k, J_wrt_theta_k, J_conc_wrt_theta_k)

                def solve_inactive(_):
                    y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
                    y_conc_k = jnp.zeros((n_tau,), dtype=y_carry.dtype)
                    J_wrt_theta_k = jnp.zeros((n_tau, n_states, n_params), dtype=y_carry.dtype)
                    J_conc_wrt_theta_k = jnp.zeros((n_tau, n_params), dtype=y_carry.dtype)
                    return (y_carry, S_carry), (y_traj_k, y_conc_k, J_wrt_theta_k, J_conc_wrt_theta_k)

                return jax.lax.cond(active, solve_active, solve_inactive, operand=None)

            _, (y_trajectories, y_conc_trajectories, J_wrt_thetas, J_conc_wrt_thetas) = jax.lax.scan(
                scan_step_standard, (y_base, S_base), jnp.arange(n_occ)
            )

            y_trajectory = y_trajectories.reshape(n_occ * n_tau, n_states)
            y_conc_trajectory = y_conc_trajectories.reshape(n_occ * n_tau)
            J_wrt_theta = J_wrt_thetas.reshape(n_occ * n_tau, n_states, n_params)
            J_conc_wrt_theta = J_conc_wrt_thetas.reshape(n_occ * n_tau, n_params)

            # Chain Rule to Eta: d(Obs)/d(eta) = (d(Obs)/d(p_IIV)) * (d(p_IIV)/d(eta))
            J_conc_wrt_p_iiv = J_conc_wrt_theta[:, pop_coeff_for_J_idx]
            dp_deta = true_scale_params[pop_coeff_for_J_idx]
            J_conc_wrt_eta = J_conc_wrt_p_iiv * dp_deta[None, :]

            J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc)

        # Branch 2: Multi-occasion with occasion-varying parameters or IOV random effects.
        # Integrates local variational dynamics (y_k, Phi_k, Psi_k) of fixed dimension n_y(1 + n_y + n_p)
        # independent of K, then reconstructs both S_b(t) and J_wrt_theta(t) outside the ODE solver.
        n_b = n_iiv + n_occ * n_iov if has_iov else n_iiv

        ode_term = ODETerm(aug_ode_func)
        eye_states = jnp.eye(n_states, dtype=y0.dtype)
        zeros_psi = jnp.zeros((n_states, n_params), dtype=y0.dtype)
        iiv_idx_arr = jnp.asarray(pop_coeff_for_J_idx, dtype=jnp.int32) if n_iiv > 0 else None
        iov_idx_arr = jnp.asarray(pop_coeff_w_iov_bi_idx, dtype=jnp.int32) if has_iov else None

        def scan_step(carry, k):
            y_carry, S_b_carry, S_theta_carry = carry
            active = occ_active[k] if occ_active is not None else True
            p_k = true_scale_params[k] if true_scale_params.ndim == 2 else true_scale_params
            d_k = dose_mass[k]
            y0_k_in = y0[k]
            w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

            y_init_fn = lambda p: get_initial_state_func(p, d_k, y0_k_in)
            y_base_fn = lambda p: get_initial_state_func(p, 0.0, jnp.zeros(n_states, dtype=y0.dtype))

            def solve_active(_):
                # Assemble D_k = d(theta_k) / d(b) via vectorized scatter
                D_k = jnp.zeros((n_params, n_b), dtype=p_k.dtype)
                if n_iiv > 0:
                    D_k = D_k.at[iiv_idx_arr, jnp.arange(n_iiv)].set(p_k[iiv_idx_arr])
                if has_iov:
                    iov_cols = n_iiv + k * n_iov + jnp.arange(n_iov)
                    D_k = D_k.at[iov_idx_arr, iov_cols].set(p_k[iov_idx_arr])

                y_with_dose = y_init_fn(p_k)
                y_base_k = y_base_fn(p_k)
                y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k

                S_with_dose = jax.jacfwd(y_init_fn)(p_k)
                S_base_k = jax.jacfwd(y_base_fn)(p_k)
                delta_S_p = S_with_dose - w_k * S_base_k
                S0_b_k = w_k * S_b_carry + delta_S_p @ D_k
                # Chain rule d(p_k)/d(theta_log,k) = diag(p_k) applied per occasion k
                # so state sensitivities carried across occasion boundaries preserve
                # each occasion's own true-scale derivative dp_k/d(theta_log,k).
                S0_theta_k = w_k * S_theta_carry + delta_S_p * p_k[None, :]

                augmented_y0_k = (y0_k, eye_states, zeros_psi)
                solution = diffeqsolve(
                    terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                    y0=augmented_y0_k, args=p_k, max_steps=diffrax_max_steps,
                    saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
                    **_diffeq_adjoint_kw,
                )
                y_traj_k, Phi_k, Psi_k = solution.ys

                # Reconstruct sensitivity trajectories from fundamental matrix Phi_k and local sensitivity Psi_k
                # applying the chain rule d(p_k)/d(b) = D_k and d(p_k)/d(theta_log,k) = diag(p_k).
                S_b_traj_k = jnp.einsum('tij,jk->tik', Phi_k, S0_b_k) + jnp.einsum('tip,pk->tik', Psi_k, D_k)
                J_wrt_theta_k = jnp.einsum('tij,jp->tip', Phi_k, S0_theta_k) + Psi_k * p_k[None, None, :]

                # Observable concentration and Jacobians via total derivative chain rule:
                # dObs/d(b) = (dObs/dy)(dy/db) + (dObs/dp_k)(dp_k/db)
                # dObs/d(theta_log,k) = (dObs/dy)(dy/d(theta_log,k)) + (dObs/dp_k)(dp_k/d(theta_log,k))
                def compute_obs_k(y_t, S_b_t, S_theta_t):
                    dObs_dy = jax.jacobian(calc_observable_func, argnums=0)(y_t, p_k)
                    dObs_dp = jax.jacobian(calc_observable_func, argnums=1)(y_t, p_k)
                    J_b_t = dObs_dy @ S_b_t + dObs_dp @ D_k
                    J_theta_t = dObs_dy @ S_theta_t + dObs_dp * p_k
                    obs_val_t = calc_observable_func(y_t, p_k)
                    return obs_val_t, J_b_t, J_theta_t

                y_conc_k, J_b_k, J_conc_wrt_theta_k = jax.vmap(compute_obs_k)(y_traj_k, S_b_traj_k, J_wrt_theta_k)
                idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
                next_carry = (y_traj_k[idx], S_b_traj_k[idx], J_wrt_theta_k[idx])
                return next_carry, (y_traj_k, y_conc_k, J_wrt_theta_k, J_b_k, J_conc_wrt_theta_k)

            def solve_inactive(_):
                y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
                y_conc_k = jnp.zeros((n_tau,), dtype=y_carry.dtype)
                J_wrt_theta_k = jnp.zeros((n_tau, n_states, n_params), dtype=y_carry.dtype)
                J_b_k = jnp.zeros((n_tau, n_b), dtype=y_carry.dtype)
                J_conc_wrt_theta_k = jnp.zeros((n_tau, n_params), dtype=y_carry.dtype)
                return (y_carry, S_b_carry, S_theta_carry), (y_traj_k, y_conc_k, J_wrt_theta_k, J_b_k, J_conc_wrt_theta_k)

            return jax.lax.cond(active, solve_active, solve_inactive, operand=None)

        p0 = true_scale_params[0] if true_scale_params.ndim == 2 else true_scale_params
        y_base_0 = get_initial_state_func(p0, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
        S_b_base_0 = jnp.zeros((n_states, n_b), dtype=y0.dtype)
        S_theta_base_0 = jnp.zeros((n_states, n_params), dtype=y0.dtype)

        _, (y_trajectories, y_conc_trajectories, J_wrt_thetas, J_b_trajectories, J_conc_wrt_thetas) = jax.lax.scan(
            scan_step, (y_base_0, S_b_base_0, S_theta_base_0), jnp.arange(n_occ)
        )

        y_trajectory = y_trajectories.reshape(n_occ * n_tau, n_states)
        y_conc_trajectory = y_conc_trajectories.reshape(n_occ * n_tau)
        J_wrt_theta = J_wrt_thetas.reshape(n_occ * n_tau, n_states, n_params)
        J_conc_wrt_eta = J_b_trajectories.reshape(n_occ * n_tau, n_b)
        J_conc_wrt_theta = J_conc_wrt_thetas.reshape(n_occ * n_tau, n_params)
        J_conc = {
            'J_conc_wrt_eta': J_conc_wrt_eta,
            'J_conc_wrt_theta': J_conc_wrt_theta,
        }
        return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc)


    @staticmethod
    def _perturb_true_scale_params(
        true_scale_params: Float[Array, "n_params"],
        fd_eps: float = 1e-5,
        fd_param_scale: Literal["log", "true"] = "log",
        scale_fd_step: bool = True,
    ) -> Tuple[Float[Array, "2_n_params n_params"], Float[Array, "n_params"], Float[Array, "n_params"]]:
        """Build central-FD perturbations around positive parameters and return true/log spans."""
        n_params = true_scale_params.shape[-1]
        eye_p = jnp.eye(n_params, dtype=true_scale_params.dtype)
        if fd_param_scale == "true":
            h_w = (
                fd_eps * jnp.maximum(jnp.abs(true_scale_params), 1.0)
                if scale_fd_step
                else fd_eps * jnp.maximum(jnp.abs(true_scale_params), 1e-12)
            )
            p_plus = jnp.maximum(true_scale_params[None, :] + h_w[:, None] * eye_p, 1e-12)
            p_minus = jnp.maximum(true_scale_params[None, :] - h_w[:, None] * eye_p, 1e-12)
            span_true = jnp.maximum(jnp.diag(p_plus - p_minus), 1e-30)
            span_log = span_true / jnp.maximum(jnp.abs(true_scale_params), 1e-30)
        else:
            p_plus = true_scale_params[None, :] * jnp.exp(fd_eps * eye_p)
            p_minus = true_scale_params[None, :] * jnp.exp(-fd_eps * eye_p)
            span_log = jnp.full((n_params,), 2.0 * fd_eps, dtype=true_scale_params.dtype)
            span_true = span_log * jnp.maximum(jnp.abs(true_scale_params), 1e-30)
        p_all = jnp.concatenate([p_plus, p_minus], axis=0)
        return p_all, span_true, span_log

    @staticmethod
    def _eval_obs_sens_2nd_trajectory(
        y_trajectory: Float[Array, "T n_states"],
        J_wrt_theta: Float[Array, "T n_states n_params"],
        Q_wrt_theta: Float[Array, "T n_states n_params n_params"],
        true_scale_params: Float[Array, "n_params"],
        calc_observable_func: Callable,
        iiv_idx: Int[Array, "n_etas"],
        obs_active_mask: Optional[Bool[Array, "T"]] = None,
    ) -> Tuple[
        Float[Array, "T"],
        Dict[str, Float[Array, "..."]],
        Dict[str, Float[Array, "..."]],
    ]:
        """Project state-level 0th..2nd sensitivity trajectories onto log-scale observable jets."""
        n_iiv = iiv_idx.shape[0]

        def compute_obs_sens_2nd(y_t, S_t, Q_t, params):
            h = lambda y_in, p_in: calc_observable_func(y_in, p_in)
            dh_dy = jax.jacobian(h, argnums=0)(y_t, params)
            dh_dp = jax.jacobian(h, argnums=1)(y_t, params)
            total_J_theta = jnp.dot(dh_dy, S_t) + dh_dp

            H_yy = jax.hessian(h, argnums=0)(y_t, params)
            H_yp = jax.jacobian(jax.jacobian(h, argnums=0), argnums=1)(y_t, params)
            H_pp = jax.hessian(h, argnums=1)(y_t, params)

            term_Q = jnp.einsum('j,jpq->pq', dh_dy, Q_t)
            term_yy = S_t.T @ H_yy @ S_t
            term_yp = S_t.T @ H_yp
            H_thetatheta = term_Q + term_yy + term_yp + term_yp.T + H_pp

            obs_val_t = h(y_t, params)

            # Chain rule to log-parameters (Subtlety A):
            # theta_p = exp(phi_p) => d(theta_p)/d(phi_p) = theta_p, d2(theta_p)/d(phi_p)2 = theta_p
            p_iiv = params[iiv_idx]
            J_eta_t = total_J_theta[iiv_idx] * p_iiv
            J_theta_log_t = total_J_theta * params

            H_bb_t = H_thetatheta[jnp.ix_(iiv_idx, iiv_idx)] * (p_iiv[:, None] * p_iiv[None, :])
            H_eta_eta_t = H_bb_t + jnp.diag(total_J_theta[iiv_idx] * p_iiv)

            H_btheta_t = H_thetatheta[iiv_idx, :] * (p_iiv[:, None] * params[None, :])
            H_eta_theta_t = H_btheta_t.at[jnp.arange(n_iiv), iiv_idx].add(total_J_theta[iiv_idx] * p_iiv)
            H_theta_theta_t = H_thetatheta * (params[:, None] * params[None, :]) + jnp.diag(total_J_theta * params)

            return obs_val_t, J_eta_t, J_theta_log_t, H_eta_eta_t, H_eta_theta_t, H_theta_theta_t

        y_conc_traj, J_eta, J_th_log, H_eta, H_eta_th, H_th = jax.vmap(
            compute_obs_sens_2nd, in_axes=(0, 0, 0, None)
        )(y_trajectory, J_wrt_theta, Q_wrt_theta, true_scale_params)

        if obs_active_mask is not None:
            y_conc_traj = jnp.where(obs_active_mask, y_conc_traj, 0.0)
            J_eta = jnp.where(obs_active_mask[:, None], J_eta, 0.0)
            J_th_log = jnp.where(obs_active_mask[:, None], J_th_log, 0.0)
            H_eta = jnp.where(obs_active_mask[:, None, None], H_eta, 0.0)
            H_eta_th = jnp.where(obs_active_mask[:, None, None], H_eta_th, 0.0)
            H_th = jnp.where(obs_active_mask[:, None, None], H_th, 0.0)

        J_conc = {'J_conc_wrt_eta': J_eta, 'J_conc_wrt_theta': J_th_log}
        H_conc = {'H_conc_wrt_eta': H_eta, 'H_conc_wrt_eta_theta': H_eta_th, 'H_conc_wrt_theta': H_th}
        return y_conc_traj, J_conc, H_conc

    @staticmethod
    def _solve_2ndorder_augdyn_generic_ivp_jax_worker(
        y0: Float[Array, "..."],
        args: Float[Array, "n_params"],
        dose_mass: Union[Float[Array, "..."], float],
        next_occ_teval_idx: Optional[Int[Array, "..."]] = None,
        occ_active: Optional[Bool[Array, "..."]] = None,
        tspan: Optional[Float[Array, "2"]] = None,
        teval: Optional[Float[Array, "n_timepoints"]] = None,
        dt0: Optional[float] = None,
        aug_ode_func: Optional[Callable] = None,
        get_initial_state_func: Optional[Callable] = None,
        calc_observable_func: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
        pop_coeff_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
        pop_coeff_w_iov_bi_idx: Optional[Union[Int[Array, "..."], Sequence[int]]] = None,
        reset_state_on_occasion: bool = False,
        testing_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[
        Float[Array, "..."],
        Float[Array, "..."],
        Float[Array, "..."],
        Dict[str, Float[Array, "..."]],
        Dict[str, Float[Array, "..."]],
    ]:
        r"""Solve forward ODE trajectory and forward-mode 1st and 2nd-order sensitivity equations.

        Integrates coupled state $y(t)$, 1st-order sensitivity $S(t) = \partial y/\partial\theta$,
        and 2nd-order sensitivity $Q(t) = \partial^2 y/\partial\theta^2$ via Diffrax (when
        ``jet_mode="analytic"``) or approximates $Q(t)$ via central finite differences over 1st-order
        solves (when ``jet_mode="anchored_fd"`` for non-IOV models).
        Evaluates observable predictions and computes observable Hessian tensors including Subtlety A
        (the log-parameter diagonal curvature correction $\sum_p J_{\theta, p} \partial^2 \theta_p / \partial \phi_r \partial \phi_s$).

        Returns
        -------
        Tuple of (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc)
        """
        true_scale_params = args
        n_iiv = len(pop_coeff_for_J_idx) if pop_coeff_for_J_idx is not None else 0
        iiv_idx = jnp.asarray(pop_coeff_for_J_idx, dtype=jnp.int32) if n_iiv > 0 else jnp.array([], dtype=jnp.int32)
        jet_mode = kwargs.get("jet_mode", "analytic")
        n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
        has_iov = (n_iov > 0)
        is_non_iov = (y0.ndim == 1) or (not has_iov and true_scale_params.ndim == 1)

        if is_non_iov and jet_mode == "anchored_fd":
            aug_1st_ode_func = kwargs.get("aug_1st_ode_func")
            if aug_1st_ode_func is None and kwargs.get("ode_func") is not None:
                aug_1st_ode_func = create_aug_dynamics_ode(kwargs["ode_func"])
            if aug_1st_ode_func is None:
                raise ValueError(
                    "Non-IOV 2nd-order anchored_fd requires `aug_1st_ode_func` or `ode_func`."
                )
            n_params = true_scale_params.shape[-1]
            fd_eps = float(kwargs.get("fd_eps", 1e-5)) #better to resolve this during class init
            fd_param_scale = kwargs.get("fd_param_scale", "log")
            scale_fd_step = bool(kwargs.get("scale_fd_step", True))

            def _solve_1st(p_vec):
                return CompartmentalModel._solve_augdyn_generic_ivp_jax_worker(
                    y0=y0,
                    args=p_vec,
                    dose_mass=dose_mass,
                    next_occ_teval_idx=next_occ_teval_idx,
                    occ_active=occ_active,
                    tspan=tspan,
                    teval=teval,
                    dt0=dt0,
                    aug_ode_func=aug_1st_ode_func,
                    get_initial_state_func=get_initial_state_func,
                    calc_observable_func=calc_observable_func,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl=diffrax_step_ctrl,
                    diffrax_max_steps=diffrax_max_steps,
                    pop_coeff_for_J_idx=pop_coeff_for_J_idx,
                    pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                    reset_state_on_occasion=reset_state_on_occasion,
                )

            y_trajectory, _, J_wrt_theta, _ = _solve_1st(true_scale_params)
            p_all, span_true, _ = CompartmentalModel._perturb_true_scale_params(
                true_scale_params,
                fd_eps=fd_eps,
                fd_param_scale=fd_param_scale,
                scale_fd_step=scale_fd_step,
            )
            all_S = jax.vmap(lambda p_vec: _solve_1st(p_vec)[2])(p_all)
            diff_S = all_S[:n_params] - all_S[n_params:]
            Q_raw = jnp.transpose(diff_S / span_true[:, None, None, None], (1, 2, 3, 0))
            Q_wrt_theta = 0.5 * (Q_raw + jnp.swapaxes(Q_raw, -2, -1))
            obs_active_mask = (
                jnp.repeat(occ_active, len(teval))
                if (y0.ndim > 1 and occ_active is not None)
                else None
            )
            y_conc_trajectory, J_conc, H_conc = CompartmentalModel._eval_obs_sens_2nd_trajectory(
                y_trajectory=y_trajectory,
                J_wrt_theta=J_wrt_theta,
                Q_wrt_theta=Q_wrt_theta,
                true_scale_params=true_scale_params,
                calc_observable_func=calc_observable_func,
                iiv_idx=iiv_idx,
                obs_active_mask=obs_active_mask,
            )
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc)

        if y0.ndim == 1:
            # 1. Calculate Initial States (y0), 1st Sensitivities (S0), and 2nd Sensitivities (Q0)
            y0_in = y0
            y0 = get_initial_state_func(true_scale_params, dose_mass, y0_in)
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S0 = S0_func(true_scale_params, dose_mass, y0_in)
            Q0_func = jax.jacfwd(S0_func, argnums=0)
            Q0 = Q0_func(true_scale_params, dose_mass, y0_in)

            augmented_y0 = (y0, S0, Q0)
            ode_term = ODETerm(aug_ode_func)

            # 2. Run the 2nd-Order Augmented ODE Solver
            solution = diffeqsolve(
                terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                y0=augmented_y0, args=true_scale_params, max_steps=diffrax_max_steps,
                saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
            )

            y_trajectory, J_wrt_theta, Q_wrt_theta = solution.ys
            y_conc_trajectory, J_conc, H_conc = CompartmentalModel._eval_obs_sens_2nd_trajectory(
                y_trajectory=y_trajectory,
                J_wrt_theta=J_wrt_theta,
                Q_wrt_theta=Q_wrt_theta,
                true_scale_params=true_scale_params,
                calc_observable_func=calc_observable_func,
                iiv_idx=iiv_idx,
            )
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc)

        # Multi-occasion sequential IVP sensitivity solve
        n_occ = y0.shape[0]
        n_states = y0.shape[1]
        n_params = true_scale_params.shape[-1]
        n_tau = len(teval)

        if not has_iov and true_scale_params.ndim == 1:
            y_base = get_initial_state_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S_base = S0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            Q0_func = jax.jacfwd(S0_func, argnums=0)
            Q_base = Q0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            ode_term = ODETerm(aug_ode_func)

            def scan_step_standard_2nd(carry, k):
                y_carry, S_carry, Q_carry = carry
                active = occ_active[k] if occ_active is not None else True

                def solve_active(_):
                    y_with_dose = get_initial_state_func(true_scale_params, dose_mass[k], y0[k])
                    S_with_dose = S0_func(true_scale_params, dose_mass[k], y0[k])
                    Q_with_dose = Q0_func(true_scale_params, dose_mass[k], y0[k])
                    if reset_state_on_occasion:
                        y0_k = y_with_dose
                        S0_k = S_with_dose
                        Q0_k = Q_with_dose
                    else:
                        delta_y = y_with_dose - y_base
                        y0_k = y_carry + delta_y
                        delta_S = S_with_dose - S_base
                        S0_k = S_carry + delta_S
                        delta_Q = Q_with_dose - Q_base
                        Q0_k = Q_carry + delta_Q

                    augmented_y0_k = (y0_k, S0_k, Q0_k)
                    solution = diffeqsolve(
                        terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                        y0=augmented_y0_k, args=true_scale_params, max_steps=diffrax_max_steps,
                        saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
                    )
                    y_traj_k, J_wrt_theta_k, Q_wrt_theta_k = solution.ys
                    y_conc_k, J_conc_k, H_conc_k = CompartmentalModel._eval_obs_sens_2nd_trajectory(
                        y_trajectory=y_traj_k,
                        J_wrt_theta=J_wrt_theta_k,
                        Q_wrt_theta=Q_wrt_theta_k,
                        true_scale_params=true_scale_params,
                        calc_observable_func=calc_observable_func,
                        iiv_idx=iiv_idx,
                    )
                    idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
                    next_carry = (y_traj_k[idx], J_wrt_theta_k[idx], Q_wrt_theta_k[idx])
                    return next_carry, (
                        y_traj_k,
                        y_conc_k,
                        J_wrt_theta_k,
                        J_conc_k['J_conc_wrt_eta'],
                        J_conc_k['J_conc_wrt_theta'],
                        H_conc_k['H_conc_wrt_eta'],
                        H_conc_k['H_conc_wrt_eta_theta'],
                        H_conc_k['H_conc_wrt_theta'],
                    )

                def solve_inactive(_):
                    y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
                    y_conc_k = jnp.zeros((n_tau,), dtype=y_carry.dtype)
                    J_wrt_theta_k = jnp.zeros((n_tau, n_states, n_params), dtype=y_carry.dtype)
                    J_conc_wrt_eta_k = jnp.zeros((n_tau, n_iiv), dtype=y_carry.dtype)
                    J_conc_wrt_theta_k = jnp.zeros((n_tau, n_params), dtype=y_carry.dtype)
                    H_conc_wrt_eta_k = jnp.zeros((n_tau, n_iiv, n_iiv), dtype=y_carry.dtype)
                    H_conc_wrt_eta_theta_k = jnp.zeros((n_tau, n_iiv, n_params), dtype=y_carry.dtype)
                    H_conc_wrt_theta_k = jnp.zeros((n_tau, n_params, n_params), dtype=y_carry.dtype)
                    return (y_carry, S_carry, Q_carry), (y_traj_k, y_conc_k, J_wrt_theta_k, J_conc_wrt_eta_k, J_conc_wrt_theta_k, H_conc_wrt_eta_k, H_conc_wrt_eta_theta_k, H_conc_wrt_theta_k)

                return jax.lax.cond(active, solve_active, solve_inactive, operand=None)

            _, (y_trajs, y_concs, J_thetas, J_etas, J_th_logs, H_etas, H_eta_thetas, H_thetas) = jax.lax.scan(
                scan_step_standard_2nd, (y_base, S_base, Q_base), jnp.arange(n_occ)
            )

            y_trajectory = y_trajs.reshape(n_occ * n_tau, n_states)
            y_conc_trajectory = y_concs.reshape(n_occ * n_tau)
            J_wrt_theta = J_thetas.reshape(n_occ * n_tau, n_states, n_params)
            J_conc_wrt_eta = J_etas.reshape(n_occ * n_tau, n_iiv)
            J_conc_wrt_theta = J_th_logs.reshape(n_occ * n_tau, n_params)
            H_conc_wrt_eta = H_etas.reshape(n_occ * n_tau, n_iiv, n_iiv)
            H_conc_wrt_eta_theta = H_eta_thetas.reshape(n_occ * n_tau, n_iiv, n_params)
            H_conc_wrt_theta = H_thetas.reshape(n_occ * n_tau, n_params, n_params)

            J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
            H_conc = {'H_conc_wrt_eta': H_conc_wrt_eta, 'H_conc_wrt_eta_theta': H_conc_wrt_eta_theta, 'H_conc_wrt_theta': H_conc_wrt_theta}
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc)

        return solve_compositional_2ndorder_ivp_worker(
            y0=y0,
            args=true_scale_params,
            dose_mass=dose_mass,
            next_occ_teval_idx=next_occ_teval_idx,
            occ_active=occ_active,
            tspan=tspan,
            teval=teval,
            dt0=dt0,
            comp_1st_ode_func=kwargs.get("comp_1st_ode_func"),
            comp_2nd_ode_func=kwargs.get("comp_2nd_ode_func"),
            get_initial_state_func=get_initial_state_func,
            calc_observable_func=calc_observable_func,
            diffrax_solver=diffrax_solver,
            diffrax_step_ctrl=diffrax_step_ctrl,
            diffrax_max_steps=diffrax_max_steps,
            pop_coeff_for_J_idx=pop_coeff_for_J_idx,
            pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
            reset_state_on_occasion=reset_state_on_occasion,
            occ_varying_theta=kwargs.get("occ_varying_theta", False),
            jet_mode=jet_mode,
            fd_eps=kwargs.get("fd_eps", 1e-5),
            scale_fd_step=kwargs.get("scale_fd_step", True),
        )


    @staticmethod
    def _solve_3rdorder_augdyn_generic_ivp_jax_worker(
        y0: Float[Array, "..."],
        args: Float[Array, "n_params"],
        dose_mass: Union[Float[Array, "..."], float],
        next_occ_teval_idx: Optional[Int[Array, "..."]] = None,
        occ_active: Optional[Bool[Array, "..."]] = None,
        tspan: Optional[Float[Array, "2"]] = None,
        teval: Optional[Float[Array, "n_timepoints"]] = None,
        dt0: Optional[float] = None,
        aug_ode_func: Optional[Callable] = None,
        get_initial_state_func: Optional[Callable] = None,
        calc_observable_func: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
        pop_coeff_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
        pop_coeff_w_iov_bi_idx: Optional[Union[Int[Array, "..."], Sequence[int]]] = None,
        reset_state_on_occasion: bool = False,
        testing_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[
        Float[Array, "..."],
        Float[Array, "..."],
        Float[Array, "..."],
        Dict[str, Float[Array, "..."]],
        Dict[str, Float[Array, "..."]],
        Dict[str, Float[Array, "..."]],
    ]:
        r"""Solve forward ODE trajectory and forward-mode 1st, 2nd, and 3rd-order sensitivity equations.

        Integrates coupled state $y(t)$, 1st-order sensitivity $S(t) = \partial y/\partial\theta$,
        2nd-order sensitivity $Q(t) = \partial^2 y/\partial\theta^2$, and 3rd-order sensitivity
        $\mathcal{T}(t) = \partial^3 y/\partial\theta^3$ via Diffrax.
        Evaluates observable predictions and computes observable tensors via Two-Step Faà di Bruno
        projection to log-parameters.

        Returns
        -------
        Tuple of (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc, T_conc)
        """
        true_scale_params = args
        n_params = true_scale_params.shape[-1]
        n_iiv = len(pop_coeff_for_J_idx) if pop_coeff_for_J_idx is not None else 0
        iiv_idx = jnp.asarray(pop_coeff_for_J_idx, dtype=jnp.int32) if n_iiv > 0 else jnp.array([], dtype=jnp.int32)
        jet_mode = kwargs.get("jet_mode", "analytic")
        n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
        has_iov = (n_iov > 0)
        is_non_iov = (y0.ndim == 1) or (not has_iov and true_scale_params.ndim == 1)

        if is_non_iov and jet_mode == "anchored_fd":
            aug_2nd_ode_func = kwargs.get("aug_2nd_ode_func")
            if aug_2nd_ode_func is None and kwargs.get("ode_func") is not None:
                aug_2nd_ode_func = create_2ndorder_aug_dynamics_ode(kwargs["ode_func"])
            if aug_2nd_ode_func is None:
                raise ValueError(
                    "Non-IOV 3rd-order anchored_fd requires `aug_2nd_ode_func` or `ode_func`."
                )
            fd_eps = float(kwargs.get("fd_eps", 1e-5))
            fd_param_scale = kwargs.get("fd_param_scale", "log")
            scale_fd_step = bool(kwargs.get("scale_fd_step", True))

            def _solve_2nd(p_vec):
                return CompartmentalModel._solve_2ndorder_augdyn_generic_ivp_jax_worker(
                    y0=y0,
                    args=p_vec,
                    dose_mass=dose_mass,
                    next_occ_teval_idx=next_occ_teval_idx,
                    occ_active=occ_active,
                    tspan=tspan,
                    teval=teval,
                    dt0=dt0,
                    aug_ode_func=aug_2nd_ode_func,
                    get_initial_state_func=get_initial_state_func,
                    calc_observable_func=calc_observable_func,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl=diffrax_step_ctrl,
                    diffrax_max_steps=diffrax_max_steps,
                    pop_coeff_for_J_idx=pop_coeff_for_J_idx,
                    pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                    reset_state_on_occasion=reset_state_on_occasion,
                    jet_mode="analytic",
                )

            y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc = _solve_2nd(true_scale_params)
            p_all, _, span_log = CompartmentalModel._perturb_true_scale_params(
                true_scale_params,
                fd_eps=fd_eps,
                fd_param_scale=fd_param_scale,
                scale_fd_step=scale_fd_step,
            )
            all_H = jax.vmap(lambda p_vec: _solve_2nd(p_vec)[4]["H_conc_wrt_theta"])(p_all)
            diff_H = all_H[:n_params] - all_H[n_params:]
            T_zzz_raw = jnp.transpose(diff_H / span_log[:, None, None, None], (1, 2, 3, 0))
            T_zzz = (T_zzz_raw + jnp.swapaxes(T_zzz_raw, -2, -1) + jnp.swapaxes(T_zzz_raw, -3, -1)) / 3.0
            target_shape_y = y_conc_trajectory.shape[0]
            if n_iiv > 0:
                T_eta = T_zzz[:, iiv_idx[:, None, None], iiv_idx[None, :, None], iiv_idx[None, None, :]]
                T_eta_eta_theta = T_zzz[:, iiv_idx[:, None], iiv_idx[None, :], :]
                T_eta_theta_theta = T_zzz[:, iiv_idx, :, :]
            else:
                T_eta = jnp.zeros((target_shape_y, 0, 0, 0), dtype=T_zzz.dtype)
                T_eta_eta_theta = jnp.zeros((target_shape_y, 0, 0, n_params), dtype=T_zzz.dtype)
                T_eta_theta_theta = jnp.zeros((target_shape_y, 0, n_params, n_params), dtype=T_zzz.dtype)
            T_conc = {
                'T_conc_wrt_eta': T_eta,
                'T_conc_wrt_eta_eta_theta': T_eta_eta_theta,
                'T_conc_wrt_eta_theta_theta': T_eta_theta_theta,
                'T_conc_wrt_theta': T_zzz,
            }
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc, T_conc)

        if y0.ndim == 1:
            # 1. Calculate Initial States (y0), 1st (S0), 2nd (Q0), and 3rd Sensitivities (T0)
            y0_in = y0
            y0_init = get_initial_state_func(true_scale_params, dose_mass, y0_in)
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S0_init = S0_func(true_scale_params, dose_mass, y0_in)
            Q0_func = jax.jacfwd(S0_func, argnums=0)
            Q0_init = Q0_func(true_scale_params, dose_mass, y0_in)
            T0_func = jax.jacfwd(Q0_func, argnums=0)
            T0_init = T0_func(true_scale_params, dose_mass, y0_in)

            augmented_y0 = (y0_init, S0_init, Q0_init, T0_init)
            ode_term = ODETerm(aug_ode_func)

            # 2. Run the 3rd-Order Augmented ODE Solver
            solution = diffeqsolve(
                terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                y0=augmented_y0, args=true_scale_params, max_steps=diffrax_max_steps,
                saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
            )

            y_trajectory, J_wrt_theta, Q_wrt_theta, T_wrt_theta = solution.ys

            # 3. Universal 3rd-Order Chain Rule & Faà di Bruno Projection Block
            def compute_obs_sens_3rd(y_t, S_t, Q_t, T_t, params):
                eye_p = jnp.eye(n_params, dtype=params.dtype)
                eye2 = eye_p
                eye3 = jnp.einsum('pq,pw->pqw', eye2, eye2)

                def F1(y_, s_p, p_, e_p):
                    return jax.jvp(lambda y_in, p_in: calc_observable_func(y_in, p_in), (y_, p_), (s_p, e_p))[1]

                def F2(y_, s_p, s_q, q_pq, p_, e_p, e_q):
                    return jax.jvp(lambda y_in, sp_in, p_in: F1(y_in, sp_in, p_in, e_p),
                                   (y_, s_p, p_), (s_q, q_pq, e_q))[1]

                def F3(y_, s_p, s_q, q_pq, params_, e_p, e_q, s_w, q_pw, q_qw, t_pqw, e_w):
                    def f2_wrapped(y_in, sp_in, sq_in, qpq_in, p_in):
                        return F2(y_in, sp_in, sq_in, qpq_in, p_in, e_p, e_q)
                    return jax.jvp(
                        f2_wrapped,
                        (y_, s_p, s_q, q_pq, params_),
                        (s_w, q_pw, q_qw, t_pqw, e_w)
                    )[1]

                obs_val_t = calc_observable_func(y_t, params)

                s_cols = jnp.moveaxis(S_t, -1, 0)
                J_true = jax.vmap(lambda s_p, e_p: F1(y_t, s_p, params, e_p))(s_cols, eye_p)

                def compute_H_row(p_idx):
                    e_p = eye_p[p_idx]
                    s_p = S_t[:, p_idx]
                    def compute_H_elem(q_idx):
                        e_q = eye_p[q_idx]
                        s_q = S_t[:, q_idx]
                        q_pq = Q_t[:, p_idx, q_idx]
                        return F2(y_t, s_p, s_q, q_pq, params, e_p, e_q)
                    return jax.vmap(compute_H_elem)(jnp.arange(n_params))

                H_true = jax.vmap(compute_H_row)(jnp.arange(n_params))

                def compute_T_matrix(p_idx):
                    e_p = eye_p[p_idx]
                    s_p = S_t[:, p_idx]
                    def compute_T_row(q_idx):
                        e_q = eye_p[q_idx]
                        s_q = S_t[:, q_idx]
                        q_pq = Q_t[:, p_idx, q_idx]
                        def compute_T_elem(w_idx):
                            e_w = eye_p[w_idx]
                            s_w = S_t[:, w_idx]
                            q_pw = Q_t[:, p_idx, w_idx]
                            q_qw = Q_t[:, q_idx, w_idx]
                            t_pqw = T_t[:, p_idx, q_idx, w_idx]
                            return F3(y_t, s_p, s_q, q_pq, params, e_p, e_q, s_w, q_pw, q_qw, t_pqw, e_w)
                        return jax.vmap(compute_T_elem)(jnp.arange(n_params))
                    return jax.vmap(compute_T_row)(jnp.arange(n_params))

                T_true = jax.vmap(compute_T_matrix)(jnp.arange(n_params))

                # Faà di Bruno Projection to log-scale z = ln(params)
                J_tilde = J_true * params
                H_tilde = H_true * params[:, None] * params[None, :]
                T_tilde = T_true * params[:, None, None] * params[None, :, None] * params[None, None, :]

                J_z = J_tilde
                H_zz = H_tilde + jnp.diag(J_tilde)
                T_zzz = (
                    T_tilde
                    + eye2[:, :, None] * H_tilde[:, None, :]
                    + eye2[:, None, :] * H_tilde[:, :, None]
                    + eye2[None, :, :] * H_tilde[:, :, None]
                    + eye3 * J_tilde[:, None, None]
                )

                if n_iiv > 0:
                    J_eta_t = J_z[iiv_idx]
                    H_eta_eta_t = H_zz[jnp.ix_(iiv_idx, iiv_idx)]
                    H_eta_theta_t = H_zz[iiv_idx, :]
                    T_eta_t = T_zzz[jnp.ix_(iiv_idx, iiv_idx, iiv_idx)]
                    T_eta_eta_theta_t = T_zzz[jnp.ix_(iiv_idx, iiv_idx)]
                    T_eta_theta_theta_t = T_zzz[iiv_idx, :, :]
                else:
                    J_eta_t = jnp.zeros((0,), dtype=params.dtype)
                    H_eta_eta_t = jnp.zeros((0, 0), dtype=params.dtype)
                    H_eta_theta_t = jnp.zeros((0, n_params), dtype=params.dtype)
                    T_eta_t = jnp.zeros((0, 0, 0), dtype=params.dtype)
                    T_eta_eta_theta_t = jnp.zeros((0, 0, n_params), dtype=params.dtype)
                    T_eta_theta_theta_t = jnp.zeros((0, n_params, n_params), dtype=params.dtype)

                J_theta_log_t = J_z
                H_theta_theta_t = H_zz
                T_theta_t = T_zzz

                return (
                    obs_val_t,
                    J_eta_t,
                    J_theta_log_t,
                    H_eta_eta_t,
                    H_eta_theta_t,
                    H_theta_theta_t,
                    T_eta_t,
                    T_eta_eta_theta_t,
                    T_eta_theta_theta_t,
                    T_theta_t,
                )

            vmap_obs_sens = jax.vmap(compute_obs_sens_3rd, in_axes=(0, 0, 0, 0, None))
            (
                y_conc_trajectory,
                J_conc_wrt_eta,
                J_conc_wrt_theta,
                H_conc_wrt_eta,
                H_conc_wrt_eta_theta,
                H_conc_wrt_theta,
                T_conc_wrt_eta,
                T_conc_wrt_eta_eta_theta,
                T_conc_wrt_eta_theta_theta,
                T_conc_wrt_theta,
            ) = vmap_obs_sens(
                y_trajectory, J_wrt_theta, Q_wrt_theta, T_wrt_theta, true_scale_params
            )

            J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
            H_conc = {'H_conc_wrt_eta': H_conc_wrt_eta, 'H_conc_wrt_eta_theta': H_conc_wrt_eta_theta, 'H_conc_wrt_theta': H_conc_wrt_theta}
            T_conc = {
                'T_conc_wrt_eta': T_conc_wrt_eta,
                'T_conc_wrt_eta_eta_theta': T_conc_wrt_eta_eta_theta,
                'T_conc_wrt_eta_theta_theta': T_conc_wrt_eta_theta_theta,
                'T_conc_wrt_theta': T_conc_wrt_theta,
            }
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc, T_conc)

        # Multi-occasion sequential IVP sensitivity solve
        n_occ = y0.shape[0]
        n_states = y0.shape[1]
        n_tau = len(teval)

        n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
        has_iov = (n_iov > 0)

        if not has_iov and true_scale_params.ndim == 1:
            y_base = get_initial_state_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
            S_base = S0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            Q0_func = jax.jacfwd(S0_func, argnums=0)
            Q_base = Q0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            T0_func = jax.jacfwd(Q0_func, argnums=0)
            T_base = T0_func(true_scale_params, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            ode_term = ODETerm(aug_ode_func)

            def compute_obs_sens_3rd(y_t, S_t, Q_t, T_t, params):
                eye_p = jnp.eye(n_params, dtype=params.dtype)
                eye2 = eye_p
                eye3 = jnp.einsum('pq,pw->pqw', eye2, eye2)

                def F1(y_, s_p, p_, e_p):
                    return jax.jvp(lambda y_in, p_in: calc_observable_func(y_in, p_in), (y_, p_), (s_p, e_p))[1]

                def F2(y_, s_p, s_q, q_pq, p_, e_p, e_q):
                    return jax.jvp(lambda y_in, sp_in, p_in: F1(y_in, sp_in, p_in, e_p),
                                   (y_, s_p, p_), (s_q, q_pq, e_q))[1]

                def F3(y_, s_p, s_q, q_pq, params_, e_p, e_q, s_w, q_pw, q_qw, t_pqw, e_w):
                    def f2_wrapped(y_in, sp_in, sq_in, qpq_in, p_in):
                        return F2(y_in, sp_in, sq_in, qpq_in, p_in, e_p, e_q)
                    return jax.jvp(
                        f2_wrapped,
                        (y_, s_p, s_q, q_pq, params_),
                        (s_w, q_pw, q_qw, t_pqw, e_w)
                    )[1]

                obs_val_t = calc_observable_func(y_t, params)

                s_cols = jnp.moveaxis(S_t, -1, 0)
                J_true = jax.vmap(lambda s_p, e_p: F1(y_t, s_p, params, e_p))(s_cols, eye_p)

                def compute_H_row(p_idx):
                    e_p = eye_p[p_idx]
                    s_p = S_t[:, p_idx]
                    def compute_H_elem(q_idx):
                        e_q = eye_p[q_idx]
                        s_q = S_t[:, q_idx]
                        q_pq = Q_t[:, p_idx, q_idx]
                        return F2(y_t, s_p, s_q, q_pq, params, e_p, e_q)
                    return jax.vmap(compute_H_elem)(jnp.arange(n_params))

                H_true = jax.vmap(compute_H_row)(jnp.arange(n_params))

                def compute_T_matrix(p_idx):
                    e_p = eye_p[p_idx]
                    s_p = S_t[:, p_idx]
                    def compute_T_row(q_idx):
                        e_q = eye_p[q_idx]
                        s_q = S_t[:, q_idx]
                        q_pq = Q_t[:, p_idx, q_idx]
                        def compute_T_elem(w_idx):
                            e_w = eye_p[w_idx]
                            s_w = S_t[:, w_idx]
                            q_pw = Q_t[:, p_idx, w_idx]
                            q_qw = Q_t[:, q_idx, w_idx]
                            t_pqw = T_t[:, p_idx, q_idx, w_idx]
                            return F3(y_t, s_p, s_q, q_pq, params, e_p, e_q, s_w, q_pw, q_qw, t_pqw, e_w)
                        return jax.vmap(compute_T_elem)(jnp.arange(n_params))
                    return jax.vmap(compute_T_row)(jnp.arange(n_params))

                T_true = jax.vmap(compute_T_matrix)(jnp.arange(n_params))

                J_tilde = J_true * params
                H_tilde = H_true * params[:, None] * params[None, :]
                T_tilde = T_true * params[:, None, None] * params[None, :, None] * params[None, None, :]

                J_z = J_tilde
                H_zz = H_tilde + jnp.diag(J_tilde)
                T_zzz = (
                    T_tilde
                    + eye2[:, :, None] * H_tilde[:, None, :]
                    + eye2[:, None, :] * H_tilde[:, :, None]
                    + eye2[None, :, :] * H_tilde[:, :, None]
                    + eye3 * J_tilde[:, None, None]
                )

                if n_iiv > 0:
                    J_eta_t = J_z[iiv_idx]
                    H_eta_eta_t = H_zz[jnp.ix_(iiv_idx, iiv_idx)]
                    H_eta_theta_t = H_zz[iiv_idx, :]
                    T_eta_t = T_zzz[jnp.ix_(iiv_idx, iiv_idx, iiv_idx)]
                    T_eta_eta_theta_t = T_zzz[jnp.ix_(iiv_idx, iiv_idx)]
                    T_eta_theta_theta_t = T_zzz[iiv_idx, :, :]
                else:
                    J_eta_t = jnp.zeros((0,), dtype=params.dtype)
                    H_eta_eta_t = jnp.zeros((0, 0), dtype=params.dtype)
                    H_eta_theta_t = jnp.zeros((0, n_params), dtype=params.dtype)
                    T_eta_t = jnp.zeros((0, 0, 0), dtype=params.dtype)
                    T_eta_eta_theta_t = jnp.zeros((0, 0, n_params), dtype=params.dtype)
                    T_eta_theta_theta_t = jnp.zeros((0, n_params, n_params), dtype=params.dtype)

                J_theta_log_t = J_z
                H_theta_theta_t = H_zz
                T_theta_t = T_zzz

                return (
                    obs_val_t,
                    J_eta_t,
                    J_theta_log_t,
                    H_eta_eta_t,
                    H_eta_theta_t,
                    H_theta_theta_t,
                    T_eta_t,
                    T_eta_eta_theta_t,
                    T_eta_theta_theta_t,
                    T_theta_t,
                )

            vmap_obs_sens = jax.vmap(compute_obs_sens_3rd, in_axes=(0, 0, 0, 0, None))

            def scan_step_standard_3rd(carry, k):
                y_carry, S_carry, Q_carry, T_carry = carry
                active = occ_active[k] if occ_active is not None else True

                def solve_active(_):
                    y_with_dose = get_initial_state_func(true_scale_params, dose_mass[k], y0[k])
                    S_with_dose = S0_func(true_scale_params, dose_mass[k], y0[k])
                    Q_with_dose = Q0_func(true_scale_params, dose_mass[k], y0[k])
                    T_with_dose = T0_func(true_scale_params, dose_mass[k], y0[k])
                    if reset_state_on_occasion:
                        y0_k = y_with_dose
                        S0_k = S_with_dose
                        Q0_k = Q_with_dose
                        T0_k = T_with_dose
                    else:
                        delta_y = y_with_dose - y_base
                        y0_k = y_carry + delta_y
                        delta_S = S_with_dose - S_base
                        S0_k = S_carry + delta_S
                        delta_Q = Q_with_dose - Q_base
                        Q0_k = Q_carry + delta_Q
                        delta_T = T_with_dose - T_base
                        T0_k = T_carry + delta_T

                    augmented_y0_k = (y0_k, S0_k, Q0_k, T0_k)
                    solution = diffeqsolve(
                        terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                        y0=augmented_y0_k, args=true_scale_params, max_steps=diffrax_max_steps,
                        saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
                    )
                    y_traj_k, J_wrt_theta_k, Q_wrt_theta_k, T_wrt_theta_k = solution.ys
                    (
                        y_conc_k,
                        J_conc_wrt_eta_k,
                        J_conc_wrt_theta_k,
                        H_conc_wrt_eta_k,
                        H_conc_wrt_eta_theta_k,
                        H_conc_wrt_theta_k,
                        T_conc_wrt_eta_k,
                        T_conc_wrt_eta_eta_theta_k,
                        T_conc_wrt_eta_theta_theta_k,
                        T_conc_wrt_theta_k,
                    ) = vmap_obs_sens(
                        y_traj_k, J_wrt_theta_k, Q_wrt_theta_k, T_wrt_theta_k, true_scale_params
                    )
                    idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
                    next_carry = (y_traj_k[idx], J_wrt_theta_k[idx], Q_wrt_theta_k[idx], T_wrt_theta_k[idx])
                    return next_carry, (
                        y_traj_k, y_conc_k, J_wrt_theta_k,
                        J_conc_wrt_eta_k, J_conc_wrt_theta_k,
                        H_conc_wrt_eta_k, H_conc_wrt_eta_theta_k, H_conc_wrt_theta_k,
                        T_conc_wrt_eta_k, T_conc_wrt_eta_eta_theta_k, T_conc_wrt_eta_theta_theta_k, T_conc_wrt_theta_k
                    )

                def solve_inactive(_):
                    y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
                    y_conc_k = jnp.zeros((n_tau,), dtype=y_carry.dtype)
                    J_wrt_theta_k = jnp.zeros((n_tau, n_states, n_params), dtype=y_carry.dtype)
                    J_conc_wrt_eta_k = jnp.zeros((n_tau, n_iiv), dtype=y_carry.dtype)
                    J_conc_wrt_theta_k = jnp.zeros((n_tau, n_params), dtype=y_carry.dtype)
                    H_conc_wrt_eta_k = jnp.zeros((n_tau, n_iiv, n_iiv), dtype=y_carry.dtype)
                    H_conc_wrt_eta_theta_k = jnp.zeros((n_tau, n_iiv, n_params), dtype=y_carry.dtype)
                    H_conc_wrt_theta_k = jnp.zeros((n_tau, n_params, n_params), dtype=y_carry.dtype)
                    T_conc_wrt_eta_k = jnp.zeros((n_tau, n_iiv, n_iiv, n_iiv), dtype=y_carry.dtype)
                    T_conc_wrt_eta_eta_theta_k = jnp.zeros((n_tau, n_iiv, n_iiv, n_params), dtype=y_carry.dtype)
                    T_conc_wrt_eta_theta_theta_k = jnp.zeros((n_tau, n_iiv, n_params, n_params), dtype=y_carry.dtype)
                    T_conc_wrt_theta_k = jnp.zeros((n_tau, n_params, n_params, n_params), dtype=y_carry.dtype)
                    return (y_carry, S_carry, Q_carry, T_carry), (
                        y_traj_k, y_conc_k, J_wrt_theta_k,
                        J_conc_wrt_eta_k, J_conc_wrt_theta_k,
                        H_conc_wrt_eta_k, H_conc_wrt_eta_theta_k, H_conc_wrt_theta_k,
                        T_conc_wrt_eta_k, T_conc_wrt_eta_eta_theta_k, T_conc_wrt_eta_theta_theta_k, T_conc_wrt_theta_k
                    )

                return jax.lax.cond(active, solve_active, solve_inactive, operand=None)

            _, (
                y_trajs, y_concs, J_thetas,
                J_etas, J_th_logs,
                H_etas, H_eta_thetas, H_thetas,
                T_etas, T_eta_eta_thetas, T_eta_theta_thetas, T_thetas
            ) = jax.lax.scan(
                scan_step_standard_3rd, (y_base, S_base, Q_base, T_base), jnp.arange(n_occ)
            )

            y_trajectory = y_trajs.reshape(n_occ * n_tau, n_states)
            y_conc_trajectory = y_concs.reshape(n_occ * n_tau)
            J_wrt_theta = J_thetas.reshape(n_occ * n_tau, n_states, n_params)
            J_conc_wrt_eta = J_etas.reshape(n_occ * n_tau, n_iiv)
            J_conc_wrt_theta = J_th_logs.reshape(n_occ * n_tau, n_params)
            H_conc_wrt_eta = H_etas.reshape(n_occ * n_tau, n_iiv, n_iiv)
            H_conc_wrt_eta_theta = H_eta_thetas.reshape(n_occ * n_tau, n_iiv, n_params)
            H_conc_wrt_theta = H_thetas.reshape(n_occ * n_tau, n_params, n_params)
            T_conc_wrt_eta = T_etas.reshape(n_occ * n_tau, n_iiv, n_iiv, n_iiv)
            T_conc_wrt_eta_eta_theta = T_eta_eta_thetas.reshape(n_occ * n_tau, n_iiv, n_iiv, n_params)
            T_conc_wrt_eta_theta_theta = T_eta_theta_thetas.reshape(n_occ * n_tau, n_iiv, n_params, n_params)
            T_conc_wrt_theta = T_thetas.reshape(n_occ * n_tau, n_params, n_params, n_params)

            J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
            H_conc = {'H_conc_wrt_eta': H_conc_wrt_eta, 'H_conc_wrt_eta_theta': H_conc_wrt_eta_theta, 'H_conc_wrt_theta': H_conc_wrt_theta}
            T_conc = {
                'T_conc_wrt_eta': T_conc_wrt_eta,
                'T_conc_wrt_eta_eta_theta': T_conc_wrt_eta_eta_theta,
                'T_conc_wrt_eta_theta_theta': T_conc_wrt_eta_theta_theta,
                'T_conc_wrt_theta': T_conc_wrt_theta,
            }
            return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc, T_conc)

        return solve_compositional_3rdorder_ivp_worker(
            y0=y0,
            args=true_scale_params,
            dose_mass=dose_mass,
            next_occ_teval_idx=next_occ_teval_idx,
            occ_active=occ_active,
            tspan=tspan,
            teval=teval,
            dt0=dt0,
            comp_2nd_ode_func=kwargs.get("comp_2nd_ode_func"),
            comp_3rd_ode_func=kwargs.get("comp_3rd_ode_func"),
            get_initial_state_func=get_initial_state_func,
            calc_observable_func=calc_observable_func,
            diffrax_solver=diffrax_solver,
            diffrax_step_ctrl=diffrax_step_ctrl,
            diffrax_max_steps=diffrax_max_steps,
            pop_coeff_for_J_idx=pop_coeff_for_J_idx,
            pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
            reset_state_on_occasion=reset_state_on_occasion,
            occ_varying_theta=kwargs.get("occ_varying_theta", False),
            jet_mode=kwargs.get("jet_mode", "analytic"),
            fd_eps=kwargs.get("fd_eps", 1e-5),
            scale_fd_step=kwargs.get("scale_fd_step", True),
        )


    @staticmethod
    def _solve_generic_ivp_jax_worker(
        y0: Float[Array, "..."],
        args: Float[Array, "n_params"],
        dose_mass: Union[Float[Array, "..."], float],
        next_occ_teval_idx: Optional[Int[Array, "..."]] = None,
        occ_active: Optional[Bool[Array, "..."]] = None,
        tspan: Optional[Float[Array, "2"]] = None,
        teval: Optional[Float[Array, "n_timepoints"]] = None,
        dt0: Optional[float] = None,
        ode_func: Optional[Callable] = None,
        get_initial_state_func: Optional[Callable] = None,
        calc_observable_func: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
        reset_state_on_occasion: bool = False,
        testing_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[Float[Array, "..."], Float[Array, "..."]]:
        r"""Solve 0th-order forward physics ODE trajectory and compute observable concentrations.

        Integrates the pure structural ODE system $dy/dt = f(t, y, \theta)$ via Diffrax without
        sensitivity augmentation. Transforms the resulting state trajectory into observable
        concentrations via `calc_observable_func`.

        Parameters
        ----------
        y0 : Float[Array, "n_states"] or Float[Array, "n_occ n_states"]
            Initial compartment state amounts at $t_0$.
        args : Float[Array, "n_params"]
            True-scale individual pharmacokinetic parameters.
        dose_mass : Union[Float[Array, ""], float, Float[Array, "n_occ"]]
            Administered dose amount(s).
        next_occ_teval_idx : Optional[Int[Array, "n_occ"]], default=None
            Indices into teval where each occasion ends.
        occ_active : Optional[Bool[Array, "n_occ"]], default=None
            Active status flags per occasion.
        tspan : Optional[Float[Array, "2"]], default=None
            Integration interval `[t0, tf]`.
        teval : Optional[Float[Array, "n_timepoints"]], default=None
            Discrete timepoints at which solution states and observables are evaluated.
        dt0 : Optional[float], default=None
            Initial integration step size.
        ode_func : Optional[Callable], default=None
            Diffrax ODE vector field function `f(t, y, args)`.
        get_initial_state_func : Optional[Callable], default=None
            Computes initial compartment states from doses and parameters.
        calc_observable_func : Optional[Callable], default=None
            Computes observable concentrations/signals from compartment amounts and parameters.
        diffrax_solver : Optional[diffrax.AbstractSolver], default=None
            Diffrax numerical ODE solver instance.
        diffrax_step_ctrl : Optional[diffrax.AbstractStepSizeController], default=None
            Diffrax adaptive step size controller.
        diffrax_max_steps : Optional[int], default=None
            Maximum number of ODE integration steps allowed.

        Returns
        -------
        Tuple[Float[Array, "..."], Float[Array, "..."]]
            - `y_trajectory`: State amounts across evaluation timepoints.
            - `y_conc_trajectory`: Observable concentration trajectory.
        """
        true_scale_params = args
        _adjoint_override = testing_kwargs.get("adjoint") if isinstance(testing_kwargs, dict) else None
        _diffeq_adjoint_kw = {"adjoint": _adjoint_override} if _adjoint_override is not None else {}

        if y0.ndim == 1:
            # Single-occasion fast path
            y0 = get_initial_state_func(true_scale_params, dose_mass, y0)
            ode_term = ODETerm(ode_func)
            solution = diffeqsolve(
                terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                y0=y0, args=true_scale_params, max_steps=diffrax_max_steps,
                saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
                **_diffeq_adjoint_kw,
            )
            y_trajectory = solution.ys
            vmap_observable = jax.vmap(calc_observable_func, in_axes=(0, None))
            y_conc_trajectory = vmap_observable(y_trajectory, true_scale_params)
            return (y_trajectory, y_conc_trajectory)

        # Multi-occasion sequential IVP solve via jax.lax.scan
        n_occ = y0.shape[0]
        n_states = y0.shape[1]
        n_tau = len(teval)
        ode_term = ODETerm(ode_func)
        vmap_observable = jax.vmap(calc_observable_func, in_axes=(0, None))

        def scan_step(y_carry, k):
            # Control Flow: Why we use `jnp.where(active, ...)` instead of `jax.lax.cond(active, ...)` here:
            # `_solve_generic_ivp_jax_worker` is called inside `FOCE_inner_loss_fn`, which is differentiated
            # by Optimistix *inside* an outer `jax.vmap` across subjects (`vmap(grad(loss_fn))`).
            # When `active` is heterogeneous across subjects for a given occasion `k` (e.g., `[True, True, False]`),
            # wrapping `diffeqsolve` in `jax.lax.cond` inside `vmap(grad(...))` causes JAX's `_cond_transpose` +
            # `_cond_batching_rule` to `lax.select` Diffrax's `RecursiveCheckpointAdjoint` step-counter residuals
            # (`num_steps = [14, 14, 0]`), crashing Equinox's backward checkpoint loader with
            # `EquinoxRuntimeError: Nonconstant batch`. Executing `diffeqsolve` unconditionally on valid dummy
            # parameters (`p_k`) and masking the state carry and trajectory outputs with `jnp.where(active, ...)`
            # keeps the adjoint checkpoint graph homogeneous across all subjects while guaranteeing exact padding
            # invariance (`next_carry = y_carry` and zeroed trajectory outputs on inactive occasions).
            active = occ_active[k] if occ_active is not None else True
            p_k = true_scale_params[k] if true_scale_params.ndim == 2 else true_scale_params
            d_k = dose_mass[k]
            y0_k_in = y0[k]
            w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

            y_with_dose = get_initial_state_func(p_k, d_k, y0_k_in)
            y_base_k = get_initial_state_func(p_k, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k
            solution = diffeqsolve(
                terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
                y0=y0_k, args=p_k, max_steps=diffrax_max_steps,
                saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
                **_diffeq_adjoint_kw,
            )
            y_traj_k = solution.ys
            y_conc_k = vmap_observable(y_traj_k, p_k)
            idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
            next_carry_active = y_traj_k[idx]

            next_carry = jnp.where(active, next_carry_active, y_carry)
            y_traj_k = jnp.where(active, y_traj_k, jnp.zeros_like(y_traj_k))
            y_conc_k = jnp.where(active, y_conc_k, jnp.zeros_like(y_conc_k))
            return next_carry, (y_traj_k, y_conc_k)

        p0 = true_scale_params[0] if true_scale_params.ndim == 2 else true_scale_params
        y_base_0 = get_initial_state_func(p0, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
        _, (y_trajectories, y_conc_trajectories) = jax.lax.scan(
            scan_step, y_base_0, jnp.arange(n_occ)
        )

        y_trajectory = y_trajectories.reshape(n_occ * n_tau, n_states)
        y_conc_trajectory = y_conc_trajectories.reshape(n_occ * n_tau)
        return (y_trajectory, y_conc_trajectory)


    @staticmethod
    def _solve_ivp_jax_worker_hybrid(
        y0: Float[Array, "n_states"],
        hybrid_args: Float[Array, "n_hybrid_params"],
        dim_args: Float[Array, "n_dim_params"],
        dose_t0: Union[Float[Array, ""], float],
        tspan: Optional[Float[Array, "2"]] = None,
        teval: Optional[Float[Array, "n_timepoints"]] = None,
        dt0: Optional[float] = None,
        ode_func: Optional[Callable] = None,
        mass_to_depvar: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
    ) -> Tuple[Float[Array, "n_timepoints n_states"], Float[Array, "n_timepoints"]]:
        r"""Solve hybrid dimensional/non-dimensional forward IVP system via Diffrax.

        Integrates the non-dimensionalized state dynamics using `hybrid_args` and converts
        the central compartment mass trajectory into dimensional concentration using
        `dim_args` and `dose_t0`.

        Parameters
        ----------
        y0 : Float[Array, "n_states"]
            Initial compartment amounts at $t_0$.
        hybrid_args : Float[Array, "n_hybrid_params"]
            Hybrid non-dimensional parameter tuple/vector.
        dim_args : Float[Array, "n_dim_params"]
            Dimensional parameters (e.g. volume of distribution) for concentration mapping.
        dose_t0 : Union[Float[Array, ""], float]
            Administered dose at $t_0$.
        tspan : Optional[Float[Array, "2"]], default=None
            Integration interval `[t0, tf]`.
        teval : Optional[Float[Array, "n_timepoints"]], default=None
            Evaluation timepoints.
        dt0 : Optional[float], default=None
            Initial integration step size.
        ode_func : Optional[Callable], default=None
            Hybrid Diffrax ODE vector field function.
        mass_to_depvar : Optional[Callable], default=None
            Function mapping compartment mass trajectory to concentration.
        diffrax_solver : Optional[diffrax.AbstractSolver], default=None
            Diffrax solver instance.
        diffrax_step_ctrl : Optional[diffrax.AbstractStepSizeController], default=None
            Diffrax step size controller.
        diffrax_max_steps : Optional[int], default=None
            Maximum integration steps allowed.

        Returns
        -------
        Tuple[Float[Array, "n_timepoints n_states"], Float[Array, "n_timepoints"]]
            - State trajectory across evaluation timepoints.
            - Central compartment concentration trajectory.
        """
        ode_term = ODETerm(ode_func)
        solution = diffeqsolve(
            terms=ode_term,
            solver=diffrax_solver,
            t0=tspan[0],
            t1=tspan[1],
            dt0=dt0,
            y0=y0,
            args=hybrid_args,
            max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval),
            stepsize_controller=diffrax_step_ctrl,
        )

        # Extract central compartment mass and convert to dimensional concentration
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
            central_mass_trajectory,
            dim_args,
            dose_t0,
        )
        return solution.ys, concentrations

    @staticmethod
    def _solve_ivp_jax_worker_nondim(
        y0: Float[Array, "n_states"],
        nondim_args: Float[Array, "n_nondim_params"],
        dim_args: Float[Array, "n_dim_params"],
        dose_t0: Union[Float[Array, ""], float],
        teval: Float[Array, "n_timepoints"],
        dt0: Optional[float],
        t0: float,
        t1: float,
        ode_func: Optional[Callable] = None,
        mass_to_depvar: Optional[Callable] = None,
        diffrax_solver: Optional[diffrax.AbstractSolver] = None,
        diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
        diffrax_max_steps: Optional[int] = None,
    ) -> Tuple[Float[Array, "n_timepoints n_states"], Float[Array, "n_timepoints"]]:
        r"""Solve non-dimensionalized forward IVP system via Diffrax.

        Integrates non-dimensional state equations and scales central mass to concentration.

        Parameters
        ----------
        y0 : Float[Array, "n_states"]
            Initial non-dimensionalized compartment state amounts.
        nondim_args : Float[Array, "n_nondim_params"]
            Non-dimensionalized rate parameters.
        dim_args : Float[Array, "n_dim_params"]
            Dimensional scaling parameters for concentration output.
        dose_t0 : Union[Float[Array, ""], float]
            Administered dose at $t_0$.
        teval : Float[Array, "n_timepoints"]
            Evaluation timepoints.
        dt0 : Optional[float]
            Initial integration step size.
        t0 : float
            Start of integration interval.
        t1 : float
            End of integration interval.
        ode_func : Optional[Callable], default=None
            Non-dimensional Diffrax ODE vector field function.
        mass_to_depvar : Optional[Callable], default=None
            Function mapping central mass trajectory to concentration.
        diffrax_solver : Optional[diffrax.AbstractSolver], default=None
            Diffrax solver instance.
        diffrax_step_ctrl : Optional[diffrax.AbstractStepSizeController], default=None
            Diffrax step size controller.
        diffrax_max_steps : Optional[int], default=None
            Maximum integration steps allowed.

        Returns
        -------
        Tuple[Float[Array, "n_timepoints n_states"], Float[Array, "n_timepoints"]]
            - Non-dimensional state trajectory.
            - Central compartment concentration trajectory.
        """
        ode_term = ODETerm(ode_func)
        solution = diffeqsolve(
            terms=ode_term,
            solver=diffrax_solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            args=nondim_args,
            max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval),
            stepsize_controller=diffrax_step_ctrl,
        )

        # Scale central compartment trajectory to observable concentration
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
            central_mass_trajectory,
            dim_args,
            dose_t0,
        )
        return solution.ys, concentrations


    @staticmethod
    def _solve_ivp_jax_worker_pymc(
        y0,
        args,
        tspan=None,
        teval=None,
        dt0=None,
        ode_func=None,
        mass_to_depvar=None,
        diffrax_solver=None,
        diffrax_step_ctrl: AbstractStepSizeController = None,
        diffrax_max_steps=None
    ):
        """
        A JAX-based IVP solver worker that fails gracefully for PyMC.

        If the diffeqsolve operation fails (e.g., by hitting max_steps), this
        function does not raise an error. Instead, it returns arrays of the
        correct shape filled with NaNs.

        When PyMC receives a NaN in the `mu` of a likelihood distribution,
        it assigns a log-probability of -inf, correctly rejecting the
        problematic sample without crashing the chain.

        This function is designed to be JIT-compiled with JAX.
        """
        # First, run the solver unconditionally. We will check its result later.
        ode_term = ODETerm(ode_func)
        adjoint = BacksolveAdjoint(
            solver=diffrax_solver,
            stepsize_controller=diffrax_step_ctrl,
        )

        solution = diffeqsolve(
            terms=ode_term,
            solver=diffrax_solver,
            t0=tspan[0],
            t1=tspan[1],
            dt0=dt0,
            y0=y0,
            args=args,
            max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval),
            stepsize_controller=diffrax_step_ctrl,
            adjoint=adjoint,
        )

        # --- Graceful Failure Logic using jax.lax.cond ---

        def handle_success(operand):
            """Processes a successful solution."""
            sol, op_args = operand
            central_mass_trajectory = sol.ys[:, 0]
            concentrations = mass_to_depvar(
                central_mass_trajectory,
                op_args
            )
            return sol.ys, concentrations

        def handle_failure(operand):
            """Returns NaN arrays with the correct shape on failure."""
            sol, op_args = operand
            # Create NaN arrays with the same shape as the expected output
            nan_ys = jnp.full_like(sol.ys, jnp.nan)

            # For concentrations, we need to compute a dummy version to get its shape,
            # then fill it with NaNs.
            dummy_concs = mass_to_depvar(sol.ys[:, 0], op_args)
            nan_concs = jnp.full_like(dummy_concs, jnp.nan)

            return nan_ys, nan_concs

        # The predicate checks if the solver result was NOT successful.
        # This handles MaxStepsReached and any other solver failure.
        predicate = solution.result != RESULTS.successful

        # Conditionally execute the appropriate handler.
        # This is the JIT-compatible equivalent of an if/else block.
        return lax.cond(
            predicate,
            handle_failure,
            handle_success,
            operand=(solution, args)
        )




    def _compile_jax_ivp_solvers(
        self,
        ode_t0_vals: Optional[Sequence[Any]] = None,
        timepoints: Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]] = None,
        pop_coeffs_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
        ode_coeffs_idx_map: Optional[Union[Dict[str, int], PopCoeffUnpackMap]] = None,
        compile_augdyn: bool = True,
        compile_2ndorder: Optional[bool] = None,
        compile_3rdorder: Optional[bool] = None,
        obs_transform: Optional[Union[str, Sequence[str]]] = None,
        obs_transform_eps: float = 1e-8,
        obs_transform_sharpness: float = 1e6,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        r"""Construct and JIT-compile Diffrax IVP solver workers for each model ODE task.

        Binds time spans, evaluation grids, step controllers, and unpack maps to both 0th-order
        physics solvers and 1st-order sensitivity solvers (augmented dynamics). Sets up `jax.vmap`
        vectorization across subjects/occasions.

        Parameters
        ----------
        ode_t0_vals : Optional[Sequence[Any]], default=None
            Initial condition DataFrames or arrays per ODE. Defaults to `self.ode_t0_vals`.
        timepoints : Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]], default=None
            Custom time evaluation points. If None, defaults to `self.global_tp_eval`.
        pop_coeffs_for_J_idx : Optional[Union[Int[Array, "n_etas"], Sequence[int]]], default=None
            Indices of structural parameters subject to random effects $\eta$.
        ode_coeffs_idx_map : Optional[Union[Dict[str, int], PopCoeffUnpackMap]], default=None
            Mapping of parameter names to vector positions for ODE vector fields.
        compile_augdyn : bool, default=True
            Whether to compile augmented dynamics sensitivity solvers for FOCE-I optimization.
        **kwargs : Any
            Additional options passed to the compiler.

        Returns
        -------
        List[Dict[str, Any]]
            List of dictionaries (one per ODE task) containing compiled and un-vmapped solver functions.
        """
        self._ensure_stepsize_controllers_fresh()
        ivp_solvers = []
        for ode_idx in range(self._n_ode):
            ode_i_t0_vals = self.ode_t0_vals[ode_idx] if ode_t0_vals is None else ode_t0_vals
            ode_i_t0_vals = ode_i_t0_vals.to_numpy(dtype=np.float64) if hasattr(ode_i_t0_vals, "to_numpy") else np.asarray(ode_i_t0_vals, dtype=np.float64)
            is_multi_occ = (ode_i_t0_vals.ndim == 3) or (getattr(self, "occasion_col", None) is not None and getattr(self, "n_occ", 1) > 1)
            #dose_t0 = jnp.array(self.dose_t0.to_numpy())
            if timepoints is not None:
                if isinstance(timepoints, list) and len(timepoints) == self._n_ode and isinstance(timepoints[0], (list, np.ndarray)):
                    ode_i_tp = timepoints[ode_idx]
                else:
                    ode_i_tp = timepoints
                t_eval_arr = np.asarray(ode_i_tp, dtype=np.float64)
                t_min = min(float(self.ode_t0_time_val), float(np.min(t_eval_arr)))
                t_max = max(float(self.ode_t0_time_val), float(np.max(t_eval_arr)))
                if t_min == t_max:
                    t_max = t_min + 1.0
                ode_i_tspan_jax = jnp.asarray([t_min, t_max], dtype=jnp.float64)
                ode_i_teval_jax = jnp.asarray(t_eval_arr, dtype=jnp.float64)
            else:
                ode_i_tspan_jax = jnp.asarray(self.global_tspan_init[ode_idx])
                ode_i_teval_jax = jnp.asarray(self.global_tp_eval[ode_idx])
            ode_i_pk_model_class = self.pk_model_class[ode_idx]

            ode_i_ivp_solvers = {}
            #### Generic 0th order Solver#########

            _get_init_state = partial(ode_i_pk_model_class.get_generic_init_state, args_unpack_dict=ode_coeffs_idx_map)
            _raw_calc_observable = partial(ode_i_pk_model_class.calc_observable_dv, args_unpack_dict=ode_coeffs_idx_map)

            _resolved_obs_tf = obs_transform if obs_transform is not None else getattr(self, "obs_transform", "identity")
            if isinstance(_resolved_obs_tf, (list, tuple)):
                _ode_obs_tf = _resolved_obs_tf[ode_idx]
            else:
                _ode_obs_tf = _resolved_obs_tf

            if _ode_obs_tf == "log":
                from niceode.diffeqs import smooth_floor
                _tf_eps = float(obs_transform_eps)
                _tf_sharp = float(obs_transform_sharpness)
                def _calc_observable(y_out, args_tuple, _fn=_raw_calc_observable, _e=_tf_eps, _s=_tf_sharp):
                    return jnp.log(smooth_floor(_fn(y_out, args_tuple), sharpness=_s) + _e)
            elif _ode_obs_tf in ("identity", None):
                _calc_observable = _raw_calc_observable
            else:
                raise ValueError(f"Unsupported obs_transform={_ode_obs_tf!r}; expected 'identity' or 'log'.")

            _ode_func = partial(ode_i_pk_model_class.diffrax_ode_generic, args_unpack_dict=ode_coeffs_idx_map)

            dt0 = self.ode_dt0 if self.ode_dt0 is not None else 0.1
            diffrax_solver = self._resolve_diffrax_solver(self.ode_solver)
            diffrax_step_ctrl = self.ode_stepsize_controller
            generic_inner_max_steps = self.ode_max_steps if self.ode_max_steps is not None else 10000
            partial_solve_ivp_standard = partial(
            self._solve_generic_ivp_jax_worker,
            ode_func=_ode_func, # Raw physics
            get_initial_state_func=_get_init_state,    # Pre-bound with dict
            calc_observable_func=_calc_observable,     # Pre-bound with dict
            tspan=ode_i_tspan_jax,
            teval=ode_i_teval_jax,
            diffrax_solver=diffrax_solver,
            diffrax_step_ctrl=diffrax_step_ctrl,
            dt0=dt0,
            diffrax_max_steps=generic_inner_max_steps,
            reset_state_on_occasion=getattr(self, "reset_state_on_occasion", False),
            testing_kwargs=getattr(getattr(self, "_ivp_solver_config", None), "testing_kwargs", None),
        )

            # VMAP across subjects/occasions (batching y0 and args)
            if is_multi_occ:
                vmapped_solve_standard = jax.vmap(partial_solve_ivp_standard, in_axes=(0, 0, 0, 0, 0))
            else:
                vmapped_solve_standard = jax.vmap(partial_solve_ivp_standard, in_axes=(0, 0, 0))
            jit_vmapped_solve_standard = jax.jit(vmapped_solve_standard)

            # Store alongside your augdyn solvers
            ode_i_ivp_solvers['jax_generic_ivp_stiff_jittable_novmap_'] = partial_solve_ivp_standard
            ode_i_ivp_solvers['jax_generic_ivp_stiff_jittable_'] = vmapped_solve_standard
            ode_i_ivp_solvers['jax_generic_ivp_stiff_compiled_solver_'] = jit_vmapped_solve_standard


            if compile_augdyn:
                ########## Generic 1st order Augmented Dynamics ##############
                # Reuse _get_init_state, _calc_observable (including any obs_transform wrapper), and _ode_func from above.

                pop_coeff_w_iov_bi_idx = getattr(self, "pop_coeffs_w_iov_bi_idx_", None)
                has_iov = pop_coeff_w_iov_bi_idx is not None and len(pop_coeff_w_iov_bi_idx) > 0
                has_occ_covs = getattr(self, "_has_occasion_varying_covariates_", False)
                # Compile-time static control flow:
                # Use local variational dynamics (Phi_k, Psi_k) only when parameters or random
                # effects vary across occasions (IOV or occasion-varying covariates).
                # For multi-occasion models with time-invariant parameters per subject,
                # use standard 1st-order augmented dynamics (y, S) to avoid integrating n_states^2
                # extra fundamental matrix states per step and preserve exact solver step-size norms.
                use_local_aug = bool(is_multi_occ and (has_iov or has_occ_covs))
                if use_local_aug:
                    aug_ode_func = create_local_aug_dynamics_ode(_ode_func)
                else:
                    aug_ode_func = create_aug_dynamics_ode(_ode_func)

                dt0 = self.augdyn_ode_dt0 if self.augdyn_ode_dt0 is not None else 0.1
                aug_solver = self.augdyn_ode_solver if self.augdyn_ode_solver is not None else self.ode_solver
                diffrax_solver = self._resolve_diffrax_solver(aug_solver)
                if use_local_aug:
                    diffrax_step_ctrl = getattr(
                        self,
                        "augdyn_local_ode_stepsize_controller",
                        self.augdyn_ode_stepsize_controller,
                    )
                else:
                    diffrax_step_ctrl = self.augdyn_ode_stepsize_controller
                maxsteps = self.augdyn_ode_max_steps if self.augdyn_ode_max_steps is not None else 1000000

                partial_solve_ivp = partial(
                    self._solve_augdyn_generic_ivp_jax_worker,
                    aug_ode_func=aug_ode_func,
                    get_initial_state_func=_get_init_state,
                    calc_observable_func=_calc_observable,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl=diffrax_step_ctrl,
                    dt0=dt0,
                    diffrax_max_steps=maxsteps,
                    pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
                    pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                    reset_state_on_occasion=getattr(self, "reset_state_on_occasion", False),
                    testing_kwargs=getattr(getattr(self, "_ivp_solver_config", None), "testing_kwargs", None),
                )

                if is_multi_occ:
                    vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0, 0, 0))
                else:
                    vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0))
                jit_vmapped_solve = jax.jit(vmapped_solve)

                ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_jittable_novmap_'] = partial_solve_ivp
                ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_jittable_'] = vmapped_solve
                ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_compiled_solver_'] = jit_vmapped_solve
                ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_solver_is_compiled'] = True

                spec_for_compile = self._resolve_sensitivity_order_spec(
                    include_ci_spec=False,
                    emit_warnings=False,
                    context="fit",
                )
                eff_jet_mode = spec_for_compile.optimization_spec.jet_eval_mode
                is_comp_iov = bool(is_multi_occ and (has_iov or has_occ_covs))

                comp_solver_cfg: Dict[str, Any] = {
                    "ode_func": _ode_func,
                    "aug_1st_ode_func": None if is_comp_iov else aug_ode_func,
                    "aug_2nd_ode_func": None,
                    "comp_1st_ode_func": None,
                    "comp_2nd_ode_func": None,
                    "comp_3rd_ode_func": None,
                    "get_initial_state_func": _get_init_state,
                    "calc_observable_func": _calc_observable,
                    "tspan": ode_i_tspan_jax,
                    "teval": ode_i_teval_jax,
                    "dt0": dt0,
                    "diffrax_solver": diffrax_solver,
                    "diffrax_step_ctrl": diffrax_step_ctrl,
                    "diffrax_max_steps": maxsteps,
                    "pop_coeff_for_J_idx": pop_coeffs_for_J_idx,
                    "pop_coeff_w_iov_bi_idx": pop_coeff_w_iov_bi_idx,
                    "reset_state_on_occasion": getattr(self, "reset_state_on_occasion", False),
                    "occ_varying_theta": has_occ_covs,
                }
                ode_i_ivp_solvers["_compositional_solver_config"] = comp_solver_cfg

                if compile_2ndorder is None:
                    compile_2ndorder = (
                        spec_for_compile.optimization_spec.required_tensor_order >= 2
                        or getattr(self, "exact_focei", False)
                        or getattr(getattr(self, "jax_loss", None), "is_exact", False)
                    )
                if compile_3rdorder is None:
                    compile_3rdorder = (
                        spec_for_compile.optimization_spec.required_tensor_order >= 3
                        or getattr(self, "true_laplace", False)
                    )

                comp_1st_ode_func = None
                comp_2nd_ode_func = None
                aug2_ode_func = None
                if compile_2ndorder:
                    if is_multi_occ:
                        comp_1st_ode_func = create_compositional_1storder_ode(_ode_func)
                        comp_solver_cfg["comp_1st_ode_func"] = comp_1st_ode_func
                        if eff_jet_mode == "analytic" or compile_3rdorder:
                            comp_2nd_ode_func = create_compositional_2ndorder_ode(_ode_func)
                            comp_solver_cfg["comp_2nd_ode_func"] = comp_2nd_ode_func
                    if (not is_comp_iov) and (eff_jet_mode == "analytic" or compile_3rdorder):
                        aug2_ode_func = create_2ndorder_aug_dynamics_ode(_ode_func)
                        comp_solver_cfg["aug_2nd_ode_func"] = aug2_ode_func

                    diffrax_step_ctrl_2nd = getattr(
                        self,
                        "augdyn_2ndorder_ode_stepsize_controller",
                        diffrax_step_ctrl,
                    )
                    partial_solve_ivp_2nd = partial(
                        self._solve_2ndorder_augdyn_generic_ivp_jax_worker,
                        ode_func=_ode_func,
                        aug_1st_ode_func=None if is_comp_iov else aug_ode_func,
                        aug_ode_func=aug2_ode_func if eff_jet_mode == "analytic" else None,
                        get_initial_state_func=_get_init_state,
                        calc_observable_func=_calc_observable,
                        tspan=ode_i_tspan_jax,
                        teval=ode_i_teval_jax,
                        diffrax_solver=diffrax_solver,
                        diffrax_step_ctrl=diffrax_step_ctrl_2nd,
                        dt0=dt0,
                        diffrax_max_steps=maxsteps,
                        pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
                        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                        reset_state_on_occasion=getattr(self, "reset_state_on_occasion", False),
                        comp_1st_ode_func=comp_1st_ode_func,
                        comp_2nd_ode_func=comp_2nd_ode_func,
                        occ_varying_theta=has_occ_covs,
                        jet_mode=eff_jet_mode,
                        fd_eps=getattr(self, "compositional_fd_eps", 1e-5),
                        scale_fd_step=getattr(self, "compositional_scale_fd_step", True),
                    )
                    ode_i_ivp_solvers['jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_'] = partial_solve_ivp_2nd
                    ode_i_ivp_solvers.setdefault('_2ndorder_by_jet_mode', {})[eff_jet_mode] = partial_solve_ivp_2nd
                    ode_i_ivp_solvers['jax_generic_2ndorder_augdyn_ivp_stiff_solver_is_compiled'] = True

                if compile_3rdorder:
                    if is_multi_occ:
                        if comp_2nd_ode_func is None:
                            comp_2nd_ode_func = create_compositional_2ndorder_ode(_ode_func)
                            comp_solver_cfg["comp_2nd_ode_func"] = comp_2nd_ode_func
                        comp_3rd_ode_func = (
                            create_compositional_3rdorder_ode(_ode_func)
                            if eff_jet_mode == "analytic"
                            else None
                        )
                        comp_solver_cfg["comp_3rd_ode_func"] = comp_3rd_ode_func
                    else:
                        comp_3rd_ode_func = None
                    if (not is_comp_iov) and aug2_ode_func is None:
                        aug2_ode_func = create_2ndorder_aug_dynamics_ode(_ode_func)
                        comp_solver_cfg["aug_2nd_ode_func"] = aug2_ode_func
                    aug3_ode_func = (
                        None
                        if (is_comp_iov or eff_jet_mode != "analytic")
                        else create_3rdorder_aug_dynamics_ode(_ode_func)
                    )

                    diffrax_step_ctrl_3rd = getattr(
                        self,
                        "augdyn_3rdorder_ode_stepsize_controller",
                        diffrax_step_ctrl,
                    )
                    partial_solve_ivp_3rd = partial(
                        self._solve_3rdorder_augdyn_generic_ivp_jax_worker,
                        ode_func=_ode_func,
                        aug_2nd_ode_func=aug2_ode_func,
                        aug_ode_func=aug3_ode_func,
                        get_initial_state_func=_get_init_state,
                        calc_observable_func=_calc_observable,
                        tspan=ode_i_tspan_jax,
                        teval=ode_i_teval_jax,
                        diffrax_solver=diffrax_solver,
                        diffrax_step_ctrl=diffrax_step_ctrl_3rd,
                        dt0=dt0,
                        diffrax_max_steps=maxsteps,
                        pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
                        pop_coeff_w_iov_bi_idx=pop_coeff_w_iov_bi_idx,
                        reset_state_on_occasion=getattr(self, "reset_state_on_occasion", False),
                        comp_2nd_ode_func=comp_2nd_ode_func,
                        comp_3rd_ode_func=comp_3rd_ode_func,
                        occ_varying_theta=has_occ_covs,
                        jet_mode=eff_jet_mode,
                        fd_eps=getattr(self, "compositional_fd_eps", 1e-5),
                        scale_fd_step=getattr(self, "compositional_scale_fd_step", True),
                    )
                    ode_i_ivp_solvers['jax_generic_3rdorder_augdyn_ivp_stiff_jittable_novmap_'] = partial_solve_ivp_3rd
                    ode_i_ivp_solvers.setdefault('_3rdorder_by_jet_mode', {})[eff_jet_mode] = partial_solve_ivp_3rd
                    ode_i_ivp_solvers['jax_generic_3rdorder_augdyn_ivp_stiff_solver_is_compiled'] = True



            construct_pymc_solvers = False
            if construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be
                #increased as was done for the profiling optimizer.
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1

                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_pymc,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0,
                    diffrax_max_steps = maxsteps

                )

                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_solver_is_compiled"] = True

            if construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be
                #increased as was done for the profiling optimizer.
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1

                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_hybrid,
                    ode_func = ode_i_pk_model_class.hybrid_nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0,
                    diffrax_max_steps = maxsteps

                )

                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,0,0) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_solver_is_compiled"] = True


            if construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be
                #increased as was done for the profiling optimizer.
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1 #dynamically defined within the worker

                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_nondim,
                    ode_func = ode_i_pk_model_class.nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    diffrax_max_steps = maxsteps,
                    #dt0 = dt0,
                    #tspan=tspan_jax,
                    #teval=teval_jax,

                )

                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0, 0,
                                                                    0,0,0,0 ) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_solver_is_compiled"] = True

            if construct_pymc_solvers:
                diffrax_solver = Kvaerno5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be
                #increased as was done for the profiling optimizer.
                diffrax_step_ctrl = PIDController(rtol=1e-5, atol=1e-5)

                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_nondim,
                    ode_func = ode_i_pk_model_class.nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    diffrax_max_steps = maxsteps,
                    #dt0 = dt0,
                    #tspan=tspan_jax,
                    #teval=teval_jax,

                )

                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0, 0,
                                                                    0,0,0,0 ) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_solver_is_compiled"] = True

            if construct_pymc_solvers:
                diffrax_solver = Kvaerno5()

                diffrax_step_ctrl = PIDController(rtol=1e-6, atol=1e-8)
                dt0 = 0.1

                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_pymc,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0,
                    diffrax_max_steps = maxsteps

                )

                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcstiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_solver_is_compiled"] = True
            ivp_solvers.append(ode_i_ivp_solvers)
        return ivp_solvers


    def generate_jb_dumpable_self(self) -> Self:
        r"""Create a joblib-serializable copy of the model instance.

        Removes compiled JAX closures and JIT handles (such as `_jax_objective_function_`,
        `_predict_unpack_`) that cannot be pickled by standard joblib or pickle serializers.

        Returns
        -------
        Self
            Deep-copied model instance safe for disk serialization.
        """
        dump_obj = deepcopy(self)
        # Strip unpicklable JAX JIT compiled closures before serialization
        for attr in (
            "_jax_objective_function_",
            "_jax_objective_grad_",
            "_jax_obj_and_grad_",
            "_jax_objective_function_predict_",
            "_predict_unpack_",
        ):
            if hasattr(dump_obj, attr):
                setattr(dump_obj, attr, None)
        return dump_obj

    def save_fitted_model(self, jb_file_name: Optional[str] = None) -> None:
        r"""Serialize the fitted compartmental model to disk using joblib.

        Parameters
        ----------
        jb_file_name : Optional[str], default=None
            Base filename for the saved model file. If None, generates a deterministic
            identifier via `_generate_fitted_model_name()`.

        Raises
        ------
        ValueError
            If the model has not been fit prior to calling this method.
        """
        dump_obj = self.generate_jb_dumpable_self()

        if dump_obj.fit_result_ is None:
            raise ValueError("The Model must be fit before saving a fitted model")
        save_dir = "logs/"
        if not os.path.exists("logs"):
            os.mkdir("logs")
        id_str = (
            jb_file_name
            if jb_file_name is not None
            else dump_obj._generate_fitted_model_name()
        )
        save_path = os.path.join(save_dir, f"fitted_model_{id_str}.jb")
        with open(save_path, "wb") as f:
            jb.dump(dump_obj, f)
        del(dump_obj)


    def _validate_data_chronology(
        self, data: pd.DataFrame, update_data_chronology: bool = False
    ) -> pd.DataFrame:
        r"""Validate and optionally enforce subject and time sorting in incoming data.

        Verifies that observations are strictly ordered by `groupby_col` (and `occasion_col`
        if specified) and `time_col`, and checks that the first observation per subject aligns
        with `ode_t0_time_val`.

        Parameters
        ----------
        data : pd.DataFrame
            Dataset to validate.
        update_data_chronology : bool, default=False
            If True, automatically sorts the DataFrame in place by `groupby_col` and `time_col`.

        Returns
        -------
        pd.DataFrame
            Validated (and optionally sorted) DataFrame.

        Raises
        ------
        ValueError
            If rows are not chronologically sorted and `update_data_chronology` is False,
            or if declared initial timepoints mismatch first observed timepoints.
        """
        has_collinear_iov = any(
            getattr(p, "subject_level_intercept", False) and getattr(p, "occasion_level_intercept", False)
            for p in (self.population_coeff or [])
        )
        if has_collinear_iov:
            if self.occasion_col is None or self.occasion_col not in data.columns:
                max_k = 1
            else:
                occ_counts = data.groupby(self.groupby_col, sort=False)[self.occasion_col].nunique()
                max_k = int(occ_counts.max()) if len(occ_counts) > 0 else 0
            if max_k <= 1:
                raise ValueError(
                    f"Structural identifiability error: every subject in the dataset has at most 1 active occasion "
                    f"(max_i K_i = {max_k} <= 1), while parameter(s) specify both subject_level_intercept and "
                    f"occasion_level_intercept. Between-subject and between-occasion variances are collinear."
                )

        if self.occasion_col is not None:
            if self.occasion_col not in data.columns:
                raise ValueError(
                    f"occasion_col '{self.occasion_col}' not found in data columns: {list(data.columns)}"
                )
            sort_cols = [self.groupby_col, self.occasion_col, self.time_col]
            if update_data_chronology:
                data = data.sort_values(by=sort_cols, kind="mergesort").copy()
                sorted_data = data
            else:
                sorted_data = data.sort_values(by=sort_cols, kind="mergesort").copy()
            if not np.all(sorted_data.fillna(0.0).values == data.fillna(0.0).values):
                error_str = f"""Incoming data should be sorted by `groupby_col` ({self.groupby_col}) then `occasion_col` ({self.occasion_col}) then `time_col` ({self.time_col}).
            Sort your pd.DataFrame data with `data.sort_values(by = [{self.groupby_col}, {self.occasion_col}, {self.time_col}])` or set the `fit` method's
            `update_data_chronology` argument to `True`.
            """
                raise ValueError(error_str)
            occ_starts = data.drop_duplicates(
                subset=[self.groupby_col, self.occasion_col], keep="first"
            )
            for _, grp in occ_starts.groupby(self.groupby_col, sort=False):
                times = grp[self.time_col].to_numpy()
                if len(times) > 1 and np.any(np.diff(times) < 0):
                    raise ValueError(
                        "Occasion start times must be monotonically non-decreasing for each subject."
                    )
        else:
            if update_data_chronology:
                data = data.sort_values(by=[self.groupby_col, self.time_col], kind="mergesort").copy()
                sorted_data = data
            else:
                sorted_data = data.sort_values(by=[self.groupby_col, self.time_col], kind="mergesort").copy()
            if not np.all(sorted_data.fillna(0.0).values == data.fillna(0.0).values):
                error_str = f"""Incoming data should be sorted by `groupby_col` ({self.groupby_col}) then `time_col`({self.time_col}).
            Sort your pd.DataFrame data with `data.sort_values(by = [{self.groupby_col}, {self.time_col}])` or set the `fit` method's
            `update_data_chronology` argument to `True`.
            """
                raise ValueError(error_str)

        test_ode_t0_times = data.drop_duplicates(
            subset=self.groupby_col, keep="first"
        ).copy()[self.time_col]
        if isinstance(self.ode_t0_time_val, int) or isinstance(
            self.ode_t0_time_val, float
        ):
            declared_t0 = np.repeat(self.ode_t0_time_val, len(test_ode_t0_times))
        if not np.all(test_ode_t0_times == declared_t0):
            error_str = """The declared initial timepoint values (`ode_t0_time_val`) for ODE solving do not match the first timepoint seen
            for each subject."""
            raise ValueError(error_str)
        return data

    def _record_params_idx(
        self,
        params: pd.DataFrame,
        params_name: str,
        params_idx_start: Optional[int] = None,
        params_idx: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> Tuple[Dict[str, Tuple[int, int]], int]:
        r"""Record start and end slice indices for a parameter block in the concatenated vector.

        Parameters
        ----------
        params : pd.DataFrame
            Parameter DataFrame whose flattened length defines the block size.
        params_name : str
            Name identifier for the parameter block (e.g. `'pop'`, `'sigma'`, `'omega'`, `'theta'`).
        params_idx_start : Optional[int], default=None
            Starting 0-based offset in the vector. Defaults to 0 if None.
        params_idx : Optional[Dict[str, Tuple[int, int]]], default=None
            Existing parameter index dictionary to update. Created if None.

        Returns
        -------
        Tuple[Dict[str, Tuple[int, int]], int]
            - Updated parameter slice dictionary mapping block names to `(start_idx, end_idx)`.
            - Next available start index (`end_idx`).
        """
        if params_idx is None:
            params_idx = {}
            params_idx_start = 0
            params_idx_end = 0
        params_idx_end = params_idx_start
        params_idx_end = params_idx_end + params.to_numpy().flatten().shape[0]
        params_idx[params_name] = (params_idx_start, params_idx_end)
        return params_idx, params_idx_end

    def _build_unpacker_static_kwargs(
        self,
        theta_total_len: int,
        params_idx_struct: ParamsIdx,
        total_n_params: int,
        theta_update_to_indices: Int[Array, "n_updated_thetas"],
        theta_update_from_indices: Int[Array, "n_updated_thetas"],
        fixed_params: Optional[Float[Array, "n_fixed_params"]],
        opt_params_combined_params_idx: Optional[Int[Array, "n_opt_params"]],
        fixed_params_combined_params_idx: Optional[Int[Array, "n_fixed_params"]],
        init_params_for_scaling: Optional[Float[Array, "total_n_params"]],
        padded_y_len: Sequence[int],
        scaling_factor: float = 1.0,
    ) -> UnpackerStaticKwargs:
        r"""Construct static keyword arguments for parameter unpacking in JAX.

        Organizes indexing slices, fixed parameters, extreme parameter boundaries, and
        scaling configurations required by `_jittable_param_unpack`.

        Parameters
        ----------
        theta_total_len : int
            Total number of fixed covariate effect parameters.
        params_idx_struct : ParamsIdx
            Structured namedtuple/dataclass storing index slices for all parameter blocks.
        total_n_params : int
            Total unconstrained parameter count across population, variance, and covariate terms.
        theta_update_to_indices : Int[Array, "n_updated_thetas"]
            Target index positions in the complete covariate design vector.
        theta_update_from_indices : Int[Array, "n_updated_thetas"]
            Source index positions in the estimated parameter vector.
        fixed_params : Optional[Float[Array, "n_fixed_params"]]
            Values of fixed parameters held constant during optimization.
        opt_params_combined_params_idx : Optional[Int[Array, "n_opt_params"]]
            Mapping indices from optimized slice to the full concatenated parameter vector.
        fixed_params_combined_params_idx : Optional[Int[Array, "n_fixed_params"]]
            Mapping indices from fixed slice to the full concatenated parameter vector.
        init_params_for_scaling : Optional[Float[Array, "total_n_params"]]
            Baseline parameter vector used for uncentering optimizer proposals.
        padded_y_len : Sequence[int]
            Observation timepoint counts per ODE compartment.
        scaling_factor : float, default=1.0
            Global parameter scaling factor.

        Returns
        -------
        UnpackerStaticKwargs
            Typed dictionary conforming to parameter unpacker specifications.
        """
        return UnpackerStaticKwargs(
            theta_total_len=theta_total_len,
            params_idx=params_idx_struct,
            total_n_params=total_n_params,
            omega_diag_size=self.n_subject_level_intercept_sds,
            theta_update_to_indices=theta_update_to_indices,
            theta_update_from_indices=theta_update_from_indices,
            fixed_params=fixed_params,
            opt_params_combined_params_idx=opt_params_combined_params_idx,
            fixed_params_combined_params_idx=fixed_params_combined_params_idx,
            init_params_for_scaling=init_params_for_scaling,
            omega_lower_chol_idx=list(zip(*self.omega_lower_chol_idx)) if getattr(self, "omega_lower_chol_idx", None) else None,
            use_full_omega=self.use_full_omega,
            optimize_sigma_on_log_scale=self.optimize_sigma_on_log_scale,
            optimize_omega_on_log_scale=self.optimize_omega_on_log_scale,
            sigma2_add_extreme_lower_clip=(
                self.extreme_bounds_config.sigma2_add_extreme_lower_clip
                if self.extreme_bounds_config.sigma2_add_extreme_lower_clip is not None
                else (1e-3 if "add" in self.sigma_types else 0.0)
            ),
            sigma2_add_extreme_upper_clip=self.extreme_bounds_config.sigma2_add_extreme_upper_clip,
            sigma_prop_extreme_lower_clip=(
                self.extreme_bounds_config.sigma_prop_extreme_lower_clip
                if self.extreme_bounds_config.sigma_prop_extreme_lower_clip is not None
                else (1e-3 if "prop" in self.sigma_types else 0.0)
            ),
            sigma_prop_extreme_upper_clip=self.extreme_bounds_config.sigma_prop_extreme_upper_clip,
            padded_y_len=list(padded_y_len),
            omega2_extreme_lower_clip=self.extreme_bounds_config.omega2_extreme_lower_clip,
            omega_chol_diag_extreme_lower_clip=self.extreme_bounds_config.omega_chol_diag_extreme_lower_clip,
            omega2_extreme_upper_clip=self.extreme_bounds_config.omega2_extreme_upper_clip,
            scaling_factor=scaling_factor,
            use_additive_sigma="add" in self.sigma_types,
            use_proportional_sigma="prop" in self.sigma_types,
            n_ode=self._n_ode,
            sigma_add_ode_indices=getattr(self, "sigma_add_ode_indices_", None),
            sigma_prop_ode_indices=getattr(self, "sigma_prop_ode_indices_", None),
            sigma_add_ode_slices=getattr(self, "sigma_add_ode_slices_", None),
            sigma_prop_ode_slices=getattr(self, "sigma_prop_ode_slices_", None),
            n_occ=getattr(self, "n_occ", 1) if getattr(self, "occasion_col", None) is not None else 1,
        )

    def _build_loss_static_kwargs(
        self,
        jax_bundle_out: Dict[str, Any],
        pop_coeffs_for_J_idx: Int[Array, "n_etas"],
        ivp_solvers: List[Dict[str, Any]],
        ode_coeffs_idx_map: Optional[Union[Dict[str, int], PopCoeffUnpackMap]] = None,
        use_jax_debug_print: bool = False,
        estimate_b_i_bool: bool = True,
        incoming_b_i: Optional[Float[Array, "n_subjects n_etas"]] = None,
    ) -> LossStaticKwargs:
        r"""Construct static keyword arguments for the JAX loss evaluation engine.

        Compiles solver arrays, initial state vectors, dosing mass arrays, and dimension masks
        into a typed structure passed to `create_jax_objective`.

        Parameters
        ----------
        jax_bundle_out : Dict[str, Any]
            Dictionary containing processed observation batches, time masks, and covariate tensors.
        pop_coeffs_for_J_idx : Int[Array, "n_etas"]
            Indices of population parameters subject to random inter-individual variation.
        ivp_solvers : List[Dict[str, Any]]
            Compiled Diffrax IVP solver dictionaries for each ODE compartment task.
        ode_coeffs_idx_map : Optional[Union[Dict[str, int], PopCoeffUnpackMap]], default=None
            Mapping between parameter names and ODE coefficient vector indices. Defaults to `self.ode_coeffs_idx_map_`.
        use_jax_debug_print : bool, default=False
            Whether to enable verbose host callback printing inside JAX compiled loops.
        estimate_b_i_bool : bool, default=True
            Whether individual random effects $\eta_i$ should be optimized via inner Laplace solver.
        incoming_b_i : Optional[Float[Array, "n_subjects n_etas"]], default=None
            Pre-computed empirical Bayes estimates of random effects when inner optimization is bypassed.

        Returns
        -------
        LossStaticKwargs
            Typed dictionary conforming to the FOCE-I loss engine static interface.
        """
        if ode_coeffs_idx_map is None:
            ode_coeffs_idx_map = self.ode_coeffs_idx_map_

        compiled_augdyn_ivp_solver_arr = []
        compiled_augdyn_ivp_solver_novmap_arr = []
        compiled_ivp_solver_arr = []
        compiled_ivp_solver_novmap_arr = []
        compile_2ndorder = (
            getattr(self, "exact_focei", False)
            or getattr(getattr(self, "jax_loss", None), "is_exact", False)
        )
        compile_3rdorder = getattr(self, "true_laplace", False)
        compiled_2ndorder_augdyn_ivp_solver_novmap_arr = [] if compile_2ndorder else None
        compiled_3rdorder_augdyn_ivp_solver_novmap_arr = [] if compile_3rdorder else None
        compositional_solver_configs = []
        for ode_i_ivp_solvers in ivp_solvers:
            compiled_augdyn_ivp_solver_arr.append(ode_i_ivp_solvers["jax_generic_augdyn_ivp_stiff_jittable_"])
            compiled_augdyn_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_generic_augdyn_ivp_stiff_jittable_novmap_"])
            compiled_ivp_solver_arr.append(ode_i_ivp_solvers["jax_generic_ivp_stiff_jittable_"])
            compiled_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_generic_ivp_stiff_jittable_novmap_"])
            compositional_solver_configs.append(ode_i_ivp_solvers.get("_compositional_solver_config"))
            if compile_2ndorder:
                compiled_2ndorder_augdyn_ivp_solver_novmap_arr.append(
                    ode_i_ivp_solvers.get("jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_")
                )
            if compile_3rdorder:
                compiled_3rdorder_augdyn_ivp_solver_novmap_arr.append(
                    ode_i_ivp_solvers.get("jax_generic_3rdorder_augdyn_ivp_stiff_jittable_novmap_")
                )

        return LossStaticKwargs(
            theta_data=jax_bundle_out["td_tensor"],
            pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
            padded_y=jax_bundle_out["padded_y"],
            subject_idx=jnp.array([i for i in range(jax_bundle_out['padded_y'][0].shape[0])], dtype=jnp.int32),
            use_jax_debug_print=use_jax_debug_print,
            subject_for_log_idx=jnp.array([0,], dtype=jnp.int32) if use_jax_debug_print else None,
            time_mask_y=jax_bundle_out["time_mask_y"],
            time_mask_J=jax_bundle_out["time_mask_J"],
            unpadded_y_len=jax_bundle_out["unpadded_y_len"],
            ode_t0_vals=[
                jnp.asarray(ode_i_t0_vals.to_numpy(dtype=np.float64) if hasattr(ode_i_t0_vals, "to_numpy") else ode_i_t0_vals, dtype=jnp.float64)
                for ode_i_t0_vals in self.ode_t0_vals
            ],
            compiled_augdyn_ivp_solver_arr=compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr=compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr=compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_3rdorder_augdyn_ivp_solver_novmap_arr=compiled_3rdorder_augdyn_ivp_solver_novmap_arr,
            compositional_solver_configs=compositional_solver_configs,
            compiled_ivp_solver_arr=compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr=compiled_ivp_solver_novmap_arr,
            use_surrogate_neg2ll=self.use_surrogate_neg2ll,
            use_full_omega=self.use_full_omega,
            optimizer_inner_tol=self.inner_optimizer_config.gtol,
            optimizer_inner_rtol=self.inner_optimizer_config.resolved_rtol,
            optimizer_inner_atol=self.inner_optimizer_config.resolved_atol,
            inner_optimizer_maxiter=self.inner_optimizer_config.maxiter,
            log_ode_coeff_extreme_upper_clip_outer=self.extreme_bounds_config.log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer=self.extreme_bounds_config.log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner=self.extreme_bounds_config.log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner=self.extreme_bounds_config.log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip=self.extreme_bounds_config.eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip=self.extreme_bounds_config.eta_for_log_scale_coeff_lower_clip,
            use_additive_sigma="add" in self.sigma_types,
            use_proportional_sigma="prop" in self.sigma_types,
            dose_mass=[
                jnp.asarray(ode_i_dose_t0.to_numpy(dtype=np.float64) if hasattr(ode_i_dose_t0, "to_numpy") else ode_i_dose_t0, dtype=jnp.float64)
                for ode_i_dose_t0 in self.dose_t0
            ],
            next_occ_teval_idx=[
                jnp.asarray(idx, dtype=jnp.int32) for idx in self.next_occ_teval_idx
            ] if getattr(self, "next_occ_teval_idx", None) is not None else None,
            subject_occ_active_status_per_ode=[
                jnp.asarray(m, dtype=jnp.bool_) for m in self.subject_occ_active_status_per_ode
            ] if getattr(self, "subject_occ_active_status_per_ode", None) is not None else None,
            n_ode=self._n_ode,
            subject_ode_active_status=jnp.array(self._subject_data_lookup['active_status'], dtype=jnp.bool),
            objective_regularization_func=self.objective_regularization_func,
            ode_coeffs_idx_map=ode_coeffs_idx_map,
            pop_coeff_unpack_map=self.pop_coeff_unpack_map_,
            omega_unpack_map=self.omega_unpack_map_,
            sigma_add_unpack_map=self.sigma_add_idx_map_,
            sigma_prop_unpack_map=self.sigma_prop_idx_map_,
            theta_unpack_map=self.theta_unpack_map_,
            estimate_b_i_bool=estimate_b_i_bool,
            incoming_b_i=incoming_b_i,
            reuse_inner_sensitivities=self.reuse_inner_sensitivities,
            reuse_omega_inversion=self.reuse_omega_inversion,
            propagate_sigma2_arr=getattr(self, "propagate_sigma2_arr_", None),
            dR_df_arr=getattr(self, "dR_df_arr_", None),
            dR_dsigma2_add_arr=getattr(self, "dR_dsigma2_add_arr_", None),
            dR_dsigma_prop_arr=getattr(self, "dR_dsigma_prop_arr_", None),
            publication_mode=getattr(self, "publication_mode", False),
            d2R_df2_arr=getattr(self, "d2R_df2_arr_", None),
            d2R_df_dsigma2_add_arr=getattr(self, "d2R_df_dsigma2_add_arr_", None),
            d2R_df_dsigma_prop_arr=getattr(self, "d2R_df_dsigma_prop_arr_", None),
            d3R_df3_arr=getattr(self, "d3R_df3_arr_", None),
            d3R_df2_dsigma2_add_arr=getattr(self, "d3R_df2_dsigma2_add_arr_", None),
            d3R_df2_dsigma_prop_arr=getattr(self, "d3R_df2_dsigma_prop_arr_", None),
            d3R_df_dsigma_prop2_arr=getattr(self, "d3R_df_dsigma_prop2_arr_", None),
            d2R_dsigma_prop2_arr=getattr(self, "d2R_dsigma_prop2_arr_", None),
            true_laplace=getattr(self, "true_laplace", False),
            obs_error_group_idx_add_arr=jax_bundle_out.get("obs_error_group_idx_add", None),
            obs_error_group_idx_prop_arr=jax_bundle_out.get("obs_error_group_idx_prop", None),
            n_error_groups_add=getattr(self, "n_error_groups_add_", None),
            n_error_groups_prop=getattr(self, "n_error_groups_prop_", None),
            sigma_add_ode_slices=getattr(self, "sigma_add_ode_slices_", None),
            sigma_prop_ode_slices=getattr(self, "sigma_prop_ode_slices_", None),
            n_occ=getattr(self, "n_occ", 1) if getattr(self, "occasion_col", None) is not None else 1,
            pop_coeff_w_iov_bi_idx=getattr(self, "pop_coeffs_w_iov_bi_idx_", None),
        )


    #@profile
    def fit2(
        self,
        data: pd.DataFrame,
        parallel: bool = False,
        parallel_n_jobs: int = -1,
        n_iters_per_checkpoint: int = 0,
        warm_start: bool = False,
        fit_id: Optional[uuid.UUID] = None,
        ci_level: Optional[Union[float, np.float64]] = 0.95,
        ci_distribution: Literal['t', 'z'] = 't',
        hessian_source: Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"] = "analytic",
        robust: bool = True,
        ci_type: Literal["both", "transformed", "wald"] = "both",
        hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
        omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
        use_gn_ift_in_hessian: bool = False,
        ci_method: Optional[Literal['bfgs', 'fd_exactJ', 'fisher_information', 'analytic_hessian', 'sandwich', 'observed_fisher', 'r_inv']] = None,
        perform_fit: bool = True,
        debug_fit: bool = False,
        return_objective_bundle: bool = False,
        fit_with_optimistix: bool = False,
        post_fit: bool = True,
        estimate_summary_stats: bool = False,
        significant_digits: Optional[int] = None,
        log_to_mlflow: Optional[bool] = None,
        log_advanced_mlflow: bool = True,
    ) -> Self:
        r"""Fit the nonlinear mixed-effects (NLME) compartmental model to observed pharmacokinetic data.

        Executes maximum likelihood or penalized quasi-likelihood estimation via First-Order
        Conditional Estimation with Interaction (FOCE-I), First-Order (FO), or Laplace approximation.
        Couples JAX-differentiated Diffrax ODE solvers with SciPy (e.g. `L-BFGS-B`, `SLSQP`) or
        Optimistix numerical optimizers.

        Parameters
        ----------
        data : pd.DataFrame
            Longitudinal dataset containing subject identifiers, times, doses, dependent variables,
            and covariates.
        parallel : bool, default=False
            Whether parallel fitting across multiple processes or threads is enabled.
        parallel_n_jobs : int, default=-1
            Number of CPU jobs to allocate if parallel fitting is enabled.
        n_iters_per_checkpoint : int, default=0
            Number of iterations between intermediate checkpoint saves (0 disables checkpointing).
        warm_start : bool, default=False
            Whether to initialize parameters from a prior fit result if present.
        fit_id : Optional[uuid.UUID], default=None
            Unique identifier for this fitting run. If None, a new UUID is generated.
        ci_level : Optional[Union[float, np.float64]], default=0.95
            Confidence interval level (e.g. 0.95 for 95% confidence intervals).
        ci_distribution : Literal['t', 'z'], default='t'
            Distribution used for critical value lookup ('t' for Student's t, 'z' for Normal).
        hessian_source : Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"], default="analytic"
            Curvature / information source forwarded to :meth:`post_fit`:
            - ``'analytic'`` *(Recommended)*: Stage 2/3 2nd-order outer Hessian ($\mathbf{R} = \tfrac{1}{2}\mathbf{H}_\beta$).
            - ``'bfgs'``: Optimizer inverse Hessian (`fit_result_.bfgs_hess_inv`).
            - ``'fd_exactJ'``: Finite-difference Jacobian of the JIT outer gradient.
            - ``'fisher_information'``: Empirical Fisher / Score Cross-Product (OPG / BHHH) computed purely
              from 1st-order per-subject gradients ($\mathbf{S}_{\text{unreg}} = \tfrac{1}{4} J^T J$, assuming
              $\mathbf{R} \approx \mathbf{S}$ under Bartlett's identity; not computable from an outer Hessian).
        robust : bool, default=True
            Covariance form: ``True`` selects Huber-White sandwich ($\mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$);
            ``False`` selects model-based Observed Fisher ($\mathbf{R}^{-1}$).
        ci_type : Literal["both", "transformed", "wald"], default="both"
            Confidence interval reporting format (`'transformed'`, `'wald'`, or `'both'`).
        hessian_method : Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"], default="auto"
            Outer Hessian evaluator used when ``hessian_source == 'analytic'``.
        omega_inv_mode : Literal["exact", "neumann_2nd"], default="exact"
            Matrix inversion mode for $\Omega$ in analytic outer Hessian evaluation.
        use_gn_ift_in_hessian : bool, default=False
            When ``True`` under ``hessian_source='analytic'``, substitutes an inner Gauss-Newton Hessian
            ($J_{y_i, b_i}^T W_i^{-1} J_{y_i, b_i} + \Omega^{-1}$) inside the IFT sensitivity $\frac{db_i^*}{d\beta}$
            (`nlmixr2` parity); distinct from Empirical Fisher OPG.
        ci_method : Optional[str], default=None
            Legacy alias mapping to ``(hessian_source, robust)`` (e.g. ``'observed_fisher'``,
            ``'analytic_hessian'``, ``'sandwich'``, ``'bfgs'``, ``'fd_exactJ'``, or ``'fisher_information'``
            for backward-compatible regression baselines).
        perform_fit : bool, default=True
            If False, compiles objective functions and sets up model structures without running optimization.
        debug_fit : bool, default=False
            If True, enables JAX debug printing (via `use_jax_debug_print=True`), JAX NaN/Inf checking
            (`jax.config.update("jax_debug_nans", True)`), and disables JIT during optimization.
            *Deprecation Note*: Previously, `debug_fit=True` returned `(_jax_objective_function, _opt_params, loss_static_kwargs, self)`
            and skipped optimization. That behavior is deprecated; use `return_objective_bundle=True` instead.
        return_objective_bundle : bool, default=False
            If True, compiles the un-jitted objective functions and returns `(_jax_objective_function, _opt_params, loss_static_kwargs, self)`
            without running optimization.
        fit_with_optimistix : bool, default=False
            If True, uses pure JAX Optimistix optimizers instead of SciPy wrappers.
        post_fit : bool, default=True
            If True, calculates individual empirical Bayes estimates ($b_i$), individual predictions
            (IPRED), population predictions (PRED), and residual diagnostics (CWRES, IWRES) following optimization.
        estimate_summary_stats : bool, default=False
            Whether to compute extended summary statistics across subject profiles.
        significant_digits : Optional[int], default=None
            Rounding precision for summary table outputs.
        log_advanced_mlflow : bool, default=True
            Whether to record extended training artifacts, residual plots, and parameter traces to MLflow.

        Returns
        -------
        Self
            Fitted `CompartmentalModel` instance with populated `fit_result_`, `fit_result_summary_`,
            and diagnostic attributes.
        """
        fit_id = uuid.uuid4() if fit_id is None else fit_id
        data = self._validate_data_chronology(data)
        if perform_fit and len(getattr(self, '_incompatible_frequentist_priors', [])) > 0 and (getattr(self, '_user_provided_regularization_func', None) is None):
            incomp_details = [
                f"'{p.param_name}' ({p.dist_name}): {p.incompatibility_reason}"
                for p in self._incompatible_frequentist_priors
            ]
            raise ValueError(
                "Cannot perform frequentist optimization with non-Normal priors that cannot be "
                "asymptotically converted to Normal distributions. Incompatible priors:\n  "
                + "\n  ".join(incomp_details)
                + "\nUse Normal (or convertible) priors, provide a custom `objective_regularization_func`, "
                "or fit using PyMC (`make_pymc_model`)."
            )
        #use the data in combination with the values in self.init_params_pd to create
        #the initial pop_coeffs, omegas, thetas and generate theta_data
        pop_coeffs, omegas, thetas, theta_data = self._assemble_pred_matrices(data, )
        #litterally init values for the opt of the eta, consider just setting these to zero by default and not allowing user to change?
        subject_level_intercept_init_vals = self.subject_level_intercept_init_vals

        # Unpack pre-computed parameter structures from initialization
        params_idx = self.params_idx_
        init_params_jax = self.init_params_jax_
        pop_coeffs_jax = self.pop_coeffs_jax_
        omega_diag_names_jax = self.omega_diag_names_jax_
        theta_jax = self.theta_jax_
        fit_result_summary = self.fit_result_summary_template.copy()

        theta_data_jax = [_ode_i_theta_data.to_dict(orient='list') for _ode_i_theta_data in theta_data]
        theta_data_jax = [{i: np.array(ode_i_theta_data_jax[i]) for i in ode_i_theta_data_jax}
                          for ode_i_theta_data_jax in theta_data_jax]

        init_params_for_scaling = self._init_params_for_scaling
        _total_n_params = self._total_n_params
        _fixed_params = self._fixed_params
        fixed_params_combined_params_idx = self._fixed_params_combined_params_idx
        opt_params_combined_params_idx = self._opt_params_combined_params_idx

        if warm_start and getattr(self, "fit_result_", None) is not None and getattr(self.fit_result_, "x", None) is not None:
            _opt_params = np.asarray(self.fit_result_.x, dtype=np.float64).copy()
        elif self.center_log_scale_params:
            _init_params = np.zeros(_total_n_params)
            _opt_params = _init_params[opt_params_combined_params_idx]
        else:
            _init_params = np.copy(self.init_params_)
            _opt_params = _init_params[opt_params_combined_params_idx]
        self.init_opt_params_ = _opt_params
        self.init_opt_params_jax_ = jnp.asarray(_opt_params, dtype=jnp.float64)
        _opt_bounds = None

        #----------JAX Setup-------------
        if debug_fit and not return_objective_bundle:
            warnings.warn(
                "Passing `debug_fit=True` to return the un-jitted objective bundle is deprecated. "
                "Use `return_objective_bundle=True` instead to retrieve the JAX functions, or "
                "`perform_fit=False` to inspect configured model attributes. In a future release, "
                "`debug_fit=True` will only toggle runtime debug printing and NaN checks without returning early.",
                DeprecationWarning,
                stacklevel=2,
            )
            return_objective_bundle = True

        if debug_fit:
            jax.config.update("jax_debug_nans", True)

        params_idx_struct = self.params_idx_struct_

        jax_bundle_out = self._assemble_pred_matrices_jax(init_params_jax, theta_data_jax, params_idx)
        pop_coeff_cols = {c:idx for idx, c in enumerate(pop_coeffs_jax)}
        omega_diag_cols = omega_diag_names_jax
        if self.use_full_omega:
            pop_coeffs_for_J_idx = [pop_coeff_cols[i] for i in pop_coeff_cols if i[0] in [i[0][0] for i in omega_diag_cols]]
        else:
            pop_coeffs_for_J_idx = [pop_coeff_cols[i] for i in pop_coeff_cols if i[0] in [i[0] for i in omega_diag_cols]]

        pop_coeffs_for_J_idx = np.array(pop_coeffs_for_J_idx, dtype=np.int32)
        if theta_jax is not None:
            theta_base_cols = {c:idx for idx, c in enumerate(theta_jax)}
        else:
            theta_base_cols = {}
        theta_data_tensor_cols = jax_bundle_out['td_tensor_cols']
        theta_total_len = len(theta_data_tensor_cols)
        theta_update_to_indices = np.array([
            idx for idx, p in enumerate(theta_data_tensor_cols)
            if p in theta_base_cols
        ], dtype = np.int32)
        theta_update_from_indices = np.array([
            theta_base_cols[p] for p in theta_data_tensor_cols
            if p in theta_base_cols
        ], np.int32)
        ode_coeffs_idx_map = self.ode_coeffs_idx_map_
        ivp_solvers = self._compile_jax_ivp_solvers(pop_coeffs_for_J_idx=pop_coeffs_for_J_idx,
                                                    ode_coeffs_idx_map = ode_coeffs_idx_map
                                                    )
        self.ivp_solvers_ = ivp_solvers
        # Build typed static configuration dictionaries for parameter unpacking and loss evaluation
        unpacker_static_kwargs = self._build_unpacker_static_kwargs(
            theta_total_len=theta_total_len,
            params_idx_struct=params_idx_struct,
            total_n_params=_total_n_params,
            theta_update_to_indices=theta_update_to_indices,
            theta_update_from_indices=theta_update_from_indices,
            fixed_params=_fixed_params,
            opt_params_combined_params_idx=opt_params_combined_params_idx,
            fixed_params_combined_params_idx=fixed_params_combined_params_idx,
            init_params_for_scaling=init_params_for_scaling,
            padded_y_len=[ode_i_padded_y.shape[1] for ode_i_padded_y in jax_bundle_out["padded_y"]],
        )

        incoming_b_i = None
        if warm_start and getattr(self, "fit_result_", None) is not None and getattr(self.fit_result_, "b_i", None) is not None:
            incoming_b_i = jnp.asarray(self.fit_result_.b_i, dtype=jnp.float64)

        loss_static_kwargs = self._build_loss_static_kwargs(
            jax_bundle_out=jax_bundle_out,
            pop_coeffs_for_J_idx=pop_coeffs_for_J_idx,
            ivp_solvers=ivp_solvers,
            ode_coeffs_idx_map=ode_coeffs_idx_map,
            use_jax_debug_print=debug_fit,
            estimate_b_i_bool=True,
            incoming_b_i=incoming_b_i,
        )

        self.unpacker_static_kwargs_ = unpacker_static_kwargs
        self.loss_static_kwargs_ = loss_static_kwargs
        self._resolve_sensitivity_order_spec(
            include_ci_spec=True,
            emit_warnings=True,
            context="fit",
        )
        return_bundle_during_fit = True
        fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(unpacker_static_kwargs=unpacker_static_kwargs,
                                                          loss_static_kwargs=loss_static_kwargs,
                                                       jittable_loss = self.jax_loss,
                                                       jit_returns=not (debug_fit or return_objective_bundle),
                                                       return_bundle_during_fit=return_bundle_during_fit
                                                       )
        _jax_objective_function_predict_, predict_unpack =  predict_objective_and_unpack
        _jax_objective_function, _jax_objective_grad, _jax_obj_and_grad = fit_objective_and_grad
        self._jax_objective_function_predict_ = _jax_objective_function_predict_
        self._predict_unpack_ = predict_unpack
        self._jax_objective_function_ = _jax_objective_function
        self._jax_objective_grad_ = _jax_objective_grad
        self._jax_obj_and_grad_ = _jax_obj_and_grad
        self._compiled_objective_snapshot_ = self._post_fit_loss_config_snapshot()
        if _jax_objective_grad is None:
            _gradient_is_available = False
        if return_objective_bundle:
            return _jax_objective_function, _opt_params, loss_static_kwargs, self


        #--------------------------------

        self.fit_id = fit_id
        id_str = self._generate_fitted_model_name(ignore_fit_status=True)
        checkpoint_filename = f"{id_str}.jb"
        # checkpoint_filepath = os.path.join('logs', checkpoint_filename)
        use_mlflow = self.log_to_mlflow if log_to_mlflow is None else bool(log_to_mlflow)

        if use_mlflow:
            self._initalize_mlflow_experiment()
            run_context = mlflow.start_run(run_name=id_str)
        else:
            run_context = nullcontext()

        with run_context as run:
            if use_mlflow and run is not None:
                self.mlflow_run_id_ = run.info.run_id
                mlf_manager = MLflowRunManager(self)
                mlf_manager.log_pre_fit(theta_data, fit_result_summary)
                jax_mlf_callback = mlf_manager.create_step_callback(
                    _jax_objective_function, params_idx_struct, unpacker_static_kwargs
                )
            else:
                self.mlflow_run_id_ = None
                mlf_manager = None
                jax_mlf_callback = None
            if perform_fit:
                if len(_opt_params) == 0:
                    print("\nAll parameters are fixed; evaluating objective without optimization.")
                    t0_opt = time.perf_counter()
                    eval_res = _jax_objective_function(jnp.zeros((0,), dtype=jnp.float64))
                    if isinstance(eval_res, tuple) and len(eval_res) == 2:
                        eval_loss, eval_aux = eval_res
                    else:
                        eval_loss = eval_res
                        eval_aux = None
                    opt_time = time.perf_counter() - t0_opt

                    class _FixedOptState:
                        fun_val = eval_loss
                        num_fun_eval = 1
                        iter_num = 0
                        success = True
                        hess_inv = np.zeros((0, 0), dtype=np.float64)
                        aux = eval_aux
                        execution_time = opt_time

                    self.fit_result_ = FitResult(
                        fit_method='fixed',
                        x=np.zeros((0,), dtype=np.float64),
                        state=_FixedOptState(),
                        fun=float(eval_loss),
                        nfev=1,
                        nit=0,
                        success=True,
                        aux=eval_aux,
                        bfgs_hess_inv=np.zeros((0, 0), dtype=np.float64),
                        run_id=self.mlflow_run_id_,
                        fit_id=self.fit_id,
                        opt_time=opt_time,
                        execution_time=opt_time,
                    )
                    self._mlf_manager_ = mlf_manager
                    if mlf_manager is not None:
                        mlf_manager.log_fit_completion(self.fit_result_)

                    if post_fit:
                        return self.post_fit(
                            ci_level=ci_level,
                            ci_distribution=ci_distribution,
                            hessian_source=hessian_source,
                            robust=robust,
                            ci_type=ci_type,
                            hessian_method=hessian_method,
                            omega_inv_mode=omega_inv_mode,
                            ci_method=ci_method,
                            estimate_summary_stats=estimate_summary_stats,
                            significant_digits=significant_digits,
                            log_to_mlflow=use_mlflow,
                            log_advanced_mlflow=log_advanced_mlflow,
                        )
                    try:
                        out = deepcopy(self)
                    except TypeError as e:
                        print(f"Returning `CompartmentalModel` without `deepcopy` due to:\n{e}")
                        out = self
                    return out

                use_optimistix = self.outer_optimizer.startswith("optimistix")
                if fit_with_optimistix:
                    warnings.warn(
                        "`fit_with_optimistix` in fit2() is deprecated; set `outer_optimizer` via `optimizer_config` instead.",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    use_optimistix = True

                callback = jax_mlf_callback
                jax_callback = jax_mlf_callback

                if use_optimistix:
                    optx_opts = self.outer_optimizer_config.to_optimistix_options()
                    if self.optimistix_options:
                        optx_opts.update(self.optimistix_options)
                    if self.outer_optimizer == "optimistix-bfgs":
                        default_solver = optx.BFGS(
                            rtol=optx_opts['rtol'],
                            atol=optx_opts['atol'],
                        )
                    else:
                        default_solver = optx.LBFGS(
                            rtol=optx_opts['rtol'],
                            atol=optx_opts['atol'],
                            history_length=optx_opts['history_length'],
                        )
                    solver = optx_opts.get('solver', default_solver)
                    init_params = jnp.array(_opt_params, dtype=jnp.float64)
                    scale_params_by_grad = optx_opts.get('scale_params_by_grad', True)
                    max_steps = optx_opts.get('max_steps', 10000)
                    base_scaling = unpacker_static_kwargs.get('scaling_factor', 1.0)
                    if base_scaling is None:
                        base_scaling = 1.0
                    base_scaling_arr = np.asarray(base_scaling, dtype=np.float64)
                    if np.any(base_scaling_arr == 0.0):
                        raise ValueError("unpacker_static_kwargs['scaling_factor'] must be non-zero.")

                    if scale_params_by_grad:
                        print("Determining grad scaling factor and regenerating objectives")
                        grad_f = jax.grad(_jax_objective_function, has_aux=return_bundle_during_fit)
                        grad, aux = grad_f(
                            init_params,
                            {'unpacker_kwargs': {'scaling_factor': base_scaling}, 'loss_kwargs': {}},
                        )
                        grad_scale = 1 / np.maximum((np.abs(grad) + 1e-10), 1.0)
                        init_params = init_params / grad_scale
                    else:
                        grad_scale = 1.0

                    eff_scaling = base_scaling * grad_scale

                    print(f"\nStarting Optimization ({self.outer_optimizer})")
                    t0_opt = time.perf_counter()
                    sol = optx_minimize(
                        _jax_objective_function,
                        solver,
                        init_params,
                        has_aux=True,
                        max_steps=max_steps,
                        args={'unpacker_kwargs': {'scaling_factor': eff_scaling}, 'loss_kwargs': {}},
                    )
                    opt_time = time.perf_counter() - t0_opt
                    print(f"Completed Optimization ({self.outer_optimizer}) in {opt_time:.2f}s\n")
                    bfgs_hess_inv = None
                    self.fit_result_ = FitResult(
                        fit_method='optimistix',
                        x=sol.value * grad_scale,
                        state=sol.state,
                        fun=sol.aux['outer_objective_loss'],
                        nit=sol.stats['num_steps'],
                        success=bool(sol.state.terminate and (sol.stats['num_steps'] < sol.stats['max_steps'])),
                        optx_result=optx.RESULTS[sol.result],
                        optx_sol=sol,
                        aux=sol.aux,
                        bfgs_hess_inv=bfgs_hess_inv,
                        run_id=self.mlflow_run_id_,
                        fit_id=self.fit_id,
                        opt_time=opt_time,
                    )
                    if getattr(self.fit_result_, "aux", None) is not None and isinstance(self.fit_result_.aux, dict) and "b_i" in self.fit_result_.aux:
                        self.fit_result_.b_i = np.asarray(self.fit_result_.aux["b_i"])
                else:
                    solver, log_step_cb = self._build_scipy_solver_and_callback(
                        obj_and_grad_fn=_jax_obj_and_grad,
                        user_callback=jax_callback,
                        has_aux=return_bundle_during_fit,
                        jit_override=False if hasattr(_jax_obj_and_grad, "_cache_size") else (not debug_fit),
                    )

                    log_init_param_metrics = True
                    if log_init_param_metrics and mlf_manager is not None:
                        mlf_manager.log_initial_step(jax_callback, _opt_params, solver)
                    extreme_bounds = None

                    print("\nStarting Optimization")
                    t0_opt = time.perf_counter()
                    fit_args = getattr(self, "_fit_args_", None)
                    if fit_args is not None:
                        res = solver.run(
                            jnp.array(_opt_params, dtype=jnp.float64),
                            extreme_bounds,
                            fit_args,
                        )
                    else:
                        res = solver.run(
                            init_params=jnp.array(_opt_params, dtype=jnp.float64),
                            bounds=extreme_bounds,
                        )
                    opt_time = time.perf_counter() - t0_opt
                    print(f"Completed Optimization in {opt_time:.2f}s\n")
                    fitted_params, fitted_state = res
                    bfgs_hess_inv = fitted_state.hess_inv
                    fit_success = bool(fitted_state.success)
                    if log_step_cb is not None and log_step_cb.termination_requested:
                        fit_success = True
                    self.fit_result_ = FitResult(
                        fit_method='jaxopt-scipy',
                        x=fitted_params,
                        state=fitted_state,
                        fun=fitted_state.fun_val,
                        nfev=fitted_state.num_fun_eval,
                        nit=fitted_state.iter_num,
                        success=fit_success,
                        aux=getattr(fitted_state, 'aux', None),
                        bfgs_hess_inv=bfgs_hess_inv,
                        run_id=self.mlflow_run_id_,
                        fit_id=self.fit_id,
                        opt_time=opt_time,
                        execution_time=getattr(fitted_state, 'execution_time', None),
                    )
                    if getattr(self.fit_result_, "aux", None) is not None and isinstance(self.fit_result_.aux, dict) and "b_i" in self.fit_result_.aux:
                        self.fit_result_.b_i = np.asarray(self.fit_result_.aux["b_i"])

                self._mlf_manager_ = mlf_manager
                if mlf_manager is not None:
                    mlf_manager.log_fit_completion(self.fit_result_)

                if post_fit:
                    return self.post_fit(
                        ci_level=ci_level,
                        ci_distribution=ci_distribution,
                        hessian_source=hessian_source,
                        robust=robust,
                        ci_type=ci_type,
                        hessian_method=hessian_method,
                        omega_inv_mode=omega_inv_mode,
                        use_gn_ift_in_hessian=use_gn_ift_in_hessian,
                        ci_method=ci_method,
                        estimate_summary_stats=estimate_summary_stats,
                        significant_digits=significant_digits,
                        log_to_mlflow=use_mlflow,
                        log_advanced_mlflow=log_advanced_mlflow,
                    )

        try:
            out = deepcopy(self)
        except TypeError as e:
            print(f"Returning `CompartmentalModel` without `deepcopy` due to:\n{e}")
            out = self
        return out


    def get_final_params(self, centered: bool = False) -> jnp.ndarray:
        """
        Returns the final fitted parameter vector.

        Parameters
        ----------
        centered : bool, default False
            If True, returns the internal centered parameters from the optimizer (self.fit_result_.x).
            If False, uncenters the parameters by adding init_params_for_scaling[opt_idx],
            returning the natural/uncentered log-scale parameter vector.

        Returns
        -------
        jnp.ndarray
            Parameter array.
        """
        if self.fit_result_ is None:
            raise ValueError("Model must be fitted before calling get_final_params().")
        x = jnp.asarray(self.fit_result_.x)
        if centered:
            return x
        unpacker_kwargs = getattr(self, "unpacker_static_kwargs_", None)
        if unpacker_kwargs is not None and "init_params_for_scaling" in unpacker_kwargs:
            scaling = unpacker_kwargs["init_params_for_scaling"]
            opt_idx = getattr(self, "_opt_params_combined_params_idx", None)
            if opt_idx is not None:
                return x + jnp.asarray(scaling[opt_idx])
            return x + jnp.asarray(scaling[: len(x)])
        return x

    def evaluate_objective(
        self,
        params: Optional[Union[np.ndarray, jnp.ndarray, Sequence[float]]] = None,
        b_i: Optional[Union[np.ndarray, jnp.ndarray]] = None,
        estimate_b_i: Optional[bool] = None,
        params_are_centered: Optional[bool] = None,
        include_regularization: bool = True,
        return_aux: bool = False,
        use_cached_aux: bool = False,
    ) -> Union[float, Tuple[Any, Any]]:
        """
        Evaluates the objective function at given or fitted parameter values.

        Parameters
        ----------
        params : Optional[Array-like], default None
            Parameter vector. If None, uses fitted parameters (self.fit_result_.x).
        b_i : Optional[Array-like], default None
            Subject random effects array. If provided, disables empirical Bayes estimation.
        estimate_b_i : Optional[bool], default None
            Whether to estimate b_i. If False and b_i is None, uses fitted b_i.
        params_are_centered : Optional[bool], default None
            Whether params is centered. Defaults to True if params is None, False if params is provided.
        include_regularization : bool, default True
            Whether to include regularization penalty (e.g. priors/L2 penalty).
        return_aux : bool, default False
            Whether to return (loss, aux_dict) bundle. If False, returns float loss.
        use_cached_aux : bool, default False
            Whether to use cached aux from fit_result_ if available and evaluating at default params.

        Returns
        -------
        Union[float, Tuple[Any, Any]]
            Objective loss value or (loss, aux_dict) bundle.
        """
        if (
            use_cached_aux
            and params is None
            and b_i is None
            and (estimate_b_i is None or estimate_b_i is True)
            and include_regularization
            and getattr(self, "_compiled_objective_snapshot_", None) == self._post_fit_loss_config_snapshot()
        ):
            if hasattr(self, "fit_result_") and self.fit_result_ is not None:
                if hasattr(self.fit_result_, "aux") and isinstance(self.fit_result_.aux, dict):
                    loss_val = deepcopy(
                        self.fit_result_.aux.get(
                            "outer_objective_loss", getattr(self.fit_result_, "fun", None)
                        )
                    )
                    loss_bundle = (loss_val, deepcopy(self.fit_result_.aux))
                    return loss_bundle if return_aux else float(loss_val)

        if params is None:
            if self.fit_result_ is None:
                raise ValueError("Model must be fitted before evaluating objective with default parameters.")
            params_val = jnp.asarray(self.fit_result_.x)
            is_centered = True if params_are_centered is None else params_are_centered
        else:
            params_val = jnp.asarray(params)
            is_centered = False if params_are_centered is None else params_are_centered

        if not is_centered:
            unpacker_kwargs = getattr(self, "unpacker_static_kwargs_", None)
            if unpacker_kwargs is not None and "init_params_for_scaling" in unpacker_kwargs:
                scaling = unpacker_kwargs["init_params_for_scaling"]
                opt_idx = getattr(self, "_opt_params_combined_params_idx", None)
                if opt_idx is not None:
                    params_val = params_val - jnp.asarray(scaling[opt_idx])
                else:
                    params_val = params_val - jnp.asarray(scaling[: len(params_val)])

        self._ensure_post_fit_closures_and_loss_kwargs(recompile_objective=True)

        custom_needed = (b_i is not None) or (estimate_b_i is False) or (not include_regularization)
        if not custom_needed:
            if return_aux:
                _jax_obj_and_grad = getattr(self, "_jax_obj_and_grad_", None)
                if _jax_obj_and_grad is not None:
                    loss_bundle, _ = _jax_obj_and_grad(params_val)
                    return loss_bundle
                _predict_fn = getattr(self, "_jax_objective_function_predict_", None)
                if _predict_fn is not None:
                    return _predict_fn(params_val)
            else:
                _obj_fn = getattr(self, "_jax_objective_function_", None)
                if _obj_fn is not None:
                    res = _obj_fn(params_val)
                    if isinstance(res, (tuple, list)):
                        return float(res[0])
                    return float(res)

        # Custom compilation branch (e.g. fixed eta or unregularized)
        loss_static = self.loss_static_kwargs_.copy()
        unpacker_static = self.unpacker_static_kwargs_.copy()

        if (b_i is not None) or (estimate_b_i is False):
            loss_static["estimate_b_i_bool"] = False
            if b_i is not None:
                loss_static["incoming_b_i"] = jnp.asarray(b_i)
            elif hasattr(self, "fit_result_") and getattr(self.fit_result_, "b_i", None) is not None:
                loss_static["incoming_b_i"] = jnp.asarray(self.fit_result_.b_i)
            else:
                raise ValueError("estimate_b_i is False but no b_i provided and model has no fitted b_i.")

        if not include_regularization:
            from .jax_utils import objective_l2_passthrough
            loss_static["objective_regularization_func"] = objective_l2_passthrough

        fit_obj_and_grad, _ = create_jax_objective(
            unpacker_static_kwargs=unpacker_static,
            loss_static_kwargs=loss_static,
            jittable_loss=self.jax_loss,
            jit_returns=True,
            return_bundle_during_fit=True,
        )
        fn_loss, _, _ = fit_obj_and_grad
        loss_val, aux = fn_loss(params_val)
        if return_aux:
            return (loss_val, aux)
        return float(loss_val)

    def _ensure_2ndorder_solvers_compiled(
        self,
        jet_mode: Optional[Literal["analytic", "anchored_fd"]] = None,
    ) -> None:
        """Ensure 2nd-order augmented dynamics IVP solvers are compiled for `jet_mode`."""
        self._ensure_post_fit_closures_and_loss_kwargs(recompile_objective=False)
        target_jet_mode: Literal["analytic", "anchored_fd"] = (
            jet_mode if jet_mode is not None else getattr(self, "compositional_jet_mode", "analytic")
        )
        target_fd_eps = getattr(self, "compositional_fd_eps", 1e-5)
        target_scale_fd = getattr(self, "compositional_scale_fd_step", True)

        pop_coeff_w_iov_bi_idx = getattr(self, "pop_coeffs_w_iov_bi_idx_", None)
        has_iov = pop_coeff_w_iov_bi_idx is not None and len(pop_coeff_w_iov_bi_idx) > 0
        has_occ_covs = getattr(self, "_has_occasion_varying_covariates_", False)
        is_multi_occ = bool(
            getattr(self, "is_multi_occ", False)
            or (getattr(self, "occasion_col", None) is not None and getattr(self, "n_occ", 1) > 1)
        )
        is_comp_iov = bool(is_multi_occ and (has_iov or has_occ_covs))

        loss_kw = getattr(self, "loss_static_kwargs_", None)
        if loss_kw is not None:
            existing_arr = loss_kw.get("compiled_2ndorder_augdyn_ivp_solver_novmap_arr")
            existing_cfgs = loss_kw.get("compositional_solver_configs")
            if (
                existing_arr is not None
                and len(existing_arr) == self._n_ode
                and all(
                    s is not None
                    and getattr(s, "keywords", {}).get("jet_mode") == target_jet_mode
                    and getattr(s, "keywords", {}).get("fd_eps") == target_fd_eps
                    and getattr(s, "keywords", {}).get("scale_fd_step") == target_scale_fd
                    and (not (not is_comp_iov and target_jet_mode == "analytic") or getattr(s, "keywords", {}).get("aug_ode_func") is not None)
                    and (not (not is_comp_iov and target_jet_mode == "anchored_fd") or getattr(s, "keywords", {}).get("aug_1st_ode_func") is not None)
                    for s in existing_arr
                )
                and existing_cfgs is not None
                and len(existing_cfgs) == self._n_ode
                and all(
                    c is not None
                    and (not (is_comp_iov and target_jet_mode == "analytic") or c.get("comp_2nd_ode_func") is not None)
                    for c in existing_cfgs
                )
            ):
                return

        if not hasattr(self, "ivp_solvers_") or self.ivp_solvers_ is None:
            pop_coeffs_for_J_idx = getattr(self, "pop_coeffs_for_J_idx_", None)
            if pop_coeffs_for_J_idx is None and loss_kw is not None:
                pop_coeffs_for_J_idx = loss_kw.get("pop_coeffs_for_J_idx") or loss_kw.get("pop_coeff_for_J_idx")
            ode_coeffs_idx_map = getattr(self, "ode_coeffs_idx_map_", None)
            if ode_coeffs_idx_map is None and loss_kw is not None:
                ode_coeffs_idx_map = loss_kw.get("ode_coeffs_idx_map")
            self.ivp_solvers_ = self._compile_jax_ivp_solvers(
                pop_coeffs_for_J_idx=pop_coeffs_for_J_idx,
                ode_coeffs_idx_map=ode_coeffs_idx_map,
                compile_augdyn=True,
                compile_2ndorder=True,
            )

        compiled_2ndorder_list = []
        comp_solver_configs = []

        for i in range(self._n_ode):
            ode_i_ivp_solvers = self.ivp_solvers_[i]
            by_mode = ode_i_ivp_solvers.setdefault("_2ndorder_by_jet_mode", {})
            existing_2nd = by_mode.get(target_jet_mode)
            if existing_2nd is None:
                cand_2nd = ode_i_ivp_solvers.get("jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_")
                if cand_2nd is not None and getattr(cand_2nd, "keywords", {}).get("jet_mode") == target_jet_mode:
                    existing_2nd = cand_2nd

            comp_cfg = ode_i_ivp_solvers.get("_compositional_solver_config")
            if (
                existing_2nd is not None
                and getattr(existing_2nd, "keywords", {}).get("fd_eps") == target_fd_eps
                and getattr(existing_2nd, "keywords", {}).get("scale_fd_step") == target_scale_fd
                and (not (not is_comp_iov and target_jet_mode == "analytic") or getattr(existing_2nd, "keywords", {}).get("aug_ode_func") is not None)
                and (not (not is_comp_iov and target_jet_mode == "anchored_fd") or getattr(existing_2nd, "keywords", {}).get("aug_1st_ode_func") is not None)
                and comp_cfg is not None
                and (not (is_comp_iov and target_jet_mode == "analytic") or comp_cfg.get("comp_2nd_ode_func") is not None)
            ):
                by_mode[target_jet_mode] = existing_2nd
                ode_i_ivp_solvers["jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_"] = existing_2nd
                compiled_2ndorder_list.append(existing_2nd)
                comp_solver_configs.append(comp_cfg)
                continue

            base_solver = (
                ode_i_ivp_solvers.get("jax_generic_augdyn_ivp_stiff_jittable_novmap_")
                or ode_i_ivp_solvers.get("jax_generic_ivp_stiff_jittable_novmap_")
            )
            if base_solver is None and comp_cfg is None:
                raise ValueError(f"No base IVP solver found for ODE {i} to compile 2nd-order solver.")

            ode_0th = ode_i_ivp_solvers.get("jax_generic_ivp_stiff_jittable_novmap_")
            cfg_src = comp_cfg if comp_cfg is not None else {}
            _ode_func = cfg_src.get("ode_func") or ode_0th.keywords["ode_func"]
            _get_init_state = cfg_src.get("get_initial_state_func") or ode_0th.keywords["get_initial_state_func"]
            _calc_observable = cfg_src.get("calc_observable_func") or ode_0th.keywords["calc_observable_func"]
            ode_i_tspan_jax = cfg_src.get("tspan") if cfg_src.get("tspan") is not None else ode_0th.keywords["tspan"]
            ode_i_teval_jax = cfg_src.get("teval") if cfg_src.get("teval") is not None else ode_0th.keywords["teval"]

            base_kw = getattr(base_solver, "keywords", {}) if base_solver is not None else {}
            dt0 = cfg_src.get("dt0", base_kw.get("dt0", self.augdyn_ode_dt0 if self.augdyn_ode_dt0 is not None else 0.1))
            diffrax_solver = cfg_src.get("diffrax_solver") or base_kw.get(
                "diffrax_solver",
                self._resolve_diffrax_solver(self.augdyn_ode_solver if self.augdyn_ode_solver is not None else self.ode_solver),
            )
            diffrax_step_ctrl = getattr(
                self,
                "augdyn_2ndorder_ode_stepsize_controller",
                cfg_src.get("diffrax_step_ctrl") or base_kw.get("diffrax_step_ctrl", self.augdyn_ode_stepsize_controller),
            )
            maxsteps = cfg_src.get(
                "diffrax_max_steps",
                base_kw.get("diffrax_max_steps", self.augdyn_ode_max_steps if self.augdyn_ode_max_steps is not None else 1000000),
            )
            pop_coeffs_for_J_idx = cfg_src.get("pop_coeff_for_J_idx")
            if pop_coeffs_for_J_idx is None:
                pop_coeffs_for_J_idx = base_kw.get("pop_coeff_for_J_idx", getattr(self, "pop_coeffs_for_J_idx_", None))
            if pop_coeffs_for_J_idx is None and loss_kw is not None:
                pop_coeffs_for_J_idx = loss_kw.get("pop_coeff_for_J_idx")
            pop_coeff_w_iov = cfg_src.get("pop_coeff_w_iov_bi_idx", base_kw.get("pop_coeff_w_iov_bi_idx", pop_coeff_w_iov_bi_idx))
            reset_state = cfg_src.get("reset_state_on_occasion", base_kw.get("reset_state_on_occasion", getattr(self, "reset_state_on_occasion", False)))

            if is_multi_occ:
                comp_1st_ode_func = cfg_src.get("comp_1st_ode_func") or create_compositional_1storder_ode(_ode_func)
                comp_2nd_ode_func = (
                    cfg_src.get("comp_2nd_ode_func") or create_compositional_2ndorder_ode(_ode_func)
                    if target_jet_mode == "analytic"
                    else cfg_src.get("comp_2nd_ode_func")
                )
            else:
                comp_1st_ode_func = cfg_src.get("comp_1st_ode_func")
                comp_2nd_ode_func = cfg_src.get("comp_2nd_ode_func")
            aug_1st_ode_func = (
                None
                if is_comp_iov
                else (cfg_src.get("aug_1st_ode_func") or create_aug_dynamics_ode(_ode_func))
            )
            aug2_ode_func = (
                None
                if (is_comp_iov or target_jet_mode != "analytic")
                else (cfg_src.get("aug_2nd_ode_func") or create_2ndorder_aug_dynamics_ode(_ode_func))
            )

            updated_cfg = {
                "ode_func": _ode_func,
                "aug_1st_ode_func": aug_1st_ode_func,
                "aug_2nd_ode_func": aug2_ode_func if aug2_ode_func is not None else cfg_src.get("aug_2nd_ode_func"),
                "comp_1st_ode_func": comp_1st_ode_func,
                "comp_2nd_ode_func": comp_2nd_ode_func,
                "comp_3rd_ode_func": cfg_src.get("comp_3rd_ode_func"),
                "get_initial_state_func": _get_init_state,
                "calc_observable_func": _calc_observable,
                "tspan": ode_i_tspan_jax,
                "teval": ode_i_teval_jax,
                "dt0": dt0,
                "diffrax_solver": diffrax_solver,
                "diffrax_step_ctrl": diffrax_step_ctrl,
                "diffrax_max_steps": maxsteps,
                "pop_coeff_for_J_idx": pop_coeffs_for_J_idx,
                "pop_coeff_w_iov_bi_idx": pop_coeff_w_iov,
                "reset_state_on_occasion": reset_state,
                "occ_varying_theta": has_occ_covs,
            }
            ode_i_ivp_solvers["_compositional_solver_config"] = updated_cfg

            partial_solve_ivp_2nd = partial(
                self._solve_2ndorder_augdyn_generic_ivp_jax_worker,
                ode_func=_ode_func,
                aug_1st_ode_func=aug_1st_ode_func,
                aug_ode_func=aug2_ode_func,
                get_initial_state_func=_get_init_state,
                calc_observable_func=_calc_observable,
                tspan=ode_i_tspan_jax,
                teval=ode_i_teval_jax,
                diffrax_solver=diffrax_solver,
                diffrax_step_ctrl=diffrax_step_ctrl,
                dt0=dt0,
                diffrax_max_steps=maxsteps,
                pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
                pop_coeff_w_iov_bi_idx=pop_coeff_w_iov,
                reset_state_on_occasion=reset_state,
                comp_1st_ode_func=comp_1st_ode_func,
                comp_2nd_ode_func=comp_2nd_ode_func,
                occ_varying_theta=has_occ_covs,
                jet_mode=target_jet_mode,
                fd_eps=target_fd_eps,
                scale_fd_step=target_scale_fd,
            )
            by_mode[target_jet_mode] = partial_solve_ivp_2nd
            ode_i_ivp_solvers["jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_"] = partial_solve_ivp_2nd
            ode_i_ivp_solvers["jax_generic_2ndorder_augdyn_ivp_stiff_solver_is_compiled"] = True
            compiled_2ndorder_list.append(partial_solve_ivp_2nd)
            comp_solver_configs.append(updated_cfg)

        if loss_kw is not None:
            loss_kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"] = compiled_2ndorder_list
            loss_kw["compositional_solver_configs"] = comp_solver_configs

    def _ensure_3rdorder_solvers_compiled(
        self,
        jet_mode: Optional[Literal["analytic", "anchored_fd"]] = None,
    ) -> None:
        """Ensure 3rd-order augmented dynamics IVP solvers are compiled for `jet_mode`."""
        self._ensure_post_fit_closures_and_loss_kwargs(recompile_objective=False)
        target_jet_mode: Literal["analytic", "anchored_fd"] = (
            jet_mode if jet_mode is not None else getattr(self, "compositional_jet_mode", "analytic")
        )
        target_fd_eps = getattr(self, "compositional_fd_eps", 1e-5)
        target_scale_fd = getattr(self, "compositional_scale_fd_step", True)

        pop_coeff_w_iov_bi_idx = getattr(self, "pop_coeffs_w_iov_bi_idx_", None)
        has_iov = pop_coeff_w_iov_bi_idx is not None and len(pop_coeff_w_iov_bi_idx) > 0
        has_occ_covs = getattr(self, "_has_occasion_varying_covariates_", False)
        is_multi_occ = bool(
            getattr(self, "is_multi_occ", False)
            or (getattr(self, "occasion_col", None) is not None and getattr(self, "n_occ", 1) > 1)
        )
        is_comp_iov = bool(is_multi_occ and (has_iov or has_occ_covs))

        loss_kw = getattr(self, "loss_static_kwargs_", None)
        if loss_kw is not None:
            existing_arr = loss_kw.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr")
            existing_cfgs = loss_kw.get("compositional_solver_configs")
            if (
                existing_arr is not None
                and len(existing_arr) == self._n_ode
                and all(
                    s is not None
                    and getattr(s, "keywords", {}).get("jet_mode") == target_jet_mode
                    and getattr(s, "keywords", {}).get("fd_eps") == target_fd_eps
                    and getattr(s, "keywords", {}).get("scale_fd_step") == target_scale_fd
                    and (not (not is_comp_iov and target_jet_mode == "analytic") or getattr(s, "keywords", {}).get("aug_ode_func") is not None)
                    and (not (not is_comp_iov and target_jet_mode == "anchored_fd") or getattr(s, "keywords", {}).get("aug_2nd_ode_func") is not None)
                    for s in existing_arr
                )
                and existing_cfgs is not None
                and len(existing_cfgs) == self._n_ode
            ):
                return

        if not hasattr(self, "ivp_solvers_") or self.ivp_solvers_ is None:
            pop_coeffs_for_J_idx = getattr(self, "pop_coeffs_for_J_idx_", None)
            if pop_coeffs_for_J_idx is None and loss_kw is not None:
                pop_coeffs_for_J_idx = loss_kw.get("pop_coeffs_for_J_idx") or loss_kw.get("pop_coeff_for_J_idx")
            ode_coeffs_idx_map = getattr(self, "ode_coeffs_idx_map_", None)
            if ode_coeffs_idx_map is None and loss_kw is not None:
                ode_coeffs_idx_map = loss_kw.get("ode_coeffs_idx_map")
            self.ivp_solvers_ = self._compile_jax_ivp_solvers(
                pop_coeffs_for_J_idx=pop_coeffs_for_J_idx,
                ode_coeffs_idx_map=ode_coeffs_idx_map,
                compile_augdyn=True,
                compile_3rdorder=True,
            )

        compiled_3rdorder_list = []
        comp_solver_configs = []

        for i in range(self._n_ode):
            ode_i_ivp_solvers = self.ivp_solvers_[i]
            by_mode = ode_i_ivp_solvers.setdefault("_3rdorder_by_jet_mode", {})
            existing_3rd = by_mode.get(target_jet_mode)
            if existing_3rd is None:
                cand_3rd = ode_i_ivp_solvers.get("jax_generic_3rdorder_augdyn_ivp_stiff_jittable_novmap_")
                if cand_3rd is not None and getattr(cand_3rd, "keywords", {}).get("jet_mode") == target_jet_mode:
                    existing_3rd = cand_3rd

            comp_cfg = ode_i_ivp_solvers.get("_compositional_solver_config")
            if (
                existing_3rd is not None
                and getattr(existing_3rd, "keywords", {}).get("fd_eps") == target_fd_eps
                and getattr(existing_3rd, "keywords", {}).get("scale_fd_step") == target_scale_fd
                and (not (not is_comp_iov and target_jet_mode == "analytic") or getattr(existing_3rd, "keywords", {}).get("aug_ode_func") is not None)
                and (not (not is_comp_iov and target_jet_mode == "anchored_fd") or getattr(existing_3rd, "keywords", {}).get("aug_2nd_ode_func") is not None)
                and comp_cfg is not None
            ):
                by_mode[target_jet_mode] = existing_3rd
                ode_i_ivp_solvers["jax_generic_3rdorder_augdyn_ivp_stiff_jittable_novmap_"] = existing_3rd
                compiled_3rdorder_list.append(existing_3rd)
                comp_solver_configs.append(comp_cfg)
                continue

            base_solver = (
                ode_i_ivp_solvers.get("jax_generic_2ndorder_augdyn_ivp_stiff_jittable_novmap_")
                or ode_i_ivp_solvers.get("jax_generic_augdyn_ivp_stiff_jittable_novmap_")
                or ode_i_ivp_solvers.get("jax_generic_ivp_stiff_jittable_novmap_")
            )
            if base_solver is None and comp_cfg is None:
                raise ValueError(f"No base IVP solver found for ODE {i} to compile 3rd-order solver.")

            ode_0th = ode_i_ivp_solvers.get("jax_generic_ivp_stiff_jittable_novmap_")
            cfg_src = comp_cfg if comp_cfg is not None else {}
            _ode_func = cfg_src.get("ode_func") or ode_0th.keywords["ode_func"]
            _get_init_state = cfg_src.get("get_initial_state_func") or ode_0th.keywords["get_initial_state_func"]
            _calc_observable = cfg_src.get("calc_observable_func") or ode_0th.keywords["calc_observable_func"]
            ode_i_tspan_jax = cfg_src.get("tspan") if cfg_src.get("tspan") is not None else ode_0th.keywords["tspan"]
            ode_i_teval_jax = cfg_src.get("teval") if cfg_src.get("teval") is not None else ode_0th.keywords["teval"]

            base_kw = getattr(base_solver, "keywords", {}) if base_solver is not None else {}
            dt0 = cfg_src.get("dt0", base_kw.get("dt0", self.augdyn_ode_dt0 if self.augdyn_ode_dt0 is not None else 0.1))
            diffrax_solver = cfg_src.get("diffrax_solver") or base_kw.get(
                "diffrax_solver",
                self._resolve_diffrax_solver(self.augdyn_ode_solver if self.augdyn_ode_solver is not None else self.ode_solver),
            )
            diffrax_step_ctrl = getattr(
                self,
                "augdyn_3rdorder_ode_stepsize_controller",
                cfg_src.get("diffrax_step_ctrl") or base_kw.get("diffrax_step_ctrl", self.augdyn_ode_stepsize_controller),
            )
            maxsteps = cfg_src.get(
                "diffrax_max_steps",
                base_kw.get("diffrax_max_steps", self.augdyn_ode_max_steps if self.augdyn_ode_max_steps is not None else 1000000),
            )
            pop_coeffs_for_J_idx = cfg_src.get("pop_coeff_for_J_idx")
            if pop_coeffs_for_J_idx is None:
                pop_coeffs_for_J_idx = base_kw.get("pop_coeff_for_J_idx", getattr(self, "pop_coeffs_for_J_idx_", None))
            if pop_coeffs_for_J_idx is None and loss_kw is not None:
                pop_coeffs_for_J_idx = loss_kw.get("pop_coeff_for_J_idx")
            pop_coeff_w_iov = cfg_src.get("pop_coeff_w_iov_bi_idx", base_kw.get("pop_coeff_w_iov_bi_idx", pop_coeff_w_iov_bi_idx))
            reset_state = cfg_src.get("reset_state_on_occasion", base_kw.get("reset_state_on_occasion", getattr(self, "reset_state_on_occasion", False)))

            if is_multi_occ:
                comp_2nd_ode_func = cfg_src.get("comp_2nd_ode_func") or create_compositional_2ndorder_ode(_ode_func)
                comp_3rd_ode_func = (
                    cfg_src.get("comp_3rd_ode_func") or create_compositional_3rdorder_ode(_ode_func)
                    if target_jet_mode == "analytic"
                    else cfg_src.get("comp_3rd_ode_func")
                )
            else:
                comp_2nd_ode_func = cfg_src.get("comp_2nd_ode_func")
                comp_3rd_ode_func = cfg_src.get("comp_3rd_ode_func")
            aug2_ode_func = (
                None
                if is_comp_iov
                else (cfg_src.get("aug_2nd_ode_func") or create_2ndorder_aug_dynamics_ode(_ode_func))
            )
            aug3_ode_func = (
                None
                if (is_comp_iov or target_jet_mode != "analytic")
                else create_3rdorder_aug_dynamics_ode(_ode_func)
            )

            updated_cfg = {
                "ode_func": _ode_func,
                "aug_1st_ode_func": cfg_src.get("aug_1st_ode_func"),
                "aug_2nd_ode_func": aug2_ode_func,
                "comp_1st_ode_func": cfg_src.get("comp_1st_ode_func"),
                "comp_2nd_ode_func": comp_2nd_ode_func,
                "comp_3rd_ode_func": comp_3rd_ode_func,
                "get_initial_state_func": _get_init_state,
                "calc_observable_func": _calc_observable,
                "tspan": ode_i_tspan_jax,
                "teval": ode_i_teval_jax,
                "dt0": dt0,
                "diffrax_solver": diffrax_solver,
                "diffrax_step_ctrl": diffrax_step_ctrl,
                "diffrax_max_steps": maxsteps,
                "pop_coeff_for_J_idx": pop_coeffs_for_J_idx,
                "pop_coeff_w_iov_bi_idx": pop_coeff_w_iov,
                "reset_state_on_occasion": reset_state,
                "occ_varying_theta": has_occ_covs,
            }
            ode_i_ivp_solvers["_compositional_solver_config"] = updated_cfg

            partial_solve_ivp_3rd = partial(
                self._solve_3rdorder_augdyn_generic_ivp_jax_worker,
                ode_func=_ode_func,
                aug_2nd_ode_func=aug2_ode_func,
                aug_ode_func=aug3_ode_func,
                get_initial_state_func=_get_init_state,
                calc_observable_func=_calc_observable,
                tspan=ode_i_tspan_jax,
                teval=ode_i_teval_jax,
                diffrax_solver=diffrax_solver,
                diffrax_step_ctrl=diffrax_step_ctrl,
                dt0=dt0,
                diffrax_max_steps=maxsteps,
                pop_coeff_for_J_idx=pop_coeffs_for_J_idx,
                pop_coeff_w_iov_bi_idx=pop_coeff_w_iov,
                reset_state_on_occasion=reset_state,
                comp_2nd_ode_func=comp_2nd_ode_func,
                comp_3rd_ode_func=comp_3rd_ode_func,
                occ_varying_theta=has_occ_covs,
                jet_mode=target_jet_mode,
                fd_eps=target_fd_eps,
                scale_fd_step=target_scale_fd,
            )
            by_mode[target_jet_mode] = partial_solve_ivp_3rd
            ode_i_ivp_solvers["jax_generic_3rdorder_augdyn_ivp_stiff_jittable_novmap_"] = partial_solve_ivp_3rd
            ode_i_ivp_solvers["jax_generic_3rdorder_augdyn_ivp_stiff_solver_is_compiled"] = True
            compiled_3rdorder_list.append(partial_solve_ivp_3rd)
            comp_solver_configs.append(updated_cfg)

        if loss_kw is not None:
            loss_kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"] = compiled_3rdorder_list
            loss_kw["compositional_solver_configs"] = comp_solver_configs

    def _emit_bundle_diagnostics_warnings(
        self,
        bundle: Optional[Dict[str, Any]],
        *,
        check_outer_stationarity: bool = False,
    ) -> None:
        """Emit surfaced numerical diagnostics (masked non-finite subjects, inner flooring/grad, outer stationarity)."""
        if not isinstance(bundle, dict):
            return
        n_nonfinite = int(bundle.get("n_nonfinite_subjects", 0) or 0)
        if n_nonfinite > 0:
            warnings.warn(
                f"Outer Hessian assembly masked {n_nonfinite} active subject(s) due to non-finite "
                f"(NaN/Inf) entries in H_i_beta or grad_i_beta; effective sample information may be understated.",
                UserWarning,
                stacklevel=3,
            )
        n_indef_inner = int(bundle.get("n_indefinite_inner_subjects", 0) or 0)
        if n_indef_inner > 0:
            min_eig_in = bundle.get("min_eig_H_true_i", float("nan"))
            warnings.warn(
                f"Inner MAP IFT Hessian required conditional spectral flooring for {n_indef_inner} subject(s) "
                f"(min_eig_H_true_i={min_eig_in:.3e}).",
                UserWarning,
                stacklevel=3,
            )
        max_inner_g = float(bundle.get("max_inner_grad_inf_norm", 0.0) or 0.0)
        if max_inner_g > 1e-3:
            hess_cfg = bundle.get("_hessian_config", {}) if isinstance(bundle.get("_hessian_config"), dict) else {}
            use_gn_ift = bool(hess_cfg.get("use_gn_ift_in_hessian", False))
            did_estimate_b_i = bool(hess_cfg.get("estimate_b_i", True))
            active_phase = getattr(self, "optimization_phase", None) or "standard"
            if not use_gn_ift and not getattr(self, "true_laplace", False):
                context_note = (
                    f"Under Exact IFT (use_gn_ift_in_hessian=False, active phase='{active_phase}'), "
                    "moderate residual inner gradients are typically benign for observed-Fisher CIs, "
                    "but for high-precision ('asymptotic'/'verification') CIs or inner Gauss-Newton/FD checks "
                )
            else:
                context_note = (
                    f"With use_gn_ift_in_hessian={use_gn_ift} / true_laplace={getattr(self, 'true_laplace', False)} "
                    f"(active phase='{active_phase}'), inner non-stationarity can materially bias outer curvature; "
                )
            if did_estimate_b_i:
                cause_note = (
                    "inner modes may not be stationary because optx.LBFGS checks Cauchy step/loss tolerances (rtol/atol)."
                )
            else:
                cause_note = (
                    "supplied fixed inner modes (estimate_b_i=False) are not stationary at the current parameters/IVP tolerances."
                )
            warnings.warn(
                f"Maximum inner MAP gradient infinity norm ({max_inner_g:.3e}) exceeds 1e-3; {cause_note} "
                f"{context_note}tighten coordinated IVP + inner tolerances via configure_optimization_phase('asymptotic') "
                f"(tighter rtol/atol and higher max_steps) or enable include_inner_grad_residual='auto'.",
                UserWarning,
                stacklevel=3,
            )
        if check_outer_stationarity:
            fit_res = getattr(self, "fit_result_", None)
            if fit_res is not None and getattr(fit_res, "success", True) is False:
                warnings.warn(
                    "Computing asymptotic inference on an unconverged fit (fit_result_.success=False); "
                    "Hessian curvature and standard errors may be unreliable.",
                    UserWarning,
                    stacklevel=3,
                )
            elif bundle.get("grad_beta") is not None:
                g_inf = float(np.max(np.abs(np.asarray(bundle["grad_beta"], dtype=np.float64))))
                tol_thresh = max(10.0 * float(getattr(self, "optimizer_outer_gtol", 1e-2)), 1e-1)
                if np.isfinite(g_inf) and g_inf > tol_thresh:
                    warnings.warn(
                        f"Outer gradient infinity norm at evaluated optimum ({g_inf:.3e}) exceeds stationarity "
                        f"threshold ({tol_thresh:.2e}); verify convergence before trusting asymptotic CIs.",
                        UserWarning,
                        stacklevel=3,
                    )

    def compute_outer_hessian(
        self,
        params: Optional[Union[np.ndarray, Float[Array, "n_opt_params"]]] = None,
        b_i: Optional[Union[np.ndarray, Float[Array, "n_subjects n_etas"]]] = None,
        estimate_b_i: bool = False,
        include_regularization: bool = True,
        use_gn_ift_in_hessian: bool = False,
        include_inner_grad_residual: Union[bool, Literal["auto"]] = False,
        hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
        fd_eps: Optional[float] = None,
        fd_param_scale: Literal["log", "true"] = "log",
        scale_fd_step: bool = True,
        omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
        return_bundle: bool = False,
        *,
        dispatch_policy: Literal["legacy", "solver_aware"] = "legacy",
        expected_evals: int = 1,
        richardson_guard: Literal["off", "auto", "force"] = "off",
        cond_threshold: float = 1e4,
        anchored_step_law: bool = False,
    ) -> Union[jnp.ndarray, Dict[str, Any]]:
        r"""Compute the exact post-convergence analytical or hybrid FOCE-I outer Hessian matrix H_outer.

        Evaluates the second-order derivative matrix of the marginal objective:
        H_outer = d^2 L_FOCE-I / (d beta d beta^T)
        at empirical Bayes modes b_i* using 3rd-order forward sensitivity jets or mode-tangent finite differences.

        Parameters
        ----------
        params : Optional[Array-like], default None
            Unconstrained optimizer parameters beta. Defaults to self.fit_result_.x or init_opt_params_jax_.
        b_i : Optional[Array-like], default None
            Empirical Bayes estimates of random effects. When ``b_i=None`` and ``estimate_b_i=False``,
            cached ``self.fit_result_.b_i`` and ``aux['omega2_inv']`` are reused **only** when ``params``
            matches ``self.fit_result_.x`` (within ``rtol=0.0, atol=1e-12``); otherwise fresh ``omega2_inv``
            and inner ``b_i`` estimates are computed at ``params``.
        estimate_b_i : bool, default False
            Whether to re-optimize empirical Bayes modes b_i*(beta) prior to jet extraction.
        include_regularization : bool, default True
            Whether to include the outer regularization penalty Hessian H_reg.
        use_gn_ift_in_hessian : bool, default False
            Whether to substitute Gauss-Newton inner curvature in the IFT inversion.
        include_inner_grad_residual : bool, default False
            Whether to include non-zero inner gradient residual correction terms.
        hessian_method : Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"], default "auto"
            Evaluation method: 'analytic_3rd' (exact Stage 2 3rd-order ODE), 'hybrid_ode_fd' (Method A),
            'hybrid_tangent_fd' (Method B), or 'auto' (dispatches 'analytic_3rd' when max n_tilde_p <= 8, else 'hybrid_tangent_fd').
        fd_eps : float, default 1e-5
            Finite difference perturbation step size for hybrid methods.
        fd_param_scale : Literal["log", "true"], default "log"
            Parameter perturbation scale for Method A: 'log' (positivity-preserving) or 'true' (natural scale).
        scale_fd_step : bool, default True
            Whether to scale fd_eps by max(|p|, 1.0).
        return_bundle : bool, default False
            If True, returns the complete diagnostic OuterHessianBundle dictionary.
            If False, returns H_beta array of shape (P, P).

        Returns
        -------
        Union[jnp.ndarray, Dict[str, Any]]
            H_beta matrix or complete OuterHessianBundle dictionary.
        """
        if params is None:
            if getattr(self, "fit_result_", None) is not None:
                params_arr = jnp.asarray(self.fit_result_.x, dtype=jnp.float64)
            elif getattr(self, "init_opt_params_jax_", None) is not None:
                params_arr = jnp.asarray(self.init_opt_params_jax_, dtype=jnp.float64)
            else:
                raise ValueError("Parameters must be provided or model must be fitted first.")
        else:
            params_arr = jnp.asarray(params, dtype=jnp.float64)
            opt_idx = self.unpacker_static_kwargs_.get("opt_params_combined_params_idx")
            total_len = self.unpacker_static_kwargs_.get("total_n_params")
            if opt_idx is not None and total_len is not None and params_arr.shape[0] == total_len and len(opt_idx) < total_len:
                params_arr = params_arr[opt_idx]

        fit_res = getattr(self, "fit_result_", None)
        use_fit_cache = False
        if fit_res is not None:
            fit_x = getattr(fit_res, "x", None)
            if params is None:
                use_fit_cache = True
            elif fit_x is not None:
                fit_x_arr = np.asarray(fit_x, dtype=np.float64)
                params_np = np.asarray(params_arr, dtype=np.float64)
                use_fit_cache = (
                    fit_x_arr.shape == params_np.shape
                    and np.allclose(params_np, fit_x_arr, rtol=0.0, atol=1e-12)
                )

        if b_i is None and not estimate_b_i:
            if use_fit_cache and getattr(fit_res, "b_i", None) is not None:
                b_i_arr = jnp.asarray(fit_res.b_i, dtype=jnp.float64)
            else:
                b_i_arr = None
        elif b_i is not None:
            b_i_arr = jnp.asarray(b_i, dtype=jnp.float64)
        else:
            b_i_arr = None

        if richardson_guard not in ("off", "auto", "force"):
            raise ValueError(
                f"Invalid richardson_guard: '{richardson_guard}'. Must be 'off', 'auto', or 'force'."
            )

        order_spec = self._resolve_sensitivity_order_spec(
            hessian_source="analytic",
            hessian_method=hessian_method,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_ci_spec=True,
            emit_warnings=True,
            context="outer_hessian",
            ci_fd_eps=fd_eps,
            dispatch_policy=dispatch_policy,
            expected_evals=expected_evals,
            anchored_step_law=anchored_step_law,
        )
        resolved_method = order_spec.ci_spec.resolved_hessian_method  # type: ignore[union-attr]
        is_anchored_hybrid = bool(
            anchored_step_law and resolved_method in ("hybrid_tangent_fd", "hybrid_ode_fd")
        )
        eff_fd_eps = (
            float(fd_eps)
            if fd_eps is not None
            else self._resolve_default_fd_eps(
                hessian_source="analytic",
                anchored_hybrid=is_anchored_hybrid,
            )
        )

        if resolved_method == "analytic_3rd":
            self._ensure_3rdorder_solvers_compiled(jet_mode="analytic")
        else:
            self._ensure_2ndorder_solvers_compiled(jet_mode="analytic")
        self._ensure_post_fit_closures_and_loss_kwargs(recompile_objective=False)

        omega2_inv = None
        if use_fit_cache and fit_res is not None:
            aux = getattr(fit_res, "aux", None)
            if isinstance(aux, dict):
                omega2_inv = aux.get("omega2_inv")
                if omega2_inv is not None:
                    omega2_inv = jnp.asarray(omega2_inv, dtype=jnp.float64)

        if not hasattr(self, "_compiled_outer_hessian_kernels_"):
            self._compiled_outer_hessian_kernels_: Dict[Tuple[Any, ...], Callable[..., Dict[str, Any]]] = {}

        solvers_2nd = self.loss_static_kwargs_.get("compiled_2ndorder_augdyn_ivp_solver_novmap_arr") or ()
        solvers_3rd = self.loss_static_kwargs_.get("compiled_3rdorder_augdyn_ivp_solver_novmap_arr") or ()
        kernel_key = (
            str(resolved_method),
            bool(estimate_b_i),
            b_i_arr is not None,
            omega2_inv is not None,
            bool(include_regularization),
            bool(use_gn_ift_in_hessian),
            str(include_inner_grad_residual),
            str(fd_param_scale),
            bool(scale_fd_step),
            str(omega_inv_mode),
            self._post_fit_loss_config_snapshot(),
            tuple(id(s) for s in solvers_2nd),
            tuple(id(s) for s in solvers_3rd),
        )
        jitted_hessian_fn = self._compiled_outer_hessian_kernels_.get(kernel_key)
        if jitted_hessian_fn is None:
            jitted_hessian_fn = create_jitted_analytic_outer_hessian(
                unpacker_static_kwargs=self.unpacker_static_kwargs_,
                loss_static_kwargs=self.loss_static_kwargs_,
                estimate_b_i=estimate_b_i,
                include_regularization=include_regularization,
                use_gn_ift_in_hessian=use_gn_ift_in_hessian,
                include_inner_grad_residual=include_inner_grad_residual,
                hessian_method=resolved_method,
                fd_param_scale=fd_param_scale,
                scale_fd_step=scale_fd_step,
                omega_inv_mode=omega_inv_mode,
            )
            self._compiled_outer_hessian_kernels_[kernel_key] = jitted_hessian_fn

        fd_eps_arr = jnp.asarray(eff_fd_eps, dtype=jnp.float64)
        bundle = jitted_hessian_fn(params_arr, b_i_arr, omega2_inv, fd_eps_arr)

        # Opt-in Innovation B: zero-recompile Richardson guard for hybrid_tangent_fd
        if richardson_guard != "off":
            if resolved_method != "hybrid_tangent_fd":
                bundle["richardson_guard"] = {
                    "mode": str(richardson_guard),
                    "cond_threshold": float(cond_threshold),
                    "fd_eps_h": float(eff_fd_eps),
                    "fd_eps_h2": None,
                    "cond_h": None,
                    "min_eig_h": None,
                    "guard_triggered": False,
                    "richardson_applied": False,
                    "reason": f"not_applicable_for_{resolved_method}",
                    "clamped_dir_count_h": int(bundle.get("clamped_dir_count", 0)),
                    "clamped_dir_count_h2": None,
                    "delta_min_eig_rel": None,
                    "delta_max_se_rel": None,
                }
            else:
                H1_np = np.asarray(bundle["H_beta"], dtype=np.float64)
                H1_sym = 0.5 * (H1_np + H1_np.T)
                if np.all(np.isfinite(H1_sym)):
                    eigs1 = np.linalg.eigvalsh(H1_sym)
                    min_eig_1 = float(eigs1[0])
                    max_eig_1 = float(eigs1[-1])
                    cond_1 = float(max_eig_1 / min_eig_1) if min_eig_1 > 0.0 else float("inf")
                else:
                    min_eig_1 = float("nan")
                    max_eig_1 = float("nan")
                    cond_1 = float("inf")
                clamped_h = int(bundle.get("clamped_dir_count", 0))

                if (
                    richardson_guard == "auto"
                    and np.isfinite(cond_1)
                    and cond_1 <= float(cond_threshold)
                ):
                    bundle["richardson_guard"] = {
                        "mode": str(richardson_guard),
                        "cond_threshold": float(cond_threshold),
                        "fd_eps_h": float(eff_fd_eps),
                        "fd_eps_h2": None,
                        "cond_h": float(cond_1),
                        "min_eig_h": float(min_eig_1),
                        "guard_triggered": False,
                        "richardson_applied": False,
                        "reason": "cond_within_threshold",
                        "clamped_dir_count_h": clamped_h,
                        "clamped_dir_count_h2": None,
                        "delta_min_eig_rel": None,
                        "delta_max_se_rel": None,
                    }
                else:
                    h2_val = 0.5 * eff_fd_eps
                    bundle2 = jitted_hessian_fn(
                        params_arr,
                        b_i_arr,
                        omega2_inv,
                        jnp.asarray(h2_val, dtype=jnp.float64),
                    )
                    H2_np = np.asarray(bundle2["H_beta"], dtype=np.float64)
                    H2_sym = 0.5 * (H2_np + H2_np.T)
                    if np.all(np.isfinite(H2_sym)):
                        eigs2 = np.linalg.eigvalsh(H2_sym)
                        min_eig_2 = float(eigs2[0])
                        max_eig_2 = float(eigs2[-1])
                        cond_2 = float(max_eig_2 / min_eig_2) if min_eig_2 > 0.0 else float("inf")
                    else:
                        min_eig_2 = float("nan")
                        max_eig_2 = float("nan")
                        cond_2 = float("inf")
                    clamped_h2 = int(bundle2.get("clamped_dir_count", 0))

                    delta_min_eig_rel: Optional[float] = (
                        float(abs(min_eig_2 - min_eig_1) / max(abs(min_eig_1), 1e-12))
                        if (np.isfinite(min_eig_1) and np.isfinite(min_eig_2))
                        else None
                    )
                    delta_max_se_rel: Optional[float] = None
                    if (
                        np.isfinite(min_eig_1)
                        and min_eig_1 > 0.0
                        and np.isfinite(min_eig_2)
                        and min_eig_2 > 0.0
                    ):
                        se1 = np.sqrt(np.maximum(np.diag(np.linalg.inv(H1_sym)), 0.0))
                        se2 = np.sqrt(np.maximum(np.diag(np.linalg.inv(H2_sym)), 0.0))
                        delta_max_se_rel = float(
                            np.max(np.abs(se2 - se1) / np.maximum(np.abs(se2), 1e-12))
                        )

                    H_rich = (4.0 * H2_sym - H1_sym) / 3.0
                    H_rich = 0.5 * (H_rich + H_rich.T)
                    is_pd_rich = bool(
                        np.all(np.isfinite(H_rich)) and float(np.linalg.eigvalsh(H_rich)[0]) > 0.0
                    )

                    if clamped_h == 0 and is_pd_rich:
                        richardson_applied = True
                        reason = "richardson_extrapolated"
                        H_unreg_1 = np.asarray(bundle["H_unreg_beta"], dtype=np.float64)
                        H_unreg_2 = np.asarray(bundle2["H_unreg_beta"], dtype=np.float64)
                        H_unreg_rich = (4.0 * H_unreg_2 - H_unreg_1) / 3.0
                        H_unreg_rich = 0.5 * (H_unreg_rich + H_unreg_rich.T)

                        H_log_1 = np.asarray(bundle["H_log"], dtype=np.float64)
                        H_log_2 = np.asarray(bundle2["H_log"], dtype=np.float64)
                        H_log_rich = (4.0 * H_log_2 - H_log_1) / 3.0
                        H_log_rich = 0.5 * (H_log_rich + H_log_rich.T)

                        T_pi_1 = np.asarray(bundle["T_pi_beta"], dtype=np.float64)
                        T_pi_2 = np.asarray(bundle2["T_pi_beta"], dtype=np.float64)
                        T_pi_rich = (4.0 * T_pi_2 - T_pi_1) / 3.0
                        T_pi_rich = 0.5 * (T_pi_rich + T_pi_rich.T)

                        out_bundle = dict(bundle2)
                        out_bundle["H_beta"] = jnp.asarray(H_rich, dtype=jnp.float64)
                        out_bundle["H_unreg_beta"] = jnp.asarray(H_unreg_rich, dtype=jnp.float64)
                        out_bundle["R_matrix"] = jnp.asarray(0.5 * H_unreg_rich, dtype=jnp.float64)
                        out_bundle["H_log"] = jnp.asarray(H_log_rich, dtype=jnp.float64)
                        out_bundle["T_pi_beta"] = jnp.asarray(T_pi_rich, dtype=jnp.float64)
                        eigs_final = np.linalg.eigvalsh(H_rich)
                        min_eig_final = float(eigs_final[0])
                        cond_final = float(eigs_final[-1] / eigs_final[0])
                        bundle = out_bundle
                    else:
                        richardson_applied = False
                        reason = (
                            "clamped_directions_at_h" if clamped_h > 0 else "richardson_not_pd"
                        )
                        bundle = dict(bundle2)
                        min_eig_final = min_eig_2
                        cond_final = cond_2

                    bundle["richardson_guard"] = {
                        "mode": str(richardson_guard),
                        "cond_threshold": float(cond_threshold),
                        "fd_eps_h": float(eff_fd_eps),
                        "fd_eps_h2": float(h2_val),
                        "cond_h": float(cond_1),
                        "min_eig_h": float(min_eig_1),
                        "cond_h2": float(cond_2),
                        "min_eig_h2": float(min_eig_2),
                        "cond_final": float(cond_final),
                        "min_eig_final": float(min_eig_final),
                        "guard_triggered": True,
                        "richardson_applied": bool(richardson_applied),
                        "reason": reason,
                        "clamped_dir_count_h": clamped_h,
                        "clamped_dir_count_h2": clamped_h2,
                        "delta_min_eig_rel": delta_min_eig_rel,
                        "delta_max_se_rel": delta_max_se_rel,
                        "H1_beta": H1_sym,
                        "H2_beta": H2_sym,
                    }

        bundle["_hessian_config"] = {
            "params": np.asarray(params_arr, dtype=np.float64).copy(),
            "hessian_source": "analytic",
            "include_regularization": bool(include_regularization),
            "use_gn_ift_in_hessian": bool(use_gn_ift_in_hessian),
            "include_inner_grad_residual": bool(include_inner_grad_residual),
            "resolved_method": str(resolved_method),
            "omega_inv_mode": str(omega_inv_mode),
            "fd_eps": float(eff_fd_eps),
            "estimate_b_i": bool(estimate_b_i),
            "custom_b_i": (b_i is not None) or bool(estimate_b_i),
            "dispatch_policy": str(dispatch_policy),
            "expected_evals": int(expected_evals),
            "richardson_guard": str(richardson_guard),
            "anchored_step_law": bool(anchored_step_law),
        }

        self._last_outer_hessian_bundle_ = bundle
        if getattr(self, "fit_result_", None) is not None:
            self.fit_result_.outer_hessian_bundle = bundle

        self._emit_bundle_diagnostics_warnings(
            bundle,
            check_outer_stationarity=(params is None),
        )

        if return_bundle:
            return bundle
        return bundle["H_beta"]


    def compute_asymptotic_ci(
        self,
        params: Optional[Union[np.ndarray, Float[Array, "n_opt_params"]]] = None,
        b_i: Optional[Union[np.ndarray, Float[Array, "n_subjects n_etas"]]] = None,
        estimate_b_i: bool = False,
        ci_level: float = 0.95,
        ci_distribution: Literal["t", "z"] = "z",
        robust: bool = True,
        ci_type: Literal["both", "transformed", "wald"] = "both",
        hessian_source: Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"] = "analytic",
        hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
        include_regularization: bool = True,
        use_gn_ift_in_hessian: bool = False,
        omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
        omega_scale: Literal["sd_corr", "variance"] = "sd_corr",
        sigma_scale: Literal["sd", "variance"] = "sd",
        collinearity_threshold: float = 1e3,
        primary_estimator: Optional[Literal["sandwich", "observed_fisher"]] = None,
        indefinite_mode: Literal["pinv", "spectral_floor", "spectral_abs"] = "pinv",
        negative_variance_policy: Literal["warn_clamp_zero", "warn_abs", "warn_nan"] = "warn_clamp_zero",
        fd_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        r"""Compute exact Stage 4 Observed Fisher ($\mathbf{R}^{-1}$) and Sandwich ($\mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$) asymptotic inference.

        Evaluates exact standard errors, relative standard errors, symmetric natural Wald confidence
        intervals, and asymmetric positivity-preserving transformed confidence intervals across both
        the unconstrained optimizer scale $\beta$ and reportable natural parameter scale $\phi(\beta)$.

        Parameters
        ----------
        params : Optional[Array-like], default None
            Unconstrained optimizer proposals $\beta$. Defaults to `self.fit_result_.x`.
        b_i : Optional[Array-like], default None
            Empirical Bayes estimates of random effects.
        estimate_b_i : bool, default False
            Whether to re-optimize empirical Bayes estimates prior to Hessian evaluation.
        ci_level : float, default 0.95
            Confidence coverage level (e.g. 0.95 for 95% CI).
        ci_distribution : Literal["t", "z"], default "z"
            Reference distribution for critical multiplier (`'t'` for Student's t, `'z'` for Normal).
        robust : bool, default True
            Whether to select Huber-White sandwich $\mathbf{R}^{-1}\mathbf{S}\mathbf{R}^{-1}$ (True)
            or model-based Observed Fisher Information $\mathbf{R}^{-1}$ (False) as primary.
            Note that Observed Fisher $\mathbf{R} = \tfrac{1}{2}\mathbf{H}_\beta$ comes from 2nd-order
            outer curvature, whereas ``hessian_source='fisher_information'`` approximates $\mathbf{R}$
            with the 1st-order Empirical Fisher / OPG score product $\mathbf{S}$.
        ci_type : Literal["both", "transformed", "wald"], default "both"
            Confidence interval reporting format.
        hessian_source : Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"], default "analytic"
            Curvature / information source:
            - `'analytic'`: Stage 2/3 2nd-order outer Hessian bundle ($\mathbf{R}$ and $\mathbf{S}$).
            - `'bfgs'`: Optimizer inverse Hessian approximation ($\mathbf{H}_\beta \approx \mathbf{B}_{\text{inv}}^{-1}$).
            - `'fd_exactJ'`: Finite-difference Jacobian of the compiled outer gradient.
            - `'fisher_information'`: Empirical Fisher / OPG score cross-product computed from 1st-order
              per-subject gradients ($\mathbf{S}_{\text{unreg}} = \tfrac{1}{4} J^T J$, substituting $\mathbf{R} \approx \mathbf{S}$
              under Bartlett's identity). Not derivable from an outer Hessian alone.
        hessian_method : Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"], default "auto"
            Method used to evaluate the outer Hessian bundle when hessian_source == 'analytic'.
        include_regularization : bool, default True
            Whether to include parameter regularization prior curvature in $\mathbf{R}$ and $\mathbf{S}$.
        use_gn_ift_in_hessian : bool, default False
            When True (under `hessian_source='analytic'`), substitutes an inner Gauss-Newton Hessian
            ($J_{y_i, b_i}^T W_i^{-1} J_{y_i, b_i} + \Omega^{-1}$) into the IFT sensitivity $db_i^*/d\beta$
            while still computing a 2nd-order outer Hessian.
        omega_inv_mode : Literal["exact", "neumann_2nd"], default "exact"
            Inversion mode for $\Omega$: `'exact'` via Cholesky/LU or `'neumann_2nd'`.
        omega_scale : Literal["sd_corr", "variance"], default "sd_corr"
            Reporting scale for random effects: standard deviation/correlation or variance/covariance.
        sigma_scale : Literal["sd", "variance"], default "sd"
            Reporting scale for residual errors: standard deviation or variance.
        collinearity_threshold : float, default 1e3
            Threshold above which $\kappa(\mathbf{R})$ triggers a collinearity warning.
        primary_estimator : Optional[Literal["sandwich", "observed_fisher"]], default None
            Legacy alias for robust parameter.

        Returns
        -------
        Dict[str, Any]
            Comprehensive Stage 4 asymptotic inference dictionary including `'summary_df'` table.
        """
        if primary_estimator is not None:
            resolved_robust = (primary_estimator == "sandwich")
        else:
            resolved_robust = robust

        if params is None:
            if getattr(self, "fit_result_", None) is not None:
                params_arr = np.asarray(self.fit_result_.x, dtype=np.float64)
            elif getattr(self, "init_opt_params_jax_", None) is not None:
                params_arr = np.asarray(self.init_opt_params_jax_, dtype=np.float64)
            else:
                raise ValueError("Parameters must be provided or model must be fitted first.")
        else:
            params_arr = np.asarray(params, dtype=np.float64)
            opt_idx = self.unpacker_static_kwargs_.get("opt_params_combined_params_idx")
            total_len = self.unpacker_static_kwargs_.get("total_n_params")
            if (
                opt_idx is not None
                and total_len is not None
                and params_arr.shape[0] == total_len
                and len(opt_idx) < total_len
            ):
                params_arr = params_arr[opt_idx]

        # Check if bundle is already cached on fit_result_
        order_spec = self._resolve_sensitivity_order_spec(
            hessian_source=hessian_source,
            hessian_method=hessian_method,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_ci_spec=True,
            emit_warnings=True,
            context="asymptotic_ci",
            ci_fd_eps=fd_eps,
        )
        if hessian_source == "analytic":
            resolved_method = (
                order_spec.ci_spec.resolved_hessian_method
                if (order_spec.ci_spec is not None and order_spec.ci_spec.resolved_hessian_method is not None)
                else "analytic_3rd"
            )
            eff_fd_eps = (
                float(fd_eps)
                if fd_eps is not None
                else self._resolve_default_fd_eps(hessian_source="analytic")
            )
            cached_bundle = getattr(getattr(self, "fit_result_", None), "outer_hessian_bundle", None)
            cached_cfg = cached_bundle.get("_hessian_config", {}) if isinstance(cached_bundle, dict) else {}
            can_reuse_bundle = (
                cached_bundle is not None
                and getattr(self, "fit_result_", None) is not None
                and (b_i is None and not estimate_b_i)
                and not cached_cfg.get("custom_b_i", True)
                and cached_cfg.get("hessian_source", "analytic") == "analytic"
                and cached_cfg.get("include_regularization") == bool(include_regularization)
                and cached_cfg.get("use_gn_ift_in_hessian") == bool(use_gn_ift_in_hessian)
                and cached_cfg.get("resolved_method") == str(resolved_method)
                and cached_cfg.get("omega_inv_mode") == str(omega_inv_mode)
                and cached_cfg.get("richardson_guard", "off") == "off"
                and cached_cfg.get("fd_eps") is not None
                and np.isclose(float(cached_cfg["fd_eps"]), eff_fd_eps, rtol=1e-12, atol=1e-15)
                and "params" in cached_cfg
                and np.allclose(params_arr, cached_cfg["params"])
            )
            if can_reuse_bundle:
                bundle = cached_bundle
            else:
                hess_fd_kw = {"fd_eps": float(fd_eps)} if fd_eps is not None else {}
                bundle = self.compute_outer_hessian(
                    params=params_arr,
                    b_i=b_i,
                    estimate_b_i=estimate_b_i,
                    include_regularization=include_regularization,
                    use_gn_ift_in_hessian=use_gn_ift_in_hessian,
                    hessian_method=hessian_method,
                    omega_inv_mode=omega_inv_mode,
                    return_bundle=True,
                    **hess_fd_kw,
                )
        elif hessian_source in ("bfgs", "fd_exactJ", "fisher_information"):
            self._ensure_post_fit_closures_and_loss_kwargs(recompile_objective=True)
            _jax_objective_function = getattr(self, "_jax_objective_function_", None)
            if _jax_objective_function is None:
                raise ValueError(
                    f"Model must have compiled objective functions (call fit2()) before calling "
                    f"compute_asymptotic_ci(hessian_source='{hessian_source}')."
                )
            _jax_obj_and_grad = getattr(self, "_jax_obj_and_grad_", None)
            loss_static_kwargs = getattr(self, "loss_static_kwargs_", None)
            bfgs_hess_inv = getattr(getattr(self, "fit_result_", None), "bfgs_hess_inv", None)
            eff_non_analytic_fd_eps = (
                float(fd_eps)
                if fd_eps is not None
                else (self._resolve_default_fd_eps(hessian_source="fd_exactJ") if hessian_source == "fd_exactJ" else None)
            )
            bundle = _build_non_analytic_hessian_bundle(
                opt_params=params_arr,
                hessian_source=hessian_source,
                unpacker_static_kwargs=self.unpacker_static_kwargs_,
                jax_objective_function_predict=_jax_objective_function,
                compiled_value_and_grad_fn=_jax_obj_and_grad,
                bfgs_inv_hess=bfgs_hess_inv,
                loss_static_kwargs=loss_static_kwargs,
                fd_eps=eff_non_analytic_fd_eps,
                fit_success=getattr(getattr(self, "fit_result_", None), "success", None),
            )
            bundle["_hessian_config"] = {
                "params": np.asarray(params_arr, dtype=np.float64).copy(),
                "hessian_source": str(hessian_source),
                "include_regularization": bool(include_regularization),
                "fd_eps": float(eff_non_analytic_fd_eps) if eff_non_analytic_fd_eps is not None else None,
            }
        else:
            raise ValueError(
                f"Unsupported hessian_source='{hessian_source}'. "
                "Expected 'analytic', 'bfgs', 'fd_exactJ', or 'fisher_information'."
            )

        # Retrieve active parameter labels
        opt_idx = self.unpacker_static_kwargs_.get("opt_params_combined_params_idx")
        param_names = None
        if hasattr(self, "fit_result_summary_template") and self.fit_result_summary_template is not None:
            summary_names = self.fit_result_summary_template["fit_result_summary_name"].tolist()
            if opt_idx is not None and len(opt_idx) > 0 and max(opt_idx) < len(summary_names):
                param_names = [str(summary_names[i]) for i in opt_idx]

        n_subjects = bundle["grad_i_beta"].shape[0]

        asymp = compute_asymptotic_inference_from_hessian_bundle(
            hessian_bundle=bundle,
            opt_params=params_arr,
            unpacker_static_kwargs=self.unpacker_static_kwargs_,
            n_subjects=n_subjects,
            ci_level=ci_level,
            ci_dist=ci_distribution,
            primary_estimator="sandwich" if resolved_robust else "observed_fisher",
            include_regularization=include_regularization,
            ci_type=ci_type,
            omega_scale=omega_scale,
            sigma_scale=sigma_scale,
            collinearity_threshold=collinearity_threshold,
            param_names=param_names,
            indefinite_mode=indefinite_mode,
            negative_variance_policy=negative_variance_policy,
        )

        self._last_outer_hessian_bundle_ = bundle
        if getattr(self, "fit_result_", None) is not None:
            self.fit_result_.outer_hessian_bundle = bundle
            self.fit_result_.r_matrix = asymp["r_matrix"]
            self.fit_result_.r_matrix_natural = asymp["r_matrix_natural"]
            self.fit_result_.s_matrix = asymp["s_matrix"]
            self.fit_result_.s_matrix_natural = asymp["s_matrix_natural"]
            self.fit_result_.cov_r = asymp["cov_r"]
            self.fit_result_.cov_r_natural = asymp["cov_r_natural"]
            self.fit_result_.cov_sandwich = asymp["cov_sandwich"]
            self.fit_result_.cov_sandwich_natural = asymp["cov_sandwich_natural"]
            self.fit_result_.corr_r = asymp["corr_r"]
            self.fit_result_.corr_r_natural = asymp["corr_r_natural"]
            self.fit_result_.corr_sandwich = asymp["corr_sandwich"]
            self.fit_result_.corr_sandwich_natural = asymp["corr_sandwich_natural"]
            self.fit_result_.condition_number_r = asymp["condition_number_r"]
            self.fit_result_.condition_number_r_natural = asymp["condition_number_r_natural"]
            self.fit_result_.collinearity_warning = asymp["collinearity_warning"]
            self.fit_result_.asymptotic_inference = asymp

        return asymp

    def _build_scipy_solver_and_callback(
        self,
        obj_and_grad_fn: Callable,
        user_callback: Optional[Callable] = None,
        extra_options: Optional[Dict[str, Any]] = None,
        has_aux: bool = True,
        jit_override: Optional[bool] = None,
    ) -> Tuple[Any, Optional[Any]]:
        r"""Build a `LoggingScipyWrapper` and optional `LogScaleRelativeStepCallback` from config.

        Shared between `fit2()` and meta-learning warm-started inner fits so `OuterOptimizerConfig`
        options and `trust-constr` log-scale step callbacks behave identically across both paths.
        """
        method = str(getattr(self, "minimize_method", "trust-constr"))
        options = self.outer_optimizer_config.to_scipy_options(method)
        if getattr(self, "scipy_options", None) is not None:
            options.update(self.scipy_options)
        if extra_options:
            options.update(extra_options)

        log_step_cb = None
        active_callback = user_callback
        if method == "trust-constr" and hasattr(self, "_get_opt_log_param_indices"):
            log_indices = self._get_opt_log_param_indices()
            grad_floor = (
                self.outer_optimizer_config.relative_step_grad_floor
                if getattr(self.outer_optimizer_config, "relative_step_grad_floor", None) is not None
                else self.outer_optimizer_config.gtol
            )
            log_step_cb = LogScaleRelativeStepCallback(
                log_param_indices=log_indices,
                relative_step_tol=self.outer_optimizer_config.relative_step_tol,
                gradient_floor=grad_floor,
            )
            user_cb = user_callback

            def combined_cb(x_val, fun_val=None, aux=None, state=None, **kwargs):
                if user_cb is not None:
                    try:
                        user_cb(x_val, fun_val, aux=aux)
                    except Exception:
                        pass
                if log_step_cb is not None:
                    return log_step_cb(x_val, state=state)
                return False

            active_callback = combined_cb

        if jit_override is None:
            jit_flag = False if hasattr(obj_and_grad_fn, "_cache_size") else True
        else:
            jit_flag = bool(jit_override)

        solver = LoggingScipyWrapper(
            method=method,
            dtype=np.float64,
            fun=obj_and_grad_fn,
            maxiter=self.scipy_maxiter,
            tol=None,
            options=options,
            value_and_grad=True,
            jit=jit_flag,
            callback=active_callback,
            has_aux=has_aux,
        )
        return solver, log_step_cb

    def _sync_meta_optimization_phase(
        self,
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
    ) -> None:
        r"""Synchronize optimization phase or warn if outer `gtol` is coarse for meta-learning."""
        if optimization_phase is not None:
            self.configure_optimization_phase(optimization_phase)
        elif hasattr(self, "optimizer_outer_gtol") and float(self.optimizer_outer_gtol) > 1e-4:
            warnings.warn(
                f"Outer optimizer gradient tolerance (gtol={float(self.optimizer_outer_gtol):.2e}) is coarse for ARD/hypergradient optimization (> 1e-4). "
                "Consider configuring model with optimization_phase='hypergradient' or outer_optimizer_config=OuterOptimizerConfig(gtol=1e-5) for optimal sparsity and hypergradient accuracy.",
                UserWarning,
                stacklevel=2,
            )

    def fit_empirical_bayes(
        self,
        data: pd.DataFrame,
        meta_spec: Optional[Any] = None,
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
        return_self: bool = False,
    ) -> Union[Dict[str, Any], Self]:
        r"""Execute MacKay Type-II Maximum Likelihood EM for ARD covariate screening & super-subject pooling (Stage 6 WP-6.2).

        Returns the meta-learning summary dictionary by default (and stores it on
        `self.meta_learning_result_` and `self.fit_result_.meta_learning`), or returns
        `self` when `return_self=True` for method chaining.
        """
        from .meta_learning import fit_empirical_bayes as _fit_eb
        res = _fit_eb(
            model=self,
            data=data,
            meta_spec=meta_spec,
            ard_covariates=ard_covariates,
            super_subject_groups=super_subject_groups,
            init_lambda=init_lambda,
            max_em_iters=max_em_iters,
            gamma_prune_threshold=gamma_prune_threshold,
            em_tol=em_tol,
            hessian_method=hessian_method,
            eps_eb=eps_eb,
            eig_floor=eig_floor,
            lambda_bounds=lambda_bounds,
            damping=damping,
            zero_pruned_covariates=zero_pruned_covariates,
            run_post_fit=run_post_fit,
            log_to_mlflow=log_to_mlflow,
            ard_prune_method=ard_prune_method,
            start_sparse=start_sparse,
            evidence_margin=evidence_margin,
            bonferroni_correction=bonferroni_correction,
            alpha_cluster=alpha_cluster,
            min_variance_explained=min_variance_explained,
            min_clusters_for_sandwich=min_clusters_for_sandwich,
            optimization_phase=optimization_phase,
        )
        self.meta_learning_result_ = res
        return self if return_self else res

    def compute_hypergradient(
        self,
        val_data: Optional[pd.DataFrame] = None,
        val_subject_indices: Optional[Sequence[int]] = None,
        meta_spec: Optional[Any] = None,
        lambdas: Optional[Union[np.ndarray, jnp.ndarray]] = None,
        hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
        eig_floor: float = 1e-6,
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
        r"""Compute exact bilevel outer IFT hypergradients on validation data (Stage 6 WP-6.1)."""
        self._sync_meta_optimization_phase(optimization_phase)
        from .meta_learning import (
            _eval_unmanaged_base_prior_nll_and_hessian,
            build_meta_regularization_spec,
            compute_outer_ift_hypergradient,
            evaluate_validation_nll_and_grad,
        )
        if meta_spec is None:
            meta_spec = build_meta_regularization_spec(self)
        if lambdas is None:
            lambdas = meta_spec.init_lambda_vector()

        if getattr(self, "fit_result_", None) is None or getattr(self.fit_result_, "x", None) is None:
            raise ValueError("Model must be fitted before computing hypergradients.")

        opt_params = self.fit_result_.x

        # Outer Hessian Observed Fisher Information
        bundle = self.compute_outer_hessian(
            params=opt_params,
            include_regularization=False,
            hessian_method=hessian_method,
            return_bundle=True,
        )
        R_train = bundle["R_matrix"]

        _, H_base_reg_beta = _eval_unmanaged_base_prior_nll_and_hessian(
            self, opt_params, meta_spec
        )

        # Validation evaluation
        val_nll, grad_val, _ = evaluate_validation_nll_and_grad(
            model=self,
            opt_params=opt_params,
            val_data=val_data,
            val_subject_indices=val_subject_indices,
        )

        ift_res = compute_outer_ift_hypergradient(
            opt_params_star=opt_params,
            lambdas=lambdas,
            meta_spec=meta_spec,
            R_train_beta=R_train,
            grad_val_beta=grad_val,
            eig_floor=eig_floor,
            H_base_reg_beta=H_base_reg_beta,
        )
        ift_res["val_nll"] = val_nll
        ift_res["grad_val_beta"] = grad_val
        return ift_res

    def fit_bilevel_hyperparameters(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        meta_spec: Optional[Any] = None,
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
        return_self: bool = False,
    ) -> Union[Dict[str, Any], Self]:
        r"""Optimize meta-hyperparameters lambda against validation data using Bilevel Outer IFT (Stage 6 WP-6.1).

        Returns the optimization history/summary dictionary by default (and stores it on
        `self.meta_learning_result_` and `self.fit_result_.meta_learning`), or returns
        `self` when `return_self=True` for method chaining.
        """
        from .meta_learning import optimize_hyperparameters_bilevel as _opt_bilevel
        res = _opt_bilevel(
            model=self,
            train_data=train_data,
            val_data=val_data,
            meta_spec=meta_spec,
            ard_covariates=ard_covariates,
            super_subject_groups=super_subject_groups,
            init_lambda=init_lambda,
            max_outer_iters=max_outer_iters,
            outer_lr=outer_lr,
            outer_tol=outer_tol,
            hessian_method=hessian_method,
            eig_floor=eig_floor,
            lambda_bounds=lambda_bounds,
            outer_method=outer_method,
            optimization_phase=optimization_phase,
        )
        self.meta_learning_result_ = res
        return self if return_self else res


    def post_fit(
        self,
        ci_level: Optional[np.float64] = 0.95,
        ci_distribution: Literal['t', 'z'] = 't',
        hessian_source: Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"] = "analytic",
        robust: bool = True,
        ci_type: Literal["both", "transformed", "wald"] = "both",
        hessian_method: Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"] = "auto",
        omega_inv_mode: Literal["exact", "neumann_2nd"] = "exact",
        use_gn_ift_in_hessian: bool = False,
        ci_method: Optional[Literal['bfgs', 'fd_exactJ', 'fisher_information', 'analytic_hessian', 'sandwich', 'observed_fisher', 'r_inv']] = None,
        estimate_summary_stats: bool = False,
        significant_digits: Optional[int] = None,
        log_to_mlflow: bool = True,
        log_advanced_mlflow: bool = True,
        fd_eps: Optional[float] = None,
    ) -> Self:
        r"""
        Compute post-fit diagnostics, standard errors/confidence intervals, residuals,
        prediction DataFrames, summary tables, and information criteria.

        Parameters
        ----------
        ci_level : Optional[float], default 0.95
            Confidence interval level (e.g. 0.95 for 95% CI). If None, CIs and SEs are skipped.
        ci_distribution : Literal['t', 'z'], default 't'
            Distribution for CI calculation ('t' or 'z').
        hessian_source : Literal["analytic", "bfgs", "fd_exactJ", "fisher_information"], default "analytic"
            Curvature / information evaluation source:
            - 'analytic': 2nd-order analytical/hybrid outer Hessian (Stage 2/3) yielding Observed Fisher $\mathbf{R} = \tfrac{1}{2}\mathbf{H}_\beta$ alongside score matrix $\mathbf{S}$.
            - 'bfgs': BFGS inverse Hessian from optimizer ($\mathbf{H}_\beta \approx \mathbf{B}_{\text{inv}}^{-1}$, routed through Stage 4 pushforward).
            - 'fd_exactJ': Finite-difference Jacobian of JIT gradient (routed through Stage 4 pushforward).
            - 'fisher_information': Empirical Fisher / OPG score cross-product ($\mathbf{S}_{\text{unreg}} = \tfrac{1}{4} J^T J$) computed from 1st-order per-subject likelihood gradients and substituting $\mathbf{R} \approx \mathbf{S}$ via Bartlett's identity (cannot be derived from the outer Hessian alone; distinct from Observed Fisher $\mathbf{R}^{-1}$ and inner Gauss-Newton IFT).
        robust : bool, default True
            Whether to use Huber-White sandwich estimator V = R^{-1} S R^{-1} (True)
            or model-based Observed Fisher Information V = R^{-1} (False).
        ci_type : Literal["both", "transformed", "wald"], default "both"
            Confidence interval reporting format.
        hessian_method : Literal["auto", "analytic_3rd", "hybrid_ode_fd", "hybrid_tangent_fd"], default "auto"
            Method to evaluate outer Hessian when hessian_source == 'analytic'.
        omega_inv_mode : Literal["exact", "neumann_2nd"], default "exact"
            Matrix inversion mode for omega2: 'exact' or 'neumann_2nd'.
        ci_method : Optional[str], default None
            Legacy alias mapping to (hessian_source, robust) for 100% backward compatibility.
        estimate_summary_stats : bool, default False
            Whether to compute secondary pharmacokinetic summary calculations (e.g. AUC, Cmax, t1/2).
        significant_digits : Optional[int], default None
            If provided, rounds numeric columns in `param_summary` to this number of digits.
        log_to_mlflow : bool, default True
            Whether to log post-fit metrics and tables to MLflow.
        log_advanced_mlflow : bool, default True
            Whether to log advanced metrics (AIC, BIC, Log-Likelihood) and tables (pred_df, subject tables) to MLflow.

        Returns
        -------
        Self
            The model instance with populated post-fit fields on self.fit_result_ and model-level attributes.
        """
        if self.fit_result_ is None:
            raise ValueError("Cannot run post_fit() before fitting the model. Call fit2() first.")

        _jax_objective_function = getattr(self, "_jax_objective_function_", None)
        _jax_obj_and_grad = getattr(self, "_jax_obj_and_grad_", None)
        predict_unpack = getattr(self, "_predict_unpack_", None)
        loss_static_kwargs = getattr(self, "loss_static_kwargs_", None)
        unpacker_static_kwargs = getattr(self, "unpacker_static_kwargs_", None)
        ode_coeffs_idx_map = getattr(self, "ode_coeffs_idx_map_", None)
        fit_result_summary = self.fit_result_summary_template.copy()

        if _jax_objective_function is None or loss_static_kwargs is None or predict_unpack is None:
            raise ValueError(
                "Model is missing compiled objective functions or static kwargs. "
                "Ensure fit2() was called prior to post_fit()."
            )

        print("Starting Post Fit Methods")
        bfgs_hess_inv = getattr(self.fit_result_, "bfgs_hess_inv", None)

        # Resolve legacy ci_method alias if provided
        if ci_method is not None:
            if ci_method in ("observed_fisher", "r_inv"):
                _source = "analytic"
                _robust = False
            elif ci_method in ("analytic_hessian", "sandwich"):
                _source = "analytic"
                _robust = True
            elif ci_method == "fisher_information":
                _source = "fisher_information"
                _robust = False
            elif ci_method == "bfgs":
                _source = "bfgs"
                _robust = True
            elif ci_method == "fd_exactJ":
                _source = "fd_exactJ"
                _robust = True
            else:
                _source = hessian_source
                _robust = robust
        else:
            _source = hessian_source
            _robust = robust

        if bfgs_hess_inv is None and _source == 'bfgs' and ci_level is not None:
            raise ValueError(
                "hessian_source='bfgs' (or ci_method='bfgs') requires a stored BFGS inverse Hessian "
                "(fit_result_.bfgs_hess_inv), which is unavailable for the active optimizer. "
                "Use hessian_source='analytic', 'fd_exactJ', or 'fisher_information', or pass ci_level=None."
            )

        self._resolve_sensitivity_order_spec(
            hessian_source=(_source if ci_level is not None else "none"),
            hessian_method=hessian_method,
            use_gn_ift_in_hessian=use_gn_ift_in_hessian,
            include_ci_spec=True,
            emit_warnings=True,
            context="post_fit",
            ci_fd_eps=fd_eps,
        )

        if ci_level is not None:
            if _source == 'analytic':
                hess_fd_kw = {"fd_eps": float(fd_eps)} if fd_eps is not None else {}
                outer_bundle = self.compute_outer_hessian(
                    params=self.fit_result_.x,
                    include_regularization=True,
                    use_gn_ift_in_hessian=use_gn_ift_in_hessian,
                    hessian_method=hessian_method,
                    omega_inv_mode=omega_inv_mode,
                    return_bundle=True,
                    **hess_fd_kw,
                )
                analytic_hess_fn = None
            else:
                outer_bundle = None
                analytic_hess_fn = None

            eff_post_fd_eps = (
                float(fd_eps)
                if fd_eps is not None
                else (self._resolve_default_fd_eps(hessian_source="fd_exactJ") if _source == "fd_exactJ" else None)
            )
            ci_dict, alpha_info = get_robust_ci_foce_jax(
                self.fit_result_,
                jax_objective_function_predict=_jax_objective_function,
                compiled_value_and_grad_fn=_jax_obj_and_grad,
                n_subjects=loss_static_kwargs['time_mask_y'][0].shape[0],
                ci_level=ci_level,
                ci_dist=ci_distribution,
                hessian_source=_source,
                robust=_robust,
                ci_type=ci_type,
                ci_method=ci_method,
                analytic_hess_fn=analytic_hess_fn,
                outer_hessian_bundle=outer_bundle,
                bfgs_inv_hess=bfgs_hess_inv,
                unpacker_static_kwargs=unpacker_static_kwargs,
                loss_static_kwargs=loss_static_kwargs,
                fd_eps=eff_post_fd_eps,
            )
            self.fit_result_ci_ = ci_dict
            self.fit_result_.ci = ci_dict
            self.fit_result_.alpha_info = alpha_info
            alpha, alpha_label = alpha_info

            if ci_dict.get("asymptotic_inference") is not None:
                self.fit_result_.outer_hessian_bundle = (
                    outer_bundle if outer_bundle is not None else ci_dict.get("outer_hessian_bundle")
                )
                self.fit_result_.r_matrix = ci_dict.get("r_matrix")
                self.fit_result_.r_matrix_natural = ci_dict.get("r_matrix_natural")
                self.fit_result_.s_matrix = ci_dict.get("s_matrix")
                self.fit_result_.s_matrix_natural = ci_dict.get("s_matrix_natural")
                self.fit_result_.cov_r = ci_dict.get("cov_r")
                self.fit_result_.cov_r_natural = ci_dict.get("cov_r_natural")
                self.fit_result_.cov_sandwich = ci_dict.get("cov_sandwich")
                self.fit_result_.cov_sandwich_natural = ci_dict.get("cov_sandwich_natural")
                self.fit_result_.corr_r = ci_dict.get("corr_r")
                self.fit_result_.corr_r_natural = ci_dict.get("corr_r_natural")
                self.fit_result_.corr_sandwich = ci_dict.get("corr_sandwich")
                self.fit_result_.corr_sandwich_natural = ci_dict.get("corr_sandwich_natural")
                self.fit_result_.condition_number_r = ci_dict.get("condition_number_r")
                self.fit_result_.condition_number_r_natural = ci_dict.get("condition_number_r_natural")
                self.fit_result_.collinearity_warning = ci_dict.get("collinearity_warning")
                self.fit_result_.asymptotic_inference = ci_dict.get("asymptotic_inference")
                opt_idx = unpacker_static_kwargs.get("opt_params_combined_params_idx")
                summary_param_names = None
                if (
                    hasattr(self, "fit_result_summary_template")
                    and self.fit_result_summary_template is not None
                ):
                    summary_names = self.fit_result_summary_template["fit_result_summary_name"].tolist()
                    if opt_idx is not None and len(opt_idx) > 0 and max(opt_idx) < len(summary_names):
                        summary_param_names = [str(summary_names[i]) for i in opt_idx]
                self.fit_result_.summary_df = build_asymptotic_inference_summary_df(
                    ci_dict["asymptotic_inference"],
                    param_names=summary_param_names,
                    alpha_label=str(alpha_label),
                )
                if ci_dict.get("r_matrix") is not None:
                    self.fit_result_.hessian_conditioning = compute_hessian_conditioning(
                        ci_dict["r_matrix"]
                    )
                if (
                    isinstance(self.fit_result_.outer_hessian_bundle, dict)
                    and "H_unreg_beta" in self.fit_result_.outer_hessian_bundle
                ):
                    self.fit_result_.prior_spectral_shift = decompose_prior_spectral_shift(
                        self.fit_result_.outer_hessian_bundle
                    )
            else:
                self.fit_result_.s_matrix = ci_dict.get("s_matrix")
                self.fit_result_.cov_sandwich = ci_dict.get("opt_robust_cov_matrix")
                self.fit_result_.corr_sandwich = ci_dict.get("corr_matrix")
        else:
            self.fit_result_ci_ = None
            self.fit_result_.ci = None
            self.fit_result_.alpha_info = None
            alpha_label = '95'

        loss_bundle = self.evaluate_objective(return_aux=True, use_cached_aux=True)

        self.fit_result_.b_i = deepcopy(loss_bundle[1]['b_i'])
        self.fit_result_.pred_y = deepcopy([
            loss_bundle[1]['padded_pred_y'][ode_idx][self.time_mask[ode_idx]]
            for ode_idx in range(self._n_ode)
        ])
        self.fit_result_._loss_bundle = deepcopy(loss_bundle)
        self.fit_result_.neg2ll = deepcopy(loss_bundle[1]['outer_neg2ll'])

        self.fit_result_predict_input_params_ = predict_unpack(self.fit_result_.x)
        self.fit_result_.unpacked_params = deepcopy(self.fit_result_predict_input_params_)

        me_alt_preds, me_padded_pred_and_mask, me_fitted_subject_coeff_res = predict_with_params(
            loss_static_kwargs=loss_static_kwargs,
            dynamic_params=self.fit_result_predict_input_params_,
            b_i=self.fit_result_.b_i,
        )
        me_fitted_subject_coeff = me_fitted_subject_coeff_res['true_scale']

        no_me_alt_preds, no_me_padded_pred_and_mask, no_me_fitted_subject_coeff_res = predict_with_params(
            loss_static_kwargs=loss_static_kwargs,
            dynamic_params=self.fit_result_predict_input_params_,
            b_i=None,
        )
        no_me_fitted_subject_coeff = no_me_fitted_subject_coeff_res['true_scale']

        # Estimate CPRED and CWRES
        cpred_padded_list, cwres_padded_list = calculate_cwres_cpred(
            loss_bundle[1],
            loss_static_kwargs,
        )

        # calculate some useful per prediction summary methods
        sigma2_add = self.fit_result_predict_input_params_['sigma2_add']
        sigma_prop = self.fit_result_predict_input_params_['sigma_prop']
        me_padded_preds, me_mask, me_padded_preds_full = me_padded_pred_and_mask
        no_me_padded_preds, no_me_mask, no_me_padded_preds_full = no_me_padded_pred_and_mask
        _n_ode = loss_static_kwargs['n_ode']
        _subject_ode_active_status = loss_static_kwargs['subject_ode_active_status']
        pred_df = []
        for ode_idx in range(_n_ode):
            _active_status = _subject_ode_active_status[:, ode_idx]
            _me_mask = me_mask[ode_idx][_active_status]
            _no_me_mask = no_me_mask[ode_idx][_active_status]
            _me_padded_preds = me_padded_preds[ode_idx][_active_status][_me_mask]
            _no_me_padded_preds = no_me_padded_preds[ode_idx][_active_status][_no_me_mask]
            _cpreds = cpred_padded_list[ode_idx][_active_status][_no_me_mask]
            _cwres = cwres_padded_list[ode_idx][_active_status][_no_me_mask]
            _sigma_prop = sigma_prop[ode_idx]
            _sigma2_add = sigma2_add[ode_idx]
            _ode_output_names = self.ode_output_names[ode_idx]
            _me_padded_preds_full = me_padded_preds_full[ode_idx][_active_status][_me_mask]
            _no_me_padded_preds_full = no_me_padded_preds_full[ode_idx][_active_status][_no_me_mask]
            fit_preds_df = self.ode_data[ode_idx]['data'].copy()

            err_add = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
            err_prop = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None
            if err_add is not None and getattr(err_add, "group_by", None) is not None:
                enc_add = self.error_group_encoders_[ode_idx]["add"]
                g_idx_add = fit_preds_df[err_add.group_by].map(enc_add).fillna(0).astype(int).values
                s2_add_vec = np.asarray(_sigma2_add)
                _sigma2_add_eval = s2_add_vec[g_idx_add]
            else:
                _sigma2_add_eval = _sigma2_add

            if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                enc_prop = self.error_group_encoders_[ode_idx]["prop"]
                g_idx_prop = fit_preds_df[err_prop.group_by].map(enc_prop).fillna(0).astype(int).values
                sp_vec = np.asarray(_sigma_prop)
                _sigma_prop_eval = sp_vec[g_idx_prop]
            else:
                _sigma_prop_eval = _sigma_prop

            ode_i_propagate_sigma2 = (
                self.propagate_sigma2_arr_[ode_idx]
                if hasattr(self, "propagate_sigma2_arr_") and ode_idx < len(self.propagate_sigma2_arr_)
                else propagate_sigma2_combined
            )
            _sigma2_combined_me = np.asarray(ode_i_propagate_sigma2(_me_padded_preds, _sigma2_add_eval, _sigma_prop_eval))
            _sigma2_combined_no_me = np.asarray(ode_i_propagate_sigma2(_no_me_padded_preds, _sigma2_add_eval, _sigma_prop_eval))
            _dep_var_col = self.dep_var_cols[ode_idx]
            weight = np.sqrt(_sigma2_combined_no_me)
            if self.occasion_col is not None and self.occasion_col in fit_preds_df.columns:
                fit_preds_df["dosing_occasion__OCC"] = fit_preds_df[self.occasion_col]
            PRED_col = f"pop_pred_{_dep_var_col}__PRED"
            fit_preds_df[PRED_col] = _no_me_padded_preds
            fit_preds_df["pop_pred_resid__RES"] = fit_preds_df[_dep_var_col] - fit_preds_df[PRED_col]
            fit_preds_df["weighted_pop_pred_resid__WRES"] = (
                fit_preds_df["pop_pred_resid__RES"] / weight
            )
            CPRED_col = f"conditional_pred_{_dep_var_col}__CPRED"
            fit_preds_df[CPRED_col] = _cpreds
            fit_preds_df["conditional_pred_resid__CRES"] = fit_preds_df[_dep_var_col] - fit_preds_df[CPRED_col]
            fit_preds_df["weighted_conditional_pred_resid__CWRES"] = _cwres

            weight = np.sqrt(_sigma2_combined_me)
            IPRED_col = f"indiv_pred_{_dep_var_col}__IPRED"
            fit_preds_df[IPRED_col] = _me_padded_preds
            fit_preds_df["indiv_pred_resid__IRES"] = fit_preds_df[_dep_var_col] - fit_preds_df[IPRED_col]
            fit_preds_df["weighted_indiv_pred_resid__IWRES"] = (
                fit_preds_df["indiv_pred_resid__IRES"] / weight
            )

            _me_ode_output_cols = [f"pop_pred_{i}" for i in _ode_output_names]
            fit_preds_df[_me_ode_output_cols] = _me_padded_preds_full

            _no_me_ode_output_cols = [f"indiv_pred_{i}" for i in _ode_output_names]
            fit_preds_df[_no_me_ode_output_cols] = _no_me_padded_preds_full

            pred_df.append(fit_preds_df.copy())

        self.fit_result_.pred_df = pred_df

        # the pop coeffs have already been uncentered, but are still on log scale
        frs_params = self.fit_result_predict_input_params_['pop_coeff'].tolist()

        # convert the sigma2_add to sigma_add
        if unpacker_static_kwargs['use_additive_sigma']:
            if getattr(self, "sigma_add_ode_slices_", None) is not None:
                report_sigma2_add = self.fit_result_predict_input_params_['sigma2_add']
                flat_add = []
                for s2 in report_sigma2_add:
                    flat_add.extend(np.sqrt(np.atleast_1d(s2)).tolist())
                frs_params.extend(flat_add)
            else:
                n_unique_add = pd.DataFrame([self.sigma_add_unpack_map[k] for k in self.sigma_add_unpack_map])['global'].nunique()
                sigma_add_condense = [None for _ in range(n_unique_add)]
                report_sigma2_add = self.fit_result_predict_input_params_['sigma2_add'].tolist()
                report_sigma_add = np.sqrt(report_sigma2_add)
                for _idx in self.sigma_add_unpack_map:
                    condense_idx = self.sigma_add_unpack_map[_idx]['local']
                    sigma_add_condense[condense_idx] = report_sigma_add[_idx]
                sigma_add_condense = [i for i in sigma_add_condense if i is not None]
                frs_params.extend(sigma_add_condense)

        if unpacker_static_kwargs['use_proportional_sigma']:
            if getattr(self, "sigma_prop_ode_slices_", None) is not None:
                report_sigma_prop = self.fit_result_predict_input_params_['sigma_prop']
                flat_prop = []
                for sp in report_sigma_prop:
                    flat_prop.extend(np.atleast_1d(sp).tolist())
                frs_params.extend(flat_prop)
            else:
                n_unique_prop = pd.DataFrame([self.sigma_prop_unpack_map[k] for k in self.sigma_prop_unpack_map])['global'].nunique()
                sigma_prop_condense = [None for _ in range(n_unique_prop)]
                report_sigma_prop = self.fit_result_predict_input_params_['sigma_prop'].tolist()
                for _idx in self.sigma_prop_unpack_map:
                    condense_idx = self.sigma_prop_unpack_map[_idx]['local']
                    sigma_prop_condense[condense_idx] = report_sigma_prop[_idx]
                sigma_prop_condense = [i for i in sigma_prop_condense if i is not None]
                frs_params.extend(sigma_prop_condense)

        # construct the 'reportable' omega related metrics
        # the sqrt of the diag of omega2, the SD of the omega distributions
        # the correlations between the b_i drawn from those omega dists
        # Note: when IOV is enabled, `omega2` in `fit_result_predict_input_params_` is the
        # augmented block-diagonal matrix \Omega_aug of shape (n_iiv + K * n_iov, n_iiv + K * n_iov).
        # Slice to the top-left (n_iiv, n_iiv) IIV block here because IOV SDs are appended
        # separately below in lines 6805+.
        report_omega2 = self.fit_result_predict_input_params_['omega2']
        n_iiv_report = len(self.subject_level_intercept_sds.columns) if hasattr(self, "subject_level_intercept_sds") else report_omega2.shape[0]
        report_omega2_iiv = report_omega2[:n_iiv_report, :n_iiv_report]
        omega_diag = np.sqrt(np.diag(report_omega2_iiv))
        if self.use_full_omega:
            sd_matrix = np.outer(omega_diag, omega_diag)
            corr_matrix = np.copy(report_omega2_iiv / (sd_matrix + 1e-9))
            frs_omega_corr = np.copy(report_omega2_iiv)
            np.fill_diagonal(frs_omega_corr, omega_diag)
            corr_idx = np.tril_indices_from(corr_matrix, k=-1)
            frs_omega_corr[corr_idx] = corr_matrix[corr_idx]
            omega_corr_idx = np.tril_indices_from(frs_omega_corr)
            frs_omega_corr = frs_omega_corr[omega_corr_idx].flatten()
            frs_params.extend(frs_omega_corr.tolist())
        else:
            frs_params.extend(omega_diag.tolist())

        # IOV omega SDs
        if hasattr(self, "occasion_level_intercept_sds") and len(self.occasion_level_intercept_sds.columns) > 0:
            omega_iov_vals = self.fit_result_predict_input_params_.get('omega_iov', None)
            if omega_iov_vals is not None:
                frs_params.extend(np.asarray(omega_iov_vals).flatten().tolist())
            else:
                frs_params.extend(self.occasion_level_intercept_sds.values.flatten().tolist())

        # the theta coeffs have already been uncentered, but are still on log scale
        if 'theta_unique' in self.fit_result_predict_input_params_:
            frs_params.extend(self.fit_result_predict_input_params_['theta_unique'].tolist())
        else:
            frs_params.extend(self.fit_result_predict_input_params_['theta'].tolist())

        if ci_level is not None and self.fit_result_ci_ is not None:
            opt_idx = unpacker_static_kwargs['opt_params_combined_params_idx']
            full_sd = np.full(len(frs_params), np.nan, dtype=np.float64)
            full_lower = np.full(len(frs_params), np.nan, dtype=np.float64)
            full_upper = np.full(len(frs_params), np.nan, dtype=np.float64)
            full_rse = np.full(len(frs_params), np.nan, dtype=np.float64)
            if opt_idx is not None and len(opt_idx) > 0:
                full_sd[opt_idx] = self.fit_result_ci_['log_std_errors']
                full_lower[opt_idx] = self.fit_result_ci_[f"log_lower_ci{alpha_label}"]
                full_upper[opt_idx] = self.fit_result_ci_[f"log_upper_ci{alpha_label}"]
                full_rse[opt_idx] = np.abs(self.fit_result_ci_['log_std_errors'] / np.asarray(frs_params)[opt_idx]) * 100
        else:
            full_sd = None
            full_rse = None
            full_lower = None
            full_upper = None

        fit_result_summary_data = {
            'fitted_param_val': frs_params,
            "fitted_param_sd": full_sd,
            "fitted_param_rse": full_rse,
            f"fitted_params_lower_ci{alpha_label}": full_lower,
            f"fitted_params_upper_ci{alpha_label}": full_upper,
        }
        for k in fit_result_summary_data:
            fit_result_summary[k] = pd.NA
            fit_result_summary[k] = fit_result_summary[k].astype(pd.Float64Dtype())
            fit_result_summary[k] = fit_result_summary_data[k]
        filt1 = fit_result_summary['population_coeff']
        filt2 = fit_result_summary["coeff_dep_var"]
        display_all_ci = False
        if display_all_ci:
            filt = np.repeat(True, fit_result_summary.shape[0])
        else:
            filt = filt1 | filt2
        fit_result_summary.loc[filt, "back_transformed_param_val"] = (
            np.exp(fit_result_summary.loc[filt, "fitted_param_val"])
        )
        if ci_level is not None:
            fit_result_summary.loc[filt, f"back_transformed_lower_ci{alpha_label}"] = np.exp(
                fit_result_summary.loc[filt, f"fitted_params_lower_ci{alpha_label}"]
            )
            fit_result_summary.loc[filt, f"back_transformed_upper_ci{alpha_label}"] = np.exp(
                fit_result_summary.loc[filt, f"fitted_params_upper_ci{alpha_label}"]
            )

        # Stage 4 Natural & Transformed CIs for all unified Stage 4 methods
        if (
            ci_level is not None
            and self.fit_result_ci_ is not None
            and self.fit_result_ci_.get("asymptotic_inference") is not None
        ):
            asymp_inf = self.fit_result_ci_.get("asymptotic_inference")
            if asymp_inf is not None and opt_idx is not None and len(opt_idx) > 0:
                n_rows = len(frs_params)
                full_nat_val = np.full(n_rows, np.nan, dtype=np.float64)
                full_nat_se = np.full(n_rows, np.nan, dtype=np.float64)
                full_nat_rse = np.full(n_rows, np.nan, dtype=np.float64)
                full_nat_wald_lo = np.full(n_rows, np.nan, dtype=np.float64)
                full_nat_wald_hi = np.full(n_rows, np.nan, dtype=np.float64)
                full_trans_lo = np.full(n_rows, np.nan, dtype=np.float64)
                full_trans_hi = np.full(n_rows, np.nan, dtype=np.float64)

                full_nat_val[opt_idx] = asymp_inf["natural_params"]
                full_nat_se[opt_idx] = asymp_inf["std_errors_natural"]
                full_nat_rse[opt_idx] = asymp_inf["rse_pct_natural"]
                full_nat_wald_lo[opt_idx] = asymp_inf["natural_wald_lower_ci"]
                full_nat_wald_hi[opt_idx] = asymp_inf["natural_wald_upper_ci"]
                full_trans_lo[opt_idx] = asymp_inf["transformed_lower_ci"]
                full_trans_hi[opt_idx] = asymp_inf["transformed_upper_ci"]

                stage4_cols = {
                    "natural_param_val": full_nat_val,
                    "natural_param_se": full_nat_se,
                    "natural_param_rse": full_nat_rse,
                }
                if ci_type in ("both", "wald"):
                    stage4_cols[f"natural_wald_lower_ci{alpha_label}"] = full_nat_wald_lo
                    stage4_cols[f"natural_wald_upper_ci{alpha_label}"] = full_nat_wald_hi
                if ci_type in ("both", "transformed"):
                    stage4_cols[f"transformed_lower_ci{alpha_label}"] = full_trans_lo
                    stage4_cols[f"transformed_upper_ci{alpha_label}"] = full_trans_hi

                for col_name, col_data in stage4_cols.items():
                    fit_result_summary[col_name] = col_data

                fit_result_summary.loc[opt_idx, "back_transformed_param_val"] = full_nat_val[opt_idx]
                selected_lo = full_nat_wald_lo[opt_idx] if ci_type == "wald" else full_trans_lo[opt_idx]
                selected_hi = full_nat_wald_hi[opt_idx] if ci_type == "wald" else full_trans_hi[opt_idx]
                fit_result_summary.loc[opt_idx, f"back_transformed_lower_ci{alpha_label}"] = selected_lo
                fit_result_summary.loc[opt_idx, f"back_transformed_upper_ci{alpha_label}"] = selected_hi

        fit_result_summary["bsv_cv_pct"] = pd.NA
        fit_result_summary["bsv_cv_pct"] = fit_result_summary["bsv_cv_pct"].astype(pd.Float64Dtype())
        fit_result_summary["shrinkage_sd_pct"] = pd.NA
        fit_result_summary["shrinkage_sd_pct"] = fit_result_summary["shrinkage_sd_pct"].astype(pd.Float64Dtype())

        shrinkage_map = {}
        if (
            getattr(self, "model_has_subj_level_effects", False)
            and hasattr(self, "omega_diag_names_jax_")
            and self.omega_diag_names_jax_
        ):
            omega_model_coeffs = [
                c[0][0] if self.use_full_omega else c[0]
                for c in self.omega_diag_names_jax_
            ]
            b_i_vals = np.asarray(self.fit_result_.b_i)
            for k, coeff_name in enumerate(omega_model_coeffs):
                eta_sd_k = float(np.std(b_i_vals[:, k]))
                omega_k = float(omega_diag[k])
                bsv_cv_pct_k = float(100.0 * np.sqrt(np.exp(omega_k**2) - 1.0))
                shrinkage_sd_pct_k = float((1.0 - (eta_sd_k / (omega_k + 1e-12))) * 100.0)

                shrinkage_map[coeff_name] = shrinkage_sd_pct_k

                pop_row_mask = (
                    (fit_result_summary["population_coeff"] == True)
                    & (fit_result_summary["model_coeff"] == coeff_name)
                )
                fit_result_summary.loc[pop_row_mask, "bsv_cv_pct"] = bsv_cv_pct_k
                fit_result_summary.loc[pop_row_mask, "shrinkage_sd_pct"] = shrinkage_sd_pct_k

        if (
            hasattr(self, "occasion_level_intercept_sds")
            and len(self.occasion_level_intercept_sds.columns) > 0
            and getattr(self.fit_result_, "b_i", None) is not None
        ):
            b_i_vals = np.asarray(self.fit_result_.b_i)
            pop_j_idx = loss_static_kwargs.get("pop_coeff_for_J_idx", None) if loss_static_kwargs is not None else None
            n_iiv = len(pop_j_idx) if pop_j_idx is not None else len(getattr(self, "subject_level_intercept_sds", pd.DataFrame()).columns)
            n_iov = len(self.occasion_level_intercept_sds.columns)
            n_occ = loss_static_kwargs.get("n_occ", 1) if loss_static_kwargs is not None else 1

            if getattr(self, "subject_occ_active_status_per_ode", None) is not None:
                act_mask = np.any([np.asarray(m) for m in self.subject_occ_active_status_per_ode], axis=0)
            else:
                act_mask = np.ones((b_i_vals.shape[0], n_occ), dtype=bool)

            omega_iov_vals = self.fit_result_predict_input_params_.get('omega_iov', None)
            if omega_iov_vals is None:
                omega_iov_vals = np.asarray(self.occasion_level_intercept_sds.values.flatten())
            else:
                omega_iov_vals = np.asarray(omega_iov_vals).flatten()

            for m, col in enumerate(self.occasion_level_intercept_sds.columns):
                coeff_name, omega_name = col
                cols_m = [n_iiv + k * n_iov + m for k in range(n_occ)]
                kappa_all_m = b_i_vals[:, cols_m]
                kappa_active_m = kappa_all_m[act_mask]

                kappa_sd_m = float(np.std(kappa_active_m, ddof=0))
                omega_iov_m = float(omega_iov_vals[m])
                bsv_cv_pct_m = float(100.0 * np.sqrt(np.exp(omega_iov_m**2) - 1.0))
                shrinkage_sd_pct_m = float((1.0 - (kappa_sd_m / (omega_iov_m + 1e-12))) * 100.0)

                shrinkage_map[f"iov_{coeff_name}"] = shrinkage_sd_pct_m
                shrinkage_map[omega_name] = shrinkage_sd_pct_m

                iov_row_mask = (
                    (fit_result_summary["occasion_level_intercept"] == True)
                    & (
                        (fit_result_summary["occasion_level_intercept_name"] == omega_name)
                        | (fit_result_summary["model_coeff"] == coeff_name)
                    )
                )
                fit_result_summary.loc[iov_row_mask, "bsv_cv_pct"] = bsv_cv_pct_m
                fit_result_summary.loc[iov_row_mask, "shrinkage_sd_pct"] = shrinkage_sd_pct_m

        self.fit_result_.shrinkage = pd.Series(shrinkage_map, name="shrinkage_sd_pct", dtype=float)

        if significant_digits is not None:
            numeric_cols = fit_result_summary.select_dtypes(include=[np.number]).columns
            fit_result_summary[numeric_cols] = fit_result_summary[numeric_cols].round(significant_digits)
        self.fit_result_summary_ = fit_result_summary.copy()
        self.fit_result_.param_summary = fit_result_summary.copy()

        from .eval_utils import compare_residual_statistics
        self.fit_result_.residual_stats = compare_residual_statistics(
            self,
            res_types=("CRES", "CWRES", "IWRES", "RES", "WRES", "IRES"),
        )

        fitted_subject_ode_params = {
            "no_me": pd.DataFrame(dtype=pd.Float64Dtype()),
            "with_me": pd.DataFrame(dtype=pd.Float64Dtype()),
        }

        no_me_2d = no_me_fitted_subject_coeff[:, 0, 0, :] if no_me_fitted_subject_coeff.ndim == 4 else no_me_fitted_subject_coeff[:, 0, :]
        me_2d = me_fitted_subject_coeff[:, 0, 0, :] if me_fitted_subject_coeff.ndim == 4 else me_fitted_subject_coeff[:, 0, :]
        fitted_subject_ode_params["no_me"][self.pk_args_diffeq] = no_me_2d
        fitted_subject_ode_params["with_me"][self.pk_args_diffeq] = me_2d
        self.fit_result_subject_ode_params_ = deepcopy(fitted_subject_ode_params)
        self.fit_result_.subject_ode_params_PRED = fitted_subject_ode_params["no_me"].copy()
        self.fit_result_.subject_ode_params_IPRED = fitted_subject_ode_params["with_me"].copy()

        if estimate_summary_stats:
            summary_no_me = {}
            summary_with_me = {}
            for ode_idx, ode_obj in enumerate(self.pk_model_class):
                ode_map = ode_coeffs_idx_map
                no_me_df = self.fit_result_.subject_ode_params_PRED.apply(
                    lambda row: ode_obj.summary_calculations(row.values, args_unpack_dict=ode_map),
                    axis=1,
                    result_type='expand',
                )
                with_me_df = self.fit_result_.subject_ode_params_IPRED.apply(
                    lambda row: ode_obj.summary_calculations(row.values, args_unpack_dict=ode_map),
                    axis=1,
                    result_type='expand',
                )
                summary_no_me[ode_idx] = no_me_df
                summary_with_me[ode_idx] = with_me_df
            summary_pk_stats = {
                "no_me": summary_no_me[0] if len(summary_no_me) == 1 else summary_no_me,
                "with_me": summary_with_me[0] if len(summary_with_me) == 1 else summary_with_me,
            }
            self.fit_result_summary_pk_stats_ = deepcopy(summary_pk_stats)
            self.fit_result_.subject_pk_params_PRED = summary_pk_stats["no_me"].copy()
            self.fit_result_.subject_pk_params_IPRED = summary_pk_stats["with_me"].copy()

        n_p = len(self.fit_result_.x)
        self.fit_result_.aic = self.fit_result_.neg2ll + 2 * (n_p)
        total_y_true_len = np.sum([
            np.sum(me_mask[i][_subject_ode_active_status[:, i]]) for i in range(_n_ode)
        ])
        self.fit_result_.bic = self.fit_result_.neg2ll + (n_p) * total_y_true_len

        run_summary = pd.Series(dtype=pd.Float64Dtype())
        run_summary['OBJF'] = self.fit_result_.fun
        run_summary['Negative 2 Log-Likelihood'] = self.fit_result_.neg2ll
        run_summary['Log-Likelihood'] = self.fit_result_.neg2ll / -2.0
        run_summary['AIC'] = self.fit_result_.aic
        run_summary['BIC'] = self.fit_result_.bic
        if getattr(self.fit_result_, "condition_number_r", None) is not None:
            run_summary['Condition Number (R)'] = self.fit_result_.condition_number_r
        self.fit_result_.metrics = run_summary.copy()
        self.fit_result_.post_fit_completed = True

        if log_to_mlflow and getattr(self, "mlflow_run_id_", None) is not None:
            mlf_manager = getattr(self, "_mlf_manager_", None) or MLflowRunManager(self)
            self.fit_result_.run_id = self.mlflow_run_id_
            loss_payload = (
                loss_bundle[1]
                if (isinstance(loss_bundle, (tuple, list)) and len(loss_bundle) > 1)
                else loss_bundle
            )
            active_run = mlflow.active_run()
            if active_run is not None and active_run.info.run_id == self.mlflow_run_id_:
                mlf_manager.log_post_fit(
                    self.fit_result_,
                    self.fit_result_summary_,
                    loss_bundle=loss_payload,
                    log_advanced_metrics=log_advanced_mlflow,
                )
            else:
                with mlflow.start_run(run_id=self.mlflow_run_id_):
                    mlf_manager.log_post_fit(
                        self.fit_result_,
                        self.fit_result_summary_,
                        loss_bundle=loss_payload,
                        log_advanced_metrics=log_advanced_mlflow,
                    )

        try:
            out = deepcopy(self)
        except TypeError as e:
            print(f"Returning `CompartmentalModel` without `deepcopy` due to:\n{e}")
            out = self
        return out


    def _generate_fitted_model_name(self, ignore_fit_status: bool = False) -> str:
        r"""Generate a unique deterministic string identifier for the fitted model instance.

        Combines batch ID, model name, and fit UUID into the format
        `b-{batch_id}_m-{model_name}_f-{fit_id}`.

        Parameters
        ----------
        ignore_fit_status : bool, default=False
            If True, generates the name even if `fit_result_` is None.

        Returns
        -------
        str
            Deterministic model identifier string.

        Raises
        ------
        ValueError
            If the model has not been fit and `ignore_fit_status` is False.
        """
        if (self.fit_result_ is None) and not ignore_fit_status:
            raise ValueError(
                "The Model must be fit before generating a fitted model id"
            )
        else:
            return f"b-{str(self.batch_id)}_m-{str(self.model_name)}_f-{str(self.fit_id)}"

    def _prepare_prediction_inputs(
        self,
        data: Optional[pd.DataFrame] = None,
        timepoints: Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]] = None,
        include_iov_effects: bool = True,
    ) -> Dict[str, Any]:
        r"""Prepare prediction inputs and evaluation grids without mutating fitted model state.

        Resolves evaluation grids (discrete dataset observations vs. dense continuous grids),
        extracts dosing and baseline states, maps empirical Bayes random effects ($b_i$) for
        previously seen subjects, and formats covariate tensors.

        Parameters
        ----------
        data : Optional[pd.DataFrame], default=None
            Input dataset containing subject identifiers, doses, and covariates.
            Defaults to training data `self.data` if None.
        timepoints : Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]], default=None
            Evaluation timepoints. If None, evaluates at observed dataset timepoints.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing resolved evaluation grids, time masks, initial values,
            doses, random effect vectors, and covariate tensors.
        """
        if self.fit_result_ is None:
            raise ValueError("The Model must be fit before calling predict().")

        # Ensure parameters are unpacked
        if getattr(self.fit_result_, "unpacked_params", None) is None:
            if hasattr(self, "_predict_unpack_") and self._predict_unpack_ is not None:
                self.fit_result_.unpacked_params = self._predict_unpack_(self.fit_result_.x)
            else:
                raise ValueError("Cannot unpack fitted parameters: _predict_unpack_ is not available.")

        subject_id_c = self.groupby_col
        time_col = self.time_col

        # Resolve data
        is_default_train_data = data is None
        if is_default_train_data:
            data = self.data.copy()
        else:
            data = data.copy()

        if subject_id_c not in data.columns:
            raise ValueError(f"groupby_col '{subject_id_c}' must be present in prediction data.")

        # Determine subject ordering
        if is_default_train_data and hasattr(self, "_subject_data_lookup"):
            unique_pred_subjects = np.asarray(self._subject_data_lookup['unique_subjects'].flatten())
        else:
            unique_pred_subjects = np.sort(data[subject_id_c].unique())
        n_pred_subjects = len(unique_pred_subjects)

        # Extract baseline rows (first row per subject)
        if time_col in data.columns:
            sorted_data = data.sort_values(by=[subject_id_c, time_col])
        else:
            sorted_data = data
        first_rows = sorted_data.drop_duplicates(subset=[subject_id_c], keep="first").set_index(subject_id_c).reindex(unique_pred_subjects).reset_index()

        # Build ODE data and homogenize timepoints across ODEs using _homongenize_timepoints
        all_pred_subjects_df = pd.DataFrame(unique_pred_subjects, columns=[subject_id_c])
        pred_ode_data = []

        if timepoints is not None:
            is_dense_grid = True
            # Case A: list of grids provided, one per ODE
            if (
                isinstance(timepoints, list)
                and len(timepoints) == self._n_ode
                and isinstance(timepoints[0], (list, np.ndarray, Sequence))
            ):
                ode_grids = [np.sort(np.unique(np.asarray(tp, dtype=np.float64))) for tp in timepoints]
            else:
                common_grid = np.sort(np.unique(np.asarray(timepoints, dtype=np.float64)))
                ode_grids = [common_grid for _ in range(self._n_ode)]

            for ode_idx, ode_grid in enumerate(ode_grids):
                grid_df = pd.DataFrame({
                    subject_id_c: np.repeat(unique_pred_subjects, len(ode_grid)),
                    time_col: np.tile(ode_grid, len(unique_pred_subjects)),
                })
                pred_ode_data.append({'padded_data': grid_df, 'y': self.dep_var_cols[ode_idx]})

            htp = self._homongenize_timepoints(pred_ode_data, subject_data=None, subject_id_c=subject_id_c, time_col=time_col)
            eval_timepoints = htp["global_tp_eval"]
            time_mask_y = htp["time_mask"]
            if self.occasion_col is not None:
                ode_t0_vals = self.loss_static_kwargs_["ode_t0_vals"]
                dose_mass = self.loss_static_kwargs_["dose_mass"]
                next_occ_teval_idx = htp.get("next_occ_teval_idx", None)
                subject_occ_active_status_per_ode = self.loss_static_kwargs_.get("subject_occ_active_status_per_ode", None)
        else:
            is_dense_grid = False
            if is_default_train_data and hasattr(self, "global_tp_eval") and hasattr(self, "time_mask"):
                # In-sample default: reuse the exact per-ODE grids and masks from fitting
                eval_timepoints = [np.asarray(tp, dtype=np.float64) for tp in self.global_tp_eval]
                time_mask_y = [np.asarray(tm, dtype=bool) for tm in self.time_mask]
                if self.occasion_col is not None and getattr(self, "loss_static_kwargs_", None) is not None:
                    ode_t0_vals = self.loss_static_kwargs_["ode_t0_vals"]
                    dose_mass = self.loss_static_kwargs_["dose_mass"]
                    next_occ_teval_idx = self.loss_static_kwargs_.get("next_occ_teval_idx", None)
                    subject_occ_active_status_per_ode = self.loss_static_kwargs_.get("subject_occ_active_status_per_ode", None)
            elif self.occasion_col is not None and self.occasion_col in data.columns:
                # Out-of-sample / custom multi-occasion prediction data (which may contain new subjects or unseen occasions)
                all_occasions = np.sort(data[self.occasion_col].unique())
                n_occ = len(all_occasions)
                occ_to_k = {o: k for k, o in enumerate(all_occasions)}
                subj_to_i = {s: i for i, s in enumerate(unique_pred_subjects)}
                first_rows_dict = {
                    (row[subject_id_c], row[self.occasion_col]): row
                    for _, row in sorted_data.drop_duplicates(subset=[subject_id_c, self.occasion_col], keep="first").iterrows()
                }
                ode_t0_vals = []
                dose_mass = []
                occ_durations_list = []
                occ_active_list = []
                occ_t0_offsets_list = []
                eval_timepoints = []
                time_mask_y = []

                for ode_idx, dep_var in enumerate(self.dep_var_cols):
                    _cols = self.ode_t0_cols[ode_idx]
                    n_states = len(_cols)
                    ode_t0_arr = np.zeros((n_pred_subjects, n_occ, n_states), dtype=np.float64)
                    dose_t0_arr = np.zeros((n_pred_subjects, n_occ), dtype=np.float64)
                    occ_t0_offsets_arr = np.zeros((n_pred_subjects, n_occ), dtype=np.float64)
                    occ_active_arr = np.zeros((n_pred_subjects, n_occ), dtype=bool)
                    occ_durations_arr = np.zeros((n_pred_subjects, n_occ), dtype=np.float64)

                    for i, subj in enumerate(unique_pred_subjects):
                        for k, occ in enumerate(all_occasions):
                            row = first_rows_dict.get((subj, occ))
                            if row is not None:
                                occ_active_arr[i, k] = True
                                occ_t0_offsets_arr[i, k] = float(row[time_col])
                                dose_t0_arr[i, k] = float(row[self.dose_col]) if self.dose_col in row and pd.notnull(row[self.dose_col]) else 0.0
                                ode_t0_arr[i, k, :] = [float(row[c]) if c in row and pd.notnull(row[c]) else 0.0 for c in _cols]

                    for i, subj in enumerate(unique_pred_subjects):
                        active_indices = np.where(occ_active_arr[i])[0]
                        for idx_pos in range(len(active_indices) - 1):
                            curr_k = active_indices[idx_pos]
                            next_k = active_indices[idx_pos + 1]
                            occ_durations_arr[i, curr_k] = occ_t0_offsets_arr[i, next_k] - occ_t0_offsets_arr[i, curr_k]

                    if dep_var in data.columns and not data[dep_var].isnull().all():
                        obs_df = data.loc[~data[dep_var].isnull(), :]
                    else:
                        obs_df = data.dropna(subset=[time_col])

                    tau_obs = []
                    for _, row in obs_df.iterrows():
                        i = subj_to_i[row[subject_id_c]]
                        k = occ_to_k[row[self.occasion_col]]
                        tau_obs.append(float(row[time_col]) - occ_t0_offsets_arr[i, k])

                    durations_pos = occ_durations_arr[occ_durations_arr > 0]
                    _global_tp_eval = np.sort(np.unique(np.concatenate([[0.0], tau_obs, durations_pos])).astype(np.float64))
                    n_tau = len(_global_tp_eval)

                    time_mask_3d = np.zeros((n_pred_subjects, n_occ, n_tau), dtype=bool)
                    for _, row in obs_df.iterrows():
                        i = subj_to_i[row[subject_id_c]]
                        k = occ_to_k[row[self.occasion_col]]
                        tau = float(row[time_col]) - occ_t0_offsets_arr[i, k]
                        tau_idx = int(np.searchsorted(_global_tp_eval, tau))
                        time_mask_3d[i, k, tau_idx] = True

                    eval_timepoints.append(_global_tp_eval)
                    time_mask_y.append(time_mask_3d.reshape((n_pred_subjects, n_occ * n_tau)))
                    ode_t0_vals.append(jnp.asarray(ode_t0_arr, dtype=jnp.float64))
                    dose_mass.append(jnp.asarray(dose_t0_arr, dtype=jnp.float64))
                    occ_active_list.append(jnp.asarray(occ_active_arr, dtype=jnp.bool_))
                    occ_durations_list.append(occ_durations_arr)
                    occ_t0_offsets_list.append(occ_t0_offsets_arr)

                next_occ_teval_idx = [
                    jnp.asarray(np.searchsorted(eval_timepoints[ode_idx], occ_durations_list[ode_idx]), dtype=jnp.int32)
                    for ode_idx in range(self._n_ode)
                ]
                subject_occ_active_status_per_ode = occ_active_list
                pred_occ_t0_offsets = occ_t0_offsets_list
                pred_all_occasions = all_occasions
            else:
                if time_col not in data.columns:
                    raise ValueError(f"time_col '{time_col}' must be present in data when timepoints is not provided.")
                for ode_idx, dep_var in enumerate(self.dep_var_cols):
                    if dep_var in data.columns and not data[dep_var].isnull().all():
                        _tmp_data = data.loc[~data[dep_var].isnull(), :].copy()
                    else:
                        _tmp_data = data.dropna(subset=[time_col]).copy()
                    _tmp_data['subject_is_active'] = 1.0
                    _padded_df = all_pred_subjects_df.merge(_tmp_data, how='outer', on=[subject_id_c])
                    _padded_df[time_col] = _padded_df[time_col].fillna(_tmp_data[time_col].min())
                    pred_ode_data.append({'padded_data': _padded_df, 'y': dep_var})

                htp = self._homongenize_timepoints(pred_ode_data, subject_data=None, subject_id_c=subject_id_c, time_col=time_col)
                eval_timepoints = htp["global_tp_eval"]
                time_mask_y = htp["time_mask"]

        # Extract ode_t0_vals and dose_mass for single-occasion models
        if self.occasion_col is None:
            next_occ_teval_idx = None
            subject_occ_active_status_per_ode = None
            ode_t0_vals = []
            dose_mass = []
            for ode_idx in range(self._n_ode):
                cols = self.ode_t0_cols[ode_idx]
                t0_df = first_rows.reindex(columns=cols, fill_value=0.0).fillna(0.0)
                ode_t0_vals.append(jnp.asarray(t0_df.to_numpy(dtype=np.float64), dtype=jnp.float64))
                if self.dose_col in first_rows.columns:
                    d_arr = first_rows[self.dose_col].fillna(0.0).to_numpy(dtype=np.float64)
                else:
                    d_arr = np.zeros(len(first_rows), dtype=np.float64)
                dose_mass.append(jnp.asarray(d_arr, dtype=jnp.float64))

        subject_ode_active_status = np.ones((n_pred_subjects, self._n_ode), dtype=bool)

        # Resolve random effects (b_i)
        training_subs = list(self._subject_data_lookup['unique_subjects'].flatten())
        training_sub_to_idx = {s: i for i, s in enumerate(training_subs)}
        n_subj_effects = self.loss_static_kwargs_['pop_coeff_for_J_idx'].shape[0] if getattr(self, "loss_static_kwargs_", None) is not None and self.loss_static_kwargs_.get('pop_coeff_for_J_idx', None) is not None else 0
        n_iov = len(getattr(self, "occasion_level_intercept_sds", pd.DataFrame()).columns)
        has_trained_bi = np.zeros(n_pred_subjects, dtype=bool)

        if getattr(self.fit_result_, "b_i", None) is not None:
            b_i_train = np.asarray(self.fit_result_.b_i)
            n_b_total = b_i_train.shape[1]
        else:
            n_b_total = n_subj_effects

        # If multi-occasion with IOV and non-default prediction data with possibly different occasions
        if self.occasion_col is not None and n_iov > 0 and (not is_default_train_data) and (self.occasion_col in data.columns):
            train_occasions = list(np.sort(self.data[self.occasion_col].unique()))
            pred_occasions = list(np.sort(data[self.occasion_col].unique()))
            n_occ_pred = len(pred_occasions)
            n_b_pred = n_subj_effects + n_occ_pred * n_iov
            b_i_resolved = np.zeros((n_pred_subjects, n_b_pred), dtype=np.float64)

            if getattr(self.fit_result_, "b_i", None) is not None:
                for sub_idx, sub in enumerate(unique_pred_subjects):
                    if sub in training_sub_to_idx:
                        train_idx = training_sub_to_idx[sub]
                        has_trained_bi[sub_idx] = True
                        if n_subj_effects > 0:
                            b_i_resolved[sub_idx, :n_subj_effects] = b_i_train[train_idx, :n_subj_effects]
                        if include_iov_effects:
                            for k_pred, occ in enumerate(pred_occasions):
                                if occ in train_occasions:
                                    k_train = train_occasions.index(occ)
                                    src_sl = slice(n_subj_effects + k_train * n_iov, n_subj_effects + (k_train + 1) * n_iov)
                                    dst_sl = slice(n_subj_effects + k_pred * n_iov, n_subj_effects + (k_pred + 1) * n_iov)
                                    b_i_resolved[sub_idx, dst_sl] = b_i_train[train_idx, src_sl]
        else:
            b_i_resolved = np.zeros((n_pred_subjects, n_b_total), dtype=np.float64)
            if getattr(self.fit_result_, "b_i", None) is not None:
                for sub_idx, sub in enumerate(unique_pred_subjects):
                    if sub in training_sub_to_idx:
                        train_idx = training_sub_to_idx[sub]
                        has_trained_bi[sub_idx] = True
                        if n_b_total > 0:
                            b_i_resolved[sub_idx] = b_i_train[train_idx]
            if not include_iov_effects and n_iov > 0:
                b_i_resolved[:, n_subj_effects:] = 0.0

        # Resolve covariates (theta_data)
        theta_total_len = self.unpacker_static_kwargs_.get("theta_total_len", 0)
        if theta_total_len == 0 or self.fit_result_.unpacked_params["theta"].shape[0] == 0:
            theta_data = jnp.zeros((n_pred_subjects, self._n_ode, self.n_population_coeff, 0), dtype=jnp.float64)
        else:
            ivc = self.init_vals_pd_cols
            model_param_dep_vars = self.init_vals_pd.loc[
                (self.init_vals_pd[ivc.population_coeff] == False)
                & (self.init_vals_pd[ivc.model_error] == False),
                :,
            ]
            cov_cols = list(dict.fromkeys(model_param_dep_vars[ivc.model_coeff_dep_var].to_list()))
            # Estimator data-prep validation: user covariates must be complete (non-NaN) prior to prediction.
            if len(cov_cols) > 0:
                missing_cov_cols = [c for c in cov_cols if c not in data.columns]
                if missing_cov_cols:
                    raise ValueError(
                        f"Covariate column(s) {missing_cov_cols} not found in data columns: {list(data.columns)}"
                    )
                nan_cov_cols = [c for c in cov_cols if data[c].isnull().any()]
                if nan_cov_cols:
                    raise ValueError(
                        f"Covariate column(s) {nan_cov_cols} contain missing (NaN) values. "
                        "Following the estimator data-preparation contract, missing or event-varying covariates "
                        "must be imputed or forward-filled by the user prior to passing `data` to the model."
                    )
            pred_subject_data = [
                {'data': first_rows, 'padded_data': first_rows, 'y': self.dep_var_cols[ode_idx]}
                for ode_idx in range(self._n_ode)
            ]
            thetas_df, theta_data_list = self._unpack_prepare_thetas(model_param_dep_vars, pred_subject_data)
            theta_data_jax = [_ode_i_theta_data.to_dict(orient='list') for _ode_i_theta_data in theta_data_list]
            theta_data_jax = [{i: np.array(ode_i_theta_data_jax[i]) for i in ode_i_theta_data_jax} for ode_i_theta_data_jax in theta_data_jax]
            pred_occasions = (
                np.sort(data[self.occasion_col].unique())
                if (self.occasion_col is not None and self.occasion_col in data.columns)
                else None
            )
            theta_data_tensor, _ = self._build_theta_data_tensor(
                theta_data_jax,
                self.n_population_coeff,
                self.init_params_jax_,
                data=data,
                subjects_per_ode=[unique_pred_subjects for _ in range(self._n_ode)],
                all_occasions=pred_occasions,
            )
            theta_data = jnp.asarray(theta_data_tensor, dtype=jnp.float64)

        return {
            "data": data,
            "is_default_train_data": is_default_train_data,
            "first_rows": first_rows,
            "unique_pred_subjects": unique_pred_subjects,
            "n_pred_subjects": n_pred_subjects,
            "eval_timepoints": eval_timepoints,
            "is_dense_grid": is_dense_grid,
            "time_mask_y": time_mask_y,
            "ode_t0_vals": ode_t0_vals,
            "dose_mass": dose_mass,
            "subject_ode_active_status": subject_ode_active_status,
            "b_i_resolved": b_i_resolved,
            "has_trained_bi": has_trained_bi,
            "theta_data": theta_data,
            "next_occ_teval_idx": next_occ_teval_idx,
            "subject_occ_active_status_per_ode": subject_occ_active_status_per_ode,
            "occ_t0_offsets": locals().get("pred_occ_t0_offsets", getattr(self, "occ_t0_offsets", None)),
            "all_occasions": locals().get("pred_all_occasions", getattr(self, "all_occasions", None)),
        }

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        timepoints: Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]] = None,
        predict_type: Literal["both", "population", "individual"] = "both",
        include_ode_outputs: bool = True,
        return_type: Literal["dataframe", "array"] = "dataframe",
        return_list: bool = False,
        include_iov_effects: bool = True,
    ) -> Union[pd.DataFrame, List[pd.DataFrame], np.ndarray, List[np.ndarray]]:
        """Predict observable concentrations and compartment dynamics for CompartmentalModel.

        Parameters
        ----------
        data : Optional[pd.DataFrame], default=None
            Dataset containing subject identifiers, doses, initial conditions, and covariates.
            If None, defaults to the training dataset `self.data`.
        timepoints : Optional[Union[np.ndarray, List[float], Sequence[float], List[Sequence[float]]]], default=None
            Timepoints at which to evaluate the ODE solutions.
            - If None: evaluates at the observation times present in `data`.
            - If specified: simulates all subjects across this continuous evaluation grid (either
              a common grid for all ODEs, or a list of grids of length `_n_ode`).
        predict_type : Literal["both", "population", "individual"], default="both"
            Whether to generate population predictions (PRED), individual predictions (IPRED),
            or both. For unseen patients not in the training set, IPRED will be NaN.
        include_ode_outputs : bool, default=True
            Whether to include full ODE compartment amounts/states in the output DataFrame.
        return_type : Literal["dataframe", "array"], default="dataframe"
            Return format:
            - 'dataframe': annotated pandas DataFrame(s).
            - 'array': raw numpy array(s) of predicted dependent variable values.
        return_list : bool, default=False
            If True, always returns a list of outputs (one per ODE).
            If False and `_n_ode == 1`, returns the single DataFrame or array directly.
        include_iov_effects : bool, default=True
            Whether to include inter-occasion random effects (kappa) in individual predictions (IPRED).
            If False, only inter-individual effects (eta) are applied with kappa = 0.
        """
        prep = self._prepare_prediction_inputs(data=data, timepoints=timepoints, include_iov_effects=include_iov_effects)

        # Compile or reuse 0th-order physics solvers
        self._ensure_stepsize_controllers_fresh()
        can_reuse_solvers = (
            prep["is_default_train_data"]
            and timepoints is None
            and hasattr(self, "loss_static_kwargs_")
            and "compiled_ivp_solver_arr" in self.loss_static_kwargs_
            and self.loss_static_kwargs_["compiled_ivp_solver_arr"] is not None
        )
        if can_reuse_solvers:
            compiled_ivp_solver_arr = self.loss_static_kwargs_["compiled_ivp_solver_arr"]
        else:
            solvers = self._compile_jax_ivp_solvers(
                timepoints=prep["eval_timepoints"],
                pop_coeffs_for_J_idx=self.loss_static_kwargs_['pop_coeff_for_J_idx'],
                ode_coeffs_idx_map=self.ode_coeffs_idx_map_,
                compile_augdyn=False,
            )
            compiled_ivp_solver_arr = [s['jax_generic_ivp_stiff_jittable_'] for s in solvers]

        pred_n_occ = len(prep["dose_mass"][0][0]) if (self.occasion_col is not None and getattr(prep["dose_mass"][0], "ndim", 0) >= 2) else self.loss_static_kwargs_.get("n_occ", None)
        pred_loss_static_kwargs = LossStaticKwargs(
            theta_data=prep["theta_data"],
            time_mask_y=prep["time_mask_y"],
            compiled_ivp_solver_arr=compiled_ivp_solver_arr,
            ode_t0_vals=prep["ode_t0_vals"],
            pop_coeff_for_J_idx=self.loss_static_kwargs_['pop_coeff_for_J_idx'],
            dose_mass=prep["dose_mass"],
            n_ode=self._n_ode,
            subject_ode_active_status=jnp.asarray(prep["subject_ode_active_status"], dtype=bool),
            use_additive_sigma=self.loss_static_kwargs_['use_additive_sigma'],
            use_proportional_sigma=self.loss_static_kwargs_['use_proportional_sigma'],
            next_occ_teval_idx=prep.get("next_occ_teval_idx", None),
            subject_occ_active_status_per_ode=prep.get("subject_occ_active_status_per_ode", None),
            n_occ=pred_n_occ,
            pop_coeff_w_iov_bi_idx=self.loss_static_kwargs_.get("pop_coeff_w_iov_bi_idx", None),
        )

        # Run population prediction (PRED)
        compute_pop = predict_type in ("both", "population")
        compute_indiv = predict_type in ("both", "individual")

        if compute_pop:
            pop_preds_out, (pop_padded_y, _, pop_full_preds), _ = predict_with_params(
                loss_static_kwargs=pred_loss_static_kwargs,
                dynamic_params=self.fit_result_.unpacked_params,
                b_i=None,
            )
        else:
            pop_padded_y = None
            pop_full_preds = None

        # Run individual prediction (IPRED)
        if compute_indiv and np.any(prep["has_trained_bi"]):
            indiv_preds_out, (indiv_padded_y, _, indiv_full_preds), _ = predict_with_params(
                loss_static_kwargs=pred_loss_static_kwargs,
                dynamic_params=self.fit_result_.unpacked_params,
                b_i=jnp.asarray(prep["b_i_resolved"]),
            )
        else:
            indiv_padded_y = None
            indiv_full_preds = None

        # Assemble output per ODE
        subject_id_c = self.groupby_col
        unique_pred_subjects = prep["unique_pred_subjects"]
        eval_timepoints = prep["eval_timepoints"]
        has_trained_bi = prep["has_trained_bi"]
        first_rows = prep["first_rows"]
        input_data = prep["data"]
        is_dense_grid = prep["is_dense_grid"]

        pred_dfs = []
        for ode_idx in range(self._n_ode):
            dep_var_col = self.dep_var_cols[ode_idx]
            ode_output_names = self.ode_output_names[ode_idx]
            ode_eval_timepoints = eval_timepoints[ode_idx]
            PRED_col = f"pop_pred_{dep_var_col}__PRED"
            IPRED_col = f"indiv_pred_{dep_var_col}__IPRED"

            if is_dense_grid:
                # Subcase A: Dense grid evaluation
                sub_repeated = np.repeat(unique_pred_subjects, len(ode_eval_timepoints))
                time_tiled = np.tile(ode_eval_timepoints, len(unique_pred_subjects))
                df_ode = pd.DataFrame({
                    subject_id_c: sub_repeated,
                    self.time_col: time_tiled,
                })
                # Merge baseline attributes
                drop_baseline_cols = [c for c in [self.time_col, dep_var_col] if c in first_rows.columns]
                merge_baseline_df = first_rows.drop(columns=drop_baseline_cols)
                df_ode = df_ode.merge(merge_baseline_df, on=subject_id_c, how="left")

                if pop_padded_y is not None:
                    df_ode[PRED_col] = np.asarray(pop_padded_y[ode_idx]).flatten()

                if indiv_padded_y is not None:
                    indiv_mat = np.asarray(indiv_padded_y[ode_idx], dtype=np.float64).copy()
                    indiv_mat[~has_trained_bi, :] = np.nan
                    df_ode[IPRED_col] = indiv_mat.flatten()
                else:
                    df_ode[IPRED_col] = np.nan

                if include_ode_outputs:
                    if pop_full_preds is not None:
                        pop_full_reshaped = np.asarray(pop_full_preds[ode_idx]).reshape(-1, len(ode_output_names))
                        for s_idx, s_name in enumerate(ode_output_names):
                            df_ode[f"pop_pred_{s_name}"] = pop_full_reshaped[:, s_idx]
                    if indiv_full_preds is not None:
                        indiv_full_mat = np.asarray(indiv_full_preds[ode_idx], dtype=np.float64).copy()
                        indiv_full_mat[~has_trained_bi, :, :] = np.nan
                        indiv_full_reshaped = indiv_full_mat.reshape(-1, len(ode_output_names))
                        for s_idx, s_name in enumerate(ode_output_names):
                            df_ode[f"indiv_pred_{s_name}"] = indiv_full_reshaped[:, s_idx]
                    else:
                        for s_name in ode_output_names:
                            df_ode[f"indiv_pred_{s_name}"] = np.nan
            else:
                # Subcase B: Dataset observed timepoints
                if prep["is_default_train_data"] and hasattr(self, "ode_data") and self.ode_data is not None:
                    df_ode = self.ode_data[ode_idx]['data'].copy()
                else:
                    df_ode = input_data.copy()

                if self.occasion_col is not None and self.occasion_col in df_ode.columns:
                    df_ode["dosing_occasion__OCC"] = df_ode[self.occasion_col]

                s_map = {s: i for i, s in enumerate(unique_pred_subjects)}

                if self.occasion_col is not None and prep.get("occ_t0_offsets", None) is not None:
                    offsets = prep["occ_t0_offsets"][ode_idx]
                    all_occasions = prep["all_occasions"]
                    n_tau = len(ode_eval_timepoints)
                    occ_map = {o: k for k, o in enumerate(all_occasions)}

                    s_indices = df_ode[subject_id_c].map(s_map).fillna(-1).astype(int).to_numpy()
                    t_indices = np.full(len(df_ode), -1, dtype=int)
                    for row_idx, (_, row) in enumerate(df_ode.iterrows()):
                        s = row[subject_id_c]
                        o = row[self.occasion_col]
                        t = float(row[self.time_col])
                        if s in s_map and o in occ_map:
                            i = s_map[s]
                            k = occ_map[o]
                            tau = t - offsets[i, k]
                            tau_idx = int(np.searchsorted(ode_eval_timepoints, tau))
                            if tau_idx < n_tau and np.isclose(ode_eval_timepoints[tau_idx], tau, atol=1e-8):
                                t_indices[row_idx] = k * n_tau + tau_idx
                else:
                    t_map = {t: i for i, t in enumerate(ode_eval_timepoints)}
                    s_indices = df_ode[subject_id_c].map(s_map).fillna(-1).astype(int).to_numpy()
                    t_indices = df_ode[self.time_col].map(t_map).fillna(-1).astype(int).to_numpy()

                valid_mask = (s_indices >= 0) & (t_indices >= 0)

                if pop_padded_y is not None:
                    pop_mat = np.asarray(pop_padded_y[ode_idx])
                    pred_vals = np.full(len(df_ode), np.nan, dtype=np.float64)
                    pred_vals[valid_mask] = pop_mat[s_indices[valid_mask], t_indices[valid_mask]]
                    df_ode[PRED_col] = pred_vals

                if indiv_padded_y is not None:
                    indiv_mat = np.asarray(indiv_padded_y[ode_idx], dtype=np.float64).copy()
                    indiv_mat[~has_trained_bi, :] = np.nan
                    indiv_vals = np.full(len(df_ode), np.nan, dtype=np.float64)
                    indiv_vals[valid_mask] = indiv_mat[s_indices[valid_mask], t_indices[valid_mask]]
                    df_ode[IPRED_col] = indiv_vals
                else:
                    df_ode[IPRED_col] = np.nan

                if include_ode_outputs:
                    if pop_full_preds is not None:
                        pop_full_arr = np.asarray(pop_full_preds[ode_idx])
                        for s_idx, s_name in enumerate(ode_output_names):
                            state_vals = np.full(len(df_ode), np.nan, dtype=np.float64)
                            state_vals[valid_mask] = pop_full_arr[s_indices[valid_mask], t_indices[valid_mask], s_idx]
                            df_ode[f"pop_pred_{s_name}"] = state_vals
                    if indiv_full_preds is not None:
                        indiv_full_arr = np.asarray(indiv_full_preds[ode_idx], dtype=np.float64).copy()
                        indiv_full_arr[~has_trained_bi, :, :] = np.nan
                        for s_idx, s_name in enumerate(ode_output_names):
                            state_vals = np.full(len(df_ode), np.nan, dtype=np.float64)
                            state_vals[valid_mask] = indiv_full_arr[s_indices[valid_mask], t_indices[valid_mask], s_idx]
                            df_ode[f"indiv_pred_{s_name}"] = state_vals
                    else:
                        for s_name in ode_output_names:
                            df_ode[f"indiv_pred_{s_name}"] = np.nan

                # Compute residuals if dependent variable column exists and has non-null observations
                if dep_var_col in df_ode.columns and not df_ode[dep_var_col].isnull().all():
                    sigma_prop = self.fit_result_.unpacked_params['sigma_prop'][ode_idx]
                    sigma2_add = self.fit_result_.unpacked_params['sigma2_add'][ode_idx]

                    err_add = self.model_error_sigma[ode_idx] if ode_idx < len(self.model_error_sigma) else None
                    err_prop = self.model_error_sigma_prop[ode_idx] if ode_idx < len(self.model_error_sigma_prop) else None

                    if err_add is not None and getattr(err_add, "group_by", None) is not None:
                        grp_col = err_add.group_by
                        if grp_col not in df_ode.columns:
                            raise ValueError(f"Residual error group_by column '{grp_col}' not found in prediction dataset.")
                        active_mask = ~df_ode[dep_var_col].isnull()
                        active_grps = df_ode.loc[active_mask, grp_col]
                        encoder = self.error_group_encoders_[ode_idx]["add"]
                        unseen = set(active_grps.dropna().unique()) - set(encoder.keys())
                        if unseen:
                            raise ValueError(f"Prediction data contains unseen error group levels {unseen} for column '{grp_col}'.")
                        s2_add_vec = np.asarray(sigma2_add)
                        g_idx = df_ode[grp_col].map(encoder).fillna(0).astype(int).values
                        sigma2_add_eval = s2_add_vec[g_idx]
                    else:
                        sigma2_add_eval = sigma2_add

                    if err_prop is not None and getattr(err_prop, "group_by", None) is not None:
                        grp_col = err_prop.group_by
                        if grp_col not in df_ode.columns:
                            raise ValueError(f"Residual error group_by column '{grp_col}' not found in prediction dataset.")
                        active_mask = ~df_ode[dep_var_col].isnull()
                        active_grps = df_ode.loc[active_mask, grp_col]
                        encoder = self.error_group_encoders_[ode_idx]["prop"]
                        unseen = set(active_grps.dropna().unique()) - set(encoder.keys())
                        if unseen:
                            raise ValueError(f"Prediction data contains unseen error group levels {unseen} for column '{grp_col}'.")
                        sp_vec = np.asarray(sigma_prop)
                        g_idx = df_ode[grp_col].map(encoder).fillna(0).astype(int).values
                        sigma_prop_eval = sp_vec[g_idx]
                    else:
                        sigma_prop_eval = sigma_prop

                    ode_i_propagate_sigma2 = (
                        self.propagate_sigma2_arr_[ode_idx]
                        if hasattr(self, "propagate_sigma2_arr_") and ode_idx < len(self.propagate_sigma2_arr_)
                        else propagate_sigma2_combined
                    )

                    if PRED_col in df_ode.columns:
                        res = df_ode[dep_var_col] - df_ode[PRED_col]
                        df_ode["pop_pred_resid__RES"] = res
                        weight_pop = np.sqrt(np.asarray(ode_i_propagate_sigma2(df_ode[PRED_col].to_numpy(), sigma2_add_eval, sigma_prop_eval)))
                        df_ode["weighted_pop_pred_resid__WRES"] = res / weight_pop

                    if IPRED_col in df_ode.columns and not df_ode[IPRED_col].isnull().all():
                        ires = df_ode[dep_var_col] - df_ode[IPRED_col]
                        df_ode["indiv_pred_resid__IRES"] = ires
                        weight_indiv = np.sqrt(np.asarray(ode_i_propagate_sigma2(df_ode[IPRED_col].to_numpy(), sigma2_add_eval, sigma_prop_eval)))
                        df_ode["weighted_indiv_pred_resid__IWRES"] = ires / weight_indiv

            pred_dfs.append(df_ode)

        if return_type == "array":
            arrays = []
            for ode_idx, df_ode in enumerate(pred_dfs):
                target_col = f"indiv_pred_{self.dep_var_cols[ode_idx]}__IPRED" if predict_type == "individual" else f"pop_pred_{self.dep_var_cols[ode_idx]}__PRED"
                arrays.append(df_ode[target_col].to_numpy())
            if self._n_ode == 1 and not return_list:
                return arrays[0]
            return arrays

        if self._n_ode == 1 and not return_list:
            return pred_dfs[0]
        return pred_dfs

    def get_diagnostic_df(
        self,
        ode_idx: int = 0,
        coalesce_odes: bool = False,
        label: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Extracts a standardized diagnostic DataFrame containing observed data,
        predictions (PRED, CPRED, IPRED), and residuals from this fitted model.
        """
        from .eval_utils import extract_diagnostic_df
        return extract_diagnostic_df(
            self, ode_idx=ode_idx, coalesce_odes=coalesce_odes, label=label
        )

    def format_parameter_table(
        self,
        comparisons: Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]] = None,
        labels: Optional[Sequence[str]] = None,
        table_type: Literal["publication", "analytical"] = "publication",
        digits: int = 3,
        param_order: Optional[Sequence[str]] = None,
        scale: Literal["natural", "log"] = "natural",
        ci_digits: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Formats a publication or analytical parameter table for this model and optional comparison models.
        """
        from .eval_utils import format_parameter_table
        if comparisons is None:
            models_list = [self]
            labels_list = [labels[0]] if labels is not None else [getattr(self, "model_name", "NiceODE-JAX")]
        elif isinstance(comparisons, dict):
            self_lbl = labels[0] if labels is not None else getattr(self, "model_name", "NiceODE-JAX")
            models_list = [self] + list(comparisons.values())
            labels_list = [self_lbl] + list(comparisons.keys())
        elif isinstance(comparisons, (list, tuple)):
            models_list = [self] + list(comparisons)
            labels_list = labels
        else:
            models_list = [self, comparisons]
            labels_list = labels

        return format_parameter_table(
            models_list,
            labels=labels_list,
            table_type=table_type,
            digits=digits,
            param_order=param_order,
            scale=scale,
            ci_digits=ci_digits,
        )

    def residual_summary(
        self,
        comparisons: Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]] = None,
        res_types: Sequence[str] = ("CRES", "CWRES", "IWRES"),
        variance_test: Literal["pitman_morgan", "levene"] = "pitman_morgan",
        ode_idx: Union[int, Literal["all"]] = 0,
        coalesce_odes: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Calculates single-model summary residual statistics or paired statistical tests against comparison models.
        """
        from .eval_utils import compare_residual_statistics
        return compare_residual_statistics(
            self,
            comparisons=comparisons,
            res_types=res_types,
            variance_test=variance_test,
            groupby_col=self.groupby_col,
            time_col=self.time_col,
            ode_idx=ode_idx,
            coalesce_odes=coalesce_odes,
        )

    def plot_gof(
        self,
        comparisons: Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]] = None,
        style: Literal["color", "greyscale"] = "color",
        eval_name: str = "eval",
        write_path: Optional[str] = None,
        write_format: Literal["eps", "svg", "png"] = "svg",
        show: bool = False,
        figsize: Optional[Tuple[float, float]] = None,
        ode_idx: int = 0,
        coalesce_odes: Optional[bool] = None,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """
        Generates 3-panel Goodness-of-Fit plots (DV vs PRED, CPRED, IPRED) with ODR lines and R^2 annotations.
        """
        from .eval_utils import plot_goodness_of_fit
        return plot_goodness_of_fit(
            self,
            comparisons=comparisons,
            style=style,
            eval_name=eval_name,
            write_path=write_path,
            write_format=write_format,
            show=show,
            figsize=figsize,
            ode_idx=ode_idx,
            coalesce_odes=coalesce_odes,
        )

    def plot_residuals(
        self,
        comparisons: Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]] = None,
        x: str = "IPRED",
        y: str = "IWRES",
        eval_name: str = "eval",
        textwrap_kwargs: Optional[Dict[str, Any]] = None,
        write_path: Optional[str] = None,
        write_format: Literal["eps", "svg", "png"] = "svg",
        show: bool = False,
        ode_idx: int = 0,
        coalesce_odes: Optional[bool] = None,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """
        Generates 3-panel residual diagnostics (vs Time, vs Prediction, Violin + Boxplot).
        """
        from .eval_utils import plot_residual_diagnostics
        return plot_residual_diagnostics(
            self,
            comparisons=comparisons,
            x=x,
            y=y,
            eval_name=eval_name,
            textwrap_kwargs=textwrap_kwargs,
            write_path=write_path,
            write_format=write_format,
            show=show,
            ode_idx=ode_idx,
            coalesce_odes=coalesce_odes,
        )

    def plot_subject_profiles(
        self,
        subjects: Optional[Sequence[Any]] = None,
        n_timepoints: int = 100,
        timepoints: Optional[Union[np.ndarray, Sequence[float]]] = None,
        ncols: int = 3,
        ode_idx: int = 0,
        write_path: Optional[str] = None,
        write_format: Literal["eps", "svg", "png"] = "svg",
        show: bool = False,
        figsize: Optional[Tuple[float, float]] = None,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """
        Plots subject-level observed data overlaid with continuous PRED and IPRED trajectory curves.
        """
        from .eval_utils import plot_subject_profiles
        return plot_subject_profiles(
            self,
            subjects=subjects,
            n_timepoints=n_timepoints,
            timepoints=timepoints,
            ncols=ncols,
            ode_idx=ode_idx,
            write_path=write_path,
            write_format=write_format,
            show=show,
            figsize=figsize,
        )


